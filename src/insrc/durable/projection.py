"""Incremental, I/O-free validation of durable event transitions."""

from dataclasses import replace
from uuid import UUID, uuid5

from insrc.domain.codec import ContractError, require
from insrc.domain.contracts import (
    ActionProposal,
    ActionRejected,
    ArtifactRef,
    ErrorCode,
    Message,
    ModelRequested,
    Observation,
    Role,
    RunFinished,
    RunStarted,
    RunStatus,
    ToolResult,
    ToolStatus,
    parse_final,
)
from insrc.domain.model_io import (
    ClassifiedModelOutcome,
    KnowledgeModelPrepared,
    ModelOutcome,
    ModelPrepared,
    ModelStatus,
    RunStartedKnowledge,
)
from insrc.domain.projection import call_error, proposal_error
from insrc.durable.contracts import (
    AttemptCompleted,
    AttemptStarted,
    AttemptView,
    CallSkipped,
    CallView,
    Decision,
    DurableActionView,
    DurableEvent,
    EmptyResponseFeedback,
    OutcomeUnknown,
    ProposalFeedback,
    QueryRequested,
    QueryStatus,
    ReconciliationRecorded,
    RecoveryKind,
    RetryAuthorized,
    RunState,
)
from insrc.durable.model_feedback import can_empty_feedback, empty_feedback_text
from insrc.durable.proposal_feedback import can_feedback, feedback_text


def artifacts(state: RunState) -> tuple[ArtifactRef, ...]:
    return (
        state.context.input.images
        + ((state.reading,) if state.reading is not None else ())
        + tuple(
            ref
            for action in state.actions
            for call in action.calls
            if call.result is not None
            for ref in call.result.artifacts
        )
        + tuple(
            image.processed
            for action in state.actions
            if action.model_prepared is not None
            for image in action.model_prepared.images
        )
    )


def _result(state: RunState, action: DurableActionView, call: CallView, result: ToolResult) -> None:
    require(result.call_id == call.call.call_id and call.result is None, "Wrong/duplicate result")
    known = {ref.artifact_id for ref in artifacts(state)}
    for ref in result.artifacts:
        require(
            ref.run_id == state.context.run_id and ref.action_id == action.action_id,
            "Foreign artifact result",
        )
        require(ref.artifact_id not in known, "Artifact identity reused")


def _call_index(action: DurableActionView, call_id: UUID) -> int:
    for index, call in enumerate(action.calls):
        if call.call.call_id == call_id:
            require(call.result is None, "Call already resolved")
            require(all(c.result is not None for c in action.calls[:index]), "Call out of order")
            return index
    raise ContractError("Unknown call")


def _call_transition(
    state: RunState, action: DurableActionView, event: DurableEvent
) -> DurableActionView:
    payload, cause = event.fact.payload, event.fact.cause_id
    if isinstance(payload, (AttemptCompleted, CallSkipped)):
        call_id = payload.result.call_id
    elif isinstance(
        payload,
        (AttemptStarted, OutcomeUnknown, QueryRequested, ReconciliationRecorded, RetryAuthorized),
    ):
        call_id = payload.call_id
    else:
        raise ContractError("Unexpected call event")
    index = _call_index(action, call_id)
    call = action.calls[index]
    if isinstance(payload, CallSkipped):
        require(index > 0 and not call.attempts, "Invalid skipped call")
        previous = action.calls[index - 1].result
        require(
            previous is not None and previous.status in {ToolStatus.FAILED, ToolStatus.SKIPPED},
            "Skip without earlier failure",
        )
        require(
            payload.result.status is ToolStatus.SKIPPED
            and payload.result.error is not None
            and payload.result.error.code is ErrorCode.PREVIOUS_CALL_FAILED,
            "Invalid skip classification",
        )
        require(cause == action.commit_event_id, "Wrong skip cause")
        _result(state, action, call, payload.result)
        call = replace(call, result=payload.result, result_event_id=event.event_id)
    elif isinstance(payload, AttemptStarted):
        require(
            all(
                c.result is not None and c.result.status is ToolStatus.SUCCEEDED
                for c in action.calls[:index]
            ),
            "Cannot execute after failure",
        )
        require(len(call.attempts) < 2, "Attempt budget exhausted")
        require(not call.attempts or call.retry_event_id is not None, "Retry not authorized")
        if call.attempts:
            require(call.policy.session_ref is None, "Stateful session cannot be recreated")
            if call.policy.recovery is RecoveryKind.IDEMPOTENT:
                require(
                    call.policy.valid_until is not None
                    and call.policy.valid_until > event.occurred_at,
                    "Retry key expired",
                )
        require(cause == (call.retry_event_id or action.commit_event_id), "Wrong start cause")
        require(
            all(
                a.attempt_id != payload.attempt_id
                for node in state.actions
                for c in node.calls
                for a in c.attempts
            ),
            "Duplicate attempt identity",
        )
        call = replace(
            call,
            retry_event_id=None,
            attempts=(
                *call.attempts,
                AttemptView(
                    attempt_id=payload.attempt_id,
                    owner_id=payload.owner_id,
                    start_event_id=event.event_id,
                ),
            ),
        )
    else:
        require(bool(call.attempts), "Missing execution start")
        attempt = call.attempts[-1]
        if isinstance(payload, AttemptCompleted):
            require(
                payload.attempt_id == attempt.attempt_id and attempt.unknown_event_id is None,
                "Completion needs current known attempt",
            )
            require(cause == attempt.start_event_id, "Wrong completion cause")
            require(
                payload.result.status in {ToolStatus.SUCCEEDED, ToolStatus.FAILED},
                "Invalid completion status",
            )
            _result(state, action, call, payload.result)
            call = replace(call, result=payload.result, result_event_id=event.event_id)
        elif isinstance(payload, OutcomeUnknown):
            require(
                payload.attempt_id == attempt.attempt_id and attempt.unknown_event_id is None,
                "Duplicate/foreign unknown attempt",
            )
            require(cause == attempt.start_event_id, "Wrong unknown cause")
            call = replace(
                call,
                attempts=(*call.attempts[:-1], replace(attempt, unknown_event_id=event.event_id)),
            )
        else:
            require(attempt.unknown_event_id is not None, "Recovery requires unknown outcome")
            if isinstance(payload, QueryRequested):
                require(
                    call.pending_query is None and call.retry_event_id is None,
                    "Query/retry already pending",
                )
                require(
                    len(call.query_ids) < 3 and call.query_seconds + payload.reserved_seconds <= 10,
                    "Query budget exhausted",
                )
                require(
                    all(
                        payload.query_id not in c.query_ids
                        for node in state.actions
                        for c in node.calls
                    ),
                    "Duplicate query identity",
                )
                require(cause == attempt.unknown_event_id, "Wrong query cause")
                call = replace(
                    call,
                    query_ids=(*call.query_ids, payload.query_id),
                    query_seconds=call.query_seconds + payload.reserved_seconds,
                    pending_query=payload.query_id,
                    pending_query_event=event.event_id,
                )
            elif isinstance(payload, ReconciliationRecorded):
                require(
                    payload.query_id == call.pending_query and cause == call.pending_query_event,
                    "Query result without reservation",
                )
                evidence = payload.evidence
                require(
                    evidence.adapter == call.policy.adapter
                    and evidence.adapter_version == call.policy.adapter_version,
                    "Query source changed",
                )
                if evidence.result is not None:
                    _result(state, action, call, evidence.result)
                call = replace(
                    call,
                    pending_query=None,
                    pending_query_event=None,
                    last_evidence=evidence,
                    result=evidence.result,
                    result_event_id=event.event_id if evidence.result is not None else None,
                )
            elif isinstance(payload, RetryAuthorized):
                require(
                    payload.previous_attempt_id == attempt.attempt_id
                    and payload.policy_version == "recovery/v1"
                    and len(call.attempts) == 1
                    and call.retry_event_id is None
                    and call.pending_query is None,
                    "Invalid retry authorization",
                )
                prior_evidence = call.last_evidence
                require(
                    prior_evidence is not None
                    and prior_evidence.status in {QueryStatus.UNKNOWN, QueryStatus.NOT_EXECUTED},
                    "Query before retry required",
                )
                policy = call.policy
                require(policy.session_ref is None, "Session recovery not supported")
                allowed = policy.recovery is RecoveryKind.READ_ONLY
                if policy.recovery is RecoveryKind.IDEMPOTENT:
                    allowed = (
                        policy.valid_until is not None and policy.valid_until > event.occurred_at
                    )
                if policy.recovery is RecoveryKind.UNCONFIRMED:
                    allowed = (
                        prior_evidence is not None
                        and prior_evidence.status is QueryStatus.NOT_EXECUTED
                    )
                    allowed = allowed and policy.session_ref is None
                require(allowed and cause == attempt.unknown_event_id, "Unsafe retry")
                call = replace(call, retry_event_id=event.event_id)
            else:
                raise ContractError("Unexpected recovery event")
    return replace(action, calls=(*action.calls[:index], call, *action.calls[index + 1 :]))


def advance(state: RunState | None, event: DurableEvent) -> RunState:
    payload, cause, action_id = event.fact.payload, event.fact.cause_id, event.fact.action_id
    if state is None:
        require(isinstance(payload, RunStarted), "Missing run start")
        if not isinstance(payload, RunStarted):
            raise ContractError("Missing run start")
        require(
            event.seq == 1
            and payload.context.run_id == event.run_id
            and cause is None
            and action_id is None,
            "Invalid run start",
        )
        return RunState(
            context=payload.context,
            seq=1,
            last_event_id=event.event_id,
            step=0,
            messages=(payload.context.input,),
            reading=payload.reading if isinstance(payload, RunStartedKnowledge) else None,
        )
    require(
        state.result is None
        and event.run_id == state.context.run_id
        and event.seq == state.seq + 1,
        "Terminal/foreign/noncontiguous event",
    )
    next_state = replace(state, seq=event.seq, last_event_id=event.event_id)
    if isinstance(payload, ModelRequested):
        require(
            not state.actions
            or state.actions[-1].observation_event_id == state.last_event_id
            or state.actions[-1].feedback_event_id == state.last_event_id,
            "Previous action unresolved",
        )
        require(
            action_id == payload.action_id
            and cause == state.last_event_id
            and payload.step == state.step + 1 <= state.context.config.max_steps,
            "Invalid model request",
        )
        require(
            all(
                a.action_id != action_id and a.request.proposal_id != payload.proposal_id
                for a in state.actions
            ),
            "Duplicate action/proposal",
        )
        return replace(
            next_state,
            step=payload.step,
            actions=(
                *state.actions,
                DurableActionView(
                    action_id=payload.action_id, request=payload, request_event_id=event.event_id
                ),
            ),
        )
    require(bool(state.actions), "Missing action")
    action = state.actions[-1]
    if isinstance(payload, RunFinished):
        result = payload.result
        require(
            action.model_prepared is None or action.model_outcome is not None,
            "Missing model outcome accounting",
        )
        require(
            action_id is None and cause == state.last_event_id and not state.blocked,
            "Invalid final event",
        )
        require(
            result.run_id == event.run_id
            and result.steps == state.step
            and result.tool_executions == state.executions,
            "Incorrect run counters",
        )
        final = action.decision.final_answer if action.decision else None
        if result.status is RunStatus.COMPLETED:
            require(
                final is not None
                and result.final_answer == final
                and result.final_commit_event_id == action.commit_event_id
                and cause == action.commit_event_id,
                "Final is not backed by commit",
            )
        else:
            require(
                final is None
                and (
                    action.rejection is not None
                    or action.proposal is None
                    or action.observation_event_id == state.last_event_id
                ),
                "Unresolved failure",
            )
            if result.error is not None and result.error.code is ErrorCode.MAX_STEPS:
                require(
                    state.step == state.context.config.max_steps
                    and action.observation_event_id == state.last_event_id,
                    "Wrong step failure",
                )
        return replace(next_state, result=result)
    require(action_id == action.action_id, "Foreign action event")
    if isinstance(payload, ModelPrepared):
        require(
            (state.reading is not None) == isinstance(payload, KnowledgeModelPrepared),
            "Model preparation omitted or invented a knowledge binding",
        )
        if isinstance(payload, KnowledgeModelPrepared):
            require(payload.reading == state.reading, "Prepared reading changed")
        require(
            action.proposal is None
            and action.model_prepared is None
            and action.model_outcome is None
            and cause == action.request_event_id == state.last_event_id,
            "Misplaced model preparation",
        )
        known = {ref.artifact_id: ref for ref in artifacts(state)}
        processed_ids = set()
        for image in payload.images:
            require(
                known.get(image.original.artifact_id) == image.original
                and image.processed.run_id == event.run_id
                and image.processed.action_id == action_id
                and image.processed.artifact_id not in known
                and image.processed.artifact_id not in processed_ids,
                "Invalid image provenance",
            )
            processed_ids.add(image.processed.artifact_id)
        action = replace(action, model_prepared=payload, model_prepared_event_id=event.event_id)
    elif isinstance(payload, ModelOutcome):
        require(
            not isinstance(payload, ClassifiedModelOutcome)
            or state.context.prompt_version == "xskill-tir/v3",
            "Classified model outcome requires the actor recovery profile",
        )
        require(
            action.model_outcome is None
            and action.decision is None
            and action.rejection is None
            and cause == (action.model_prepared_event_id or action.request_event_id)
            and (payload.status is ModelStatus.SUCCEEDED) == (action.proposal is not None),
            "Misplaced model outcome",
        )
        require(
            state.last_event_id
            == (
                action.proposal_event_id
                or action.model_prepared_event_id
                or action.request_event_id
            ),
            "Noncontiguous model outcome",
        )
        require(
            action.model_prepared is not None or payload.status is ModelStatus.PREFLIGHT_ERROR,
            "Missing model preparation",
        )
        action = replace(action, model_outcome=payload)
    elif isinstance(payload, ActionProposal):
        require(
            action.proposal is None
            and action.model_outcome is None
            and cause == action.request_event_id
            and state.last_event_id == (action.model_prepared_event_id or action.request_event_id),
            "Misplaced proposal",
        )
        require(
            payload.run_id == event.run_id
            and payload.action_id == action_id
            and payload.proposal_id == action.request.proposal_id
            and payload.step == state.step
            and payload.based_on_seq == state.seq,
            "Stale proposal",
        )
        require(
            all(m.message_id != payload.message.message_id for m in state.messages),
            "Duplicate message",
        )
        old_calls = {
            c.call_id
            for a in state.actions
            if a.proposal is not None
            for c in a.proposal.message.tool_calls
        }
        require(
            not old_calls.intersection(c.call_id for c in payload.message.tool_calls),
            "Call identity reused",
        )
        known = {ref.artifact_id: ref for ref in artifacts(state)}
        require(
            all(known.get(ref.artifact_id) == ref for ref in payload.message.images),
            "Unknown image reference",
        )
        action = replace(action, proposal=payload, proposal_event_id=event.event_id)
        next_state = replace(next_state, messages=(*state.messages, payload.message))
    elif isinstance(payload, (Decision, ActionRejected)):
        proposal = action.proposal
        require(
            proposal is not None
            and action.decision is None
            and action.rejection is None
            and (action.model_prepared is None or action.model_outcome is not None)
            and cause == action.proposal_event_id,
            "No undecided proposal",
        )
        if proposal is None:
            raise ContractError("Missing proposal")
        calls = proposal.message.tool_calls
        if isinstance(payload, ActionRejected):
            require(
                payload.proposal_id == proposal.proposal_id
                and tuple(r.call_id for r in payload.call_results)
                == tuple(c.call_id for c in calls)
                and all(
                    r.status in {ToolStatus.SKIPPED, ToolStatus.REJECTED}
                    for r in payload.call_results
                ),
                "Invalid rejection",
            )
            action = replace(action, rejection=payload, rejection_event_id=event.event_id)
        else:
            cmd = payload.command
            require(
                cmd.run_id == event.run_id
                and cmd.action_id == action_id
                and cmd.proposal_id == proposal.proposal_id
                and cmd.expected_seq == state.seq,
                "Stale decision",
            )
            require(
                all(
                    a.decision is None or a.decision.command.command_id != cmd.command_id
                    for a in state.actions
                ),
                "Duplicate decision command",
            )
            require(
                proposal_error(state.context, proposal) is None
                and all(call_error(state.context, c) is None for c in calls),
                "Invalid committed proposal",
            )
            require(
                payload.final_answer == parse_final(proposal.message.text)
                and len(payload.policies) == len(calls),
                "Wrong final/policies",
            )
            require(
                all(p.matches(c) for p, c in zip(payload.policies, calls, strict=True)),
                "Policy input mismatch",
            )
            action = replace(
                action,
                decision=payload,
                commit_event_id=event.event_id,
                calls=tuple(
                    CallView(call=c, policy=p) for c, p in zip(calls, payload.policies, strict=True)
                ),
            )
    elif isinstance(payload, EmptyResponseFeedback):
        require(
            can_empty_feedback(state) and payload.outcome_event_id == cause == state.last_event_id,
            "Invalid or exhausted empty-response feedback",
        )
        message = Message(
            message_id=uuid5(event.event_id, "empty-response-feedback"),
            role=Role.USER,
            text=empty_feedback_text(state),
        )
        require(
            all(prior.message_id != message.message_id for prior in state.messages),
            "Duplicate feedback message",
        )
        next_state = replace(next_state, messages=(*state.messages, message))
        action = replace(action, feedback_event_id=event.event_id)
    elif isinstance(payload, ProposalFeedback):
        require(
            can_feedback(state)
            and action.rejection is not None
            and payload.proposal_id == action.rejection.proposal_id
            and cause == action.rejection_event_id == state.last_event_id,
            "Invalid or exhausted proposal feedback",
        )
        message = Message(
            message_id=uuid5(event.event_id, "proposal-feedback"),
            role=Role.USER,
            text=feedback_text(state),
        )
        require(
            all(prior.message_id != message.message_id for prior in state.messages),
            "Duplicate feedback message",
        )
        next_state = replace(next_state, messages=(*state.messages, message))
        action = replace(action, feedback_event_id=event.event_id)
    else:
        require(
            action.decision is not None
            and action.decision.final_answer is None
            and action.observation_event_id is None,
            "No active tool batch",
        )
        if isinstance(payload, Observation):
            require(
                bool(action.calls)
                and all(c.result is not None for c in action.calls)
                and payload.result_event_ids == tuple(c.result_event_id for c in action.calls)
                and cause == state.last_event_id,
                "Incomplete observation",
            )
            messages = list(state.messages)
            for call in action.calls:
                tool_result = call.result
                if tool_result is None:
                    raise ContractError("Missing result")
                text = (
                    tool_result.text
                    if tool_result.error is None
                    else (f"{tool_result.error.code.value}: {tool_result.error.message}")
                )
                for ref in tool_result.artifacts:
                    if not ref.media_type.startswith("image/"):
                        text += f"\nartifact:{ref.artifact_id} ({ref.media_type}, {ref.byte_size} bytes)"
                messages.append(
                    Message(
                        message_id=uuid5(event.event_id, str(call.call.call_id)),
                        role=Role.TOOL,
                        text=text,
                        action_id=action_id,
                        tool_call_id=call.call.call_id,
                        images=tuple(
                            r for r in tool_result.artifacts if r.media_type.startswith("image/")
                        ),
                    )
                )
            require(len({m.message_id for m in messages}) == len(messages), "Duplicate observation")
            next_state = replace(next_state, messages=tuple(messages))
            action = replace(action, observation_event_id=event.event_id)
        else:
            action = _call_transition(state, action, event)
    return replace(next_state, actions=(*state.actions[:-1], action))
