"""Validate causal ordering and rebuild state without invoking a model or tool."""

from dataclasses import dataclass, replace
from uuid import UUID, uuid5

from insrc.domain.codec import ContractError, require, strict_json
from insrc.domain.contracts import (
    ActionCommitted,
    ActionNodeView,
    ActionProposal,
    ActionRejected,
    ErrorCode,
    Failure,
    Message,
    ModelRequested,
    Observation,
    Role,
    RolloutEvent,
    RolloutResult,
    RunContext,
    RunFinished,
    RunStarted,
    RunStatus,
    StateSnapshot,
    ToolCall,
    ToolCompleted,
    ToolStarted,
    ToolStatus,
    parse_final,
)


@dataclass(frozen=True)
class Projection:
    context: RunContext
    snapshot: StateSnapshot
    actions: tuple[ActionNodeView, ...]
    result: RolloutResult | None


def proposal_error(context: RunContext, proposal: ActionProposal) -> Failure | None:
    calls, text = proposal.message.tool_calls, proposal.message.text
    if calls:
        if "<answer>" in text:
            return Failure(
                code=ErrorCode.INVALID_RESPONSE, message="Tool and answer proposals cannot mix."
            )
        if len(calls) > context.config.max_tool_calls:
            return Failure(
                code=ErrorCode.INVALID_RESPONSE, message="Action exceeds the call budget."
            )
    elif parse_final(text) is None:
        return Failure(
            code=ErrorCode.INVALID_RESPONSE, message="No nonempty complete final answer."
        )
    return None


def call_error(context: RunContext, call: ToolCall) -> Failure | None:
    if call.name not in context.config.allowed_tools:
        return Failure(code=ErrorCode.TOOL_NOT_ALLOWED, message="Tool is not allowed for this run.")
    try:
        if type(strict_json(call.arguments_json)) is not dict:
            raise ContractError("Arguments must be an object")
    except ContractError:
        return Failure(
            code=ErrorCode.INVALID_ARGUMENTS, message="Tool arguments must be a JSON object."
        )
    return None


def replay(events: tuple[RolloutEvent, ...]) -> Projection:
    require(bool(events) and isinstance(events[0].payload, RunStarted), "Missing run start")
    first = events[0]
    if not isinstance(first.payload, RunStarted):
        raise ContractError("Missing run start")
    context = first.payload.context
    require(
        first.seq == 1
        and first.run_id == context.run_id
        and first.action_id is None
        and first.causation_id is None,
        "Invalid run start envelope",
    )
    messages = [context.input]
    nodes: list[ActionNodeView] = []
    seen: dict[UUID, RolloutEvent] = {first.event_id: first}
    message_ids = {context.input.message_id}
    artifacts = {image.artifact_id: image for image in context.input.images}
    call_ids: set[UUID] = set()
    command_ids: set[UUID] = set()
    step = 0
    result: RolloutResult | None = None
    for previous, event in zip(events, events[1:], strict=False):
        require(result is None, "Event after terminal result")
        require(
            event.run_id == context.run_id and event.seq == previous.seq + 1,
            "Cross-run or non-contiguous event",
        )
        require(event.event_id not in seen, "Duplicate event identity")
        require(event.causation_id in seen, "Missing or future event cause")
        payload = event.payload
        if isinstance(payload, RunFinished):
            result = payload.result
            executions = sum(len(node.started_calls) for node in nodes)
            require(
                event.action_id is None and event.causation_id == previous.event_id,
                "Invalid terminal cause",
            )
            require(
                result.run_id == context.run_id
                and result.steps == step
                and result.tool_executions == executions,
                "Result counters/ownership mismatch",
            )
            final = nodes[-1].commit_event if nodes else None
            committed_final = (
                final.payload.final_answer
                if final is not None and isinstance(final.payload, ActionCommitted)
                else None
            )
            if result.status is RunStatus.COMPLETED:
                require(
                    final is not None
                    and final.event_id == previous.event_id
                    and result.final_commit_event_id == final.event_id
                    and result.final_answer == committed_final
                    and committed_final is not None,
                    "Result is not backed by the final commit",
                )
            else:
                require(committed_final is None, "Cannot fail after committing a final answer")
                require(
                    isinstance(previous.payload, (ModelRequested, ActionRejected, Observation)),
                    "Cannot claim terminal failure across unresolved execution",
                )
                if result.error is not None and result.error.code is ErrorCode.MAX_STEPS:
                    require(
                        step == context.config.max_steps
                        and bool(nodes)
                        and nodes[-1].observation_event_id == previous.event_id,
                        "Invalid step-limit termination",
                    )
        elif isinstance(payload, ModelRequested):
            require(
                not nodes or nodes[-1].observation_event_id == previous.event_id,
                "Previous action is still pending",
            )
            require(
                event.action_id == payload.action_id and event.causation_id == previous.event_id,
                "Invalid request identity/cause",
            )
            require(payload.step == step + 1 <= context.config.max_steps, "Invalid model step")
            require(
                all(
                    node.action_id != payload.action_id
                    and node.request.proposal_id != payload.proposal_id
                    for node in nodes
                ),
                "Duplicate action/proposal identity",
            )
            step = payload.step
            nodes.append(ActionNodeView(action_id=payload.action_id, request=payload))
        else:
            require(bool(nodes), "Action event before model request")
            node = nodes[-1]
            require(event.action_id == node.action_id, "Cross-action event")
            if isinstance(payload, ActionProposal):
                require(
                    node.proposal is None and isinstance(previous.payload, ModelRequested),
                    "Duplicate or misplaced proposal",
                )
                require(
                    payload.run_id == context.run_id
                    and payload.action_id == node.action_id
                    and payload.proposal_id == node.request.proposal_id
                    and payload.step == step
                    and payload.based_on_seq == previous.seq
                    and event.causation_id == previous.event_id,
                    "Stale or foreign proposal",
                )
                require(payload.message.message_id not in message_ids, "Duplicate message identity")
                require(
                    not call_ids.intersection(call.call_id for call in payload.message.tool_calls),
                    "Tool call identity reused across actions",
                )
                require(
                    all(
                        artifacts.get(image.artifact_id) == image
                        for image in payload.message.images
                    ),
                    "Unknown assistant image reference",
                )
                message_ids.add(payload.message.message_id)
                call_ids.update(call.call_id for call in payload.message.tool_calls)
                messages.append(payload.message)
                node = replace(node, proposal=payload, proposal_event_id=event.event_id)
            elif isinstance(payload, (ActionCommitted, ActionRejected)):
                require(
                    node.proposal is not None
                    and node.commit_event is None
                    and node.rejection is None
                    and event.causation_id == node.proposal_event_id,
                    "Decision is not for an undecided proposal",
                )
                if node.proposal is None:
                    raise ContractError("Missing proposal")
                proposal = node.proposal
                if isinstance(payload, ActionCommitted):
                    command = payload.command
                    require(command.command_id not in command_ids, "Duplicate command event")
                    require(
                        command.run_id == context.run_id
                        and command.action_id == node.action_id
                        and command.proposal_id == proposal.proposal_id
                        and command.expected_seq == previous.seq,
                        "Stale or foreign commit",
                    )
                    require(proposal_error(context, proposal) is None, "Invalid proposal committed")
                    require(
                        all(
                            call_error(context, call) is None
                            for call in proposal.message.tool_calls
                        ),
                        "Invalid/disallowed call committed",
                    )
                    require(
                        payload.final_answer == parse_final(proposal.message.text),
                        "Final answer differs from proposal",
                    )
                    command_ids.add(command.command_id)
                    node = replace(node, commit_event=event)
                else:
                    require(payload.proposal_id == proposal.proposal_id, "Wrong rejected proposal")
                    require(
                        tuple(item.call_id for item in payload.call_results)
                        == tuple(call.call_id for call in proposal.message.tool_calls),
                        "Rejection dropped or reordered calls",
                    )
                    require(
                        all(
                            item.status in {ToolStatus.REJECTED, ToolStatus.SKIPPED}
                            for item in payload.call_results
                        ),
                        "Rejected action executed a call",
                    )
                    node = replace(node, rejection=payload, results=payload.call_results)
            else:
                require(
                    node.proposal is not None and node.commit_event is not None,
                    "Execution/observation requires a commit",
                )
                if node.proposal is None or node.commit_event is None:
                    raise ContractError("Missing commit")
                commit_event = node.commit_event
                committed = commit_event.payload
                require(
                    isinstance(committed, ActionCommitted) and committed.final_answer is None,
                    "Final answer cannot execute tools",
                )
                require(node.observation_event_id is None, "Action observation already recorded")
                calls = node.proposal.message.tool_calls
                if isinstance(payload, ToolStarted):
                    require(len(node.results) < len(calls), "All calls already resolved")
                    require(
                        payload.call_id == calls[len(node.results)].call_id
                        and payload.call_id not in node.started_calls
                        and event.causation_id == commit_event.event_id,
                        "Call start is duplicate, out of order or uncommitted",
                    )
                    require(
                        all(item.status is ToolStatus.SUCCEEDED for item in node.results),
                        "Cannot continue batch execution after failure",
                    )
                    node = replace(node, started_calls=(*node.started_calls, payload.call_id))
                elif isinstance(payload, ToolCompleted):
                    output = payload.result
                    require(
                        len(node.results) < len(calls)
                        and output.call_id == calls[len(node.results)].call_id,
                        "Wrong result order/owner",
                    )
                    if output.status is ToolStatus.SKIPPED:
                        require(
                            bool(node.results)
                            and node.results[-1].status in {ToolStatus.FAILED, ToolStatus.SKIPPED}
                            and output.call_id not in node.started_calls
                            and event.causation_id == commit_event.event_id
                            and output.error is not None
                            and output.error.code is ErrorCode.PREVIOUS_CALL_FAILED,
                            "Invalid skipped result",
                        )
                    else:
                        require(
                            output.status in {ToolStatus.SUCCEEDED, ToolStatus.FAILED}
                            and isinstance(previous.payload, ToolStarted)
                            and previous.payload.call_id == output.call_id
                            and event.causation_id == previous.event_id,
                            "Result has no matching start",
                        )
                    for ref in output.artifacts:
                        require(
                            ref.run_id == context.run_id and ref.action_id == node.action_id,
                            "Cross-run/action output artifact",
                        )
                        require(ref.artifact_id not in artifacts, "Output artifact identity reused")
                        artifacts[ref.artifact_id] = ref
                    node = replace(
                        node,
                        results=(*node.results, output),
                        result_event_ids=(*node.result_event_ids, event.event_id),
                    )
                elif isinstance(payload, Observation):
                    require(
                        len(node.results) == len(calls)
                        and payload.result_event_ids == node.result_event_ids
                        and event.causation_id == previous.event_id,
                        "Incomplete or wrong observation",
                    )
                    for output in node.results:
                        text = (
                            output.text
                            if output.error is None
                            else (f"{output.error.code.value}: {output.error.message}")
                        )
                        other_refs = tuple(
                            ref
                            for ref in output.artifacts
                            if not ref.media_type.startswith("image/")
                        )
                        if other_refs:
                            text += "\nArtifacts: " + ", ".join(
                                str(ref.artifact_id) for ref in other_refs
                            )
                        message_id = uuid5(event.event_id, str(output.call_id))
                        require(
                            message_id not in message_ids, "Duplicate observation message identity"
                        )
                        message_ids.add(message_id)
                        messages.append(
                            Message(
                                message_id=message_id,
                                role=Role.TOOL,
                                text=text,
                                action_id=node.action_id,
                                tool_call_id=output.call_id,
                                images=tuple(
                                    ref
                                    for ref in output.artifacts
                                    if ref.media_type.startswith("image/")
                                ),
                            )
                        )
                    node = replace(node, observation_event_id=event.event_id)
                else:
                    raise ContractError("Unexpected event payload")
            nodes[-1] = node
        seen[event.event_id] = event
    return Projection(
        context,
        StateSnapshot(
            run_id=context.run_id,
            seq=events[-1].seq,
            step=step,
            status=result.status if result else RunStatus.RUNNING,
            messages=tuple(messages),
        ),
        tuple(nodes),
        result,
    )


def require_committed_call(
    events: tuple[RolloutEvent, ...], receipt: RolloutEvent, call: ToolCall
) -> None:
    """A structurally plausible command is insufficient; require recorded facts."""
    require(
        receipt in events and isinstance(receipt.payload, ActionCommitted), "Missing commit receipt"
    )
    projection = replay(events)
    require(projection.result is None, "Run is already terminal")
    node = projection.actions[-1]
    require(node.commit_event == receipt and node.proposal is not None, "Wrong action commit")
    if node.proposal is None:
        raise ContractError("Missing proposal")
    require(
        call in node.proposal.message.tool_calls
        and call.call_id in node.started_calls
        and all(result.call_id != call.call_id for result in node.results),
        "Call lacks an unresolved recorded execution start",
    )
