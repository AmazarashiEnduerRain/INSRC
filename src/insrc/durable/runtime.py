"""Sequential per-run orchestration and bounded recovery with fake-compatible ports."""

import asyncio
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from uuid import UUID, uuid5

from insrc.adapters.fakes import DefaultAutoController
from insrc.domain.codec import ContractError, require
from insrc.domain.contracts import (
    ActionProposal,
    ActionRejected,
    ErrorCode,
    Failure,
    ModelRequested,
    Observation,
    RolloutResult,
    RunContext,
    RunFinished,
    RunStarted,
    RunStatus,
    StateSnapshot,
    ToolResult,
    ToolStatus,
    parse_final,
)
from insrc.domain.model_io import ClassifiedModelOutcome, ModelOutcome, ModelStatus
from insrc.domain.projection import proposal_error
from insrc.durable.contracts import (
    AppendCommand,
    AttemptCompleted,
    AttemptStarted,
    CallSkipped,
    CallView,
    Decision,
    EmptyResponseFeedback,
    Fact,
    OutcomeUnknown,
    ProposalFeedback,
    QueryEvidence,
    QueryRequested,
    QueryStatus,
    ReconciliationRecorded,
    RecoveryKind,
    RetryAuthorized,
    RunState,
    event_identity,
)
from insrc.durable.model_feedback import can_empty_feedback
from insrc.durable.ports import AuditedModelGateway, DurableTools, ModelReply
from insrc.durable.proposal_feedback import can_feedback
from insrc.durable.storage_support import StoreError
from insrc.durable.store import RuntimeStore
from insrc.ports import ModelGateway


class DurableRollout:
    def __init__(
        self,
        context: RunContext,
        store: RuntimeStore,
        model: ModelGateway | AuditedModelGateway,
        tools: DurableTools,
        *,
        fault: Callable[[str], None] | None = None,
    ) -> None:
        self.context, self.store, self.model, self.tools = context, store, model, tools
        self.target = store.identity
        self.fault = fault or (lambda _: None)
        self.tasks: dict[UUID, asyncio.Task[ToolResult]] = {}
        self.query_tasks: dict[UUID, asyncio.Task[QueryEvidence]] = {}

    def command_id(self, label: str) -> UUID:
        return uuid5(self.context.run_id, f"{self.target.generation}/{label}")

    @property
    def state(self) -> RunState:
        state = self.store.state(self.context.run_id)
        require(state.context == self.context, "Run input/config changed")
        return state

    def write(self, label: str, facts: tuple[Fact, ...], expected_seq: int | None = None) -> None:
        expected = self.state.seq if expected_seq is None else expected_seq
        receipt = self.store.append(
            AppendCommand(
                target=self.target,
                command_id=self.command_id(label),
                run_id=self.context.run_id,
                kind=label.split("/")[0],
                expected_seq=expected,
                facts=facts,
            )
        )
        if not receipt.accepted:
            raise StoreError(receipt.error or "command_rejected")

    def start(self) -> None:
        try:
            _ = self.state
        except StoreError as error:
            if error.code != "run_not_found":
                raise
            self.write("create", (Fact(payload=RunStarted(context=self.context)),), 0)

    def snapshot(self) -> StateSnapshot:
        state = self.state
        return StateSnapshot(
            run_id=self.context.run_id,
            seq=state.seq,
            step=state.step,
            status=RunStatus.RUNNING,
            messages=state.messages,
        )

    def finish(self, failure: Failure) -> None:
        state = self.state
        result = RolloutResult(
            run_id=self.context.run_id,
            status=RunStatus.FAILED,
            steps=state.step,
            tool_executions=state.executions,
            error=failure,
        )
        self.write(
            f"finish/{state.seq}",
            (Fact(payload=RunFinished(result=result), cause_id=state.last_event_id),),
        )

    async def propose(self) -> None:
        self.store.verify_dependencies(self.context.run_id)
        state = self.state
        require(
            state.reading is None or isinstance(self.model, AuditedModelGateway),
            "Knowledge-bound runs require an audited model gateway",
        )
        step = state.step + 1
        request = ModelRequested(
            action_id=uuid5(self.context.run_id, f"action/{step}"),
            proposal_id=uuid5(self.context.run_id, f"proposal/{step}"),
            step=step,
        )
        self.write(
            f"request/{step}",
            (Fact(payload=request, action_id=request.action_id, cause_id=state.last_event_id),),
        )
        self.fault("model_requested")
        if isinstance(self.model, AuditedModelGateway):
            await self._audited_propose(self.model, request)
            return
        try:
            proposal = await asyncio.wait_for(
                self.model.propose(self.context, self.snapshot(), request),
                self.context.config.model_timeout_seconds,
            )
            require(isinstance(proposal, ActionProposal), "Invalid model proposal")
        except asyncio.CancelledError:
            raise
        except Exception:
            self.finish(
                Failure(
                    code=ErrorCode.MODEL_ERROR,
                    message="Model response unavailable; usage may be unknown.",
                )
            )
            return
        state = self.state
        self.write(
            f"proposal/{step}",
            (
                Fact(
                    payload=proposal,
                    action_id=request.action_id,
                    cause_id=state.actions[-1].request_event_id,
                ),
            ),
        )
        self.fault("proposal_stored")

    def model_outcome(self, outcome: ModelOutcome) -> None:
        action = self.state.actions[-1]
        self.write(
            f"model-outcome/{action.action_id}",
            (
                Fact(
                    payload=outcome,
                    action_id=action.action_id,
                    cause_id=action.model_prepared_event_id or action.request_event_id,
                ),
            ),
        )
        if self.context.prompt_version == "xskill-tir/v3":
            self.fault("model_outcome_stored")

    async def _audited_propose(self, model: AuditedModelGateway, request: ModelRequested) -> None:
        started = time.perf_counter()
        try:
            prepared = model.prepare(self.context, self.snapshot(), request)
        except StoreError:
            raise
        except Exception:
            self.model_outcome(
                ModelOutcome(
                    status=ModelStatus.PREFLIGHT_ERROR,
                    request_may_have_been_sent=False,
                    elapsed_ms=int((time.perf_counter() - started) * 1000),
                )
            )
            self.finish(Failure(code=ErrorCode.INVALID_INPUT, message="Model preflight failed."))
            return
        self.write(
            f"model-prepared/{request.action_id}",
            (
                Fact(
                    payload=prepared.record,
                    action_id=request.action_id,
                    cause_id=self.state.actions[-1].request_event_id,
                ),
            ),
        )
        self.fault("model_prepared")
        cancelled = False
        task = asyncio.current_task()
        cancellations = task.cancelling() if task is not None else 0
        call_started = time.perf_counter()
        deadline = asyncio.timeout(self.context.config.model_timeout_seconds)
        try:
            async with deadline:
                reply = await model.complete(self.context, self.snapshot(), request, prepared)
            require(isinstance(reply, ModelReply), "Invalid model reply")
            require(
                (reply.outcome.status is ModelStatus.SUCCEEDED) == (reply.proposal is not None),
                "Invalid model reply status",
            )
        except (TimeoutError, asyncio.CancelledError) as error:
            cancelled = isinstance(error, asyncio.CancelledError)
            reply = ModelReply(
                ModelOutcome(
                    status=ModelStatus.CANCELLED if cancelled else ModelStatus.TIMEOUT,
                    request_may_have_been_sent=True,
                    elapsed_ms=int((time.perf_counter() - started) * 1000),
                )
            )
        except Exception:
            reply = ModelReply(
                ModelOutcome(
                    status=ModelStatus.TRANSPORT_ERROR,
                    request_may_have_been_sent=True,
                    elapsed_ms=int((time.perf_counter() - started) * 1000),
                )
            )
        cancelled = cancelled or (task is not None and task.cancelling() > cancellations)
        if (
            cancelled
            or deadline.expired()
            or time.perf_counter() - call_started >= self.context.config.model_timeout_seconds
        ):
            # A gateway may swallow cancellation and return a late response.
            # Keep any known billing facts, but never commit its late proposal.
            outcome = reply.outcome
            if isinstance(outcome, ClassifiedModelOutcome):
                outcome = replace(outcome, response_class="not_eligible")
            reply = ModelReply(
                replace(
                    outcome,
                    status=ModelStatus.CANCELLED if cancelled else ModelStatus.TIMEOUT,
                    request_may_have_been_sent=True,
                    elapsed_ms=max(
                        reply.outcome.elapsed_ms or 0,
                        int((time.perf_counter() - started) * 1000),
                    ),
                )
            )
        self.fault("model_returned")
        if reply.proposal is None:
            self.model_outcome(reply.outcome)
            if can_empty_feedback(self.state):
                self.handle_empty_response()
                return
            self.finish(
                Failure(
                    code=ErrorCode.TIMEOUT
                    if reply.outcome.status is ModelStatus.TIMEOUT
                    else ErrorCode.MODEL_ERROR,
                    message=f"Model call failed: {reply.outcome.status.value}; see recorded usage.",
                )
            )
            if cancelled:
                raise asyncio.CancelledError
            return
        action = self.state.actions[-1]
        self.write(
            f"proposal/{request.step}",
            (
                Fact(
                    payload=reply.proposal,
                    action_id=request.action_id,
                    cause_id=action.request_event_id,
                ),
                Fact(
                    payload=reply.outcome,
                    action_id=request.action_id,
                    cause_id=action.model_prepared_event_id,
                ),
            ),
        )
        self.fault("proposal_stored")

    def decide(self) -> None:
        state, action = self.state, self.state.actions[-1]
        proposal = action.proposal
        if proposal is None:
            raise ContractError("Missing proposal")
        common = proposal_error(self.context, proposal)
        errors = tuple(
            common or self.tools.validate(self.context, call)
            for call in proposal.message.tool_calls
        )
        failure = common or next((error for error in errors if error is not None), None)
        if failure:
            rejection = ActionRejected(
                proposal_id=proposal.proposal_id,
                error=failure,
                call_results=tuple(
                    ToolResult(
                        call_id=call.call_id,
                        status=ToolStatus.REJECTED if error else ToolStatus.SKIPPED,
                        error=error
                        or Failure(code=ErrorCode.BATCH_REJECTED, message="Batch rejected."),
                    )
                    for call, error in zip(proposal.message.tool_calls, errors, strict=True)
                ),
            )
            self.write(
                f"reject/{proposal.proposal_id}",
                (
                    Fact(
                        payload=rejection,
                        action_id=action.action_id,
                        cause_id=action.proposal_event_id,
                    ),
                ),
            )
            self.fault("proposal_rejected")
            self.handle_rejection()
            return
        policies = tuple(
            self.tools.policy(self.context, call) for call in proposal.message.tool_calls
        )
        command = DefaultAutoController().decide(self.context, self.snapshot(), proposal)
        answer = parse_final(proposal.message.text)
        decision = Decision(command=command, policies=policies, final_answer=answer)
        label = f"decision/{proposal.proposal_id}"
        facts: tuple[Fact, ...] = (
            Fact(payload=decision, action_id=action.action_id, cause_id=action.proposal_event_id),
        )
        if answer is not None:
            receipt_id = event_identity(self.command_id(label))
            result = RolloutResult(
                run_id=self.context.run_id,
                status=RunStatus.COMPLETED,
                steps=state.step,
                tool_executions=state.executions,
                final_answer=answer,
                final_commit_event_id=receipt_id,
            )
            facts += (Fact(payload=RunFinished(result=result), cause_id=receipt_id),)
        self.write(label, facts)
        self.fault("decision_stored")

    def handle_rejection(self) -> None:
        state = self.state
        action = state.actions[-1]
        rejection = action.rejection
        require(rejection is not None, "Missing proposal rejection")
        if rejection is None:
            raise ContractError("Missing proposal rejection")
        if not can_feedback(state):
            self.finish(rejection.error)
            return
        self.write(
            f"proposal-feedback/{rejection.proposal_id}",
            (
                Fact(
                    payload=ProposalFeedback(proposal_id=rejection.proposal_id),
                    action_id=action.action_id,
                    cause_id=action.rejection_event_id,
                ),
            ),
        )
        self.fault("proposal_feedback_stored")

    def handle_empty_response(self) -> None:
        state = self.state
        require(can_empty_feedback(state), "Empty response is not eligible for correction")
        action = state.actions[-1]
        self.write(
            f"empty-response-feedback/{action.action_id}",
            (
                Fact(
                    payload=EmptyResponseFeedback(outcome_event_id=state.last_event_id),
                    action_id=action.action_id,
                    cause_id=state.last_event_id,
                ),
            ),
        )
        self.fault("empty_response_feedback_stored")

    def unknown(self, call: CallView, reason: str) -> None:
        action = self.state.actions[-1]
        attempt = call.attempts[-1]
        self.write(
            f"unknown/{attempt.attempt_id}",
            (
                Fact(
                    payload=OutcomeUnknown(
                        call_id=call.call.call_id, attempt_id=attempt.attempt_id, reason=reason
                    ),
                    action_id=action.action_id,
                    cause_id=attempt.start_event_id,
                ),
            ),
        )

    async def execute(self, call: CallView) -> None:
        if not self.tools.compatible(call.policy):
            raise StoreError("adapter_changed")
        state, action = self.state, self.state.actions[-1]
        if self.store.owner is None:
            raise StoreError("read_only")
        attempt_id = uuid5(call.call.call_id, f"attempt/{len(call.attempts) + 1}")
        self.write(
            f"start/{attempt_id}",
            (
                Fact(
                    payload=AttemptStarted(
                        call_id=call.call.call_id,
                        attempt_id=attempt_id,
                        owner_id=self.store.owner.owner_id,
                    ),
                    action_id=action.action_id,
                    cause_id=call.retry_event_id or action.commit_event_id,
                ),
            ),
            state.seq,
        )
        self.fault("execution_started")
        task = asyncio.create_task(
            self.tools.execute(self.context, call.call, call.policy, attempt_id)
        )
        self.tasks[attempt_id] = task

        def completed(done_task: asyncio.Task[ToolResult]) -> None:
            self.tasks.pop(attempt_id, None)
            if not done_task.cancelled():
                done_task.exception()

        task.add_done_callback(completed)
        current_call = next(
            c for c in self.state.actions[-1].calls if c.call.call_id == call.call.call_id
        )
        try:
            done, _ = await asyncio.wait((task,), timeout=self.context.config.tool_timeout_seconds)
        except asyncio.CancelledError:
            task.cancel()
            self.unknown(current_call, "interrupted")
            raise
        if not done:
            task.cancel()
            self.unknown(current_call, "timeout")
            return
        try:
            output = task.result()
            require(
                isinstance(output, ToolResult)
                and output.call_id == call.call.call_id
                and output.status in {ToolStatus.SUCCEEDED, ToolStatus.FAILED},
                "Invalid tool output",
            )
        except (Exception, asyncio.CancelledError):
            self.unknown(current_call, "adapter_error")
            return
        self.fault("tool_returned")
        # A write failure propagates; it must never become a fabricated tool failure.
        self.write(
            f"result/{attempt_id}",
            (
                Fact(
                    payload=AttemptCompleted(attempt_id=attempt_id, result=output),
                    action_id=action.action_id,
                    cause_id=current_call.attempts[-1].start_event_id,
                ),
            ),
        )
        self.fault("result_stored")

    def _query_unknown(self, call: CallView, detail: str) -> QueryEvidence:
        return QueryEvidence(
            status=QueryStatus.UNKNOWN,
            adapter=call.policy.adapter,
            adapter_version=call.policy.adapter_version,
            detail=detail,
        )

    async def recover_call(self, call: CallView) -> bool:
        action = self.state.actions[-1]
        attempt = call.attempts[-1]
        if (
            self.store.active(attempt.attempt_id)
            or self.store.query_active(call.call.call_id)
            or not self.tools.compatible(call.policy)
        ):
            return False
        if call.pending_query is not None:
            evidence = self._query_unknown(call, "Earlier query response unavailable.")
            query_id, query_event = call.pending_query, call.pending_query_event
        else:
            if len(call.query_ids) >= 3 or call.query_seconds + 3.0 > 10:
                return False
            query_id = uuid5(call.call.call_id, f"query/{len(call.query_ids) + 1}")
            label = f"query/{query_id}"
            self.write(
                label,
                (
                    Fact(
                        payload=QueryRequested(
                            call_id=call.call.call_id, query_id=query_id, reserved_seconds=3.0
                        ),
                        action_id=action.action_id,
                        cause_id=attempt.unknown_event_id,
                    ),
                ),
            )
            query_event = event_identity(self.command_id(label))
            self.fault("query_requested")
            self.store.begin_query(call.call.call_id)
            query_task = asyncio.create_task(
                self.tools.query(self.context, call.call, call.policy, attempt.attempt_id, query_id)
            )
            self.query_tasks[query_id] = query_task

            def query_done(task: asyncio.Task[QueryEvidence]) -> None:
                self.store.end_query(call.call.call_id)
                self.query_tasks.pop(query_id, None)
                if not task.cancelled():
                    task.exception()

            query_task.add_done_callback(query_done)
            try:
                done, _ = await asyncio.wait((query_task,), timeout=3.0)
                if not done:
                    query_task.cancel()
                    evidence = self._query_unknown(call, "Query deadline exhausted.")
                else:
                    evidence = query_task.result()
                require(isinstance(evidence, QueryEvidence), "Invalid query result")
            except asyncio.CancelledError:
                query_task.cancel()
                raise
            except Exception:
                evidence = self._query_unknown(call, "Query response unavailable.")
            self.fault("query_returned")
        self.write(
            f"query-result/{query_id}",
            (
                Fact(
                    payload=ReconciliationRecorded(
                        call_id=call.call.call_id, query_id=query_id, evidence=evidence
                    ),
                    action_id=action.action_id,
                    cause_id=query_event,
                ),
            ),
        )
        if evidence.result is not None:
            return True
        if self.store.query_active(call.call.call_id):
            return False
        safe = call.policy.recovery is RecoveryKind.READ_ONLY
        if call.policy.recovery is RecoveryKind.IDEMPOTENT:
            safe = call.policy.valid_until is not None and call.policy.valid_until > datetime.now(
                UTC
            )
        if call.policy.recovery is RecoveryKind.UNCONFIRMED:
            safe = evidence.status is QueryStatus.NOT_EXECUTED and call.policy.session_ref is None
        if (
            not safe
            or call.policy.session_ref is not None
            or len(call.attempts) >= 2
            or evidence.status not in {QueryStatus.UNKNOWN, QueryStatus.NOT_EXECUTED}
        ):
            return False
        self.write(
            f"retry/{attempt.attempt_id}",
            (
                Fact(
                    payload=RetryAuthorized(
                        call_id=call.call.call_id, previous_attempt_id=attempt.attempt_id
                    ),
                    action_id=action.action_id,
                    cause_id=attempt.unknown_event_id,
                ),
            ),
        )
        return True

    async def run(self, *, recover: bool = False) -> RunState:
        with self.store.claim_run(self.context.run_id):
            self.start()
            while True:
                state = self.state
                if self.store.is_quarantined(self.context.run_id):
                    raise StoreError("restore_quarantined")
                if state.result is not None:
                    return state
                if (
                    not state.actions
                    or state.actions[-1].observation_event_id is not None
                    or state.actions[-1].feedback_event_id is not None
                ):
                    if state.step >= self.context.config.max_steps:
                        self.finish(
                            Failure(
                                code=ErrorCode.MAX_STEPS, message="Model step budget exhausted."
                            )
                        )
                    else:
                        await self.propose()
                    continue
                action = state.actions[-1]
                if action.proposal is None:
                    if can_empty_feedback(state):
                        # A committed known-empty receipt needs only its local
                        # correction event after a crash, never a duplicate send.
                        self.handle_empty_response()
                        continue
                    if action.model_prepared is not None and action.model_outcome is None:
                        self.model_outcome(
                            ModelOutcome(
                                status=ModelStatus.INTERRUPTED,
                                request_may_have_been_sent=True,
                                elapsed_ms=None,
                            )
                        )
                    outcome = self.state.actions[-1].model_outcome
                    self.finish(
                        Failure(
                            code=ErrorCode.TIMEOUT
                            if isinstance(outcome, ClassifiedModelOutcome)
                            and outcome.status is ModelStatus.TIMEOUT
                            else ErrorCode.MODEL_ERROR,
                            message=(
                                f"Model call failed: {outcome.status.value}; see recorded usage."
                                if isinstance(outcome, ClassifiedModelOutcome)
                                else "Interrupted model response and usage are unknown; request not resent."
                            ),
                        )
                    )
                    continue
                if action.rejection is not None:
                    self.handle_rejection()
                    continue
                if action.decision is None:
                    self.decide()
                    continue
                unresolved = next((c for c in action.calls if c.result is None), None)
                if unresolved is None:
                    result_ids = tuple(
                        c.result_event_id for c in action.calls if c.result_event_id is not None
                    )
                    self.write(
                        f"observation/{action.action_id}",
                        (
                            Fact(
                                payload=Observation(result_event_ids=result_ids),
                                action_id=action.action_id,
                                cause_id=state.last_event_id,
                            ),
                        ),
                    )
                    self.fault("observation_stored")
                    continue
                if unresolved.attempts and unresolved.retry_event_id is None:
                    attempt = unresolved.attempts[-1]
                    if attempt.unknown_event_id is None:
                        self.unknown(unresolved, "interrupted")
                        continue
                    if not recover or not await self.recover_call(unresolved):
                        return self.state
                    continue
                if any(
                    c.result is not None
                    and c.result.status in {ToolStatus.FAILED, ToolStatus.SKIPPED}
                    for c in action.calls
                ):
                    result = ToolResult(
                        call_id=unresolved.call.call_id,
                        status=ToolStatus.SKIPPED,
                        error=Failure(
                            code=ErrorCode.PREVIOUS_CALL_FAILED, message="Earlier call failed."
                        ),
                    )
                    self.write(
                        f"skip/{unresolved.call.call_id}",
                        (
                            Fact(
                                payload=CallSkipped(result=result),
                                action_id=action.action_id,
                                cause_id=action.commit_event_id,
                            ),
                        ),
                    )
                    continue
                await self.execute(unresolved)

    def pending_tasks(self) -> tuple[asyncio.Task[object], ...]:
        """Observe work still using this run's capacity, including late query responses."""
        return tuple(
            task for task in (*self.tasks.values(), *self.query_tasks.values()) if not task.done()
        )

    async def drain(self, timeout: float = 1.0) -> bool:
        # A just-completed task may still have its query/execution cleanup callback queued.
        # Waiting on registered tasks also flushes that callback before declaring quiescence.
        tasks = (*self.tasks.values(), *self.query_tasks.values())
        if not tasks:
            return True
        _, pending = await asyncio.wait(tasks, timeout=timeout)
        for task in tasks:
            if task.done() and not task.cancelled():
                task.exception()
        return not pending
