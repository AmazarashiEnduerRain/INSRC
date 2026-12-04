"""Single-run, in-memory orchestration. No persistence, workers or real side effects."""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from uuid import UUID, uuid5

from insrc.domain.codec import ContractError, require
from insrc.domain.contracts import (
    ActionCommit,
    ActionCommitted,
    ActionProposal,
    ActionRejected,
    ErrorCode,
    EventPayload,
    Failure,
    ModelRequested,
    Observation,
    RolloutEvent,
    RolloutResult,
    RunContext,
    RunFinished,
    RunStarted,
    RunStatus,
    ToolCompleted,
    ToolResult,
    ToolStarted,
    ToolStatus,
    parse_final,
)
from insrc.domain.projection import Projection, call_error, proposal_error, replay
from insrc.ports import AutoController, EventSink, ModelGateway, ToolGateway


class RunFailure(Exception):
    def __init__(self, failure: Failure) -> None:
        self.failure = failure
        super().__init__(failure.code.value)


class RolloutService:
    def __init__(
        self,
        context: RunContext,
        model: ModelGateway,
        tools: ToolGateway,
        events: EventSink,
        controller: AutoController,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.context, self.model, self.tools = context, model, tools
        self.events, self.controller = events, controller
        self.clock = clock or (lambda: datetime.now(UTC))

    @property
    def history(self) -> tuple[RolloutEvent, ...]:
        return self.events.read(self.context.run_id)

    @property
    def projection(self) -> Projection:
        projection = replay(self.history)
        require(projection.context == self.context, "Run ID reused with different input/config")
        return projection

    def _event(
        self, payload: EventPayload, action_id: UUID | None, cause: UUID | None
    ) -> RolloutEvent:
        seq = len(self.history) + 1
        return RolloutEvent(
            event_id=uuid5(self.context.run_id, f"event/{seq}"),
            run_id=self.context.run_id,
            seq=seq,
            occurred_at=self.clock(),
            action_id=action_id,
            causation_id=cause,
            payload=payload,
        )

    def _append(
        self, payload: EventPayload, action_id: UUID | None, cause: UUID | None
    ) -> RolloutEvent:
        event = self._event(payload, action_id, cause)
        self.events.append(event)
        return event

    def start(self) -> None:
        if self.history:
            require(
                self.projection.context == self.context, "Run ID reused with different input/config"
            )
        else:
            self._append(RunStarted(context=self.context), None, None)

    async def propose(self) -> ActionProposal:
        state = self.projection.snapshot
        request = ModelRequested(
            action_id=uuid5(self.context.run_id, f"action/{state.step + 1}"),
            proposal_id=uuid5(self.context.run_id, f"proposal/{state.step + 1}"),
            step=state.step + 1,
        )
        request_event = self._append(request, request.action_id, self.history[-1].event_id)
        try:
            proposal = await asyncio.wait_for(
                self.model.propose(self.context, self.projection.snapshot, request),
                timeout=self.context.config.model_timeout_seconds,
            )
        except TimeoutError:
            raise RunFailure(
                Failure(code=ErrorCode.TIMEOUT, message="Model request timed out.")
            ) from None
        except ContractError:
            raise RunFailure(
                Failure(
                    code=ErrorCode.INVALID_RESPONSE,
                    message="Model response violated the request contract.",
                )
            ) from None
        except Exception:
            raise RunFailure(
                Failure(code=ErrorCode.MODEL_ERROR, message="Model request failed.")
            ) from None
        try:
            require(isinstance(proposal, ActionProposal), "Invalid model response type")
            event = self._event(proposal, request.action_id, request_event.event_id)
            replay((*self.history, event))
        except ContractError:
            raise RunFailure(
                Failure(
                    code=ErrorCode.INVALID_RESPONSE,
                    message="Model response violated the request contract.",
                )
            ) from None
        self.events.append(event)
        return proposal

    def commit(self, command: ActionCommit) -> RolloutEvent:
        state = self.projection
        # A repeated command is a receipt lookup, even after the action/run finishes.
        for event in self.history:
            if isinstance(event.payload, ActionCommitted):
                if event.payload.command.command_id == command.command_id:
                    require(
                        event.payload.command == command, "Command ID reused with different payload"
                    )
                    return event
        require(state.result is None and bool(state.actions), "No active action")
        node = state.actions[-1]
        proposal = node.proposal
        require(
            proposal is not None and node.commit_event is None and node.rejection is None,
            "No undecided proposal",
        )
        if proposal is None:
            raise ContractError("Missing proposal")
        require(
            command.run_id == self.context.run_id
            and command.action_id == node.action_id
            and command.proposal_id == proposal.proposal_id
            and command.expected_seq == state.snapshot.seq,
            "Stale or foreign commit command",
        )
        global_error = proposal_error(self.context, proposal)
        errors: list[Failure | None] = []
        for call in proposal.message.tool_calls:
            error = global_error or call_error(self.context, call)
            if error is None:
                try:
                    error = self.tools.validate(self.context, call)
                    require(
                        error is None or isinstance(error, Failure), "Invalid validation response"
                    )
                except Exception:
                    error = Failure(code=ErrorCode.TOOL_ERROR, message="Tool validation failed.")
            errors.append(error)
        failure = global_error or next((error for error in errors if error is not None), None)
        if failure is not None:
            outputs = tuple(
                ToolResult(
                    call_id=call.call_id,
                    status=ToolStatus.REJECTED if error else ToolStatus.SKIPPED,
                    error=error
                    or Failure(
                        code=ErrorCode.BATCH_REJECTED, message="Another call invalidated the batch."
                    ),
                )
                for call, error in zip(proposal.message.tool_calls, errors, strict=True)
            )
            self._append(
                ActionRejected(
                    proposal_id=proposal.proposal_id, error=failure, call_results=outputs
                ),
                node.action_id,
                node.proposal_event_id,
            )
            raise RunFailure(failure)
        return self._append(
            ActionCommitted(command=command, final_answer=parse_final(proposal.message.text)),
            node.action_id,
            node.proposal_event_id,
        )

    async def execute(self, receipt: RolloutEvent) -> Observation:
        require(
            receipt in self.history and isinstance(receipt.payload, ActionCommitted),
            "Execution requires a recorded commit",
        )
        state = self.projection
        node = next((node for node in state.actions if node.commit_event == receipt), None)
        require(node is not None, "Commit belongs to another action")
        if node is None:
            raise ContractError("Unknown commit")
        if node.observation_event_id is not None:
            event = next(
                event for event in self.history if event.event_id == node.observation_event_id
            )
            if not isinstance(event.payload, Observation):
                raise ContractError("Invalid observation receipt")
            return event.payload
        require(
            node == state.actions[-1] and state.result is None and not node.started_calls,
            "Cannot restart unfinished or terminal execution",
        )
        if not isinstance(receipt.payload, ActionCommitted) or node.proposal is None:
            raise ContractError("Invalid commit")
        require(receipt.payload.final_answer is None, "Final answer has no tool execution")
        failed = False
        for call in node.proposal.message.tool_calls:
            if failed:
                output = ToolResult(
                    call_id=call.call_id,
                    status=ToolStatus.SKIPPED,
                    error=Failure(
                        code=ErrorCode.PREVIOUS_CALL_FAILED,
                        message="An earlier call failed; this call was not executed.",
                    ),
                )
                cause = receipt.event_id
            else:
                started = self._append(
                    ToolStarted(call_id=call.call_id), node.action_id, receipt.event_id
                )
                try:
                    output = await asyncio.wait_for(
                        self.tools.execute(self.context, receipt, call),
                        timeout=self.context.config.tool_timeout_seconds,
                    )
                    require(
                        isinstance(output, ToolResult)
                        and output.call_id == call.call_id
                        and output.status in {ToolStatus.SUCCEEDED, ToolStatus.FAILED},
                        "Invalid tool response",
                    )
                    # Validate attribution before allowing a bad adapter result into the log.
                    replay(
                        (
                            *self.history,
                            self._event(
                                ToolCompleted(result=output), node.action_id, started.event_id
                            ),
                        )
                    )
                except TimeoutError:
                    output = ToolResult(
                        call_id=call.call_id,
                        status=ToolStatus.FAILED,
                        error=Failure(code=ErrorCode.TIMEOUT, message="Tool call timed out."),
                    )
                except Exception:
                    output = ToolResult(
                        call_id=call.call_id,
                        status=ToolStatus.FAILED,
                        error=Failure(code=ErrorCode.TOOL_ERROR, message="Tool call failed."),
                    )
                cause = started.event_id
                failed = output.status is ToolStatus.FAILED
            self._append(ToolCompleted(result=output), node.action_id, cause)
        result_ids = self.projection.actions[-1].result_event_ids
        observation = Observation(result_event_ids=result_ids)
        self._append(observation, node.action_id, self.history[-1].event_id)
        return observation

    def _finish(self, failure: Failure | None = None) -> RolloutResult:
        state = self.projection
        receipt = state.actions[-1].commit_event if state.actions else None
        answer = (
            receipt.payload.final_answer
            if receipt and isinstance(receipt.payload, ActionCommitted)
            else None
        )
        result = RolloutResult(
            run_id=self.context.run_id,
            status=RunStatus.FAILED if failure else RunStatus.COMPLETED,
            steps=state.snapshot.step,
            tool_executions=sum(len(node.started_calls) for node in state.actions),
            final_answer=None if failure else answer,
            final_commit_event_id=None if failure or receipt is None else receipt.event_id,
            error=failure,
        )
        self._append(RunFinished(result=result), None, self.history[-1].event_id)
        return result

    async def run(self) -> RolloutResult:
        self.start()
        if self.projection.result is not None:
            return self.projection.result
        require(len(self.history) == 1, "Unfinished runs require future recovery support")
        while self.projection.snapshot.step < self.context.config.max_steps:
            try:
                proposal = await self.propose()
                command = self.controller.decide(self.context, self.projection.snapshot, proposal)
                receipt = self.commit(command)
            except RunFailure as error:
                return self._finish(error.failure)
            if (
                isinstance(receipt.payload, ActionCommitted)
                and receipt.payload.final_answer is not None
            ):
                return self._finish()
            await self.execute(receipt)
        return self._finish(
            Failure(code=ErrorCode.MAX_STEPS, message="Model step budget exhausted.")
        )
