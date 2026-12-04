"""Deterministic model scripts and integer addition; no eval, network or file access."""

import asyncio
from dataclasses import dataclass
from uuid import UUID, uuid5

from insrc.domain.codec import require, strict_json
from insrc.domain.contracts import (
    ActionCommit,
    ActionProposal,
    ErrorCode,
    Failure,
    Message,
    ModelRequested,
    Role,
    RolloutEvent,
    RunContext,
    StateSnapshot,
    ToolCall,
    ToolResult,
    ToolStatus,
)
from insrc.domain.projection import call_error, require_committed_call
from insrc.ports import EventSink


class DefaultAutoController:
    def decide(
        self, context: RunContext, state: StateSnapshot, proposal: ActionProposal
    ) -> ActionCommit:
        return ActionCommit(
            command_id=uuid5(proposal.proposal_id, "auto-commit/v1"),
            run_id=context.run_id,
            action_id=proposal.action_id,
            proposal_id=proposal.proposal_id,
            expected_seq=state.seq,
        )


@dataclass(frozen=True)
class Reply:
    text: str = ""
    calls: tuple[tuple[str, str], ...] = ()


def make_proposal(
    context: RunContext, state: StateSnapshot, request: ModelRequested, reply: Reply
) -> ActionProposal:
    calls = tuple(
        ToolCall(
            call_id=uuid5(request.proposal_id, f"call/{index}"), name=name, arguments_json=arguments
        )
        for index, (name, arguments) in enumerate(reply.calls)
    )
    return ActionProposal(
        run_id=context.run_id,
        action_id=request.action_id,
        proposal_id=request.proposal_id,
        step=request.step,
        based_on_seq=state.seq,
        message=Message(
            message_id=uuid5(request.proposal_id, "message"),
            role=Role.ASSISTANT,
            text=reply.text,
            tool_calls=calls,
            action_id=request.action_id,
        ),
    )


class ScriptedModel:
    def __init__(self, replies: tuple[Reply | Exception, ...], delay: float = 0.0) -> None:
        self.replies, self.delay = replies, delay
        self.calls = 0
        self.cancelled = False
        self.states: list[StateSnapshot] = []

    async def propose(
        self, context: RunContext, state: StateSnapshot, request: ModelRequested
    ) -> ActionProposal:
        index = self.calls
        self.calls += 1
        self.states.append(state)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        reply = self.replies[index]
        if isinstance(reply, Exception):
            raise reply
        return make_proposal(context, state, request, reply)


class SumModel:
    async def propose(
        self, context: RunContext, state: StateSnapshot, request: ModelRequested
    ) -> ActionProposal:
        if request.step == 1:
            reply = Reply(calls=(("sum", '{"a":20,"b":22}'),))
        else:
            require(state.messages[-1].role is Role.TOOL, "Expected actual tool observation")
            reply = Reply(text=f"<answer>{state.messages[-1].text}</answer>")
        return make_proposal(context, state, request, reply)


class FakeToolGateway:
    def __init__(
        self,
        events: EventSink,
        fail_on_call: int | None = None,
        delay_on_call: int | None = None,
        delay: float = 0.1,
    ) -> None:
        self.events, self.fail_on_call = events, fail_on_call
        self.delay_on_call, self.delay = delay_on_call, delay
        self.invocations: list[UUID] = []
        self.cancelled: list[UUID] = []

    def validate(self, context: RunContext, call: ToolCall) -> Failure | None:
        error = call_error(context, call)
        if error:
            return error
        if call.name != "sum":
            return Failure(
                code=ErrorCode.TOOL_NOT_ALLOWED, message="Fake gateway only implements sum."
            )
        arguments = strict_json(call.arguments_json)
        if set(arguments) != {"a", "b"} or any(
            type(arguments[key]) is not int for key in ("a", "b")
        ):
            return Failure(
                code=ErrorCode.INVALID_ARGUMENTS,
                message="Fake sum requires exactly two integer arguments: a and b.",
            )
        return None

    async def execute(
        self, context: RunContext, receipt: RolloutEvent, call: ToolCall
    ) -> ToolResult:
        require_committed_call(self.events.read(context.run_id), receipt, call)
        require(
            self.validate(context, call) is None, "Execution argument/allowlist validation failed"
        )
        require(call.call_id not in self.invocations, "Duplicate direct gateway execution")
        self.invocations.append(call.call_id)
        if self.delay_on_call == len(self.invocations):
            try:
                await asyncio.sleep(self.delay)
            except asyncio.CancelledError:
                self.cancelled.append(call.call_id)
                raise
        if self.fail_on_call == len(self.invocations):
            raise RuntimeError("Synthetic tool failure")
        arguments = strict_json(call.arguments_json)
        return ToolResult(
            call_id=call.call_id,
            status=ToolStatus.SUCCEEDED,
            text=str(arguments["a"] + arguments["b"]),
        )
