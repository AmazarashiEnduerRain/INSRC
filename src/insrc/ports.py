"""Ports owned by the runtime consumer; implementations may be replaced independently."""

from typing import Protocol
from uuid import UUID

from insrc.domain.contracts import (
    ActionCommit,
    ActionProposal,
    Failure,
    ModelRequested,
    RolloutEvent,
    RunContext,
    StateSnapshot,
    ToolCall,
    ToolResult,
)


class ModelGateway(Protocol):
    async def propose(
        self, context: RunContext, state: StateSnapshot, request: ModelRequested
    ) -> ActionProposal: ...


class ToolGateway(Protocol):
    def validate(self, context: RunContext, call: ToolCall) -> Failure | None: ...

    async def execute(
        self, context: RunContext, receipt: RolloutEvent, call: ToolCall
    ) -> ToolResult: ...


class EventSink(Protocol):
    def read(self, run_id: UUID) -> tuple[RolloutEvent, ...]: ...

    def append(self, event: RolloutEvent) -> None: ...


class AutoController(Protocol):
    def decide(
        self, context: RunContext, state: StateSnapshot, proposal: ActionProposal
    ) -> ActionCommit: ...
