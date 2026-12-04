"""Versioned tool boundary; implementations must enter the store execution gate."""

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable
from uuid import UUID

from insrc.domain.contracts import (
    ActionProposal,
    Failure,
    ModelRequested,
    RunContext,
    StateSnapshot,
    ToolCall,
    ToolResult,
)
from insrc.domain.model_io import ModelOutcome, ModelPrepared
from insrc.durable.contracts import CallPolicy, QueryEvidence


@dataclass(frozen=True)
class PreparedCall:
    record: ModelPrepared
    body: bytes = field(repr=False)


@dataclass(frozen=True)
class ModelReply:
    outcome: ModelOutcome
    proposal: ActionProposal | None = None


@runtime_checkable
class AuditedModelGateway(Protocol):
    def prepare(
        self, context: RunContext, snapshot: StateSnapshot, request: ModelRequested
    ) -> PreparedCall: ...
    async def complete(
        self,
        context: RunContext,
        snapshot: StateSnapshot,
        request: ModelRequested,
        prepared: PreparedCall,
    ) -> ModelReply: ...


class DurableTools(Protocol):
    def validate(self, context: RunContext, call: ToolCall) -> Failure | None: ...
    def policy(self, context: RunContext, call: ToolCall) -> CallPolicy: ...
    def compatible(self, policy: CallPolicy) -> bool: ...
    async def execute(
        self, context: RunContext, call: ToolCall, policy: CallPolicy, attempt_id: UUID
    ) -> ToolResult: ...
    async def query(
        self,
        context: RunContext,
        call: ToolCall,
        policy: CallPolicy,
        attempt_id: UUID,
        query_id: UUID,
    ) -> QueryEvidence: ...
