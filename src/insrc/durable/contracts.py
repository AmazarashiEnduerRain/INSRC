"""Durable envelopes and recovery facts, reusing stable v1 value contracts."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import ClassVar
from uuid import UUID, uuid5

from insrc.domain.codec import Contract, require, to_json
from insrc.domain.contracts import (
    ActionCommit,
    ActionProposal,
    ActionRejected,
    ArtifactRef,
    FinalAnswer,
    Message,
    ModelRequested,
    Observation,
    RolloutResult,
    RunContext,
    RunFinished,
    RunStarted,
    ToolCall,
    ToolResult,
    ToolStatus,
)
from insrc.domain.hashing import sha256_text
from insrc.domain.model_io import (
    ClassifiedModelOutcome,
    KnowledgeModelPrepared,
    ModelOutcome,
    ModelPrepared,
    RetriedModelOutcome,
    RunStartedKnowledge,
)


class V2(Contract):
    schema_version: ClassVar[str] = "insrc.runtime/v2"


class RecoveryKind(StrEnum):
    READ_ONLY = "read_only"
    IDEMPOTENT = "provider_idempotent"
    UNCONFIRMED = "unconfirmed"


class QueryStatus(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    PENDING = "pending"
    NOT_EXECUTED = "not_executed"
    UNKNOWN = "unknown"


def utc(value: datetime) -> None:
    require(value.utcoffset() == timedelta(0), "UTC timestamp required")


def fingerprint(value: Contract) -> str:
    return sha256_text(to_json(value))


def event_identity(command_id: UUID, index: int = 0) -> UUID:
    return uuid5(command_id, f"event/{index}")


@dataclass(frozen=True, kw_only=True)
class StoreIdentity(V2):
    store_id: UUID
    generation: UUID


@dataclass(frozen=True, kw_only=True)
class CallPolicy(V2):
    call_id: UUID
    input_sha256: str
    adapter: str
    adapter_version: str
    recovery: RecoveryKind
    idempotency_key: str | None = None
    scope: str | None = None
    valid_until: datetime | None = None
    session_ref: str | None = None

    def validate(self) -> None:
        require(
            len(self.input_sha256) == 64
            and all(c in "0123456789abcdef" for c in self.input_sha256),
            "Invalid input fingerprint",
        )
        require(bool(self.adapter.strip() and self.adapter_version.strip()), "Missing adapter")
        if self.recovery is RecoveryKind.IDEMPOTENT:
            require(
                bool(self.idempotency_key and self.scope) and self.valid_until is not None,
                "Incomplete idempotency policy",
            )
        if self.valid_until is not None:
            utc(self.valid_until)

    def matches(self, call: ToolCall) -> bool:
        return self.call_id == call.call_id and self.input_sha256 == fingerprint(call)


@dataclass(frozen=True, kw_only=True)
class Decision(V2):
    command: ActionCommit
    policies: tuple[CallPolicy, ...] = ()
    final_answer: FinalAnswer | None = None


@dataclass(frozen=True, kw_only=True)
class AttemptStarted(V2):
    call_id: UUID
    attempt_id: UUID
    owner_id: UUID


@dataclass(frozen=True, kw_only=True)
class AttemptCompleted(V2):
    attempt_id: UUID
    result: ToolResult


@dataclass(frozen=True, kw_only=True)
class OutcomeUnknown(V2):
    call_id: UUID
    attempt_id: UUID
    reason: str

    def validate(self) -> None:
        require(
            self.reason in {"interrupted", "timeout", "adapter_error"}, "Invalid unknown reason"
        )


@dataclass(frozen=True, kw_only=True)
class QueryRequested(V2):
    call_id: UUID
    query_id: UUID
    reserved_seconds: float

    def validate(self) -> None:
        require(0 < self.reserved_seconds <= 10, "Invalid query reservation")


@dataclass(frozen=True, kw_only=True)
class QueryEvidence(V2):
    status: QueryStatus
    adapter: str
    adapter_version: str
    detail: str
    result: ToolResult | None = None

    def validate(self) -> None:
        require(bool(self.detail.strip()) and len(self.detail) <= 1024, "Invalid query evidence")
        require(bool(self.adapter and self.adapter_version), "Missing query source")
        resolved = self.status in {QueryStatus.SUCCEEDED, QueryStatus.FAILED}
        require(resolved == (self.result is not None), "Query result/status mismatch")
        if self.result is not None:
            expected = (
                ToolStatus.SUCCEEDED if self.status is QueryStatus.SUCCEEDED else ToolStatus.FAILED
            )
            require(self.result.status is expected, "Query result status mismatch")


@dataclass(frozen=True, kw_only=True)
class ReconciliationRecorded(V2):
    call_id: UUID
    query_id: UUID
    evidence: QueryEvidence


@dataclass(frozen=True, kw_only=True)
class RetryAuthorized(V2):
    call_id: UUID
    previous_attempt_id: UUID
    policy_version: str = "recovery/v1"


@dataclass(frozen=True, kw_only=True)
class CallSkipped(V2):
    result: ToolResult


@dataclass(frozen=True, kw_only=True)
class ProposalFeedback(V2):
    """A rejected proposal was explained to the model; no call was authorized."""

    schema_version: ClassVar[str] = "insrc.proposal-feedback/v1"
    proposal_id: UUID


@dataclass(frozen=True, kw_only=True)
class EmptyResponseFeedback(V2):
    """A known empty response was explained without inventing an actor proposal."""

    schema_version: ClassVar[str] = "insrc.actor-empty-feedback/v1"
    outcome_event_id: UUID
    policy_version: str = "known-empty-once/v1"

    def validate(self) -> None:
        require(self.policy_version == "known-empty-once/v1", "Unknown empty response policy")


Payload = (
    RunStarted
    | RunStartedKnowledge
    | ModelRequested
    | ActionProposal
    | ActionRejected
    | ProposalFeedback
    | EmptyResponseFeedback
    | Decision
    | AttemptStarted
    | AttemptCompleted
    | OutcomeUnknown
    | QueryRequested
    | ReconciliationRecorded
    | RetryAuthorized
    | CallSkipped
    | Observation
    | RunFinished
    | ModelPrepared
    | KnowledgeModelPrepared
    | ModelOutcome
    | RetriedModelOutcome
    | ClassifiedModelOutcome
)


@dataclass(frozen=True, kw_only=True)
class Fact(V2):
    payload: Payload
    action_id: UUID | None = None
    cause_id: UUID | None = None


@dataclass(frozen=True, kw_only=True)
class DurableEvent(V2):
    event_id: UUID
    run_id: UUID
    seq: int
    occurred_at: datetime
    fact: Fact

    def validate(self) -> None:
        require(self.seq > 0, "Invalid event sequence")
        utc(self.occurred_at)


@dataclass(frozen=True, kw_only=True)
class AppendCommand(V2):
    target: StoreIdentity
    command_id: UUID
    run_id: UUID
    kind: str
    expected_seq: int
    facts: tuple[Fact, ...]

    def validate(self) -> None:
        require(bool(self.kind.strip()), "Missing command kind")
        require(self.expected_seq >= 0 and bool(self.facts), "Invalid append position/facts")


@dataclass(frozen=True, kw_only=True)
class Receipt(V2):
    target: StoreIdentity
    command_id: UUID
    request_fingerprint: str
    run_id: UUID
    accepted: bool
    observed_seq: int
    event_ids: tuple[UUID, ...] = ()
    error: str | None = None

    def validate(self) -> None:
        require(self.observed_seq >= 0, "Invalid receipt sequence")
        require(
            len(self.request_fingerprint) == 64
            and all(c in "0123456789abcdef" for c in self.request_fingerprint),
            "Invalid receipt fingerprint",
        )
        require(len(set(self.event_ids)) == len(self.event_ids), "Duplicate receipt event")
        require(self.error is None or bool(self.error.strip()), "Missing rejection reason")
        require(self.accepted == (self.error is None), "Invalid receipt outcome")
        require(self.accepted == bool(self.event_ids), "Invalid receipt event range")


@dataclass(frozen=True, kw_only=True)
class AttemptView(V2):
    attempt_id: UUID
    owner_id: UUID
    start_event_id: UUID
    unknown_event_id: UUID | None = None


@dataclass(frozen=True, kw_only=True)
class CallView(V2):
    call: ToolCall
    policy: CallPolicy
    attempts: tuple[AttemptView, ...] = ()
    result: ToolResult | None = None
    result_event_id: UUID | None = None
    query_ids: tuple[UUID, ...] = ()
    query_seconds: float = 0.0
    pending_query: UUID | None = None
    pending_query_event: UUID | None = None
    last_evidence: QueryEvidence | None = None
    retry_event_id: UUID | None = None


@dataclass(frozen=True, kw_only=True)
class DurableActionView(V2):
    schema_version: ClassVar[str] = "insrc.runtime.projection/v5"
    action_id: UUID
    request: ModelRequested
    request_event_id: UUID
    proposal: ActionProposal | None = None
    proposal_event_id: UUID | None = None
    decision: Decision | None = None
    commit_event_id: UUID | None = None
    rejection: ActionRejected | None = None
    rejection_event_id: UUID | None = None
    feedback_event_id: UUID | None = None
    calls: tuple[CallView, ...] = ()
    observation_event_id: UUID | None = None
    model_prepared: ModelPrepared | KnowledgeModelPrepared | None = None
    model_prepared_event_id: UUID | None = None
    model_outcome: ModelOutcome | RetriedModelOutcome | ClassifiedModelOutcome | None = None


@dataclass(frozen=True, kw_only=True)
class RunState(V2):
    schema_version: ClassVar[str] = "insrc.runtime.projection/v5"
    context: RunContext
    seq: int
    last_event_id: UUID
    step: int
    messages: tuple[Message, ...]
    actions: tuple[DurableActionView, ...] = ()
    result: RolloutResult | None = None
    reading: ArtifactRef | None = None

    @property
    def blocked(self) -> bool:
        return any(
            call.result is None
            and bool(call.attempts)
            and call.attempts[-1].unknown_event_id is not None
            for action in self.actions
            for call in action.calls
        )

    @property
    def status(self) -> str:
        return (
            self.result.status.value
            if self.result
            else ("recovery_blocked" if self.blocked else "running")
        )

    @property
    def executions(self) -> int:
        return sum(len(call.attempts) for action in self.actions for call in action.calls)


@dataclass(frozen=True, kw_only=True)
class EventCursor(V2):
    target: StoreIdentity
    run_id: UUID
    through_seq: int
    after_seq: int

    def validate(self) -> None:
        require(0 <= self.after_seq <= self.through_seq, "Invalid event cursor")


@dataclass(frozen=True, kw_only=True)
class EventPage(V2):
    events: tuple[DurableEvent, ...]
    cursor: EventCursor
    has_more: bool
