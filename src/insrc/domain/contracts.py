"""Consumer-owned values; no provider objects, paths, image bytes or I/O."""

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from uuid import UUID

from insrc.domain.codec import Contract, require


class ErrorCode(StrEnum):
    INVALID_INPUT = "invalid_input"
    INVALID_RESPONSE = "invalid_response"
    INVALID_ARGUMENTS = "invalid_arguments"
    TOOL_NOT_ALLOWED = "tool_not_allowed"
    BATCH_REJECTED = "batch_rejected"
    MODEL_ERROR = "model_error"
    TOOL_ERROR = "tool_error"
    TIMEOUT = "timeout"
    PREVIOUS_CALL_FAILED = "previous_call_failed"
    MAX_STEPS = "max_steps"


class Role(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ToolStatus(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    REJECTED = "rejected"


class RunStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


def nonempty(text: str) -> None:
    require(bool(text.strip()), "Empty required text")


@dataclass(frozen=True, kw_only=True)
class Failure(Contract):
    code: ErrorCode
    message: str

    def validate(self) -> None:
        nonempty(self.message)


@dataclass(frozen=True, kw_only=True)
class ArtifactRef(Contract):
    artifact_id: UUID
    run_id: UUID
    action_id: UUID | None
    sha256: str
    media_type: str
    byte_size: int
    width: int | None = None
    height: int | None = None

    def validate(self) -> None:
        require(re.fullmatch(r"[0-9a-f]{64}", self.sha256) is not None, "Invalid content hash")
        require(self.byte_size > 0, "Invalid artifact size")
        require(
            re.fullmatch(r"[a-z]+/[a-z0-9.+-]+", self.media_type) is not None, "Invalid media type"
        )
        if self.media_type.startswith("image/"):
            require(
                self.width is not None
                and self.width > 0
                and self.height is not None
                and self.height > 0,
                "Missing image dimensions",
            )
        else:
            require(self.width is None and self.height is None, "Dimensions on non-image artifact")


@dataclass(frozen=True, kw_only=True)
class ToolCall(Contract):
    call_id: UUID
    name: str
    arguments_json: str

    def validate(self) -> None:
        nonempty(self.name)


@dataclass(frozen=True, kw_only=True)
class Message(Contract):
    message_id: UUID
    role: Role
    text: str
    images: tuple[ArtifactRef, ...] = ()
    tool_calls: tuple[ToolCall, ...] = ()
    action_id: UUID | None = None
    tool_call_id: UUID | None = None

    def validate(self) -> None:
        require(
            len({image.artifact_id for image in self.images}) == len(self.images),
            "Duplicate image identity",
        )
        require(
            all(image.media_type.startswith("image/") for image in self.images),
            "Non-image in visual input",
        )
        require(
            len({call.call_id for call in self.tool_calls}) == len(self.tool_calls),
            "Duplicate tool call identity",
        )
        if self.role is Role.USER:
            require(bool(self.text.strip() or self.images), "Empty user input")
            require(
                self.action_id is None and self.tool_call_id is None and not self.tool_calls,
                "User message cannot impersonate an action",
            )
        else:
            require(self.action_id is not None, "Missing message action identity")
            if self.role is Role.TOOL:
                require(
                    self.tool_call_id is not None and not self.tool_calls,
                    "Invalid tool message attribution",
                )
            else:
                require(self.tool_call_id is None, "Assistant has a tool result identity")


@dataclass(frozen=True, kw_only=True)
class RunConfig(Contract):
    max_steps: int = 8
    max_tool_calls: int = 8
    model_timeout_seconds: float = 1.0
    tool_timeout_seconds: float = 1.0
    allowed_tools: tuple[str, ...] = ("sum",)

    def validate(self) -> None:
        require(self.max_steps > 0 and self.max_tool_calls > 0, "Invalid step/call budget")
        require(self.model_timeout_seconds > 0 and self.tool_timeout_seconds > 0, "Invalid timeout")
        require(len(set(self.allowed_tools)) == len(self.allowed_tools), "Duplicate allowed tool")
        for name in self.allowed_tools:
            nonempty(name)


@dataclass(frozen=True, kw_only=True)
class RunContext(Contract):
    run_id: UUID
    external_task_id: str
    input: Message
    config: RunConfig
    model_id: str
    model_version: str
    prompt_version: str

    def validate(self) -> None:
        for text in (self.external_task_id, self.model_id, self.model_version, self.prompt_version):
            nonempty(text)
        require(self.input.role is Role.USER, "Run input must be a user message")
        require(
            all(
                image.run_id == self.run_id and image.action_id is None
                for image in self.input.images
            ),
            "Invalid input image ownership",
        )


@dataclass(frozen=True, kw_only=True)
class ModelRequested(Contract):
    action_id: UUID
    proposal_id: UUID
    step: int

    def validate(self) -> None:
        require(self.step > 0, "Invalid step")


@dataclass(frozen=True, kw_only=True)
class ActionProposal(Contract):
    run_id: UUID
    action_id: UUID
    proposal_id: UUID
    step: int
    based_on_seq: int
    message: Message

    def validate(self) -> None:
        require(self.step > 0 and self.based_on_seq > 0, "Invalid proposal position")
        require(
            self.message.role is Role.ASSISTANT and self.message.action_id == self.action_id,
            "Invalid proposal message ownership",
        )


@dataclass(frozen=True, kw_only=True)
class ActionCommit(Contract):
    command_id: UUID
    run_id: UUID
    action_id: UUID
    proposal_id: UUID
    expected_seq: int

    def validate(self) -> None:
        require(self.expected_seq > 0, "Invalid expected sequence")


@dataclass(frozen=True, kw_only=True)
class FinalAnswer(Contract):
    text: str

    def validate(self) -> None:
        nonempty(self.text)


@dataclass(frozen=True, kw_only=True)
class ActionCommitted(Contract):
    command: ActionCommit
    final_answer: FinalAnswer | None = None


@dataclass(frozen=True, kw_only=True)
class ToolResult(Contract):
    call_id: UUID
    status: ToolStatus
    text: str = ""
    artifacts: tuple[ArtifactRef, ...] = ()
    error: Failure | None = None

    def validate(self) -> None:
        require(
            (self.status is ToolStatus.SUCCEEDED) == (self.error is None),
            "Tool result status/error mismatch",
        )
        if self.status is not ToolStatus.SUCCEEDED:
            require(
                not self.text and not self.artifacts, "Failed result cannot carry success output"
            )
        require(
            len({ref.artifact_id for ref in self.artifacts}) == len(self.artifacts),
            "Duplicate result artifact",
        )


@dataclass(frozen=True, kw_only=True)
class ActionRejected(Contract):
    proposal_id: UUID
    error: Failure
    call_results: tuple[ToolResult, ...] = ()


@dataclass(frozen=True, kw_only=True)
class ToolStarted(Contract):
    call_id: UUID


@dataclass(frozen=True, kw_only=True)
class ToolCompleted(Contract):
    result: ToolResult


@dataclass(frozen=True, kw_only=True)
class Observation(Contract):
    result_event_ids: tuple[UUID, ...]


@dataclass(frozen=True, kw_only=True)
class RolloutResult(Contract):
    run_id: UUID
    status: RunStatus
    steps: int
    tool_executions: int
    final_answer: FinalAnswer | None = None
    final_commit_event_id: UUID | None = None
    error: Failure | None = None

    def validate(self) -> None:
        require(self.steps >= 0 and self.tool_executions >= 0, "Invalid counters")
        require(self.status is not RunStatus.RUNNING, "Result must be terminal")
        if self.status is RunStatus.COMPLETED:
            require(
                self.final_answer is not None
                and self.final_commit_event_id is not None
                and self.error is None,
                "Completion requires a final commit",
            )
        else:
            require(
                self.error is not None
                and self.final_answer is None
                and self.final_commit_event_id is None,
                "Failed run cannot recover an old answer",
            )


@dataclass(frozen=True, kw_only=True)
class RunStarted(Contract):
    context: RunContext


@dataclass(frozen=True, kw_only=True)
class RunFinished(Contract):
    result: RolloutResult


EventPayload = (
    RunStarted
    | ModelRequested
    | ActionProposal
    | ActionRejected
    | ActionCommitted
    | ToolStarted
    | ToolCompleted
    | Observation
    | RunFinished
)


@dataclass(frozen=True, kw_only=True)
class RolloutEvent(Contract):
    event_id: UUID
    run_id: UUID
    seq: int
    occurred_at: datetime
    causation_id: UUID | None
    action_id: UUID | None
    payload: EventPayload

    def validate(self) -> None:
        require(self.seq > 0, "Invalid event sequence")
        require(
            self.occurred_at.utcoffset() == timedelta(0), "Event timestamp must have UTC offset"
        )


@dataclass(frozen=True, kw_only=True)
class StateSnapshot(Contract):
    run_id: UUID
    seq: int
    step: int
    status: RunStatus
    messages: tuple[Message, ...]

    def validate(self) -> None:
        require(self.seq > 0 and self.step >= 0, "Invalid snapshot position")
        require(
            bool(self.messages) and self.messages[0].role is Role.USER, "Missing snapshot input"
        )
        require(
            len({message.message_id for message in self.messages}) == len(self.messages),
            "Duplicate snapshot message identity",
        )
        require(
            all(
                image.run_id == self.run_id for message in self.messages for image in message.images
            ),
            "Foreign image in snapshot",
        )


@dataclass(frozen=True, kw_only=True)
class ActionNodeView(Contract):
    action_id: UUID
    request: ModelRequested
    proposal: ActionProposal | None = None
    proposal_event_id: UUID | None = None
    commit_event: RolloutEvent | None = None
    rejection: ActionRejected | None = None
    started_calls: tuple[UUID, ...] = ()
    results: tuple[ToolResult, ...] = ()
    result_event_ids: tuple[UUID, ...] = ()
    observation_event_id: UUID | None = None

    def validate(self) -> None:
        require(self.action_id == self.request.action_id, "View/request action mismatch")
        if self.proposal is not None:
            require(
                self.proposal.action_id == self.action_id
                and self.proposal.proposal_id == self.request.proposal_id,
                "View/proposal identity mismatch",
            )
        require(
            (self.proposal is None) == (self.proposal_event_id is None),
            "Missing proposal event reference",
        )
        require(not (self.commit_event and self.rejection), "View both committed and rejected")
        if self.commit_event is not None:
            require(
                self.commit_event.action_id == self.action_id
                and isinstance(self.commit_event.payload, ActionCommitted)
                and self.proposal is not None,
                "Invalid view commit",
            )
        if self.rejection is not None:
            require(
                self.proposal is not None
                and self.rejection.proposal_id == self.request.proposal_id,
                "Invalid view rejection",
            )
        require(
            len(set(self.started_calls)) == len(self.started_calls), "Duplicate view call start"
        )
        require(
            len({item.call_id for item in self.results}) == len(self.results),
            "Duplicate view result",
        )
        if self.rejection is None:
            require(
                len(self.results) == len(self.result_event_ids), "Missing result event references"
            )
        if self.observation_event_id is not None:
            require(self.commit_event is not None, "Observation on uncommitted view")


def parse_final(text: str) -> FinalAnswer | None:
    """Last complete, case-sensitive answer tag; an empty final tag is not a fallback."""
    matches = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return FinalAnswer(text=matches[-1].strip()) if matches and matches[-1].strip() else None
