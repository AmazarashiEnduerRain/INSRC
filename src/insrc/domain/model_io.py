"""Provider-neutral audit facts for the model boundary; no raw response or credentials."""

from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar

from insrc.domain.codec import Contract, require, strict_json
from insrc.domain.contracts import ArtifactRef, RunStarted

READING_MEDIA_TYPE = "application/vnd.insrc.reading+json"
MAX_READING_ARTIFACT_BYTES = 3 * 1024 * 1024
MAX_INJECTION_BYTES = 256 * 1024


class ModelIO(Contract):
    schema_version: ClassVar[str] = "insrc.model-io/v1"


@dataclass(frozen=True, kw_only=True)
class ImageTransform(ModelIO):
    original: ArtifactRef
    processed: ArtifactRef
    recipe: str

    def validate(self) -> None:
        require(self.original.artifact_id != self.processed.artifact_id, "Image identity reused")
        require(self.original.run_id == self.processed.run_id, "Foreign image transform")
        require(
            self.original.media_type.startswith("image/")
            and self.processed.media_type.startswith("image/"),
            "Non-image transform",
        )
        require(bool(self.recipe) and len(self.recipe) <= 256, "Invalid image recipe")


@dataclass(frozen=True, kw_only=True)
class ModelPrepared(ModelIO):
    adapter: str
    adapter_version: str
    effective_config_json: str
    request_sha256: str
    request_bytes: int
    images: tuple[ImageTransform, ...] = ()

    def validate(self) -> None:
        require(bool(self.adapter and self.adapter_version), "Missing model adapter")
        require(type(strict_json(self.effective_config_json, 32768)) is dict, "Invalid config")
        require(
            len(self.request_sha256) == 64
            and all(c in "0123456789abcdef" for c in self.request_sha256),
            "Invalid request digest",
        )
        require(0 < self.request_bytes <= 32 * 1024 * 1024, "Invalid request size")
        require(len(self.images) <= 16, "Image request limit")


# 对于RunStarted类的继承更新。先前的旧有类后续考虑优化
@dataclass(frozen=True, kw_only=True)
class RunStartedKnowledge(RunStarted):
    schema_version: ClassVar[str] = "insrc.runtime-knowledge/v1"
    reading: ArtifactRef

    def validate(self) -> None:
        require(
            self.reading.run_id == self.context.run_id
            and self.reading.action_id is None
            and self.reading.media_type == READING_MEDIA_TYPE
            and self.reading.byte_size
            <= MAX_READING_ARTIFACT_BYTES,  # 目前的文件大小上限仍然是INSRC的工程设计
            "Invalid run knowledge binding",
        )


# 对于ModelPrepared类的继承更新。先前的旧有类后续考虑优化
@dataclass(frozen=True, kw_only=True)
class KnowledgeModelPrepared(ModelPrepared):
    schema_version: ClassVar[str] = "insrc.model-io/v2"
    reading: ArtifactRef
    selected_ids: tuple[str, ...]
    injection_sha256: str
    injection_bytes: int
    injection_recipe: str = "knowledge-json/v1"

    def validate(self) -> None:
        super().validate()
        require(
            self.reading.action_id is None
            and self.reading.media_type == READING_MEDIA_TYPE
            and self.reading.byte_size <= MAX_READING_ARTIFACT_BYTES,  # INSRC当前的工程级设置
            "Invalid prepared knowledge binding",
        )
        require(
            len(self.selected_ids) <= 128
            and len(set(self.selected_ids)) == len(self.selected_ids)
            and all(0 < len(value) <= 80 for value in self.selected_ids),
            "Invalid prepared knowledge selection",
        )
        require(
            len(self.injection_sha256) == 64
            and all(c in "0123456789abcdef" for c in self.injection_sha256),
            "Invalid injection digest",
        )
        require(0 <= self.injection_bytes <= MAX_INJECTION_BYTES, "Injection byte limit")
        require(self.injection_recipe == "knowledge-json/v1", "Unknown injection recipe")


class ModelStatus(StrEnum):
    SUCCEEDED = "succeeded"
    EMPTY = "empty"
    INVALID = "invalid_response"
    HTTP_ERROR = "http_error"
    TRANSPORT_ERROR = "transport_error"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"
    PREFLIGHT_ERROR = "preflight_error"


@dataclass(frozen=True, kw_only=True)
class ModelUsage(ModelIO):
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cached_input_tokens: int | None = None
    reasoning_output_tokens: int | None = None

    def validate(self) -> None:
        for value in (
            self.input_tokens,
            self.output_tokens,
            self.total_tokens,
            self.cached_input_tokens,
            self.reasoning_output_tokens,
        ):
            require(value is None or 0 <= value <= 10**12, "Invalid token count")


@dataclass(frozen=True, kw_only=True)
class ModelOutcome(ModelIO):
    status: ModelStatus
    request_may_have_been_sent: bool
    elapsed_ms: int | None
    usage: ModelUsage = ModelUsage()
    http_status: int | None = None
    finish_reason: str | None = None

    def validate(self) -> None:
        require(self.elapsed_ms is None or self.elapsed_ms >= 0, "Invalid model duration")
        require(self.http_status is None or 100 <= self.http_status <= 599, "Invalid HTTP status")
        require(
            self.finish_reason in {None, "stop", "tool_calls", "length", "content_filter", "other"},
            "Invalid finish reason",
        )
        if self.status is ModelStatus.PREFLIGHT_ERROR:
            require(not self.request_may_have_been_sent, "Preflight cannot send request")
        if self.status is ModelStatus.SUCCEEDED:
            require(self.request_may_have_been_sent, "Success needs a request")


@dataclass(frozen=True, kw_only=True)
class RetriedModelOutcome(ModelOutcome):
    """Usage covers the received response, not unobserved earlier requests."""

    schema_version: ClassVar[str] = "insrc.model-io/v2"
    transport_attempts: int
    usage_incomplete: bool

    def validate(self) -> None:
        super().validate()
        require(0 <= self.transport_attempts <= 3, "Transport attempt limit")
        require(
            self.transport_attempts > 0 or not self.request_may_have_been_sent,
            "Sent model request requires an attempt",
        )
        require(
            not self.usage_incomplete or self.request_may_have_been_sent,
            "Unknown billed usage requires a possible request",
        )


@dataclass(frozen=True, kw_only=True)
class ClassifiedModelOutcome(RetriedModelOutcome):
    """An explicit v3 classification, never inferred from an older EMPTY receipt."""

    schema_version: ClassVar[str] = "insrc.model-io/v3"
    response_class: str = "not_eligible"

    def validate(self) -> None:
        super().validate()
        require(
            self.response_class in {"not_eligible", "known_empty_stop"},
            "Unknown public-response classification",
        )
        if self.response_class == "known_empty_stop":
            require(
                self.status is ModelStatus.EMPTY
                and self.request_may_have_been_sent
                and self.http_status == 200
                and self.finish_reason == "stop"
                and self.transport_attempts == 1
                and not self.usage_incomplete,
                "Known empty response requires an unambiguous completed send",
            )
