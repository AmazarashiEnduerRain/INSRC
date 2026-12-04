"""Bounded job identity and evaluation records; ground truth never enters RunContext."""

import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import PurePosixPath, PureWindowsPath
from typing import ClassVar
from uuid import UUID, uuid5

from insrc.domain.codec import (
    Contract,
    ContractError,
    from_data,
    require,
    strict_json,
    to_data,
    to_json,
)
from insrc.domain.contracts import RolloutResult, RunConfig, RunContext, RunStatus
from insrc.domain.hashing import sha256_text
from insrc.durable.contracts import StoreIdentity
from insrc.evaluation.judge import (
    JudgeConfig,
    JudgeOutcome,
    JudgeRequest,
    RetriedJudgeOutcome,
    RetryingJudgeConfig,
)
from insrc.evaluation.pool import PoolConfig

NAMESPACE = UUID("182e568f-e87e-48fa-8c5b-e91cbd0c4859")
MAX_DOCUMENT = 32 * 1024 * 1024


def digest(value: str) -> str:
    return sha256_text(value)


def bounded(value: str, maximum: int, *, empty: bool = False) -> None:
    require((empty or bool(value.strip())) and len(value.encode()) <= maximum, "Text limit")


@dataclass(frozen=True, kw_only=True)
class JobContract(Contract):
    schema_version: ClassVar[str] = "insrc.evaluation/v1"


@dataclass(frozen=True, kw_only=True)
class ImageInput(JobContract):
    path: str
    sha256: str

    def validate(self) -> None:
        p = PurePosixPath(self.path)
        require(
            bool(self.path)
            and len(self.path) <= 1024
            and not p.is_absolute()
            and self.path == p.as_posix()
            and not {".", ".."}.intersection(p.parts)
            and not any(c in self.path for c in '\\:\x00<>"|?*')
            and not any(ord(c) < 32 for c in self.path)
            and not any(
                PureWindowsPath(part).is_reserved() or part.endswith((".", " ")) for part in p.parts
            ),
            "Image path must be relative to the manifest directory",
        )
        require(re.fullmatch("[0-9a-f]{64}", self.sha256) is not None, "Invalid image digest")


@dataclass(frozen=True, kw_only=True)
class Sample(JobContract):
    external_task_id: str
    question: str
    expected_answer: str | None = None
    images: tuple[ImageInput, ...] = ()

    def validate(self) -> None:
        bounded(self.external_task_id, 512)
        bounded(self.question, 65536)
        if self.expected_answer is not None:
            bounded(self.expected_answer, 65536)
        require(len(self.images) <= 16, "Image count limit")
        require(len({i.path for i in self.images}) == len(self.images), "Duplicate image path")


@dataclass(frozen=True, kw_only=True)
class JobSpec(JobContract):
    dataset: str
    dataset_version: str
    split: str
    provenance: str
    samples: tuple[Sample, ...]
    rollouts: int = 1
    ks: tuple[int, ...] = (1,)
    revision: str = "1"

    def validate(self) -> None:
        for value in (self.dataset, self.dataset_version, self.split, self.revision):
            bounded(value, 256)
        bounded(self.provenance, 4096)
        require(1 <= len(self.samples) <= 64 and 1 <= self.rollouts <= 8, "Job size limit")
        require(len(self.samples) * self.rollouts <= 256, "Rollout count limit")
        require(
            len({s.external_task_id for s in self.samples}) == len(self.samples),
            "Duplicate sample ID",
        )
        require(
            bool(self.ks)
            and tuple(sorted(set(self.ks))) == self.ks
            and all(1 <= k <= self.rollouts for k in self.ks),
            "Invalid prefix k",
        )


@dataclass(frozen=True, kw_only=True)
class JobManifest(JobContract):
    scheduler_policy: ClassVar[str] = "serial/v1"
    spec: JobSpec
    actor_config_json: str
    judges: tuple[JudgeConfig | RetryingJudgeConfig, ...] = ()
    judge_versions: tuple[str, ...] = ()
    scheduler_version: str = "serial/v1"
    metric_version: str = "complete-prefix/v1"

    def validate(self) -> None:
        bounded(self.actor_config_json, 65536)
        actor = strict_json(self.actor_config_json, 65536)
        require(
            type(actor) is dict
            and set(actor)
            == {"kind", "run", "model_id", "model_version", "prompt_version", "adapters"},
            "Actor configuration fields",
        )
        require(actor["kind"] in {"synthetic", "openai-compatible"}, "Unsupported actor kind")
        from_data(actor["run"], RunConfig)
        for key in ("model_id", "model_version", "prompt_version"):
            require(type(actor[key]) is str and bool(actor[key]), "Actor identity fields")
        require(type(actor["adapters"]) is dict, "Adapter configuration object required")
        require(len(self.judges) <= 2, "At most primary and one fallback judge")
        require(
            self.judge_versions == tuple(j.version for j in self.judges),
            "Judge implementation version changed",
        )
        require(len({j.version for j in self.judges}) == len(self.judges), "Duplicate judge")
        require(
            self.scheduler_version == self.scheduler_policy
            and self.metric_version == "complete-prefix/v1",
            "Unsupported job policy",
        )
        require(len(to_json(self.spec).encode()) <= 8 * 1024 * 1024, "Manifest limit")

    @cached_property
    def job_id(self) -> UUID:
        return uuid5(NAMESPACE, digest(to_json(self)))

    def sample_id(self, index: int) -> UUID:
        return uuid5(self.job_id, "sample/" + self.spec.samples[index].external_task_id)

    def run_id(self, index: int, rollout: int) -> UUID:
        return uuid5(self.sample_id(index), "rollout/" + str(rollout))


@dataclass(frozen=True, kw_only=True)
class ConcurrentManifest(JobManifest):
    """A distinct tag/version preserves the exact bytes and identities of serial v1 jobs."""

    schema_version: ClassVar[str] = "insrc.evaluation/v2"
    scheduler_policy: ClassVar[str] = "bounded/v1"
    scheduler_version: str = "bounded/v1"
    schedule: PoolConfig
    foreground_sample_ids: tuple[str, ...] = ()

    def validate(self) -> None:
        super().validate()
        actor = strict_json(self.actor_config_json, 65536)
        if actor["kind"] == "openai-compatible":
            require(
                actor["adapters"].get("registry_version") == "tool-registry/v2"
                and actor["adapters"].get("service_version") == "insrc.tools/v2",
                "Concurrent actor requires namespaced tool recipes",
            )
        require(
            len(set(self.foreground_sample_ids)) == len(self.foreground_sample_ids)
            and set(self.foreground_sample_ids) <= {s.external_task_id for s in self.spec.samples},
            "Foreground samples must be unique manifest IDs",
        )


def read_manifest(value: object) -> JobManifest:
    """Decode an explicit versioned tag; never reinterpret an existing serial job."""
    if isinstance(value, dict) and value.get("type") == "ConcurrentManifest":
        return from_data(value, ConcurrentManifest)
    return from_data(value, JobManifest)


@dataclass(frozen=True, kw_only=True)
class JudgeAttempt(JobContract):
    attempt_id: UUID
    judge_index: int
    request_sha256: str
    outcome: JudgeOutcome | RetriedJudgeOutcome | None = None

    def validate(self) -> None:
        require(self.judge_index in (0, 1), "Invalid judge index")
        require(
            re.fullmatch("[0-9a-f]{64}", self.request_sha256) is not None, "Invalid request digest"
        )


@dataclass(frozen=True, kw_only=True)
class RolloutRecord(JobContract):
    sample_index: int
    rollout_index: int
    run_id: UUID
    status: str = "pending"
    result: RolloutResult | None = None
    attempts: tuple[JudgeAttempt, ...] = ()
    judge_error: str | None = None

    def validate(self) -> None:
        require(0 <= self.sample_index < 64 and 0 <= self.rollout_index < 8, "Invalid item index")
        require(
            self.status in {"pending", "running", "recovery_blocked", "completed", "failed"},
            "Invalid rollout status",
        )
        require(
            (self.result is not None) == (self.status in {"completed", "failed"}),
            "Result/status mismatch",
        )
        if self.result is not None:
            require(
                self.result.run_id == self.run_id and self.result.status.value == self.status,
                "Result identity mismatch",
            )
        require(len(self.attempts) <= 2, "Attempt budget")
        for index, attempt in enumerate(self.attempts):
            require(attempt.judge_index == index, "Attempt order")
            require(
                attempt.attempt_id == uuid5(self.run_id, f"judge/{index}"),
                "Attempt identity mismatch",
            )
            if index:
                previous = self.attempts[index - 1].outcome
                require(
                    previous is not None
                    and previous.status not in {"scored", "interrupted", "cancelled"},
                    "Fallback requires a known judge failure",
                )
        if self.attempts:
            require(
                self.result is not None and self.result.status == RunStatus.COMPLETED,
                "Only completed runs can be judged",
            )
        require(
            self.judge_error is None
            or (
                self.judge_error == "input_invalid"
                and self.status == "completed"
                and not self.attempts
            ),
            "Invalid judge input failure",
        )

    @property
    def score(self) -> int | None:
        for attempt in self.attempts:
            if attempt.outcome is not None and attempt.outcome.status == "scored":
                return attempt.outcome.score
        return None


@dataclass(frozen=True, kw_only=True)
class JobState(JobContract):
    job_id: UUID
    target: StoreIdentity
    revision: int
    records: tuple[RolloutRecord, ...]
    cancelled: bool = False

    def validate(self) -> None:
        require(self.revision >= 0 and 1 <= len(self.records) <= 256, "Invalid job snapshot")
        require(len({r.run_id for r in self.records}) == len(self.records), "Duplicate run")


def judge_request(manifest: JobManifest, record: RolloutRecord) -> JudgeRequest:
    sample, result = manifest.spec.samples[record.sample_index], record.result
    if (
        result is None
        or result.status != RunStatus.COMPLETED
        or result.final_commit_event_id is None
        or result.final_answer is None
    ):
        raise ContractError("No committed final")
    require(sample.expected_answer is not None, "Ground truth unavailable")
    return JudgeRequest(
        job_id=manifest.job_id,
        run_id=record.run_id,
        final_commit_event_id=result.final_commit_event_id,
        question=sample.question,
        expected_answer=sample.expected_answer or "",
        final_answer=result.final_answer.text,
    )


def validate_context(manifest: JobManifest, record: RolloutRecord, context: RunContext) -> None:
    sample = manifest.spec.samples[record.sample_index]
    actor = strict_json(manifest.actor_config_json, 65536)
    require(
        context.run_id == record.run_id
        and context.external_task_id == sample.external_task_id
        and context.input.text == sample.question
        and not context.input.tool_calls
        and tuple(i.sha256 for i in context.input.images) == tuple(i.sha256 for i in sample.images)
        and to_data(context.config) == actor["run"]
        and context.model_id == actor["model_id"]
        and context.model_version == actor["model_version"]
        and context.prompt_version == actor["prompt_version"],
        "Canonical run does not match job manifest",
    )


def validate_state(manifest: JobManifest, state: JobState) -> None:
    require(state.job_id == manifest.job_id, "Job identity mismatch")
    expected = [
        (i, r) for i in range(len(manifest.spec.samples)) for r in range(manifest.spec.rollouts)
    ]
    require(len(state.records) == len(expected), "Incomplete job snapshot")
    for record, (i, r) in zip(state.records, expected, strict=True):
        require(
            (record.sample_index, record.rollout_index, record.run_id)
            == (i, r, manifest.run_id(i, r)),
            "Item identity mismatch",
        )
        require(len(record.attempts) <= len(manifest.judges), "Unconfigured judge")
        if record.attempts:
            request_hash = digest(to_json(judge_request(manifest, record)))
            require(
                all(a.request_sha256 == request_hash for a in record.attempts),
                "Judgment input mismatch",
            )


def evaluation_status(manifest: JobManifest, record: RolloutRecord) -> str:
    if record.status != "completed":
        return "run_" + record.status
    if manifest.spec.samples[record.sample_index].expected_answer is None:
        return "missing_ground_truth"
    if not manifest.judges:
        return "not_configured"
    if record.judge_error is not None:
        return "judge_" + record.judge_error
    if record.score is not None:
        return "scored"
    if record.attempts:
        last = record.attempts[-1].outcome
        if last is None:
            return "judging"
        if last.status in {"interrupted", "cancelled"}:
            return "judge_" + last.status
        if len(record.attempts) == len(manifest.judges):
            return "judge_failed"
    return "unjudged"
