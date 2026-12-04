"""Pinned experiment inputs and bounded preparation, independent of local paths."""

import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import ClassVar, cast
from uuid import UUID, uuid5

from insrc.domain.codec import (
    Contract,
    ContractError,
    from_data,
    json_bytes,
    require,
    strict_json,
    to_data,
    to_json,
)
from insrc.domain.hashing import sha256_bytes, sha256_text
from insrc.durable.storage_support import safe_path, safe_root
from insrc.evaluation.application import read_local
from insrc.evaluation.benchmark import (
    RECIPE,
    SOURCE_LIMIT,
    BenchmarkSelection,
    prepare_benchmark,
    verify_prepared,
)
from insrc.evaluation.contracts import ImageInput, JobSpec, bounded
from insrc.files import write_once
from insrc.workflow.config import WorkflowConfig

MAX_MANIFEST_BYTES = 1024 * 1024
MAX_SAMPLES = 4096
MAX_SHARDS = 128
NAMESPACE = UUID("fe87a160-5fc6-450b-85f5-8f9ed05074cf")
TERMINAL_PARTIAL_POLICY = "accept-terminal-partial/v1"


def _digest(value: str) -> None:
    require(re.fullmatch("[0-9a-f]{64}", value) is not None, "Invalid experiment digest")


@dataclass(frozen=True, kw_only=True)
class ExperimentShard(Contract):
    schema_version: ClassVar[str] = "insrc.experiment-shard/v1"
    selection: BenchmarkSelection
    job_sha256: str
    recipe: str = RECIPE

    def validate(self) -> None:
        require(self.selection.purpose in {"training", "evaluation"}, "Explicit experiment role")
        _digest(self.job_sha256)
        require(self.recipe == RECIPE, "Unsupported experiment preparation recipe")

    @property
    def role(self) -> str:
        return self.selection.purpose


@dataclass(frozen=True)
class BoundShard:
    """Verified data available only to the application; root is not an identity input."""

    root: Path
    selection: BenchmarkSelection
    spec: JobSpec
    receipt: dict[str, object]


@dataclass(frozen=True, kw_only=True)
class ExperimentManifest(Contract):
    schema_version: ClassVar[str] = "insrc.experiment/v1"
    shards: tuple[ExperimentShard, ...]
    workflow_config_json: str
    batch_size: int = 8
    workers: int = 1
    queue_capacity: int = 16
    publication_policy: str = "publish-or-explicit-unchanged"
    partial_policy: str = "stop"
    max_batch_attempts: int = 3
    execution_recipe: str = "workflow-session-namespaced/v1"

    def validate(self) -> None:
        require(1 <= len(self.shards) <= MAX_SHARDS, "Experiment shard limit")
        require(1 <= self.batch_size <= 8, "Experiment batch size limit")
        require(1 <= self.workers <= 8, "Experiment worker limit")
        require(1 <= self.queue_capacity <= 256, "Experiment queue limit")
        require(1 <= self.max_batch_attempts <= 8, "Experiment attempt limit")
        require(self.execution_recipe == "workflow-session-namespaced/v1", "Execution recipe")
        require(
            self.publication_policy in {"publish-or-explicit-unchanged", "no-publish"},
            "Unknown Skill publication policy",
        )
        require(
            self.partial_policy in {"stop", "accept-partial", TERMINAL_PARTIAL_POLICY},
            "Unknown partial policy",
        )
        config = strict_json(self.workflow_config_json, MAX_MANIFEST_BYTES)
        require(
            type(config) is dict
            and config.get("schema_version") == "insrc.workflow-config/v1"
            and config.get("profile") in {"fixture", "openai"}
            and json_bytes(config).decode() == self.workflow_config_json,
            "Canonical workflow configuration required",
        )
        ids: set[str] = set()
        evaluation_started = False
        for shard in self.shards:
            if shard.role == "evaluation":
                evaluation_started = True
            else:
                require(not evaluation_started, "Training shards must precede evaluation")
            for sample_id in shard.selection.sample_ids:
                require(sample_id not in ids, "Experiment sample IDs must be globally unique")
                ids.add(sample_id)
        require(len(ids) <= MAX_SAMPLES, "Experiment sample limit")
        require(len(to_json(self).encode()) <= MAX_MANIFEST_BYTES, "Experiment manifest byte limit")

    @cached_property
    def experiment_id(self) -> UUID:
        return uuid5(NAMESPACE, sha256_text(to_json(self)))

    @cached_property
    def _training_batches(self) -> tuple[tuple[tuple[int, int], ...], ...]:
        samples = tuple(
            (shard_index, sample_index)
            for shard_index, shard in enumerate(self.shards)
            if shard.role == "training"
            for sample_index in range(len(shard.selection.sample_ids))
        )
        return tuple(
            samples[offset : offset + self.batch_size]
            for offset in range(0, len(samples), self.batch_size)
        )

    def batches(self) -> tuple[tuple[tuple[int, int], ...], ...]:
        return self._training_batches

    def _attempt(self, attempt: int) -> None:
        require(type(attempt) is int and 0 <= attempt < self.max_batch_attempts, "Attempt index")

    def rollout_id(
        self, role: str, shard_index: int, sample_index: int, rollout_index: int, attempt: int = 0
    ) -> UUID:
        self._attempt(attempt)
        require(type(shard_index) is int and 0 <= shard_index < len(self.shards), "Shard index")
        shard = self.shards[shard_index]
        require(role == shard.role, "Rollout role mismatch")
        require(
            type(sample_index) is int and 0 <= sample_index < len(shard.selection.sample_ids),
            "Sample index",
        )
        require(
            type(rollout_index) is int and 0 <= rollout_index < shard.selection.rollouts,
            "Rollout index",
        )
        return uuid5(
            self.experiment_id,
            f"rollout/{role}/{shard_index}/{sample_index}/{rollout_index}/attempt/{attempt}",
        )

    def step_id(self, batch_index: int, stage: str, attempt: int = 0) -> UUID:
        self._attempt(attempt)
        # One final slot is reserved for the train/evaluation boundary receipt.
        require(type(batch_index) is int and 0 <= batch_index <= len(self.batches()), "Batch index")
        require(re.fullmatch("[a-z][a-z0-9-]{0,63}", stage) is not None, "Experiment stage")
        return uuid5(self.experiment_id, f"batch/{batch_index}/{stage}/attempt/{attempt}")


def build_manifest(
    prepared: tuple[Path, ...],
    config: WorkflowConfig,
    *,
    batch_size: int = 8,
    workers: int = 1,
    queue_capacity: int = 16,
    publication_policy: str = "publish-or-explicit-unchanged",
    partial_policy: str = "stop",
    max_batch_attempts: int = 3,
) -> tuple[ExperimentManifest, tuple[BoundShard, ...]]:
    require(type(prepared) is tuple and 1 <= len(prepared) <= MAX_SHARDS, "Prepared shard limit")
    bound: list[BoundShard] = []
    shards: list[ExperimentShard] = []
    for path in prepared:
        selection, spec, receipt = verify_prepared(path)
        if selection.purpose == "training":
            require(
                all(
                    sample.expected_answer is not None
                    and bool(sample.expected_answer.strip())
                    and len(sample.expected_answer.encode()) <= 16384
                    for sample in spec.samples
                ),
                "Training references must be nonempty and fit feedback limits",
            )
        shards.append(ExperimentShard(selection=selection, job_sha256=sha256_text(to_json(spec))))
        bound.append(BoundShard(path.absolute(), selection, spec, receipt))
    manifest = ExperimentManifest(
        shards=tuple(shards),
        workflow_config_json=json_bytes(config.manifest()).decode(),
        batch_size=batch_size,
        workers=workers,
        queue_capacity=queue_capacity,
        publication_policy=publication_policy,
        partial_policy=partial_policy,
        max_batch_attempts=max_batch_attempts,
    )
    return manifest, tuple(bound)


@dataclass(frozen=True, kw_only=True)
class ExperimentSelection(BenchmarkSelection):
    """An explicitly larger input recipe; it never relaxes prepared shard contracts."""

    schema_version: ClassVar[str] = "insrc.experiment-selection/v1"

    def validate(self) -> None:
        require(
            1 <= len(self.sample_ids) <= MAX_SAMPLES
            and len(set(self.sample_ids)) == len(self.sample_ids),
            "Unique bounded experiment sample IDs required",
        )
        require(1 <= self.rollouts <= 8, "Experiment rollout count limit")
        require(
            len(self.image_hashes) <= MAX_SAMPLES * 16
            and len({image.path for image in self.image_hashes}) == len(self.image_hashes),
            "Unique bounded experiment images required",
        )
        for sample_id in self.sample_ids:
            bounded(sample_id, 512)
        _selection_part(
            self, self.sample_ids[: min(64, 256 // self.rollouts)], self.image_hashes[:1024]
        )
        require(
            len(to_json(self).encode()) <= MAX_MANIFEST_BYTES, "Experiment selection byte limit"
        )


def _selection_part(
    selection: BenchmarkSelection, ids: tuple[str, ...], images: tuple[ImageInput, ...]
) -> BenchmarkSelection:
    data = to_data(selection)
    data.update(
        type="BenchmarkSelection",
        schema_version=BenchmarkSelection.schema_version,
        sample_ids=list(ids),
        image_hashes=[to_data(image) for image in images],
    )
    return from_data(data, BenchmarkSelection)


def read_experiment_selection(path: Path) -> ExperimentSelection:
    try:
        return from_data(
            strict_json(read_local(path, MAX_MANIFEST_BYTES).decode(), MAX_MANIFEST_BYTES),
            ExperimentSelection,
        )
    except UnicodeError:
        raise ContractError("Invalid experiment selection encoding") from None


def prepare_experiment_source(
    source_path: Path,
    image_root: Path,
    destination: Path,
    selection: ExperimentSelection,
    *,
    dry_run: bool = False,
) -> dict[str, object]:
    """Preflight every shard, then publish only immutable numeric shard directories."""
    selection = from_data(to_data(selection), ExperimentSelection)
    require(type(dry_run) is bool, "Invalid dry-run flag")
    raw = read_local(source_path, SOURCE_LIMIT)
    require(sha256_bytes(raw) == selection.source_sha256, "Benchmark source changed")
    try:
        rows = strict_json(raw.decode(), SOURCE_LIMIT)
    except UnicodeError:
        raise ContractError("Invalid benchmark encoding") from None
    require(type(rows) is list and 0 < len(rows) <= 100_000, "Benchmark must be a JSON array")
    index: dict[str, dict[str, object]] = {}
    for row in rows:
        require(type(row) is dict, "Benchmark row must be an object")
        task_id = row.get("doc_id", row.get("question_id"))
        require(type(task_id) is str and bool(task_id.strip()), "String sample ID required")
        require(task_id not in index, "Duplicate benchmark sample ID")
        index[task_id] = row
    require(set(selection.sample_ids) <= index.keys(), "Selected sample not found")
    chunk_size = min(64, 256 // selection.rollouts)
    parts: list[BenchmarkSelection] = []
    used: set[str] = set()
    for offset in range(0, len(selection.sample_ids), chunk_size):
        ids = selection.sample_ids[offset : offset + chunk_size]
        paths: set[str] = set()
        for identifier in ids:
            images = index[identifier].get("images", [])
            require(
                type(images) is list
                and len(images) <= 16
                and all(type(path) is str for path in images),
                "Benchmark image list",
            )
            paths.update(cast(list[str], images))
        pinned = tuple(image for image in selection.image_hashes if image.path in paths)
        require(paths == {image.path for image in pinned}, "Unpinned benchmark image")
        used.update(paths)
        parts.append(_selection_part(selection, ids, pinned))
    require(used == {image.path for image in selection.image_hashes}, "Unused pinned image")
    destination = destination.absolute()
    safe_root(destination)
    roots = tuple(destination / "shards" / f"{index:04d}" for index in range(len(parts)))
    for part, target in zip(parts, roots, strict=True):
        prepare_benchmark(source_path, image_root, target, part, dry_run=True)
    receipt = {
        "schema_version": "insrc.experiment-prepared/v1",
        "selection_sha256": sha256_bytes(json_bytes(to_data(selection))),
        "recipe": RECIPE,
        "purpose": selection.purpose,
        "source_sha256": selection.source_sha256,
        "sample_count": len(selection.sample_ids),
        "rollout_count": len(selection.sample_ids) * selection.rollouts,
        "shard_count": len(parts),
        "shards": [
            {"path": f"shards/{i:04d}", "selection_sha256": sha256_bytes(json_bytes(to_data(part)))}
            for i, part in enumerate(parts)
        ],
    }
    if not dry_run:
        if destination.exists() and any(destination.iterdir()):
            require(
                (destination / "selection.json").is_file()
                and read_experiment_selection(destination / "selection.json") == selection,
                "Destination experiment selection changed",
            )
        destination.mkdir(parents=True, exist_ok=True)
        write_once(
            safe_path(destination, destination / "selection.json"), json_bytes(to_data(selection))
        )
        for part, target in zip(parts, roots, strict=True):
            prepare_benchmark(source_path, image_root, target, part)
        write_once(safe_path(destination, destination / "experiment.json"), json_bytes(receipt))
    return {
        **receipt,
        "status": "validated" if dry_run else "prepared",
        "prepared_paths": [str(path) for path in roots],
    }
