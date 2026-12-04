"""Import a fixed XSkill-format selection without leaking labels to the actor.

This is a local, bounded ingestion boundary, not a download client or an official
benchmark scorer. Original source bytes and image bytes must match the public
selection before a runnable manifest can be published.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, cast
from urllib.parse import urlsplit

from insrc.adapters.images import decode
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
from insrc.domain.hashing import sha256_bytes
from insrc.durable.storage_support import safe_path, safe_root
from insrc.evaluation.application import image_bytes, read_local, read_spec
from insrc.evaluation.contracts import ImageInput, JobSpec, Sample, bounded
from insrc.files import write_once

SOURCE_LIMIT = 32 * 1024 * 1024
SELECTED_IMAGES_LIMIT = 64 * 1024 * 1024
RECIPE = "xskill-json-selection/v1;remove-image-markers;preserve-image-bytes"
SCORING_NOTICE = (
    "INSRC answer-equivalence judge; not the native TIR-Bench scorer or a paper reproduction."
)


@dataclass(frozen=True, kw_only=True)
class BenchmarkSelection(Contract):
    schema_version: ClassVar[str] = "insrc.benchmark-selection/v1"
    dataset: str
    dataset_revision: str
    source_url: str
    source_sha256: str
    license_notice: str
    split: str
    purpose: str
    selection_rule: str
    sample_ids: tuple[str, ...]
    image_hashes: tuple[ImageInput, ...]
    rollouts: int = 1
    ks: tuple[int, ...] = (1,)

    def validate(self) -> None:
        for value in (self.dataset, self.split):
            bounded(value, 256)
        for value in (self.source_url, self.license_notice, self.selection_rule):
            bounded(value, 2048)
        require(re.fullmatch("[0-9a-f]{40}", self.dataset_revision) is not None, "Pinned revision")
        require(re.fullmatch("[0-9a-f]{64}", self.source_sha256) is not None, "Source digest")
        url = urlsplit(self.source_url)
        require(
            url.scheme == "https"
            and bool(url.netloc)
            and url.username is None
            and url.password is None
            and not url.query
            and not url.fragment,
            "Public source URL required",
        )
        require(self.purpose in {"smoke", "training", "evaluation"}, "Selection purpose")
        require(
            1 <= len(self.sample_ids) <= 64 and len(set(self.sample_ids)) == len(self.sample_ids),
            "Unique bounded sample IDs required",
        )
        for sample_id in self.sample_ids:
            bounded(sample_id, 512)
        require(
            1 <= self.rollouts <= 8 and len(self.sample_ids) * self.rollouts <= 256,
            "Rollout count limit",
        )
        require(
            bool(self.ks)
            and tuple(sorted(set(self.ks))) == self.ks
            and all(1 <= k <= self.rollouts for k in self.ks),
            "Invalid prefix k",
        )
        require(
            len(self.image_hashes) <= 1024
            and len({i.path for i in self.image_hashes}) == len(self.image_hashes),
            "Unique bounded source images required",
        )


def read_selection(path: Path) -> BenchmarkSelection:
    try:
        return from_data(
            strict_json(read_local(path, 1024 * 1024).decode("utf-8")), BenchmarkSelection
        )
    except UnicodeError:
        raise ContractError("Invalid selection encoding") from None


def _alias(row: dict[str, object], primary: str, alias: str) -> object:
    require(primary in row or alias in row, "Missing benchmark field")
    if primary in row and alias in row:
        require(row[primary] == row[alias], "Ambiguous benchmark field")
    return row[primary] if primary in row else row[alias]


def _provenance(selection: BenchmarkSelection) -> str:
    return (
        to_json(selection)
        if len(to_json(selection).encode()) <= 4096
        else (
            f"{selection.source_url}; revision={selection.dataset_revision}; "
            f"source_sha256={selection.source_sha256}; "
            f"selection_sha256={sha256_bytes(json_bytes(to_data(selection)))}; "
            f"purpose={selection.purpose}; recipe={RECIPE}; see selection.json"
        )
    )


def _receipt(selection: BenchmarkSelection, spec: JobSpec) -> dict[str, object]:
    return {
        "schema_version": "insrc.benchmark-prepared/v1",
        "recipe": RECIPE,
        "selection_sha256": sha256_bytes(json_bytes(to_data(selection))),
        "source_sha256": selection.source_sha256,
        "manifest_sha256": sha256_bytes(to_json(spec).encode()),
        "purpose": selection.purpose,
        "scoring_notice": SCORING_NOTICE,
        "sample_count": len(spec.samples),
        "rollout_count": len(spec.samples) * spec.rollouts,
        "image_count": sum(len(sample.images) for sample in spec.samples),
    }


def prepare_benchmark(
    source_path: Path,
    image_root: Path,
    destination: Path,
    selection: BenchmarkSelection,
    *,
    dry_run: bool = False,
) -> dict[str, object]:
    """Validate everything first; publish immutable local artifacts and a final receipt."""
    require(type(dry_run) is bool, "Invalid dry-run flag")
    raw = read_local(source_path, SOURCE_LIMIT)
    require(sha256_bytes(raw) == selection.source_sha256, "Benchmark source changed")
    try:
        rows = strict_json(raw.decode("utf-8"), SOURCE_LIMIT)
    except UnicodeError:
        raise ContractError("Invalid benchmark encoding") from None
    require(type(rows) is list and 0 < len(rows) <= 100_000, "Benchmark must be a JSON array")
    index: dict[str, dict[str, object]] = {}
    for row in rows:
        require(type(row) is dict, "Benchmark row must be an object")
        task_id = _alias(row, "doc_id", "question_id")
        require(type(task_id) is str and bool(task_id.strip()), "String sample ID required")
        require(task_id not in index, "Duplicate benchmark sample ID")
        index[cast(str, task_id)] = row
    require(set(selection.sample_ids) <= index.keys(), "Selected sample not found")
    image_root, destination = image_root.absolute(), destination.absolute()
    safe_root(image_root)
    safe_root(destination)
    pinned_images = {image.path: image.sha256 for image in selection.image_hashes}
    used_images: set[str] = set()
    image_payloads: dict[str, bytes] = {}
    total_bytes = 0
    samples: list[Sample] = []
    for sample_index, task_id in enumerate(selection.sample_ids):
        row = index[task_id]
        require(
            set(row)
            <= {
                "doc_id",
                "question_id",
                "problem",
                "question",
                "images",
                "solution",
                "data_source",
            },
            "Unsupported selected row fields",
        )
        question = _alias(row, "problem", "question")
        require(type(question) is str, "Benchmark question must be text")
        question = cast(str, question)
        paths = row.get("images", [])
        require(
            type(paths) is list and len(paths) <= 16 and all(type(path) is str for path in paths),
            "Benchmark image list",
        )
        paths = cast(list[str], paths)
        require(len(set(paths)) == len(paths), "Duplicate benchmark image")
        markers = re.findall(r"<image>", question, flags=re.IGNORECASE)
        require(len(markers) in {0, len(paths)}, "Image marker count mismatch")
        question = re.sub(r"<image>", "", question, flags=re.IGNORECASE).strip()
        expected_answer = row.get("solution")
        require(
            expected_answer is None or type(expected_answer) is str, "Text ground truth required"
        )
        images: list[ImageInput] = []
        for image_index, path in enumerate(paths):
            require(path in pinned_images, "Unpinned benchmark image")
            original = ImageInput(path=path, sha256=pinned_images[path])
            payload = image_bytes(image_root, original)
            total_bytes += len(payload)
            require(total_bytes <= SELECTED_IMAGES_LIMIT, "Selected image byte limit")
            decoded, mime, _ = decode(payload)
            decoded.close()
            extension = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}[mime]
            target = f"images/{sample_index}-{image_index}-{original.sha256}.{extension}"
            images.append(ImageInput(path=target, sha256=original.sha256))
            image_payloads[target] = payload
            used_images.add(path)
        samples.append(
            Sample(
                external_task_id=task_id,
                question=question,
                expected_answer=cast(str | None, expected_answer),
                images=tuple(images),
            )
        )
    require(used_images == pinned_images.keys(), "Unused pinned image")
    spec = JobSpec(
        dataset=selection.dataset,
        dataset_version=selection.dataset_revision,
        split=selection.split,
        provenance=_provenance(selection),
        samples=tuple(samples),
        rollouts=selection.rollouts,
        ks=selection.ks,
    )
    receipt = _receipt(selection, spec)
    if dry_run:
        return {**receipt, "status": "validated"}
    if destination.exists() and any(destination.iterdir()):
        require(
            (destination / "selection.json").is_file(), "Destination is not a prepared benchmark"
        )
        require(
            read_selection(destination / "selection.json") == selection,
            "Destination selection changed",
        )
    destination.mkdir(parents=True, exist_ok=True)
    write_once(
        safe_path(destination, destination / "selection.json"), json_bytes(to_data(selection))
    )
    for relative, payload in image_payloads.items():
        target_path = safe_path(destination, destination / relative)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        write_once(target_path, payload)
    write_once(safe_path(destination, destination / "job.json"), to_json(spec).encode())
    write_once(safe_path(destination, destination / "benchmark.json"), json_bytes(receipt))
    return {**receipt, "status": "prepared"}


def verify_prepared(root: Path) -> tuple[BenchmarkSelection, JobSpec, dict[str, object]]:
    """Verify the frozen selection, manifest and every image before any external call."""
    root = root.absolute()
    safe_root(root)
    selection = read_selection(root / "selection.json")
    spec = read_spec(root / "job.json")
    receipt = strict_json(read_local(root / "benchmark.json", 65536).decode("utf-8"), 65536)
    require(receipt == _receipt(selection, spec), "Prepared benchmark receipt changed")
    require(
        sha256_bytes(read_local(root / "selection.json", 1024 * 1024))
        == receipt["selection_sha256"]
        and sha256_bytes(read_local(root / "job.json", 8 * 1024 * 1024))
        == receipt["manifest_sha256"],
        "Prepared benchmark bytes changed",
    )
    require(
        spec.dataset == selection.dataset
        and spec.dataset_version == selection.dataset_revision
        and spec.split == selection.split
        and spec.rollouts == selection.rollouts
        and spec.ks == selection.ks
        and spec.provenance == _provenance(selection)
        and tuple(sample.external_task_id for sample in spec.samples) == selection.sample_ids,
        "Prepared benchmark identity changed",
    )
    require(
        {image.sha256 for sample in spec.samples for image in sample.images}
        == {image.sha256 for image in selection.image_hashes},
        "Prepared image identity changed",
    )
    total_bytes = 0
    for sample in spec.samples:
        for image in sample.images:
            total_bytes += len(image_bytes(root, image))
            require(total_bytes <= SELECTED_IMAGES_LIMIT, "Selected image byte limit")
    return selection, spec, receipt
