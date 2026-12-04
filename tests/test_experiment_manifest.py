"""Bounded experiment preparation, fixed roles and identities without external calls."""

import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

import insrc.experiments.manifest as experiment_module
from insrc.domain.codec import ContractError, from_data, json_bytes, strict_json, to_data, to_json
from insrc.domain.hashing import sha256_bytes
from insrc.evaluation.benchmark import BenchmarkSelection, prepare_benchmark, verify_prepared
from insrc.experiments.manifest import (
    ExperimentManifest,
    ExperimentSelection,
    ExperimentShard,
    build_manifest,
    prepare_experiment_source,
    read_experiment_selection,
)
from insrc.learning.mutation import TextGatePolicy
from insrc.workflow.config import WorkflowConfig, load_workflow_config
from tests.test_benchmark import fixture


def config(tmp_path: Path) -> WorkflowConfig:
    path = tmp_path / "workflow.toml"
    path.write_text('[workflow]\nprofile="fixture"\n', encoding="utf-8")
    return load_workflow_config(path)


def source(
    tmp_path: Path,
    ids: tuple[str, ...],
    *,
    purpose: str = "training",
    answer: str | None = "42",
    rollouts: int = 1,
) -> tuple[Path, ExperimentSelection]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "source.json"
    path.write_bytes(
        json_bytes(
            [
                {"doc_id": identifier, "problem": "What is 20 plus 22?", "solution": answer}
                for identifier in ids
            ]
        )
    )
    return path, ExperimentSelection(
        dataset="synthetic-experiment",
        dataset_revision="a" * 40,
        source_url="https://example.test/pinned/source.json",
        source_sha256=sha256_bytes(path.read_bytes()),
        license_notice="Locally authored test.",
        split="train" if purpose == "training" else "test",
        purpose=purpose,
        selection_rule="Ordered synthetic IDs",
        sample_ids=ids,
        image_hashes=(),
        rollouts=rollouts,
    )


def prepared(
    tmp_path: Path,
    ids: tuple[str, ...],
    *,
    purpose: str = "training",
    answer: str | None = "42",
) -> tuple[Path, ...]:
    path, selection = source(tmp_path, ids, purpose=purpose, answer=answer)
    result = prepare_experiment_source(path, tmp_path, tmp_path / "prepared", selection)
    return tuple(Path(item) for item in cast(list[str], result["prepared_paths"]))


def test_large_preparation_is_bounded_numeric_immutable_and_dry_run(tmp_path: Path) -> None:
    ids = ("../../unsafe-looking-sample", *(f"sample-{i}" for i in range(64)))
    path, selection = source(tmp_path, ids, rollouts=8)
    destination = tmp_path / "prepared"
    validated = prepare_experiment_source(path, tmp_path, destination, selection, dry_run=True)
    assert validated["status"] == "validated" and not destination.exists()
    result = prepare_experiment_source(path, tmp_path, destination, selection)
    assert result["sample_count"] == 65 and result["rollout_count"] == 520
    roots = tuple(Path(item) for item in cast(list[str], result["prepared_paths"]))
    assert roots == tuple(destination / "shards" / f"{i:04d}" for i in range(3))
    verified = tuple(verify_prepared(root) for root in roots)
    assert [len(spec.samples) for _, spec, _ in verified] == [32, 32, 1]
    assert all(len(spec.samples) * spec.rollouts <= 256 for _, spec, _ in verified)
    assert tuple(identifier for part, _, _ in verified for identifier in part.sample_ids) == ids
    before = {
        p: (p.stat().st_mtime_ns, p.read_bytes()) for p in destination.rglob("*") if p.is_file()
    }
    assert prepare_experiment_source(path, tmp_path, destination, selection) == result
    assert before == {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in before}
    assert read_experiment_selection(destination / "selection.json") == selection
    with pytest.raises(ContractError):
        data = to_data(selection)
        data.update(type="BenchmarkSelection", schema_version=BenchmarkSelection.schema_version)
        from_data(data, BenchmarkSelection)


def test_batches_cross_shards_preserve_order_and_exclude_evaluation(tmp_path: Path) -> None:
    train = prepared(tmp_path / "one", ("a", "b", "c"))
    train += prepared(tmp_path / "two", ("d", "e", "f"))
    evaluation = prepared(tmp_path / "evaluation", ("g",), purpose="evaluation", answer=None)
    manifest, bound = build_manifest(train + evaluation, config(tmp_path), batch_size=4)
    before = to_json(manifest), manifest.experiment_id
    assert manifest.batches() == (((0, 0), (0, 1), (0, 2), (1, 0)), ((1, 1), (1, 2)))
    assert manifest.batches() is manifest.batches()
    assert before == (to_json(manifest), manifest.experiment_id)
    assert [shard.role for shard in manifest.shards] == ["training", "training", "evaluation"]
    assert len(bound) == 3 and bound[2].spec.samples[0].expected_answer is None
    assert from_data(to_data(manifest), ExperimentManifest) == manifest
    assert manifest.execution_recipe == "workflow-session-namespaced/v1"
    rid = manifest.rollout_id("training", 0, 0, 0)
    assert rid == manifest.rollout_id("training", 0, 0, 0)
    assert rid != manifest.rollout_id("training", 0, 0, 0, attempt=1)
    assert rid != manifest.rollout_id("training", 0, 1, 0)
    assert rid != manifest.rollout_id("evaluation", 2, 0, 0)
    assert (
        len({manifest.step_id(0, stage) for stage in ("assessment", "maintenance", "publication")})
        == 3
    )
    assert manifest.step_id(0, "assessment") != manifest.step_id(0, "assessment", attempt=1)


def test_identity_is_independent_of_root_and_binds_configuration(tmp_path: Path) -> None:
    paths = prepared(tmp_path / "one", ("a",))
    settings = config(tmp_path)
    first, _ = build_manifest(paths, settings)
    moved = tmp_path / "moved"
    shutil.copytree(paths[0], moved)
    second, _ = build_manifest((moved,), settings)
    assert first.experiment_id == second.experiment_id
    assert str(tmp_path) not in to_json(first)
    for changed in (
        replace(first, batch_size=1),
        replace(first, workers=2),
        replace(first, publication_policy="no-publish"),
        replace(first, partial_policy="accept-partial"),
        replace(first, max_batch_attempts=2),
    ):
        assert changed.experiment_id != first.experiment_id
    changed_config = replace(settings, generation_timeout_seconds=40)
    third, _ = build_manifest(paths, changed_config)
    assert third.experiment_id != first.experiment_id


def test_configuration_serialization_uses_manifest_total_byte_bound(tmp_path: Path) -> None:
    settings = replace(
        config(tmp_path),
        gate=TextGatePolicy(required_fragments=tuple(str(i) + "x" * 8000 for i in range(9))),
    )
    manifest, _ = build_manifest(prepared(tmp_path / "one", ("a",)), settings)
    assert len(manifest.workflow_config_json.encode()) > 65536
    assert from_data(to_data(manifest), ExperimentManifest) == manifest


@pytest.mark.parametrize("answer", (None, "x" * 16385), ids=("missing", "oversized"))
def test_training_references_must_fit_feedback_before_calling_models(
    tmp_path: Path, answer: str | None
) -> None:
    paths = prepared(tmp_path / "one", ("a",), answer=answer)
    with pytest.raises(ContractError, match="Training references"):
        build_manifest(paths, config(tmp_path))


@pytest.mark.parametrize("problem", ("overlap", "duplicate-training", "order", "smoke"))
def test_explicit_roles_and_global_sample_uniqueness(tmp_path: Path, problem: str) -> None:
    paths = prepared(tmp_path / "one", ("a",))
    if problem == "overlap":
        paths += prepared(tmp_path / "two", ("a",), purpose="evaluation")
    elif problem == "duplicate-training":
        paths += prepared(tmp_path / "two", ("a",))
    elif problem == "order":
        paths = prepared(tmp_path / "two", ("b",), purpose="evaluation") + paths
    else:
        paths = prepared(tmp_path / "two", ("b",), purpose="smoke")
    with pytest.raises(ContractError):
        build_manifest(paths, config(tmp_path))


def test_original_image_hash_and_recipe_are_bound_and_tampering_rejected(tmp_path: Path) -> None:
    path, images, original = fixture(tmp_path)
    selection = replace(original, purpose="training", sample_ids=("synthetic-1",))
    root = tmp_path / "prepared"
    prepare_benchmark(path, images, root, selection)
    manifest, bound = build_manifest((root,), config(tmp_path))
    assert manifest.shards[0].selection.image_hashes == selection.image_hashes
    image = bound[0].spec.samples[0].images[0]
    assert image.sha256 == selection.image_hashes[0].sha256
    assert "preserve-image-bytes" in manifest.shards[0].recipe
    (root / image.path).write_bytes(b"changed")
    with pytest.raises(ContractError, match="Image content changed"):
        build_manifest((root,), config(tmp_path))


@pytest.mark.parametrize(
    "changes",
    (
        {"batch_size": 9},
        {"workers": True},
        {"workers": 9},
        {"queue_capacity": 257},
        {"max_batch_attempts": 0},
        {"max_batch_attempts": 9},
        {"publication_policy": "silently-skip"},
        {"partial_policy": "anything"},
        {"execution_recipe": "direct-wsl"},
        {"workflow_config_json": "{}"},
    ),
)
def test_manifest_rejects_unknown_or_unbounded_policies(
    tmp_path: Path, changes: dict[str, Any]
) -> None:
    manifest, _ = build_manifest(prepared(tmp_path / "one", ("a",)), config(tmp_path))
    with pytest.raises(ContractError):
        replace(manifest, **changes)


def test_deterministic_ids_reject_invalid_indices_and_stage(tmp_path: Path) -> None:
    manifest, _ = build_manifest(prepared(tmp_path / "one", ("a",)), config(tmp_path))
    for args in (
        ("evaluation", 0, 0, 0),
        ("training", -1, 0, 0),
        ("training", 0, 1, 0),
        ("training", 0, 0, 1),
    ):
        with pytest.raises(ContractError):
            manifest.rollout_id(*args)
    for attempt in (-1, 3, True):
        with pytest.raises(ContractError):
            manifest.step_id(0, "assessment", attempt)
    for stage in ("../path", "Upper", "", "a" * 65):
        with pytest.raises(ContractError):
            manifest.step_id(0, stage)


def test_selection_preflight_failure_creates_no_output(tmp_path: Path) -> None:
    path, selection = source(tmp_path, tuple(f"s{i}" for i in range(65)))
    # Last shard is invalid: the valid first shard must not have been published.
    rows = strict_json(path.read_text())
    rows[-1]["solution"] = {}
    raw = json_bytes(rows)
    path.write_bytes(raw)
    selection = replace(selection, source_sha256=sha256_bytes(raw))
    output = tmp_path / "never-created"
    with pytest.raises(ContractError, match="Text ground truth"):
        prepare_experiment_source(path, tmp_path, output, selection)
    assert not output.exists()


def test_preparation_preserves_original_image_bytes_and_shard_pins(tmp_path: Path) -> None:
    path, images, original = fixture(tmp_path)
    data = to_data(replace(original, purpose="evaluation"))
    data.update(type="ExperimentSelection", schema_version=ExperimentSelection.schema_version)
    selection = from_data(data, ExperimentSelection)
    result = prepare_experiment_source(path, images, tmp_path / "experiment", selection)
    shard_root = Path(cast(list[str], result["prepared_paths"])[0])
    part, job, _ = verify_prepared(shard_root)
    assert part.image_hashes == selection.image_hashes
    assert (shard_root / job.samples[1].images[0].path).read_bytes() == (
        images / "fixture.png"
    ).read_bytes()


def test_interrupted_preparation_resumes_without_replacing_completed_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, selection = source(tmp_path, tuple(f"s{i}" for i in range(65)))
    output = tmp_path / "prepared"
    original = prepare_benchmark

    def interrupt(*args: Any, **kwargs: Any) -> dict[str, object]:
        if args[2].name == "0001" and not kwargs.get("dry_run"):
            raise OSError("Simulated publication interruption")
        return original(*args, **kwargs)

    monkeypatch.setattr(experiment_module, "prepare_benchmark", interrupt)
    with pytest.raises(OSError, match="interruption"):
        prepare_experiment_source(path, tmp_path, output, selection)
    completed = output / "shards/0000/job.json"
    before = (completed.stat().st_mtime_ns, completed.read_bytes())
    assert not (output / "experiment.json").exists()
    monkeypatch.setattr(experiment_module, "prepare_benchmark", original)
    result = prepare_experiment_source(path, tmp_path, output, selection)
    assert result["status"] == "prepared" and result["shard_count"] == 2
    assert before == (completed.stat().st_mtime_ns, completed.read_bytes())


def test_manifest_total_limits_are_explicit(tmp_path: Path) -> None:
    _, selection = source(tmp_path, ("a",))
    data = to_data(selection)
    data.update(type="BenchmarkSelection", schema_version=BenchmarkSelection.schema_version)
    bounded_selection = from_data(data, BenchmarkSelection)
    shard = ExperimentShard(selection=bounded_selection, job_sha256="a" * 64)
    config_json = json_bytes(config(tmp_path).manifest()).decode()
    with pytest.raises(ContractError, match="shard limit"):
        ExperimentManifest(shards=(shard,) * 129, workflow_config_json=config_json)
    shards = tuple(
        replace(
            shard,
            selection=replace(bounded_selection, sample_ids=tuple(f"{i}-{j}" for j in range(64))),
        )
        for i in range(65)
    )
    with pytest.raises(ContractError, match="sample limit"):
        ExperimentManifest(shards=shards, workflow_config_json=config_json)
    oversized = tuple(
        replace(
            shard,
            selection=replace(
                bounded_selection, sample_ids=tuple(f"{i}-{j}-" + "x" * 500 for j in range(32))
            ),
        )
        for i in range(128)
    )
    with pytest.raises(ContractError, match="manifest byte limit"):
        ExperimentManifest(shards=oversized, workflow_config_json=config_json)
