"""Fixed slot denominators retain missingness and do not select later successful runs."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from insrc.domain.codec import ContractError, json_bytes
from insrc.evaluation.benchmark import BenchmarkSelection
from insrc.experiments.manifest import ExperimentManifest, ExperimentShard
from insrc.experiments.metrics import experiment_metrics
from tests.test_experiment_manifest import config


def manifest(tmp_path: Path, *, train: bool = False) -> ExperimentManifest:
    selection = BenchmarkSelection(
        dataset="fixture",
        dataset_revision="a" * 40,
        source_url="https://example.test/data.json",
        source_sha256="b" * 64,
        license_notice="Locally authored test",
        split="test",
        purpose="evaluation",
        selection_rule="Fixed test order",
        sample_ids=("one", "two"),
        image_hashes=(),
        rollouts=3,
        ks=(1, 2, 3),
    )
    shards: tuple[ExperimentShard, ...] = (
        ExperimentShard(selection=selection, job_sha256="c" * 64),
    )
    if train:
        shards = (
            ExperimentShard(
                selection=replace(selection, purpose="training", sample_ids=("train",)),
                job_sha256="d" * 64,
            ),
            *shards,
        )
    return ExperimentManifest(
        shards=shards, workflow_config_json=json_bytes(config(tmp_path).manifest()).decode()
    )


def row(
    spec: ExperimentManifest,
    sample: int,
    rollout: int,
    score: int | None,
    *,
    shard: int = 0,
    status: str = "completed",
    assessment: str | None = None,
) -> dict[str, Any]:
    return {
        "shard_index": shard,
        "sample_index": sample,
        "rollout_index": rollout,
        "run_id": str(spec.rollout_id(spec.shards[shard].role, shard, sample, rollout)),
        "run_status": status,
        "assessment_status": assessment or ("scored" if score is not None else "judge_unknown"),
        "score": score,
    }


def test_unknown_unanswered_missing_are_distinct_from_incorrect(tmp_path: Path) -> None:
    spec = manifest(tmp_path)
    rows = (
        row(spec, 0, 0, 1),
        row(spec, 0, 1, 0),
        row(spec, 0, 2, None),
        row(spec, 1, 0, None, status="failed", assessment="not_requested"),
        row(spec, 1, 1, None, assessment="missing_reference"),
    )
    result = experiment_metrics(spec, rows)
    assert {
        key: result[key]
        for key in (
            "requested",
            "completed",
            "unanswered",
            "missing",
            "judge_unknown",
            "scored",
            "correct",
            "incorrect",
        )
    } == dict(
        requested=6,
        completed=4,
        unanswered=1,
        missing=1,
        judge_unknown=1,
        scored=2,
        correct=1,
        incorrect=1,
    )
    assert result["scored_accuracy"] == 0.5
    assert result["full_request_zero_accuracy"] == 1 / 6
    assert result["score_coverage"] == 2 / 6
    assert experiment_metrics(spec, tuple(reversed(rows))) == result


def test_fixed_prefix_does_not_replace_missing_with_later_success(tmp_path: Path) -> None:
    spec = manifest(tmp_path)
    result = experiment_metrics(spec, (row(spec, 0, 0, 0), row(spec, 0, 2, 1)))
    second, third = result["prefix_metrics"][1:]
    assert second["complete_scored_prefix"]["eligible_samples"] == 0
    assert second["complete_scored_prefix"]["pass_at_k"] is None
    assert second["full_request_zero_prefix"]["pass_at_k"] == 0
    assert third["complete_scored_prefix"]["eligible_samples"] == 0
    assert third["full_request_zero_prefix"]["pass_at_k"] == 0.5
    assert third["full_request_zero_prefix"]["average_at_k"] == 1 / 6


def test_prefix_denominators_pool_samples_not_shard_percentages(tmp_path: Path) -> None:
    spec = manifest(tmp_path)
    extra = replace(
        spec.shards[0],
        selection=replace(spec.shards[0].selection, sample_ids=("three",), rollouts=1, ks=(1,)),
    )
    spec = replace(spec, shards=(*spec.shards, extra))
    result = experiment_metrics(spec, (row(spec, 0, 0, 1, shard=1),))
    assert result["requested"] == 7
    assert result["full_request_zero_accuracy"] == 1 / 7
    assert result["prefix_metrics"][0]["requested_samples"] == 3
    assert result["prefix_metrics"][0]["full_request_zero_prefix"]["pass_at_k"] == 1 / 3
    assert result["prefix_metrics"][1]["requested_samples"] == 2


@pytest.mark.parametrize(
    "change",
    (
        {"score": True},
        {"score": 2},
        {"score": None},
        {"run_status": "failed"},
        {"assessment_status": "judge_unknown"},
        {"run_id": "changed"},
        {"sample_index": True},
        {"rollout_index": 3},
    ),
)
def test_invalid_scoring_rows_rejected(tmp_path: Path, change: dict[str, Any]) -> None:
    spec = manifest(tmp_path)
    with pytest.raises(ContractError):
        experiment_metrics(spec, ({**row(spec, 0, 0, 1), **change},))


def test_duplicate_and_training_rows_rejected(tmp_path: Path) -> None:
    spec = manifest(tmp_path, train=True)
    item = row(spec, 0, 0, 1, shard=1)
    with pytest.raises(ContractError, match="Duplicate"):
        experiment_metrics(spec, (item, item))
    with pytest.raises(ContractError, match="role"):
        experiment_metrics(spec, (row(spec, 0, 0, 1),))


def test_missing_slots_and_empty_evaluation_have_no_invented_scores(tmp_path: Path) -> None:
    spec = manifest(tmp_path)
    result = experiment_metrics(spec, ())
    assert result["missing"] == 6 and result["incorrect"] == 0
    assert result["scored_accuracy"] is None and result["full_request_zero_accuracy"] == 0
    training = replace(
        spec,
        shards=(
            replace(
                spec.shards[0], selection=replace(spec.shards[0].selection, purpose="training")
            ),
        ),
    )
    result = experiment_metrics(training, ())
    assert result["requested"] == 0 and result["full_request_zero_accuracy"] is None
    assert result["prefix_metrics"] == []
