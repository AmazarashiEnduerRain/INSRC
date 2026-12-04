"""The largest legal experiment topology still fits the bounded report artifact."""

from dataclasses import replace
from pathlib import Path

from insrc.adapters.application import adapter_limits
from insrc.domain.hashing import sha256_text
from insrc.durable.store import RuntimeStore
from insrc.experiments.metrics import experiment_metrics
from insrc.experiments.usage import ROLES, experiment_usage
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import make_artifact
from insrc.learning.store import LearningStore
from tests.test_experiment_metrics import manifest, row


def test_maximum_shards_prefixes_and_groups_fit_one_report(tmp_path: Path) -> None:
    base = manifest(tmp_path)
    large = replace(
        base,
        shards=tuple(
            replace(
                base.shards[0],
                selection=replace(
                    base.shards[0].selection,
                    sample_ids=tuple(f"{shard}/{sample}" for sample in range(32)),
                    rollouts=8,
                    ks=tuple(range(1, 9)),
                ),
            )
            for shard in range(128)
        ),
    )
    # Mixed coverage exercises nonintegral ratios in every per-shard/prefix row;
    # this is larger than a deceptively compact all-zero or all-one report.
    records = tuple(
        row(large, sample, rollout, (sample + rollout) % 2, shard=shard)
        for shard in range(128)
        for sample in range(32)
        for rollout in range(8)
        if (sample * 8 + rollout) % 3
    )
    metrics = experiment_metrics(large, records)
    assert metrics["requested"] == 32768 and len(metrics["per_shard"]) == 128
    assert all(len(item["prefix_metrics"]) == 8 for item in metrics["per_shard"])
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        with LearningStore(tmp_path / "learning", knowledge.store_id) as learning:
            with RuntimeStore(
                tmp_path / "runtime", adapter_limits(tmp_path / "runtime")
            ) as runtime:
                usage = experiment_usage(runtime, learning, run_ids=(), learning_artifact_ids=())
    assert set(usage["roles"]) == set(ROLES)
    report = make_artifact(
        "experiment-scored-report",
        {
            "version": "experiment-scoring/v1",
            "status": "partial",
            "experiment_id": str(large.experiment_id),
            "manifest_id": "a" * 64,
            "epoch_id": str(large.experiment_id),
            "epoch_artifact_id": "b" * 64,
            "campaign_id": str(large.experiment_id),
            "campaign_artifact_id": "c" * 64,
            "scoring_name": "s" * 64,
            "group_ids": [sha256_text(str(index)) for index in range(512)],
            "metrics": metrics,
            "usage": usage,
            "budget_comparison": "not-token-budget-matched",
            "usage_scope": "store-since-experiment-manifest-including-all-attempts-and-campaigns",
        },
        ("b" * 64, "c" * 64),
    )
    assert len(report.body_json.encode()) < 1024 * 1024
