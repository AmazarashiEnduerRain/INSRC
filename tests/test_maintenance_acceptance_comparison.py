"""Historical-prefix comparison preserves source evidence and shares frozen inputs."""

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
import scripts.compare_maintenance_acceptance as comparison_module
from scripts.compare_maintenance_acceptance import (
    BRANCHES,
    _copy_closed,
    _hashes,
    main,
    prepare,
    run_branch,
)

from insrc.domain.codec import ContractError
from insrc.experiments.application import run_experiment
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import make_artifact
from insrc.learning.store import LearningStore
from tests.experiment_helpers import prepared_shard
from tests.test_learning_retry_workflow import config_file


@pytest.fixture
def source(tmp_path: Path) -> tuple[Path, Path]:
    config = config_file(tmp_path, rewrite=True)
    shards = (prepared_shard(tmp_path, "train", ("train/0", "train/1")),)
    root = tmp_path / "source"
    assert asyncio.run(run_experiment(root, config, shards, batch_size=1))["status"] == "ready"
    return root, config


def test_prefix_reconstruction_and_all_branches_are_replayable(
    source: tuple[Path, Path], tmp_path: Path
) -> None:
    root, config = source
    before = _hashes(root)
    workspace = tmp_path / "comparison"
    frozen = prepare(root, workspace, config, target_count=1)
    assert len(frozen["candidate_ids"]) == 1
    assert len(frozen["snapshot"]["entries"]) == 1
    assert (
        len(
            {
                json.dumps(value, sort_keys=True)
                for value in frozen["branch_initial_hashes"].values()
            }
        )
        == 1
    )
    assert _hashes(root) == before
    with KnowledgeStore(workspace / "checkpoint/knowledge") as knowledge:
        with LearningStore(workspace / "checkpoint/learning", knowledge.store_id) as learning:
            assert knowledge.capture().snapshot_id == frozen["snapshot"]["snapshot_id"]
            assert knowledge.statistics()["published"] == 1
            assert (
                learning.statistics()["entries"] == frozen["prefixes"]["learning"]["head_sequence"]
            )
    results: dict[str, Any] = {}
    for branch in (*BRANCHES, "old-old-reduce"):
        result = asyncio.run(run_branch(workspace, branch))
        assert result["semantic_quality_verified"] is False
        assert result["usage"]["roles"]["caption"]["logical_gateway_calls"] == 0
        assert result["usage"]["roles"]["training_judge"]["logical_gateway_calls"] == 0
        assert "Shared historical prefix is excluded" in result["usage"]["scope_notice"]
        results[branch] = result
        resumed = asyncio.run(run_branch(workspace, branch, resume=True))
        assert resumed["operation_id"] == result["operation_id"]
        assert resumed["active_texts"] == result["active_texts"]
        assert resumed["usage"] == result["usage"]
        if branch != "add-only":
            assert not any(resumed["result"]["calls_this_process"].values())
        with pytest.raises(ContractError, match="requires --resume"):
            asyncio.run(run_branch(workspace, branch))
    assert len(results["add-only"]["active_texts"]) == 2
    assert len(results["incremental"]["active_texts"]) == 2
    assert len(results["incremental-reduce"]["active_texts"]) == 1
    assert len(results["old-old-reduce"]["active_texts"]) == 1
    old_report = results["old-old-reduce"]["result"]["result"]["body"]
    assert results["old-old-reduce"]["baseline"]["status"] == "completed"
    assert (
        results["old-old-reduce"]["baseline"]["database_hashes"]
        == results["add-only"]["database_hashes"]
    )
    assert old_report["coverage"]["requested_candidate_ids"] == []
    assert old_report["counters"]["merged"] == 1
    assert _hashes(root) == before


def test_reconstruction_rejects_overwrite_or_tampered_checkpoint(
    source: tuple[Path, Path], tmp_path: Path
) -> None:
    root, config = source
    before = _hashes(root)
    with pytest.raises(ContractError, match="inside source"):
        prepare(root, root / "nested", config)
    workspace = tmp_path / "comparison"
    prepare(root, workspace, config, target_count=0)
    with pytest.raises(ContractError, match="must be new"):
        prepare(root, workspace, config)
    with sqlite3.connect(workspace / "checkpoint/knowledge/knowledge.sqlite") as connection:
        connection.execute("UPDATE metadata SET head_hash=?", ("f" * 64,))
    with pytest.raises(ContractError, match="Checkpoint changed"):
        asyncio.run(run_branch(workspace, "add-only"))
    assert _hashes(root) == before


def test_policy_change_rejected_before_any_branch_call(
    source: tuple[Path, Path], tmp_path: Path
) -> None:
    root, config = source
    workspace = tmp_path / "comparison"
    frozen = prepare(root, workspace, config)
    config.write_text(config.read_text() + "\n[generation_budget]\nmax_calls=1\n", encoding="utf-8")
    with pytest.raises(ContractError, match="configuration changed"):
        asyncio.run(run_branch(workspace, "incremental"))
    assert (
        _hashes(workspace / "branches/incremental")
        == frozen["branch_initial_hashes"]["incremental"]
    )


def test_infeasible_target_is_partial_and_cli_does_not_claim_success(
    source: tuple[Path, Path], tmp_path: Path
) -> None:
    root, config = source
    workspace = tmp_path / "comparison"
    prepare(root, workspace, config, target_count=0)
    assert main(["run", "--workspace", str(workspace), "--branch", "incremental-reduce"]) == 2
    paths = list((workspace / "results/incremental-reduce").glob("*.json"))
    report = json.loads(paths[0].read_text())
    assert report["result"]["status"] == "partial"
    assert report["result"]["result"]["body"]["target_reached"] is False
    assert report["semantic_quality_verified"] is False


def test_complete_old_old_copy_window_recovers_without_overwrite(
    source: tuple[Path, Path], tmp_path: Path
) -> None:
    root, config = source
    workspace = tmp_path / "comparison"
    prepare(root, workspace, config, target_count=1)
    asyncio.run(run_branch(workspace, "add-only"))
    _copy_closed(workspace / "branches/add-only", workspace / "branches/old-old-reduce")
    report = asyncio.run(run_branch(workspace, "old-old-reduce", resume=True))
    assert report["result"]["status"] == "completed"
    assert report["before"]["knowledge"]["published"] == 2
    assert report["after"]["knowledge"]["published"] == 1


def test_comparison_policy_manifest_is_pinned(source: tuple[Path, Path], tmp_path: Path) -> None:
    root, config = source
    workspace = tmp_path / "comparison"
    prepare(root, workspace, config)
    path = workspace / "comparison.json"
    value = json.loads(path.read_text())
    value["maintenance_policy"]["max_model_calls"] += 1
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ContractError, match="manifest changed"):
        asyncio.run(run_branch(workspace, "incremental"))


def test_old_old_requires_matching_baseline_report_and_keeps_partial(
    source: tuple[Path, Path], tmp_path: Path
) -> None:
    root, config = source
    config.write_text(
        config.read_text() + "\n[maintenance.capacity]\nmax_entries=1\n", encoding="utf-8"
    )
    workspace = tmp_path / "comparison"
    prepare(root, workspace, config, target_count=1)
    result = asyncio.run(run_branch(workspace, "add-only"))
    assert result["result"]["status"] == "partial"
    paths = list((workspace / "results/add-only").glob("*.json"))
    original = paths[0].read_text()
    forged = json.loads(original)
    forged["branch"] = "incremental"
    paths[0].write_text(json.dumps(forged), encoding="utf-8")
    with pytest.raises(ContractError, match="no matching"):
        asyncio.run(run_branch(workspace, "old-old-reduce"))
    assert not (workspace / "branches/old-old-reduce").exists()
    paths[0].write_text(original, encoding="utf-8")
    reduced = asyncio.run(run_branch(workspace, "old-old-reduce"))
    assert reduced["baseline"]["status"] == "partial"
    assert len(reduced["baseline"]["active_texts"]) == 1
    assert reduced["semantic_quality_verified"] is False


def test_old_old_rejects_baseline_change_between_report_choice_and_copy(
    source: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, config = source
    workspace = tmp_path / "comparison"
    prepare(root, workspace, config, target_count=1)
    asyncio.run(run_branch(workspace, "add-only"))
    original = comparison_module._copy_closed

    def changed_copy(origin: Path, destination: Path) -> dict[str, str]:
        with LearningStore(origin / "learning") as learning:
            learning.put(
                make_artifact("acceptance-test-change", {"reason": "Concurrent fixture writer"})
            )
        return original(origin, destination)

    monkeypatch.setattr(comparison_module, "_copy_closed", changed_copy)
    with pytest.raises(ContractError, match="Copied baseline differs"):
        asyncio.run(run_branch(workspace, "old-old-reduce"))
    assert not (workspace / "starts/old-old-reduce.json").exists()
