"""Formal C3 commands bind actual knowledge and judgments, not mutable exports."""

import asyncio
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from insrc.domain.codec import ContractError
from insrc.evaluation.judge import ExactJudge
from insrc.experiments.application import run_experiment
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import artifact_body, make_artifact
from insrc.learning.store import LearningStore
from insrc.workflow.application import WorkflowSession
from insrc.workflow.config import load_workflow_config
from insrc.workflow.fixtures import FixtureActor
from tests.experiment_helpers import fixture_config, prepared_shard


def inputs(tmp_path: Path) -> tuple[Path, Path, tuple[Path, ...], Path]:
    config = fixture_config(tmp_path)
    shards = (
        prepared_shard(tmp_path, "train", ("train/0",)),
        prepared_shard(tmp_path, "eval", ("test/0", "test/1"), role="evaluation", rollouts=2),
    )
    judge = tmp_path / "judge.toml"
    judge.write_text('[primary]\nkind="exact"\n', encoding="utf-8")
    root = tmp_path / "experiment"
    assert asyncio.run(run_experiment(root, config, shards))["status"] == "ready"
    return root, config, shards, judge


def invoke(
    args: tuple[Path, Path, tuple[Path, ...], Path], phase: str, **kwargs: Any
) -> dict[str, Any]:
    root, config, shards, judge = args
    return asyncio.run(
        run_experiment(
            root, config, shards, phase=phase, resume=True, judge_config_path=judge, **kwargs
        )
    )


def test_complete_scoring_and_offline_recompute_ignore_export_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = inputs(tmp_path)
    exports = tmp_path / "exports"
    first = invoke(args, "evaluate-scored", output=exports)
    assert first["status"] == "completed"
    assert first["metrics"]["requested"] == first["metrics"]["scored"] == 4
    assert first["metrics"]["correct"] == 4
    assert first["calls_this_process"]["evaluation_judge"] == 4
    assert first["external_calls"] == 0
    assert first["budget_comparison"] == "not-token-budget-matched"
    assert first["usage"]["external_network_calls"] == 0
    exported = exports / (first["report_id"] + ".json")
    assert json.loads(exported.read_text())["metrics"] == first["metrics"]
    exported.write_text('{"correct":999}', encoding="utf-8")

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Cached scoring or report invoked a model")

    monkeypatch.setattr(FixtureActor, "reply", forbidden)
    monkeypatch.setattr(ExactJudge, "judge", forbidden)
    for phase in ("score", "report", "evaluate-scored"):
        repeated = invoke(args, phase)
        assert repeated["report_id"] == first["report_id"]
        assert repeated["metrics"] == first["metrics"] and repeated["usage"] == first["usage"]
        assert not any(repeated["calls_this_process"].values())


def test_scoring_before_inference_does_not_lock_missing_slots(tmp_path: Path) -> None:
    args = inputs(tmp_path)
    missing = invoke(args, "score")
    assert missing["status"] == "partial"
    assert missing["metrics"]["missing"] == 4 and missing["metrics"]["scored"] == 0
    assert not any(missing["calls_this_process"].values())
    report = invoke(args, "report")
    assert report["report_id"] == missing["report_id"]
    complete = invoke(args, "evaluate-scored")
    assert complete["status"] == "completed" and complete["metrics"]["scored"] == 4
    assert complete["report_id"] != missing["report_id"]


def test_changed_judge_requires_new_campaign_without_repeating_actor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = inputs(tmp_path)
    first = invoke(args, "evaluate-scored")
    args[3].write_text('[primary]\nkind="exact"\ntimeout_seconds=11\n', encoding="utf-8")

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Judge policy change must not rerun actor")

    monkeypatch.setattr(FixtureActor, "reply", forbidden)
    with pytest.raises(ContractError, match="campaign changed"):
        invoke(args, "evaluate-scored")
    fresh = invoke(args, "score", scoring_name="second")
    assert fresh["campaign_id"] != first["campaign_id"]
    assert fresh["epoch_id"] == first["epoch_id"]
    assert fresh["calls_this_process"] == {"evaluation_judge": 4}
    assert fresh["metrics"] == first["metrics"]
    assert (
        fresh["usage"]["totals"]["logical_gateway_calls"]
        > first["usage"]["totals"]["logical_gateway_calls"]
    )


def test_legacy_c2_runs_are_adopted_only_after_actual_evidence_validation(tmp_path: Path) -> None:
    args = inputs(tmp_path)
    root, config, shards, _ = args
    old = asyncio.run(run_experiment(root, config, shards, phase="evaluate", resume=True))
    assert old["scoring"] == "not-performed-C2"
    scored = invoke(args, "evaluate-scored")
    assert scored["status"] == "completed" and scored["calls_this_process"] == {
        "evaluation_judge": 4
    }


def test_report_requires_prior_epoch_and_campaign_and_never_sends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = inputs(tmp_path)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Report must be offline")

    monkeypatch.setattr(ExactJudge, "judge", forbidden)
    with pytest.raises(ContractError, match="existing evaluation epoch"):
        invoke(args, "report")
    invoke(args, "score")
    with pytest.raises(ContractError, match="existing scoring campaign"):
        invoke(args, "report", scoring_name="absent")


def test_c3_dry_run_is_offline_and_requires_explicit_test_judge(tmp_path: Path) -> None:
    config = fixture_config(tmp_path)
    shard = prepared_shard(tmp_path, "eval", ("eval/0",), role="evaluation")
    root = tmp_path / "absent"
    options: dict[str, Any] = dict(phase="evaluate-scored", resume=True, dry_run=True)
    with pytest.raises(ContractError, match="Explicit evaluation judge"):
        asyncio.run(run_experiment(root, config, (shard,), **options))
    judge = tmp_path / "judge.toml"
    judge.write_text('[primary]\nkind="exact"\n', encoding="utf-8")
    result = asyncio.run(run_experiment(root, config, (shard,), judge_config_path=judge, **options))
    assert result["status"] == "validated" and not root.exists()


def test_duplicate_judge_configuration_is_rejected_before_store_or_inference(
    tmp_path: Path,
) -> None:
    config = fixture_config(tmp_path)
    shard = prepared_shard(tmp_path, "eval", ("eval/0",), role="evaluation")
    judge = tmp_path / "judge.toml"
    judge.write_text('[primary]\nkind="exact"\n[fallback]\nkind="exact"\n', encoding="utf-8")
    root = tmp_path / "absent"
    for dry_run in (True, False):
        with pytest.raises(ContractError, match="Duplicate evaluation judge"):
            asyncio.run(
                run_experiment(
                    root,
                    config,
                    (shard,),
                    phase="evaluate-scored",
                    resume=True,
                    judge_config_path=judge,
                    dry_run=dry_run,
                )
            )
        assert not root.exists()


def test_evaluation_session_rejects_training_before_persisting_input(tmp_path: Path) -> None:
    config = load_workflow_config(fixture_config(tmp_path))

    async def run() -> None:
        async with WorkflowSession(tmp_path / "store", config, read_only_knowledge=True) as session:
            with pytest.raises(ContractError, match="forbids knowledge writes"):
                await session.run_request(
                    {
                        "schema_version": "insrc.workflow-request/v1",
                        "operation_id": str(uuid4()),
                        "action": "maintain",
                        "candidate_ids": [],
                        "trigger": "incremental",
                        "periodic_due": False,
                    },
                    image_root=tmp_path,
                )
            assert not session.learning.artifacts("workflow-input")

    asyncio.run(run())


def test_artifact_suffix_preserves_first_commit_boundary_after_reopen(tmp_path: Path) -> None:
    before, anchor, after = (make_artifact("test-evidence", {"n": n}) for n in range(3))
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        with LearningStore(tmp_path / "learning", knowledge.store_id) as learning:
            for item in (before, anchor, after, before):
                learning.put(item)
            assert learning.artifacts_since(anchor.artifact_id) == (after,)
        with LearningStore(tmp_path / "learning", knowledge.store_id) as reopened:
            assert reopened.artifacts_since(anchor.artifact_id) == (after,)
            assert artifact_body(reopened.artifacts_since(anchor.artifact_id)[0]) == {"n": 2}
