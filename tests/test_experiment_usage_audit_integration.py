"""Future experiment audits cover blocked work without upgrading frozen history."""

import asyncio
import json
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from insrc.adapters.http import JsonHttp
from insrc.domain.codec import ContractError
from insrc.evaluation.judge import ExactJudge
from insrc.experiments.application import ExperimentRunner, run_experiment
from insrc.experiments.cli import main
from insrc.experiments.manifest import build_manifest
from insrc.experiments.usage_audit import USAGE_AUDIT_PROFILE
from insrc.knowledge.contracts import digest
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import artifact_body
from insrc.learning.store import LearningStore
from insrc.workflow.application import WorkflowSession
from insrc.workflow.config import load_workflow_config
from insrc.workflow.fixtures import FixtureActor, WorkflowFixtureGateway
from insrc.workflow.observations import ObservedActor
from tests.experiment_helpers import fixture_config, prepared_shard


def audit_config(root: Path) -> Path:
    path = fixture_config(root)
    path.write_text(
        path.read_text().replace(
            "[workflow]\n",
            f'[workflow]\nexperiment_usage_audit_profile="{USAGE_AUDIT_PROFILE}"\n',
        ),
        encoding="utf-8",
    )
    return path


def forbidden(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("Usage audit must not invoke models or tools")


def no_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(FixtureActor, "reply", forbidden)
    monkeypatch.setattr(WorkflowFixtureGateway, "generate", forbidden)
    monkeypatch.setattr(ExactJudge, "judge", forbidden)


def journal_head(root: Path) -> tuple[Any, ...]:
    with sqlite3.connect(root / "learning" / "learning.sqlite") as connection:
        return tuple(connection.execute("SELECT head_sequence,head_hash FROM metadata").fetchone())


def assert_audit(root: Path, result: dict[str, Any]) -> None:
    usage = result["usage"]
    assert usage["usage_version"] == "experiment-observed-usage/v3"
    assert "call_rows" not in usage
    audit = usage["usage_audit"]
    with (
        KnowledgeStore(root / "knowledge") as knowledge,
        LearningStore(root / "learning", knowledge.store_id) as learning,
    ):
        snapshot = learning.artifact(audit["snapshot_id"])
        assert snapshot.kind == "experiment-usage-audit-snapshot"
        assert result["manifest_id"] in snapshot.parents
        assert audit["row_count"] == usage["source_evidence_count"]
        assert artifact_body(learning.artifact(result["report_id"]))["usage"] == usage


@pytest.mark.parametrize(
    ("filename", "expected"),
    (
        (
            "workflow.fixture.toml",
            "5b92d7325244f8a36058c60c0aff79dd22b5bd491de6a8a59a0e8340ab5df92a",
        ),
        (
            "benchmarks/experiment.fixture.example.toml",
            "c4868923f06fa8e5fa18b84aafe95ffa935e4ed9b4a380b65e914903789e1143",
        ),
    ),
)
def test_omitted_profile_keeps_prechange_manifest_bytes(filename: str, expected: str) -> None:
    config = load_workflow_config(Path(__file__).parents[1] / "configs" / filename)
    assert config.experiment_usage_audit_profile is None
    assert "experiment_usage_audit_profile" not in config.manifest()
    assert digest(config.manifest()) == expected
    assert replace(config, experiment_usage_audit_profile=None).manifest() == config.manifest()


@pytest.mark.parametrize("invalid", ('"unknown/v1"', '""', "true", "7", "[]"))
def test_invalid_profile_rejected_before_execution(tmp_path: Path, invalid: str) -> None:
    path = fixture_config(tmp_path)
    path.write_text(
        path.read_text().replace(
            "[workflow]\n", f"[workflow]\nexperiment_usage_audit_profile={invalid}\n"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError):
        load_workflow_config(path)


def test_profile_freezes_new_identity_and_cannot_upgrade_existing_experiment(
    tmp_path: Path,
) -> None:
    path = fixture_config(tmp_path)
    legacy = path.read_bytes()
    old_manifest = load_workflow_config(path).manifest()
    shard = prepared_shard(tmp_path, "train", ("train/0",))
    root = tmp_path / "store"
    first = asyncio.run(run_experiment(root, path, (shard,)))
    assert "usage" not in first
    path = audit_config(tmp_path)
    assert load_workflow_config(path).manifest() != old_manifest
    head = journal_head(root)
    with pytest.raises(ContractError, match="manifest changed"):
        asyncio.run(run_experiment(root, path, (shard,), phase="audit-usage", resume=True))
    assert journal_head(root) == head
    path.write_bytes(legacy)
    repeated = asyncio.run(run_experiment(root, path, (shard,), resume=True))
    assert repeated["report_id"] == first["report_id"] and "usage" not in repeated


def test_blocked_training_audit_is_available_without_epoch_or_judges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = audit_config(tmp_path)
    shard = prepared_shard(tmp_path, "train", ("train/0",))
    root = tmp_path / "store"

    def unavailable(self: FixtureActor, request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "synthetic unavailable"})

    monkeypatch.setattr(FixtureActor, "reply", unavailable)
    blocked = asyncio.run(run_experiment(root, path, (shard,)))
    assert blocked["status"] == "blocked" and blocked["blocked_stage"] == "rollout"
    assert_audit(root, blocked)
    no_calls(monkeypatch)
    audited = asyncio.run(run_experiment(root, path, (shard,), phase="audit-usage", resume=True))
    assert audited["status"] == "completed" and audited["audit_only"] is True
    assert audited["experiment_readiness"] == "not_assessed"
    assert audited["external_calls"] == 0 and audited["calls_this_process"] == {}
    assert audited["usage"] == blocked["usage"]
    assert_audit(root, audited)
    head = journal_head(root)
    repeated = asyncio.run(run_experiment(root, path, (shard,), phase="audit-usage", resume=True))
    assert repeated["report_id"] == audited["report_id"]
    assert journal_head(root) == head
    with (
        KnowledgeStore(root / "knowledge") as knowledge,
        LearningStore(root / "learning", knowledge.store_id) as learning,
    ):
        assert not learning.artifacts("experiment-ready")
        assert not learning.artifacts("experiment-evaluation-epoch")
    resampled = asyncio.run(
        run_experiment(
            root,
            path,
            (shard,),
            phase="resample",
            resume=True,
            batch_index=0,
            from_attempt=0,
            reason="Explicit synthetic failed rollout replacement",
        )
    )
    assert resampled["status"] == "resampled"
    assert resampled["usage"] == audited["usage"]
    assert_audit(root, resampled)


def test_cancelled_training_can_be_audited_without_resending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = audit_config(tmp_path)
    shard = prepared_shard(tmp_path, "train", ("train/0",))
    root = tmp_path / "store"

    async def interrupt() -> None:
        entered = asyncio.Event()

        async def hold(self: ObservedActor, *args: Any) -> Any:
            entered.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(ObservedActor, "complete", hold)
        task = asyncio.create_task(run_experiment(root, path, (shard,)))
        await asyncio.wait_for(entered.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)

    asyncio.run(interrupt())
    no_calls(monkeypatch)
    audited = asyncio.run(run_experiment(root, path, (shard,), phase="audit-usage", resume=True))
    assert audited["status"] == "completed" and audited["external_calls"] == 0
    assert audited["experiment_readiness"] == "not_assessed"
    assert not any(audited["calls_this_process"].values())
    assert_audit(root, audited)


def test_scoring_reuses_same_audit_after_new_evidence_without_self_growth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = audit_config(tmp_path)
    shards = (
        prepared_shard(tmp_path, "train", ("train/0",)),
        prepared_shard(tmp_path, "eval", ("eval/0",), role="evaluation"),
    )
    root = tmp_path / "store"
    trained = asyncio.run(run_experiment(root, path, shards))
    assert trained["status"] == "ready"
    assert_audit(root, trained)
    judge = tmp_path / "judge.toml"
    judge.write_text('[primary]\nkind="exact"\n', encoding="utf-8")
    scored = asyncio.run(
        run_experiment(
            root, path, shards, phase="evaluate-scored", resume=True, judge_config_path=judge
        )
    )
    assert scored["status"] == "completed" and scored["metrics"]["correct"] == 1
    assert scored["usage"]["source_evidence_count"] > trained["usage"]["source_evidence_count"]
    assert (
        scored["usage"]["usage_audit"]["snapshot_id"]
        != trained["usage"]["usage_audit"]["snapshot_id"]
    )
    assert_audit(root, scored)
    no_calls(monkeypatch)
    head = journal_head(root)
    repeated = asyncio.run(
        run_experiment(root, path, shards, phase="report", resume=True, judge_config_path=judge)
    )
    assert repeated["report_id"] == scored["report_id"]
    assert journal_head(root) == head
    audited = asyncio.run(run_experiment(root, path, shards, phase="audit-usage", resume=True))
    assert audited["usage"] == scored["usage"]


def test_audit_cli_requires_frozen_profile_and_resume_but_no_judge(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    path = audit_config(tmp_path)
    shard = prepared_shard(tmp_path, "train", ("train/0",))
    root = tmp_path / "store"
    args = ["--store", str(root), "--config", str(path), "--prepared", str(shard)]
    assert main(["train", *args]) == 0
    capsys.readouterr()
    no_calls(monkeypatch)
    assert main(["audit-usage", *args]) == 2
    capsys.readouterr()
    assert main(["audit-usage", *args, "--resume", "--recover"]) == 2
    capsys.readouterr()
    assert main(["audit-usage", *args, "--resume"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["audit_only"] and result["external_calls"] == 0
    assert result["experiment_readiness"] == "not_assessed"
    fixture_config(tmp_path)
    assert main(["audit-usage", *args, "--resume"]) == 2
    capsys.readouterr()


def test_usage_audit_dry_run_never_opens_store(tmp_path: Path) -> None:
    path = audit_config(tmp_path)
    shard = prepared_shard(tmp_path, "train", ("train/0",))
    root = tmp_path / "absent"
    result = asyncio.run(
        run_experiment(root, path, (shard,), phase="audit-usage", resume=True, dry_run=True)
    )
    assert result["status"] == "validated" and result["external_calls"] == 0
    assert result["store_state_checked"] is False and not root.exists()


def test_remote_profile_audit_needs_no_credentials_or_provider_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("INSRC_USAGE_AUDIT_TEST_UNSET", raising=False)
    model = (
        'base_url="http://127.0.0.1:1/v1"\nmodel="synthetic-audit"\n'
        'api_key_env="INSRC_USAGE_AUDIT_TEST_UNSET"\nallow_loopback_http=true\n'  # pragma: allowlist secret - environment name only
    )
    (tmp_path / "actor.toml").write_text("[model]\n" + model + "[run]\n", encoding="utf-8")
    path = tmp_path / "workflow.toml"
    path.write_text(
        '[workflow]\nprofile="openai"\nactor_config="actor.toml"\n'
        f'experiment_usage_audit_profile="{USAGE_AUDIT_PROFILE}"\n'
        "[generation]\n"
        + model
        + "[embedding]\n"
        + model
        + 'model_version="test/v1"\ndimensions=4\n',
        encoding="utf-8",
    )
    shard = prepared_shard(tmp_path, "eval", ("eval/0",), role="evaluation")
    root = tmp_path / "store"
    monkeypatch.setattr(JsonHttp, "post", forbidden)
    config = load_workflow_config(path)
    manifest, shards = build_manifest((shard,), config)

    async def freeze_only() -> None:
        async with WorkflowSession(root, config, namespaced=True) as session:
            ExperimentRunner(session, manifest, shards, resume=False, recover=False)

    asyncio.run(freeze_only())
    audited = asyncio.run(run_experiment(root, path, (shard,), phase="audit-usage", resume=True))
    assert audited["external_calls"] == 0 and audited["calls_this_process"] == {}
    assert audited["usage"]["source_evidence_count"] == 0
    assert_audit(root, audited)
