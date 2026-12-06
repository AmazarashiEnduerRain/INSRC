"""C6 Baseline v2 contract, RSS/usage accounting, caption cache probe, CLI and templates."""

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from insrc import __version__
from insrc import baseline_v2 as baseline_v2_module
from insrc.baseline_v2 import (
    CONTRACT_PATH,
    CONTRACT_VERSION,
    FIXTURE_DATA_PATH,
    REPORT_VERSION,
    baseline_v2_contract,
    run_baseline_v2,
    verify_baseline_v2_contract,
)
from insrc.domain.codec import ContractError
from insrc.learning.caption_cache import CAPTION_CACHE_PROFILE
from insrc.learning.feedback_prompts import DIRECT_FEEDBACK_PROFILE_V4
from insrc.learning.maintenance import MaintenancePolicyV4
from insrc.learning.maintenance_prompts import MAINTENANCE_PROFILE_V4
from insrc.learning.reading import ReadingPolicyV4
from insrc.workflow.config import load_workflow_config
from insrc.workflow.fixtures import FixtureActor


def test_baseline_v2_contract_frozen_with_12_prompts_and_rejects_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    verified = verify_baseline_v2_contract()
    assert verified == baseline_v2_contract()
    assert verified["schema_version"] == CONTRACT_VERSION
    assert verified["baseline_version"] == "v2"
    expected_prompts = {
        "caption",
        "summary",
        "critique",
        "extract",
        "merge",
        "refine",
        "maintenance_incremental",
        "maintenance_reduce",
        "maintenance_refine",
        "decompose",
        "rewrite",
        "adapt",
    }
    assert set(verified["prompts"]) == expected_prompts
    for entry in verified["prompts"].values():
        assert isinstance(entry["version"], str) and entry["version"]
        assert isinstance(entry["sha256"], str) and len(entry["sha256"]) == 64

    bad_contract = tmp_path / "bad_contract.json"
    bad = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    bad["baseline_version"] = "tampered"
    bad_contract.write_text(json.dumps(bad), encoding="utf-8")
    monkeypatch.setattr(baseline_v2_module, "CONTRACT_PATH", bad_contract)
    with pytest.raises(ContractError, match="drift"):
        verify_baseline_v2_contract()
    monkeypatch.undo()

    bad_fixture = tmp_path / "bad_fixture.json"
    fixture_data: dict[str, Any] = json.loads(FIXTURE_DATA_PATH.read_text(encoding="utf-8"))
    fixture_data["expected_answer"] = "99"
    bad_fixture.write_text(json.dumps(fixture_data), encoding="utf-8")
    monkeypatch.setattr(baseline_v2_module, "FIXTURE_DATA_PATH", bad_fixture)
    with pytest.raises(ContractError, match="drift"):
        verify_baseline_v2_contract()


def test_run_baseline_v2_end_to_end_rss_caption_probe_and_zero_call_replay(tmp_path: Path) -> None:
    store = tmp_path / "b2"
    first = asyncio.run(run_baseline_v2(store))
    assert first["status"] == "completed"
    assert first["schema_version"] == REPORT_VERSION
    assert first["baseline_version"] == "v2"
    assert first["replayed_invocation"] is False
    assert first["external_calls"] == 0
    assert first["semantic_quality_verified"] is False
    assert first["usage"]["usage_version"] == "experiment-observed-usage/v3"
    assert first["usage"]["external_network_calls"] == 0
    metrics = first["experiment"]["metrics"]
    assert metrics["requested"] == metrics["completed"] == metrics["scored"] == 2
    assert metrics["correct"] == 2 and metrics["incorrect"] == 0
    assert metrics["missing"] == metrics["judge_unknown"] == metrics["unanswered"] == 0

    probe = first["caption_cache_probe"]
    assert probe["profile"] == CAPTION_CACHE_PROFILE
    assert probe["image_refs_total"] == 5
    assert probe["http_attempts"] == 2
    assert probe["cache_hits"] == 3
    assert probe["mock_http_calls_this_invocation"] == 2
    assert probe["usage_version"] == "experiment-observed-usage/v3"
    assert probe["usage_missing_reasons"] == ["cache_reuse"]

    meas = first["measurements_this_process"]
    assert meas["memory_scope"] == "process-peak-working-set-rss"
    assert meas["process_peak_rss_bytes"] > 0
    current_rss = meas["process_working_set_bytes"]
    assert current_rss is None or current_rss > 0
    assert meas["python_peak_traced_bytes"] > 0
    assert meas["storage_bytes"]["total_bytes"] > 0
    assert all(
        not any(calls.values())
        for calls in first["experiment"]["replay_calls_this_invocation"].values()
    )

    second = asyncio.run(run_baseline_v2(store))
    assert second["replayed_invocation"] is True
    assert second["contract_sha256"] == first["contract_sha256"]
    assert second["usage"] == first["usage"]
    assert (
        second["experiment"]["train_report_id"] == first["experiment"]["train_post_eval_report_id"]
    )
    assert second["experiment"]["evaluate_report_id"] == first["experiment"]["evaluate_report_id"]
    assert second["experiment"]["audit_report_id"] == first["experiment"]["audit_report_id"]
    assert not any(second["experiment"]["train_calls_this_invocation"].values())
    assert second["caption_cache_probe"]["mock_http_calls_this_invocation"] == 0
    assert second["caption_cache_probe"]["text_calls_this_invocation"] == 0
    assert second["caption_cache_probe"]["http_attempts"] == 2
    assert second["caption_cache_probe"]["cache_hits"] == 3
    assert second["external_calls"] == 0


def test_baseline_v2_cli_rejects_wrong_fixed_answer_and_its_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from insrc.cli import main

    original = FixtureActor.reply
    actor_calls = 0

    def wrong_answer(self: FixtureActor, request: httpx.Request) -> httpx.Response:
        nonlocal actor_calls
        actor_calls += 1
        response = original(self, request)
        document = response.json()
        message = document["choices"][0]["message"]
        if message.get("content") == "<answer>42</answer>":
            message["content"] = "<answer>41</answer>"
        return httpx.Response(200, json=document)

    monkeypatch.setattr(FixtureActor, "reply", wrong_answer)
    root = tmp_path / "wrong-answer"
    argv = ["baseline", "--version", "v2", "--store", str(root)]
    assert main(argv) == 2
    assert "error" in json.loads(capsys.readouterr().out)
    assert actor_calls > 0
    calls_after_failure = actor_calls
    # The failed evaluation stays immutable; resume must not turn it into a pass.
    assert main(argv) == 2
    assert "error" in json.loads(capsys.readouterr().out)
    assert actor_calls == calls_after_failure
    with pytest.raises(ContractError, match="arithmetic or coverage regression"):
        asyncio.run(run_baseline_v2(root))


@pytest.mark.parametrize(
    "changed",
    [
        {"requested": 3, "requested_samples": 3, "missing": 1},
        {"correct": 1, "scored": 1, "judge_unknown": 1},
        {"completed": 1, "unanswered": 1},
        {"completed_unjudged": 1},
        {"requested_samples": 1},
        {"run_status": {"completed": 2, "failed": 1}},
    ],
    ids=["partial-perfect-score", "unknown", "unanswered", "unjudged", "sample-loss", "failed"],
)
def test_baseline_v2_rejects_incomplete_fixed_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: dict[str, Any]
) -> None:
    metrics = {
        "requested_samples": 2,
        "requested": 2,
        "completed": 2,
        "scored": 2,
        "correct": 2,
        "incorrect": 0,
        "missing": 0,
        "unanswered": 0,
        "judge_unknown": 0,
        "missing_reference": 0,
        "completed_unjudged": 0,
        "run_status": {
            "completed": 2,
            "failed": 0,
            "missing": 0,
            "pending": 0,
            "recovery_blocked": 0,
            "running": 0,
        },
        **changed,
    }

    async def incomplete_experiment(*args: Any, **kwargs: Any) -> dict[str, Any]:
        if kwargs.get("dry_run"):
            return {"status": "validated"}
        if kwargs["phase"] == "train":
            return {"status": "ready"}
        assert kwargs["phase"] == "evaluate-scored", "Must stop before reporting success"
        return {"status": "completed", "metrics": metrics}

    monkeypatch.setattr(baseline_v2_module, "run_experiment", incomplete_experiment)
    with pytest.raises(ContractError, match="arithmetic or coverage regression"):
        asyncio.run(run_baseline_v2(tmp_path / "incomplete"))


def test_baseline_cli_versions_v1_default_v1_explicit_v2_and_package_version(
    tmp_path: Path,
) -> None:
    ver = subprocess.run(
        [sys.executable, "-B", "-m", "insrc", "--version"],
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        check=False,
        timeout=60,
    )
    assert ver.returncode == 0, ver.stderr
    assert ver.stdout.strip() == f"insrc {__version__}"

    v1_default = subprocess.run(
        [sys.executable, "-B", "-m", "insrc", "baseline", "--store", str(tmp_path / "v1_def")],
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        check=False,
        timeout=120,
    )
    assert v1_default.returncode == 0, v1_default.stderr
    assert json.loads(v1_default.stdout)["schema_version"] == "insrc.baseline-report/v1"

    v1_explicit = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "insrc",
            "baseline",
            "--version",
            "v1",
            "--store",
            str(tmp_path / "v1_exp"),
        ],
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        check=False,
        timeout=120,
    )
    assert v1_explicit.returncode == 0, v1_explicit.stderr
    assert json.loads(v1_explicit.stdout)["schema_version"] == "insrc.baseline-report/v1"

    v2_run = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "insrc",
            "baseline",
            "--version",
            "v2",
            "--store",
            str(tmp_path / "v2_cli"),
        ],
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        check=False,
        timeout=300,
    )
    assert v2_run.returncode == 0, v2_run.stderr
    v2_payload = json.loads(v2_run.stdout)
    assert v2_payload["schema_version"] == REPORT_VERSION
    assert v2_payload["baseline_version"] == "v2"
    assert v2_payload["external_calls"] == 0


def test_c6_templates_load_cleanly_and_remain_isolated_from_c5_v4(tmp_path: Path) -> None:
    configs = Path(__file__).resolve().parents[1] / "configs"
    c6_fixture = load_workflow_config(configs / "workflow.c6.fixture.toml")
    c5_v4_fixture = load_workflow_config(configs / "workflow.c5-v4.fixture.toml")

    assert c6_fixture.caption_cache_profile == CAPTION_CACHE_PROFILE
    assert c5_v4_fixture.caption_cache_profile is None
    assert {
        key: value for key, value in c6_fixture.manifest().items() if key != "caption_cache_profile"
    } == c5_v4_fixture.manifest()

    # Copy example template alongside required referenced files in tmp_path.
    (tmp_path / "actor.toml").write_text(
        '[model]\nbase_url="https://provider.example/v1"\nmodel="actor"\n'
        'api_key_env="INSRC_ACTOR_API_KEY" # pragma: allowlist secret\n'
        '[run]\nallowed_tools=["sum"]\n',
        encoding="utf-8",
    )
    shutil.copy2(configs / "training-judge.example.toml", tmp_path / "training-judge.toml")
    shutil.copy2(configs / "workflow.c6.example.toml", tmp_path / "workflow.c6.example.toml")
    c6_example = load_workflow_config(tmp_path / "workflow.c6.example.toml")
    assert c6_example.profile == "openai"
    assert c6_example.caption_cache_profile == CAPTION_CACHE_PROFILE
    assert c6_example.feedback_profile == DIRECT_FEEDBACK_PROFILE_V4
    assert c6_example.maintenance_prompt_profile == MAINTENANCE_PROFILE_V4
    assert isinstance(c6_example.reading, ReadingPolicyV4)
    assert c6_example.reading.min_similarity == 0.35
    assert isinstance(c6_example.maintenance, MaintenancePolicyV4)
    assert c6_example.maintenance.target_count == 32
