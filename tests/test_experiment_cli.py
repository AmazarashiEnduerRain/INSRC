"""The installed and script CLIs share experiment parsing and application wiring."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

import insrc.experiments.cli as experiment_cli
from insrc.cli import main as package_main
from insrc.domain.codec import ContractError, json_bytes, to_data
from insrc.durable.storage_support import StoreError
from insrc.experiments.cli import main
from insrc.workflow.application import WorkflowSession
from tests.test_experiment_manifest import prepared, source


def settings(tmp_path: Path) -> Path:
    path = tmp_path / "workflow.toml"
    path.write_text(
        '[workflow]\nprofile="fixture"\nfeedback_profile="rollout/v1"\n'
        'knowledge_output_profile="compatible/v2"\nmaintenance_prompt_profile="policy-aware/v2"\n'
        "[accumulation.skill_policy]\nfinal_batch=false\n",
        encoding="utf-8",
    )
    return path


def arguments(tmp_path: Path, phase: str = "train") -> list[str]:
    train = prepared(tmp_path / "train", ("train-one",))
    evaluation = prepared(tmp_path / "evaluation", ("eval-one",), purpose="evaluation")
    args = [phase, "--config", str(settings(tmp_path)), "--store", str(tmp_path / "store")]
    for directory in (*train, *evaluation):
        args += ["--prepared", str(directory)]
    return args


def result(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(capsys.readouterr().out))


def test_prepare_and_training_dry_run_do_not_open_store(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    path, selection = source(tmp_path / "source", tuple(f"train-{i}" for i in range(65)))
    selection_path = tmp_path / "selection.json"
    selection_path.write_bytes(json_bytes(to_data(selection)))
    destination = tmp_path / "prepared"
    prepare_args = [
        "prepare",
        "--source",
        str(path),
        "--image-root",
        str(tmp_path),
        "--selection",
        str(selection_path),
        "--output",
        str(destination),
    ]
    assert main([*prepare_args, "--dry-run"]) == 0
    assert result(capsys)["status"] == "validated" and not destination.exists()
    assert main(prepare_args) == 0
    imported = result(capsys)
    assert imported["status"] == "prepared" and imported["shard_count"] == 2

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Dry-run opened the workflow store")

    monkeypatch.setattr(WorkflowSession, "__init__", forbidden)
    store = tmp_path / "never-opened"
    args = ["train", "--config", str(settings(tmp_path)), "--store", str(store), "--dry-run"]
    for shard in imported["prepared_paths"]:
        args += ["--prepared", shard]
    assert package_main(["experiment", *args]) == 0
    validated = result(capsys)
    assert validated["training_batches"] == 9 and validated["external_calls"] == 0
    assert not store.exists()


def test_cli_fixture_train_evaluate_and_resume_preserve_reports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = arguments(tmp_path)
    exports = tmp_path / "exports"
    args += ["--export", str(exports)]
    assert main(args) == 0
    trained = result(capsys)
    assert trained["status"] == "ready"
    first = {p: p.read_bytes() for p in exports.iterdir()}
    assert first
    assert main([*args, "--resume"]) == 0
    result(capsys)
    assert all(p.read_bytes() == content for p, content in first.items())
    assert main(["evaluate", *args[1:], "--resume"]) == 0
    evaluated = result(capsys)
    assert evaluated["status"] == "completed" and evaluated["failed_rollouts"] == 0
    assert all(p.read_bytes() == content for p, content in first.items())
    assert main(["evaluate", *args[1:]]) == 2
    assert result(capsys)["error"] == "experiment_input_configuration_or_storage_invalid"


def test_resample_cli_forwards_explicit_lineage_and_reason(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    async def capture(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append((args, kwargs))
        return {"status": "resampled", "report_id": "a" * 64}

    monkeypatch.setattr(experiment_cli, "run_experiment", capture)
    args = [
        "resample",
        "--prepared",
        "first",
        "--prepared",
        "second",
        "--config",
        "config.toml",
        "--store",
        str(tmp_path),
        "--resume",
        "--batch-index",
        "4",
        "--from-attempt",
        "1",
        "--reason",
        "Previously failed rollout; explicit new sampling",
        "--workers",
        "2",
        "--batch-size",
        "3",
        "--queue-capacity",
        "7",
        "--max-batch-attempts",
        "4",
        "--publication-policy",
        "no-publish",
        "--partial-policy",
        "accept-partial",
    ]
    assert main(args) == 0
    assert result(capsys)["status"] == "resampled"
    positional, options = calls[0]
    assert positional[2] == (Path("first"), Path("second"))
    assert options["phase"] == "resample" and options["resume"] is True
    assert (options["batch_index"], options["from_attempt"]) == (4, 1)
    assert options["reason"] == "Previously failed rollout; explicit new sampling"
    assert options["workers"] == 2 and options["batch_size"] == 3
    assert options["queue_capacity"] == 7 and options["max_batch_attempts"] == 4
    assert (
        options["publication_policy"] == "no-publish"
        and options["partial_policy"] == "accept-partial"
    )


@pytest.mark.parametrize(
    "outcome", ({"status": "blocked"}, {"status": "completed", "failed_rollouts": 1})
)
def test_noncomplete_or_failed_rollouts_do_not_return_success(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    outcome: dict[str, Any],
) -> None:
    async def capture(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return outcome

    monkeypatch.setattr(experiment_cli, "run_experiment", capture)
    assert (
        main(["train", "--prepared", "unused", "--config", "unused", "--store", str(tmp_path)]) == 2
    )
    assert result(capsys) == outcome


@pytest.mark.parametrize("exception", (ContractError, StoreError, OSError))
def test_errors_never_echo_configuration_or_provider_payloads(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    exception: type[Exception],
) -> None:
    async def fail(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise exception("PRIVATE_PROVIDER_PAYLOAD")

    monkeypatch.setattr(experiment_cli, "run_experiment", fail)
    assert (
        main(["train", "--prepared", "unused", "--config", "unused", "--store", str(tmp_path)]) == 2
    )
    output = capsys.readouterr()
    assert "PRIVATE_PROVIDER_PAYLOAD" not in output.out + output.err
    assert json.loads(output.out)["error"].startswith("experiment_")


def test_package_and_module_help_expose_same_commands() -> None:
    for module in ("insrc", "insrc.experiments.cli"):
        args = [sys.executable, "-m", module]
        if module == "insrc":
            args += ["experiment"]
        completed = subprocess.run([*args, "--help"], capture_output=True, text=True, timeout=30)
        assert completed.returncode == 0, completed.stderr
        commands = "{prepare,train,evaluate,resample,evaluate-scored,score,report,audit-usage}"
        assert commands in completed.stdout
