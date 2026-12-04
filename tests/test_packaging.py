"""Installed entry points must work from a directory outside the checkout."""

import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest

from insrc.domain.codec import from_data
from insrc.domain.contracts import RolloutEvent
from insrc.domain.projection import replay


@pytest.mark.parametrize("entry", ["module", "console"])
def test_installed_version_from_unrelated_directory(tmp_path: Path, entry: str) -> None:
    executable = Path(sys.executable).parent / ("insrc.exe" if os.name == "nt" else "insrc")
    command = [sys.executable, "-I", "-m", "insrc"] if entry == "module" else [str(executable)]
    result = subprocess.run(
        [*command, "--version"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"insrc {version('insrc')}"


def test_help_and_unknown_command(tmp_path: Path) -> None:
    help_result = subprocess.run(
        [sys.executable, "-I", "-m", "insrc", "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_result.returncode == 0
    assert "--version" in help_result.stdout
    unknown = subprocess.run(
        [sys.executable, "-I", "-m", "insrc", "inference"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert unknown.returncode == 2
    assert "invalid choice" in unknown.stderr


def test_installed_fake_demo_outputs_replayable_events(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-I", "-m", "insrc", "fake-demo", "--events"],
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stderr
    document = json.loads(result.stdout)
    events = tuple(from_data(event, RolloutEvent) for event in document["events"])
    projection = replay(events)
    assert projection.result is not None and projection.result.final_answer is not None
    assert projection.result.final_answer.text == "42"
    assert document["result"]["final_commit_event_id"] == str(
        projection.result.final_commit_event_id
    )


def test_durable_cli_reopens_without_reexecution(tmp_path: Path) -> None:
    command = [
        sys.executable,
        "-I",
        "-m",
        "insrc",
        "durable-demo",
        "--store",
        str(tmp_path / "runtime"),
        "--events",
    ]
    first = subprocess.run(
        command, cwd=tmp_path, capture_output=True, encoding="utf-8", check=False
    )
    second = subprocess.run(
        command, cwd=tmp_path, capture_output=True, encoding="utf-8", check=False
    )
    assert first.returncode == second.returncode == 0
    created, reopened = json.loads(first.stdout), json.loads(second.stdout)
    assert created["events"] == reopened["events"]
    assert created["fake_invocations_this_process"] == 1
    assert reopened["fake_invocations_this_process"] == 0
    assert created["result"]["final_answer"]["text"] == "42"
