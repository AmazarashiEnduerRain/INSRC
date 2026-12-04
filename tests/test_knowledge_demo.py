"""The installed package exposes a repeatable, offline knowledge lifecycle slice."""

import json
import subprocess
import sys
from pathlib import Path


def test_installed_knowledge_demo_reopens_without_new_history(tmp_path: Path) -> None:
    command = [
        sys.executable,
        "-I",
        "-m",
        "insrc",
        "knowledge-demo",
        "--store",
        str(tmp_path / "knowledge"),
    ]
    first = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False)
    second = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert first.returncode == second.returncode == 0, (first.stderr, second.stderr)
    created, reopened = json.loads(first.stdout), json.loads(second.stdout)
    assert created == reopened
    assert created["statistics"] == {
        **created["statistics"],
        "operations": 9,
        "revisions": 3,
        "published": 2,
        "snapshots": 3,
        "transitions": 9,
    }
    assert (
        len({created["before_snapshot"], created["refined_snapshot"], created["restored_snapshot"]})
        == 3
    )
    values = json.loads(created["historical_experiences_json"])
    assert set(values.values()) == {"  Check image evidence.\n", "保留符号与空白。"}
    assert created["external_calls"] == 0
