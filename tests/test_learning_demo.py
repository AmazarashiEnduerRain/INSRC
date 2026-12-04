"""The installed CLI completes and reopens the full offline knowledge lifecycle."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def run_demo(root: Path) -> dict[str, Any]:
    result = subprocess.run(
        [sys.executable, "-I", "-m", "insrc", "learning-demo", "--store", str(root)],
        cwd=root.parent,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert not result.stderr
    value: dict[str, Any] = json.loads(result.stdout)
    return value


def test_learning_demo_fresh_run_and_reopen_have_stable_facts_without_repeated_calls(
    tmp_path: Path,
) -> None:
    first = run_demo(tmp_path / "learning")
    second = run_demo(tmp_path / "learning")
    assert first["status"] == second["status"] == "completed"
    assert first["result"]["final_answer"]["text"] == "42"
    assert first["generation_calls_this_process"] == [
        "extract",
        "merge",
        "refine",
        "decompose",
        "rewrite",
        "adapt",
    ]
    assert second["generation_calls_this_process"] == []
    assert first["actor_requests_this_process"] == 1
    assert second["actor_requests_this_process"] == 0
    assert first["external_calls"] == second["external_calls"] == 0
    for key in (
        "result",
        "reading_id",
        "reading",
        "knowledge_usage",
        "skill_revision_id",
        "learning_statistics",
        "experience_statistics",
    ):
        assert first[key] == second[key], key
    assert first["learning_statistics"]["attempts"] == 6
    assert first["learning_statistics"]["published"] == 1
    assert first["experience_statistics"]["published"] == 1
    usage = first["knowledge_usage"]
    assert usage["enabled"] is True and usage["reading_id"] == first["reading_id"]
    assert usage["actions"][0]["status"] == "exposed"
    assert usage["actions"][0]["exposed_ids"] == [
        item["kind"] + "/" + item["identity"] for item in usage["selected"]
    ]
    assert all("text" not in item for item in usage["adaptation_inputs"])
    assert all(item["kind"] == "adapted" for item in usage["selected"])
