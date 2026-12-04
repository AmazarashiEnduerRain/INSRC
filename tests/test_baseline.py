"""Frozen public workflow loop and honest synthetic baseline metrics."""

import asyncio
import os
from pathlib import Path

import pytest

from insrc.baseline import _write_once, run_baseline
from insrc.domain.codec import ContractError


def test_full_baseline_and_replay(tmp_path: Path) -> None:
    first = asyncio.run(run_baseline(tmp_path / "baseline"))
    second = asyncio.run(run_baseline(tmp_path / "baseline"))
    assert first["status"] == second["status"] == "completed"
    assert first["external_calls"] == second["external_calls"] == 0
    assert first["semantic_quality_verified"] is False
    assert first["fixture"]["evaluation_role"] == "same-task-replay-not-held-out"
    assert first["comparison"] == second["comparison"]
    before, after = first["comparison"]["before"], first["comparison"]["after"]
    assert before["correct"] and after["correct"]
    assert before["answer"] == after["answer"] == "42"
    assert before["exposed_ids"] == []
    assert after["selected_experience_ids"] and after["selected_skill_ids"]
    assert set(after["exposed_ids"]) == {
        *("experience/" + x for x in after["selected_experience_ids"]),
        *("skill/" + x for x in after["selected_skill_ids"]),
    }
    assert first["steps"]["old-only-maintain"]["status"] == "completed"
    assert first["steps"]["initial-snapshot"]["result"]["experience_snapshot"]["entries"] == []
    assert (
        second["steps"]["initial-snapshot"]["result"]
        == first["steps"]["initial-snapshot"]["result"]
    )
    assert first["measurements_this_process"]["python_peak_traced_bytes"] > 0
    assert first["measurements_this_process"]["workflow_calls"]["actor"] == 8
    assert second["measurements_this_process"]["workflow_calls"] == {
        "actor": 0,
        "generation": 0,
        "embedding": 0,
    }
    assert first["measurements_this_process"]["runtime_artifact_blobs"] == 4
    assert first["measurements_this_process"]["event_count"] > 0
    for arm in second["maintenance_comparison"]["arms"].values():
        assert arm["generation_calls_this_process"] == []
        assert arm["embedding_calls_this_process"] == 0


def test_baseline_rejects_modified_frozen_input_without_store(tmp_path: Path) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "baseline.toml").write_text("[workflow]\nprofile='openai'", encoding="utf-8")
    with pytest.raises(ContractError, match="Baseline input changed"):
        asyncio.run(run_baseline(tmp_path))
    assert not (tmp_path / "workflow").exists()


@pytest.mark.parametrize("committed", [False, True])
def test_frozen_input_interruption_never_publishes_partial_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, committed: bool
) -> None:
    path = tmp_path / "request.json"
    link = os.link

    def interrupted(source: Path, target: Path) -> None:
        if committed:
            link(source, target)
        raise OSError("synthetic-interruption")

    monkeypatch.setattr("insrc.files.os.link", interrupted)
    with pytest.raises(OSError, match="synthetic-interruption"):
        _write_once(path, '{"action":"snapshot"}')
    assert path.exists() == committed
    if committed:
        assert path.read_text(encoding="utf-8") == '{"action":"snapshot"}'
    monkeypatch.setattr("insrc.files.os.link", link)
    _write_once(path, '{"action":"snapshot"}')
    assert path.read_text(encoding="utf-8") == '{"action":"snapshot"}'
    assert list(tmp_path.glob(".baseline-*")) == []
