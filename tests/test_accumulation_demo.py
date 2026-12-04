"""Installed offline multimodal demo: one sample, two rollouts, candidates and reopen."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from uuid import UUID

from insrc.knowledge.contracts import PublicationState
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.store import LearningStore


def run_demo(root: Path) -> dict[str, Any]:
    process = subprocess.run(
        [sys.executable, "-I", "-m", "insrc", "accumulation-demo", "--store", str(root)],
        cwd=root.parent,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert process.returncode == 0, process.stderr
    assert not process.stderr
    result: dict[str, Any] = json.loads(process.stdout)
    return result


def test_accumulation_demo_reopens_without_models_and_never_publishes_candidates(
    tmp_path: Path,
) -> None:
    root = tmp_path / "demo"
    first, second = run_demo(root), run_demo(root)
    assert first["status"] == second["status"] == "completed"
    assert first["generation_calls_this_process"] == [
        "caption",
        "caption",
        "summary",
        "critique",
        "extract",
        "merge",
        "refine",
    ]
    assert second["generation_calls_this_process"] == []
    assert second["request_audit_this_process"] == []
    assert first["external_calls"] == second["external_calls"] == 0
    assert first["semantic_quality_verified"] is False
    for key in (
        "accumulation_id",
        "accumulation",
        "skill",
        "trajectory_ids",
        "experience_statistics",
        "learning_statistics",
    ):
        assert first[key] == second[key], key
    assert len(first["trajectory_ids"]) == 2
    assert first["published_experiences"] == second["published_experiences"] == 0
    assert not first["published_skill"] and not second["published_skill"]
    assert first["skill"]["status"] == "candidate"
    samples = first["accumulation"]["samples"]
    assert len(samples) == 1 and len(samples[0]["candidate_ids"]) == 1
    with (
        KnowledgeStore(root / "experiences") as knowledge,
        LearningStore(root / "learning", knowledge.store_id) as learning,
    ):
        candidate = knowledge.revision(UUID(samples[0]["candidate_ids"][0]))
        assert knowledge.current(candidate.revision_id).state == PublicationState.CANDIDATE
        assert len(candidate.source_event_refs) == 2
        assert not knowledge.capture().entries and learning.published() is None
        skill = learning.revision(UUID(first["skill"]["revision_id"]))
        assert skill.trajectory_ids == tuple(first["trajectory_ids"])
        assert len(skill.sop_ids) == 1 and not skill.experience_refs
        assert learning.current(skill.revision_id).state == PublicationState.CANDIDATE
    requests = first["request_audit_this_process"]
    by_step = {item["operation"]: item for item in requests}
    assert all(
        item["image_count"] >= 1
        for item in requests
        if item["operation"] in {"caption", "summary", "critique"}
    )
    assert all(
        item["image_count"] == 0
        for item in requests
        if item["operation"] in {"extract", "merge", "refine"}
    )
    assert len(by_step["summary"]["inputs"]["trajectories"]) == 2
    assert len(by_step["extract"]["inputs"]["trajectories"]) == 2
    assert len(by_step["summary"]["inputs"]["evidence"]["captions"]) == 2
    assert len(by_step["extract"]["inputs"]["evidence"]["captions"]) == 2
    assert all(item["text"] for item in by_step["extract"]["inputs"]["evidence"]["captions"])
    assert by_step["critique"]["inputs"]["experiences"] == []
    assert "Both rollouts" in by_step["critique"]["inputs"]["summary"]
    assert "data:image" not in json.dumps(first)
    usage = first["accumulation"]["usage"]
    assert usage["caption"]["external_calls"] == 2
    assert usage["experience"]["external_calls"] == 2
    assert usage["skill"]["external_calls"] == 3
    assert usage["job"]["external_calls"] == 7
