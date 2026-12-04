"""Installed CLI boundary and common-input four-arm comparison, without a provider."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from insrc.domain.codec import strict_json
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.embeddings import HashEmbedding
from insrc.learning.generation import TextExecutor
from insrc.learning.maintenance import MaintenancePolicy, maintain
from insrc.learning.maintenance_demo import _FixtureGateway
from insrc.learning.retrieval import Index, Retriever
from insrc.learning.store import LearningStore
from tests.test_accumulation import Gateway, run
from tests.test_accumulation_operations import NOW
from tests.test_skill_sample_production import freeze_runs, sample


def test_four_arm_demo_and_reopen(tmp_path: Path) -> None:
    command = [sys.executable, "-m", "insrc", "maintenance-demo", "--store", str(tmp_path / "demo")]
    first: dict[str, Any] = json.loads(
        subprocess.check_output(command, text=True, encoding="utf-8")
    )
    second: dict[str, Any] = json.loads(
        subprocess.check_output(command, text=True, encoding="utf-8")
    )
    names = ("none", "incremental", "incremental_reduce", "incremental_reduce_refine")
    assert first["external_calls"] == second["external_calls"] == 0
    assert first["semantic_quality_verified"] is False
    assert set(first["arms"]) == set(names)
    assert [len(first["arms"][name]["published"]) for name in names] == [4, 5, 4, 4]
    assert [first["arms"][name]["coverage"]["passed"] for name in names] == [4, 5, 5, 5]
    assert len({arm["baseline"]["fixture_sha256"] for arm in first["arms"].values()}) == 1
    assert len({json.dumps(arm["budget"], sort_keys=True) for arm in first["arms"].values()}) == 1
    sizes = [
        sum(len(item["text"].encode()) for item in first["arms"][name]["published"])
        for name in names
    ]
    assert sizes[3] < sizes[2]
    for name in names:
        before, after = first["arms"][name], second["arms"][name]
        assert any(
            "If still unreadable, report uncertainty." in x["text"] for x in before["published"]
        )
        assert after["generation_calls_this_process"] == []
        assert after["embedding_calls_this_process"] == 0
        assert {k: v for k, v in before.items() if not k.endswith("_this_process")} == {
            k: v for k, v in after.items() if not k.endswith("_this_process")
        }
    assert first["arms"]["none"]["generation_calls_this_process"] == []
    assert first["arms"]["incremental_reduce_refine"]["generation_calls_this_process"]


def test_formal_rollouts_accumulate_then_publish_and_retrieve(tmp_path: Path) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("vqa", "Inspect the evidence", ()),) * 2)
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        for trajectory in trajectories:
            learning.put(trajectory)
        accumulated = run(knowledge, learning, uuid4(), (sample("vqa", *trajectories),), Gateway())
        candidate_ids = tuple(
            UUID(x) for x in strict_json(accumulated.body_json)["samples"][0]["candidate_ids"]
        )
        assert candidate_ids and not knowledge.capture().entries
        assert learning.published() is None  # Skill has its own publication decision.
        old = knowledge.capture()
        maintained = asyncio.run(
            maintain(
                knowledge,
                learning,
                uuid4(),
                executor=TextExecutor(learning, _FixtureGateway(), uuid4()),
                embedding=HashEmbedding(),
                candidate_ids=candidate_ids,
                created_at=NOW,
                policy=MaintenancePolicy(reduce=False, refine=False),
            )
        )
        assert strict_json(maintained.body_json)["counters"]["published"] == 1
        assert not old.entries and learning.published() is None
        item = knowledge.revision(candidate_ids[0])
        assert len(item.source_event_refs) == 2
        index = asyncio.run(
            Index.build(knowledge.capture(), knowledge.published(), HashEmbedding(), learning)
        )
        found = asyncio.run(Retriever(index).search((item.text,), min_similarity=0.99))
        assert tuple(hit.revision_id for hit in found.hits) == candidate_ids
