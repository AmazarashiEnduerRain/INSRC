"""A1 phase thresholds select real maintenance work without new resource grants."""

import math
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from insrc.domain.codec import ContractError, to_data
from insrc.durable.storage_support import StoreError
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.maintenance import (
    MaintenancePolicy,
    MaintenancePolicyV2,
    MaintenancePolicyV3,
    decode_maintenance_policy,
)
from insrc.learning.store import LearningStore
from tests.test_maintenance import Embedding, Gateway, body, execute, seed


@pytest.fixture
def stores(tmp_path: Path) -> Iterator[tuple[KnowledgeStore, LearningStore]]:
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        with LearningStore(tmp_path / "learning", knowledge.store_id) as learning:
            yield knowledge, learning


class PairEmbedding(Embedding):
    identity = "fixture/a1-controlled-cosine/v1"

    def __init__(self, score: float) -> None:
        super().__init__()
        self.score = score

    async def embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        self.calls += 1
        return tuple(
            (1.0, 0.0) if text.startswith("left") else (self.score, math.sqrt(1 - self.score**2))
            for text in texts
        )


def selections(learning: LearningStore, phase: str) -> list[dict[str, Any]]:
    return [
        body(item)
        for item in learning.artifacts("maintenance-selection")
        if body(item)["phase"] == phase
    ]


def test_versioned_defaults_and_old_wire_fields_are_separate() -> None:
    base, v2, v3 = MaintenancePolicy(), MaintenancePolicyV2(), MaintenancePolicyV3()
    assert base.top_k == v2.top_k == 3 and base.min_similarity == v2.min_similarity == 0.5
    assert v3.top_k == 10
    assert v3.effective_incremental_min_similarity() == 0.7
    assert v3.effective_reduce_min_similarity() == 0.6
    assert v3.min_similarity == 0.5
    for policy in (base, v2, v3):
        assert decode_maintenance_policy(to_data(policy)) == policy
    assert "incremental_min_similarity" not in to_data(base)
    assert "reduce_min_similarity" not in to_data(v2)
    assert to_data(v3) == {
        **to_data(v2),
        "type": "MaintenancePolicyV3",
        "schema_version": "insrc.maintenance-policy/v3",
        "top_k": 10,
        "incremental_min_similarity": 0.7,
        "reduce_min_similarity": 0.6,
    }
    inherited = replace(v3, max_rounds=2, reduce_max_rounds=4)
    assert inherited.effective_reduce_max_rounds() == 4
    assert inherited.effective_refine_max_rounds() == 2


@pytest.mark.parametrize("field", ["incremental_min_similarity", "reduce_min_similarity"])
@pytest.mark.parametrize("value", [True, "0.7", None, float("nan"), float("inf"), -1.01, 1.01])
def test_new_thresholds_reject_invalid_values(field: str, value: Any) -> None:
    with pytest.raises(ContractError):
        MaintenancePolicyV3(**{field: value})


@pytest.mark.parametrize(
    "update",
    [{"type": "MaintenancePolicyV2"}, {"schema_version": "insrc.learning/v1"}, {"extra": 1}],
)
def test_versioned_decoder_rejects_mismatched_wire(update: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        decode_maintenance_policy({**to_data(MaintenancePolicyV3()), **update})


@pytest.mark.parametrize("phase,threshold", [("incremental", 0.7), ("reduce", 0.6)])
@pytest.mark.parametrize("delta,selected", [(-1e-9, False), (0.0, True), (1e-9, True)])
def test_real_phase_threshold_is_inclusive(
    stores: tuple[KnowledgeStore, LearningStore],
    phase: str,
    threshold: float,
    delta: float,
    selected: bool,
) -> None:
    knowledge, learning = stores
    revisions = seed(knowledge, ("left source", "right source"), 1 if phase == "incremental" else 2)
    gateway = Gateway()
    policy = MaintenancePolicyV3(
        incremental=phase == "incremental",
        reduce=phase == "reduce",
        refine=False,
        target_count=1,
        min_similarity=0.99,
    )
    result = body(
        execute(
            stores,
            gateway=gateway,
            embedding=PairEmbedding(threshold + delta),
            candidates=(revisions[1].revision_id,) if phase == "incremental" else (),
            policy=policy,
        )
    )
    rows = selections(learning, phase)
    assert len(rows) == 1 and bool(rows[0]["pairs"]) is selected
    # Incremental still asks for a candidate-only proposal when no neighbor passes.
    expected_calls = 1 if phase == "incremental" else int(selected)
    assert len(gateway.calls) == expected_calls
    assert result["model_usage"]["physical_attempts"] == expected_calls
    if phase == "incremental":
        assert len(gateway.calls[0]["items"]) == 1 + int(selected)
    if selected:
        assert rows[0]["pairs"][0]["similarity"] == pytest.approx(threshold + delta, abs=1e-15)
    assert body(learning.artifacts("maintenance-input")[0])["policy"] == to_data(policy)


@pytest.mark.parametrize("policy_type", [MaintenancePolicy, MaintenancePolicyV2])
@pytest.mark.parametrize("phase", ["incremental", "reduce"])
def test_old_policy_uses_original_shared_threshold(
    stores: tuple[KnowledgeStore, LearningStore], policy_type: type[MaintenancePolicy], phase: str
) -> None:
    knowledge, learning = stores
    revisions = seed(knowledge, ("left source", "right source"), 1 if phase == "incremental" else 2)
    execute(
        stores,
        embedding=PairEmbedding(0.55),
        candidates=(revisions[1].revision_id,) if phase == "incremental" else (),
        policy=policy_type(
            incremental=phase == "incremental",
            reduce=phase == "reduce",
            refine=False,
            target_count=1,
        ),
    )
    assert len(selections(learning, phase)[0]["pairs"]) == 1


@pytest.mark.parametrize(
    "policy,expected",
    [
        (MaintenancePolicy(refine=False, reduce=False), 3),
        (MaintenancePolicyV3(refine=False, reduce=False), 10),
    ],
)
def test_incremental_top_k_applies_to_real_neighborhood(
    stores: tuple[KnowledgeStore, LearningStore], policy: MaintenancePolicy, expected: int
) -> None:
    knowledge, learning = stores
    revisions = seed(knowledge, tuple(f"source {i}" for i in range(13)), 12)
    gateway = Gateway()
    execute(stores, gateway=gateway, candidates=(revisions[-1].revision_id,), policy=policy)
    selected = selections(learning, "incremental")[0]["pairs"]
    assert len(selected) == expected
    assert len(gateway.calls) == 1 and len(gateway.calls[0]["items"]) == expected + 1
    assert [x["right"] for x in selected] == sorted(str(x.revision_id) for x in revisions[:12])[
        :expected
    ]


def test_pair_comparison_and_model_budgets_still_bound_new_neighborhood(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, learning = stores
    revisions = seed(knowledge, tuple(f"source {i}" for i in range(14)), 12)
    policy = MaintenancePolicyV3(
        refine=False, reduce=False, max_pairs=2, max_comparisons=4, max_model_calls=1
    )
    operation, gateway = uuid4(), Gateway()
    candidates = tuple(x.revision_id for x in revisions[12:])
    result = body(
        execute(stores, operation=operation, gateway=gateway, candidates=candidates, policy=policy)
    )
    rows = selections(learning, "incremental")
    assert sum(x["comparisons"] for x in rows) == 4
    assert sum(len(x["pairs"]) for x in rows) == 2
    assert len(gateway.calls) == 1 and result["model_usage"]["physical_attempts"] == 1
    restored = Gateway()
    replay = body(
        execute(stores, operation=operation, gateway=restored, candidates=candidates, policy=policy)
    )
    assert not restored.calls
    assert replay["model_usage"] == result["model_usage"]
    assert replay["resource_usage"]["comparisons"] == 4
    assert replay["resource_usage"]["selected_pairs"] == 2
    assert replay["status"] == result["status"]


def test_model_quota_exhaustion_reopens_without_reset(tmp_path: Path) -> None:
    operation = uuid4()
    policy = MaintenancePolicyV3(refine=False, reduce=False, max_model_calls=1)
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        with LearningStore(tmp_path / "learning", knowledge.store_id) as learning:
            revisions = seed(knowledge, ("original", "candidate one", "candidate two"), 1)
            candidates = tuple(x.revision_id for x in revisions[1:])
            gateway = Gateway()
            first = body(
                execute(
                    (knowledge, learning),
                    operation=operation,
                    gateway=gateway,
                    candidates=candidates,
                    policy=policy,
                )
            )
            assert first["status"] == "deferred" and len(gateway.calls) == 1
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        with LearningStore(tmp_path / "learning", knowledge.store_id) as learning:
            restored = Gateway()
            second = body(
                execute(
                    (knowledge, learning),
                    operation=operation,
                    gateway=restored,
                    candidates=candidates,
                    policy=policy,
                )
            )
            assert not restored.calls and second["model_usage"]["physical_attempts"] == 1
            assert second["status"] == "deferred" and second["stop_reason"] == first["stop_reason"]
            with pytest.raises(StoreError, match="binding_conflict"):
                execute(
                    (knowledge, learning),
                    operation=operation,
                    gateway=restored,
                    candidates=candidates,
                    policy=replace(policy, incremental_min_similarity=0.8),
                )
            assert not restored.calls


def test_whole_library_refine_is_not_newly_similarity_gated(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, learning = stores
    seed(knowledge, ("left source", "right source"), 2)
    gateway = Gateway()
    execute(
        stores,
        gateway=gateway,
        embedding=PairEmbedding(0),
        policy=MaintenancePolicyV3(
            incremental=False, reduce=False, incremental_min_similarity=1, reduce_min_similarity=1
        ),
    )
    assert len(gateway.calls) == 1 and gateway.calls[0]["phase"] == "refine"
    assert len(gateway.calls[0]["items"]) == 2
    assert not selections(learning, "refine_cross_group")
