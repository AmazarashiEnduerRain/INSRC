"""XSkill-aligned MaintenancePolicyV4: cross-group threshold, zero-LLM direct admission and min refine size."""

import asyncio
import math
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from insrc.domain.codec import ContractError, to_data
from insrc.knowledge.contracts import ActiveCapacity, PublicationState
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import KnowledgeArtifact
from insrc.learning.generation import TextExecutor
from insrc.learning.maintenance import (
    MaintenancePolicy,
    MaintenancePolicyV2,
    MaintenancePolicyV3,
    MaintenancePolicyV4,
    decode_maintenance_policy,
    maintain,
)
from insrc.learning.maintenance_prompts import MAINTENANCE_PROFILE, SEMANTIC_PUBLICATION_PROFILE
from insrc.learning.mutation import (
    ConservativeSemanticGate,
    MutationProposal,
    SemanticMaintenanceGate,
    TextGatePolicy,
)
from insrc.learning.store import LearningStore
from insrc.workflow.config import load_workflow_config
from insrc.workflow.fixtures import WorkflowFixtureGateway
from tests.test_maintenance import NOW, SCOPE, Embedding, Gateway, body, execute, seed


@pytest.fixture
def stores(tmp_path: Path) -> Iterator[tuple[KnowledgeStore, LearningStore]]:
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        with LearningStore(tmp_path / "learning", knowledge.store_id) as learning:
            yield knowledge, learning


class CosineEmbedding(Embedding):
    """Map exact prefixes to controlled cosine vectors for deterministic threshold checks."""

    identity = "fixture/v4-controlled-cosine/v1"
    dimensions = 3

    def __init__(self, cross_score: float = 0.0, candidate_score: float = 0.0) -> None:
        super().__init__()
        self.cross_score = cross_score
        self.candidate_score = candidate_score

    async def embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        self.calls += 1
        rows: list[tuple[float, ...]] = []
        for text in texts:
            if text.startswith("cand:"):
                score = self.candidate_score
                rows.append((score, math.sqrt(max(0.0, 1.0 - score**2)), 0.0))
            elif text.startswith("anchor:"):
                rows.append((1.0, 0.0, 0.0))
            elif text.startswith("cross:"):
                score = self.cross_score
                rows.append((score, math.sqrt(max(0.0, 1.0 - score**2)), 0.0))
            else:
                # Orthogonal unit vector in third dimension so unrelated entries remain < threshold.
                rows.append((0.0, 0.0, 1.0))
        return tuple(rows)


def _selections(learning: LearningStore, phase: str) -> list[dict[str, Any]]:
    return [
        body(item)
        for item in learning.artifacts("maintenance-selection")
        if body(item)["phase"] == phase
    ]


def test_v4_schema_defaults_identity_isolation_and_invalid_values() -> None:
    v1, v2, v3, v4 = (
        MaintenancePolicy(),
        MaintenancePolicyV2(),
        MaintenancePolicyV3(),
        MaintenancePolicyV4(),
    )
    assert v4.schema_version == "insrc.maintenance-policy/v4"
    assert v4.effective_incremental_min_similarity() == 0.70
    assert v4.effective_reduce_min_similarity() == 0.60
    assert v4.effective_refine_cross_group_min_similarity() == 0.60
    assert v4.effective_incremental_publish_without_neighbors() is True
    assert v4.effective_refine_min_entries() == 10
    assert v4.top_k == 10

    assert v1.effective_refine_cross_group_min_similarity() == 0.50
    assert v2.effective_refine_cross_group_min_similarity() == 0.50
    assert v3.effective_refine_cross_group_min_similarity() == 0.50
    for old in (v1, v2, v3):
        assert old.effective_incremental_publish_without_neighbors() is False
        assert old.effective_refine_min_entries() == 1
        encoded = to_data(old)
        assert "refine_cross_group_min_similarity" not in encoded
        assert "incremental_publish_without_neighbors" not in encoded
        assert "refine_min_entries" not in encoded
        assert decode_maintenance_policy(encoded) == old

    assert to_data(v4) == {
        **to_data(v3),
        "type": "MaintenancePolicyV4",
        "schema_version": "insrc.maintenance-policy/v4",
        "refine_cross_group_min_similarity": 0.60,
        "incremental_publish_without_neighbors": True,
        "refine_min_entries": 10,
    }
    assert decode_maintenance_policy(to_data(v4)) == v4

    for invalid_similarity in (True, "0.6", None, float("nan"), float("inf"), -1.01, 1.01):
        with pytest.raises(ContractError):
            MaintenancePolicyV4(refine_cross_group_min_similarity=invalid_similarity)  # type: ignore[arg-type]
    for invalid_flag in (1, 0, "true", None):
        with pytest.raises(ContractError):
            MaintenancePolicyV4(incremental_publish_without_neighbors=invalid_flag)  # type: ignore[arg-type]
    for invalid_min_entries in (True, False, 0, -1, 1025, 1.5, "10"):
        with pytest.raises(ContractError):
            MaintenancePolicyV4(refine_min_entries=invalid_min_entries)  # type: ignore[arg-type]

    for update in (
        {"type": "MaintenancePolicyV3"},
        {"schema_version": "insrc.maintenance-policy/v3"},
        {"extra": 1},
    ):
        with pytest.raises(ContractError):
            decode_maintenance_policy({**to_data(v4), **update})


def test_workflow_config_loads_v4_and_rejects_profile_mixing(tmp_path: Path) -> None:
    path = tmp_path / "workflow.toml"
    path.write_text(
        '[workflow]\nprofile="fixture"\n[maintenance]\nprofile="xskill-aligned/v4"\n',
        encoding="utf-8",
    )
    default_v4 = load_workflow_config(path)
    assert type(default_v4.maintenance) is MaintenancePolicyV4
    assert default_v4.maintenance.effective_incremental_min_similarity() == 0.70
    assert default_v4.maintenance.effective_reduce_min_similarity() == 0.60
    assert default_v4.maintenance.effective_refine_cross_group_min_similarity() == 0.60
    assert default_v4.maintenance.effective_incremental_publish_without_neighbors() is True
    assert default_v4.maintenance.effective_refine_min_entries() == 10

    path.write_text(
        "[workflow]\n"
        'profile="fixture"\n'
        "[maintenance]\n"
        'profile="xskill-aligned/v4"\n'
        "refine_cross_group_min_similarity=0.65\n"
        "incremental_publish_without_neighbors=false\n"
        "refine_min_entries=5\n",
        encoding="utf-8",
    )
    custom_v4 = load_workflow_config(path)
    assert type(custom_v4.maintenance) is MaintenancePolicyV4
    assert custom_v4.maintenance.effective_refine_cross_group_min_similarity() == 0.65
    assert custom_v4.maintenance.effective_incremental_publish_without_neighbors() is False
    assert custom_v4.maintenance.effective_refine_min_entries() == 5

    path.write_text(
        '[workflow]\nprofile="fixture"\n[maintenance]\nprofile="xskill-neighborhoods/v3"\n',
        encoding="utf-8",
    )
    v3_cfg = load_workflow_config(path)
    assert default_v4.manifest() != v3_cfg.manifest()

    for bad_maintenance in (
        "refine_cross_group_min_similarity=0.60\n",
        "incremental_publish_without_neighbors=true\n",
        "refine_min_entries=10\n",
        'profile="xskill-neighborhoods/v3"\nrefine_cross_group_min_similarity=0.60\n',
        'profile="xskill-neighborhoods/v3"\nincremental_publish_without_neighbors=true\n',
        'profile="xskill-neighborhoods/v3"\nrefine_min_entries=10\n',
        'profile="unknown-v5"\n',
    ):
        path.write_text(f'[workflow]\nprofile="fixture"\n[maintenance]\n{bad_maintenance}')
        with pytest.raises(ContractError):
            load_workflow_config(path)


class MappingEmbedding(Embedding):
    identity = "fixture/v4-mapping-cosine/v1"
    dimensions = 4

    def __init__(self, vectors_by_text: Mapping[str, tuple[float, ...]]) -> None:
        super().__init__()
        self.vectors_by_text = vectors_by_text

    async def embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        self.calls += 1
        return tuple(self.vectors_by_text.get(text, (0.0, 0.0, 0.0, 1.0)) for text in texts)


@pytest.mark.parametrize("delta,selected", [(-1e-9, False), (0.0, True), (1e-9, True)])
def test_v4_refine_cross_group_threshold_exact_boundary(
    stores: tuple[KnowledgeStore, LearningStore], delta: float, selected: bool
) -> None:
    knowledge, learning = stores
    revisions = seed(knowledge, ("t0", "t1", "t2", "t3"), 4)
    ordered = sorted(revisions, key=lambda r: str(r.revision_id))
    # Partition 0: ordered[0], ordered[1]; Partition 1: ordered[2], ordered[3].
    # Cross-group pair between ordered[0] and ordered[2] has cosine = 0.60 + delta; all others orthogonal.
    score = 0.60 + delta
    vectors = {
        ordered[0].text: (1.0, 0.0, 0.0, 0.0),
        ordered[1].text: (0.0, 1.0, 0.0, 0.0),
        ordered[2].text: (score, 0.0, math.sqrt(1 - score**2), 0.0),
        ordered[3].text: (0.0, 0.0, 0.0, 1.0),
    }
    gateway = Gateway()
    policy = MaintenancePolicyV4(
        incremental=False,
        reduce=False,
        small_library_size=2,
        group_size=2,
        refine_min_entries=4,
        max_rounds=1,
        min_similarity=0.99,
    )
    execute(
        stores,
        gateway=gateway,
        embedding=MappingEmbedding(vectors),
        policy=policy,
    )
    rows = _selections(learning, "refine_cross_group")
    assert len(rows) == 1
    assert bool(rows[0]["pairs"]) is selected
    if selected:
        assert rows[0]["pairs"][0]["similarity"] == pytest.approx(score, abs=1e-15)
        assert any(call["group_kind"] == "cross_group" for call in gateway.calls)
    else:
        assert all(call["group_kind"] != "cross_group" for call in gateway.calls)


@pytest.mark.parametrize(
    "policy_type", [MaintenancePolicy, MaintenancePolicyV2, MaintenancePolicyV3]
)
def test_legacy_policies_keep_min_similarity_for_refine_cross_group(
    stores: tuple[KnowledgeStore, LearningStore], policy_type: type[MaintenancePolicy]
) -> None:
    knowledge, learning = stores
    revisions = seed(knowledge, ("t0", "t1", "t2", "t3"), 4)
    ordered = sorted(revisions, key=lambda r: str(r.revision_id))
    score = 0.55  # Above legacy min_similarity=0.50, below V4's 0.60.
    vectors = {
        ordered[0].text: (1.0, 0.0, 0.0, 0.0),
        ordered[1].text: (0.0, 1.0, 0.0, 0.0),
        ordered[2].text: (score, 0.0, math.sqrt(1 - score**2), 0.0),
        ordered[3].text: (0.0, 0.0, 0.0, 1.0),
    }
    gateway = Gateway()
    execute(
        stores,
        gateway=gateway,
        embedding=MappingEmbedding(vectors),
        policy=policy_type(
            incremental=False,
            reduce=False,
            small_library_size=2,
            group_size=2,
            max_rounds=1,
        ),
    )
    rows = _selections(learning, "refine_cross_group")
    assert len(rows) == 1 and len(rows[0]["pairs"]) == 1
    assert any(call["group_kind"] == "cross_group" for call in gateway.calls)


def test_incremental_no_neighbor_direct_publish_skips_llm_only_when_enabled(
    tmp_path: Path,
) -> None:
    # 1. Empty library first candidate -> 0 LLM calls.
    with (
        KnowledgeStore(tmp_path / "empty-k") as knowledge,
        LearningStore(tmp_path / "empty-l", knowledge.store_id) as learning,
    ):
        candidate = seed(knowledge, ("cand: first entry.",), 0)[0]
        gateway, embedding = Gateway(), CosineEmbedding()
        report = body(
            execute(
                (knowledge, learning),
                gateway=gateway,
                embedding=embedding,
                candidates=(candidate.revision_id,),
                policy=MaintenancePolicyV4(reduce=False),
            )
        )
        assert not gateway.calls and embedding.calls == 0
        assert report["status"] == "completed"
        assert report["model_usage"]["physical_attempts"] == 0
        assert report["counters"]["published"] == 1
        assert report["generation_ids"] == []
        assert knowledge.current(candidate.revision_id).state == PublicationState.PUBLISHED
        unit_input = body(learning.artifacts("maintenance-unit-input")[0])
        assert unit_input["direct_publish"] is True
        unit = body(learning.artifacts("maintenance-unit")[0])
        assert unit["generation_id"] is None
        assert unit["proposal"] == to_data(
            MutationProposal(
                action="keep",
                parent_ids=(candidate.revision_id,),
                reason="no_similar_neighbors_direct_publish",
            )
        )

    # 2. Existing library with neighbor < 0.70 -> 0 LLM calls; >= 0.70 -> 1 LLM call.
    for score, expect_calls in ((0.69, 0), (0.70, 1)):
        with (
            KnowledgeStore(tmp_path / f"sim-{score}-k") as knowledge,
            LearningStore(tmp_path / f"sim-{score}-l", knowledge.store_id) as learning,
        ):
            _, candidate = seed(knowledge, ("anchor: existing.", "cand: incoming."), 1)
            gateway = Gateway()
            report = body(
                execute(
                    (knowledge, learning),
                    gateway=gateway,
                    embedding=CosineEmbedding(candidate_score=score),
                    candidates=(candidate.revision_id,),
                    policy=MaintenancePolicyV4(reduce=False),
                )
            )
            assert len(gateway.calls) == expect_calls
            assert report["model_usage"]["physical_attempts"] == expect_calls
            assert knowledge.current(candidate.revision_id).state == PublicationState.PUBLISHED

    # 3. Direct publish disabled on V4 -> always calls LLM even with 0 neighbors and no direct_publish flag.
    with (
        KnowledgeStore(tmp_path / "off-k") as knowledge,
        LearningStore(tmp_path / "off-l", knowledge.store_id) as learning,
    ):
        candidate = seed(knowledge, ("cand: first entry.",), 0)[0]
        gateway = Gateway()
        execute(
            (knowledge, learning),
            gateway=gateway,
            embedding=CosineEmbedding(),
            candidates=(candidate.revision_id,),
            policy=MaintenancePolicyV4(reduce=False, incremental_publish_without_neighbors=False),
        )
        assert len(gateway.calls) == 1
        unit_input = body(learning.artifacts("maintenance-unit-input")[0])
        assert "direct_publish" not in unit_input


@pytest.mark.parametrize("limit_kind", ("index", "comparisons", "pairs"))
def test_truncated_incremental_scan_never_skips_llm(tmp_path: Path, limit_kind: str) -> None:
    with (
        KnowledgeStore(tmp_path / "k") as knowledge,
        LearningStore(tmp_path / "l", knowledge.store_id) as learning,
    ):
        _, _, candidate = seed(
            knowledge,
            ("anchor: published 1.", "anchor: published 2.", "cand: candidate."),
            2,
        )
        kwargs: dict[str, Any] = {"reduce": False, "refine": False}
        candidate_score = 0.0
        if limit_kind == "index":
            kwargs["max_index_entries"] = 1
        elif limit_kind == "comparisons":
            kwargs["max_comparisons"] = 1
        else:
            # 2 neighbors match at >= 0.70, but max_pairs=1 drops one -> unselected > 0.
            kwargs["max_pairs"] = 1
            candidate_score = 0.90
        gateway = Gateway()
        report = body(
            execute(
                (knowledge, learning),
                gateway=gateway,
                embedding=CosineEmbedding(candidate_score=candidate_score),
                candidates=(candidate.revision_id,),
                policy=MaintenancePolicyV4(**kwargs),
            )
        )
        assert len(gateway.calls) == 1
        assert report["model_usage"]["physical_attempts"] == 1
        unit_input = body(learning.artifacts("maintenance-unit-input")[0])
        assert "direct_publish" not in unit_input


def test_direct_publish_capacity_deferral_readmits_with_zero_llm_calls(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, learning = stores
    _, _, candidate = seed(
        knowledge,
        ("anchor: duplicate.", "anchor: duplicate.", "cand: orthogonal."),
        2,
    )
    gateway = Gateway()
    policy = MaintenancePolicyV4(
        refine=False,
        capacity=ActiveCapacity(max_entries=2),
    )
    report = body(
        execute(
            stores,
            gateway=gateway,
            embedding=CosineEmbedding(candidate_score=0.0),
            candidates=(candidate.revision_id,),
            policy=policy,
        )
    )
    # Incremental direct_publish needs 0 LLM calls; reduce runs 1 LLM merge; admit reuses with 0 calls.
    assert [x["phase"] for x in gateway.calls] == ["reduce"]
    assert report["counters"]["merged"] == 1
    assert report["counters"]["published"] == 1
    assert report["after"]["count"] == 2
    assert knowledge.current(candidate.revision_id).state == PublicationState.PUBLISHED
    assert not report["coverage"]["unprocessed_candidate_ids"]
    admission = next(
        body(item)
        for item in learning.artifacts("maintenance-unit")
        if body(item)["phase"] == "admission"
    )
    assert admission["generation_id"] is None and admission["status"] == "committed"


@pytest.mark.parametrize("crash_kind", ("text-mutation", "maintenance-unit"))
def test_direct_publish_crash_recovery_without_generation_id(
    stores: tuple[KnowledgeStore, LearningStore],
    monkeypatch: pytest.MonkeyPatch,
    crash_kind: str,
) -> None:
    knowledge, learning = stores
    candidate = seed(knowledge, ("cand: crash-safe direct publish.",), 0)[0]
    operation = uuid4()
    policy = MaintenancePolicyV4(reduce=False, refine=False)

    original_put = learning.put
    tripped = False

    def crash_once(artifact: KnowledgeArtifact) -> KnowledgeArtifact:
        nonlocal tripped
        if artifact.kind == crash_kind and not tripped:
            tripped = True
            raise RuntimeError(f"Simulated crash before {crash_kind}.")
        return original_put(artifact)

    monkeypatch.setattr(learning, "put", crash_once)
    with pytest.raises(RuntimeError, match="Simulated crash"):
        execute(
            stores,
            operation=operation,
            gateway=Gateway(),
            embedding=CosineEmbedding(),
            candidates=(candidate.revision_id,),
            policy=policy,
        )
    assert knowledge.current(candidate.revision_id).state == PublicationState.PUBLISHED
    assert not learning.artifacts("maintenance-unit")

    monkeypatch.setattr(learning, "put", original_put)
    resumed_gateway = Gateway()
    resumed = body(
        execute(
            stores,
            operation=operation,
            gateway=resumed_gateway,
            embedding=CosineEmbedding(),
            candidates=(candidate.revision_id,),
            policy=policy,
        )
    )
    assert not resumed_gateway.calls
    assert resumed["status"] == "completed"
    assert resumed["counters"]["published"] == 1
    unit = body(learning.artifacts("maintenance-unit")[0])
    assert unit["generation_id"] is None
    assert resumed["generation_ids"] == []
    assert len(learning.artifacts("maintenance-unit")[0].parents) == 2


@pytest.mark.parametrize(
    "gate_factory,profile",
    [
        (TextGatePolicy, None),
        (SemanticMaintenanceGate, MAINTENANCE_PROFILE),
        (ConservativeSemanticGate, SEMANTIC_PUBLICATION_PROFILE),
    ],
)
def test_direct_publish_compatible_with_all_three_gates(
    tmp_path: Path,
    gate_factory: Any,
    profile: str | None,
) -> None:
    with (
        KnowledgeStore(tmp_path / "k") as knowledge,
        LearningStore(tmp_path / "l", knowledge.store_id) as learning,
    ):
        candidate = seed(knowledge, ("cand: gate compatibility.",), 0)[0]
        gate = gate_factory()
        gateway = WorkflowFixtureGateway(
            maintenance_prompt_profile=profile,
            maintenance_gate=gate if profile else None,
        )
        executor = TextExecutor(learning, gateway, SCOPE)
        report = body(
            asyncio.run(
                maintain(
                    knowledge,
                    learning,
                    uuid4(),
                    executor=executor,
                    embedding=CosineEmbedding(),
                    candidate_ids=(candidate.revision_id,),
                    created_at=NOW,
                    policy=MaintenancePolicyV4(reduce=False, refine=False),
                    gate=gate,
                    prompt_profile=profile,
                )
            )
        )
        assert not gateway.calls
        assert report["status"] == "completed"
        assert report["counters"]["published"] == 1
        assert knowledge.current(candidate.revision_id).state == PublicationState.PUBLISHED


@pytest.mark.parametrize("count,expect_calls", [(9, 0), (10, 1)])
def test_v4_refine_min_entries_boundary(tmp_path: Path, count: int, expect_calls: int) -> None:
    with (
        KnowledgeStore(tmp_path / "k") as knowledge,
        LearningStore(tmp_path / "l", knowledge.store_id) as learning,
    ):
        seed(knowledge, tuple(f"item {i}" for i in range(count)), count)
        gateway, embedding = Gateway(), CosineEmbedding()
        report = body(
            execute(
                (knowledge, learning),
                gateway=gateway,
                embedding=embedding,
                policy=MaintenancePolicyV4(incremental=False, reduce=False),
            )
        )
        assert len(gateway.calls) == expect_calls
        assert embedding.calls == expect_calls
        assert report["status"] == "completed"
        if expect_calls == 0:
            assert report["coverage"]["path_stops"]["refine"] == "below_min_entries"
            assert not report["index_ids"]


def test_v4_refine_min_entries_override_and_legacy_behavior(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "v4-k") as knowledge,
        LearningStore(tmp_path / "v4-l", knowledge.store_id) as learning,
    ):
        seed(knowledge, ("item 0", "item 1"), 2)
        gateway = Gateway()
        execute(
            (knowledge, learning),
            gateway=gateway,
            policy=MaintenancePolicyV4(incremental=False, reduce=False, refine_min_entries=2),
        )
        assert len(gateway.calls) == 1 and gateway.calls[0]["phase"] == "refine"

    with (
        KnowledgeStore(tmp_path / "old-k") as knowledge,
        LearningStore(tmp_path / "old-l", knowledge.store_id) as learning,
    ):
        seed(knowledge, ("item 0", "item 1"), 2)
        gateway = Gateway()
        execute(
            (knowledge, learning),
            gateway=gateway,
            policy=MaintenancePolicy(incremental=False, reduce=False),
        )
        assert len(gateway.calls) == 1 and gateway.calls[0]["phase"] == "refine"

    with (
        KnowledgeStore(tmp_path / "old-empty-k") as knowledge,
        LearningStore(tmp_path / "old-empty-l", knowledge.store_id) as learning,
    ):
        report = body(
            execute(
                (knowledge, learning),
                gateway=Gateway(),
                policy=MaintenancePolicy(incremental=False, reduce=False),
            )
        )
        assert report["coverage"]["path_stops"]["refine"] == "empty_library"
        assert len(report["index_ids"]) == 1  # Legacy policy still indexes refine before stopping.
