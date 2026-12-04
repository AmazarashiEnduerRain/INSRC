"""U1 regression suite: multi-batch modify lifecycle, zero-LLM stale reject, and _closure guards."""

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4, uuid5

import pytest

from insrc.domain.codec import ContractError
from insrc.knowledge.contracts import (
    ActiveCapacity,
    ExpectedTransition,
    ExperienceRevision,
    KnowledgeCommand,
    MutationKind,
    Producer,
    PublicationState,
    revision_digest,
)
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import KnowledgeArtifact, artifact_body
from insrc.learning.generation import GenerationBudget, TextExecutor
from insrc.learning.maintenance import MaintenancePolicyV4, maintain
from insrc.learning.mutation import (
    MutationProposal,
    SemanticMaintenanceGate,
    TextGatePolicy,
    TextRegressionCase,
    apply_mutation,
    rollback_mutation,
)
from insrc.learning.store import LearningStore
from tests.test_semantic_maintenance import Embedding, Gateway, seed

NOW = datetime(2026, 12, 3, tzinfo=UTC)


def _seed_published(
    knowledge: KnowledgeStore, texts: tuple[str, ...]
) -> tuple[ExperienceRevision, ...]:
    op = uuid4()
    revisions = tuple(
        ExperienceRevision(
            experience_id=uuid5(op, f"experience/{i}"),
            revision_id=uuid5(op, f"revision/{i}"),
            parent_revision_ids=(),
            source_event_refs=(uuid5(op, f"source/{i}"),),
            import_sources=(),
            producer=Producer(kind="test-modify", version="1"),
            text=text,
            created_at=NOW,
        )
        for i, text in enumerate(texts)
    )
    created = knowledge.execute(
        KnowledgeCommand(
            operation_id=op,
            kind=MutationKind.CREATE,
            created_at=NOW,
            decision_ref="fixture",
            reason="Seed published items.",
            revisions=revisions,
        )
    )
    tokens = {item.revision_id: item.transition_id for item in created.transitions}
    for item in revisions:
        knowledge.execute(
            KnowledgeCommand(
                operation_id=uuid5(op, "publish/" + str(item.revision_id)),
                kind=MutationKind.PUBLISH,
                expected=(
                    ExpectedTransition(
                        revision_id=item.revision_id, transition_id=tokens[item.revision_id]
                    ),
                ),
                created_at=NOW,
                decision_ref="fixture",
                reason="Publish seed item.",
            )
        )
    return revisions


def _create_modify_candidate(
    knowledge: KnowledgeStore,
    parent: ExperienceRevision,
    text: str,
    *,
    tag: str = "modify-1",
    created_at: datetime = NOW,
) -> ExperienceRevision:
    op = uuid4()
    candidate = ExperienceRevision(
        experience_id=parent.experience_id,
        revision_id=uuid5(op, f"revision/{tag}"),
        parent_revision_ids=(parent.revision_id,),
        source_event_refs=(*parent.source_event_refs, uuid5(op, f"source/{tag}")),
        import_sources=parent.import_sources,
        producer=Producer(kind="test-modify", version="1"),
        text=text,
        created_at=created_at,
    )
    knowledge.execute(
        KnowledgeCommand(
            operation_id=op,
            kind=MutationKind.CREATE,
            created_at=created_at,
            decision_ref="fixture",
            reason="Create modify candidate.",
            revisions=(candidate,),
        )
    )
    return candidate


def _run_maintain(
    stores: tuple[KnowledgeStore, LearningStore],
    candidates: tuple[ExperienceRevision, ...],
    *,
    gateway: Gateway | None = None,
    embedding: Any | None = None,
    policy: MaintenancePolicyV4 | None = None,
    gate: TextGatePolicy | None = None,
    operation: UUID | None = None,
    scope: UUID | None = None,
) -> KnowledgeArtifact:
    knowledge, learning = stores
    return asyncio.run(
        maintain(
            knowledge,
            learning,
            operation or uuid4(),
            executor=TextExecutor(
                learning,
                gateway or Gateway(),
                scope or uuid4(),
                GenerationBudget(max_calls=16, max_reserved_output_tokens=16384),
            ),
            embedding=embedding or Embedding(),
            candidate_ids=tuple(item.revision_id for item in candidates),
            created_at=NOW,
            policy=policy or MaintenancePolicyV4(reduce=False, refine=False),
            gate=gate if gate is not None else SemanticMaintenanceGate(),
        )
    )


class _SpyEmbedding(Embedding):
    def __init__(self) -> None:
        self.calls = 0

    async def embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        self.calls += 1
        return await super().embed(texts)


def test_modify_merge_with_published_parent_commits_keeps_identity_and_reopens(
    tmp_path: Path,
) -> None:
    operation, scope = uuid4(), uuid4()
    synthesized = (
        "When visual puzzle options seem inconsistent, verify digital grid against source image "
        "before trusting the inconsistency."
    )
    with (
        KnowledgeStore(tmp_path / "k") as knowledge,
        LearningStore(tmp_path / "l", knowledge.store_id) as learning,
    ):
        parent, _ = seed(knowledge, ("Verify grid against source image.", "Unused"))
        candidate = _create_modify_candidate(
            knowledge, parent, "When options fail, re-check digital grid against source image."
        )
        seen_inputs: list[dict[str, Any]] = []

        def respond(data: dict[str, Any]) -> dict[str, Any]:
            seen_inputs.append(data)
            return {
                "action": "merge",
                "parent_ids": [str(candidate.revision_id), str(parent.revision_id)],
                "text": synthesized,
                "reason": "Combine published parent invariant with candidate exception.",
            }

        embedding = _SpyEmbedding()
        report = artifact_body(
            _run_maintain(
                (knowledge, learning),
                (candidate,),
                gateway=Gateway(respond),
                embedding=embedding,
                operation=operation,
                scope=scope,
            )
        )
        assert report["status"] == "completed"
        assert report["counters"]["merged"] == 1
        assert not report["coverage"]["unprocessed_candidate_ids"]
        assert embedding.calls == 0
        assert len(seen_inputs) == 1
        assert seen_inputs[0]["group_kind"] == "modify_parent"
        assert seen_inputs[0]["neighbors"] == []
        assert [item["revision_id"] for item in seen_inputs[0]["items"]] == [
            str(candidate.revision_id),
            str(parent.revision_id),
        ]
        assert seen_inputs[0]["items"][0]["parent_revision_ids"] == [str(parent.revision_id)]

        selection = artifact_body(learning.artifacts("maintenance-selection")[0])
        assert selection["method"] == "modify_parent_lineage_review"

        published = knowledge.published()
        assert len(published) == 1
        child = published[0]
        assert child.experience_id == parent.experience_id
        assert child.parent_revision_ids == (candidate.revision_id,)
        assert child.text == synthesized
        assert set(child.source_event_refs) == {
            *parent.source_event_refs,
            *candidate.source_event_refs,
        }
        assert knowledge.current(parent.revision_id).state == PublicationState.SUPERSEDED
        assert knowledge.current(candidate.revision_id).state == PublicationState.SUPERSEDED

        mutation = learning.artifacts("text-mutation")[0]
        rolled = rollback_mutation(
            knowledge,
            learning,
            uuid4(),
            mutation,
            created_at=NOW,
            reason="Restore parent before modify synthesis.",
        )
        assert artifact_body(rolled)["status"] == "committed"
        assert knowledge.published() == (parent,)
        assert knowledge.current(candidate.revision_id).state == PublicationState.CANDIDATE
        assert knowledge.current(child.revision_id).state == PublicationState.CANDIDATE

    with (
        KnowledgeStore(tmp_path / "k") as knowledge,
        LearningStore(tmp_path / "l", knowledge.store_id) as learning,
    ):
        replay_gateway = Gateway()
        replay = artifact_body(
            _run_maintain(
                (knowledge, learning),
                (candidate,),
                gateway=replay_gateway,
                operation=operation,
                scope=scope,
            )
        )
        assert replay == report
        assert replay_gateway.calls == 0


def test_modify_keep_under_semantic_gate_publishes_enforces_regressions_and_preserves_literal_gate(
    tmp_path: Path,
) -> None:
    # 1. Valid keep under SemanticMaintenanceGate commits candidate and supersedes parent.
    with (
        KnowledgeStore(tmp_path / "k1") as knowledge,
        LearningStore(tmp_path / "l1", knowledge.store_id) as learning,
    ):
        parent, _ = seed(knowledge, ("When reading analog dial, count ticks carefully.", "Unused"))
        candidate = _create_modify_candidate(
            knowledge,
            parent,
            "When reading an analog dial, verify tick step first and count from nearest label.",
        )
        gateway = Gateway(
            lambda _: {
                "action": "keep",
                "parent_ids": [str(candidate.revision_id)],
                "reason": "Refined guidance preserves dial reading workflow cleanly.",
            }
        )
        report = artifact_body(_run_maintain((knowledge, learning), (candidate,), gateway=gateway))
        assert report["status"] == "completed"
        assert report["counters"]["published"] == 1
        assert knowledge.published() == (candidate,)
        assert knowledge.current(parent.revision_id).state == PublicationState.SUPERSEDED
        assert artifact_body(learning.artifacts("maintenance-unit")[0])["status"] == "committed"

        rolled = rollback_mutation(
            knowledge,
            learning,
            uuid4(),
            learning.artifacts("text-mutation")[0],
            created_at=NOW,
            reason="Revert modify keep publication.",
        )
        assert artifact_body(rolled)["status"] == "committed"
        assert knowledge.published() == (parent,)
        assert knowledge.current(candidate.revision_id).state == PublicationState.CANDIDATE

    # 2. Regression case on published parent P still blocks keep([C]) if fragment omitted.
    with (
        KnowledgeStore(tmp_path / "k2") as knowledge,
        LearningStore(tmp_path / "l2", knowledge.store_id) as learning,
    ):
        parent, _ = seed(knowledge, ("IF visible\nCHECK tick marks\nEXCEPT blurred dial", "Unused"))
        candidate = _create_modify_candidate(knowledge, parent, "IF visible\nCHECK tick marks")
        gate = SemanticMaintenanceGate(
            regression_cases=(
                TextRegressionCase(
                    case_id="require-exception",
                    source_revision_id=parent.revision_id,
                    source_sha256=revision_digest(parent),
                    conditions=("IF visible",),
                    actions=("CHECK tick marks",),
                    exceptions=("EXCEPT blurred dial",),
                ),
            )
        )
        gateway = Gateway(
            lambda _: {
                "action": "keep",
                "parent_ids": [str(candidate.revision_id)],
                "reason": "Shorter version.",
            }
        )
        report = artifact_body(
            _run_maintain((knowledge, learning), (candidate,), gateway=gateway, gate=gate)
        )
        assert report["counters"]["deferred"] == 1
        assert knowledge.published() == (parent,)
        assert (
            artifact_body(learning.artifacts("maintenance-unit")[0])["reason"]
            == "regression_clause_missing"
        )
        assert learning.artifacts("generation-validation-failure")

    # 3. Direct apply_mutation(keep([C])) without unit provenance fails ContractError;
    #    default literal TextGatePolicy still defers with source_lines_changed.
    with (
        KnowledgeStore(tmp_path / "k3") as knowledge,
        LearningStore(tmp_path / "l3", knowledge.store_id) as learning,
    ):
        parent, _ = seed(knowledge, ("Original line A", "Unused"))
        candidate = _create_modify_candidate(knowledge, parent, "Rewritten line B")
        proposal = MutationProposal(
            action="keep", parent_ids=(candidate.revision_id,), reason="Unprovenanced keep"
        )
        with pytest.raises(ContractError):
            apply_mutation(
                knowledge,
                learning,
                uuid4(),
                proposal,
                snapshot=knowledge.capture(),
                candidate_ids=(candidate.revision_id,),
                created_at=NOW,
                gate=SemanticMaintenanceGate(),
            )
        literal = artifact_body(
            _run_maintain(
                (knowledge, learning),
                (candidate,),
                gateway=Gateway(
                    lambda _: {
                        "action": "keep",
                        "parent_ids": [str(candidate.revision_id)],
                        "reason": "Literal keep still blocked on changed lines.",
                    }
                ),
                gate=TextGatePolicy(),
            )
        )
        assert literal["counters"]["deferred"] == 1
        assert (
            artifact_body(learning.artifacts("maintenance-unit")[0])["reason"]
            == "source_lines_changed"
        )
        assert knowledge.published() == (parent,)


def test_modify_reject_preserves_parent_and_allows_stale_parent_reject(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "k") as knowledge,
        LearningStore(tmp_path / "l", knowledge.store_id) as learning,
    ):
        parent, _ = seed(knowledge, ("When reading analog gauge, count ticks carefully.", "Unused"))
        hijacked = _create_modify_candidate(
            knowledge,
            parent,
            "When counting dark pillars in shadows, adjust brightness.",
            tag="hijack",
        )
        report = artifact_body(
            _run_maintain(
                (knowledge, learning),
                (hijacked,),
                gateway=Gateway(
                    lambda _: {
                        "action": "reject",
                        "parent_ids": [str(hijacked.revision_id)],
                        "reason": "Off-domain hijack of gauge experience into shadow counting.",
                    }
                ),
            )
        )
        assert report["status"] == "completed"
        assert report["counters"]["rejected"] == 1
        assert knowledge.published() == (parent,)
        assert knowledge.current(hijacked.revision_id).state == PublicationState.REJECTED


def test_modify_never_pairs_unrelated_neighbor_and_merge_blocks_unreviewed_published_ancestor(
    tmp_path: Path,
) -> None:
    # 1. Even with all-ones cosine embedding, modify candidate C(parent=P) is NOT paired with Q.
    with (
        KnowledgeStore(tmp_path / "k1") as knowledge,
        LearningStore(tmp_path / "l1", knowledge.store_id) as learning,
    ):
        puzzle_p, pillar_q = _seed_published(
            knowledge,
            (
                "When visual puzzle options seem inconsistent, verify source image first.",
                "When counting stacked objects in low contrast, outline boundaries cleanly.",
            ),
        )
        hijacked = _create_modify_candidate(
            knowledge,
            puzzle_p,
            "When counting dark pillars in shadows, adjust brightness without artifacts.",
        )
        seen_items: list[list[str]] = []

        def respond(data: dict[str, Any]) -> dict[str, Any]:
            seen_items.append([item["revision_id"] for item in data["items"]])
            return {
                "action": "reject",
                "parent_ids": [str(hijacked.revision_id)],
                "reason": "Hijacked off-domain modify rejected without touching parent or neighbor.",
            }

        embedding = _SpyEmbedding()
        report = artifact_body(
            _run_maintain(
                (knowledge, learning), (hijacked,), gateway=Gateway(respond), embedding=embedding
            )
        )
        assert embedding.calls == 0
        assert seen_items == [[str(hijacked.revision_id), str(puzzle_p.revision_id)]]
        assert report["status"] == "completed"
        assert set(knowledge.published()) == {puzzle_p, pillar_q}

    # 2. Even via direct apply_mutation under TextGatePolicy, merging [hijacked(parent=P), Q]
    #    without P in proposal.parent_ids is blocked by unreviewed_published_ancestor_in_closure.
    with (
        KnowledgeStore(tmp_path / "k2") as knowledge,
        LearningStore(tmp_path / "l2", knowledge.store_id) as learning,
    ):
        puzzle_p, pillar_q = _seed_published(knowledge, ("Puzzle.", "Counting."))
        hijacked = _create_modify_candidate(knowledge, puzzle_p, "Counting.")
        result = artifact_body(
            apply_mutation(
                knowledge,
                learning,
                uuid4(),
                MutationProposal(
                    action="merge",
                    parent_ids=(hijacked.revision_id, pillar_q.revision_id),
                    text="Counting.",
                    reason="Attempt merge that would silently supersede puzzle_p via _closure.",
                ),
                snapshot=knowledge.capture(),
                candidate_ids=(hijacked.revision_id,),
                created_at=NOW,
                gate=TextGatePolicy(),
            )
        )
        assert result["status"] == "deferred"
        assert result["reason"] == "unreviewed_published_ancestor_in_closure"
        assert set(knowledge.published()) == {puzzle_p, pillar_q}
        assert knowledge.current(puzzle_p.revision_id).state == PublicationState.PUBLISHED
        assert knowledge.current(hijacked.revision_id).state == PublicationState.CANDIDATE


def test_competing_modifies_for_same_parent_handle_commit_then_stale_reject_and_reject_then_commit(
    tmp_path: Path,
) -> None:
    # Case 1: C1 wins -> C2 sees superseded parent -> zero-LLM direct_reject.
    with (
        KnowledgeStore(tmp_path / "k1") as knowledge,
        LearningStore(tmp_path / "l1", knowledge.store_id) as learning,
    ):
        parent, _ = seed(knowledge, ("Verify scale ticks.", "Unused"))
        c1 = _create_modify_candidate(knowledge, parent, "Verify scale ticks and units.", tag="c1")
        c2 = _create_modify_candidate(
            knowledge, parent, "Verify scale ticks twice cleanly.", tag="c2"
        )
        llm_calls: list[str] = []

        def respond(data: dict[str, Any]) -> dict[str, Any]:
            llm_calls.append(data["candidate_id"])
            return {
                "action": "keep",
                "parent_ids": [data["candidate_id"]],
                "reason": "Accept first modify.",
            }

        report = artifact_body(
            _run_maintain((knowledge, learning), (c1, c2), gateway=Gateway(respond))
        )
        assert llm_calls == [str(c1.revision_id)]
        assert report["status"] == "completed"
        assert report["counters"]["published"] == 1
        assert report["counters"]["rejected"] == 1
        assert not report["coverage"]["unprocessed_candidate_ids"]
        assert knowledge.published() == (c1,)
        assert knowledge.current(parent.revision_id).state == PublicationState.SUPERSEDED
        assert knowledge.current(c2.revision_id).state == PublicationState.REJECTED
        units = [artifact_body(u) for u in learning.artifacts("maintenance-unit")]
        assert units[1]["generation_id"] is None
        assert units[1]["reason"] == "decision_recorded"
        assert units[1]["proposal"]["action"] == "reject"
        assert units[1]["proposal"]["reason"] == "modify_parent_already_superseded"
        unit_inputs = [artifact_body(x) for x in learning.artifacts("maintenance-unit-input")]
        assert "direct_reject" not in unit_inputs[0]
        assert unit_inputs[1]["direct_reject"] is True

    # Case 2: C1 rejected -> P remains published -> C2 reviews against P and merges cleanly.
    with (
        KnowledgeStore(tmp_path / "k2") as knowledge,
        LearningStore(tmp_path / "l2", knowledge.store_id) as learning,
    ):
        parent, _ = seed(knowledge, ("Original puzzle check.", "Unused"))
        c1 = _create_modify_candidate(knowledge, parent, "Hijack 1.", tag="c1")
        c2 = _create_modify_candidate(knowledge, parent, "Valid extension 2.", tag="c2")
        calls: list[str] = []

        def respond(data: dict[str, Any]) -> dict[str, Any]:
            calls.append(data["candidate_id"])
            if data["candidate_id"] == str(c1.revision_id):
                return {
                    "action": "reject",
                    "parent_ids": [str(c1.revision_id)],
                    "reason": "Reject invalid modify 1.",
                }
            return {
                "action": "merge",
                "parent_ids": [str(c2.revision_id), str(parent.revision_id)],
                "text": "Original puzzle check with valid extension 2.",
                "reason": "Synthesize second valid modify with parent.",
            }

        report = artifact_body(
            _run_maintain((knowledge, learning), (c1, c2), gateway=Gateway(respond))
        )
        assert calls == [str(c1.revision_id), str(c2.revision_id)]
        assert report["status"] == "completed"
        assert report["counters"]["rejected"] == 1
        assert report["counters"]["merged"] == 1
        assert knowledge.current(c1.revision_id).state == PublicationState.REJECTED
        assert knowledge.current(parent.revision_id).state == PublicationState.SUPERSEDED
        assert knowledge.published()[0].experience_id == parent.experience_id

    # Case 3: Direct apply_mutation(merge([c1, c2])) remains blocked by overlapping_parent_identity.
    with (
        KnowledgeStore(tmp_path / "k3") as knowledge,
        LearningStore(tmp_path / "l3", knowledge.store_id) as learning,
    ):
        parent, _ = seed(knowledge, ("Shared parent.", "Unused"))
        c1 = _create_modify_candidate(knowledge, parent, "Branch A.", tag="a")
        c2 = _create_modify_candidate(knowledge, parent, "Branch B.", tag="b")
        result = artifact_body(
            apply_mutation(
                knowledge,
                learning,
                uuid4(),
                MutationProposal(
                    action="merge",
                    parent_ids=(c1.revision_id, c2.revision_id),
                    text="Combined branch.",
                    reason="Ambiguous branching siblings.",
                ),
                snapshot=knowledge.capture(),
                candidate_ids=(c1.revision_id, c2.revision_id),
                created_at=NOW,
                gate=TextGatePolicy(),
            )
        )
        assert result["status"] == "deferred"
        assert result["reason"] == "overlapping_parent_identity"
        assert knowledge.published() == (parent,)


def test_modify_capacity_deferral_frees_space_and_readmits_with_zero_llm_calls(
    tmp_path: Path,
) -> None:
    class PairEmbedding(Embedding):
        async def embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
            return tuple((0.0, 1.0) if "gauge" in text else (1.0, 0.0) for text in texts)

    with (
        KnowledgeStore(tmp_path / "k") as knowledge,
        LearningStore(tmp_path / "l", knowledge.store_id) as learning,
    ):
        p_a, _, _ = _seed_published(
            knowledge,
            ("Check gauge.", "Duplicate bulky rule one. " * 8, "Duplicate bulky rule two. " * 8),
        )
        longer_a = _create_modify_candidate(
            knowledge, p_a, "Check analog gauge carefully using tick marks and units."
        )
        cap_bytes = len(longer_a.text.encode("utf-8")) + 10
        cap = ActiveCapacity(max_entries=2, max_text_bytes=cap_bytes)
        phases: list[str] = []

        def respond(data: dict[str, Any]) -> dict[str, Any]:
            phases.append(data["phase"])
            if data["phase"] == "incremental":
                return {
                    "action": "keep",
                    "parent_ids": [str(longer_a.revision_id)],
                    "reason": "Publish improved gauge rule.",
                }
            return {
                "action": "merge",
                "parent_ids": [item["revision_id"] for item in data["items"]],
                "text": "Short B.",
                "reason": "Compact bulky entries.",
            }

        report = artifact_body(
            _run_maintain(
                (knowledge, learning),
                (longer_a,),
                gateway=Gateway(respond),
                embedding=PairEmbedding(),
                policy=MaintenancePolicyV4(refine=False, capacity=cap),
            )
        )
        assert phases == ["incremental", "reduce"]
        assert report["status"] == "completed"
        assert report["counters"]["published"] == 1
        assert report["counters"]["merged"] == 1
        assert report["capacity_compliant"] is True
        assert not report["coverage"]["unprocessed_candidate_ids"]
        assert longer_a in knowledge.published()
        assert knowledge.current(p_a.revision_id).state == PublicationState.SUPERSEDED
        units = [artifact_body(item) for item in learning.artifacts("maintenance-unit")]
        assert [(u["phase"], u["status"]) for u in units] == [
            ("incremental", "deferred"),
            ("reduce", "committed"),
            ("admission", "committed"),
        ]
        assert units[-1]["generation_id"] == units[0]["generation_id"]


@pytest.mark.parametrize("mode", ("merge", "keep", "direct_reject"))
@pytest.mark.parametrize("crash_kind", ("text-mutation", "maintenance-unit"))
def test_modify_crash_recovery_replays_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, crash_kind: str
) -> None:
    operation, scope = uuid4(), uuid4()
    with (
        KnowledgeStore(tmp_path / "k") as knowledge,
        LearningStore(tmp_path / "l", knowledge.store_id) as learning,
    ):
        parent, _ = seed(knowledge, ("Parent rule.", "Unused"))
        c1 = _create_modify_candidate(knowledge, parent, "Modify candidate 1.", tag="m1")
        if mode == "direct_reject":
            c2 = _create_modify_candidate(knowledge, parent, "Modify candidate 2.", tag="m2")
            candidates: tuple[ExperienceRevision, ...] = (c1, c2)
        else:
            candidates = (c1,)

        def respond(data: dict[str, Any]) -> dict[str, Any]:
            if mode == "merge":
                return {
                    "action": "merge",
                    "parent_ids": [str(c1.revision_id), str(parent.revision_id)],
                    "text": "Merged parent and modify 1.",
                    "reason": "Synthesize.",
                }
            return {
                "action": "keep",
                "parent_ids": [str(c1.revision_id)],
                "reason": "Publish modify 1.",
            }

        original_put = learning.put
        tripped = False
        unit_count = 0

        def crash_once(artifact: KnowledgeArtifact) -> KnowledgeArtifact:
            nonlocal tripped, unit_count
            if artifact.kind == crash_kind:
                unit_count += 1
                target_hit = 2 if mode == "direct_reject" else 1
                if unit_count == target_hit and not tripped:
                    tripped = True
                    raise RuntimeError(f"Simulated crash on {crash_kind}.")
            return original_put(artifact)

        with monkeypatch.context() as patch:
            patch.setattr(learning, "put", crash_once)
            with pytest.raises(RuntimeError, match="Simulated crash"):
                _run_maintain(
                    (knowledge, learning),
                    candidates,
                    gateway=Gateway(respond),
                    operation=operation,
                    scope=scope,
                )

        recovery_gateway = Gateway(lambda _: pytest.fail("No model recall allowed on recovery"))
        report = artifact_body(
            _run_maintain(
                (knowledge, learning),
                candidates,
                gateway=recovery_gateway,
                operation=operation,
                scope=scope,
            )
        )
        assert report["status"] == "completed"
        assert recovery_gateway.calls == 0
        if mode == "direct_reject":
            assert report["counters"]["published"] == 1
            assert report["counters"]["rejected"] == 1
            assert knowledge.current(c2.revision_id).state == PublicationState.REJECTED
        elif mode == "merge":
            assert report["counters"]["merged"] == 1
            assert knowledge.published()[0].text == "Merged parent and modify 1."
        else:
            assert report["counters"]["published"] == 1
            assert knowledge.published() == (c1,)


@pytest.mark.parametrize("action", ("merge", "keep"))
def test_modify_cas_race_retiring_parent_during_llm_call_reports_stale(
    tmp_path: Path, action: str
) -> None:
    with (
        KnowledgeStore(tmp_path / "k") as knowledge,
        LearningStore(tmp_path / "l", knowledge.store_id) as learning,
    ):
        parent, _ = seed(knowledge, ("Parent before race.", "Unused"))
        candidate = _create_modify_candidate(knowledge, parent, "Improved rule.")

        def race(data: dict[str, Any]) -> dict[str, Any]:
            knowledge.execute(
                KnowledgeCommand(
                    operation_id=uuid4(),
                    kind=MutationKind.RETIRE,
                    expected=(
                        ExpectedTransition(
                            revision_id=parent.revision_id,
                            transition_id=knowledge.current(parent.revision_id).transition_id,
                        ),
                    ),
                    created_at=NOW,
                    decision_ref="concurrent-retire",
                    reason="Concurrent retirement while LLM runs.",
                )
            )
            if action == "merge":
                return {
                    "action": "merge",
                    "parent_ids": [str(candidate.revision_id), str(parent.revision_id)],
                    "text": "Stale synthesis.",
                    "reason": "Race.",
                }
            return {
                "action": "keep",
                "parent_ids": [str(candidate.revision_id)],
                "reason": "Race.",
            }

        report = artifact_body(
            _run_maintain((knowledge, learning), (candidate,), gateway=Gateway(race))
        )
        assert report["counters"]["stale"] == 1
        assert knowledge.current(parent.revision_id).state == PublicationState.RETIRED
        assert knowledge.current(candidate.revision_id).state == PublicationState.CANDIDATE
