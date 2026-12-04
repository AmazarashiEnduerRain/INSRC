"""Explicit model-proposed rewrites retain provenance, literal opt-in and CAS."""

import asyncio
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from insrc.domain.codec import ContractError, from_data, strict_json, to_data
from insrc.knowledge.contracts import (
    ActiveCapacity,
    ExpectedTransition,
    ExperienceRevision,
    KnowledgeCommand,
    MutationKind,
    Producer,
    PublicationState,
    canonical,
    revision_digest,
)
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.generation import GenerationBudget, TextExecutor, TextReply
from insrc.learning.maintenance import MaintenancePolicy, maintain
from insrc.learning.mutation import (
    MutationProposal,
    SemanticMaintenanceGate,
    TextGatePolicy,
    TextRegressionCase,
    apply_mutation,
    decode_text_gate,
    rollback_mutation,
    text_gate,
)
from insrc.learning.store import LearningStore

NOW = datetime(2026, 12, 1, tzinfo=UTC)
REWRITE = "When an image is blurry, zoom and verify the scale; abstain if unreadable."


@pytest.fixture
def stores(tmp_path: Path) -> Iterator[tuple[KnowledgeStore, LearningStore]]:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        yield knowledge, learning


def seed(
    knowledge: KnowledgeStore,
    texts: tuple[str, str] = (
        "When blurry, zoom; abstain if unreadable.",
        "Verify the scale after zooming.",
    ),
) -> tuple[ExperienceRevision, ExperienceRevision]:
    rows = tuple(
        ExperienceRevision(
            experience_id=uuid4(),
            revision_id=uuid4(),
            parent_revision_ids=(),
            source_event_refs=(uuid4(),),
            import_sources=(),
            producer=Producer(kind="semantic-maintenance-test", version="1"),
            text=text,
            created_at=NOW,
        )
        for text in texts
    )
    knowledge.execute(
        KnowledgeCommand(
            operation_id=uuid4(),
            kind=MutationKind.CREATE,
            revisions=rows,
            created_at=NOW,
            decision_ref="fixture",
            reason="Seed sources.",
        )
    )
    knowledge.execute(
        KnowledgeCommand(
            operation_id=uuid4(),
            kind=MutationKind.PUBLISH,
            expected=(
                ExpectedTransition(
                    revision_id=rows[0].revision_id,
                    transition_id=knowledge.current(rows[0].revision_id).transition_id,
                ),
            ),
            created_at=NOW,
            decision_ref="fixture",
            reason="Publish old source.",
        )
    )
    return rows[0], rows[1]


class Embedding:
    identity = "fixture/semantic-maintenance-embedding/v1"
    dimensions = 2

    async def embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        return tuple((1.0, 0.0) for _ in texts)


class Gateway:
    identity = "fixture/semantic-maintenance/v1"
    max_output_tokens = 1024

    def __init__(self, response: Callable[[dict[str, Any]], dict[str, Any]] | None = None) -> None:
        self.calls = 0
        self.response = response

    async def generate(self, operation: str, inputs_json: str) -> TextReply:
        self.calls += 1
        data = strict_json(inputs_json)
        proposal = (
            self.response(data)
            if self.response
            else {
                "action": "merge",
                "parent_ids": [x["revision_id"] for x in data["items"]],
                "text": REWRITE,
                "reason": "Combine compatible visual inspection steps.",
            }
        )
        return TextReply(status="succeeded", text=canonical(proposal), may_have_been_sent=True)


def run(
    stores: tuple[KnowledgeStore, LearningStore],
    candidate: ExperienceRevision,
    *,
    gate: TextGatePolicy | None = None,
    gateway: Gateway | None = None,
    operation: UUID | None = None,
    scope: UUID | None = None,
    policy: MaintenancePolicy | None = None,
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
                GenerationBudget(max_calls=8, max_reserved_output_tokens=8192),
            ),
            embedding=Embedding(),
            candidate_ids=(candidate.revision_id,),
            created_at=NOW,
            policy=policy or MaintenancePolicy(reduce=False, refine=False),
            gate=gate if gate is not None else SemanticMaintenanceGate(),
        )
    )


def test_old_wire_contract_and_default_literal_gate_remain_unchanged() -> None:
    old = {
        "type": "TextGatePolicy",
        "schema_version": "insrc.learning/v1",
        "required_fragments": [],
        "regression_cases": [],
        "preserve_source_lines": True,
        "retire_authorizations": [],
    }
    assert to_data(TextGatePolicy()) == old
    assert decode_text_gate(old) == from_data(old, TextGatePolicy)
    semantic = SemanticMaintenanceGate()
    assert type(decode_text_gate(to_data(semantic))) is SemanticMaintenanceGate
    assert text_gate(REWRITE, (), semantic) == (False, "semantic_maintenance_context_required")
    with pytest.raises(ContractError):
        SemanticMaintenanceGate(preserve_source_lines=True)


def test_semantic_rewrite_commits_keeps_sources_and_can_rollback(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, learning = stores
    old, incoming = seed(knowledge)
    report = artifact_body(run(stores, incoming))
    assert report["counters"]["merged"] == 1
    assert report["semantic_quality_verified"] is False
    (child,) = knowledge.published()
    assert child.text == REWRITE and set(child.parent_revision_ids) == {
        old.revision_id,
        incoming.revision_id,
    }
    assert set(child.source_event_refs) == {*old.source_event_refs, *incoming.source_event_refs}
    assert knowledge.revision(old.revision_id) == old
    assert knowledge.revision(incoming.revision_id) == incoming
    result = learning.artifacts("text-mutation")[0]
    assert artifact_body(result)["reason"] == "model_proposed_rewrite_unverified"
    rolled = rollback_mutation(
        knowledge,
        learning,
        uuid4(),
        result,
        created_at=NOW,
        reason="Exercise exact historical rollback.",
    )
    assert artifact_body(rolled)["status"] == "committed"
    assert knowledge.published() == (old,)
    assert knowledge.current(incoming.revision_id).state == PublicationState.CANDIDATE


def test_default_still_defers_semantic_rewrite(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, learning = stores
    old, incoming = seed(knowledge)
    report = artifact_body(run(stores, incoming, gate=TextGatePolicy()))
    assert report["counters"]["merged"] == 0 and knowledge.published() == (old,)
    assert (
        artifact_body(learning.artifacts("maintenance-unit")[0])["reason"] == "source_lines_changed"
    )


@pytest.mark.parametrize(
    "constraint", ["required", "condition", "exception", "digest", "forbidden"]
)
def test_semantic_policy_retains_explicit_regressions(
    stores: tuple[KnowledgeStore, LearningStore],
    constraint: str,
) -> None:
    knowledge, learning = stores
    old, incoming = seed(knowledge)
    case = TextRegressionCase(
        case_id="retain-exception",
        source_revision_id=old.revision_id,
        source_sha256="0" * 64 if constraint == "digest" else revision_digest(old),
        conditions=("When blurry",) if constraint == "condition" else ("blurry",),
        actions=("zoom",),
        exceptions=("unreadable.",) if constraint == "exception" else (),
        forbidden_fragments=("verify",) if constraint == "forbidden" else (),
    )
    # Change the output's punctuation for the explicit exception coverage test.
    reply = REWRITE.replace("unreadable.", "unreadable!") if constraint == "exception" else REWRITE
    gateway = Gateway(
        lambda data: {
            "action": "merge",
            "parent_ids": [x["revision_id"] for x in data["items"]],
            "text": reply,
            "reason": "Try rewrite.",
        }
    )
    gate = SemanticMaintenanceGate(
        required_fragments=("mandatory missing fragment",) if constraint == "required" else (),
        regression_cases=(case,),
    )
    report = artifact_body(run(stores, incoming, gate=gate, gateway=gateway))
    assert report["counters"]["merged"] == 0 and knowledge.published() == (old,)
    assert artifact_body(learning.artifacts("maintenance-unit")[0])["reason"] in {
        "required_fragment_missing",
        "regression_clause_missing",
        "regression_source_changed",
        "regression_forbidden_fragment",
    }


def test_semantic_rewrite_preserves_cas(stores: tuple[KnowledgeStore, LearningStore]) -> None:
    knowledge, _ = stores
    old, incoming = seed(knowledge)

    def race(data: dict[str, Any]) -> dict[str, Any]:
        knowledge.execute(
            KnowledgeCommand(
                operation_id=uuid4(),
                kind=MutationKind.RETIRE,
                expected=(
                    ExpectedTransition(
                        revision_id=old.revision_id,
                        transition_id=knowledge.current(old.revision_id).transition_id,
                    ),
                ),
                created_at=NOW,
                decision_ref="independent",
                reason="Independent retirement.",
            )
        )
        return {
            "action": "merge",
            "parent_ids": [x["revision_id"] for x in data["items"]],
            "text": REWRITE,
            "reason": "Stale rewrite.",
        }

    report = artifact_body(run(stores, incoming, gateway=Gateway(race)))
    assert report["counters"]["stale"] == 1 and report["counters"]["merged"] == 0
    assert knowledge.current(old.revision_id).state == PublicationState.RETIRED
    assert knowledge.current(incoming.revision_id).state == PublicationState.CANDIDATE


def test_direct_and_changed_model_proposals_cannot_use_semantic_policy(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, learning = stores
    old, incoming = seed(knowledge)
    proposal = MutationProposal(
        action="merge",
        parent_ids=(old.revision_id, incoming.revision_id),
        text=REWRITE,
        reason="Unsupported manual rewrite.",
    )
    with pytest.raises(ContractError):
        apply_mutation(
            knowledge,
            learning,
            uuid4(),
            proposal,
            snapshot=knowledge.capture(),
            candidate_ids=(incoming.revision_id,),
            created_at=NOW,
            gate=SemanticMaintenanceGate(),
        )
    ordinary = learning.put(make_artifact("ordinary-note", {"text": "manual"}))
    with pytest.raises(ContractError):
        apply_mutation(
            knowledge,
            learning,
            uuid4(),
            proposal,
            snapshot=knowledge.capture(),
            candidate_ids=(incoming.revision_id,),
            created_at=NOW,
            gate=SemanticMaintenanceGate(),
            parents=(ordinary.artifact_id, ordinary.artifact_id),
        )
    assert not learning.artifacts("text-mutation-input")
    run(stores, incoming)
    frozen = learning.artifacts("text-mutation-input")[0]
    # Reusing real model provenance does not authorize different output or parents.
    with pytest.raises(ContractError):
        apply_mutation(
            knowledge,
            learning,
            uuid4(),
            proposal,
            snapshot=knowledge.capture(),
            created_at=NOW,
            gate=SemanticMaintenanceGate(),
            parents=frozen.parents,
        )


def test_semantic_job_reopens_without_new_calls(tmp_path: Path) -> None:
    operation, scope = uuid4(), uuid4()
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        _, candidate = seed(knowledge)
        result = run((knowledge, learning), candidate, operation=operation, scope=scope)
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        gateway = Gateway()
        replay = run(
            (knowledge, learning), candidate, operation=operation, scope=scope, gateway=gateway
        )
        assert replay == result and gateway.calls == 0


def test_semantic_refine_frees_capacity_and_readmits_exact_merge_without_model_recall(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, learning = stores
    old, incoming = seed(knowledge)
    bulky, _ = seed(knowledge, ("Inspect orientation carefully. " * 10, "Unused candidate."))
    capacity = len(old.text.encode()) + len(bulky.text.encode()) + 5
    phases = []

    def respond(data: dict[str, Any]) -> dict[str, Any]:
        phases.append(data["phase"])
        if data["phase"] == "incremental":
            return {
                "action": "merge",
                "parent_ids": [str(incoming.revision_id), str(old.revision_id)],
                "text": REWRITE,
                "reason": "Combine inspection and verification.",
            }
        return {
            "action": "refine",
            "parent_ids": [str(bulky.revision_id)],
            "text": "Check the image orientation.",
            "reason": "Generalize repetitive orientation advice.",
        }

    report = artifact_body(
        run(
            stores,
            incoming,
            gateway=Gateway(respond),
            policy=MaintenancePolicy(
                reduce=False,
                refine=True,
                max_rounds=1,
                capacity=ActiveCapacity(max_text_bytes=capacity),
            ),
        )
    )
    assert phases == ["incremental", "refine"]
    assert report["counters"]["merged"] == report["counters"]["refined"] == 1
    assert report["capacity_compliant"] and report["after"]["utf8_bytes"] <= capacity
    assert not report["coverage"]["unprocessed_candidate_ids"]
    units = [artifact_body(item) for item in learning.artifacts("maintenance-unit")]
    assert [(unit["phase"], unit["status"]) for unit in units] == [
        ("incremental", "deferred"),
        ("refine", "committed"),
        ("admission", "committed"),
    ]
    assert units[0]["reason"] == "active_capacity_exceeded"
    assert units[-1]["generation_id"] == units[0]["generation_id"]
    assert knowledge.revision(bulky.revision_id) == bulky


def test_semantic_policy_does_not_enable_unjustified_retirement(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, learning = stores
    old, incoming = seed(knowledge)
    gateway = Gateway(
        lambda _: {
            "action": "retire",
            "parent_ids": [str(old.revision_id)],
            "reason": "No supporting authorization.",
        }
    )
    report = artifact_body(
        run(
            stores,
            incoming,
            gateway=gateway,
            policy=MaintenancePolicy(incremental=False, reduce=False, refine=True),
        )
    )
    assert report["counters"]["retired"] == 0 and knowledge.published() == (old,)
    assert (
        artifact_body(learning.artifacts("maintenance-unit")[0])["reason"]
        == "retirement_not_authorized"
    )
