"""Full historical rewrite negatives exercise a new, opt-in publication gate.

The fixture retains exact source bytes. Tests use fresh stores and offline
gateways; neither prior experiments nor the old gate are reinterpreted.
"""

import argparse
import asyncio
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4, uuid5

import pytest

from insrc.domain.codec import ContractError, from_data, require, strict_json, to_data
from insrc.domain.hashing import sha256_bytes, sha256_text
from insrc.domain.model_io import ModelUsage
from insrc.files import write_once
from insrc.knowledge.contracts import (
    ExpectedTransition,
    ExperienceRevision,
    KnowledgeCommand,
    MutationKind,
    MutationReceipt,
    PublicationState,
)
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.generation import GenerationBudget, TextExecutor, TextReply
from insrc.learning.maintenance import MaintenancePolicy, maintain
from insrc.learning.mutation import (
    ConservativeSemanticGate,
    MutationProposal,
    SemanticMaintenanceGate,
    TextGatePolicy,
    apply_mutation,
    decode_text_gate,
)
from insrc.learning.semantic_gate import canonical_source_text, verify_source_blocks
from insrc.learning.store import LearningStore
from insrc.workflow.fixtures import WorkflowFixtureGateway
from tests.test_semantic_maintenance import Embedding

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "semantic_publication_negatives.json"
FIXTURE_SHA256 = "dec094d53fc3742cd82ef5d2ecd7a61cba02ce57395f95e8b0fe8fc55e638dfc"
PROFILE = "semantic-gate/v1"


class HistoricalGateway(WorkflowFixtureGateway):
    def __init__(self, case: dict[str, Any], gate: ConservativeSemanticGate) -> None:
        super().__init__(maintenance_prompt_profile=PROFILE, maintenance_gate=gate)
        self.case = case
        self.inputs: list[dict[str, Any]] = []

    async def generate(self, operation: str, inputs_json: str) -> TextReply:
        assert operation == "maintenance_" + self.case["source"]["phase"]
        self.calls.append(operation)
        self.inputs.append(strict_json(inputs_json))
        return TextReply(
            status="succeeded",
            text=self.case["original_response_text"],
            may_have_been_sent=False,
            usage=ModelUsage(input_tokens=0, output_tokens=0, total_tokens=0),
        )


def run_historical(
    knowledge: KnowledgeStore,
    learning: LearningStore,
    case: dict[str, Any],
    gateway: HistoricalGateway,
    gate: ConservativeSemanticGate,
    operation_id: UUID,
) -> KnowledgeArtifact:
    phase = case["source"]["phase"]
    return asyncio.run(
        maintain(
            knowledge,
            learning,
            operation_id,
            executor=TextExecutor(
                learning,
                gateway,
                uuid5(operation_id, "model-scope"),
                GenerationBudget(max_calls=4, max_reserved_output_tokens=32768),
            ),
            embedding=Embedding(),
            candidate_ids=tuple(
                UUID(identity)
                for identity, state in case["input_states"].items()
                if state == "candidate"
            ),
            created_at=from_data(case["historical_child"], ExperienceRevision).created_at,
            policy=MaintenancePolicy(
                incremental=phase == "incremental",
                reduce=phase == "reduce",
                refine=False,
                target_count=1,
                max_rounds=1,
            ),
            gate=gate,
            prompt_profile=PROFILE,
        )
    )


def historical_case(name: str) -> dict[str, Any]:
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    return next(case for case in data["cases"] if case["case_id"] == name)


def seed_historical(
    knowledge: KnowledgeStore, case: dict[str, Any], *, candidates_only: bool = False
) -> tuple[ExperienceRevision, ...]:
    parents = tuple(from_data(item, ExperienceRevision) for item in case["parents"])
    knowledge.execute(
        KnowledgeCommand(
            operation_id=uuid4(),
            kind=MutationKind.CREATE,
            revisions=parents,
            created_at=parents[0].created_at,
            decision_ref="fixed-historical-negative-fixture/v1",
            reason="Copy the full immutable parent revisions into a fresh test store.",
        )
    )
    for parent in parents:
        if not candidates_only and case["input_states"][str(parent.revision_id)] == "published":
            knowledge.execute(
                KnowledgeCommand(
                    operation_id=uuid4(),
                    kind=MutationKind.PUBLISH,
                    expected=(
                        ExpectedTransition(
                            revision_id=parent.revision_id,
                            transition_id=knowledge.current(parent.revision_id).transition_id,
                        ),
                    ),
                    created_at=parent.created_at,
                    decision_ref="fixed-historical-negative-fixture/v1",
                    reason="Recreate the recorded pre-proposal publication state.",
                )
            )
    return parents


def local_publication_context(
    learning: LearningStore,
    gate: ConservativeSemanticGate,
    sources: tuple[ExperienceRevision, ...],
    *,
    deadline: float | None = None,
) -> tuple[KnowledgeArtifact, KnowledgeArtifact]:
    """Formal local publisher inputs; add-only does not need a model proposal."""
    now = time.time()
    job = learning.put(make_artifact("maintenance-input", {"gate": to_data(gate)}))
    manifest = learning.put(
        make_artifact(
            "maintenance-manifest",
            {"started_epoch": now - 1, "deadline_epoch": deadline or now + 300},
            (job.artifact_id,),
        )
    )
    unit = learning.put(
        make_artifact(
            "maintenance-unit-input",
            {
                "inputs": {
                    "items": [
                        {"revision_id": str(item.revision_id), "text": item.text}
                        for item in sources
                    ],
                    "candidate_id": None,
                }
            },
            (manifest.artifact_id,),
        )
    )
    return manifest, unit


def publish_original(
    knowledge: KnowledgeStore,
    learning: LearningStore,
    parent: ExperienceRevision,
    gate: ConservativeSemanticGate,
    manifest: KnowledgeArtifact,
    unit: KnowledgeArtifact,
    operation_id: UUID,
) -> KnowledgeArtifact:
    return apply_mutation(
        knowledge,
        learning,
        operation_id,
        MutationProposal(
            action="publish", parent_ids=(parent.revision_id,), reason="Publish unchanged source."
        ),
        snapshot=knowledge.capture(),
        candidate_ids=(parent.revision_id,),
        created_at=parent.created_at,
        gate=gate,
        parents=(unit.artifact_id,),
        semantic_manifest_id=manifest.artifact_id,
    )


def test_historical_fixture_preserves_exact_full_sources_and_proposals() -> None:
    assert sha256_bytes(FIXTURE_PATH.read_bytes()) == FIXTURE_SHA256
    for name, phase, states in (
        ("incremental", "incremental", ["candidate", "published"]),
        ("incremental-reduce", "reduce", ["published", "published"]),
    ):
        case = historical_case(name)
        assert sha256_text(case["original_inputs_json"]) == case["original_inputs_sha256"]
        assert sha256_text(case["original_response_text"]) == case["original_response_sha256"]
        inputs = strict_json(case["original_inputs_json"])
        raw = strict_json(case["original_response_text"])
        proposal = from_data(case["proposal"], MutationProposal)
        parents = tuple(from_data(item, ExperienceRevision) for item in case["parents"])
        child = from_data(case["historical_child"], ExperienceRevision)
        assert inputs["phase"] == case["source"]["phase"] == phase
        assert [item["state"] for item in inputs["items"]] == states
        assert tuple(UUID(item["revision_id"]) for item in inputs["items"]) == tuple(
            parent.revision_id for parent in parents
        )
        assert [item["text"] for item in inputs["items"]] == [parent.text for parent in parents]
        assert (
            proposal.parent_ids
            == child.parent_revision_ids
            == tuple(parent.revision_id for parent in parents)
        )
        assert tuple(UUID(value) for value in raw["parent_ids"]) == proposal.parent_ids
        assert proposal.text == child.text == raw["text"]
        assert proposal.reason == raw["reason"]
        assert case["historical_mutation"] == {
            "status": "committed",
            "reason": "model_proposed_rewrite_unverified",
            "semantic_quality_verified": False,
        }
        assert case["historical_final_states"][str(child.revision_id)] == "published"
        assert all(
            case["historical_final_states"][str(parent.revision_id)] == "superseded"
            for parent in parents
        )


@pytest.mark.parametrize("name", ("incremental", "incremental-reduce"))
def test_fixture_recreates_original_parent_state_in_new_store(tmp_path: Path, name: str) -> None:
    case = historical_case(name)
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        parents = seed_historical(knowledge, case)
        assert tuple(knowledge.revision(parent.revision_id) for parent in parents) == parents
        assert {
            str(parent.revision_id): knowledge.current(parent.revision_id).state.value
            for parent in parents
        } == case["input_states"]


@pytest.mark.parametrize("name", ("incremental", "incremental-reduce"))
def test_full_historical_proposal_is_rejected_without_changing_published_sources(
    tmp_path: Path, name: str
) -> None:
    case = historical_case(name)
    operation_id = uuid4()
    gate = ConservativeSemanticGate()
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        parents = seed_historical(knowledge, case)
        before = knowledge.published()
        transitions = {item.revision_id: knowledge.current(item.revision_id) for item in parents}
        gateway = HistoricalGateway(case, gate)
        result = run_historical(knowledge, learning, case, gateway, gate, operation_id)
        assert len(gateway.calls) == 1
        assert len(gateway.inputs) == 1
        assert {row["revision_id"]: row["text"] for row in gateway.inputs[0]["items"]} == {
            str(item.revision_id): item.text for item in parents
        }
        assert gateway.inputs[0]["maintenance_policy"]["profile"] == PROFILE
        assert knowledge.published() == before
        assert {item.revision_id: knowledge.current(item.revision_id) for item in parents} == (
            transitions
        )
        mutations = [artifact_body(item) for item in learning.artifacts("text-mutation")]
        assert len(mutations) == 1
        assert mutations[0]["reason"] == "semantic_source_blocks_changed"
        assert mutations[0]["status"] != "committed"
        assert mutations[0]["semantic_quality_verified"] is False
        assert mutations[0]["receipt_operation_id"] is None
        if mutations[0]["revision_id"] is not None:
            assert all(
                str(item.revision_id) != mutations[0]["revision_id"]
                for item in knowledge.published()
            )
        generation = artifact_body(learning.artifacts("generation")[0])
        assert generation["text"] == case["original_response_text"]
        assert generation["may_have_been_sent"] is False
        assert artifact_body(result)["counters"]["merged"] == 0
        stats = (knowledge.statistics(), learning.statistics())
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        gateway = HistoricalGateway(case, gate)
        replay = run_historical(knowledge, learning, case, gateway, gate, operation_id)
        assert replay == result
        assert not gateway.calls
        assert knowledge.published() == before
        assert (knowledge.statistics(), learning.statistics()) == stats


@pytest.mark.parametrize("name", ("incremental", "incremental-reduce"))
def test_exact_full_parent_blocks_pass_while_the_original_proposal_fails(name: str) -> None:
    case = historical_case(name)
    parents = tuple(from_data(item, ExperienceRevision) for item in case["parents"])
    gate = ConservativeSemanticGate()
    joined = canonical_source_text(parents)
    assert all(joined.count(item.text) == 1 for item in parents)
    assert verify_source_blocks(joined, parents, gate) == (
        True,
        "semantic_source_blocks_preserved",
    )
    assert verify_source_blocks(case["proposal"]["text"], parents, gate) == (
        False,
        "semantic_source_blocks_changed",
    )


def test_identical_complete_records_can_be_deduplicated_but_fragments_cannot() -> None:
    parent = from_data(historical_case("incremental")["parents"][1], ExperienceRevision)
    duplicate = replace(parent, revision_id=uuid4(), experience_id=uuid4())
    gate = ConservativeSemanticGate()
    assert canonical_source_text((parent, duplicate)) == parent.text
    assert verify_source_blocks(parent.text, (parent, duplicate), gate)[0]
    # All original words remain, but changing their order is not an authorized rewrite.
    sentences = parent.text.split(". ")
    swapped = ". ".join(reversed(sentences))
    assert verify_source_blocks(swapped, (parent, duplicate), gate) == (
        False,
        "semantic_source_blocks_changed",
    )


def test_old_gate_wire_remains_exact_and_new_review_is_explicit_and_local() -> None:
    old = {
        "type": "TextGatePolicy",
        "schema_version": "insrc.learning/v1",
        "required_fragments": [],
        "regression_cases": [],
        "preserve_source_lines": True,
        "retire_authorizations": [],
    }
    semantic = {
        **old,
        "type": "SemanticMaintenanceGate",
        "schema_version": "insrc.semantic-maintenance-gate/v1",
        "preserve_source_lines": False,
    }
    assert to_data(TextGatePolicy()) == old
    assert to_data(SemanticMaintenanceGate()) == semantic
    assert type(decode_text_gate(old)) is TextGatePolicy
    assert type(decode_text_gate(semantic)) is SemanticMaintenanceGate
    gate = ConservativeSemanticGate()
    assert type(decode_text_gate(to_data(gate))) is ConservativeSemanticGate
    assert gate.max_model_calls == gate.max_model_tokens == 0
    for field in ("max_model_calls", "max_model_tokens"):
        invalid: dict[str, Any] = {field: 1}
        with pytest.raises(ContractError):
            replace(gate, **invalid)


def test_add_only_preserves_both_full_originals_without_generation(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        parents = seed_historical(knowledge, historical_case("incremental"), candidates_only=True)
        gate = ConservativeSemanticGate()
        manifest, unit = local_publication_context(learning, gate, parents)
        for parent in parents:
            result = publish_original(knowledge, learning, parent, gate, manifest, unit, uuid4())
            assert artifact_body(result)["status"] == "committed"
            assert knowledge.revision(parent.revision_id) == parent
        assert {row.revision_id for row in knowledge.published()} == {
            row.revision_id for row in parents
        }
        reviews = [artifact_body(item) for item in learning.artifacts("semantic-review-result")]
        assert len(reviews) == 2
        assert all(item["verdict"] == "passed" for item in reviews)
        assert all(item["reason"] == "unchanged_add_only" for item in reviews)
        assert all(item["model_calls"] == item["model_tokens"] == 0 for item in reviews)
        assert not learning.artifacts("generation-request")
        assert not learning.artifacts("generation")


@pytest.mark.parametrize(
    "limit,reason",
    (
        ({"max_checks": 1}, "review_check_budget_exhausted"),
        ({"max_input_bytes": 1}, "review_input_budget_exhausted"),
    ),
)
def test_review_limits_keep_unverified_source_unpublished_and_never_call_model(
    tmp_path: Path, limit: dict[str, Any], reason: str
) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        parents = seed_historical(knowledge, historical_case("incremental"), candidates_only=True)
        gate = ConservativeSemanticGate(**limit)
        manifest, unit = local_publication_context(learning, gate, parents)
        if "max_checks" in limit:
            first = publish_original(knowledge, learning, parents[0], gate, manifest, unit, uuid4())
            assert artifact_body(first)["status"] == "committed"
        before = knowledge.published()
        operation = uuid4()
        result = publish_original(knowledge, learning, parents[1], gate, manifest, unit, operation)
        assert artifact_body(result)["status"] != "committed"
        assert artifact_body(result)["reason"] == reason
        assert knowledge.published() == before
        assert knowledge.current(parents[1].revision_id).state == PublicationState.CANDIDATE
        review = artifact_body(learning.artifacts("semantic-review-result")[-1])
        assert review["verdict"] == "unverified" and review["reason"] == reason
        assert not learning.artifacts("generation-request")
        assert not learning.attempts()
        stats = (knowledge.statistics(), learning.statistics())
        assert (
            publish_original(knowledge, learning, parents[1], gate, manifest, unit, operation)
            == result
        )
        assert (knowledge.statistics(), learning.statistics()) == stats


def test_expired_job_cannot_publish_even_unchanged_add_only(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        (parent, _) = seed_historical(
            knowledge, historical_case("incremental"), candidates_only=True
        )
        gate = ConservativeSemanticGate()
        manifest, unit = local_publication_context(
            learning, gate, (parent,), deadline=time.time() - 0.5
        )
        result = publish_original(knowledge, learning, parent, gate, manifest, unit, uuid4())
        assert artifact_body(result)["reason"] == "review_deadline_exhausted"
        assert not knowledge.published()
        assert not learning.artifacts("generation-request")


@pytest.mark.parametrize("action", ("keep", "publish"))
def test_derived_candidate_cannot_launder_a_rejected_rewrite(tmp_path: Path, action: str) -> None:
    case = historical_case("incremental-reduce")
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        parents = seed_historical(knowledge, case)
        child = from_data(case["historical_child"], ExperienceRevision)
        knowledge.execute(
            KnowledgeCommand(
                operation_id=uuid4(),
                kind=MutationKind.CREATE,
                revisions=(child,),
                created_at=child.created_at,
                decision_ref="retained-model-proposal",
                reason="An existing unverified candidate must still pass before publication.",
            )
        )
        before = knowledge.published()
        gate = ConservativeSemanticGate()
        manifest, unit = local_publication_context(learning, gate, (*parents, child))
        result = apply_mutation(
            knowledge,
            learning,
            uuid4(),
            MutationProposal(
                action=action, parent_ids=(child.revision_id,), reason="Reuse candidate"
            ),
            snapshot=knowledge.capture(),
            candidate_ids=(child.revision_id,),
            created_at=child.created_at,
            gate=gate,
            parents=(unit.artifact_id,),
            semantic_manifest_id=manifest.artifact_id,
        )
        assert artifact_body(result)["status"] == "deferred"
        assert (
            artifact_body(result)["reason"] == "candidate_ancestry_semantic_source_blocks_changed"
        )
        assert knowledge.published() == before
        assert knowledge.current(child.revision_id).state == PublicationState.CANDIDATE
        assert not learning.artifacts("generation-request")


@pytest.mark.parametrize(
    "stage",
    (
        "semantic-review-request",
        "semantic-review-reservation",
        "semantic-review-result",
        "text-mutation-command",
        "command-bound",
        "text-mutation",
    ),
)
@pytest.mark.parametrize("expired", (False, True))
def test_crash_reopen_never_resets_review_allowance_or_publishes_after_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, expired: bool
) -> None:
    operation = uuid4()
    gate = ConservativeSemanticGate(max_checks=1)

    class Interrupted(BaseException):
        pass

    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        parent = seed_historical(knowledge, historical_case("incremental"), candidates_only=True)[0]
        manifest, unit = local_publication_context(learning, gate, (parent,))
        snapshot = knowledge.capture()
        proposal = MutationProposal(
            action="publish", parent_ids=(parent.revision_id,), reason="Publish unchanged source."
        )
        original_put, original_bind = learning.put, learning.bind
        armed = True

        def fault_put(artifact: KnowledgeArtifact) -> KnowledgeArtifact:
            nonlocal armed
            result = original_put(artifact)
            if armed and artifact.kind == stage:
                armed = False
                raise Interrupted()
            return result

        def fault_bind(identity: UUID, artifact_id: str) -> KnowledgeArtifact:
            nonlocal armed
            result = original_bind(identity, artifact_id)
            if (
                armed
                and stage == "command-bound"
                and identity == uuid5(operation, "text-mutation/command")
            ):
                armed = False
                raise Interrupted()
            return result

        monkeypatch.setattr(learning, "put", fault_put)
        monkeypatch.setattr(learning, "bind", fault_bind)
        with pytest.raises(Interrupted):
            apply_mutation(
                knowledge,
                learning,
                operation,
                proposal,
                snapshot=snapshot,
                candidate_ids=(parent.revision_id,),
                created_at=parent.created_at,
                gate=gate,
                parents=(unit.artifact_id,),
                semantic_manifest_id=manifest.artifact_id,
            )
        assert bool(knowledge.published()) == (stage == "text-mutation")
    if expired:
        deadline = artifact_body(manifest)["deadline_epoch"]
        monkeypatch.setattr("insrc.learning.semantic_gate.time.time", lambda: deadline + 1)
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        result = apply_mutation(
            knowledge,
            learning,
            operation,
            proposal,
            snapshot=snapshot,
            candidate_ids=(parent.revision_id,),
            created_at=parent.created_at,
            gate=gate,
            parents=(unit.artifact_id,),
            semantic_manifest_id=manifest.artifact_id,
        )
        committed = not expired or stage == "text-mutation"
        assert (artifact_body(result)["status"] == "committed") == committed
        assert bool(knowledge.published()) == committed
        assert len(learning.artifacts("semantic-review-request")) == 1
        assert len(learning.artifacts("semantic-review-reservation")) <= 1
        assert not learning.artifacts("generation-request")
        assert not learning.attempts()
        stats = (knowledge.statistics(), learning.statistics())
        assert (
            apply_mutation(
                knowledge,
                learning,
                operation,
                proposal,
                snapshot=snapshot,
                candidate_ids=(parent.revision_id,),
                created_at=parent.created_at,
                gate=gate,
                parents=(unit.artifact_id,),
                semantic_manifest_id=manifest.artifact_id,
            )
            == result
        )
        assert (knowledge.statistics(), learning.statistics()) == stats


def test_reviewer_exception_is_durable_unverified_and_not_silently_rechecked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        parent = seed_historical(knowledge, historical_case("incremental"), candidates_only=True)[0]
        gate = ConservativeSemanticGate()
        manifest, unit = local_publication_context(learning, gate, (parent,))
        operation = uuid4()
        calls = 0

        def fail(*args: object, **kwargs: object) -> tuple[bool, str]:
            nonlocal calls
            calls += 1
            raise RuntimeError("Injected local reviewer failure")

        monkeypatch.setattr("insrc.learning.semantic_gate._decision", fail)
        result = publish_original(knowledge, learning, parent, gate, manifest, unit, operation)
        assert artifact_body(result)["status"] == "deferred"
        assert artifact_body(result)["reason"] == "reviewer_error"
        review = artifact_body(learning.artifacts("semantic-review-result")[0])
        assert review["verdict"] == "unverified"
        assert len(learning.artifacts("semantic-review-reservation")) == 1
        assert not knowledge.published()
        assert not learning.artifacts("generation-request")
        assert (
            publish_original(knowledge, learning, parent, gate, manifest, unit, operation) == result
        )
        assert calls == 1


def preserving_case() -> dict[str, Any]:
    case = historical_case("incremental")
    parents = tuple(from_data(row, ExperienceRevision) for row in case["parents"])
    raw = strict_json(case["original_response_text"])
    raw["text"] = canonical_source_text(parents)
    raw["reason"] = "Keep both independent complete original source blocks."
    case["original_response_text"] = json.dumps(raw, ensure_ascii=False)
    return case


@pytest.mark.parametrize("expired", (False, True))
def test_reviewed_rewrite_create_crash_does_not_repeat_generation_or_bypass_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expired: bool
) -> None:
    case, gate, operation = preserving_case(), ConservativeSemanticGate(), uuid4()

    class Interrupted(BaseException):
        pass

    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        seed_historical(knowledge, case)
        before = knowledge.published()
        execute = knowledge.execute
        armed = True

        def after_create(command: KnowledgeCommand, **kwargs: Any) -> MutationReceipt:
            nonlocal armed
            result = execute(command, **kwargs)
            if armed and command.kind == MutationKind.CREATE:
                armed = False
                raise Interrupted()
            return result

        monkeypatch.setattr(knowledge, "execute", after_create)
        gateway = HistoricalGateway(case, gate)
        with pytest.raises(Interrupted):
            run_historical(knowledge, learning, case, gateway, gate, operation)
        assert len(gateway.calls) == 1
        assert knowledge.statistics()["revisions"] == 3
        assert knowledge.published() == before
        manifest = learning.artifacts("maintenance-manifest")[0]
    if expired:
        deadline = artifact_body(manifest)["deadline_epoch"]
        monkeypatch.setattr("insrc.learning.semantic_gate.time.time", lambda: deadline + 1)
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        gateway = HistoricalGateway(case, gate)
        report = run_historical(knowledge, learning, case, gateway, gate, operation)
        assert not gateway.calls
        assert len(learning.artifacts("generation")) == 1
        assert len(learning.artifacts("semantic-review-reservation")) == 1
        assert knowledge.statistics()["revisions"] == 3
        if expired:
            assert knowledge.published() == before
            assert artifact_body(report)["status"] == "deferred"
        else:
            (child,) = knowledge.published()
            assert child.text == strict_json(case["original_response_text"])["text"]
            assert artifact_body(report)["counters"]["merged"] == 1


def test_passed_review_cannot_overwrite_a_concurrent_parent_transition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case, gate = preserving_case(), ConservativeSemanticGate()
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        parents = seed_historical(knowledge, case)
        published = next(
            item
            for item in parents
            if knowledge.current(item.revision_id).state == PublicationState.PUBLISHED
        )
        execute = knowledge.execute
        armed = True

        def race(command: KnowledgeCommand, **kwargs: Any) -> MutationReceipt:
            nonlocal armed
            if armed and command.kind == MutationKind.CONSOLIDATE:
                armed = False
                execute(
                    KnowledgeCommand(
                        operation_id=uuid4(),
                        kind=MutationKind.RETIRE,
                        expected=(
                            ExpectedTransition(
                                revision_id=published.revision_id,
                                transition_id=knowledge.current(
                                    published.revision_id
                                ).transition_id,
                            ),
                        ),
                        created_at=published.created_at,
                        decision_ref="independent-transition",
                        reason="Concurrent owner retires this original.",
                    )
                )
            return execute(command, **kwargs)

        monkeypatch.setattr(knowledge, "execute", race)
        report = run_historical(
            knowledge, learning, case, HistoricalGateway(case, gate), gate, uuid4()
        )
        assert artifact_body(report)["counters"]["stale"] == 1
        assert not knowledge.published()
        assert knowledge.current(published.revision_id).state == PublicationState.RETIRED
        assert artifact_body(learning.artifacts("semantic-review-result")[0])["verdict"] == "passed"
        assert artifact_body(learning.artifacts("text-mutation")[0])["reason"] == "cas_conflict"


def replay_evidence(store_root: Path) -> dict[str, Any]:
    """Offline developer replay; never open a historical store or real provider."""
    require(not store_root.exists(), "Replay store must be a new directory")
    require(sha256_bytes(FIXTURE_PATH.read_bytes()) == FIXTURE_SHA256, "Historical fixture changed")
    store_root.mkdir(parents=True, exist_ok=False)
    gate = ConservativeSemanticGate()
    negatives = []
    for name in ("incremental", "incremental-reduce"):
        case, operation = historical_case(name), uuid4()
        base = store_root / name
        with (
            KnowledgeStore(base / "knowledge") as knowledge,
            LearningStore(base / "learning", knowledge.store_id) as learning,
        ):
            sources = seed_historical(knowledge, case)
            before = knowledge.capture()
            gateway = HistoricalGateway(case, gate)
            report = run_historical(knowledge, learning, case, gateway, gate, operation)
            mutation = learning.artifacts("text-mutation")[0]
            decision = artifact_body(mutation)
            review = learning.artifacts("semantic-review-result")[0]
            review_body = artifact_body(review)
            generation = learning.artifacts("generation")[0]
            request = learning.artifact(generation.parents[0])
            require(decision["status"] != "committed", "Historical negative was published")
            require(review_body["verdict"] == "rejected", "Historical negative was not rejected")
            require(
                review_body["reason"] == "semantic_source_blocks_changed", "Unexpected rejection"
            )
            require(knowledge.capture() == before, "Rejected proposal changed published sources")
            require(
                artifact_body(generation)["text"] == case["original_response_text"],
                "Proposal changed",
            )
            require(len(gateway.calls) == 1, "Unexpected offline proposal count")
            new_inputs = artifact_body(request)["inputs_json"]
            actual = {row["revision_id"]: row["text"] for row in strict_json(new_inputs)["items"]}
            require(
                actual == {str(row.revision_id): row.text for row in sources}, "Source text changed"
            )
            stats = (knowledge.statistics(), learning.statistics())
            row = {
                "case_id": name,
                "full_parent_and_proposal_fixture": f"tests/fixtures/semantic_publication_negatives.json#cases/{name}",
                "original_source": case["source"],
                "original_inputs_sha256": case["original_inputs_sha256"],
                "original_response_sha256": case["original_response_sha256"],
                "new_generation_request_id": request.artifact_id,
                "new_inputs_sha256": sha256_text(new_inputs),
                "new_identity_notice": "New store, snapshot, job and policy; complete original parent bodies and raw proposal output retained unchanged.",
                "maintenance_report_id": report.artifact_id,
                "mutation_id": mutation.artifact_id,
                "review_id": review.artifact_id,
                "review": review_body,
                "published_snapshot_unchanged": True,
                "offline_proposal_replays": len(gateway.calls),
            }
        with (
            KnowledgeStore(base / "knowledge") as knowledge,
            LearningStore(base / "learning", knowledge.store_id) as learning,
        ):
            gateway = HistoricalGateway(case, gate)
            require(
                run_historical(knowledge, learning, case, gateway, gate, operation) == report,
                "Replay differs",
            )
            require(not gateway.calls, "Replay called proposal gateway")
            require(
                (knowledge.statistics(), learning.statistics()) == stats, "Replay changed store"
            )
            row["reopen_additional_gateway_calls"] = 0
        negatives.append(row)
    with (
        KnowledgeStore(store_root / "add-only" / "knowledge") as knowledge,
        LearningStore(store_root / "add-only" / "learning", knowledge.store_id) as learning,
    ):
        sources = seed_historical(knowledge, historical_case("incremental"), candidates_only=True)
        manifest, unit = local_publication_context(learning, gate, sources)
        for source in sources:
            result = publish_original(knowledge, learning, source, gate, manifest, unit, uuid4())
            require(
                artifact_body(result)["status"] == "committed", "Unchanged source not published"
            )
            require(knowledge.revision(source.revision_id) == source, "Original source changed")
        require(not learning.artifacts("generation-request"), "Add-only called generation")
        add_only = {
            "published_original_ids": sorted(str(row.revision_id) for row in knowledge.published()),
            "review_results": [
                artifact_body(item) for item in learning.artifacts("semantic-review-result")
            ],
            "generation_requests": 0,
        }
    with (
        KnowledgeStore(store_root / "complete-blocks" / "knowledge") as knowledge,
        LearningStore(store_root / "complete-blocks" / "learning", knowledge.store_id) as learning,
    ):
        positive = preserving_case()
        sources = seed_historical(knowledge, positive)
        gateway = HistoricalGateway(positive, gate)
        run_historical(knowledge, learning, positive, gateway, gate, uuid4())
        published = knowledge.published()
        require(
            len(published) == 1 and published[0].text == canonical_source_text(sources),
            "Complete blocks did not publish",
        )
        block_result = {
            "published_revision_id": str(published[0].revision_id),
            "published_text_sha256": sha256_text(published[0].text),
            "review_results": [
                artifact_body(item) for item in learning.artifacts("semantic-review-result")
            ],
            "offline_proposal_replays": len(gateway.calls),
        }
    duplicate = replace(sources[0], revision_id=uuid4(), experience_id=uuid4())
    dedup = verify_source_blocks(sources[0].text, (sources[0], duplicate), gate)
    require(dedup[0], "Identical complete source deduplication failed")
    repo = Path(__file__).resolve().parents[1]
    paths = (
        "src/insrc/learning/semantic_gate.py",
        "src/insrc/learning/mutation.py",
        "src/insrc/learning/maintenance.py",
        "src/insrc/learning/maintenance_prompts.py",
        "src/insrc/learning/generation.py",
        "src/insrc/workflow/fixtures.py",
        "tests/test_semantic_publication_gate.py",
        "tests/fixtures/semantic_publication_negatives.json",
    )
    return {
        "schema_version": "insrc.semantic-publication-replay/v1",
        "policy": to_data(gate),
        "profile": PROFILE,
        "fixture_sha256": FIXTURE_SHA256,
        "tested_file_sha256": {path: sha256_bytes((repo / path).read_bytes()) for path in paths},
        "negative_cases": negatives,
        "add_only": add_only,
        "complete_source_blocks": block_result,
        "identical_complete_body_deduplication": {
            "scope": "pure local check",
            "passed": dedup[0],
            "reason": dedup[1],
        },
        "real_provider_calls": 0,
        "real_provider_tokens": 0,
        "real_provider_cost": 0,
        "historical_databases_opened_by_replay": 0,
        "limitations": [
            "Offline deterministic publication checks; three proposal outputs are local fixture replays.",
            "Exact block preservation is not general semantic equivalence or proof that the source knowledge is true.",
            "Original failures, old publication states and historical costs are unchanged.",
            "This developer/test runner requires test dependencies; it is not a production API.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline full-source semantic publication replay")
    parser.add_argument("--replay-store", type=Path, required=True)
    parser.add_argument("--replay-output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.replay_output.exists(), "Replay output must not already exist")
    evidence = replay_evidence(args.replay_store.resolve())
    args.replay_output.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(evidence, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    write_once(args.replay_output, encoded)
    print(
        json.dumps(
            {
                "output": str(args.replay_output),
                "sha256": sha256_bytes(encoded),
                "real_provider_calls": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
