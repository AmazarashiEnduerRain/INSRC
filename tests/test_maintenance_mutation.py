"""Atomic capacity, candidate adoption, conservative text gates and recovery."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from uuid import UUID, uuid4, uuid5

import pytest

from insrc.domain.codec import ContractError, strict_json, to_data
from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import (
    ActiveCapacity,
    ExpectedTransition,
    KnowledgeCommand,
    MutationKind,
    MutationReceipt,
    PublicationState,
    canonical,
    revision_digest,
)
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.mutation import (
    MutationProposal,
    RetirementAuthorization,
    TextGatePolicy,
    TextRegressionCase,
    apply_mutation,
    rollback_mutation,
    text_gate,
)
from insrc.learning.store import LearningStore
from tests.maintenance_crash_worker import CRASH_EXIT_CODE
from tests.test_accumulation_operations import NOW
from tests.test_knowledge_lifecycle import command, create, current_expected, publish, revision


def test_capacity_strict_types_and_zero_are_real_limits() -> None:
    for invalid in (True, -1, 1.5):
        with pytest.raises(ContractError):
            ActiveCapacity(max_entries=invalid)  # type: ignore[arg-type]
    assert ActiveCapacity(max_entries=0).max_entries == 0


def test_net_merge_capacity_and_exact_receipt_replay(tmp_path: Path) -> None:
    with KnowledgeStore(tmp_path) as knowledge:
        first, second = revision("first", text="相同条件"), revision("second", text="相同条件")
        create(knowledge, first, second)
        publish(knowledge, first)
        publish(knowledge, second)
        child = revision("child", parents=(first, second), text="相同条件")
        create(knowledge, child)
        action = command(
            MutationKind.PUBLISH, expected=current_expected(knowledge, child, first, second)
        )
        receipt = knowledge.execute(
            action, capacity=ActiveCapacity(max_entries=1, max_text_bytes=12)
        )
        assert knowledge.published() == (child,)
        assert (
            knowledge.execute(action, capacity=ActiveCapacity(max_entries=0, max_text_bytes=0))
            == receipt
        )
        assert knowledge.revision(first.revision_id) == first


@pytest.mark.parametrize("dimension", ["count", "bytes"])
def test_over_limit_policy_never_worsens_either_dimension(tmp_path: Path, dimension: str) -> None:
    with KnowledgeStore(tmp_path) as knowledge:
        old = revision("old", text="12345")
        extra = revision("extra", text="x")
        create(knowledge, old, extra)
        publish(knowledge, old)
        if dimension == "count":
            cap = ActiveCapacity(max_entries=0, max_text_bytes=10)
            candidate = extra
        else:
            cap = ActiveCapacity(max_entries=2, max_text_bytes=4)
            candidate = revision("expanded", parents=(old,), text="123456")
            create(knowledge, candidate)
        expected = current_expected(knowledge, candidate, *((old,) if dimension == "bytes" else ()))
        before = knowledge.statistics()
        with pytest.raises(StoreError, match="active_capacity_exceeded"):
            knowledge.execute(command(MutationKind.PUBLISH, expected=expected), capacity=cap)
        assert knowledge.statistics() == before
        smaller = revision("smaller", parents=(old,), text="1234")
        create(knowledge, smaller)
        knowledge.execute(
            command(MutationKind.PUBLISH, expected=current_expected(knowledge, smaller, old)),
            capacity=cap,
        )
        assert knowledge.published() == (smaller,)


def test_two_concurrent_publications_share_one_atomic_capacity_slot(tmp_path: Path) -> None:
    with KnowledgeStore(tmp_path) as knowledge:
        items = (revision("a"), revision("b"))
        create(knowledge, *items)
        commands = tuple(
            command(MutationKind.PUBLISH, expected=current_expected(knowledge, item))
            for item in items
        )
        barrier = Barrier(2)

        def publish_one(action: KnowledgeCommand) -> str:
            barrier.wait(timeout=5)
            try:
                knowledge.execute(action, capacity=ActiveCapacity(max_entries=1))
                return "published"
            except StoreError as error:
                return error.code

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(publish_one, commands))
        assert sorted(results) == ["active_capacity_exceeded", "published"]
        assert len(knowledge.published()) == 1


def test_mixed_candidate_published_merge_and_rollback_keep_all_lineage(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        old, incoming = (
            revision("old", text="IF visible\nCHECK labels\nEXCEPT unreadable"),
            revision("incoming", text="IF visible\nCHECK labels\nEXCEPT unreadable"),
        )
        create(knowledge, old, incoming)
        publish(knowledge, old)
        snapshot = knowledge.capture()
        result = apply_mutation(
            knowledge,
            learning,
            uuid4(),
            MutationProposal(
                action="merge",
                parent_ids=(old.revision_id, incoming.revision_id),
                text=old.text,
                reason="Deduplicate exact procedure",
            ),
            snapshot=snapshot,
            candidate_ids=(incoming.revision_id,),
            candidate_expected=current_expected(knowledge, incoming),
            created_at=NOW,
            gate=TextGatePolicy(),
            capacity=ActiveCapacity(max_entries=1),
        )
        body = strict_json(result.body_json)
        assert body["status"] == "committed"
        child = knowledge.revision(UUID(body["revision_id"]))
        assert child.experience_id not in {old.experience_id, incoming.experience_id}
        assert child.parent_revision_ids == (old.revision_id, incoming.revision_id)
        assert set(child.source_event_refs) == {*old.source_event_refs, *incoming.source_event_refs}
        assert knowledge.current(incoming.revision_id).state == PublicationState.SUPERSEDED
        assert body["added_ids"] == [str(child.revision_id)] and body["removed_ids"] == [
            str(old.revision_id)
        ]
        assert knowledge.published() == (child,)
        rollback = rollback_mutation(
            knowledge,
            learning,
            uuid4(),
            result,
            created_at=NOW,
            reason="Explicit revert",
            capacity=ActiveCapacity(max_entries=1),
        )
        assert strict_json(rollback.body_json)["status"] == "committed"
        assert knowledge.current(incoming.revision_id).state == PublicationState.CANDIDATE
        assert knowledge.current(child.revision_id).state == PublicationState.CANDIDATE
        assert knowledge.published() == (old,)
        assert snapshot.entries[0].revision_id == old.revision_id


def test_old_publish_cannot_adopt_an_unpublished_parent(tmp_path: Path) -> None:
    with KnowledgeStore(tmp_path) as knowledge:
        parent = revision("parent")
        create(knowledge, parent)
        child = revision("child", parents=(parent,))
        create(knowledge, child)
        with pytest.raises(StoreError):
            knowledge.execute(
                command(MutationKind.PUBLISH, expected=current_expected(knowledge, child, parent))
            )
        assert knowledge.published() == ()


@pytest.mark.parametrize(
    "text", ["Never IF visible", "Wrong advice: IF visible", "IF visible\nALWAYS guess"]
)
def test_default_gate_does_not_accept_negation_or_extra_conflicting_lines(text: str) -> None:
    assert not text_gate(text, (revision("source", text="IF visible"),), TextGatePolicy())[0]


def test_regression_cases_are_bound_to_conditions_actions_exceptions_and_revision() -> None:
    original = revision(
        "source", text="IF visible, CHECK labels; EXCEPT unreadable. Repeated filler."
    )
    case = TextRegressionCase(
        case_id="visible-labels",
        source_revision_id=original.revision_id,
        source_sha256=revision_digest(original),
        conditions=("IF visible",),
        actions=("CHECK labels",),
        exceptions=("EXCEPT unreadable",),
        forbidden_fragments=("ALWAYS guess",),
    )
    gate = TextGatePolicy(preserve_source_lines=False, regression_cases=(case,))
    assert text_gate("IF visible: CHECK labels. EXCEPT unreadable.", (original,), gate)[0]
    assert not text_gate("IF visible: CHECK labels.", (original,), gate)[0]
    assert not text_gate(
        "IF visible: CHECK labels. EXCEPT unreadable. ALWAYS guess", (original,), gate
    )[0]
    assert not text_gate(
        original.text, (replace(original, text=original.text + " changed"),), gate
    )[0]
    assert not text_gate(original.text, (original,), TextGatePolicy(preserve_source_lines=False))[0]


@pytest.mark.parametrize("action", ["keep", "reject", "defer"])
def test_candidate_outcomes_have_distinct_publication_semantics(
    tmp_path: Path, action: str
) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        incoming = revision("incoming")
        create(knowledge, incoming)
        result = apply_mutation(
            knowledge,
            learning,
            uuid4(),
            MutationProposal(
                action=action,
                parent_ids=(incoming.revision_id,),
                reason="Explicit fixture decision",
            ),
            snapshot=knowledge.capture(),
            candidate_ids=(incoming.revision_id,),
            created_at=NOW,
            gate=TextGatePolicy(),
        )
        expected_state = {
            "keep": PublicationState.PUBLISHED,
            "reject": PublicationState.REJECTED,
            "defer": PublicationState.CANDIDATE,
        }[action]
        assert knowledge.current(incoming.revision_id).state == expected_state
        assert (
            strict_json(result.body_json)["status"]
            == {"keep": "committed", "reject": "rejected", "defer": "deferred"}[action]
        )


def test_stale_snapshot_and_overlapping_plan_cannot_consume_parent_twice(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        old = revision("old")
        create(knowledge, old)
        publish(knowledge, old)
        snapshot = knowledge.capture()
        proposal = MutationProposal(
            action="refine",
            parent_ids=(old.revision_id,),
            text=old.text,
            reason="Refine exact text",
        )
        first = apply_mutation(
            knowledge,
            learning,
            uuid4(),
            proposal,
            snapshot=snapshot,
            created_at=NOW,
            gate=TextGatePolicy(),
        )
        before = knowledge.statistics()
        second = apply_mutation(
            knowledge,
            learning,
            uuid4(),
            proposal,
            snapshot=snapshot,
            created_at=NOW,
            gate=TextGatePolicy(),
        )
        assert strict_json(first.body_json)["status"] == "committed"
        assert strict_json(second.body_json)["status"] == "stale"
        assert knowledge.statistics() == before


def test_retire_requires_redundancy_or_explicit_frozen_invalidity_basis(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        rare = revision("rare", text="EXCEPT rare failure: stop")
        create(knowledge, rare)
        publish(knowledge, rare)
        snapshot = knowledge.capture()
        proposal = MutationProposal(
            action="retire", parent_ids=(rare.revision_id,), reason="Capacity pressure"
        )
        denied = apply_mutation(
            knowledge,
            learning,
            uuid4(),
            proposal,
            snapshot=snapshot,
            created_at=NOW,
            gate=TextGatePolicy(),
        )
        assert strict_json(denied.body_json)["status"] == "deferred"
        assert knowledge.published() == (rare,)
        allowed = apply_mutation(
            knowledge,
            learning,
            uuid4(),
            proposal,
            snapshot=snapshot,
            created_at=NOW,
            gate=TextGatePolicy(
                retire_authorizations=(
                    RetirementAuthorization(
                        revision_id=rare.revision_id,
                        revision_sha256=revision_digest(rare),
                        evidence_ref="review/invalid-1",
                        basis="Approved invalidity fixture",
                    ),
                )
            ),
        )
        assert strict_json(allowed.body_json)["status"] == "committed"
        assert knowledge.published() == ()


def test_replacement_retirement_race_does_not_retire_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        old, replacement = (
            revision("old", text="CHECK labels"),
            revision("replacement", text="CHECK labels"),
        )
        create(knowledge, old, replacement)
        publish(knowledge, old)
        publish(knowledge, replacement)
        snapshot = knowledge.capture()
        original_execute = knowledge.execute
        replacement_retirement = command(
            MutationKind.RETIRE, expected=current_expected(knowledge, replacement)
        )

        def race(
            action: KnowledgeCommand,
            *,
            capacity: ActiveCapacity | None = None,
            guards: tuple[ExpectedTransition, ...] = (),
        ) -> MutationReceipt:
            if (
                action.kind == MutationKind.RETIRE
                and action.expected[0].revision_id == old.revision_id
            ):
                with ThreadPoolExecutor(max_workers=1) as pool:
                    pool.submit(original_execute, replacement_retirement).result(timeout=5)
            return original_execute(action, capacity=capacity, guards=guards)

        monkeypatch.setattr(knowledge, "execute", race)
        result = apply_mutation(
            knowledge,
            learning,
            uuid4(),
            MutationProposal(
                action="retire",
                parent_ids=(old.revision_id,),
                replacement_id=replacement.revision_id,
                reason="Exact redundant copy",
            ),
            snapshot=snapshot,
            created_at=NOW,
            gate=TextGatePolicy(),
        )
        assert strict_json(result.body_json)["status"] == "stale"
        assert knowledge.current(old.revision_id).state == PublicationState.PUBLISHED


@pytest.mark.parametrize("stage", ["before_commit", "after_commit"])
def test_candidate_chain_commit_crash_replays_frozen_command(tmp_path: Path, stage: str) -> None:
    class Crash(BaseException):
        pass

    armed = False
    commits = 0

    def fault(point: str) -> None:
        nonlocal commits
        if not armed:
            return
        if point == "before_commit":
            commits += 1
        if commits == 2 and point == stage:
            raise Crash()

    opid = uuid4()
    with (
        KnowledgeStore(tmp_path / "knowledge", fault_hook=fault) as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        old = revision("old", text="IF visible\nCHECK labels\nEXCEPT unclear")
        create(knowledge, old)
        publish(knowledge, old)
        candidate = revision("candidate", parents=(old,), text=old.text)
        create(knowledge, candidate)
        descendant = revision("descendant", parents=(candidate,), text=old.text)
        create(knowledge, descendant)
        snapshot = knowledge.capture()
        proposal = MutationProposal(
            action="refine",
            parent_ids=(descendant.revision_id,),
            text=old.text,
            reason="Refine complete candidate lineage",
        )
        expected = current_expected(knowledge, candidate, descendant)
        armed = True
        with pytest.raises(Crash):
            apply_mutation(
                knowledge,
                learning,
                opid,
                proposal,
                snapshot=snapshot,
                candidate_ids=(candidate.revision_id, descendant.revision_id),
                candidate_expected=expected,
                created_at=NOW,
                gate=TextGatePolicy(),
                capacity=ActiveCapacity(max_entries=1),
            )
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        result = apply_mutation(
            knowledge,
            learning,
            opid,
            proposal,
            snapshot=snapshot,
            candidate_ids=(candidate.revision_id, descendant.revision_id),
            candidate_expected=expected,
            created_at=NOW,
            gate=TextGatePolicy(),
            capacity=ActiveCapacity(max_entries=1),
        )
        body = strict_json(result.body_json)
        assert body["status"] == "committed"
        assert knowledge.statistics()["revisions"] == 4
        assert len(knowledge.published()) == 1
        assert knowledge.current(old.revision_id).state == PublicationState.SUPERSEDED
        assert knowledge.current(candidate.revision_id).state == PublicationState.SUPERSEDED
        rollback_mutation(
            knowledge,
            learning,
            uuid4(),
            result,
            created_at=NOW,
            reason="Undo fixture",
            capacity=ActiveCapacity(max_entries=1),
        )
        assert knowledge.published() == (old,)
        assert knowledge.current(candidate.revision_id).state == PublicationState.CANDIDATE
        assert knowledge.current(descendant.revision_id).state == PublicationState.CANDIDATE


def test_rollback_cannot_exceed_capacity_or_overwrite_later_transitions(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        first, second = (
            revision("first", text="CHECK labels"),
            revision("second", text="CHECK labels"),
        )
        create(knowledge, first, second)
        publish(knowledge, first)
        publish(knowledge, second)
        result = apply_mutation(
            knowledge,
            learning,
            uuid4(),
            MutationProposal(
                action="merge",
                parent_ids=(first.revision_id, second.revision_id),
                text=first.text,
                reason="Exact duplicate",
            ),
            snapshot=knowledge.capture(),
            created_at=NOW,
            gate=TextGatePolicy(),
        )
        denied = rollback_mutation(
            knowledge,
            learning,
            uuid4(),
            result,
            created_at=NOW,
            reason="Undo under hard ceiling",
            capacity=ActiveCapacity(max_entries=1),
        )
        assert strict_json(denied.body_json)["status"] == "deferred"
        child_id = UUID(strict_json(result.body_json)["revision_id"])
        knowledge.execute(
            KnowledgeCommand(
                operation_id=uuid4(),
                kind=MutationKind.RETIRE,
                created_at=NOW,
                decision_ref="test",
                reason="Later independent decision",
                expected=current_expected(knowledge, knowledge.revision(child_id)),
            )
        )
        stale = rollback_mutation(
            knowledge,
            learning,
            uuid4(),
            result,
            created_at=NOW,
            reason="Must not overwrite later state",
        )
        assert strict_json(stale.body_json)["status"] == "stale"
        assert knowledge.published() == ()


def test_plan_recovery_does_not_expand_after_external_parent_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Crash(BaseException):
        pass

    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        ancestor = revision("ancestor", text="CHECK labels")
        create(knowledge, ancestor)
        publish(knowledge, ancestor)
        previous = revision("previous", parents=(ancestor,), text=ancestor.text)
        create(knowledge, previous)
        published = publish(knowledge, previous, ancestor)
        snapshot = knowledge.capture()
        opid = uuid4()
        proposal = MutationProposal(
            action="refine",
            parent_ids=(previous.revision_id,),
            text=previous.text,
            reason="Exact refine",
        )
        original_bind = learning.bind

        def stop_after_plan(key: UUID, artifact_id: str) -> object:
            result = original_bind(key, artifact_id)
            if key == uuid5(opid, "text-mutation/plan"):
                raise Crash()
            return result

        with monkeypatch.context() as patch:
            patch.setattr(learning, "bind", stop_after_plan)
            with pytest.raises(Crash):
                apply_mutation(
                    knowledge,
                    learning,
                    opid,
                    proposal,
                    snapshot=snapshot,
                    created_at=NOW,
                    gate=TextGatePolicy(),
                )
        knowledge.execute(
            KnowledgeCommand(
                operation_id=uuid4(),
                kind=MutationKind.ROLLBACK,
                created_at=NOW,
                decision_ref="test",
                reason="External rollback",
                rollback_operation_id=published.operation_id,
                expected=tuple(
                    ExpectedTransition(
                        revision_id=item.revision_id, transition_id=item.transition_id
                    )
                    for item in published.transitions
                ),
            )
        )
        before = knowledge.statistics()
        result = apply_mutation(
            knowledge,
            learning,
            opid,
            proposal,
            snapshot=snapshot,
            created_at=NOW,
            gate=TextGatePolicy(),
        )
        assert strict_json(result.body_json)["status"] == "stale"
        assert knowledge.statistics() == before
        assert knowledge.published() == (ancestor,)


def test_gate_failure_retains_unpublished_candidate_and_original_sources(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        old = revision("old", text="IF visible\nCHECK labels\nEXCEPT unreadable")
        create(knowledge, old)
        publish(knowledge, old)
        snapshot = knowledge.capture()
        opid = uuid4()
        proposal = MutationProposal(
            action="refine",
            parent_ids=(old.revision_id,),
            text="IF visible\nCHECK labels",
            reason="Model omitted exception",
        )
        result = apply_mutation(
            knowledge,
            learning,
            opid,
            proposal,
            snapshot=snapshot,
            created_at=NOW,
            gate=TextGatePolicy(),
        )
        body = strict_json(result.body_json)
        assert body["status"] == "deferred" and body["reason"] == "source_lines_changed"
        assert knowledge.current(UUID(body["revision_id"])).state == PublicationState.CANDIDATE
        assert knowledge.published() == (old,)
        before = knowledge.statistics()
        assert (
            apply_mutation(
                knowledge,
                learning,
                opid,
                proposal,
                snapshot=snapshot,
                created_at=NOW,
                gate=TextGatePolicy(),
            )
            == result
        )
        assert knowledge.statistics() == before
        with pytest.raises(StoreError, match="binding_conflict"):
            apply_mutation(
                knowledge,
                learning,
                opid,
                replace(proposal, text=old.text),
                snapshot=snapshot,
                created_at=NOW,
                gate=TextGatePolicy(),
            )


def test_source_union_limit_defers_without_partial_candidate(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        left = replace(
            revision("left", text="CHECK labels"),
            source_event_refs=tuple(uuid4() for _ in range(512)),
        )
        right = revision("right", text=left.text)
        create(knowledge, left, right)
        publish(knowledge, left)
        publish(knowledge, right)
        before = knowledge.statistics()
        result = apply_mutation(
            knowledge,
            learning,
            uuid4(),
            MutationProposal(
                action="merge",
                parent_ids=(left.revision_id, right.revision_id),
                text=left.text,
                reason="Exact duplicate",
            ),
            snapshot=knowledge.capture(),
            created_at=NOW,
            gate=TextGatePolicy(),
        )
        assert strict_json(result.body_json)["reason"] == "candidate_source_limit"
        assert knowledge.statistics() == before


@pytest.mark.parametrize("action", ["keep", "refine", "retire"])
def test_derived_published_snapshot_takes_precedence_over_original_candidate_list(
    tmp_path: Path,
    action: str,
) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        original = revision("original", text="CHECK labels")
        create(knowledge, original)
        publish(knowledge, original)
        incoming = revision("incoming", parents=(original,), text=original.text)
        create(knowledge, incoming)
        publish(knowledge, incoming, original)
        snapshot = knowledge.capture()
        proposal = MutationProposal(
            action=action,
            parent_ids=(incoming.revision_id,),
            text=incoming.text if action == "refine" else None,
            reason="Later stage sees derived published snapshot",
        )
        gate = TextGatePolicy(
            retire_authorizations=(
                RetirementAuthorization(
                    revision_id=incoming.revision_id,
                    revision_sha256=revision_digest(incoming),
                    evidence_ref="review/1",
                    basis="Approved invalidity fixture",
                ),
            )
        )
        result = apply_mutation(
            knowledge,
            learning,
            uuid4(),
            proposal,
            snapshot=snapshot,
            candidate_ids=(incoming.revision_id,),
            created_at=NOW,
            gate=gate,
        )
        assert strict_json(result.body_json)["status"] == (
            "kept" if action == "keep" else "committed"
        )
        if action == "keep":
            assert knowledge.published() == (incoming,)
        elif action == "retire":
            assert knowledge.published() == ()
        else:
            assert len(knowledge.published()) == 1
            assert knowledge.published()[0].parent_revision_ids == (incoming.revision_id,)


@pytest.mark.parametrize("boundary", ["before_commit", "after_commit"])
def test_real_process_exit_preserves_atomic_candidate_closure(
    tmp_path: Path, boundary: str
) -> None:
    opid = uuid4()
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id),
    ):
        old = revision("process-old", text="IF visible\nCHECK labels\nEXCEPT unreadable")
        create(knowledge, old)
        publish(knowledge, old)
        incoming = revision("process-incoming", parents=(old,), text=old.text)
        create(knowledge, incoming)
        descendant = revision("process-descendant", parents=(incoming,), text=old.text)
        create(knowledge, descendant)
        snapshot = knowledge.capture()
        expected = current_expected(knowledge, incoming, descendant)
        before_ops = knowledge.statistics()["operations"]
    proposal = MutationProposal(
        action="refine",
        parent_ids=(descendant.revision_id,),
        text=old.text,
        reason="Preserve whole candidate chain",
    )
    request_file = tmp_path / "request.json"
    request_file.write_text(
        canonical(
            {
                "operation_id": str(opid),
                "proposal": to_data(proposal),
                "snapshot": to_data(snapshot),
                "candidate_ids": [str(incoming.revision_id), str(descendant.revision_id)],
                "candidate_expected": [to_data(item) for item in expected],
            }
        ),
        encoding="utf-8",
    )
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.maintenance_crash_worker",
            str(tmp_path),
            str(request_file),
            boundary,
        ],
        cwd=Path(__file__).parent.parent,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
        check=False,
    )
    assert process.returncode == CRASH_EXIT_CODE, process.stderr
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        assert knowledge.statistics()["revisions"] == 4
        assert knowledge.statistics()["operations"] == before_ops + (
            1 if boundary == "before_commit" else 2
        )
        if boundary == "before_commit":
            assert knowledge.published() == (old,)
            assert knowledge.current(incoming.revision_id).state == PublicationState.CANDIDATE
        else:
            assert knowledge.published()[0].revision_id == uuid5(opid, "revision")
            assert knowledge.current(old.revision_id).state == PublicationState.SUPERSEDED
            assert knowledge.current(incoming.revision_id).state == PublicationState.SUPERSEDED
        result = apply_mutation(
            knowledge,
            learning,
            opid,
            proposal,
            snapshot=snapshot,
            candidate_ids=(incoming.revision_id, descendant.revision_id),
            candidate_expected=expected,
            created_at=NOW,
            gate=TextGatePolicy(),
            capacity=ActiveCapacity(max_entries=1),
        )
        assert strict_json(result.body_json)["status"] == "committed"
        after = knowledge.statistics()
        assert (
            apply_mutation(
                knowledge,
                learning,
                opid,
                proposal,
                snapshot=snapshot,
                candidate_ids=(incoming.revision_id, descendant.revision_id),
                candidate_expected=expected,
                created_at=NOW,
                gate=TextGatePolicy(),
                capacity=ActiveCapacity(max_entries=1),
            )
            == result
        )
        assert knowledge.statistics() == after
        assert after["operations"] == before_ops + 2
