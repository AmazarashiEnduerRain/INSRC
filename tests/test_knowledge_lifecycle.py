"""Knowledge publication, lineage, snapshots and exact transition CAS semantics."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from threading import Barrier
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import pytest

from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import (
    ExpectedTransition,
    ExperienceRevision,
    ImportSource,
    KnowledgeCommand,
    MutationKind,
    MutationReceipt,
    Producer,
    PublicationState,
    revision_digest,
)
from insrc.knowledge.repository import KnowledgeLimits, KnowledgeStore

NOW = datetime(2026, 10, 24, 0, 0, tzinfo=UTC)


def identity(name: str) -> UUID:
    return uuid5(NAMESPACE_URL, "insrc-knowledge-test/" + name)


def revision(
    name: str,
    *,
    parents: tuple[ExperienceRevision, ...] = (),
    experience_id: UUID | None = None,
    text: str | None = None,
) -> ExperienceRevision:
    sources = tuple(
        dict.fromkeys(source for parent in parents for source in parent.source_event_refs)
    )
    imports = tuple(dict.fromkeys(source for parent in parents for source in parent.import_sources))
    return ExperienceRevision(
        experience_id=experience_id
        or (parents[0].experience_id if len(parents) == 1 else identity("experience/" + name)),
        revision_id=identity("revision/" + name),
        parent_revision_ids=tuple(parent.revision_id for parent in parents),
        source_event_refs=(*sources, identity("source/" + name)),
        import_sources=imports,
        producer=Producer(kind="synthetic-test", version="1"),
        text=name if text is None else text,
        created_at=NOW,
    )


def command(
    kind: MutationKind,
    *,
    revisions: tuple[ExperienceRevision, ...] = (),
    expected: tuple[ExpectedTransition, ...] = (),
    rollback: UUID | None = None,
    operation_id: UUID | None = None,
) -> KnowledgeCommand:
    return KnowledgeCommand(
        operation_id=operation_id or uuid4(),
        kind=kind,
        created_at=NOW,
        decision_ref="synthetic-review/1",
        reason="Explicit synthetic lifecycle decision.",
        revisions=revisions,
        expected=expected,
        rollback_operation_id=rollback,
    )


def current_expected(
    store: KnowledgeStore, *revisions: ExperienceRevision
) -> tuple[ExpectedTransition, ...]:
    return tuple(
        ExpectedTransition(
            revision_id=item.revision_id,
            transition_id=store.current(item.revision_id).transition_id,
        )
        for item in revisions
    )


def create(store: KnowledgeStore, *revisions: ExperienceRevision) -> MutationReceipt:
    return store.execute(command(MutationKind.CREATE, revisions=revisions))


def publish(
    store: KnowledgeStore, item: ExperienceRevision, *parents: ExperienceRevision
) -> MutationReceipt:
    return store.execute(
        command(MutationKind.PUBLISH, expected=current_expected(store, item, *parents))
    )


def rollback_command(receipt: MutationReceipt) -> KnowledgeCommand:
    return command(
        MutationKind.ROLLBACK,
        rollback=receipt.operation_id,
        expected=tuple(
            ExpectedTransition(revision_id=t.revision_id, transition_id=t.transition_id)
            for t in receipt.transitions
        ),
    )


def test_candidate_is_hidden_then_published_without_changing_text_or_identity(
    tmp_path: Path,
) -> None:
    item = revision("literal", text="  图像线索\n\tCafe\u0301 / Café\n")
    with KnowledgeStore(tmp_path) as store:
        created = create(store, item)
        assert created.created_revision_ids == (item.revision_id,)
        assert store.revision(item.revision_id) == item
        assert store.current(item.revision_id).state == PublicationState.CANDIDATE
        assert store.published() == ()
        published = publish(store, item)
        assert store.published() == (item,)
        assert store.revision(item.revision_id).text == item.text
        assert (
            store.current(item.revision_id).previous_transition_id
            == created.transitions[0].transition_id
        )
        assert store.receipt(published.operation_id) == published
    with KnowledgeStore(tmp_path) as reopened:
        assert reopened.revision(item.revision_id) == item
        assert reopened.published() == (item,)
        assert reopened.receipt(published.operation_id) == published


def test_operation_retry_is_exact_and_conflicting_payload_does_not_change_state(
    tmp_path: Path,
) -> None:
    item = revision("idempotent")
    request = command(MutationKind.CREATE, revisions=(item,))
    with KnowledgeStore(tmp_path) as store:
        receipt = store.execute(request)
        state = store.current(item.revision_id)
        assert store.execute(request) == receipt
        assert store.current(item.revision_id) == state
        with pytest.raises(StoreError, match="^operation_conflict$"):
            store.execute(replace(request, reason="Changed payload under the same operation ID."))
        assert store.current(item.revision_id) == state
    with KnowledgeStore(tmp_path) as store:
        assert store.execute(request) == receipt


def test_reject_retire_and_inverse_operations_preserve_revision_content(tmp_path: Path) -> None:
    item = revision("states")
    with KnowledgeStore(tmp_path) as store:
        create(store, item)
        rejected = store.execute(
            command(MutationKind.REJECT, expected=current_expected(store, item))
        )
        assert store.current(item.revision_id).state == PublicationState.REJECTED
        assert not store.published()
        undo_reject = store.execute(rollback_command(rejected))
        assert store.current(item.revision_id).state == PublicationState.CANDIDATE
        assert undo_reject.rolled_back_operation_id == rejected.operation_id
        published = publish(store, item)
        retired = store.execute(
            command(MutationKind.RETIRE, expected=current_expected(store, item))
        )
        assert store.current(item.revision_id).state == PublicationState.RETIRED
        assert not store.published()
        undo_retire = store.execute(rollback_command(retired))
        assert store.published() == (item,)
        assert (
            store.current(item.revision_id).transition_id != published.transitions[0].transition_id
        )
        store.execute(rollback_command(undo_retire))
        assert store.current(item.revision_id).state == PublicationState.RETIRED
        assert store.revision(item.revision_id) == item
        history = store.history(item.revision_id)
        assert [transition.state for transition in history] == [
            PublicationState.CANDIDATE,
            PublicationState.REJECTED,
            PublicationState.CANDIDATE,
            PublicationState.PUBLISHED,
            PublicationState.RETIRED,
            PublicationState.PUBLISHED,
            PublicationState.RETIRED,
        ]
        assert history[0].previous_transition_id is None
        assert all(
            current.previous_transition_id == previous.transition_id
            for previous, current in zip(history, history[1:], strict=False)
        )
        assert all(t.decision_ref == "synthetic-review/1" and t.reason for t in history)


def test_refine_publication_supersedes_parent_and_rollback_restores_it(tmp_path: Path) -> None:
    parent = revision("refine-parent")
    child = revision("refine-child", parents=(parent,))
    with KnowledgeStore(tmp_path) as store:
        create(store, parent)
        publish(store, parent)
        create(store, child)
        assert store.published() == (parent,)
        receipt = publish(store, child, parent)
        assert store.current(parent.revision_id).state == PublicationState.SUPERSEDED
        assert store.published() == (child,)
        inverse = rollback_command(receipt)
        restored = store.execute(inverse)
        assert store.current(child.revision_id).state == PublicationState.CANDIDATE
        assert store.published() == (parent,)
        assert store.execute(inverse) == restored
        store.execute(rollback_command(restored))
        assert store.published() == (child,)


def test_merge_publication_and_rollback_are_atomic_for_all_parents(tmp_path: Path) -> None:
    left = replace(
        revision("left"), import_sources=(ImportSource(document_sha256="a" * 64, key="left"),)
    )
    right = replace(
        revision("right"), import_sources=(ImportSource(document_sha256="b" * 64, key="right"),)
    )
    merged = revision("merged", parents=(left, right))
    with KnowledgeStore(tmp_path) as store:
        create(store, left, right)
        publish(store, left)
        publish(store, right)
        create(store, merged)
        receipt = publish(store, merged, left, right)
        assert {t.revision_id for t in receipt.transitions} == {
            left.revision_id,
            right.revision_id,
            merged.revision_id,
        }
        assert store.published() == (merged,)
        assert (
            store.revision(merged.revision_id).import_sources
            == left.import_sources + right.import_sources
        )
        store.execute(rollback_command(receipt))
        assert set(store.published()) == {left, right}
        assert store.current(merged.revision_id).state == PublicationState.CANDIDATE
        assert store.revision(merged.revision_id) == merged


def test_rollback_rejects_aba_even_when_publication_state_has_returned(tmp_path: Path) -> None:
    item = revision("aba")
    with KnowledgeStore(tmp_path) as store:
        create(store, item)
        original = publish(store, item)
        retired = store.execute(
            command(MutationKind.RETIRE, expected=current_expected(store, item))
        )
        store.execute(rollback_command(retired))
        after_aba = store.current(item.revision_id)
        assert after_aba.state == PublicationState.PUBLISHED
        with pytest.raises(StoreError, match="^cas_conflict$"):
            store.execute(rollback_command(original))
        fresh_expected = replace(rollback_command(original), expected=current_expected(store, item))
        with pytest.raises(StoreError, match="^cas_conflict$"):
            store.execute(fresh_expected)
        assert store.current(item.revision_id) == after_aba


def test_later_child_prevents_partial_inverse_of_merge(tmp_path: Path) -> None:
    left, right = revision("merge-conflict-left"), revision("merge-conflict-right")
    merged = revision("merge-conflict", parents=(left, right))
    successor = revision("merge-successor", parents=(merged,))
    with KnowledgeStore(tmp_path) as store:
        create(store, left, right)
        publish(store, left)
        publish(store, right)
        create(store, merged)
        merge_receipt = publish(store, merged, left, right)
        create(store, successor)
        publish(store, successor, merged)
        before = tuple(store.current(r.revision_id) for r in (left, right, merged, successor))
        with pytest.raises(StoreError, match="^cas_conflict$"):
            store.execute(rollback_command(merge_receipt))
        assert (
            tuple(store.current(r.revision_id) for r in (left, right, merged, successor)) == before
        )
        assert store.published() == (successor,)


def test_frozen_snapshot_preserves_membership_hashes_and_old_transition(tmp_path: Path) -> None:
    parent = revision("snapshot-old")
    child = revision("snapshot-new", parents=(parent,))
    with KnowledgeStore(tmp_path) as store:
        create(store, parent)
        publish(store, parent)
        frozen = store.execute(command(MutationKind.FREEZE)).snapshot
        assert frozen is not None
        assert len(frozen.entries) == 1
        entry = frozen.entries[0]
        assert entry.revision_id == parent.revision_id
        assert entry.revision_sha256 == revision_digest(parent)
        assert entry.transition_id == store.current(parent.revision_id).transition_id
        assert store.execute(command(MutationKind.FREEZE)).snapshot == frozen
        create(store, child)
        publish(store, child, parent)
        newer = store.execute(command(MutationKind.FREEZE)).snapshot
        assert newer is not None and newer.snapshot_id != frozen.snapshot_id
        assert store.snapshot(frozen.snapshot_id) == frozen
        assert store.revision(entry.revision_id) == parent
    with KnowledgeStore(tmp_path) as reopened:
        assert reopened.snapshot(frozen.snapshot_id) == frozen
        assert reopened.published() == (child,)


def test_empty_snapshots_are_bound_to_their_store(tmp_path: Path) -> None:
    with KnowledgeStore(tmp_path / "one") as first, KnowledgeStore(tmp_path / "two") as second:
        a = first.execute(command(MutationKind.FREEZE)).snapshot
        b = second.execute(command(MutationKind.FREEZE)).snapshot
        assert a is not None and b is not None
        assert a.entries == b.entries == ()
        assert a.store_id != b.store_id and a.snapshot_id != b.snapshot_id
        with pytest.raises(StoreError, match="^missing_snapshot$"):
            second.snapshot(a.snapshot_id)


def test_same_parent_threaded_competitors_have_exactly_one_atomic_winner(tmp_path: Path) -> None:
    parent = revision("thread-parent")
    children = tuple(revision(f"thread-child-{i}", parents=(parent,)) for i in range(4))
    with KnowledgeStore(tmp_path) as store:
        create(store, parent)
        publish(store, parent)
        create(store, *children)
        requests = tuple(
            command(MutationKind.PUBLISH, expected=current_expected(store, child, parent))
            for child in children
        )
        barrier = Barrier(len(requests))

        def compete(request: KnowledgeCommand) -> MutationReceipt | str:
            barrier.wait(timeout=10)
            try:
                return store.execute(request)
            except StoreError as error:
                return error.code

        with ThreadPoolExecutor(max_workers=len(requests)) as pool:
            outcomes = list(pool.map(compete, requests))
        assert outcomes.count("cas_conflict") == 3
        winners = [outcome for outcome in outcomes if isinstance(outcome, MutationReceipt)]
        assert len(winners) == 1
        selected = store.published()
        assert len(selected) == 1 and selected[0] in children
        assert store.current(parent.revision_id).state == PublicationState.SUPERSEDED
        assert (
            sum(store.current(c.revision_id).state == PublicationState.CANDIDATE for c in children)
            == 3
        )


def test_concurrent_identical_operation_is_one_durable_mutation(tmp_path: Path) -> None:
    item = revision("concurrent-idempotence")
    request = command(MutationKind.CREATE, revisions=(item,))
    with KnowledgeStore(tmp_path) as store:
        barrier = Barrier(4)

        def invoke(_: int) -> MutationReceipt:
            barrier.wait(timeout=10)
            return store.execute(request)

        with ThreadPoolExecutor(max_workers=4) as pool:
            receipts = list(pool.map(invoke, range(4)))
        assert all(receipt == receipts[0] for receipt in receipts)
        assert store.current(item.revision_id) == receipts[0].transitions[0]
        assert store.receipt(request.operation_id) == receipts[0]


@pytest.mark.parametrize("omitted", ["event", "import"])
def test_refine_must_preserve_all_inherited_provenance(tmp_path: Path, omitted: str) -> None:
    parent = replace(
        revision("provenance-parent"),
        import_sources=(ImportSource(document_sha256="d" * 64, key="source key"),),
    )
    child = revision("provenance-child", parents=(parent,))
    incomplete = (
        replace(child, source_event_refs=())
        if omitted == "event"
        else replace(child, import_sources=())
    )
    with KnowledgeStore(tmp_path) as store:
        create(store, parent)
        before = store.statistics()
        with pytest.raises(StoreError, match="^invalid_operation$"):
            create(store, incomplete)
        assert store.statistics() == before
        with pytest.raises(StoreError, match="^missing_revision$"):
            store.revision(child.revision_id)
        assert create(store, child).created_revision_ids == (child.revision_id,)


@pytest.mark.parametrize(
    "variant",
    [
        "raw_duplicate_identity",
        "refine_new_identity",
        "merge_reused_identity",
        "merge_same_identity_parents",
    ],
)
def test_lineage_identity_rules_reject_invalid_candidates(tmp_path: Path, variant: str) -> None:
    parent, other = revision("identity-parent"), revision("identity-other")
    child = revision("identity-child", parents=(parent,))
    with KnowledgeStore(tmp_path) as store:
        create(store, parent, other)
        create(store, child)
        if variant == "raw_duplicate_identity":
            invalid = revision("bad-raw", experience_id=parent.experience_id)
        elif variant == "refine_new_identity":
            invalid = revision("bad-refine", parents=(parent,), experience_id=uuid4())
        elif variant == "merge_reused_identity":
            invalid = revision(
                "bad-merge", parents=(parent, other), experience_id=parent.experience_id
            )
        else:
            invalid = revision("bad-same-identity", parents=(parent, child))
        before = store.statistics()
        with pytest.raises(StoreError, match="^identity_conflict$"):
            create(store, invalid)
        assert store.statistics() == before


def test_create_batch_with_missing_parent_leaves_no_partial_candidate(tmp_path: Path) -> None:
    independent = revision("batch-independent")
    missing = revision("missing-parent")
    dependent = revision("dependent", parents=(missing,))
    with KnowledgeStore(tmp_path) as store:
        request = command(MutationKind.CREATE, revisions=(independent, dependent))
        with pytest.raises(StoreError, match="^missing_revision$"):
            store.execute(request)
        assert store.statistics()["operations"] == store.statistics()["revisions"] == 0
        for item in (independent, dependent):
            with pytest.raises(StoreError, match="^missing_revision$"):
                store.current(item.revision_id)
        with pytest.raises(StoreError, match="^missing_operation$"):
            store.receipt(request.operation_id)


@pytest.mark.parametrize("variant", ["missing_parent", "unrelated_extra", "missing_candidate"])
def test_publish_requires_exact_complete_expected_write_set(tmp_path: Path, variant: str) -> None:
    parent, unrelated = revision("expected-parent"), revision("expected-unrelated")
    child = revision("expected-child", parents=(parent,))
    with KnowledgeStore(tmp_path) as store:
        create(store, parent, unrelated)
        publish(store, parent)
        publish(store, unrelated)
        create(store, child)
        expected_items = {
            "missing_parent": (child,),
            "unrelated_extra": (child, parent, unrelated),
            "missing_candidate": (parent,),
        }[variant]
        before = tuple(store.current(r.revision_id) for r in (parent, unrelated, child))
        with pytest.raises(StoreError, match="^invalid_operation$"):
            store.execute(
                command(MutationKind.PUBLISH, expected=current_expected(store, *expected_items))
            )
        assert tuple(store.current(r.revision_id) for r in (parent, unrelated, child)) == before


def test_candidate_can_be_derived_from_retired_parent_but_cannot_publish(tmp_path: Path) -> None:
    parent = revision("retired-parent")
    child = revision("retired-parent-child", parents=(parent,))
    with KnowledgeStore(tmp_path) as store:
        create(store, parent)
        publish(store, parent)
        store.execute(command(MutationKind.RETIRE, expected=current_expected(store, parent)))
        create(store, child)
        before = tuple(store.current(r.revision_id) for r in (parent, child))
        with pytest.raises(StoreError, match="^cas_conflict$"):
            publish(store, child, parent)
        assert tuple(store.current(r.revision_id) for r in (parent, child)) == before
        assert not store.published()


def test_incomplete_rollback_write_set_cannot_restore_any_merge_parent(tmp_path: Path) -> None:
    left, right = revision("inverse-left"), revision("inverse-right")
    merged = revision("inverse-merged", parents=(left, right))
    with KnowledgeStore(tmp_path) as store:
        create(store, left, right)
        publish(store, left)
        publish(store, right)
        create(store, merged)
        receipt = publish(store, merged, left, right)
        inverse = rollback_command(receipt)
        with pytest.raises(StoreError, match="^cas_conflict$"):
            store.execute(replace(inverse, expected=inverse.expected[:-1]))
        assert store.published() == (merged,)
        assert all(store.current(t.revision_id) == t for t in receipt.transitions)


def test_revision_id_cannot_be_reused_to_edit_immutable_content(tmp_path: Path) -> None:
    item = revision("immutable")
    with KnowledgeStore(tmp_path) as store:
        receipt = create(store, item)
        with pytest.raises(StoreError, match="^identity_conflict$"):
            create(store, replace(item, text="silently changed"))
        assert store.revision(item.revision_id) == item
        assert store.current(item.revision_id) == receipt.transitions[0]


@pytest.mark.parametrize("limit", ["revisions", "operations", "bytes"])
def test_capacity_rejection_has_no_partial_journal_or_visibility(
    tmp_path: Path, limit: str
) -> None:
    limits = {
        "revisions": KnowledgeLimits(max_revisions=1),
        "operations": KnowledgeLimits(max_operations=1),
        "bytes": KnowledgeLimits(max_transaction_bytes=256),
    }[limit]
    first, second = revision("capacity-first"), revision("capacity-second")
    with KnowledgeStore(tmp_path, limits) as store:
        if limit == "operations":
            create(store, first)
            request = command(MutationKind.PUBLISH, expected=current_expected(store, first))
        else:
            request = command(MutationKind.CREATE, revisions=(first, second))
        before = store.statistics()
        with pytest.raises(StoreError, match="^capacity_exceeded$"):
            store.execute(request)
        assert store.statistics() == before
        assert not store.published()
        with pytest.raises(StoreError, match="^missing_operation$"):
            store.receipt(request.operation_id)
    with KnowledgeStore(tmp_path, limits) as reopened:
        assert reopened.statistics() == before


def test_sqlite_page_limit_failure_poison_requires_reopen_without_half_merge(
    tmp_path: Path,
) -> None:
    left, right = revision("page-limit-left"), revision("page-limit-right")
    merged = revision("page-limit-merged", parents=(left, right))
    with KnowledgeStore(tmp_path) as store:
        create(store, left, right)
        publish(store, left)
        publish(store, right)
        create(store, merged)
        request = replace(
            command(MutationKind.PUBLISH, expected=current_expected(store, merged, left, right)),
            decision_ref="d" * 2048,
            reason="r" * 2048,
        )
        before = tuple(store.current(r.revision_id) for r in (left, right, merged))
        operations_before = store.statistics()["operations"]
    size = (tmp_path / "knowledge.sqlite").stat().st_size
    with KnowledgeStore(tmp_path, KnowledgeLimits(max_store_bytes=size)) as constrained:
        with pytest.raises(sqlite3.DatabaseError):
            constrained.execute(request)
        with pytest.raises(StoreError, match="^store_poisoned$"):
            constrained.current(merged.revision_id)
    with KnowledgeStore(tmp_path) as reopened:
        assert reopened.statistics()["operations"] == operations_before
        assert tuple(reopened.current(t.revision_id) for t in before) == before
        assert set(reopened.published()) == {left, right}
        with pytest.raises(StoreError, match="^missing_operation$"):
            reopened.receipt(request.operation_id)
        # Raising the local disk limit permits an exact retry of the same operation.
        committed = reopened.execute(request)
        assert reopened.execute(request) == committed
        assert reopened.published() == (merged,)


class CommitBoundary(RuntimeError):
    pass


@pytest.mark.parametrize("boundary", ["before_commit", "after_commit"])
def test_commit_boundary_exception_requires_reopen_and_preserves_transaction_truth(
    tmp_path: Path, boundary: str
) -> None:
    item = revision("fault-" + boundary)
    request = command(MutationKind.CREATE, revisions=(item,))

    def fault_hook(point: str) -> None:
        if point == boundary:
            raise CommitBoundary(point)

    with KnowledgeStore(tmp_path, fault_hook=fault_hook) as store:
        with pytest.raises(CommitBoundary, match=boundary):
            store.execute(request)
        with pytest.raises(StoreError, match="^store_poisoned$"):
            store.execute(request)
    with KnowledgeStore(tmp_path) as reopened:
        if boundary == "before_commit":
            with pytest.raises(StoreError, match="^missing_revision$"):
                reopened.revision(item.revision_id)
            with pytest.raises(StoreError, match="^missing_operation$"):
                reopened.receipt(request.operation_id)
        else:
            assert reopened.revision(item.revision_id) == item
            assert reopened.receipt(request.operation_id).created_revision_ids == (
                item.revision_id,
            )
        committed = reopened.execute(request)
        assert reopened.execute(request) == committed
