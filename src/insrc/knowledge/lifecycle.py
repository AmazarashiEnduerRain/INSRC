"""Pure publication planning. A receipt is the complete atomic write set."""

from dataclasses import dataclass, field
from uuid import UUID, uuid5

from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import (
    ExperienceRevision,
    KnowledgeCommand,
    KnowledgeSnapshot,
    MutationKind,
    MutationReceipt,
    PublicationState,
    PublicationTransition,
    SnapshotEntry,
    revision_digest,
    snapshot_digest,
)


def check(condition: bool, code: str = "invalid_operation") -> None:
    if not condition:
        raise StoreError(code)


@dataclass
class Projection:
    revisions: dict[UUID, ExperienceRevision] = field(default_factory=dict)
    current: dict[UUID, PublicationTransition] = field(default_factory=dict)
    transitions: dict[UUID, PublicationTransition] = field(default_factory=dict)
    receipts: dict[UUID, MutationReceipt] = field(default_factory=dict)
    fingerprints: dict[UUID, str] = field(default_factory=dict)
    snapshots: dict[str, KnowledgeSnapshot] = field(default_factory=dict)

    def apply(self, command: KnowledgeCommand, receipt: MutationReceipt, fingerprint: str) -> None:
        for revision in command.revisions:
            self.revisions[revision.revision_id] = revision
        for transition in receipt.transitions:
            self.current[transition.revision_id] = transition
            self.transitions[transition.transition_id] = transition
        self.receipts[command.operation_id] = receipt
        self.fingerprints[command.operation_id] = fingerprint
        if receipt.snapshot is not None:
            self.snapshots[receipt.snapshot.snapshot_id] = receipt.snapshot


def plan(state: Projection, command: KnowledgeCommand, store_id: UUID) -> MutationReceipt:
    """Validate everything before producing any writes; replay uses the same validator."""
    changes: dict[UUID, PublicationState] = {}
    snapshot = None
    rolled_back = None
    expected = {item.revision_id: item.transition_id for item in command.expected}
    check(len(expected) == len(command.expected))
    if command.kind != MutationKind.CREATE:
        check(not command.revisions)
        check(command.import_document_sha256 is None)
    if command.kind != MutationKind.ROLLBACK:
        check(command.rollback_operation_id is None)
    for revision_id, transition_id in expected.items():
        check(revision_id in state.current, "missing_revision")
        check(state.current[revision_id].transition_id == transition_id, "cas_conflict")

    if command.kind == MutationKind.CREATE:
        check(not expected)
        identities = {r.experience_id for r in state.revisions.values()}
        created: set[UUID] = set()
        new_identities: set[UUID] = set()
        for revision in command.revisions:
            check(revision.revision_id not in state.revisions, "identity_conflict")
            check(revision.revision_id not in created, "identity_conflict")
            check(revision.created_at <= command.created_at)
            if command.import_document_sha256 is not None:
                check(not revision.parent_revision_ids and not revision.source_event_refs)
                check(
                    len(revision.import_sources) == 1
                    and revision.import_sources[0].document_sha256 == command.import_document_sha256
                )
            created.add(revision.revision_id)
            parents = []
            for parent_id in revision.parent_revision_ids:
                check(parent_id in state.revisions, "missing_revision")
                parents.append(state.revisions[parent_id])
            if len(parents) == 1:
                check(revision.experience_id == parents[0].experience_id, "identity_conflict")
            else:
                check(
                    revision.experience_id not in identities | new_identities, "identity_conflict"
                )
                check(len({p.experience_id for p in parents}) == len(parents), "identity_conflict")
                new_identities.add(revision.experience_id)
            for parent in parents:
                check(set(parent.source_event_refs) <= set(revision.source_event_refs))
                check(set(parent.import_sources) <= set(revision.import_sources))
                check(parent.created_at <= revision.created_at)
            changes[revision.revision_id] = PublicationState.CANDIDATE
    elif command.kind == MutationKind.CONSOLIDATE:
        # This explicit new command leaves historical PUBLISH semantics unchanged.
        # expected[0] names the child; other candidates are consumed provenance.
        check(bool(command.expected))
        target_id = command.expected[0].revision_id
        check(state.current[target_id].state == PublicationState.CANDIDATE, "cas_conflict")
        target = state.revisions[target_id]
        check(bool(target.parent_revision_ids))
        consumed: set[UUID] = set()
        pending = [(rid, frozenset({target_id})) for rid in target.parent_revision_ids]
        while pending:
            parent_id, path = pending.pop()
            check(parent_id not in path, "invalid_operation")
            if parent_id in consumed:
                continue
            check(parent_id in state.current, "missing_revision")
            consumed.add(parent_id)
            check(len(consumed) <= 128, "invalid_operation")
            status = state.current[parent_id].state
            check(
                status in (PublicationState.CANDIDATE, PublicationState.PUBLISHED), "cas_conflict"
            )
            if status == PublicationState.CANDIDATE:
                pending.extend(
                    (rid, path | {parent_id})
                    for rid in state.revisions[parent_id].parent_revision_ids
                )
        check(set(expected) == {target_id, *consumed})
        changes[target_id] = PublicationState.PUBLISHED
        changes.update({rid: PublicationState.SUPERSEDED for rid in consumed})
    elif command.kind == MutationKind.PUBLISH:
        candidates = [
            rid for rid in expected if state.current[rid].state == PublicationState.CANDIDATE
        ]
        check(len(candidates) == 1)
        target = state.revisions[candidates[0]]
        check(set(expected) == {target.revision_id, *target.parent_revision_ids})
        changes[target.revision_id] = PublicationState.PUBLISHED
        for parent_id in target.parent_revision_ids:
            check(state.current[parent_id].state == PublicationState.PUBLISHED, "cas_conflict")
            changes[parent_id] = PublicationState.SUPERSEDED
    elif command.kind in (MutationKind.REJECT, MutationKind.RETIRE):
        check(len(expected) == 1)
        target_id = next(iter(expected))
        required = (
            PublicationState.CANDIDATE
            if command.kind == MutationKind.REJECT
            else PublicationState.PUBLISHED
        )
        check(state.current[target_id].state == required, "cas_conflict")
        changes[target_id] = (
            PublicationState.REJECTED
            if command.kind == MutationKind.REJECT
            else PublicationState.RETIRED
        )
    elif command.kind == MutationKind.ROLLBACK:
        check(command.rollback_operation_id in state.receipts, "missing_operation")
        # The check above narrows the logical value, not its static type.
        if command.rollback_operation_id is None:
            raise StoreError("missing_operation")
        original = state.receipts[command.rollback_operation_id]
        check(original.kind not in (MutationKind.CREATE, MutationKind.FREEZE))
        check(
            expected == {t.revision_id: t.transition_id for t in original.transitions},
            "cas_conflict",
        )
        for transition in original.transitions:
            previous = transition.previous_transition_id
            check(previous is not None)
            if previous is not None:
                changes[transition.revision_id] = state.transitions[previous].state
        rolled_back = original.operation_id
    elif command.kind == MutationKind.FREEZE:
        check(not expected)
        entries = tuple(
            SnapshotEntry(
                experience_id=revision.experience_id,
                revision_id=revision.revision_id,
                transition_id=state.current[revision.revision_id].transition_id,
                revision_sha256=revision_digest(revision),
            )
            for revision in sorted(state.revisions.values(), key=lambda item: str(item.revision_id))
            if state.current[revision.revision_id].state == PublicationState.PUBLISHED
        )
        snapshot = KnowledgeSnapshot(
            store_id=store_id, snapshot_id=snapshot_digest(store_id, entries), entries=entries
        )
    else:
        raise StoreError("invalid_operation")

    # Check the entire post-transaction view, including rollback restoring old heads.
    heads: set[UUID] = set()
    for rid, revision in state.revisions.items():
        if changes.get(rid, state.current[rid].state) == PublicationState.PUBLISHED:
            check(revision.experience_id not in heads, "identity_conflict")
            heads.add(revision.experience_id)
    transitions = []
    for rid, status in sorted(changes.items(), key=lambda item: str(item[0])):
        previous_transition = state.current.get(rid)
        if previous_transition is not None:
            check(command.created_at >= previous_transition.created_at)
        transitions.append(
            PublicationTransition(
                transition_id=uuid5(command.operation_id, f"{rid}/publication/v1"),
                revision_id=rid,
                previous_transition_id=(
                    previous_transition.transition_id if previous_transition else None
                ),
                state=status,
                operation_id=command.operation_id,
                decision_ref=command.decision_ref,
                reason=command.reason,
                created_at=command.created_at,
            )
        )
    return MutationReceipt(
        operation_id=command.operation_id,
        kind=command.kind,
        transitions=tuple(transitions),
        created_revision_ids=tuple(r.revision_id for r in command.revisions),
        snapshot=snapshot,
        rolled_back_operation_id=rolled_back,
        import_document_sha256=command.import_document_sha256,
    )
