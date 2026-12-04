"""Immutable global Skill values and pure publication decisions."""

import re
from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID, uuid5

from insrc.domain.codec import require
from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import (
    ExpectedTransition,
    MutationKind,
    PublicationState,
    PublicationTransition,
    SnapshotEntry,
    digest,
)
from insrc.learning.contracts import KnowledgeArtifact, LearningContract, artifact_body


def check(condition: bool, code: str = "invalid_operation") -> None:
    if not condition:
        raise StoreError(code)


def _hash(value: str) -> None:
    require(re.fullmatch(r"[0-9a-f]{64}", value) is not None, "Invalid artifact digest")


def _label(value: str) -> None:
    require(bool(value.strip()) and len(value.encode("utf-8")) <= 2048, "Invalid label")


def _unique(values: tuple[object, ...]) -> None:
    require(len(set(values)) == len(values), "Duplicate Skill reference")


@dataclass(frozen=True, kw_only=True)
class GenerationAttempt(LearningContract):
    operation_id: UUID
    request_artifact_id: str
    outcome_artifact_id: str | None = None

    def validate(self) -> None:
        _hash(self.request_artifact_id)
        if self.outcome_artifact_id is not None:
            _hash(self.outcome_artifact_id)
            require(self.outcome_artifact_id != self.request_artifact_id, "Self outcome")


@dataclass(frozen=True, kw_only=True)
class SkillRevision(LearningContract):
    """Direct sources plus immutable parent lineage; old sources are not flattened."""

    skill_id: UUID
    revision_id: UUID
    parent_revision_id: UUID | None
    trajectory_ids: tuple[str, ...]
    sop_ids: tuple[str, ...]
    output_artifact_id: str
    experience_refs: tuple[SnapshotEntry, ...]
    producer: str
    created_at: datetime

    def validate(self) -> None:
        require(self.parent_revision_id != self.revision_id, "Self Skill parent")
        require(len(self.trajectory_ids) <= 128 and len(self.sop_ids) <= 128, "Skill source limit")
        require(len(self.experience_refs) <= 512, "Experience reference limit")
        for value in (*self.trajectory_ids, *self.sop_ids, self.output_artifact_id):
            _hash(value)
        _unique(self.trajectory_ids)
        _unique(self.sop_ids)
        _unique(tuple(item.revision_id for item in self.experience_refs))
        _unique(tuple(item.transition_id for item in self.experience_refs))
        _label(self.producer)
        require(self.created_at.utcoffset() is not None, "Timezone required")


@dataclass(frozen=True, kw_only=True)
class SkillCommand(LearningContract):
    operation_id: UUID
    kind: MutationKind
    created_at: datetime
    reason: str
    decision_ref: str
    revision: SkillRevision | None = None
    expected: tuple[ExpectedTransition, ...] = ()
    rollback_operation_id: UUID | None = None

    def validate(self) -> None:
        require(len(self.expected) <= 2, "Skill expected transition limit")
        _unique(tuple(item.revision_id for item in self.expected))
        _unique(tuple(item.transition_id for item in self.expected))
        _label(self.reason)
        _label(self.decision_ref)
        require(self.created_at.utcoffset() is not None, "Timezone required")
        require(self.rollback_operation_id != self.operation_id, "Self rollback")


@dataclass(frozen=True, kw_only=True)
class SkillReceipt(LearningContract):
    operation_id: UUID
    kind: MutationKind
    transitions: tuple[PublicationTransition, ...]
    created_revision_id: UUID | None = None
    rolled_back_operation_id: UUID | None = None

    def validate(self) -> None:
        require(len(self.transitions) <= 2, "Skill receipt transition limit")
        _unique(tuple(item.revision_id for item in self.transitions))
        _unique(tuple(item.transition_id for item in self.transitions))
        require(
            all(item.operation_id == self.operation_id for item in self.transitions),
            "Skill receipt operation mismatch",
        )
        require(self.rolled_back_operation_id != self.operation_id, "Self rollback")


@dataclass(frozen=True, kw_only=True)
class SkillBinding(LearningContract):
    skill_id: UUID
    revision_id: UUID
    transition_id: UUID
    revision_sha256: str

    def validate(self) -> None:
        _hash(self.revision_sha256)


@dataclass
class SkillState:
    revisions: dict[UUID, SkillRevision] = field(default_factory=dict)
    current: dict[UUID, PublicationTransition] = field(default_factory=dict)
    transitions: dict[UUID, PublicationTransition] = field(default_factory=dict)
    receipts: dict[UUID, SkillReceipt] = field(default_factory=dict)
    fingerprints: dict[UUID, str] = field(default_factory=dict)

    def apply(self, command: SkillCommand, receipt: SkillReceipt) -> None:
        if command.revision is not None:
            self.revisions[command.revision.revision_id] = command.revision
        for transition in receipt.transitions:
            self.current[transition.revision_id] = transition
            self.transitions[transition.transition_id] = transition
        self.receipts[command.operation_id] = receipt
        self.fingerprints[command.operation_id] = digest(command)


def output_text(artifact: KnowledgeArtifact, operations: tuple[str, ...]) -> str:
    body = artifact_body(artifact)
    check(
        artifact.kind == "generation"
        and type(body) is dict
        and body.get("status") == "succeeded"
        and body.get("operation") in operations,
        "invalid_skill_output",
    )
    text = body.get("text")
    check(
        type(text) is str and bool(text.strip()) and len(text.encode("utf-8")) <= 32768,
        "invalid_skill_output",
    )
    if not isinstance(text, str):
        raise StoreError("invalid_skill_output")
    return text


def ancestors(artifact_id: str, artifacts: dict[str, KnowledgeArtifact]) -> set[str]:
    result: set[str] = set()
    pending = [artifact_id]
    while pending:
        item = pending.pop()
        check(item in artifacts, "missing_artifact")
        if item not in result:
            result.add(item)
            pending.extend(artifacts[item].parents)
    return result


def _validate_sources(
    state: SkillState, revision: SkillRevision, artifacts: dict[str, KnowledgeArtifact]
) -> None:
    reachable = ancestors(revision.output_artifact_id, artifacts)
    output_text(artifacts[revision.output_artifact_id], ("merge", "refine"))
    for item in revision.trajectory_ids:
        check(item in reachable and artifacts[item].kind == "trajectory", "invalid_skill_source")
    for item in revision.sop_ids:
        check(item in reachable, "invalid_skill_source")
        output_text(artifacts[item], ("extract",))
        check(
            any(artifacts[source].kind == "trajectory" for source in ancestors(item, artifacts)),
            "invalid_skill_source",
        )
    if revision.parent_revision_id is None:
        check(bool(revision.sop_ids) and bool(revision.trajectory_ids), "invalid_skill_source")
    else:
        check(revision.parent_revision_id in state.revisions, "missing_revision")
        parent = state.revisions[revision.parent_revision_id]
        check(parent.output_artifact_id in reachable, "invalid_skill_source")
        check(parent.created_at <= revision.created_at)


def plan(
    state: SkillState,
    command: SkillCommand,
    skill_id: UUID,
    artifacts: dict[str, KnowledgeArtifact],
) -> SkillReceipt:
    expected = {item.revision_id: item.transition_id for item in command.expected}
    changes: dict[UUID, PublicationState] = {}
    created = None
    rolled_back = None
    if command.kind != MutationKind.CREATE:
        check(command.revision is None)
    if command.kind != MutationKind.ROLLBACK:
        check(command.rollback_operation_id is None)
    for rid, tid in expected.items():
        check(rid in state.current, "missing_revision")
        check(state.current[rid].transition_id == tid, "cas_conflict")
    if command.kind == MutationKind.CREATE:
        revision = command.revision
        check(revision is not None and not expected)
        if revision is None:
            raise StoreError("invalid_operation")
        check(revision.skill_id == skill_id, "identity_conflict")
        check(revision.revision_id not in state.revisions, "identity_conflict")
        check(revision.created_at <= command.created_at)
        _validate_sources(state, revision, artifacts)
        changes[revision.revision_id] = PublicationState.CANDIDATE
        created = revision.revision_id
    elif command.kind == MutationKind.PUBLISH:
        candidates = [
            rid for rid in expected if state.current[rid].state == PublicationState.CANDIDATE
        ]
        check(len(candidates) == 1)
        revision = state.revisions[candidates[0]]
        parents = (
            {revision.parent_revision_id} if revision.parent_revision_id is not None else set()
        )
        check(set(expected) == {revision.revision_id, *parents})
        if revision.parent_revision_id is None:
            # A previously consumed empty head cannot become fresh again through retirement.
            check(
                not any(t.state == PublicationState.PUBLISHED for t in state.transitions.values()),
                "cas_conflict",
            )
        else:
            check(
                state.current[revision.parent_revision_id].state == PublicationState.PUBLISHED,
                "cas_conflict",
            )
            changes[revision.parent_revision_id] = PublicationState.SUPERSEDED
        changes[revision.revision_id] = PublicationState.PUBLISHED
    elif command.kind in (MutationKind.REJECT, MutationKind.RETIRE):
        check(len(expected) == 1)
        rid = next(iter(expected))
        required = (
            PublicationState.CANDIDATE
            if command.kind == MutationKind.REJECT
            else PublicationState.PUBLISHED
        )
        check(state.current[rid].state == required, "cas_conflict")
        changes[rid] = (
            PublicationState.REJECTED
            if command.kind == MutationKind.REJECT
            else PublicationState.RETIRED
        )
    elif command.kind == MutationKind.ROLLBACK:
        check(command.rollback_operation_id in state.receipts, "missing_operation")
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
    else:
        raise StoreError("invalid_operation")
    check(
        sum(
            changes.get(rid, current.state) == PublicationState.PUBLISHED
            for rid, current in state.current.items()
        )
        <= 1,
        "identity_conflict",
    )
    transitions = []
    for rid, status in sorted(changes.items(), key=lambda item: str(item[0])):
        previous_transition = state.current.get(rid)
        if previous_transition is not None:
            check(previous_transition.created_at <= command.created_at)
        transitions.append(
            PublicationTransition(
                transition_id=uuid5(command.operation_id, f"{rid}/skill-publication/v1"),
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
    return SkillReceipt(
        operation_id=command.operation_id,
        kind=command.kind,
        transitions=tuple(transitions),
        created_revision_id=created,
        rolled_back_operation_id=rolled_back,
    )
