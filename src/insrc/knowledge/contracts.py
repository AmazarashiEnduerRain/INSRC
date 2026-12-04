"""Versioned, immutable textual knowledge values; no production or retrieval policy."""

import re
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import ClassVar
from uuid import UUID

from insrc.domain.codec import Contract, ContractError, compact_json, require, to_data
from insrc.domain.hashing import sha256_text

MAX_TEXT_BYTES = 64 * 1024
MAX_LABEL_BYTES = 2048
MAX_PARENTS = 128
MAX_SOURCES = 512
MAX_COMMAND_REVISIONS = 128
MAX_TRANSITIONS = MAX_PARENTS + 1
MAX_SNAPSHOT_ENTRIES = 10000


class KnowledgeContract(Contract):
    schema_version: ClassVar[str] = "insrc.knowledge/v1"


@dataclass(frozen=True, kw_only=True)
class ActiveCapacity(KnowledgeContract):
    """Explicit per-commit published-set ceilings, independent of history storage."""

    max_entries: int | None = None
    max_text_bytes: int | None = None

    def validate(self) -> None:
        require(self.max_entries is None or self.max_entries >= 0, "Invalid active entry ceiling")
        require(
            self.max_text_bytes is None or self.max_text_bytes >= 0,
            "Invalid active text ceiling",
        )


def canonical(value: object) -> str:
    """Canonical JSON for knowledge digests, preserving the exact Unicode text."""
    try:
        encoded = compact_json(to_data(value) if isinstance(value, Contract) else value)
        encoded.encode("utf-8")
        return encoded
    except (TypeError, ValueError, UnicodeError, RecursionError):
        raise ContractError("Invalid canonical JSON value") from None


def digest(value: object) -> str:
    return sha256_text(canonical(value))


def _label(value: str) -> None:
    require(bool(value.strip()), "Required label cannot be blank")
    require(len(value.encode("utf-8")) <= MAX_LABEL_BYTES, "Label byte limit")


def _sha256(value: str) -> None:
    require(re.fullmatch(r"[0-9a-f]{64}", value) is not None, "Invalid SHA-256 digest")


def _aware(value: datetime) -> None:
    require(value.utcoffset() is not None, "Timezone-aware timestamp required")


def _unique(values: tuple[object, ...]) -> None:
    require(len(set(values)) == len(values), "Duplicate knowledge identity or reference")


@dataclass(frozen=True, kw_only=True)
class Producer(KnowledgeContract):
    kind: str
    version: str

    def validate(self) -> None:
        _label(self.kind)
        _label(self.version)


@dataclass(frozen=True, kw_only=True)
class ImportSource(KnowledgeContract):
    document_sha256: str
    key: str

    def validate(self) -> None:
        _sha256(self.document_sha256)
        require(len(self.key.encode("utf-8")) <= MAX_LABEL_BYTES, "Import key byte limit")


@dataclass(frozen=True, kw_only=True)
class ExperienceRevision(KnowledgeContract):
    experience_id: UUID
    revision_id: UUID
    parent_revision_ids: tuple[UUID, ...]
    source_event_refs: tuple[UUID, ...]
    import_sources: tuple[ImportSource, ...]
    producer: Producer
    text: str
    created_at: datetime

    def validate(self) -> None:
        require(len(self.text.encode("utf-8")) <= MAX_TEXT_BYTES, "Experience text byte limit")
        require(len(self.parent_revision_ids) <= MAX_PARENTS, "Parent reference limit")
        require(
            len(self.source_event_refs) + len(self.import_sources) <= MAX_SOURCES,
            "Source reference limit",
        )
        _unique(self.parent_revision_ids)
        _unique(self.source_event_refs)
        _unique(self.import_sources)
        require(self.revision_id not in self.parent_revision_ids, "Revision cannot parent itself")
        _aware(self.created_at)


class PublicationState(StrEnum):
    CANDIDATE = "candidate"
    PUBLISHED = "published"
    REJECTED = "rejected"
    SUPERSEDED = "superseded"
    RETIRED = "retired"


@dataclass(frozen=True, kw_only=True)
class ExpectedTransition(KnowledgeContract):
    revision_id: UUID
    transition_id: UUID


@dataclass(frozen=True, kw_only=True)
class PublicationTransition(KnowledgeContract):
    transition_id: UUID
    revision_id: UUID
    previous_transition_id: UUID | None
    state: PublicationState
    operation_id: UUID
    decision_ref: str
    reason: str
    created_at: datetime

    def validate(self) -> None:
        require(
            self.previous_transition_id != self.transition_id, "Transition cannot follow itself"
        )
        _label(self.decision_ref)
        _label(self.reason)
        _aware(self.created_at)


class MutationKind(StrEnum):
    CREATE = "create"
    PUBLISH = "publish"
    REJECT = "reject"
    RETIRE = "retire"
    ROLLBACK = "rollback"
    FREEZE = "freeze"
    CONSOLIDATE = "consolidate"


@dataclass(frozen=True, kw_only=True)
class KnowledgeCommand(KnowledgeContract):
    operation_id: UUID
    kind: MutationKind
    created_at: datetime
    decision_ref: str
    reason: str
    revisions: tuple[ExperienceRevision, ...] = ()
    expected: tuple[ExpectedTransition, ...] = ()
    rollback_operation_id: UUID | None = None
    import_document_sha256: str | None = None

    def validate(self) -> None:
        require(len(self.revisions) <= MAX_COMMAND_REVISIONS, "Command revision limit")
        require(len(self.expected) <= MAX_TRANSITIONS, "Expected transition limit")
        _label(self.decision_ref)
        _label(self.reason)
        _aware(self.created_at)
        if self.import_document_sha256 is not None:
            _sha256(self.import_document_sha256)
        _unique(tuple(revision.revision_id for revision in self.revisions))
        _unique(tuple(expected.revision_id for expected in self.expected))
        _unique(tuple(expected.transition_id for expected in self.expected))
        require(
            self.rollback_operation_id != self.operation_id, "Operation cannot roll itself back"
        )


@dataclass(frozen=True, kw_only=True)
class SnapshotEntry(KnowledgeContract):
    experience_id: UUID
    revision_id: UUID
    transition_id: UUID
    revision_sha256: str

    def validate(self) -> None:
        _sha256(self.revision_sha256)


def revision_digest(revision: ExperienceRevision) -> str:
    return digest(revision)


def snapshot_digest(store_id: UUID, entries: tuple[SnapshotEntry, ...]) -> str:
    return digest({"store_id": str(store_id), "entries": [to_data(entry) for entry in entries]})


@dataclass(frozen=True, kw_only=True)
class KnowledgeSnapshot(KnowledgeContract):
    store_id: UUID
    snapshot_id: str
    entries: tuple[SnapshotEntry, ...]

    def validate(self) -> None:
        require(len(self.entries) <= MAX_SNAPSHOT_ENTRIES, "Snapshot entry limit")
        _sha256(self.snapshot_id)
        _unique(tuple(entry.experience_id for entry in self.entries))
        _unique(tuple(entry.revision_id for entry in self.entries))
        _unique(tuple(entry.transition_id for entry in self.entries))
        require(
            self.snapshot_id == snapshot_digest(self.store_id, self.entries),
            "Snapshot content digest mismatch",
        )


@dataclass(frozen=True, kw_only=True)
class MutationReceipt(KnowledgeContract):
    operation_id: UUID
    kind: MutationKind
    transitions: tuple[PublicationTransition, ...] = ()
    created_revision_ids: tuple[UUID, ...] = ()
    snapshot: KnowledgeSnapshot | None = None
    rolled_back_operation_id: UUID | None = None
    import_document_sha256: str | None = None

    def validate(self) -> None:
        require(len(self.transitions) <= MAX_TRANSITIONS, "Receipt transition limit")
        require(len(self.created_revision_ids) <= MAX_COMMAND_REVISIONS, "Receipt revision limit")
        if self.import_document_sha256 is not None:
            _sha256(self.import_document_sha256)
        _unique(tuple(transition.transition_id for transition in self.transitions))
        _unique(tuple(transition.revision_id for transition in self.transitions))
        _unique(self.created_revision_ids)
        require(
            all(transition.operation_id == self.operation_id for transition in self.transitions),
            "Receipt transition operation mismatch",
        )
        require(
            self.rolled_back_operation_id != self.operation_id,
            "Receipt cannot roll itself back",
        )
