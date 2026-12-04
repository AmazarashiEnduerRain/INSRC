"""Owned, bounded learning journal; existing knowledge/v1 storage stays independent."""

import shutil
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from types import TracebackType
from typing import overload
from uuid import UUID, uuid4, uuid5

from insrc.domain.codec import ContractError, from_data, require, strict_json
from insrc.durable.storage_support import StoreError, StoreOwner, safe_path
from insrc.knowledge.contracts import PublicationState, PublicationTransition, canonical, digest
from insrc.learning.contracts import KnowledgeArtifact, LearningContract
from insrc.learning.skills import (
    GenerationAttempt,
    SkillBinding,
    SkillCommand,
    SkillReceipt,
    SkillRevision,
    SkillState,
    check,
    output_text,
    plan,
)

MAX_JOURNAL_BYTES = 512 * 1024 * 1024
MAX_ENTRIES = 200000
MAX_ENTRY_BYTES = 4 * 1024 * 1024  # Includes escaped, canonical artifact JSON envelopes.
MAX_DATABASE_BYTES = 1024 * 1024 * 1024
MIN_FREE_BYTES = 16 * 1024 * 1024
META_DDL = "CREATE TABLE metadata (singleton INTEGER PRIMARY KEY CHECK(singleton=1), version INTEGER NOT NULL, store_id TEXT NOT NULL, knowledge_store_id TEXT NOT NULL, head_sequence INTEGER NOT NULL, head_hash TEXT NOT NULL)"
JOURNAL_DDL = "CREATE TABLE journal (sequence INTEGER PRIMARY KEY, body TEXT NOT NULL, previous_hash TEXT NOT NULL, entry_hash TEXT NOT NULL)"
SCHEMA = [("journal", JOURNAL_DDL), ("metadata", META_DDL)]


@dataclass(frozen=True, kw_only=True)
class LearningStoreLimits:
    """Deployment resource limits; not part of knowledge or operation identities.

    Raising a limit preserves the append-only journal. Opening a store still
    validates its complete history; a larger limit is not a compaction strategy.
    """

    max_entries: int = MAX_ENTRIES
    max_journal_bytes: int = MAX_JOURNAL_BYTES
    max_database_bytes: int = MAX_DATABASE_BYTES
    min_free_bytes: int = MIN_FREE_BYTES

    def __post_init__(self) -> None:
        require(
            type(self.max_entries) is int and 1 <= self.max_entries <= 2000000,
            "Learning journal entry limit",
        )
        require(
            type(self.max_journal_bytes) is int and 65536 <= self.max_journal_bytes <= 4 * 1024**3,
            "Learning journal byte limit",
        )
        require(
            type(self.max_database_bytes) is int
            and 65536 <= self.max_database_bytes <= 8 * 1024**3
            and self.max_database_bytes % 4096 == 0,
            "Learning database byte limit",
        )
        require(
            type(self.min_free_bytes) is int and 1024**2 <= self.min_free_bytes <= 1024**3,
            "Learning free disk reserve",
        )


@dataclass(frozen=True, kw_only=True)
class LearningEntry(LearningContract):
    kind: str
    artifact: KnowledgeArtifact | None = None
    attempt: GenerationAttempt | None = None
    command: SkillCommand | None = None
    receipt: SkillReceipt | None = None
    binding_key: UUID | None = None
    binding_artifact_id: str | None = None

    def validate(self) -> None:
        shape = (
            self.artifact is not None,
            self.attempt is not None,
            self.command is not None,
            self.receipt is not None,
            self.binding_key is not None,
            self.binding_artifact_id is not None,
        )
        expected = {
            "artifact": (True, False, False, False, False, False),
            "reserve": (False, True, False, False, False, False),
            "finish": (False, True, False, False, False, False),
            "skill": (False, False, True, True, False, False),
            "binding": (False, False, False, False, True, True),
        }
        require(self.kind in expected and shape == expected[self.kind], "Invalid learning entry")


class LearningStore:
    """One owner and one append-only journal for artifacts, attempts and Skill decisions."""

    def __init__(
        self,
        root: Path,
        knowledge_store_id: UUID | None = None,
        *,
        fault_hook: Callable[[str], None] | None = None,
        limits: LearningStoreLimits | None = None,
    ) -> None:
        if knowledge_store_id is not None:
            check(
                isinstance(knowledge_store_id, UUID) and knowledge_store_id.int != 0,
                "invalid_identity",
            )
        self.limits = limits or LearningStoreLimits(
            max_entries=MAX_ENTRIES,
            max_journal_bytes=MAX_JOURNAL_BYTES,
            max_database_bytes=MAX_DATABASE_BYTES,
            min_free_bytes=MIN_FREE_BYTES,
        )
        self._lock = threading.RLock()
        self._owner = StoreOwner(root)
        self.root = self._owner.root
        self._connection: sqlite3.Connection | None = None
        self._fault = fault_hook or (lambda _: None)
        self._poisoned = False
        self._artifacts: dict[str, KnowledgeArtifact] = {}
        self._attempts: dict[UUID, GenerationAttempt] = {}
        self._bindings: dict[UUID, str] = {}
        self._state = SkillState()
        self._sequence = 0
        self._bytes = 0
        try:
            path = self._paths()
            existed = path.exists()
            check(existed or knowledge_store_id is not None, "knowledge_identity_required")
            check(
                not existed or path.stat().st_size <= self.limits.max_database_bytes,
                "capacity_exceeded",
            )
            connection = sqlite3.connect(
                path, isolation_level=None, timeout=5, check_same_thread=False
            )
            self._connection = connection
            connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_ENTRY_BYTES + 4096)
            connection.execute("PRAGMA trusted_schema=OFF")
            connection.execute("PRAGMA cache_size=-2048")
            check(connection.execute("PRAGMA page_size").fetchone() == (4096,), "integrity_error")
            objects = connection.execute(
                "SELECT name,sql FROM sqlite_master WHERE name NOT GLOB 'sqlite_*' ORDER BY name"
            ).fetchall()
            if not objects:
                check(not existed, "integrity_error")
                check(
                    shutil.disk_usage(self.root).free >= self.limits.min_free_bytes + 16384,
                    "capacity_exceeded",
                )
                self._configure(connection)
                store_id = uuid4()
                initial_hash = self._genesis(store_id, knowledge_store_id)
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(META_DDL)
                connection.execute(JOURNAL_DDL)
                connection.execute(
                    "INSERT INTO metadata VALUES(1,1,?,?,0,?)",
                    (str(store_id), str(knowledge_store_id), initial_hash),
                )
                connection.execute("COMMIT")
                objects = SCHEMA
            check(objects == SCHEMA, "integrity_error")
            check(connection.execute("PRAGMA quick_check").fetchone() == ("ok",), "integrity_error")
            metadata = connection.execute(
                "SELECT singleton,version,store_id,knowledge_store_id,head_sequence,head_hash FROM metadata"
            ).fetchall()
            check(len(metadata) == 1 and metadata[0][:2] == (1, 1), "integrity_error")
            self.store_id = UUID(metadata[0][2])
            self.knowledge_store_id = UUID(metadata[0][3])
            check(self.store_id.int != 0 and self.knowledge_store_id.int != 0, "integrity_error")
            check(
                knowledge_store_id is None or knowledge_store_id == self.knowledge_store_id,
                "knowledge_store_mismatch",
            )
            self.skill_id = uuid5(self.knowledge_store_id, "global-skill/v1")
            self._configure(connection)
            self._tail = self._genesis(self.store_id, self.knowledge_store_id)
            aggregate = connection.execute(
                "SELECT COUNT(*),COALESCE(SUM(length(CAST(body AS BLOB))),0) FROM journal"
            ).fetchone()
            check(
                aggregate[0] <= self.limits.max_entries
                and aggregate[1] <= self.limits.max_journal_bytes,
                "capacity_exceeded",
            )
            for row in connection.execute(
                "SELECT sequence,body,previous_hash,entry_hash FROM journal ORDER BY sequence"
            ):
                self._replay(row)
            check(metadata[0][4:] == (self._sequence, self._tail), "integrity_error")
            self._data_version = connection.execute("PRAGMA data_version").fetchone()[0]
        except (sqlite3.DatabaseError, ContractError, ValueError, TypeError, KeyError):
            self.close()
            raise StoreError("integrity_error") from None
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _genesis(store_id: UUID, knowledge_store_id: UUID | None) -> str:
        return digest(
            {
                "schema_version": "insrc.learning/v1",
                "store_id": str(store_id),
                "knowledge_store_id": str(knowledge_store_id),
            }
        )

    def _paths(self) -> Path:
        for suffix in ("", "-journal", "-wal", "-shm"):
            path = safe_path(self.root, self.root / ("learning.sqlite" + suffix))
            check(not path.exists() or path.is_file(), "unsafe_path")
        return self.root / "learning.sqlite"

    def _configure(self, connection: sqlite3.Connection) -> None:
        check(
            connection.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",),
            "integrity_error",
        )
        connection.execute("PRAGMA synchronous=EXTRA")
        connection.execute(f"PRAGMA max_page_count={self.limits.max_database_bytes // 4096}")

    @staticmethod
    def _entry_hash(sequence: int, body: str, previous: str) -> str:
        return digest({"sequence": sequence, "body": body, "previous": previous})

    def _validate(self, entry: LearningEntry) -> None:
        if entry.artifact is not None:
            artifact = entry.artifact
            check(artifact.artifact_id not in self._artifacts, "identity_conflict")
            check(all(parent in self._artifacts for parent in artifact.parents), "missing_artifact")
        elif entry.attempt is not None:
            attempt = entry.attempt
            check(attempt.request_artifact_id in self._artifacts, "missing_artifact")
            check(
                self._artifacts[attempt.request_artifact_id].kind == "generation-request",
                "invalid_generation_request",
            )
            if entry.kind == "reserve":
                check(
                    attempt.operation_id not in self._attempts
                    and attempt.outcome_artifact_id is None,
                    "operation_conflict",
                )
            else:
                check(attempt.operation_id in self._attempts, "missing_operation")
                old = self._attempts[attempt.operation_id]
                check(
                    old.request_artifact_id == attempt.request_artifact_id
                    and old.outcome_artifact_id is None,
                    "operation_conflict",
                )
                outcome_id = attempt.outcome_artifact_id
                check(outcome_id is not None and outcome_id in self._artifacts, "missing_artifact")
                if outcome_id is None:
                    raise StoreError("missing_artifact")
                outcome = self._artifacts[outcome_id]
                check(
                    outcome.kind == "generation"
                    and outcome.parents == (attempt.request_artifact_id,),
                    "invalid_generation_outcome",
                )
        elif entry.command is not None and entry.receipt is not None:
            check(entry.command.operation_id not in self._state.receipts, "operation_conflict")
            check(
                plan(self._state, entry.command, self.skill_id, self._artifacts) == entry.receipt,
                "integrity_error",
            )
        else:
            check(entry.binding_key not in self._bindings, "binding_conflict")
            check(entry.binding_artifact_id in self._artifacts, "missing_artifact")

    def _apply(self, entry: LearningEntry) -> None:
        if entry.artifact is not None:
            self._artifacts[entry.artifact.artifact_id] = entry.artifact
        elif entry.attempt is not None:
            self._attempts[entry.attempt.operation_id] = entry.attempt
        elif entry.command is not None and entry.receipt is not None:
            self._state.apply(entry.command, entry.receipt)
        elif entry.binding_key is not None and entry.binding_artifact_id is not None:
            self._bindings[entry.binding_key] = entry.binding_artifact_id

    def _replay(self, row: tuple[object, ...]) -> None:
        sequence, body, previous, entry_hash = row
        check(type(sequence) is int and sequence == self._sequence + 1, "integrity_error")
        check(type(body) is str, "integrity_error")
        if not isinstance(body, str):
            raise StoreError("integrity_error")
        check(
            previous == self._tail
            and entry_hash == self._entry_hash(self._sequence + 1, body, self._tail),
            "integrity_error",
        )
        entry = from_data(strict_json(body, max_bytes=MAX_ENTRY_BYTES), LearningEntry)
        check(canonical(entry) == body, "integrity_error")
        try:
            self._validate(entry)
        except StoreError:
            raise StoreError("integrity_error") from None
        self._apply(entry)
        self._sequence += 1
        self._bytes += len(body.encode("utf-8"))
        self._tail = str(entry_hash)

    def _ready(self) -> sqlite3.Connection:
        self._owner.check()
        if self._poisoned or self._connection is None:
            raise StoreError("store_poisoned")
        try:
            changed = (
                self._connection.execute("PRAGMA data_version").fetchone()[0] != self._data_version
            )
        except sqlite3.DatabaseError:
            self._poisoned = True
            raise StoreError("integrity_error") from None
        if changed:
            self._poisoned = True
            raise StoreError("integrity_error")
        return self._connection

    def _append(self, entry: LearningEntry) -> None:
        connection = self._ready()
        body = canonical(entry)
        checked = from_data(strict_json(body, max_bytes=MAX_ENTRY_BYTES), LearningEntry)
        self._validate(checked)
        size = len(body.encode("utf-8"))
        check(
            self._sequence < self.limits.max_entries
            and self._bytes + size <= self.limits.max_journal_bytes,
            "capacity_exceeded",
        )
        self._paths()
        check(
            shutil.disk_usage(self.root).free >= self.limits.min_free_bytes + 2 * size + 65536,
            "capacity_exceeded",
        )
        sequence = self._sequence + 1
        entry_hash = self._entry_hash(sequence, body, self._tail)
        try:
            connection.execute("BEGIN IMMEDIATE")
            self._ready()
            check(
                connection.execute("SELECT COUNT(*),MAX(sequence) FROM journal").fetchone()
                == (self._sequence, self._sequence or None),
                "integrity_error",
            )
            connection.execute(
                "INSERT INTO journal VALUES(?,?,?,?)", (sequence, body, self._tail, entry_hash)
            )
            updated = connection.execute(
                "UPDATE metadata SET head_sequence=?,head_hash=? WHERE singleton=1 AND head_sequence=? AND head_hash=?",
                (sequence, entry_hash, self._sequence, self._tail),
            )
            check(updated.rowcount == 1, "integrity_error")
            self._fault("before_commit")
            connection.execute("COMMIT")
            self._fault("after_commit")
            self._apply(checked)
            self._sequence = sequence
            self._bytes += size
            self._tail = entry_hash
        except BaseException:
            self._poisoned = True
            raise

    def put(self, artifact: KnowledgeArtifact) -> KnowledgeArtifact:
        with self._lock:
            self._ready()
            checked = from_data(
                strict_json(canonical(artifact), max_bytes=MAX_ENTRY_BYTES), KnowledgeArtifact
            )
            old = self._artifacts.get(checked.artifact_id)
            if old is not None:
                check(old == checked, "identity_conflict")
                return old
            self._append(LearningEntry(kind="artifact", artifact=checked))
            return checked

    def artifact(self, artifact_id: str) -> KnowledgeArtifact:
        with self._lock:
            self._ready()
            check(artifact_id in self._artifacts, "missing_artifact")
            return self._artifacts[artifact_id]

    def find(self, kind: str, request_id: str) -> KnowledgeArtifact | None:
        with self._lock:
            self._ready()
            matches = [
                item
                for item in self._artifacts.values()
                if item.kind == kind and item.parents[:1] == (request_id,)
            ]
            check(len(matches) <= 1, "ambiguous_artifact")
            return matches[0] if matches else None

    def attempt(self, operation_id: UUID) -> GenerationAttempt | None:
        with self._lock:
            self._ready()
            return self._attempts.get(operation_id)

    def attempts(self) -> tuple[GenerationAttempt, ...]:
        with self._lock:
            self._ready()
            return tuple(self._attempts.values())

    def artifacts(self, kind: str | None = None) -> tuple[KnowledgeArtifact, ...]:
        """A bounded journal snapshot for accounting; callers cannot mutate stored facts."""
        with self._lock:
            self._ready()
            return tuple(
                item for item in self._artifacts.values() if kind is None or item.kind == kind
            )

    def artifacts_since(self, artifact_id: str) -> tuple[KnowledgeArtifact, ...]:
        """Artifacts first committed after a boundary, in durable insertion order.

        Re-putting an existing artifact never moves it across this boundary. Replay
        reconstructs the same order from the journal; no timestamp inference is used.
        """
        with self._lock:
            self._ready()
            check(artifact_id in self._artifacts, "missing_artifact")
            seen = False
            result = []
            for item in self._artifacts.values():
                if seen:
                    result.append(item)
                elif item.artifact_id == artifact_id:
                    seen = True
            return tuple(result)

    def reserve(self, operation_id: UUID, request_artifact_id: str) -> GenerationAttempt:
        with self._lock:
            self._ready()
            old = self._attempts.get(operation_id)
            if old is not None:
                check(old.request_artifact_id == request_artifact_id, "operation_conflict")
                return old
            attempt = GenerationAttempt(
                operation_id=operation_id, request_artifact_id=request_artifact_id
            )
            self._append(LearningEntry(kind="reserve", attempt=attempt))
            return attempt

    def finish(self, operation_id: UUID, outcome_artifact_id: str) -> GenerationAttempt:
        with self._lock:
            self._ready()
            check(operation_id in self._attempts, "missing_operation")
            old = self._attempts[operation_id]
            if old.outcome_artifact_id is not None:
                check(old.outcome_artifact_id == outcome_artifact_id, "operation_conflict")
                return old
            attempt = replace(old, outcome_artifact_id=outcome_artifact_id)
            self._append(LearningEntry(kind="finish", attempt=attempt))
            return attempt

    def execute(self, command: SkillCommand) -> SkillReceipt:
        with self._lock:
            self._ready()
            checked = from_data(strict_json(canonical(command)), SkillCommand)
            old = self._state.receipts.get(checked.operation_id)
            if old is not None:
                check(
                    self._state.fingerprints[checked.operation_id] == digest(checked),
                    "operation_conflict",
                )
                return old
            receipt = plan(self._state, checked, self.skill_id, self._artifacts)
            self._append(LearningEntry(kind="skill", command=checked, receipt=receipt))
            return receipt

    def revision(self, revision_id: UUID) -> SkillRevision:
        with self._lock:
            self._ready()
            check(revision_id in self._state.revisions, "missing_revision")
            return self._state.revisions[revision_id]

    def current(self, revision_id: UUID) -> PublicationTransition:
        with self._lock:
            self._ready()
            check(revision_id in self._state.current, "missing_revision")
            return self._state.current[revision_id]

    def published(self) -> SkillRevision | None:
        with self._lock:
            self._ready()
            heads = [
                self._state.revisions[rid]
                for rid, current in self._state.current.items()
                if current.state == PublicationState.PUBLISHED
            ]
            check(len(heads) <= 1, "integrity_error")
            return heads[0] if heads else None

    def history(self, revision_id: UUID) -> tuple[PublicationTransition, ...]:
        with self._lock:
            self._ready()
            check(revision_id in self._state.revisions, "missing_revision")
            return tuple(
                item for item in self._state.transitions.values() if item.revision_id == revision_id
            )

    def receipt(self, operation_id: UUID) -> SkillReceipt:
        with self._lock:
            self._ready()
            check(operation_id in self._state.receipts, "missing_operation")
            return self._state.receipts[operation_id]

    def bind(self, key: UUID, artifact_id: str) -> KnowledgeArtifact:
        with self._lock:
            self._ready()
            artifact = self.artifact(artifact_id)
            if key in self._bindings:
                check(self._bindings[key] == artifact_id, "binding_conflict")
            else:
                self._append(
                    LearningEntry(kind="binding", binding_key=key, binding_artifact_id=artifact_id)
                )
            return artifact

    @overload
    def binding(self) -> SkillBinding | None: ...

    @overload
    def binding(self, key: UUID) -> KnowledgeArtifact | None: ...

    def binding(self, key: UUID | None = None) -> SkillBinding | KnowledgeArtifact | None:
        with self._lock:
            self._ready()
            if key is not None:
                artifact_id = self._bindings.get(key)
                return self._artifacts[artifact_id] if artifact_id is not None else None
            revision = self.published()
            if revision is None:
                return None
            return SkillBinding(
                skill_id=self.skill_id,
                revision_id=revision.revision_id,
                transition_id=self._state.current[revision.revision_id].transition_id,
                revision_sha256=digest(revision),
            )

    def resolve_binding(self, binding: SkillBinding) -> SkillRevision:
        with self._lock:
            self._ready()
            checked = from_data(strict_json(canonical(binding)), SkillBinding)
            revision = self.revision(checked.revision_id)
            transition = self._state.transitions.get(checked.transition_id)
            check(
                checked.skill_id == self.skill_id
                and checked.revision_sha256 == digest(revision)
                and transition is not None
                and transition.revision_id == revision.revision_id
                and transition.state == PublicationState.PUBLISHED,
                "invalid_binding",
            )
            return revision

    def text(self, revision_id: UUID) -> str:
        with self._lock:
            self._ready()
            revision = self.revision(revision_id)
            return output_text(self.artifact(revision.output_artifact_id), ("merge", "refine"))

    def statistics(self) -> dict[str, int]:
        with self._lock:
            connection = self._ready()
            database_bytes = connection.execute("PRAGMA page_count").fetchone()[0] * 4096
            return {
                "entries": self._sequence,
                "journal_bytes": self._bytes,
                "artifacts": len(self._artifacts),
                "attempts": len(self._attempts),
                "bindings": len(self._bindings),
                "revisions": len(self._state.revisions),
                "transitions": len(self._state.transitions),
                "published": int(self.published() is not None),
                "database_bytes": database_bytes,
                "max_entries": self.limits.max_entries,
                "remaining_entries": self.limits.max_entries - self._sequence,
                "max_journal_bytes": self.limits.max_journal_bytes,
                "remaining_journal_bytes": self.limits.max_journal_bytes - self._bytes,
                "max_database_bytes": self.limits.max_database_bytes,
                "remaining_database_bytes": self.limits.max_database_bytes - database_bytes,
                "capacity_percent": max(
                    self._sequence * 100 // self.limits.max_entries,
                    self._bytes * 100 // self.limits.max_journal_bytes,
                    database_bytes * 100 // self.limits.max_database_bytes,
                ),
            }

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None
            self._owner.close()

    def __enter__(self) -> "LearningStore":
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
