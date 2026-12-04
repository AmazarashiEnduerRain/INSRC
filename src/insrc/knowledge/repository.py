"""Bounded local knowledge journal with atomic, replay-checked publication receipts."""

import shutil
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from types import TracebackType
from uuid import UUID, uuid4

from insrc.domain.codec import ContractError, from_data, from_json, to_data
from insrc.durable.storage_support import StoreError, StoreOwner, safe_path
from insrc.knowledge.contracts import (
    ActiveCapacity,
    ExpectedTransition,
    ExperienceRevision,
    KnowledgeCommand,
    KnowledgeSnapshot,
    MutationReceipt,
    PublicationState,
    PublicationTransition,
    SnapshotEntry,
    canonical,
    digest,
    revision_digest,
    snapshot_digest,
)
from insrc.knowledge.lifecycle import Projection, check, plan

META_DDL = "CREATE TABLE metadata (singleton INTEGER PRIMARY KEY CHECK(singleton=1), version INTEGER NOT NULL, store_id TEXT NOT NULL, head_sequence INTEGER NOT NULL, head_hash TEXT NOT NULL)"
JOURNAL_DDL = "CREATE TABLE journal (sequence INTEGER PRIMARY KEY, command TEXT NOT NULL, receipt TEXT NOT NULL, previous_hash TEXT NOT NULL, entry_hash TEXT NOT NULL)"
SCHEMA = [("journal", JOURNAL_DDL), ("metadata", META_DDL)]


@dataclass(frozen=True, kw_only=True)
class KnowledgeLimits:
    """Engineering ceilings, not estimated production growth or maintenance thresholds."""

    max_transaction_bytes: int = 1024 * 1024
    max_journal_bytes: int = 32 * 1024 * 1024
    max_store_bytes: int = 128 * 1024 * 1024
    min_free_bytes: int = 16 * 1024 * 1024
    max_operations: int = 10000
    max_revisions: int = 10000
    max_snapshots: int = 1000

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            check(type(value) is int and value > 0, "invalid_limits")
        check(
            self.max_transaction_bytes <= 1024 * 1024
            and self.max_transaction_bytes <= self.max_journal_bytes <= 32 * 1024 * 1024
            and 16384 <= self.max_store_bytes <= 128 * 1024 * 1024
            and self.max_store_bytes % 4096 == 0
            and self.max_operations <= 10000
            and self.max_revisions <= 10000
            and self.max_snapshots <= 1000,
            "invalid_limits",
        )


class KnowledgeStore:
    """One process owns a store; its threads may race using explicit transition CAS.

    Database commits are the source of truth. Any uncertainty after BEGIN poisons the
    handle; reopen and retry the identical operation ID to resolve its durable outcome.
    """

    def __init__(
        self,
        root: Path,
        limits: KnowledgeLimits | None = None,
        *,
        fault_hook: Callable[[str], None] | None = None,
    ) -> None:
        self.limits = limits or KnowledgeLimits()
        self._lock = threading.RLock()
        self._owner = StoreOwner(root)
        self.root = self._owner.root
        self._connection: sqlite3.Connection | None = None
        self._fault = fault_hook or (lambda _: None)
        self._poisoned = False
        self._state = Projection()
        self._bytes = 0
        self._sequence = 0
        try:
            path = safe_path(self.root, self.root / "knowledge.sqlite")
            for suffix in ("-journal", "-wal", "-shm"):
                safe_path(self.root, self.root / ("knowledge.sqlite" + suffix))
            existed = path.exists()
            check(
                not existed or path.stat().st_size <= self.limits.max_store_bytes,
                "capacity_exceeded",
            )
            connection = sqlite3.connect(
                path, isolation_level=None, timeout=5, check_same_thread=False
            )
            self._connection = connection
            connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 2 * 1024 * 1024 + 4096)
            connection.execute("PRAGMA trusted_schema=OFF")
            connection.execute("PRAGMA cache_size=-2048")
            check(connection.execute("PRAGMA page_size").fetchone() == (4096,), "integrity_error")
            objects = connection.execute(
                "SELECT name,sql FROM sqlite_master WHERE name NOT GLOB 'sqlite_*' ORDER BY name"
            ).fetchall()
            if not objects:
                # An existing empty file is not silently reinitialized as a new identity.
                check(not existed, "integrity_error")
                check(
                    shutil.disk_usage(self.root).free >= self.limits.min_free_bytes + 16384,
                    "capacity_exceeded",
                )
                self._configure(connection)
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(META_DDL)
                connection.execute(JOURNAL_DDL)
                initial_id = str(uuid4())
                initial_hash = digest(
                    {"schema_version": "insrc.knowledge/v1", "store_id": initial_id}
                )
                connection.execute(
                    "INSERT INTO metadata VALUES(1,1,?,0,?)", (initial_id, initial_hash)
                )
                connection.execute("COMMIT")
                objects = SCHEMA
            check(objects == SCHEMA, "integrity_error")
            check(connection.execute("PRAGMA quick_check").fetchone() == ("ok",), "integrity_error")
            metadata = connection.execute(
                "SELECT singleton,version,store_id,head_sequence,head_hash FROM metadata"
            ).fetchall()
            check(len(metadata) == 1 and metadata[0][:2] == (1, 1), "integrity_error")
            self._configure(connection)
            self.store_id = UUID(metadata[0][2])
            check(self.store_id.int != 0, "integrity_error")
            self._tail = digest(
                {"schema_version": "insrc.knowledge/v1", "store_id": str(self.store_id)}
            )
            aggregate = connection.execute(
                "SELECT COUNT(*),COALESCE(SUM(length(CAST(command AS BLOB))+length(CAST(receipt AS BLOB))),0) FROM journal"
            ).fetchone()
            check(
                aggregate[0] <= self.limits.max_operations
                and aggregate[1] <= self.limits.max_journal_bytes,
                "capacity_exceeded",
            )
            for row in connection.execute(
                "SELECT sequence,command,receipt,previous_hash,entry_hash FROM journal ORDER BY sequence"
            ):
                self._replay(row)
            check(metadata[0][3:] == (self._sequence, self._tail), "integrity_error")
            self._data_version = connection.execute("PRAGMA data_version").fetchone()[0]
        except (sqlite3.DatabaseError, ContractError, ValueError, TypeError, KeyError):
            self.close()
            raise StoreError("integrity_error") from None
        except BaseException:
            self.close()
            raise

    def _configure(self, connection: sqlite3.Connection) -> None:
        check(
            connection.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",),
            "integrity_error",
        )
        connection.execute("PRAGMA synchronous=EXTRA")
        connection.execute(f"PRAGMA max_page_count={self.limits.max_store_bytes // 4096}")

    @staticmethod
    def _entry_hash(sequence: int, command: str, receipt: str, previous: str) -> str:
        return digest(
            {"sequence": sequence, "command": command, "receipt": receipt, "previous": previous}
        )

    def _capacity(self, command: KnowledgeCommand, receipt: MutationReceipt, size: int) -> None:
        check(
            size <= self.limits.max_transaction_bytes
            and self._bytes + size <= self.limits.max_journal_bytes
            and self._sequence + 1 <= self.limits.max_operations
            and len(self._state.revisions) + len(command.revisions) <= self.limits.max_revisions
            and len(self._state.snapshots)
            + int(
                receipt.snapshot is not None
                and receipt.snapshot.snapshot_id not in self._state.snapshots
            )
            <= self.limits.max_snapshots,
            "capacity_exceeded",
        )

    def _replay(self, row: tuple[object, ...]) -> None:
        sequence, raw_command, raw_receipt, previous, entry_hash = row
        check(type(sequence) is int and sequence == self._sequence + 1, "integrity_error")
        check(isinstance(raw_command, str) and isinstance(raw_receipt, str), "integrity_error")
        if not isinstance(raw_command, str) or not isinstance(raw_receipt, str):
            raise StoreError("integrity_error")
        check(
            previous == self._tail
            and entry_hash
            == self._entry_hash(self._sequence + 1, raw_command, raw_receipt, self._tail),
            "integrity_error",
        )
        command = from_json(raw_command, KnowledgeCommand)
        receipt = from_json(raw_receipt, MutationReceipt)
        check(
            canonical(command) == raw_command and canonical(receipt) == raw_receipt,
            "integrity_error",
        )
        check(command.operation_id not in self._state.receipts, "integrity_error")
        try:
            check(plan(self._state, command, self.store_id) == receipt, "integrity_error")
        except StoreError:
            raise StoreError("integrity_error") from None
        size = len(raw_command.encode()) + len(raw_receipt.encode())
        self._capacity(command, receipt, size)
        self._state.apply(command, receipt, digest(command))
        self._bytes += size
        self._sequence += 1
        self._tail = str(entry_hash)

    def _ready(self) -> sqlite3.Connection:
        self._owner.check()
        if self._poisoned or self._connection is None:
            raise StoreError("store_poisoned")
        if self._connection.execute("PRAGMA data_version").fetchone()[0] != self._data_version:
            self._poisoned = True
            raise StoreError("integrity_error")
        return self._connection

    def _active_capacity(self, receipt: MutationReceipt, capacity: ActiveCapacity | None) -> None:
        if capacity is None:
            return
        changes = {transition.revision_id: transition.state for transition in receipt.transitions}
        before_count = after_count = before_bytes = after_bytes = 0
        for rid, revision in self._state.revisions.items():
            old = self._state.current[rid].state
            size = len(revision.text.encode("utf-8"))
            if old == PublicationState.PUBLISHED:
                before_count += 1
                before_bytes += size
            if changes.get(rid, old) == PublicationState.PUBLISHED:
                after_count += 1
                after_bytes += size
        for before, after, limit in (
            (before_count, after_count, capacity.max_entries),
            (before_bytes, after_bytes, capacity.max_text_bytes),
        ):
            check(limit is None or after <= max(before, limit), "active_capacity_exceeded")

    def _guards(self, guards: tuple[ExpectedTransition, ...]) -> None:
        for guard in guards:
            check(guard.revision_id in self._state.current, "missing_revision")
            check(
                self._state.current[guard.revision_id].transition_id == guard.transition_id,
                "cas_conflict",
            )

    def execute(
        self,
        command: KnowledgeCommand,
        *,
        capacity: ActiveCapacity | None = None,
        guards: tuple[ExpectedTransition, ...] = (),
    ) -> MutationReceipt:
        with self._lock:
            connection = self._ready()
            # Revalidate even direct Python inputs; never trust a deserialized subclass.
            raw_command = canonical(command)
            checked = from_json(raw_command, KnowledgeCommand)
            fingerprint = digest(checked)
            if checked.operation_id in self._state.receipts:
                check(
                    self._state.fingerprints[checked.operation_id] == fingerprint,
                    "operation_conflict",
                )
                return self._state.receipts[checked.operation_id]
            capacity = (
                from_data(to_data(capacity), ActiveCapacity) if capacity is not None else None
            )
            check(type(guards) is tuple and len(guards) <= 129, "invalid_operation")
            guards = tuple(from_data(to_data(guard), ExpectedTransition) for guard in guards)
            self._guards(guards)
            receipt = plan(self._state, checked, self.store_id)
            # Expected capacity rejection is read-only and does not poison the owner.
            self._active_capacity(receipt, capacity)
            raw_receipt = canonical(receipt)
            size = len(raw_command.encode()) + len(raw_receipt.encode())
            self._capacity(checked, receipt, size)
            safe_path(self.root, self.root / "knowledge.sqlite")
            for suffix in ("-journal", "-wal", "-shm"):
                safe_path(self.root, self.root / ("knowledge.sqlite" + suffix))
            check(
                shutil.disk_usage(self.root).free >= self.limits.min_free_bytes + 2 * size + 65536,
                "capacity_exceeded",
            )
            sequence = self._sequence + 1
            entry_hash = self._entry_hash(sequence, raw_command, raw_receipt, self._tail)
            try:
                connection.execute("BEGIN IMMEDIATE")
                self._ready()
                # Detect out-of-band append/delete while this owner is active.
                check(
                    connection.execute("SELECT COUNT(*),MAX(sequence) FROM journal").fetchone()
                    == (self._sequence, self._sequence or None),
                    "integrity_error",
                )
                # Recheck within the transaction as well as under the owner lock.
                self._active_capacity(receipt, capacity)
                self._guards(guards)
                connection.execute(
                    "INSERT INTO journal VALUES(?,?,?,?,?)",
                    (sequence, raw_command, raw_receipt, self._tail, entry_hash),
                )
                updated = connection.execute(
                    "UPDATE metadata SET head_sequence=?,head_hash=? WHERE singleton=1 AND head_sequence=? AND head_hash=?",
                    (sequence, entry_hash, self._sequence, self._tail),
                )
                check(updated.rowcount == 1, "integrity_error")
                self._fault("before_commit")
                connection.execute("COMMIT")
                self._fault("after_commit")
                self._state.apply(checked, receipt, fingerprint)
                self._sequence = sequence
                self._bytes += size
                self._tail = entry_hash
            except BaseException:
                self._poisoned = True
                # A COMMIT can have succeeded despite an exception. Resolve only by reopen.
                raise
            return receipt

    def revision(self, revision_id: UUID) -> ExperienceRevision:
        with self._lock:
            self._ready()
            check(revision_id in self._state.revisions, "missing_revision")
            return self._state.revisions[revision_id]

    def current(self, revision_id: UUID) -> PublicationTransition:
        with self._lock:
            self._ready()
            check(revision_id in self._state.current, "missing_revision")
            return self._state.current[revision_id]

    def published(self) -> tuple[ExperienceRevision, ...]:
        with self._lock:
            self._ready()
            return tuple(
                revision
                for rid, revision in sorted(
                    self._state.revisions.items(), key=lambda item: str(item[0])
                )
                if self._state.current[rid].state == PublicationState.PUBLISHED
            )

    def snapshot(self, snapshot_id: str) -> KnowledgeSnapshot:
        with self._lock:
            self._ready()
            check(snapshot_id in self._state.snapshots, "missing_snapshot")
            return self._state.snapshots[snapshot_id]

    def capture(self) -> KnowledgeSnapshot:
        """Read an atomic eligible view; a consumer must persist this manifest itself.

        Unlike FREEZE this does not append a knowledge operation. The read pipeline
        saves it with its run inputs, without writing global knowledge during inference.
        """
        with self._lock:
            self._ready()
            entries = tuple(
                SnapshotEntry(
                    experience_id=item.experience_id,
                    revision_id=item.revision_id,
                    transition_id=self._state.current[item.revision_id].transition_id,
                    revision_sha256=revision_digest(item),
                )
                for item in self.published()
            )
            return KnowledgeSnapshot(
                store_id=self.store_id,
                snapshot_id=snapshot_digest(self.store_id, entries),
                entries=entries,
            )

    def receipt(self, operation_id: UUID) -> MutationReceipt:
        with self._lock:
            self._ready()
            check(operation_id in self._state.receipts, "missing_operation")
            return self._state.receipts[operation_id]

    def history(self, revision_id: UUID) -> tuple[PublicationTransition, ...]:
        with self._lock:
            self._ready()
            check(revision_id in self._state.current, "missing_revision")
            return tuple(
                t for t in self._state.transitions.values() if t.revision_id == revision_id
            )

    def statistics(self) -> dict[str, int]:
        with self._lock:
            connection = self._ready()
            return {
                "operations": self._sequence,
                "revisions": len(self._state.revisions),
                "transitions": len(self._state.transitions),
                "snapshots": len(self._state.snapshots),
                "published": len(self.published()),
                "journal_bytes": self._bytes,
                "database_bytes": connection.execute("PRAGMA page_count").fetchone()[0] * 4096,
            }

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None
            self._owner.close()

    def __enter__(self) -> "KnowledgeStore":
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
