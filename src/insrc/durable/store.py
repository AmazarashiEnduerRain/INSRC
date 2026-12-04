"""SQLite transactions and bounded event queries; external execution is never in a transaction."""

import json
import shutil
import sqlite3
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from insrc.domain.codec import ContractError, from_data, from_json, require, strict_json, to_json
from insrc.domain.contracts import ArtifactRef, RunContext, RunStarted, ToolCall
from insrc.domain.hashing import sha256_text
from insrc.domain.model_io import ModelPrepared, RunStartedKnowledge
from insrc.durable.artifacts import ArtifactFiles
from insrc.durable.contracts import (
    AppendCommand,
    AttemptCompleted,
    AttemptStarted,
    CallPolicy,
    DurableActionView,
    DurableEvent,
    EventCursor,
    EventPage,
    Receipt,
    ReconciliationRecorded,
    RunState,
    StoreIdentity,
    event_identity,
    fingerprint,
)
from insrc.durable.projection import advance, artifacts
from insrc.durable.storage_support import (
    StoreError,
    StoreLimits,
    StoreOwner,
    directory_bytes,
    safe_path,
    safe_root,
)

SCHEMA = (
    "CREATE TABLE store_meta (singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
    "store_id TEXT NOT NULL, generation TEXT NOT NULL, version INTEGER NOT NULL, checksum TEXT NOT NULL, limits TEXT NOT NULL)",
    "CREATE TABLE runs (run_id TEXT PRIMARY KEY, head INTEGER NOT NULL, state TEXT NOT NULL, "
    "state_hash TEXT NOT NULL, finished INTEGER NOT NULL, quarantined INTEGER NOT NULL DEFAULT 0)",
    "CREATE TABLE events (event_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id), "
    "seq INTEGER NOT NULL CHECK(seq>0), cause TEXT REFERENCES events(event_id), action_id TEXT, "
    "body TEXT NOT NULL, bytes INTEGER NOT NULL, sha256 TEXT NOT NULL, UNIQUE(run_id,seq))",
    "CREATE TABLE receipts (command_id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, body TEXT NOT NULL)",
    "CREATE TABLE artifacts (artifact_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id), "
    "sha256 TEXT NOT NULL, body TEXT NOT NULL)",
    "CREATE INDEX artifacts_hash ON artifacts(sha256)",
    "CREATE TABLE attempts (attempt_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id), "
    "call_id TEXT NOT NULL, start_event TEXT NOT NULL UNIQUE REFERENCES events(event_id))",
    "CREATE INDEX runs_recovery ON runs(finished,run_id)",
)
SCHEMA_HASH = sha256_text("\n".join(SCHEMA))
# Controlled API query connections are bounded within this single-coordinator process.
_READERS: weakref.WeakSet["RuntimeStore"] = weakref.WeakSet()
_READERS_LOCK = threading.Lock()


def _sha(text: str) -> str:
    return sha256_text(text)


def _refs(command: AppendCommand) -> tuple[ArtifactRef, ...]:
    refs: list[ArtifactRef] = []
    for fact in command.facts:
        payload = fact.payload
        if isinstance(payload, RunStarted):
            refs.extend(payload.context.input.images)
            if isinstance(payload, RunStartedKnowledge):
                refs.append(payload.reading)
        elif isinstance(payload, ModelPrepared):
            refs.extend(image.processed for image in payload.images)
        elif isinstance(payload, AttemptCompleted):
            refs.extend(payload.result.artifacts)
        elif isinstance(payload, ReconciliationRecorded) and payload.evidence.result is not None:
            refs.extend(payload.evidence.result.artifacts)
    return tuple(refs)


class RuntimeStore:
    def __init__(
        self,
        root: Path,
        limits: StoreLimits,
        *,
        read_only: bool = False,
        max_active_runs: int = 1,
        fault: Callable[[str], None] | None = None,
        _restoring: bool = False,
    ) -> None:
        require(
            type(max_active_runs) is int and 1 <= max_active_runs <= 8,
            "max_active_runs must be an integer between 1 and 8",
        )
        self.root, self.limits, self.read_only = root.absolute(), limits, read_only
        self.max_active_runs = max_active_runs
        self.fault = fault or (lambda _: None)
        self.owner: StoreOwner | None = None
        self._lock = threading.RLock()
        self._admission = threading.Lock()
        self._pending, self._pending_bytes = 0, 0
        self._entered: set[UUID] = set()
        self._active: set[UUID] = set()
        self._running: set[UUID] = set()
        self._queries: set[UUID] = set()
        self._closed = False
        self._poisoned = False
        # Only verification stamps are retained; materialized histories remain bounded per read.
        self._trusted_cache: OrderedDict[UUID, tuple[int, str]] = OrderedDict()
        safe_root(self.root)
        if (self.root / "restore.incomplete").exists() and not _restoring:
            raise StoreError("incomplete_restore")
        if read_only:
            with _READERS_LOCK:
                if sum(not s._closed and s.root == self.root for s in _READERS) >= 2:
                    raise StoreError("reader_limit")
                _READERS.add(self)
        if not read_only:
            self.owner = StoreOwner(self.root)
        try:
            self.db_path = safe_path(self.root, self.root / "runtime.sqlite")
            if not self.db_path.exists() and self.limits.max_store_bytes < 128 * 1024:
                raise StoreError("storage_limit")
            self.connection = self._connect()
            self._initialize()
            self.files = ArtifactFiles(self.root, limits, self.owner, self._lock)
        except Exception:
            self._closed = True
            if hasattr(self, "connection"):
                self.connection.close()
            if self.owner is not None:
                self.owner.close()
            raise

    def _connect(self) -> sqlite3.Connection:
        connection: sqlite3.Connection | None = None
        try:
            connection = sqlite3.connect(
                self.db_path.as_uri() + ("?mode=ro" if self.read_only else "?mode=rwc"),
                uri=True,
                isolation_level=None,
                timeout=0,
                check_same_thread=False,
            )
            connection.execute("PRAGMA foreign_keys=ON")
            tables = {
                r[0]
                for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if tables:
                if "store_meta" not in tables:
                    raise StoreError("unrecognized_store")
                row = connection.execute(
                    "SELECT version,checksum FROM store_meta WHERE singleton=1"
                ).fetchone()
                if row != (1, SCHEMA_HASH):
                    raise StoreError("migration_mismatch")
                if connection.execute("PRAGMA journal_mode").fetchone()[0] != "delete":
                    raise StoreError("unsupported_journal_mode")
            if not self.read_only:
                connection.execute("PRAGMA journal_mode=DELETE")
                connection.execute("PRAGMA synchronous=EXTRA")
                connection.execute("PRAGMA cache_size=-2048")
            if connection.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
                raise StoreError("sqlite_configuration")
            if not self.read_only and (
                connection.execute("PRAGMA journal_mode").fetchone()[0] != "delete"
                or connection.execute("PRAGMA synchronous").fetchone()[0] != 3
            ):
                raise StoreError("sqlite_configuration")
            return connection
        except Exception as exc:
            if connection is not None:
                connection.close()
            if isinstance(exc, sqlite3.Error):
                raise StoreError("store_unavailable") from None
            raise

    def _initialize(self) -> None:
        tables = {
            row[0]
            for row in self.connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if not tables and not self.read_only:
            if any(
                p.name not in {".owner.lock", "runtime.sqlite", "runtime.sqlite-journal"}
                for p in self.root.iterdir()
            ):
                raise StoreError("unrecognized_directory")
            self.connection.execute("BEGIN IMMEDIATE")
            try:
                for statement in SCHEMA:
                    self.connection.execute(statement)
                    self.fault("migration_statement")
                self.connection.execute(
                    "INSERT INTO store_meta VALUES(1,?,?,1,?,?)",
                    (
                        str(uuid4()),
                        str(uuid4()),
                        SCHEMA_HASH,
                        json.dumps(asdict(self.limits), sort_keys=True),
                    ),
                )
                self.fault("migration_before_commit")
                self.connection.execute("COMMIT")
            except BaseException:
                if self.connection.in_transaction:
                    self.connection.execute("ROLLBACK")
                raise
        try:
            row = self.connection.execute(
                "SELECT version,checksum FROM store_meta WHERE singleton=1"
            ).fetchone()
        except sqlite3.Error:
            raise StoreError("unrecognized_store") from None
        if row != (1, SCHEMA_HASH):
            raise StoreError("migration_mismatch")
        actual_schema = {
            row[0]
            for row in self.connection.execute(
                "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL"
            )
        }
        if actual_schema != set(SCHEMA):
            raise StoreError("migration_mismatch")
        recorded_limits = self.connection.execute(
            "SELECT limits FROM store_meta WHERE singleton=1"
        ).fetchone()[0]
        if recorded_limits != json.dumps(asdict(self.limits), sort_keys=True):
            raise StoreError("limits_mismatch")

    def _check(self, write: bool = False) -> None:
        if self._closed:
            raise StoreError("store_closed")
        if self._poisoned:
            self.connection.close()
            self.connection = self._connect()
            self._initialize()
            self._poisoned = False
        if write:
            if self.owner is None:
                raise StoreError("read_only")
            self.owner.check()

    @property
    def identity(self) -> StoreIdentity:
        with self._lock:
            self._check()
            try:
                row = self.connection.execute(
                    "SELECT store_id,generation FROM store_meta WHERE singleton=1"
                ).fetchone()
                return StoreIdentity(store_id=UUID(row[0]), generation=UUID(row[1]))
            except (sqlite3.Error, ValueError, TypeError):
                raise StoreError("store_integrity") from None

    def get_receipt(self, command_id: UUID) -> Receipt | None:
        with self._lock:
            self._check()
            try:
                row = self.connection.execute(
                    "SELECT body FROM receipts WHERE command_id=?", (str(command_id),)
                ).fetchone()
                return from_json(row[0], Receipt) if row else None
            except (sqlite3.Error, ContractError):
                raise StoreError("store_integrity") from None

    def _head(self, run_id: UUID) -> int:
        row = self.connection.execute(
            "SELECT head FROM runs WHERE run_id=?", (str(run_id),)
        ).fetchone()
        return int(row[0]) if row else 0

    def read_page(
        self,
        run_id: UUID,
        cursor: EventCursor | None = None,
        *,
        limit: int = 100,
        byte_limit: int | None = None,
    ) -> EventPage:
        size = byte_limit if byte_limit is not None else self.limits.max_page_bytes
        if type(limit) is not int or not 1 <= limit <= self.limits.max_page_events:
            raise StoreError("query_limit")
        if type(size) is not int or not 1 <= size <= self.limits.max_page_bytes:
            raise StoreError("query_limit")
        with self._lock:
            self._check()
            identity = self.identity
            if cursor is None:
                cursor = EventCursor(
                    target=identity, run_id=run_id, after_seq=0, through_seq=self._head(run_id)
                )
            if cursor.target != identity or cursor.run_id != run_id:
                raise StoreError("cursor_mismatch")
            events: list[DurableEvent] = []
            used, last = 0, cursor.after_seq
            query = self.connection.execute(
                "SELECT substr(body,1,?),bytes,sha256,seq FROM events WHERE run_id=? AND seq>? AND seq<=? "
                "ORDER BY seq LIMIT ?",
                (self.limits.max_event_bytes + 1, str(run_id), last, cursor.through_seq, limit),
            )
            try:
                for body, length, sha, seq in query:
                    if length > self.limits.max_event_bytes or len(body.encode()) != length:
                        raise StoreError("event_integrity")
                    if used + length > size:
                        if not events:
                            raise StoreError("page_too_small")
                        break
                    if _sha(body) != sha or seq != last + 1:
                        raise StoreError("event_integrity")
                    event = from_json(body, DurableEvent)
                    if event.seq != seq or event.run_id != run_id:
                        raise StoreError("event_integrity")
                    events.append(event)
                    last, used = seq, used + length
            except ContractError:
                raise StoreError("event_integrity") from None
            finally:
                query.close()
            if not events and last < cursor.through_seq:
                raise StoreError("event_gap")
            return EventPage(
                events=tuple(events),
                cursor=EventCursor(
                    target=identity, run_id=run_id, after_seq=last, through_seq=cursor.through_seq
                ),
                has_more=last < cursor.through_seq,
            )

    def iter_events(self, run_id: UUID, through_seq: int | None = None) -> Iterator[DurableEvent]:
        cursor = (
            EventCursor(target=self.identity, run_id=run_id, through_seq=through_seq, after_seq=0)
            if through_seq is not None
            else None
        )
        while True:
            page = self.read_page(run_id, cursor)
            yield from page.events
            if not page.has_more:
                return
            cursor = page.cursor

    def state(self, run_id: UUID, *, rebuild: bool = False, at_seq: int | None = None) -> RunState:
        with self._lock:
            self._check()
            row = self.connection.execute(
                "SELECT head,substr(state,1,?),state_hash FROM runs WHERE run_id=?",
                (self.limits.max_state_bytes + 1, str(run_id)),
            ).fetchone()
            if row is None:
                raise StoreError("run_not_found")
            if at_seq is not None and not 1 <= at_seq <= row[0]:
                raise StoreError("invalid_at_seq")
            stamp = (row[0], row[2])
            if (
                not rebuild
                and at_seq is None
                and stamp == self._trusted_cache.get(run_id)
                and _sha(row[1]) == row[2]
            ):
                try:
                    state = from_data(strict_json(row[1], self.limits.max_state_bytes), RunState)
                    if state.seq == row[0] and state.context.run_id == run_id:
                        self._trusted_cache.move_to_end(run_id)
                        return state
                except ContractError:
                    pass
            state_or_none: RunState | None = None
            for event in self.iter_events(run_id, at_seq if at_seq is not None else row[0]):
                state_or_none = advance(state_or_none, event)
                if len(to_json(state_or_none).encode()) > self.limits.max_state_bytes:
                    raise StoreError("state_limit")
            if state_or_none is None:
                raise StoreError("event_gap")
            if at_seq is None and _sha(to_json(state_or_none)) == row[2]:
                self._remember_verified(run_id, stamp)
            return state_or_none

    def _remember_verified(self, run_id: UUID, stamp: tuple[int, str]) -> None:
        self._trusted_cache[run_id] = stamp
        self._trusted_cache.move_to_end(run_id)
        while len(self._trusted_cache) > self.max_active_runs:
            self._trusted_cache.popitem(last=False)

    def artifact(self, artifact_id: UUID) -> ArtifactRef:
        with self._lock:
            self._check()
            row = self.connection.execute(
                "SELECT body FROM artifacts WHERE artifact_id=?", (str(artifact_id),)
            ).fetchone()
            if row is None:
                raise StoreError("artifact_not_registered")
            return from_json(row[0], ArtifactRef)

    def get_action(
        self, run_id: UUID, action_id: UUID, *, at_seq: int | None = None
    ) -> DurableActionView:
        state = self.state(run_id, at_seq=at_seq)
        for action in state.actions:
            if action.action_id == action_id:
                return action
        raise StoreError("action_not_found")

    def recovery_candidates(
        self, *, after: UUID | None = None, limit: int = 100
    ) -> tuple[UUID, ...]:
        if type(limit) is not int or not 1 <= limit <= self.limits.max_page_events:
            raise StoreError("query_limit")
        with self._lock:
            self._check()
            return tuple(
                UUID(row[0])
                for row in self.connection.execute(
                    "SELECT run_id FROM runs WHERE finished=0 AND quarantined=0 AND run_id>? "
                    "ORDER BY run_id LIMIT ?",
                    (str(after) if after else "", limit),
                )
            )

    def append(self, command: AppendCommand) -> Receipt:
        encoded_size = len(to_json(command).encode())
        if (
            encoded_size > self.limits.max_transaction_bytes
            or len(command.facts) > self.limits.max_transaction_events
        ):
            raise StoreError("append_limit")
        with self._admission:
            if (
                self._pending >= self.limits.max_pending_commands
                or self._pending_bytes + encoded_size > self.limits.max_pending_bytes
            ):
                raise StoreError("backpressure")
            self._pending += 1
            self._pending_bytes += encoded_size
        deadline = time.monotonic() + self.limits.write_timeout_seconds
        acquired = False
        try:
            acquired = self._lock.acquire(timeout=max(0, deadline - time.monotonic()))
            if not acquired:
                raise StoreError("store_busy")
            self._check(write=True)
            if command.target != self.identity:
                raise StoreError("generation_mismatch")
            # Receipt lookup precedes file checks and expected_seq: completed duplicates are reads.
            previous = self.get_receipt(command.command_id)
            if previous is not None:
                if previous.request_fingerprint != fingerprint(command):
                    raise StoreError("command_conflict")
                return previous
            references = _refs(command)
            for ref in references:
                self.files.verify(ref)
            # Reserve a full rollback journal plus growth, then bound SQLite page allocation.
            used, db_bytes = directory_bytes(self.root), self.db_path.stat().st_size
            reserve = db_bytes + encoded_size * 4
            if (
                used + reserve > self.limits.max_store_bytes
                or shutil.disk_usage(self.root).free < self.limits.min_free_bytes + reserve
            ):
                raise StoreError("storage_limit")
            page_size = self.connection.execute("PRAGMA page_size").fetchone()[0]
            page_cap = (self.limits.max_store_bytes - (used - db_bytes)) // (2 * page_size)
            self.connection.execute(f"PRAGMA max_page_count={max(1, page_cap)}")
            for attempt in range(3):
                try:
                    self.connection.execute("BEGIN IMMEDIATE")
                    break
                except sqlite3.OperationalError as exc:
                    if getattr(exc, "sqlite_errorcode", None) not in {
                        sqlite3.SQLITE_BUSY,
                        sqlite3.SQLITE_LOCKED,
                    }:
                        raise StoreError("store_unavailable") from None
                    remaining = deadline - time.monotonic()
                    if attempt == 2 or remaining <= 0:
                        raise StoreError("store_busy") from None
                    time.sleep(min(0.02 * (attempt + 1), remaining))
            return self._append_transaction(command, references)
        finally:
            if acquired:
                self._lock.release()
            with self._admission:
                self._pending -= 1
                self._pending_bytes -= encoded_size

    def _append_transaction(
        self, command: AppendCommand, references: tuple[ArtifactRef, ...]
    ) -> Receipt:
        committing = False
        try:
            # Recheck inside the write transaction, including after a competing connection.
            if command.target != self.identity:
                raise StoreError("generation_mismatch")
            old = self.get_receipt(command.command_id)
            if old is not None:
                if old.request_fingerprint != fingerprint(command):
                    raise StoreError("command_conflict")
                self.connection.execute("ROLLBACK")
                return old
            head = self._head(command.run_id)
            events: list[DurableEvent] = []
            state: RunState | None = None
            error = "stale_sequence" if command.expected_seq != head else None
            if error is None:
                try:
                    state = self.state(command.run_id) if head else None
                    for index, fact in enumerate(command.facts):
                        if isinstance(fact.payload, AttemptCompleted) and state is not None:
                            attempt = next(
                                (
                                    a
                                    for node in state.actions
                                    for call in node.calls
                                    for a in call.attempts
                                    if a.attempt_id == fact.payload.attempt_id
                                ),
                                None,
                            )
                            if (
                                self.owner is None
                                or attempt is None
                                or attempt.owner_id != self.owner.owner_id
                            ):
                                raise ContractError("Old owner cannot publish a completion")
                        if isinstance(fact.payload, AttemptStarted):
                            if self.owner is None or fact.payload.owner_id != self.owner.owner_id:
                                raise ContractError("Foreign execution owner")
                            if self.connection.execute(
                                "SELECT 1 FROM runs WHERE run_id=? AND quarantined=1",
                                (str(command.run_id),),
                            ).fetchone():
                                raise ContractError("Restored run requires reconciliation")
                            if self.connection.execute(
                                "SELECT 1 FROM attempts WHERE attempt_id=?",
                                (str(fact.payload.attempt_id),),
                            ).fetchone():
                                raise ContractError("Duplicate attempt identity")
                        event = DurableEvent(
                            event_id=event_identity(command.command_id, index),
                            run_id=command.run_id,
                            seq=head + index + 1,
                            occurred_at=datetime.now(UTC),
                            fact=fact,
                        )
                        state = advance(state, event)
                        if len(to_json(event).encode()) > self.limits.max_event_bytes:
                            raise ContractError("Event too large")
                        events.append(event)
                    if state is None:
                        raise ContractError("Empty append")
                    if (
                        state.actions
                        and state.actions[-1].decision is not None
                        and state.actions[-1].decision.final_answer is not None
                        and state.result is None
                    ):
                        raise ContractError("Final and finish must commit together")
                    if len(to_json(state).encode()) > self.limits.max_state_bytes:
                        raise ContractError("Projection/history budget exhausted")
                    if (
                        sum(len(to_json(e).encode()) for e in events)
                        > self.limits.max_transaction_bytes
                    ):
                        raise ContractError("Transaction too large")
                    for ref in references:
                        row = self.connection.execute(
                            "SELECT body FROM artifacts WHERE artifact_id=?",
                            (str(ref.artifact_id),),
                        ).fetchone()
                        if row is not None and row[0] != to_json(ref):
                            raise ContractError("Artifact identity conflict")
                except ContractError:
                    error = "invalid_transition"
            if error is None and state is not None:
                body = to_json(state)
                if head == 0:
                    self.connection.execute(
                        "INSERT INTO runs(run_id,head,state,state_hash,finished) VALUES(?,?,?,?,?)",
                        (
                            str(command.run_id),
                            state.seq,
                            body,
                            _sha(body),
                            int(state.result is not None),
                        ),
                    )
                else:
                    self.connection.execute(
                        "UPDATE runs SET head=?,state=?,state_hash=?,finished=? WHERE run_id=?",
                        (
                            state.seq,
                            body,
                            _sha(body),
                            int(state.result is not None),
                            str(command.run_id),
                        ),
                    )
                self.fault("head_written")
                for event in events:
                    event_body = to_json(event)
                    self.connection.execute(
                        "INSERT INTO events VALUES(?,?,?,?,?,?,?,?)",
                        (
                            str(event.event_id),
                            str(event.run_id),
                            event.seq,
                            str(event.fact.cause_id) if event.fact.cause_id else None,
                            str(event.fact.action_id) if event.fact.action_id else None,
                            event_body,
                            len(event_body.encode()),
                            _sha(event_body),
                        ),
                    )
                    if isinstance(event.fact.payload, AttemptStarted):
                        start = event.fact.payload
                        self.connection.execute(
                            "INSERT INTO attempts VALUES(?,?,?,?)",
                            (
                                str(start.attempt_id),
                                str(event.run_id),
                                str(start.call_id),
                                str(event.event_id),
                            ),
                        )
                    self.fault("event_written")
                for ref in references:
                    self.connection.execute(
                        "INSERT OR IGNORE INTO artifacts VALUES(?,?,?,?)",
                        (str(ref.artifact_id), str(ref.run_id), ref.sha256, to_json(ref)),
                    )
                    self.fault("artifact_registered")
            receipt = Receipt(
                target=command.target,
                command_id=command.command_id,
                request_fingerprint=fingerprint(command),
                run_id=command.run_id,
                accepted=error is None,
                observed_seq=head,
                event_ids=tuple(e.event_id for e in events) if error is None else (),
                error=error,
            )
            self.connection.execute(
                "INSERT INTO receipts VALUES(?,?,?)",
                (str(command.command_id), receipt.request_fingerprint, to_json(receipt)),
            )
            self.fault("receipt_written")
            self.fault("before_commit")
            committing = True
            self.connection.execute("COMMIT")
            if error is None and state is not None:
                self._remember_verified(state.context.run_id, (state.seq, _sha(to_json(state))))
                resolved = {
                    a.attempt_id
                    for action in state.actions
                    for call in action.calls
                    if call.result is not None
                    for a in call.attempts
                }
                self._entered.difference_update(resolved - self._active)
            self.fault("after_commit")
            return receipt
        except BaseException as exc:
            if committing:
                self._poisoned = True
                raise StoreError("commit_unknown") from exc
            if self.connection.in_transaction:
                self.connection.execute("ROLLBACK")
            if isinstance(exc, sqlite3.Error):
                raise StoreError("transaction_failed") from None
            raise

    def enter_execution(
        self, context: RunContext, tool_call: ToolCall, policy: CallPolicy, attempt_id: UUID
    ) -> None:
        with self._lock:
            self._check(write=True)
            state = self.state(context.run_id, rebuild=True)
            if state.result is not None or not state.actions or state.context != context:
                raise StoreError("execution_not_authorized")
            action = state.actions[-1]
            call = next((c for c in action.calls if c.call == tool_call), None)
            if (
                self.owner is None
                or call is None
                or call.policy != policy
                or call.result is not None
                or not call.attempts
                or call.attempts[-1].attempt_id != attempt_id
                or call.attempts[-1].owner_id != self.owner.owner_id
                or call.attempts[-1].unknown_event_id is not None
                or attempt_id in self._entered
            ):
                raise StoreError("execution_not_authorized")
            if self.is_quarantined(context.run_id):
                raise StoreError("restore_quarantined")
            if (
                len(call.attempts) > 1
                and policy.valid_until is not None
                and policy.valid_until <= datetime.now(UTC)
            ):
                raise StoreError("retry_key_expired")
            for ref in artifacts(state):
                if self.artifact(ref.artifact_id) != ref:
                    raise StoreError("artifact_integrity")
                self.files.verify(ref)
            self._entered.add(attempt_id)
            self._active.add(attempt_id)

    def verify_dependencies(self, run_id: UUID) -> None:
        with self._lock:
            self._check()
            for ref in artifacts(self.state(run_id)):
                if self.artifact(ref.artifact_id) != ref:
                    raise StoreError("artifact_integrity")
                self.files.verify(ref)

    def leave_execution(self, attempt_id: UUID) -> None:
        with self._lock:
            self._active.discard(attempt_id)

    def active(self, attempt_id: UUID) -> bool:
        with self._lock:
            return attempt_id in self._active

    def begin_query(self, call_id: UUID) -> None:
        with self._lock:
            self._check(write=True)
            if call_id in self._queries:
                raise StoreError("query_still_active")
            self._queries.add(call_id)

    def end_query(self, call_id: UUID) -> None:
        with self._lock:
            self._queries.discard(call_id)

    def query_active(self, call_id: UUID) -> bool:
        with self._lock:
            return call_id in self._queries

    def is_quarantined(self, run_id: UUID) -> bool:
        with self._lock:
            self._check()
            row = self.connection.execute(
                "SELECT quarantined FROM runs WHERE run_id=?", (str(run_id),)
            ).fetchone()
            return bool(row and row[0])

    @contextmanager
    def maintenance(self) -> Iterator[None]:
        with self._lock:
            self._check(write=True)
            if self._active or self._queries or self._running or self._pending:
                raise StoreError("maintenance_busy")
            yield

    @contextmanager
    def claim_run(self, run_id: UUID) -> Iterator[None]:
        with self._lock:
            self._check(write=True)
            if run_id in self._running or len(self._running) >= self.max_active_runs:
                raise StoreError("run_busy")
            self._running.add(run_id)
        try:
            yield
        finally:
            with self._lock:
                self._running.discard(run_id)

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                if self._active or self._queries or self._running:
                    raise StoreError("execution_still_active")
                self._closed = True
                self.connection.close()
                if self.owner is not None:
                    self.owner.close()

    def __enter__(self) -> "RuntimeStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
