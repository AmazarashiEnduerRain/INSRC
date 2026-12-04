"""One bounded job snapshot, committed atomically under an exclusive local owner.

Runtime facts remain in the unchanged RuntimeStore. Snapshot result references must
be checked against that store before scheduling or exporting; this is not a second
source of truth for execution.
"""

import shutil
import sqlite3
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import TracebackType

from insrc.domain.codec import ContractError, from_data, require, strict_json, to_json
from insrc.durable.contracts import StoreIdentity
from insrc.durable.storage_support import StoreError, StoreOwner, safe_path
from insrc.evaluation.contracts import (
    MAX_DOCUMENT,
    JobManifest,
    JobState,
    RolloutRecord,
    digest,
    read_manifest,
    validate_state,
)

DDL = "CREATE TABLE job (singleton INTEGER PRIMARY KEY CHECK(singleton=1), version INTEGER NOT NULL, manifest TEXT NOT NULL, manifest_hash TEXT NOT NULL, snapshot TEXT NOT NULL, snapshot_hash TEXT NOT NULL)"


class JobStore:
    def __init__(
        self,
        root: Path,
        target: StoreIdentity,
        manifest: JobManifest | None = None,
        *,
        fault: Callable[[str], None] | None = None,
    ) -> None:
        self.owner = StoreOwner(root)
        self.root, self.fault = self.owner.root, fault or (lambda _: None)
        self.poisoned = False
        self.running = False
        self.connection: sqlite3.Connection | None = None
        try:
            path = safe_path(self.root, self.root / "job.sqlite")
            safe_path(self.root, self.root / "job.sqlite-journal")
            existed = path.exists()
            require(
                not existed or path.stat().st_size <= 256 * 1024 * 1024, "Job database byte limit"
            )
            require(existed or manifest is not None, "Job manifest required")
            self.connection = sqlite3.connect(path, isolation_level=None, timeout=5)
            self.connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 2 * MAX_DOCUMENT)
            self.connection.execute("PRAGMA journal_mode=DELETE")
            self.connection.execute("PRAGMA synchronous=EXTRA")
            self.connection.execute("PRAGMA trusted_schema=OFF")
            self.connection.execute("PRAGMA cache_size=-2048")
            self.connection.execute("PRAGMA max_page_count=65536")
            require(
                self.connection.execute("PRAGMA page_size").fetchone() == (4096,),
                "Unsupported job page size",
            )
            objects = self.connection.execute(
                "SELECT name,sql FROM sqlite_master WHERE name NOT GLOB 'sqlite_*'"
            ).fetchall()
            if not objects:
                if manifest is None:
                    raise ContractError("Incomplete job initialization")
                state = JobState(
                    job_id=manifest.job_id,
                    target=target,
                    revision=0,
                    records=tuple(
                        RolloutRecord(sample_index=i, rollout_index=r, run_id=manifest.run_id(i, r))
                        for i in range(len(manifest.spec.samples))
                        for r in range(manifest.spec.rollouts)
                    ),
                )
                m, s = to_json(manifest), to_json(state)
                self.connection.execute("BEGIN IMMEDIATE")
                self.connection.execute(DDL)
                self.connection.execute(
                    "INSERT INTO job VALUES(1,1,?,?,?,?)", (m, digest(m), s, digest(s))
                )
                self.connection.execute("COMMIT")
            objects = self.connection.execute(
                "SELECT name,sql FROM sqlite_master WHERE name NOT GLOB 'sqlite_*'"
            ).fetchall()
            require(objects == [("job", DDL)], "Unsupported job database schema")
            require(
                self.connection.execute("PRAGMA quick_check").fetchone() == ("ok",),
                "Job database integrity",
            )
            rows = self.connection.execute(
                "SELECT version,manifest,manifest_hash,snapshot,snapshot_hash FROM job"
            ).fetchall()
            require(len(rows) == 1, "Invalid job row count")
            version, m, mh, s, sh = rows[0]
            require(
                version == 1 and type(m) is str and type(s) is str,
                "Unsupported job database version",
            )
            require(digest(m) == mh and digest(s) == sh, "Job checksum mismatch")
            self.manifest = read_manifest(strict_json(m, MAX_DOCUMENT))
            self.state = from_data(strict_json(s, MAX_DOCUMENT), JobState)
            validate_state(self.manifest, self.state)
            require(
                manifest is None or self.manifest == manifest, "Job configuration/input changed"
            )
            require(self.state.target == target, "Runtime identity/generation changed")
        except BaseException:
            self.close()
            raise

    def _save(self, state: JobState) -> None:
        self.owner.check()
        if self.poisoned or self.connection is None:
            raise StoreError("job_reopen_required")
        validate_state(self.manifest, state)
        document = to_json(state)
        require(len(document.encode()) <= MAX_DOCUMENT, "Job snapshot byte limit")
        if shutil.disk_usage(self.root).free < 3 * MAX_DOCUMENT:
            raise StoreError("job_disk_budget")
        try:
            self.connection.execute("BEGIN IMMEDIATE")
            self.connection.execute(
                "UPDATE job SET snapshot=?,snapshot_hash=? WHERE singleton=1",
                (document, digest(document)),
            )
            self.fault("before_job_commit")
            self.connection.execute("COMMIT")
            self.fault("after_job_commit")
        except BaseException:
            self.poisoned = True
            raise
        self.state = state

    def update(self, index: int, record: RolloutRecord, *, cancel: bool = False) -> None:
        require(type(cancel) is bool, "Invalid cancellation state")
        old = self.state.records[index]
        require(
            (old.run_id, old.sample_index, old.rollout_index)
            == (record.run_id, record.sample_index, record.rollout_index),
            "Item identity changed",
        )
        require(old.result is None or old.result == record.result, "Canonical result is immutable")
        require(
            old.judge_error is None or old.judge_error == record.judge_error,
            "Judge input failure is immutable",
        )
        require(old.status == "pending" or record.status != "pending", "Cannot reset work")
        require(len(record.attempts) >= len(old.attempts), "Cannot erase judge attempts")
        for previous, current in zip(old.attempts, record.attempts, strict=False):
            require(
                previous == current
                or (
                    previous.outcome is None
                    and replace(current, outcome=None) == previous
                    and current.outcome is not None
                ),
                "Cannot overwrite judgment",
            )
        if old == record and (not cancel or self.state.cancelled):
            return
        records = list(self.state.records)
        records[index] = record
        self._save(
            replace(
                self.state,
                revision=self.state.revision + 1,
                records=tuple(records),
                cancelled=self.state.cancelled or cancel,
            )
        )

    def cancel(self, value: bool = True) -> None:
        require(type(value) is bool, "Invalid cancellation state")
        if self.state.cancelled != value:
            self._save(replace(self.state, revision=self.state.revision + 1, cancelled=value))

    def close(self) -> None:
        if self.running:
            raise StoreError("job_active")
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        self.owner.close()

    def __enter__(self) -> "JobStore":
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
