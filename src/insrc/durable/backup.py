"""Explicit maintenance snapshots and restore into a new, quarantined generation."""

import hashlib
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

from insrc.domain.codec import from_json, require, to_json
from insrc.domain.contracts import ArtifactRef
from insrc.durable.contracts import V2, StoreIdentity, event_identity
from insrc.durable.projection import artifacts
from insrc.durable.storage_support import (
    StoreError,
    StoreLimits,
    directory_bytes,
    safe_path,
    safe_root,
)
from insrc.durable.store import SCHEMA_HASH, RuntimeStore


@dataclass(frozen=True, kw_only=True)
class BackupFile(V2):
    name: str
    sha256: str
    byte_size: int

    def validate(self) -> None:
        require(
            len(self.sha256) == 64 and all(c in "0123456789abcdef" for c in self.sha256),
            "Invalid hash",
        )
        require(self.byte_size > 0, "Empty backup file")
        require(
            self.name == "runtime.sqlite" or self.name == f"blobs/{self.sha256[:2]}/{self.sha256}",
            "Invalid backup path",
        )


@dataclass(frozen=True, kw_only=True)
class BackupManifest(V2):
    target: StoreIdentity
    migration_checksum: str
    files: tuple[BackupFile, ...]
    complete: bool = True

    def validate(self) -> None:
        require(
            self.complete and self.migration_checksum == SCHEMA_HASH,
            "Incomplete/incompatible backup",
        )
        require(
            bool(self.files) and self.files[0].name == "runtime.sqlite", "Missing backup database"
        )
        require(len({f.name for f in self.files}) == len(self.files), "Duplicate backup file")


def digest(path: Path, limits: StoreLimits) -> tuple[str, int]:
    sha, total = hashlib.sha256(), 0
    with path.open("rb") as stream:
        while block := stream.read(limits.buffer_bytes):
            total += len(block)
            if total > limits.max_store_bytes:
                raise StoreError("backup_limit")
            sha.update(block)
    return sha.hexdigest(), total


def copy_file(source: Path, destination: Path, limits: StoreLimits) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with source.open("rb") as reader, destination.open("xb") as writer:
        while block := reader.read(limits.buffer_bytes):
            total += len(block)
            if total > limits.max_store_bytes:
                raise StoreError("backup_limit")
            writer.write(block)
        writer.flush()
        os.fsync(writer.fileno())


def audit(store: RuntimeStore) -> None:
    """Validate event folds, cached heads, receipts, indices and every registered artifact."""
    db = store.connection
    if (
        db.execute("PRAGMA integrity_check").fetchone() != ("ok",)
        or db.execute("PRAGMA foreign_key_check").fetchone()
    ):
        raise StoreError("store_integrity")
    artifact_count, attempt_count, receipt_events = 0, 0, 0
    for run_text, head, finished in db.execute(
        "SELECT run_id,head,finished FROM runs ORDER BY run_id"
    ):
        state = store.state(UUID(run_text), rebuild=True)
        if state.seq != head or finished != int(state.result is not None):
            raise StoreError("run_index_integrity")
        for ref in artifacts(state):
            artifact_count += 1
            if store.artifact(ref.artifact_id) != ref:
                raise StoreError("artifact_integrity")
        for action in state.actions:
            for call in action.calls:
                for attempt in call.attempts:
                    attempt_count += 1
                    if db.execute(
                        "SELECT run_id,call_id,start_event FROM attempts WHERE attempt_id=?",
                        (str(attempt.attempt_id),),
                    ).fetchone() != (run_text, str(call.call.call_id), str(attempt.start_event_id)):
                        raise StoreError("attempt_index_integrity")
    if artifact_count != db.execute("SELECT count(*) FROM artifacts").fetchone()[0]:
        raise StoreError("artifact_index_integrity")
    if attempt_count != db.execute("SELECT count(*) FROM attempts").fetchone()[0]:
        raise StoreError("attempt_index_integrity")
    for artifact_id, body in db.execute("SELECT artifact_id,body FROM artifacts"):
        ref = from_json(body, ArtifactRef)
        if str(ref.artifact_id) != artifact_id:
            raise StoreError("artifact_integrity")
        store.files.verify(ref)
    for command, fingerprint in db.execute("SELECT command_id,fingerprint FROM receipts"):
        receipt = store.get_receipt(UUID(command))
        if (
            receipt is None
            or str(receipt.command_id) != command
            or receipt.request_fingerprint != fingerprint
            or receipt.target.store_id != store.identity.store_id
        ):
            raise StoreError("receipt_integrity")
        for offset, event_id in enumerate(receipt.event_ids, 1):
            receipt_events += 1
            if event_id != event_identity(receipt.command_id, offset - 1):
                raise StoreError("receipt_integrity")
            if db.execute(
                "SELECT run_id,seq FROM events WHERE event_id=?", (str(event_id),)
            ).fetchone() != (str(receipt.run_id), receipt.observed_seq + offset):
                raise StoreError("receipt_integrity")

    if receipt_events != db.execute("SELECT count(*) FROM events").fetchone()[0]:
        raise StoreError("receipt_integrity")


def backup(store: RuntimeStore, destination: Path) -> BackupManifest:
    destination = destination.absolute()
    safe_root(destination)
    if destination.exists() or destination.is_relative_to(store.root):
        raise StoreError("backup_destination_exists_or_nested")
    with store.maintenance():
        audit(store)
        destination.mkdir(parents=True)
        db_path = destination / "runtime.sqlite"
        deadline = time.monotonic() + 30

        def progress(_status: int, _remaining: int, _total: int) -> None:
            if time.monotonic() > deadline:
                raise StoreError("backup_timeout")

        copied = sqlite3.connect(db_path)
        try:
            store.connection.backup(copied, pages=64, progress=progress, sleep=0.01)
        finally:
            copied.close()
        files: list[BackupFile] = []
        sha, size = digest(db_path, store.limits)
        files.append(BackupFile(name="runtime.sqlite", sha256=sha, byte_size=size))
        total = size
        for (sha,) in store.connection.execute(
            "SELECT DISTINCT sha256 FROM artifacts ORDER BY sha256"
        ):
            name = f"blobs/{sha[:2]}/{sha}"
            path = store.files.blob_path(sha)
            total += path.stat().st_size
            if total > store.limits.max_store_bytes:
                raise StoreError("backup_limit")
            copy_file(path, destination / name, store.limits)
            copied_sha, size = digest(destination / name, store.limits)
            if copied_sha != sha:
                raise StoreError("artifact_integrity")
            files.append(BackupFile(name=name, sha256=sha, byte_size=size))
            if len(files) > 4097:
                raise StoreError("backup_manifest_limit")
        manifest = BackupManifest(
            target=store.identity, migration_checksum=SCHEMA_HASH, files=tuple(files)
        )
        encoded = to_json(manifest).encode()
        if len(encoded) > 1024 * 1024:
            raise StoreError("backup_manifest_limit")
        partial = destination / "manifest.part"
        with partial.open("xb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(partial, destination / "manifest.json")
        return manifest


def restore(source: Path, destination: Path, limits: StoreLimits) -> StoreIdentity:
    source, destination = source.absolute(), destination.absolute()
    safe_root(source)
    safe_root(destination)
    if (
        destination.exists()
        or destination.is_relative_to(source)
        or source.is_relative_to(destination)
    ):
        raise StoreError("restore_destination_exists_or_nested")
    manifest_path = safe_path(source, source / "manifest.json")
    if not manifest_path.is_file() or manifest_path.stat().st_size > 1024 * 1024:
        raise StoreError("incomplete_backup")
    manifest = from_json(manifest_path.read_text(encoding="utf-8"), BackupManifest)
    if (
        len(manifest.files) > 4097
        or sum(f.byte_size for f in manifest.files) > limits.max_store_bytes
    ):
        raise StoreError("backup_limit")
    for file in manifest.files:
        path = safe_path(source, source / file.name)
        if not path.is_file() or digest(path, limits) != (file.sha256, file.byte_size):
            raise StoreError("backup_integrity")
    destination.mkdir(parents=True)
    marker = destination / "restore.incomplete"
    with marker.open("xb") as stream:
        stream.write(b"Restore is not published. Do not remove this marker to bypass validation.")
        stream.flush()
        os.fsync(stream.fileno())
    for file in manifest.files:
        copy_file(source / file.name, destination / file.name, limits)
        if digest(destination / file.name, limits) != (file.sha256, file.byte_size):
            raise StoreError("backup_integrity")
    with RuntimeStore(destination, limits, _restoring=True) as store:
        if store.identity != manifest.target:
            raise StoreError("backup_identity")
        audit(store)
        with store.maintenance():
            store.connection.execute("BEGIN IMMEDIATE")
            try:
                store.connection.execute("UPDATE store_meta SET generation=?", (str(uuid4()),))
                store.connection.execute("UPDATE runs SET quarantined=1")
                store.connection.execute("COMMIT")
            except BaseException:
                store.connection.execute("ROLLBACK")
                raise
            identity = store.identity
    if directory_bytes(destination) > limits.max_store_bytes:
        raise StoreError("storage_limit")
    marker.unlink()
    return identity
