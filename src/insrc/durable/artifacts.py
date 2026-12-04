"""Content-addressed files; metadata is published by the event transaction."""

import hashlib
import os
import shutil
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Protocol
from uuid import UUID, uuid4

from insrc.domain.contracts import ArtifactRef
from insrc.durable.storage_support import (
    StoreError,
    StoreLimits,
    StoreOwner,
    directory_bytes,
    safe_path,
)


class WriteGate(Protocol):
    def acquire(self, blocking: bool = True) -> bool: ...
    def release(self) -> None: ...


class ArtifactFiles:
    def __init__(
        self,
        root: Path,
        limits: StoreLimits,
        owner: StoreOwner | None,
        write_gate: WriteGate | None = None,
    ) -> None:
        self.root, self.limits, self.owner = root, limits, owner
        self._writer: WriteGate = write_gate if write_gate is not None else threading.Lock()
        for name in ("blobs", "staging"):
            path = safe_path(root, root / name)
            if owner is not None:
                path.mkdir(exist_ok=True)

    def blob_path(self, sha256: str) -> Path:
        if len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
            raise StoreError("invalid_hash")
        return safe_path(self.root, self.root / "blobs" / sha256[:2] / sha256)

    def prepare(
        self,
        source: BinaryIO,
        *,
        run_id: UUID,
        action_id: UUID | None,
        media_type: str,
        width: int | None = None,
        height: int | None = None,
        artifact_id: UUID | None = None,
    ) -> ArtifactRef:
        if not self._writer.acquire(blocking=False):
            raise StoreError("artifact_writer_busy")
        try:
            return self._prepare(
                source,
                run_id=run_id,
                action_id=action_id,
                media_type=media_type,
                width=width,
                height=height,
                artifact_id=artifact_id,
            )
        finally:
            self._writer.release()

    def _prepare(
        self,
        source: BinaryIO,
        *,
        run_id: UUID,
        action_id: UUID | None,
        media_type: str,
        width: int | None,
        height: int | None,
        artifact_id: UUID | None,
    ) -> ArtifactRef:
        if self.owner is None:
            raise StoreError("read_only")
        self.owner.check()
        temporary = safe_path(self.root, self.root / "staging" / (uuid4().hex + ".part"))
        total, sha = 0, hashlib.sha256()
        staged = directory_bytes(self.root / "staging")
        used = directory_bytes(self.root)
        try:
            with temporary.open("xb") as stream:
                while True:
                    block = source.read(self.limits.buffer_bytes)
                    if not block:
                        break
                    if not isinstance(block, bytes) or len(block) > self.limits.buffer_bytes:
                        raise StoreError("invalid_stream")
                    total += len(block)
                    if (
                        total > self.limits.max_artifact_bytes
                        or staged + total > self.limits.max_staging_bytes
                        or used + total > self.limits.max_store_bytes
                        or shutil.disk_usage(self.root).free
                        < self.limits.min_free_bytes + len(block)
                    ):
                        raise StoreError("storage_limit")
                    stream.write(block)
                    sha.update(block)
                stream.flush()
                os.fsync(stream.fileno())
            ref = ArtifactRef(
                artifact_id=artifact_id or uuid4(),
                run_id=run_id,
                action_id=action_id,
                sha256=sha.hexdigest(),
                media_type=media_type,
                byte_size=total,
                width=width,
                height=height,
            )
            destination = self.blob_path(ref.sha256)
            destination.parent.mkdir(exist_ok=True)
            try:
                # Same-volume hard-link publication is atomic and cannot overwrite an existing blob.
                os.link(temporary, destination)
            except FileExistsError:
                self.verify(ref)
            temporary.unlink()  # Only the file created by this call; failed writes remain inspectable.
            return ref
        except OSError:
            raise StoreError("artifact_io") from None

    @contextmanager
    def open_verified(self, ref: ArtifactRef) -> Iterator[BinaryIO]:
        path = self.blob_path(ref.sha256)
        try:
            with path.open("rb") as stream:
                before = os.fstat(stream.fileno())
                if before.st_size != ref.byte_size:
                    raise StoreError("artifact_integrity")
                sha, total = hashlib.sha256(), 0
                while block := stream.read(self.limits.buffer_bytes):
                    sha.update(block)
                    total += len(block)
                if total != ref.byte_size or sha.hexdigest() != ref.sha256:
                    raise StoreError("artifact_integrity")
                stream.seek(0)
                yield stream
                after = os.fstat(stream.fileno())
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise StoreError("artifact_integrity")
        except OSError:
            raise StoreError("artifact_missing_or_io") from None

    def verify(self, ref: ArtifactRef) -> None:
        with self.open_verified(ref):
            pass

    def orphan_paths(self, registered_hashes: set[str]) -> Iterator[Path]:
        for path in (self.root / "staging").iterdir():
            yield safe_path(self.root, path)
        for folder in (self.root / "blobs").iterdir():
            safe_path(self.root, folder)
            if not folder.is_dir():
                raise StoreError("artifact_layout")
            for path in folder.iterdir():
                safe_path(self.root, path)
                if path.name not in registered_hashes:
                    yield path
