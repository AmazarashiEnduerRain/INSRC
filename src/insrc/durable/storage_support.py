"""Local ownership, explicit resource limits and safe error categories."""

import math
import os
import sys
from dataclasses import dataclass, fields
from pathlib import Path
from typing import BinaryIO
from uuid import UUID, uuid4

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl


class StoreError(RuntimeError):
    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


@dataclass(frozen=True, kw_only=True)
class StoreLimits:
    max_artifact_bytes: int
    max_staging_bytes: int
    max_store_bytes: int
    min_free_bytes: int = 16 * 1024 * 1024
    max_event_bytes: int = 1024 * 1024
    max_transaction_bytes: int = 4 * 1024 * 1024
    max_transaction_events: int = 64
    max_page_events: int = 500
    max_page_bytes: int = 4 * 1024 * 1024
    max_state_bytes: int = 16 * 1024 * 1024
    max_pending_commands: int = 32
    max_pending_bytes: int = 8 * 1024 * 1024
    buffer_bytes: int = 64 * 1024
    write_timeout_seconds: float = 5.0

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            valid_type = (
                type(value) in (int, float)
                if field.name == "write_timeout_seconds"
                else type(value) is int
            )
            if not valid_type or not math.isfinite(value) or value <= 0:
                raise StoreError("invalid_limits")
        if self.max_page_bytes < self.max_event_bytes or self.buffer_bytes > 64 * 1024:
            raise StoreError("invalid_limits")

    @classmethod
    def fake(cls) -> "StoreLimits":
        return cls(
            max_artifact_bytes=8 * 1024 * 1024,
            max_staging_bytes=32 * 1024 * 1024,
            max_store_bytes=128 * 1024 * 1024,
        )


def safe_path(root: Path, path: Path) -> Path:
    if not path.is_absolute() or not path.is_relative_to(root) or ".." in path.parts:
        raise StoreError("unsafe_path")
    for item in (path, *path.parents):
        if item.exists() or item.is_symlink():
            stat = item.lstat()
            if item.is_symlink() or getattr(stat, "st_file_attributes", 0) & 0x400:
                raise StoreError("unsafe_path")
        if item == root:
            break
    return path


def safe_root(path: Path) -> None:
    # 目前仅支持本机受控磁盘持久化；Windows UNC/网络共享路径暂不考虑
    if path.drive.startswith("\\\\") or ".." in path.parts:
        raise StoreError("unsafe_root")
    for item in (path, *path.parents):
        if item.exists() or item.is_symlink():
            stat = item.lstat()
            if item.is_symlink() or getattr(stat, "st_file_attributes", 0) & 0x400:
                raise StoreError("unsafe_root")


def directory_bytes(root: Path) -> int:
    total = 0
    with os.scandir(root) as entries:
        for entry in entries:
            path = safe_path(root, Path(entry.path))
            total += (
                directory_bytes(path)
                if entry.is_dir(follow_symlinks=False)
                else entry.stat().st_size
            )
    return total


class StoreOwner:
    def __init__(self, root: Path) -> None:
        self.root = root.absolute()
        safe_root(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.owner_id: UUID = uuid4()
        self.closed = False
        path = safe_path(self.root, self.root / ".owner.lock")
        self.handle: BinaryIO = path.open("a+b")
        try:
            if path.stat().st_size == 0:
                self.handle.write(b"0")
                self.handle.flush()
            self.handle.seek(0)
            if sys.platform == "win32":
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.handle.close()
            raise StoreError("owner_busy") from None

    def check(self) -> None:
        if self.closed or self.handle.closed:
            raise StoreError("owner_closed")

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.handle.close()
