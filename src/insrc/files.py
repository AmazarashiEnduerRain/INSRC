"""Immutable publication of complete files in an already chosen directory."""

import os
import tempfile
from pathlib import Path

from insrc.domain.codec import require


def write_once(
    path: Path,
    data: bytes,
    *,
    conflict_message: str = "Immutable file changed",
    temporary_prefix: str = ".insrc-",
) -> None:
    """Publish flushed bytes atomically without replacing an existing file.

    Callers own path validation, input size limits and directory creation. This
    helper does not replace the stronger checks in persistent stores or exports.
    An existing file must contain exactly the same bytes for replay to succeed.
    """
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=temporary_prefix, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            require(path.read_bytes() == data, conflict_message)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
