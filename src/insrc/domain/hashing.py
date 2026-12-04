"""SHA-256 primitives; callers choose the serialized identity they hash."""

import hashlib


def sha256_bytes(value: bytes) -> str:
    """Hash exact bytes, without canonicalization or newline normalization."""
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    """Hash exact UTF-8 text; this is distinct from hashing a JSON string value."""
    return sha256_bytes(value.encode("utf-8"))
