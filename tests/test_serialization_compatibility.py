"""Refactoring must preserve persisted bytes, identities and parsing boundaries."""

import hashlib
from pathlib import Path
from uuid import UUID

import pytest

from insrc.adapters.http import json_bytes as http_json_bytes
from insrc.domain.codec import ContractError, compact_json, json_bytes, strict_json, to_json
from insrc.domain.hashing import sha256_bytes, sha256_text
from insrc.durable.contracts import StoreIdentity, fingerprint
from insrc.durable.store import SCHEMA, SCHEMA_HASH, _sha
from insrc.evaluation.contracts import digest as text_digest
from insrc.evaluation.export import _json_bytes as export_json_bytes
from insrc.files import write_once
from insrc.knowledge.contracts import canonical, digest
from insrc.learning.contracts import artifact_body, make_artifact
from insrc.learning.maintenance import _body as maintenance_body
from insrc.learning.maintenance_budget import _body as embedding_body
from insrc.learning.retrieval import _hash as retrieval_digest


def test_unicode_bytes_and_distinct_identity_recipes() -> None:
    value = {"z": "中文\n", "a": [True, None, 1.5]}
    encoded = '{"a":[true,null,1.5],"z":"中文\\n"}'
    assert compact_json(value) == canonical(value) == encoded
    for encoder in (json_bytes, http_json_bytes, export_json_bytes):
        assert encoder(value) == encoded.encode("utf-8")
    expected = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    assert digest(value) == expected
    for hasher in (sha256_text, text_digest, _sha, retrieval_digest):
        assert hasher(encoded) == expected
    assert sha256_bytes(encoded.encode("utf-8")) == expected
    # A textual JSON document and the JSON string that quotes it are different identities.
    assert digest(encoded) != text_digest(encoded)
    assert sha256_text("a\r\nb") != sha256_text("a\nb")


def test_spaced_contract_fingerprint_and_schema_hash_remain_unchanged() -> None:
    value = StoreIdentity(
        store_id=UUID("11111111-1111-4111-8111-111111111111"),
        generation=UUID("22222222-2222-4222-8222-222222222222"),
    )
    spaced = (
        '{"generation": "22222222-2222-4222-8222-222222222222", '
        '"schema_version": "insrc.runtime/v2", '
        '"store_id": "11111111-1111-4111-8111-111111111111", "type": "StoreIdentity"}'
    )
    assert to_json(value) == spaced
    assert fingerprint(value) == hashlib.sha256(spaced.encode("utf-8")).hexdigest()
    assert fingerprint(value) != digest(value)
    assert SCHEMA_HASH == hashlib.sha256("\n".join(SCHEMA).encode("utf-8")).hexdigest()


@pytest.mark.parametrize("value", [object(), float("nan"), "\ud800"])
def test_boundary_exceptions_are_not_silently_unified(value: object) -> None:
    with pytest.raises(ContractError, match="Invalid canonical JSON value"):
        canonical(value)
    with pytest.raises((TypeError, ValueError, UnicodeError)) as error:
        json_bytes(value)
    assert not isinstance(error.value, ContractError)


@pytest.mark.parametrize("text", ['{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}', '"\\ud800"'])
def test_strict_parser_still_rejects_duplicate_or_invalid_json(text: str) -> None:
    with pytest.raises(ContractError):
        strict_json(text)


def test_artifact_body_views_are_fresh_and_keep_the_stored_identity() -> None:
    artifact = make_artifact("compatibility-fixture", {"items": [{"value": "原文"}]})
    original = artifact.artifact_id
    body = artifact_body(artifact)
    body["items"][0]["value"] = "changed"
    for reader in (artifact_body, maintenance_body, embedding_body):
        assert reader(artifact) == {"items": [{"value": "原文"}]}
    assert artifact.artifact_id == original
    assert artifact.body_json == '{"items":[{"value":"原文"}]}'


def test_shared_immutable_publication_preserves_conflicting_file(tmp_path: Path) -> None:
    path = tmp_path / "input.bin"
    write_once(path, b"original\x00bytes")
    write_once(path, b"original\x00bytes")
    with pytest.raises(ContractError, match="Fixture changed"):
        write_once(path, b"different", conflict_message="Fixture changed")
    assert path.read_bytes() == b"original\x00bytes"
    assert list(tmp_path.glob(".insrc-*")) == []
