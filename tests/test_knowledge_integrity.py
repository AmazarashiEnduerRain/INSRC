"""Independent corruption, replay-authority, owner and resource boundary checks."""

import json
import sqlite3
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest

from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import MutationKind, canonical, digest
from insrc.knowledge.repository import KnowledgeLimits, KnowledgeStore
from tests.test_knowledge_lifecycle import command, create, publish, revision


def populated(root: Path) -> None:
    with KnowledgeStore(root) as store:
        item = revision("integrity")
        create(store, item)
        publish(store, item)
        store.execute(command(MutationKind.FREEZE))


def rehash(connection: sqlite3.Connection) -> None:
    """Allow valid checksums through so semantic replay must reject forged receipts."""
    store_id = connection.execute("SELECT store_id FROM metadata").fetchone()[0]
    previous = digest({"schema_version": "insrc.knowledge/v1", "store_id": store_id})
    sequence = 0
    for sequence, raw_command, raw_receipt in connection.execute(
        "SELECT sequence,command,receipt FROM journal ORDER BY sequence"
    ).fetchall():
        entry_hash = digest(
            {
                "sequence": sequence,
                "command": raw_command,
                "receipt": raw_receipt,
                "previous": previous,
            }
        )
        connection.execute(
            "UPDATE journal SET previous_hash=?,entry_hash=? WHERE sequence=?",
            (previous, entry_hash, sequence),
        )
        previous = entry_hash
    fields = {row[1] for row in connection.execute("PRAGMA table_info(metadata)")}
    if {"head_sequence", "head_hash"} <= fields:
        connection.execute("UPDATE metadata SET head_sequence=?,head_hash=?", (sequence, previous))


def mutate_json(
    connection: sqlite3.Connection,
    column: str,
    sequence: int,
    mutation: Callable[[dict[str, object]], None],
) -> None:
    select, update = {
        "command": (
            "SELECT command FROM journal WHERE sequence=?",
            "UPDATE journal SET command=? WHERE sequence=?",
        ),
        "receipt": (
            "SELECT receipt FROM journal WHERE sequence=?",
            "UPDATE journal SET receipt=? WHERE sequence=?",
        ),
    }[column]
    document = json.loads(connection.execute(select, (sequence,)).fetchone()[0])
    mutation(document)
    connection.execute(update, (canonical(document), sequence))


@pytest.mark.parametrize(
    "damage",
    [
        "body_hash",
        "previous_hash",
        "sequence_gap",
        "delete_tail",
        "delete_all",
        "metadata_version",
        "metadata_identity",
        "unknown_table",
        "unknown_command_version",
        "unknown_receipt_field",
        "receipt_not_generated_by_command",
        "duplicate_operation",
        "snapshot_not_generated_by_history",
    ],
)
def test_corrupt_journal_never_reopens_as_a_valid_or_empty_library(
    tmp_path: Path, damage: str
) -> None:
    populated(tmp_path)
    path = tmp_path / "knowledge.sqlite"
    with sqlite3.connect(path) as connection:
        if damage == "body_hash":
            connection.execute("UPDATE journal SET command=command || ' ' WHERE sequence=1")
        elif damage == "previous_hash":
            connection.execute("UPDATE journal SET previous_hash=? WHERE sequence=2", ("0" * 64,))
        elif damage == "sequence_gap":
            connection.execute("DELETE FROM journal WHERE sequence=2")
        elif damage == "delete_tail":
            connection.execute("DELETE FROM journal WHERE sequence=3")
        elif damage == "delete_all":
            connection.execute("DELETE FROM journal")
        elif damage == "metadata_version":
            connection.execute("UPDATE metadata SET version=999")
        elif damage == "metadata_identity":
            connection.execute("UPDATE metadata SET store_id=?", (str(uuid4()),))
        elif damage == "unknown_table":
            connection.execute("CREATE TABLE unrelated(value TEXT)")
        elif damage == "unknown_command_version":
            mutate_json(connection, "command", 1, lambda row: row.update(schema_version="unknown"))
            rehash(connection)
        elif damage == "unknown_receipt_field":
            mutate_json(connection, "receipt", 1, lambda row: row.update(unknown=True))
            rehash(connection)
        elif damage == "receipt_not_generated_by_command":
            row = json.loads(
                connection.execute("SELECT receipt FROM journal WHERE sequence=1").fetchone()[0]
            )
            row["transitions"][0]["state"] = "published"
            connection.execute("UPDATE journal SET receipt=? WHERE sequence=1", (canonical(row),))
            rehash(connection)
        elif damage == "duplicate_operation":
            connection.execute(
                "INSERT INTO journal SELECT 4,command,receipt,previous_hash,entry_hash FROM journal WHERE sequence=3"
            )
            rehash(connection)
        else:
            row = json.loads(
                connection.execute("SELECT receipt FROM journal WHERE sequence=3").fetchone()[0]
            )
            row["snapshot"]["entries"] = []
            row["snapshot"]["snapshot_id"] = digest(
                {"store_id": row["snapshot"]["store_id"], "entries": []}
            )
            connection.execute("UPDATE journal SET receipt=? WHERE sequence=3", (canonical(row),))
            rehash(connection)
    damaged = path.read_bytes()
    for _ in range(2):
        with pytest.raises(StoreError, match="^integrity_error$"):
            KnowledgeStore(tmp_path)
        assert path.read_bytes() == damaged


@pytest.mark.parametrize("contents", [b"", b"not a sqlite database"])
def test_existing_empty_or_invalid_file_is_not_reinitialized(
    tmp_path: Path, contents: bytes
) -> None:
    path = tmp_path / "knowledge.sqlite"
    path.write_bytes(contents)
    with pytest.raises(StoreError, match="^integrity_error$"):
        KnowledgeStore(tmp_path)
    assert path.read_bytes() == contents


@pytest.mark.parametrize("attempt_write", [False, True])
def test_active_owner_rejects_external_commit_and_requires_reopen(
    tmp_path: Path, attempt_write: bool
) -> None:
    with KnowledgeStore(tmp_path) as store:
        create(store, revision("external-commit"))
        with sqlite3.connect(tmp_path / "knowledge.sqlite") as connection:
            connection.execute("UPDATE journal SET command=command || ' ' WHERE sequence=1")
        with pytest.raises(StoreError, match="^integrity_error$"):
            if attempt_write:
                store.execute(command(MutationKind.FREEZE))
            else:
                store.statistics()
        with pytest.raises(StoreError, match="^store_poisoned$"):
            store.published()
    with pytest.raises(StoreError, match="^integrity_error$"):
        KnowledgeStore(tmp_path)


def test_unknown_wal_database_is_preserved_before_schema_rejection(tmp_path: Path) -> None:
    path = tmp_path / "knowledge.sqlite"
    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        connection.execute("CREATE TABLE foreign_data(value TEXT)")
        connection.execute("INSERT INTO foreign_data VALUES('retain')")
    original = path.read_bytes()
    with pytest.raises(StoreError, match="^integrity_error$"):
        KnowledgeStore(tmp_path)
    assert path.read_bytes() == original
    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert connection.execute("SELECT value FROM foreign_data").fetchall() == [("retain",)]


def test_owner_limit_and_unsafe_root_do_not_create_another_library(tmp_path: Path) -> None:
    root = tmp_path / "library"
    with KnowledgeStore(root) as first:
        with pytest.raises(StoreError, match="^owner_busy$"):
            KnowledgeStore(root)
        store_id = first.store_id
    with KnowledgeStore(root) as second:
        assert second.store_id == store_id
        assert second.statistics()["operations"] == 0
    with pytest.raises(StoreError, match="^unsafe_root$"):
        KnowledgeStore(tmp_path / ".." / "outside-library")
    assert not (tmp_path.parent / "outside-library").exists()


def test_operation_cap_still_allows_identical_receipt_retry(tmp_path: Path) -> None:
    limits = KnowledgeLimits(max_operations=1)
    item = revision("capacity-idempotence")
    request = command(MutationKind.CREATE, revisions=(item,))
    with KnowledgeStore(tmp_path, limits) as store:
        receipt = store.execute(request)
        before = store.statistics()
        assert store.execute(request) == receipt
        with pytest.raises(StoreError, match="^capacity_exceeded$"):
            store.execute(command(MutationKind.FREEZE))
        assert store.statistics() == before
        assert store.revision(item.revision_id) == item
    with KnowledgeStore(tmp_path, limits) as reopened:
        assert reopened.execute(request) == receipt


def test_failed_batch_capacity_preserves_all_existing_content(tmp_path: Path) -> None:
    first, second, third = (
        revision("limit-first"),
        revision("limit-second"),
        revision("limit-third"),
    )
    with KnowledgeStore(tmp_path, KnowledgeLimits(max_revisions=2)) as store:
        create(store, first)
        before = store.statistics()
        with pytest.raises(StoreError, match="^capacity_exceeded$"):
            create(store, second, third)
        assert store.statistics() == before
        assert store.revision(first.revision_id) == first
        for missing in (second, third):
            with pytest.raises(StoreError, match="^missing_revision$"):
                store.revision(missing.revision_id)
    with KnowledgeStore(tmp_path) as reopened:
        assert reopened.statistics()["revisions"] == 1


def test_reopen_under_smaller_limits_fails_without_resetting_library(tmp_path: Path) -> None:
    populated(tmp_path)
    path = tmp_path / "knowledge.sqlite"
    original = path.read_bytes()
    with pytest.raises(StoreError, match="^capacity_exceeded$"):
        KnowledgeStore(tmp_path, KnowledgeLimits(max_operations=1))
    assert path.read_bytes() == original
    with KnowledgeStore(tmp_path) as reopened:
        assert reopened.statistics()["operations"] == 3
        assert len(reopened.published()) == 1


def test_command_receipt_size_budget_rejects_before_writing(tmp_path: Path) -> None:
    limits = KnowledgeLimits(max_transaction_bytes=1024)
    item = revision("byte-budget", text="图" * 400)
    with KnowledgeStore(tmp_path, limits) as store:
        before = store.statistics()
        with pytest.raises(StoreError, match="^capacity_exceeded$"):
            create(store, item)
        assert store.statistics() == before


def test_missing_inherited_source_is_rejected_without_candidate_or_transition(
    tmp_path: Path,
) -> None:
    parent = revision("source-parent")
    child = replace(revision("source-child", parents=(parent,)), source_event_refs=())
    with KnowledgeStore(tmp_path) as store:
        create(store, parent)
        publish(store, parent)
        before = store.statistics()
        with pytest.raises(StoreError, match="^invalid_operation$"):
            create(store, child)
        assert store.statistics() == before
        assert store.published() == (parent,)
        with pytest.raises(StoreError, match="^missing_revision$"):
            store.revision(child.revision_id)
