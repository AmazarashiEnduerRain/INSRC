"""Exact legacy text interchange and immutable historical-export regressions."""

import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4, uuid5

import pytest

from insrc.domain.codec import ContractError, from_data
from insrc.durable.storage_support import StoreError
from insrc.knowledge import legacy
from insrc.knowledge.contracts import (
    ExpectedTransition,
    ExperienceRevision,
    KnowledgeCommand,
    KnowledgeSnapshot,
    MutationKind,
    MutationReceipt,
    Producer,
    PublicationState,
    SnapshotEntry,
    canonical,
    revision_digest,
    snapshot_digest,
)
from insrc.knowledge.legacy import (
    EXPORT_SCHEMA,
    IMPORT_PRODUCER,
    MAX_IMPORT_BYTES,
    MAX_IMPORT_ITEMS,
    build_import_command,
    export_from_store,
    export_snapshot,
    restore_import_dict,
)
from insrc.knowledge.repository import KnowledgeStore

NOW = datetime(2026, 10, 24, tzinfo=UTC)


def imported(text: str, operation_id: UUID | None = None) -> KnowledgeCommand:
    return build_import_command(text, operation_id or uuid4(), NOW, "local/import", "fixture")


def raw_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def snapshot_for(revisions: tuple[ExperienceRevision, ...]) -> KnowledgeSnapshot:
    store_id = uuid4()
    entries = tuple(
        SnapshotEntry(
            experience_id=revision.experience_id,
            revision_id=revision.revision_id,
            transition_id=uuid5(revision.revision_id, "publication-test"),
            revision_sha256=revision_digest(revision),
        )
        for revision in revisions
    )
    return KnowledgeSnapshot(
        store_id=store_id, snapshot_id=snapshot_digest(store_id, entries), entries=entries
    )


def decide(
    store: KnowledgeStore, kind: MutationKind, revision_id: UUID | None = None
) -> MutationReceipt:
    expected = (
        (
            ExpectedTransition(
                revision_id=revision_id,
                transition_id=store.current(revision_id).transition_id,
            ),
        )
        if revision_id is not None
        else ()
    )
    return store.execute(
        KnowledgeCommand(
            operation_id=uuid4(),
            kind=kind,
            created_at=NOW,
            decision_ref="local/review",
            reason="explicit fixture decision",
            expected=expected,
        )
    )


@pytest.mark.parametrize("wrapped", [False, True])
def test_import_preserves_exact_keys_text_and_provenance(wrapped: bool) -> None:
    values = {
        "E27": "  中文\t\r\ntext\u00a0 ",
        "": "",
        "é": "\x00\n",
        "e\u0301": "emoji 🐈",
        "experiences": "a legal bare key",
    }
    text = " \n" + json.dumps({"experiences": values} if wrapped else values, ensure_ascii=False)
    command = imported(text)
    assert command.kind == MutationKind.CREATE
    assert command.expected == ()
    assert command.import_document_sha256 == raw_digest(text)
    assert restore_import_dict(command.revisions, document_sha256=raw_digest(text)) == values
    for revision, (key, value) in zip(command.revisions, values.items(), strict=True):
        assert revision.text == value
        assert revision.experience_id == uuid5(command.operation_id, key)
        assert revision.revision_id == uuid5(revision.experience_id, "revision/v1")
        assert revision.parent_revision_ids == revision.source_event_refs == ()
        assert revision.import_sources[0].key == key
        assert revision.import_sources[0].document_sha256 == raw_digest(text)
        assert revision.producer == IMPORT_PRODUCER


@pytest.mark.parametrize(
    "text",
    [
        "null",
        "[]",
        '"text"',
        "{",
        '{"E0": 1}',
        '{"E0": true}',
        '{"E0": null}',
        '{"E0": []}',
        '{"E0": {"text":"body"}}',
        '{"experiences": []}',
        '{"experiences": {}, "metadata": "not supported"}',
        '{"library": {"E0":"text"}}',
        '{"experiences": {"E0": "x", "E0": "y"}}',
        '{"E0":"x","\\u00450":"y"}',
        '{"experiences": {}, "experiences": {}}',
        '{"E0": NaN}',
        '{"E0": "\\ud800"}',
        '{"\\ud800": "x"}',
        "\ufeff{}",
    ],
)
def test_invalid_import_is_rejected_without_fallback(text: str) -> None:
    with pytest.raises(ContractError):
        imported(text)


def test_import_counts_utf8_bytes_and_accepts_exact_file_boundary() -> None:
    text = '{"E0":"中文"}'
    exact = text + " " * (MAX_IMPORT_BYTES - len(text.encode("utf-8")))
    assert imported(exact).revisions[0].text == "中文"
    with pytest.raises(ContractError):
        imported(exact + " ")


def test_import_item_and_individual_contract_limits() -> None:
    assert len(imported(json.dumps({str(i): "" for i in range(MAX_IMPORT_ITEMS)})).revisions) == 128
    with pytest.raises(ContractError):
        imported(json.dumps({str(i): "" for i in range(MAX_IMPORT_ITEMS + 1)}))
    assert imported(json.dumps({"E0": "x" * 65536})).revisions[0].text == "x" * 65536
    with pytest.raises(ContractError):
        imported(json.dumps({"E0": "x" * 65537}))
    with pytest.raises(ContractError):
        imported(json.dumps({"k" * 2049: "value"}))


def test_import_is_candidate_only_durable_and_retryable(tmp_path: Path) -> None:
    text = '{"experiences":{"old-key":"  exact\\n"}}'
    command = imported(text)
    with KnowledgeStore(tmp_path / "knowledge") as store:
        receipt = store.execute(command)
        assert store.execute(imported(text, command.operation_id)) == receipt
        assert store.published() == ()
        assert store.current(command.revisions[0].revision_id).state == PublicationState.CANDIDATE
        assert restore_import_dict(
            command.revisions, document_sha256=raw_digest(text), receipt=receipt
        ) == {"old-key": "  exact\n"}
        with pytest.raises(StoreError, match="operation_conflict"):
            store.execute(imported(text + " ", command.operation_id))
    with KnowledgeStore(tmp_path / "knowledge") as reopened:
        assert reopened.execute(command) == receipt
        assert reopened.revision(receipt.created_revision_ids[0]) == command.revisions[0]


@pytest.mark.parametrize("text", ["{}", '{"experiences":{}}'])
def test_empty_import_has_document_provenance_and_no_publication(tmp_path: Path, text: str) -> None:
    command = imported(text)
    assert command.revisions == ()
    with KnowledgeStore(tmp_path / "knowledge") as store:
        receipt = store.execute(command)
        assert receipt.import_document_sha256 == raw_digest(text)
        assert restore_import_dict((), document_sha256=raw_digest(text), receipt=receipt) == {}
        with pytest.raises(ContractError, match="document"):
            restore_import_dict((), document_sha256=raw_digest(text + " "), receipt=receipt)
        with pytest.raises(StoreError, match="operation_conflict"):
            store.execute(imported(text + " ", command.operation_id))
        assert store.published() == ()


def test_empty_wrapped_and_bare_input_same_operation_conflict(tmp_path: Path) -> None:
    command = imported("{}")
    with KnowledgeStore(tmp_path / "knowledge") as store:
        store.execute(command)
        with pytest.raises(StoreError, match="operation_conflict"):
            store.execute(imported('{"experiences":{}}', command.operation_id))


def test_restore_receipt_requires_exact_members_document_and_operation(tmp_path: Path) -> None:
    text = '{"first":"x","second":"y"}'
    command = imported(text)
    with KnowledgeStore(tmp_path / "knowledge") as store:
        receipt = store.execute(command)
        assert restore_import_dict(command.revisions[:1], document_sha256=raw_digest(text)) == {
            "first": "x"
        }
        with pytest.raises(ContractError, match="Incomplete"):
            restore_import_dict(
                command.revisions[:1], document_sha256=raw_digest(text), receipt=receipt
            )
        with pytest.raises(ContractError, match="document"):
            restore_import_dict(
                command.revisions, document_sha256=raw_digest(text + " "), receipt=receipt
            )
        forged = replace(receipt, operation_id=uuid4(), transitions=())
        with pytest.raises(ContractError, match="operation identity"):
            restore_import_dict(command.revisions, document_sha256=raw_digest(text), receipt=forged)
        with pytest.raises(ContractError, match="CREATE"):
            restore_import_dict(
                command.revisions,
                document_sha256=raw_digest(text),
                receipt=replace(receipt, kind=MutationKind.PUBLISH),
            )


def test_restore_rejects_ambiguous_keys_and_inherited_or_other_document_provenance() -> None:
    text = '{"E0":"original"}'
    revision = imported(text).revisions[0]
    other = imported(text).revisions[0]
    with pytest.raises(ContractError, match="Ambiguous"):
        restore_import_dict((revision, other), document_sha256=raw_digest(text))
    with pytest.raises(ContractError, match="Duplicate"):
        restore_import_dict((revision, revision), document_sha256=raw_digest(text))
    with pytest.raises(ContractError, match="document"):
        restore_import_dict((revision,), document_sha256=raw_digest(text + " "))
    with pytest.raises(ContractError, match="digest"):
        restore_import_dict((revision,), document_sha256="not-a-hash")
    for changed in (
        replace(revision, revision_id=uuid4(), parent_revision_ids=(revision.revision_id,)),
        replace(revision, producer=Producer(kind="refine", version="v1")),
        replace(revision, source_event_refs=(uuid4(),)),
        replace(revision, import_sources=()),
    ):
        with pytest.raises(ContractError, match="direct imported"):
            restore_import_dict((changed,), document_sha256=raw_digest(text))


def test_export_binds_aliases_to_frozen_snapshot_including_exact_text() -> None:
    revisions = imported('{"z":" \\n中文","E87":"","a":"🦊"}').revisions
    snapshot = snapshot_for(revisions)
    bundle = export_snapshot(snapshot, tuple(reversed(revisions)))
    assert json.loads(bundle.experiences_json) == {
        "E0": revisions[0].text,
        "E1": "",
        "E2": "🦊",
    }
    assert bundle.experiences_json == canonical(json.loads(bundle.experiences_json))
    manifest = json.loads(bundle.manifest_json)
    assert manifest["schema_version"] == EXPORT_SCHEMA
    assert manifest["experiences_sha256"] == raw_digest(bundle.experiences_json)
    assert from_data(manifest["snapshot"], KnowledgeSnapshot) == snapshot
    for index, entry in enumerate(snapshot.entries):
        assert manifest["aliases"][index] == {
            "alias": f"E{index}",
            "experience_id": str(entry.experience_id),
            "revision_id": str(entry.revision_id),
            "transition_id": str(entry.transition_id),
            "revision_sha256": entry.revision_sha256,
        }
    assert export_snapshot(snapshot, revisions) == bundle


def test_export_exact_members_and_revision_content_required() -> None:
    revisions = imported('{"a":"text","b":"other"}').revisions
    snapshot = snapshot_for(revisions)
    for supplied in (
        revisions[:1],
        (*revisions, revisions[0]),
        (revisions[0], revisions[0]),
        (revisions[0], replace(revisions[1], revision_id=uuid4())),
        (revisions[0], replace(revisions[1], experience_id=uuid4())),
        (revisions[0], replace(revisions[1], text="altered")),
    ):
        with pytest.raises(ContractError):
            export_snapshot(snapshot, supplied)


def test_export_empty_snapshot_is_explicit_and_valid() -> None:
    snapshot = snapshot_for(())
    bundle = export_snapshot(snapshot, ())
    assert bundle.experiences_json == "{}"
    assert json.loads(bundle.manifest_json)["aliases"] == []


def test_export_limits_include_escaped_json_and_utf8(monkeypatch: pytest.MonkeyPatch) -> None:
    revisions = imported('{"E0":"中文\\n\\t\\u0000"}').revisions
    snapshot = snapshot_for(revisions)
    bundle = export_snapshot(snapshot, revisions)
    limits = (
        ("MAX_EXPORT_TEXT_BYTES", len(bundle.experiences_json.encode("utf-8"))),
        ("MAX_EXPORT_MANIFEST_BYTES", len(bundle.manifest_json.encode("utf-8"))),
        ("MAX_SNAPSHOT_BYTES", len(canonical(snapshot).encode("utf-8"))),
        ("MAX_EXPORT_ITEMS", 1),
    )
    for name, size in limits:
        with monkeypatch.context() as patch:
            patch.setattr(legacy, name, size)
            assert export_snapshot(snapshot, revisions) == bundle
            patch.setattr(legacy, name, size - 1)
            with pytest.raises(ContractError, match="limit"):
                export_snapshot(snapshot, revisions)


def test_store_export_is_stable_after_retire_and_reopen(tmp_path: Path) -> None:
    command = imported('{"E59":" historical \\n"}')
    revision = command.revisions[0]
    with KnowledgeStore(tmp_path / "knowledge") as store:
        store.execute(command)
        decide(store, MutationKind.PUBLISH, revision.revision_id)
        snapshot = decide(store, MutationKind.FREEZE).snapshot
        assert snapshot is not None
        original = export_from_store(store, snapshot.snapshot_id)
        decide(store, MutationKind.RETIRE, revision.revision_id)
        assert store.published() == ()
        assert export_from_store(store, snapshot.snapshot_id) == original
        newer = decide(store, MutationKind.FREEZE).snapshot
        assert newer is not None
        assert export_from_store(store, newer.snapshot_id).experiences_json == "{}"
    with KnowledgeStore(tmp_path / "knowledge") as reopened:
        assert reopened.published() == ()
        assert export_from_store(reopened, snapshot.snapshot_id) == original


def test_offline_manifest_is_not_proof_of_repository_publication(tmp_path: Path) -> None:
    command = imported('{"E0":"unpublished"}')
    with KnowledgeStore(tmp_path / "knowledge") as store:
        store.execute(command)
        candidate_snapshot = snapshot_for(command.revisions)
        assert export_snapshot(candidate_snapshot, command.revisions).experiences_json
        with pytest.raises(StoreError, match="missing_snapshot"):
            export_from_store(store, candidate_snapshot.snapshot_id)
        assert store.published() == ()


def test_export_store_binding_is_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with KnowledgeStore(tmp_path / "knowledge") as store:
        other_snapshot = snapshot_for(())
        monkeypatch.setattr(store, "snapshot", lambda _: other_snapshot)
        with pytest.raises(ContractError, match="store mismatch"):
            export_from_store(store, other_snapshot.snapshot_id)


def test_export_rechecks_corrupted_contract_snapshot() -> None:
    revisions = imported('{"E0":"text"}').revisions
    snapshot = snapshot_for(revisions)
    object.__setattr__(snapshot, "snapshot_id", "0" * 64)
    with pytest.raises(ContractError):
        export_snapshot(snapshot, revisions)
