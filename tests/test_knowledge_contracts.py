"""Knowledge wire integrity, immutable references and bounded collection inputs."""

import hashlib
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime
from uuid import UUID

import pytest

from insrc.domain.codec import Contract, ContractError, from_data, from_json, to_data, to_json
from insrc.knowledge.contracts import (
    ExpectedTransition,
    ExperienceRevision,
    ImportSource,
    KnowledgeCommand,
    KnowledgeSnapshot,
    MutationKind,
    MutationReceipt,
    Producer,
    PublicationState,
    PublicationTransition,
    SnapshotEntry,
    canonical,
    digest,
    revision_digest,
    snapshot_digest,
)

NOW = datetime(2026, 10, 24, tzinfo=UTC)


def revision(index: int = 1) -> ExperienceRevision:
    return ExperienceRevision(
        experience_id=UUID(int=index),
        revision_id=UUID(int=100000 + index),
        parent_revision_ids=(),
        source_event_refs=(UUID(int=200000 + index),),
        import_sources=(ImportSource(document_sha256="a" * 64, key=""),),
        producer=Producer(kind="contract-fixture", version="1"),
        text=" \t图片\r\n",
        created_at=NOW,
    )


def command() -> KnowledgeCommand:
    return KnowledgeCommand(
        operation_id=UUID(int=400000),
        kind=MutationKind.CREATE,
        created_at=NOW,
        decision_ref="test-decision",
        reason="Explicit fixture decision.",
        revisions=(revision(),),
    )


def transition(index: int = 1) -> PublicationTransition:
    return PublicationTransition(
        transition_id=UUID(int=300000 + index),
        revision_id=UUID(int=100000 + index),
        previous_transition_id=None,
        state=PublicationState.CANDIDATE,
        operation_id=UUID(int=400000),
        decision_ref="test-decision",
        reason="Explicit fixture decision.",
        created_at=NOW,
    )


def entry(index: int = 1) -> SnapshotEntry:
    return SnapshotEntry(
        experience_id=UUID(int=index),
        revision_id=UUID(int=100000 + index),
        transition_id=UUID(int=300000 + index),
        revision_sha256="b" * 64,
    )


def test_nested_contracts_roundtrip_with_versioned_canonical_unicode() -> None:
    item = revision()
    published = replace(transition(), state=PublicationState.PUBLISHED)
    snapshot_entry = replace(entry(), revision_sha256=revision_digest(item))
    entries = (snapshot_entry,)
    snapshot = KnowledgeSnapshot(
        store_id=UUID(int=500000),
        snapshot_id=snapshot_digest(UUID(int=500000), entries),
        entries=entries,
    )
    receipt = MutationReceipt(
        operation_id=published.operation_id,
        kind=MutationKind.PUBLISH,
        transitions=(published,),
    )
    values: tuple[Contract, ...] = (
        item.producer,
        item.import_sources[0],
        item,
        ExpectedTransition(
            revision_id=published.revision_id, transition_id=published.transition_id
        ),
        published,
        command(),
        snapshot_entry,
        snapshot,
        receipt,
    )
    for value in values:
        assert to_data(value)["schema_version"] == "insrc.knowledge/v1"
        assert from_json(to_json(value), type(value)) == value
        assert from_json(canonical(value), type(value)) == value
    assert "图片" in canonical(item)
    assert revision_digest(item) == hashlib.sha256(canonical(item).encode("utf-8")).hexdigest()
    assert digest({"a": 1, "b": "图片"}) == digest({"b": "图片", "a": 1})


@pytest.mark.parametrize(
    "mutation",
    ["tag", "version", "missing", "unknown", "nested_tag", "nested_unknown", "scalar", "nil"],
)
def test_wire_rejects_unregistered_shape_and_coercion(mutation: str) -> None:
    data = to_data(revision())
    if mutation == "tag":
        data["type"] = "KnowledgeCommand"
    elif mutation == "version":
        data["schema_version"] = "insrc.knowledge/v2"
    elif mutation == "missing":
        del data["import_sources"]
    elif mutation == "unknown":
        data["published"] = True
    elif mutation == "nested_tag":
        data["producer"]["type"] = "UnregisteredProducer"
    elif mutation == "nested_unknown":
        data["producer"]["extra"] = "not in contract"
    elif mutation == "scalar":
        data["text"] = False
    else:
        data["revision_id"] = str(UUID(int=0))
    with pytest.raises(ContractError):
        from_data(data, ExperienceRevision)


def test_mutable_inputs_and_duplicate_json_keys_are_rejected() -> None:
    item = revision()
    with pytest.raises(FrozenInstanceError):
        item.text = "changed"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        item.producer.version = "changed"  # type: ignore[misc]
    with pytest.raises(ContractError, match="immutable tuple"):
        replace(item, source_event_refs=list(item.source_event_refs))  # type: ignore[arg-type]
    with pytest.raises(ContractError):
        from_json(
            canonical(item).replace('"text":', '"text":"duplicate","text":'), ExperienceRevision
        )


@pytest.mark.parametrize("kind", ["revision", "command", "transition"])
def test_all_knowledge_timestamps_require_timezone(kind: str) -> None:
    value = {"revision": revision(), "command": command(), "transition": transition()}[kind]
    data = to_data(value)
    data["created_at"] = "2026-10-24T00:00:00"
    with pytest.raises(ContractError):
        from_data(data, type(value))


@pytest.mark.parametrize(
    "text",
    ["", " \t\r\n", "e\u0301", "\té", "\t" + "图" * 21845],
    ids=["empty", "whitespace", "combining-unicode", "accented-unicode", "exact-byte-limit"],
)
def test_text_is_exact_and_byte_bounded(text: str) -> None:
    item = replace(revision(), text=text)
    assert from_json(canonical(item), ExperienceRevision).text == text
    if len(text.encode("utf-8")) == 65536:
        with pytest.raises(ContractError, match="text byte limit"):
            replace(item, text=text + "x")


@pytest.mark.parametrize("kind", ["parent", "source", "import", "expected", "transition"])
def test_duplicate_references_and_transition_targets_are_rejected(kind: str) -> None:
    item, changed = revision(), transition()
    with pytest.raises(ContractError, match="Duplicate"):
        if kind == "parent":
            replace(item, parent_revision_ids=(UUID(int=900000),) * 2)
        elif kind == "source":
            replace(item, source_event_refs=item.source_event_refs * 2)
        elif kind == "import":
            replace(item, import_sources=item.import_sources * 2)
        elif kind == "expected":
            expected = ExpectedTransition(
                revision_id=item.revision_id, transition_id=changed.transition_id
            )
            replace(command(), expected=(expected, expected))
        else:
            MutationReceipt(
                operation_id=changed.operation_id,
                kind=MutationKind.CREATE,
                transitions=(changed, replace(changed, transition_id=UUID(int=900001))),
            )


def test_reference_budgets_include_combined_import_and_event_sources() -> None:
    item = revision()
    parents = tuple(UUID(int=900000 + index) for index in range(129))
    events = tuple(UUID(int=800000 + index) for index in range(512))
    assert len(replace(item, parent_revision_ids=parents[:128]).parent_revision_ids) == 128
    with pytest.raises(ContractError, match="Parent reference limit"):
        replace(item, parent_revision_ids=parents)
    assert len(replace(item, source_event_refs=events[:511]).source_event_refs) == 511
    with pytest.raises(ContractError, match="Source reference limit"):
        replace(item, source_event_refs=events)
    with pytest.raises(ContractError, match="parent itself"):
        replace(item, parent_revision_ids=(item.revision_id,))


def test_command_and_receipt_collection_limits_cover_maximum_merge() -> None:
    revisions = tuple(revision(index) for index in range(1, 130))
    transitions = tuple(transition(index) for index in range(1, 131))
    expected = tuple(
        ExpectedTransition(revision_id=t.revision_id, transition_id=t.transition_id)
        for t in transitions
    )
    assert len(replace(command(), revisions=revisions[:128]).revisions) == 128
    with pytest.raises(ContractError, match="Command revision limit"):
        replace(command(), revisions=revisions)
    assert len(replace(command(), expected=expected[:129]).expected) == 129
    with pytest.raises(ContractError, match="Expected transition limit"):
        replace(command(), expected=expected)
    receipt = MutationReceipt(
        operation_id=transitions[0].operation_id,
        kind=MutationKind.PUBLISH,
        transitions=transitions[:129],
        created_revision_ids=tuple(r.revision_id for r in revisions[:128]),
    )
    assert from_json(canonical(receipt), MutationReceipt) == receipt
    with pytest.raises(ContractError, match="Receipt transition limit"):
        replace(receipt, transitions=transitions)
    with pytest.raises(ContractError, match="Receipt revision limit"):
        replace(receipt, created_revision_ids=tuple(r.revision_id for r in revisions))


def test_snapshot_entry_limit_and_identity_qualification() -> None:
    entries = tuple(entry(index) for index in range(1, 10002))
    store_id = UUID(int=500000)
    snapshot = KnowledgeSnapshot(
        store_id=store_id,
        snapshot_id=snapshot_digest(store_id, entries[:10000]),
        entries=entries[:10000],
    )
    assert len(snapshot.entries) == 10000
    with pytest.raises(ContractError, match="Snapshot entry limit"):
        replace(snapshot, entries=entries)
    pair = entries[:2]
    assert snapshot_digest(store_id, pair) != snapshot_digest(UUID(int=500001), pair)
    assert snapshot_digest(store_id, pair) != snapshot_digest(store_id, pair[::-1])
    with pytest.raises(ContractError, match="digest mismatch"):
        replace(snapshot, entries=pair)
    duplicated = (pair[0], replace(pair[1], experience_id=pair[0].experience_id))
    with pytest.raises(ContractError, match="Duplicate"):
        KnowledgeSnapshot(
            store_id=store_id,
            snapshot_id=snapshot_digest(store_id, duplicated),
            entries=duplicated,
        )


def test_state_tags_receipt_operation_and_labels_cannot_be_forged() -> None:
    data = to_data(transition())
    data["state"] = "approved"
    with pytest.raises(ContractError):
        from_data(data, PublicationTransition)
    with pytest.raises(ContractError, match="operation mismatch"):
        MutationReceipt(
            operation_id=UUID(int=900000),
            kind=MutationKind.PUBLISH,
            transitions=(transition(),),
        )
    with pytest.raises(ContractError, match="blank"):
        replace(command(), decision_ref=" \t")
    with pytest.raises(ContractError, match="Label byte limit"):
        replace(command(), reason="图" * 683)
    with pytest.raises(ContractError, match="SHA-256"):
        ImportSource(document_sha256="A" * 64, key="")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "\ud800"])
def test_hash_input_rejects_values_without_stable_valid_json(value: object) -> None:
    with pytest.raises(ContractError):
        digest({"value": value})
