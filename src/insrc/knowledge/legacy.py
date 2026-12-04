"""Strict XSkill text-library interchange; importing never grants publication.

The compatible shapes come from XSkill's MIT-licensed
``eval/exskill/experience_utils.py``: a bare string dictionary or its sole
``experiences`` wrapper. This implementation does not reuse its permissive loader.
Restoration preserves keys and string values, not JSON whitespace or wrapper style.
An offline export validates snapshot/content consistency; only KnowledgeStore's
journal establishes that the referenced publication decisions actually occurred.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid5

from insrc.domain.codec import from_data, require, strict_json, to_data
from insrc.domain.hashing import sha256_text
from insrc.knowledge.contracts import (
    ExperienceRevision,
    ImportSource,
    KnowledgeCommand,
    KnowledgeSnapshot,
    MutationKind,
    MutationReceipt,
    Producer,
    canonical,
    revision_digest,
)

if TYPE_CHECKING:
    from insrc.knowledge.repository import KnowledgeStore

MAX_IMPORT_BYTES = 1024 * 1024
MAX_IMPORT_ITEMS = 128
MAX_EXPORT_ITEMS = 10000
MAX_SNAPSHOT_BYTES = 1024 * 1024
MAX_EXPORT_TEXT_BYTES = 32 * 1024 * 1024
MAX_EXPORT_MANIFEST_BYTES = 2 * 1024 * 1024
EXPORT_SCHEMA = "insrc.knowledge.export/v1"
IMPORT_PRODUCER = Producer(kind="xskill-json-import", version="insrc.knowledge.import/v1")


def build_import_command(
    text: str,
    operation_id: UUID,
    created_at: datetime,
    decision_ref: str,
    reason: str,
) -> KnowledgeCommand:
    """Build a retryable CREATE with exact text and raw UTF-8 document provenance.

    The input ceiling is 1 MiB / 128 entries; the revision contract additionally
    limits individual text to 64 KiB and keys to 2 KiB. An empty library is a valid
    empty CREATE. Reusing an operation ID with different input is a repository
    conflict, not an update. No source event is invented for external JSON.
    File callers must decode UTF-8 bytes without newline normalization so that the
    document digest denotes the original file bytes.
    """
    command = KnowledgeCommand(
        operation_id=operation_id,
        kind=MutationKind.CREATE,
        created_at=created_at,
        decision_ref=decision_ref,
        reason=reason,
    )
    data = strict_json(text, max_bytes=MAX_IMPORT_BYTES)
    require(type(data) is dict, "Expected experience dictionary")
    if type(data.get("experiences")) is dict:
        require(set(data) == {"experiences"}, "Unsupported experience wrapper fields")
        data = data["experiences"]
    require(len(data) <= MAX_IMPORT_ITEMS, "Experience import item limit")
    require(
        all(type(key) is str and type(value) is str for key, value in data.items()),
        "Experience keys and values must be strings",
    )
    document_sha256 = sha256_text(text)
    revisions = []
    for key, value in data.items():
        source = ImportSource(document_sha256=document_sha256, key=key)
        experience_id = uuid5(operation_id, key)
        revisions.append(
            ExperienceRevision(
                experience_id=experience_id,
                revision_id=uuid5(experience_id, "revision/v1"),
                parent_revision_ids=(),
                source_event_refs=(),
                import_sources=(source,),
                producer=IMPORT_PRODUCER,
                text=value,
                created_at=created_at,
            )
        )
    return KnowledgeCommand(
        operation_id=command.operation_id,
        kind=command.kind,
        created_at=command.created_at,
        decision_ref=command.decision_ref,
        reason=command.reason,
        revisions=tuple(revisions),
        import_document_sha256=document_sha256,
    )


def restore_import_dict(
    revisions: tuple[ExperienceRevision, ...],
    *,
    document_sha256: str,
    receipt: MutationReceipt | None = None,
) -> dict[str, str]:
    """Restore original keys from direct imports of one explicitly named document.

    Supplying the CREATE receipt additionally checks the exact imported revision
    set and operation-derived identities. Without it this restores the provided
    subset; it cannot prove document completeness. Descendants are rejected since
    inherited provenance does not imply their text is still the imported text.
    The receipt retains document provenance even when the import was empty.
    """
    require(type(document_sha256) is str, "Expected import document digest")
    require(re.fullmatch(r"[0-9a-f]{64}", document_sha256) is not None, "Invalid import digest")
    require(type(revisions) is tuple, "Expected immutable revision tuple")
    require(len(revisions) <= MAX_IMPORT_ITEMS, "Experience import item limit")
    checked = tuple(from_data(to_data(revision), ExperienceRevision) for revision in revisions)
    identities = tuple(revision.revision_id for revision in checked)
    require(len(set(identities)) == len(identities), "Duplicate imported revision")
    if receipt is not None:
        receipt = from_data(to_data(receipt), MutationReceipt)
        require(receipt.kind == MutationKind.CREATE, "Expected import CREATE receipt")
        require(
            receipt.import_document_sha256 == document_sha256, "Import receipt document mismatch"
        )
        require(set(receipt.created_revision_ids) == set(identities), "Incomplete import receipt")
    result: dict[str, str] = {}
    for revision in checked:
        require(
            revision.producer == IMPORT_PRODUCER
            and not revision.parent_revision_ids
            and not revision.source_event_refs
            and len(revision.import_sources) == 1,
            "Expected direct imported revision",
        )
        source = revision.import_sources[0]
        require(source.document_sha256 == document_sha256, "Import document mismatch")
        require(source.key not in result, "Ambiguous original import key")
        require(
            revision.revision_id == uuid5(revision.experience_id, "revision/v1"),
            "Imported revision identity mismatch",
        )
        if receipt is not None:
            require(
                revision.experience_id == uuid5(receipt.operation_id, source.key),
                "Import operation identity mismatch",
            )
        result[source.key] = revision.text
    return result


@dataclass(frozen=True, kw_only=True)
class ExportBundle:
    """Deterministic interchange strings, not an execution/publication authority.

    ``experiences_json`` is a bare XSkill-compatible dictionary. ``manifest_json``
    binds its byte digest and temporary E0.. aliases to the full frozen snapshot.
    These strings must be kept together; aliases never become canonical identities.
    """

    experiences_json: str
    manifest_json: str


def export_snapshot(
    snapshot: KnowledgeSnapshot, revisions: tuple[ExperienceRevision, ...]
) -> ExportBundle:
    """Export exactly the supplied historical snapshot and matching revisions.

    No current-publication lookup or substitution is permitted. Revision argument
    order is irrelevant; alias order is the frozen snapshot entry order. The
    snapshot/content bounds are explicit errors, never silent truncation.
    """
    require(type(snapshot) is KnowledgeSnapshot, "Expected knowledge snapshot")
    require(len(snapshot.entries) <= MAX_EXPORT_ITEMS, "Snapshot export item limit")
    require(
        len(canonical(snapshot).encode("utf-8")) <= MAX_SNAPSHOT_BYTES,
        "Snapshot export byte limit",
    )
    snapshot = from_data(to_data(snapshot), KnowledgeSnapshot)
    require(type(revisions) is tuple, "Expected immutable revision tuple")
    require(len(revisions) == len(snapshot.entries), "Snapshot revision count mismatch")
    checked = tuple(from_data(to_data(revision), ExperienceRevision) for revision in revisions)
    by_id = {revision.revision_id: revision for revision in checked}
    require(len(by_id) == len(checked), "Duplicate export revision")
    require(
        set(by_id) == {entry.revision_id for entry in snapshot.entries}, "Snapshot member mismatch"
    )
    values: dict[str, str] = {}
    aliases = []
    text_bytes = 2  # braces, plus encoded keys/values and commas below
    for index, entry in enumerate(snapshot.entries):
        revision = by_id[entry.revision_id]
        require(
            revision.experience_id == entry.experience_id
            and revision_digest(revision) == entry.revision_sha256,
            "Snapshot revision content mismatch",
        )
        alias = f"E{index}"
        text_bytes += (
            len(canonical(alias).encode("utf-8"))
            + 1
            + len(canonical(revision.text).encode("utf-8"))
            + int(index > 0)
        )
        require(text_bytes <= MAX_EXPORT_TEXT_BYTES, "Experience export byte limit")
        values[alias] = revision.text
        aliases.append(
            {
                "alias": alias,
                "experience_id": str(entry.experience_id),
                "revision_id": str(entry.revision_id),
                "transition_id": str(entry.transition_id),
                "revision_sha256": entry.revision_sha256,
            }
        )
    experiences_json = canonical(values)
    manifest_json = canonical(
        {
            "type": "SnapshotExportManifest",
            "schema_version": EXPORT_SCHEMA,
            "snapshot": to_data(snapshot),
            "aliases": aliases,
            "experiences_sha256": sha256_text(experiences_json),
        }
    )
    require(
        len(manifest_json.encode("utf-8")) <= MAX_EXPORT_MANIFEST_BYTES,
        "Experience export manifest byte limit",
    )
    return ExportBundle(experiences_json=experiences_json, manifest_json=manifest_json)


def export_from_store(store: KnowledgeStore, snapshot_id: str) -> ExportBundle:
    """Resolve only a recorded snapshot and its immutable revisions from this store."""
    snapshot = store.snapshot(snapshot_id)
    require(snapshot.store_id == store.store_id, "Snapshot store mismatch")
    return export_snapshot(
        snapshot, tuple(store.revision(entry.revision_id) for entry in snapshot.entries)
    )
