"""Lossless operation audit and snapshot-bound textual Experience candidates."""

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID, uuid5

from insrc.domain.codec import ContractError, from_data, require, strict_json, to_data
from insrc.knowledge.contracts import (
    MAX_COMMAND_REVISIONS,
    MAX_SOURCES,
    MAX_TEXT_BYTES,
    ExperienceRevision,
    KnowledgeCommand,
    KnowledgeSnapshot,
    MutationKind,
    Producer,
    PublicationState,
    canonical,
    revision_digest,
)
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import (
    KnowledgeArtifact,
    LearningContract,
    artifact_body,
    make_artifact,
)
from insrc.learning.generation_correction import (
    CRITIQUE_PROFILES,
    PROFILE,
    PROFILE_V2,
    CorrectableValidationError,
)
from insrc.learning.output_protocol import OUTPUT_PROFILE, validate_output_profile
from insrc.learning.store import LearningStore

OPERATIONS_VERSION = "text-experience-operations/v1"
OPERATIONS_VERSION_V2 = "text-experience-operations/v2"
MAX_OPERATIONS_BYTES = 256 * 1024
MAX_CRITIQUE_BYTES = 32768
CRITIQUE_REFERENCE_PROFILE = PROFILE
CRITIQUE_REFERENCE_PROFILE_V2 = PROFILE_V2
CRITIQUE_REFERENCE_PROFILES = CRITIQUE_PROFILES
# These are reserved direct fields, not a ban on ordinary prose or nested extensions.
SYMBOL_FIELDS = frozenset(
    {
        "symbol",
        "symbols",
        "symbolic",
        "symbolic_ir",
        "symbolic_sidecar",
        "predicate",
        "predicates",
        "metarule",
        "metarules",
        "metasubstitution",
        "judgment",
        "judgments",
        "sidecar",
        "sidecars",
    }
)


class ExperienceReferenceError(ContractError):
    """The existing hard rejection, with a structured ID for opt-in correction."""

    def __init__(self, reference: UUID) -> None:
        self.reference = reference
        super().__init__("Experience reference absent from fixed snapshot")


@dataclass(frozen=True, kw_only=True)
class ExperienceOperation(LearningContract):
    operation: str
    text: str | None
    modified_from: UUID | None

    def validate(self) -> None:
        require(self.operation in {"add", "modify", "keep"}, "Unknown Experience operation")
        require(
            (self.modified_from is None) == (self.operation == "add"),
            "Experience operation reference mismatch",
        )
        if self.text is not None:
            require(bool(self.text.strip()), "Empty Experience operation text")
            require(len(self.text.encode("utf-8")) <= MAX_TEXT_BYTES, "Experience text byte limit")
        require(self.operation == "keep" or self.text is not None, "Missing Experience text")

    def data(self) -> dict[str, object]:
        return {
            "operation": self.operation,
            "text": self.text,
            "modified_from": str(self.modified_from) if self.modified_from is not None else None,
        }


def _no_symbols(value: dict[str, object]) -> None:
    require(not SYMBOL_FIELDS.intersection(value), "Symbolic fields are not textual operations")


def _reference(value: object) -> UUID | None:
    if value is None:
        return None
    require(type(value) is str, "Expected Experience revision identifier")
    try:
        result = UUID(str(value))
    except ValueError:
        raise ContractError("Invalid Experience revision identifier") from None
    require(result.int != 0, "Nil Experience revision identifier")
    return result


def _parse(
    raw: object, snapshot: KnowledgeSnapshot, output_profile: str | None = None
) -> tuple[ExperienceOperation, ...]:
    if type(raw) is dict:
        _no_symbols(raw)
        values = raw.get("operations")
    else:
        values = raw
    require(type(values) is list, "Expected Experience operations array")
    if not isinstance(values, list):
        raise ContractError("Expected Experience operations array")
    require(len(values) <= MAX_COMMAND_REVISIONS, "Experience operation count limit")
    members = {entry.revision_id for entry in snapshot.entries}
    seen: set[UUID] = set()
    normalized = []
    for value in values:
        require(type(value) is dict, "Expected Experience operation object")
        if not isinstance(value, dict):
            raise ContractError("Expected Experience operation object")
        _no_symbols(value)
        if output_profile == OUTPUT_PROFILE:
            require(
                not {"path", "value"}.intersection(value),
                "JSON Patch is not an Experience operation",
            )
            aliases = [value[key] for key in ("operation", "option", "op") if key in value]
            operation = aliases[0] if aliases else None
            require(all(item == operation for item in aliases), "Conflicting operation aliases")
        else:
            operation = value.get("operation", value.get("option"))
            if "operation" in value and "option" in value:
                require(value["operation"] == value["option"], "Conflicting operation aliases")
        require(type(operation) is str, "Missing Experience operation")
        text = value.get("text", value.get("experience"))
        if "text" in value and "experience" in value:
            require(value["text"] == value["experience"], "Conflicting Experience text aliases")
        require(text is None or type(text) is str, "Expected Experience text")
        reference = _reference(value.get("modified_from"))
        item = ExperienceOperation(
            operation=str(operation),
            text=text,
            modified_from=reference,
        )
        if reference is not None:
            if reference not in members:
                raise ExperienceReferenceError(reference)
            require(reference not in seen, "Repeated Experience reference")
            seen.add(reference)
        normalized.append(item)
    return tuple(normalized)


def normalize_operations(
    text: str,
    *,
    snapshot: KnowledgeSnapshot,
    parents: tuple[str, ...] = (),
    output_profile: str | None = None,
) -> KnowledgeArtifact:
    """Validate the entire proposal or fail; retain every declared JSON field.

    Both a root array and an object containing ``operations`` are accepted. Model
    source/producer declarations remain untrusted audit data. The caller persists
    the generation artifact separately, including when this parser rejects it.
    """
    validate_output_profile(output_profile)
    snapshot = from_data(to_data(snapshot), KnowledgeSnapshot)
    raw = strict_json(text, MAX_OPERATIONS_BYTES)
    operations = _parse(raw, snapshot, output_profile)
    return make_artifact(
        "experience-operations",
        {
            "version": OPERATIONS_VERSION_V2 if output_profile else OPERATIONS_VERSION,
            "raw": raw,
            "snapshot": to_data(snapshot),
            "operations": [item.data() for item in operations],
        },
        parents=parents,
    )


def validate_experience_references(
    text: str,
    *,
    snapshot: KnowledgeSnapshot,
    output_profile: str | None = None,
) -> None:
    """Validate the entire proposal without creating operations or candidates in a store."""
    try:
        # Keep the existing critique retry validator's 32 KiB response boundary.
        strict_json(text, MAX_CRITIQUE_BYTES)
        normalize_operations(text, snapshot=snapshot, output_profile=output_profile)
    except ExperienceReferenceError as error:
        raise CorrectableValidationError(
            "experience_reference_outside_snapshot",
            details_json=canonical({"invalid_reference": str(error.reference)}),
        ) from None
    except ContractError:
        raise CorrectableValidationError("invalid_experience_operations") from None


def _restore(
    artifact: KnowledgeArtifact,
) -> tuple[KnowledgeSnapshot, tuple[ExperienceOperation, ...]]:
    artifact = from_data(to_data(artifact), KnowledgeArtifact)
    require(artifact.kind == "experience-operations", "Expected Experience operations artifact")
    body = artifact_body(artifact)
    require(
        set(body) == {"version", "raw", "snapshot", "operations"},
        "Invalid Experience operations artifact fields",
    )
    snapshot = from_data(body["snapshot"], KnowledgeSnapshot)
    require(
        body["version"] in (OPERATIONS_VERSION, OPERATIONS_VERSION_V2),
        "Unknown Experience operations version",
    )
    output_profile = OUTPUT_PROFILE if body["version"] == OPERATIONS_VERSION_V2 else None
    rebuilt = normalize_operations(
        canonical(body["raw"]),
        snapshot=snapshot,
        parents=artifact.parents,
        output_profile=output_profile,
    )
    require(rebuilt == artifact, "Experience operations normalization mismatch")
    return snapshot, _parse(body["raw"], snapshot, output_profile)


def persist_candidates(
    knowledge: KnowledgeStore,
    learning: LearningStore,
    operation_id: UUID,
    operations: KnowledgeArtifact,
    *,
    source_event_refs: tuple[UUID, ...],
    producer: Producer,
    created_at: datetime,
) -> tuple[ExperienceRevision, ...]:
    """Create only candidates, with a durable plan before the knowledge transaction.

    Repeating the identical request resolves crashes on either side of that
    transaction. Changing any input under the same operation identity is refused.
    Historical snapshot eligibility is checked without requiring a still-current
    published parent; publication is an independent, later CAS decision.
    """
    require(isinstance(operation_id, UUID) and operation_id.int != 0, "Invalid operation identity")
    require(
        type(source_event_refs) is tuple
        and len(source_event_refs) <= MAX_SOURCES
        and all(isinstance(ref, UUID) and ref.int != 0 for ref in source_event_refs)
        and len(set(source_event_refs)) == len(source_event_refs),
        "Invalid source event references",
    )
    producer = from_data(to_data(producer), Producer)
    require(
        isinstance(created_at, datetime) and created_at.utcoffset() is not None,
        "Timezone-aware candidate timestamp required",
    )
    snapshot, normalized = _restore(operations)
    require(
        knowledge.store_id == learning.knowledge_store_id == snapshot.store_id,
        "Experience knowledge store mismatch",
    )
    # Verify all fixed references, including unused entries, before writing any candidates.
    originals: dict[UUID, ExperienceRevision] = {}
    for entry in snapshot.entries:
        revision = knowledge.revision(entry.revision_id)
        require(
            revision.experience_id == entry.experience_id
            and revision_digest(revision) == entry.revision_sha256
            and any(
                transition.transition_id == entry.transition_id
                and transition.state == PublicationState.PUBLISHED
                for transition in knowledge.history(entry.revision_id)
            ),
            "Invalid historical Experience snapshot reference",
        )
        originals[entry.revision_id] = revision
    candidates: list[ExperienceRevision] = []
    kept: list[str] = []
    for index, item in enumerate(normalized):
        parent = originals.get(item.modified_from) if item.modified_from is not None else None
        if item.operation == "keep":
            if parent is None:
                raise ContractError("Missing keep reference")
            require(
                item.text is None or item.text == parent.text, "Keep cannot change Experience text"
            )
            kept.append(str(parent.revision_id))
            continue
        if item.text is None:
            raise ContractError("Missing Experience text")
        candidates.append(
            ExperienceRevision(
                experience_id=(
                    parent.experience_id if parent else uuid5(operation_id, f"experience/{index}")
                ),
                revision_id=uuid5(operation_id, f"experience-revision/{index}"),
                parent_revision_ids=(parent.revision_id,) if parent else (),
                source_event_refs=tuple(
                    dict.fromkeys(
                        (*(parent.source_event_refs if parent else ()), *source_event_refs)
                    )
                ),
                import_sources=parent.import_sources
                if parent
                else (),  # 导入来源是为了兼容原XSkill底本
                producer=producer,
                text=item.text,
                created_at=created_at,
            )
        )
    command = KnowledgeCommand(
        operation_id=uuid5(operation_id, "experience-candidates/create"),
        kind=MutationKind.CREATE,
        created_at=created_at,
        decision_ref="artifact:" + operations.artifact_id,
        reason="Accumulate frozen textual Experience candidates.",
        revisions=tuple(candidates),
    )
    plan = make_artifact(
        "experience-candidate-plan",
        {
            "operation_id": str(operation_id),
            "knowledge_store_id": str(knowledge.store_id),
            "command": to_data(command),
            "source_event_refs": [str(ref) for ref in source_event_refs],
            "producer": to_data(producer),
            "kept_revision_ids": kept,
        },
        parents=(operations.artifact_id,),
    )
    learning.put(operations)
    learning.put(plan)
    learning.bind(uuid5(operation_id, "experience-candidates/plan"), plan.artifact_id)
    receipt = knowledge.execute(command) if candidates else None
    result = make_artifact(
        "experience-candidates",
        {
            "operation_id": str(operation_id),
            "revision_ids": [str(item.revision_id) for item in candidates],
            "kept_revision_ids": kept,
            "receipt": to_data(receipt) if receipt is not None else None,
        },
        parents=(plan.artifact_id,),
    )
    learning.put(result)
    learning.bind(uuid5(operation_id, "experience-candidates/result"), result.artifact_id)
    return tuple(candidates)
