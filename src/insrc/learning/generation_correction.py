"""Explicit, bounded validation feedback; never infer a retry grant from an error."""

from dataclasses import dataclass
from typing import Any, ClassVar
from uuid import UUID

from insrc.domain.codec import ContractError, require, strict_json
from insrc.domain.hashing import sha256_text
from insrc.knowledge.contracts import canonical, digest
from insrc.learning.contracts import (
    KnowledgeArtifact,
    LearningContract,
    artifact_body,
    make_artifact,
    sha,
)

PROFILE = "experience-reference/v1"
PROFILE_V2 = "experience-reference/v2"
CRITIQUE_PROFILES = (PROFILE, PROFILE_V2)
REWRITE_PROFILE = "rewrite-contract/v1"
REWRITE_PROFILE_V2 = "rewrite-contract/v2"
REWRITE_PROFILES = (REWRITE_PROFILE, REWRITE_PROFILE_V2)
VERSION = "generation-validation-feedback/v1"
RESERVED_INPUT_KEYS = frozenset({"generation_correction_context", "validation_feedback"})
_PROFILE_CODES = {
    PROFILE: frozenset({"experience_reference_outside_snapshot", "invalid_experience_operations"}),
    PROFILE_V2: frozenset(
        {"experience_reference_outside_snapshot", "invalid_experience_operations"}
    ),
    REWRITE_PROFILE: frozenset({"rewrite_reference_outside_input", "invalid_rewrite_contract"}),
    REWRITE_PROFILE_V2: frozenset({"rewrite_reference_outside_input", "invalid_rewrite_contract"}),
}
_CODES = frozenset(code for values in _PROFILE_CODES.values() for code in values)
_INSTRUCTION = (
    "Validate the complete Experience operations array. modified_from may name only an exact "
    "Experience revision UUID from allowed_experience_revision_ids in this fixed snapshot. "
    "Skill revision IDs and other namespaces are not Experience references. Never translate, "
    "repair, invent or look up an unavailable identifier. An add operation must omit "
    "modified_from or set it to null; modify and keep require an allowed Experience UUID. "
    "If the allowed list is empty, only add operations or an empty operations array are valid. "
    "Return the entire corrected operations object; no part of a rejected array was accepted."
)
INSTRUCTION_SHA256 = sha256_text(_INSTRUCTION)
_INSTRUCTION_V2 = (
    "Validate the complete Experience operations array. modified_from may name only an exact "
    "Experience revision UUID from allowed_experience_revision_ids in this fixed snapshot. "
    "Skill revision IDs and other namespaces are not Experience references. Never translate, "
    "repair, invent or look up an unavailable identifier. Each UUID in "
    "allowed_experience_revision_ids identifies its canonical revision in experiences (not "
    "task-adapted text in exposure_contexts); modify may only improve that canonical revision "
    "within its original task domain while preserving its still-valid steps and scope (use add "
    "without modified_from for any lesson from a different task domain). An add operation must "
    "omit modified_from or set it to null; modify and keep require an allowed Experience UUID. "
    "If the allowed list is empty, only add operations or an empty operations array are valid. "
    "Return the entire corrected operations object; no part of a rejected array was accepted."
)
INSTRUCTION_V2_SHA256 = sha256_text(_INSTRUCTION_V2)
_REWRITE_INSTRUCTION = (
    "Return one complete JSON object mapping a subset of the supplied Experience revision "
    "keys to nonempty rewritten strings. Copy each retained key exactly from "
    "allowed_experience_revision_ids. Never repair, shorten, translate, invent or look up "
    "a key. Any subset is permitted, including the empty object {} when no entries are "
    "useful; you do not have to retain every key. Values must be nonempty strings. "
    "Do not add facts unsupported by the supplied knowledge or answer the task. "
    "No part of a rejected response was accepted; return the complete corrected object."
)
REWRITE_INSTRUCTION_SHA256 = sha256_text(_REWRITE_INSTRUCTION)
_REWRITE_INSTRUCTION_V2 = (
    "Return one complete JSON object mapping a subset of the supplied Experience revision "
    "keys to nonempty rewritten strings. Copy each retained key exactly from "
    "allowed_experience_revision_ids. Never repair, shorten, translate, invent or look up "
    "a key. Any subset is permitted, including the empty object {} when no entries genuinely "
    "apply; omit any entry from a different task domain rather than repurposing its ID into "
    "unrelated advice. Values must be nonempty methodological strings; never read, count, "
    "transcribe or compute task-specific values, equations, coordinates or option answers "
    "from the image or add unsupported facts. No part of a rejected response was accepted; "
    "return the complete corrected object."
)
REWRITE_INSTRUCTION_V2_SHA256 = sha256_text(_REWRITE_INSTRUCTION_V2)


def _instruction(profile: str) -> str:
    require(profile in _PROFILE_CODES, "Unknown generation correction profile")
    if profile == PROFILE_V2:
        return _INSTRUCTION_V2
    if profile == REWRITE_PROFILE_V2:
        return _REWRITE_INSTRUCTION_V2
    if profile == REWRITE_PROFILE:
        return _REWRITE_INSTRUCTION
    return _INSTRUCTION


def generic_validation_error(profile: str) -> "CorrectableValidationError":
    require(profile in _PROFILE_CODES, "Unknown generation correction profile")
    return CorrectableValidationError(
        "invalid_experience_operations"
        if profile in CRITIQUE_PROFILES
        else "invalid_rewrite_contract"
    )


def _uuid(value: object) -> str:
    require(type(value) is str, "Expected correction UUID string")
    try:
        identity = UUID(str(value))
    except ValueError:
        raise ContractError("Invalid correction UUID") from None
    require(
        identity.int != 0 and str(identity) == value, "Canonical non-nil correction UUID required"
    )
    return str(identity)


def _context(value: str, profile: str = PROFILE) -> dict[str, Any]:
    require(type(value) is str, "Correction context must be JSON text")
    require(profile in _PROFILE_CODES, "Unknown generation correction profile")
    parsed = strict_json(value, 65536)
    keys = {"snapshot_id", "allowed_experience_revision_ids"}
    if profile in CRITIQUE_PROFILES:
        keys.add("exposed_skill_revision_ids")
    require(
        type(parsed) is dict and set(parsed) == keys,
        "Invalid Experience correction context fields",
    )
    if not isinstance(parsed, dict):
        raise ContractError("Correction context object required")
    require(type(parsed["snapshot_id"]) is str, "Correction snapshot digest must be text")
    sha(parsed["snapshot_id"])
    for key in sorted(keys - {"snapshot_id"}):
        values = parsed[key]
        require(type(values) is list and len(values) <= 1024, "Correction reference count limit")
        require(
            len({_uuid(item) for item in values}) == len(values), "Duplicate correction reference"
        )
    require(canonical(parsed) == value, "Correction context must use canonical JSON")
    return parsed


@dataclass(frozen=True, kw_only=True)
class GenerationCorrectionPolicy(LearningContract):
    schema_version: ClassVar[str] = "insrc.generation-correction-policy/v1"
    profile: str
    context_json: str

    def validate(self) -> None:
        require(self.profile in _PROFILE_CODES, "Unknown generation correction profile")
        _context(self.context_json, self.profile)


class CorrectableValidationError(ContractError):
    """A finite code and controlled details, never arbitrary exception text."""

    def __init__(self, code: str, details_json: str = "{}") -> None:
        require(type(code) is str and code in _CODES, "Unknown correction error code")
        details = strict_json(details_json, 8192)
        require(
            type(details) is dict and canonical(details) == details_json,
            "Canonical correction error details required",
        )
        if code == "experience_reference_outside_snapshot":
            require(set(details) == {"invalid_reference"}, "Reference error details")
            _uuid(details["invalid_reference"])
        elif code == "rewrite_reference_outside_input":
            require(
                set(details) == {"foreign_key_count", "foreign_keys_sha256"},
                "Rewrite error details",
            )
            require(
                type(details["foreign_key_count"]) is int
                and 1 <= details["foreign_key_count"] <= 32768,
                "Rewrite foreign key count",
            )
            require(
                type(details["foreign_keys_sha256"]) is str,
                "Rewrite foreign key digest must be text",
            )
            sha(details["foreign_keys_sha256"])
        else:
            require(details == {}, "Generic validation error cannot carry exception content")
        self.code, self.details_json = code, details_json
        super().__init__(code)


def validate_use(
    policy: GenerationCorrectionPolicy, operation: str, inputs: dict[str, object]
) -> None:
    policy.validate()
    require(
        operation == ("critique" if policy.profile in CRITIQUE_PROFILES else "rewrite"),
        "Correction profile does not match generation operation",
    )
    require(
        not RESERVED_INPUT_KEYS.intersection(inputs), "Reserved generation correction input key"
    )


def request_inputs(
    inputs: dict[str, object],
    policy: GenerationCorrectionPolicy,
    feedback: KnowledgeArtifact | None,
) -> dict[str, object]:
    result: dict[str, object] = {
        **inputs,
        "generation_correction_context": {
            "profile": policy.profile,
            "context": _context(policy.context_json, policy.profile),
            "instruction": _instruction(policy.profile),
        },
    }
    if feedback is not None:
        require(feedback.kind == "generation-validation-feedback", "Expected validation feedback")
        body = artifact_body(feedback)
        require(
            body["profile"] == policy.profile
            and body["context_sha256"] == digest(_context(policy.context_json, policy.profile)),
            "Foreign correction feedback context",
        )
        result["validation_feedback"] = {"artifact_id": feedback.artifact_id, **body}
    return result


def feedback_artifact(
    policy: GenerationCorrectionPolicy,
    source: KnowledgeArtifact,
    rejected: KnowledgeArtifact,
    parent_attempt_id: UUID,
    error: CorrectableValidationError,
) -> KnowledgeArtifact:
    context = _context(policy.context_json, policy.profile)
    require(
        error.code in _PROFILE_CODES[policy.profile],
        "Validation code does not match correction profile",
    )
    details = strict_json(error.details_json, 8192)
    if error.code == "experience_reference_outside_snapshot":
        identity = details["invalid_reference"]
        require(
            identity not in context["allowed_experience_revision_ids"],
            "Correction cannot reject an allowed Experience reference",
        )
        details = {
            **details,
            "reference_namespace": "skill"
            if identity in context["exposed_skill_revision_ids"]
            else "unavailable",
        }
    return make_artifact(
        "generation-validation-feedback",
        {
            "version": VERSION,
            "profile": policy.profile,
            "context_sha256": digest(context),
            "parent_attempt_id": str(parent_attempt_id),
            "rejected_result_id": rejected.artifact_id,
            "error_code": error.code,
            "instruction": _instruction(policy.profile),
            "details": details,
            "allowed_experience_revision_ids": context["allowed_experience_revision_ids"],
            "snapshot_id": context["snapshot_id"],
        },
        (source.artifact_id, rejected.artifact_id),
    )
