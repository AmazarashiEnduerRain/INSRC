"""Bounded, durable exact-source preservation checks before new-policy publication.

This is deliberately narrower than semantic equivalence: it never approves a
paraphrase and makes no claim that the source knowledge itself is correct.
"""

import math
import threading
import time
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid5

from insrc.domain.codec import ContractError, require, to_data
from insrc.domain.hashing import sha256_text
from insrc.knowledge.contracts import ExperienceRevision, revision_digest
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.store import LearningStore

if TYPE_CHECKING:
    from insrc.learning.mutation import ConservativeSemanticGate

VERSION = "complete-source-block-preservation/v1"
SOURCE_BLOCK_HEADER = (
    "INSRC independent source blocks/v1\n"
    "Each block retains its own conditions, actions, exceptions, measurements and task scope. "
    "Do not transfer a condition or measurement between blocks.\n\n"
)
SOURCE_BLOCK_INSTRUCTIONS = (
    " Active gate: complete-source-block-preservation/v1. Paraphrases, new sentences, "
    "line edits and line reordering are rejected before publication. For one unique full "
    "source body, return that body exactly. Deduplicate only byte-identical full bodies. "
    "For multiple distinct bodies, sort using the supplied text_utf8_sha256 values, copy "
    "the supplied source_block_header, then join the supplied source_block values with "
    "exactly two LF characters. Copy those strings exactly; do not calculate hashes yourself. "
    "Do not expand or strip an existing "
    "combined body: it remains one complete source body. If exact composition is uncertain "
    "or exceeds the input/output limits, use keep or defer. The gate verifies preservation "
    "relative to the sources, not source truth or retrieval quality."
)
DIMENSIONS = ("conditions", "actions", "exceptions", "measurement", "scope")
_LOCK = threading.RLock()


def source_block(text: str) -> str:
    """Render a boundary whose identity hashes the complete, unchanged body."""
    return (
        f"[BEGIN INSRC SOURCE {sha256_text(text)}]\n{text}\n[END INSRC SOURCE {sha256_text(text)}]"
    )


def canonical_source_text(sources: tuple[ExperienceRevision, ...]) -> str:
    """Keep complete bodies atomic; deduplicate only byte-identical full bodies.

    Previously combined text remains an atomic body. It is never recursively
    expanded or silently stripped of its source boundaries.
    """
    texts = sorted({source.text for source in sources}, key=lambda text: (sha256_text(text), text))
    require(bool(texts), "Source composition needs a source")
    if len(texts) == 1:
        return texts[0]
    return SOURCE_BLOCK_HEADER + "\n\n".join(source_block(text) for text in texts)


def verify_source_blocks(
    text: str,
    sources: tuple[ExperienceRevision, ...],
    policy: "ConservativeSemanticGate",
) -> tuple[bool, str]:
    """Exact preservation only; a caller separately binds immutable ancestry."""
    if not text.strip() or len(text.encode("utf-8")) > 65536:
        return False, "invalid_output_text"
    if not sources:
        return False, "semantic_sources_required"
    if not all(fragment in text for fragment in policy.required_fragments):
        return False, "required_fragment_missing"
    if sources and text != canonical_source_text(sources):
        return False, "semantic_source_blocks_changed"
    for source in sources:
        for case in policy.regression_cases:
            if case.source_revision_id != source.revision_id:
                continue
            if case.source_sha256 != revision_digest(source):
                return False, "regression_source_changed"
            clauses = (*case.conditions, *case.actions, *case.exceptions)
            if not all(fragment in source.text for fragment in clauses):
                return False, "regression_clause_not_in_source"
            if not all(fragment in text for fragment in clauses):
                return False, "regression_clause_missing"
            if any(fragment in text for fragment in case.forbidden_fragments):
                return False, "regression_forbidden_fragment"
    return True, "semantic_source_blocks_preserved"


def _saved(store: LearningStore, key: UUID, kind: str, parent_id: str) -> KnowledgeArtifact | None:
    saved = store.binding(key)
    if saved is not None:
        require(
            saved.kind == kind and parent_id in saved.parents, "Semantic review binding changed"
        )
        return saved
    found = [item for item in store.artifacts(kind) if parent_id in item.parents]
    require(len(found) <= 1, "Ambiguous semantic review history")
    if found:
        return store.bind(key, found[0].artifact_id)
    return None


def validate_context(
    store: LearningStore,
    policy: "ConservativeSemanticGate",
    manifest_id: str | None,
    parents: tuple[str, ...],
) -> KnowledgeArtifact:
    if manifest_id is None:
        raise ContractError("Conservative semantic gate requires maintenance manifest")
    manifest = store.artifact(manifest_id)
    require(manifest.kind == "maintenance-manifest", "Expected semantic review job manifest")
    job = store.artifact(manifest.parents[0])
    require(
        job.kind == "maintenance-input" and artifact_body(job)["gate"] == to_data(policy),
        "Semantic review differs from frozen job policy",
    )
    require(bool(parents), "Semantic review requires maintenance unit input")
    unit = store.artifact(parents[0])
    require(
        unit.kind == "maintenance-unit-input" and unit.parents[:1] == (manifest_id,),
        "Semantic review unit belongs to another job",
    )
    body = artifact_body(manifest)
    require(
        type(body["started_epoch"]) in (int, float)
        and type(body["deadline_epoch"]) in (int, float)
        and math.isfinite(body["started_epoch"])
        and math.isfinite(body["deadline_epoch"])
        and body["started_epoch"] < body["deadline_epoch"]
        and body["deadline_epoch"] - body["started_epoch"] <= 3600,
        "Invalid semantic review job deadline",
    )
    return manifest


def deadline_reason(manifest: KnowledgeArtifact) -> str | None:
    body, now = artifact_body(manifest), time.time()
    if now < body["started_epoch"]:
        return "review_clock_moved_backwards"
    if now >= body["deadline_epoch"]:
        return "review_deadline_exhausted"
    return None


def _source_ref(source: ExperienceRevision) -> dict[str, Any]:
    return {
        "revision_id": str(source.revision_id),
        "revision_sha256": revision_digest(source),
        "text_utf8_sha256": sha256_text(source.text),
        "text_bytes": len(source.text.encode("utf-8")),
    }


def review_request_body(
    operation_id: UUID,
    plan: KnowledgeArtifact,
    manifest: KnowledgeArtifact,
    policy: "ConservativeSemanticGate",
    text: str,
    sources: tuple[ExperienceRevision, ...],
    ancestry: tuple[tuple[ExperienceRevision, tuple[ExperienceRevision, ...]], ...],
    mode: str,
) -> dict[str, Any]:
    return {
        "version": VERSION,
        "operation_id": str(operation_id),
        "plan_id": plan.artifact_id,
        "manifest_id": manifest.artifact_id,
        "policy": to_data(policy),
        "mode": mode,
        "target_text": text,
        "target_text_utf8_sha256": sha256_text(text),
        "sources": [_source_ref(source) for source in sources],
        "candidate_ancestry": [
            {"revision": _source_ref(revision), "sources": [_source_ref(x) for x in parents]}
            for revision, parents in ancestry
        ],
        "full_source_storage": "immutable knowledge revisions bound by revision_sha256",
        "input_bytes": len(text.encode("utf-8"))
        + sum(len(source.text.encode("utf-8")) for source in sources)
        + sum(
            len(revision.text.encode("utf-8"))
            + sum(len(source.text.encode("utf-8")) for source in parents)
            for revision, parents in ancestry
        ),
        "proposal_and_generation_refs": "text-mutation-input and its immutable parent DAG",
    }


def _decision(
    text: str,
    sources: tuple[ExperienceRevision, ...],
    ancestry: tuple[tuple[ExperienceRevision, tuple[ExperienceRevision, ...]], ...],
    policy: "ConservativeSemanticGate",
    mode: str,
) -> tuple[bool, str]:
    if mode in {"authorized_retirement", "candidate_rejection"}:
        return True, mode
    for revision, parents in ancestry:
        accepted, reason = verify_source_blocks(revision.text, parents, policy)
        if not accepted:
            return False, "candidate_ancestry_" + reason
    accepted, reason = verify_source_blocks(text, sources, policy)
    return accepted, "unchanged_add_only" if accepted and mode == "unchanged_add_only" else reason


def review(
    store: LearningStore,
    operation_id: UUID,
    plan: KnowledgeArtifact,
    manifest: KnowledgeArtifact,
    policy: "ConservativeSemanticGate",
    text: str,
    sources: tuple[ExperienceRevision, ...],
    ancestry: tuple[tuple[ExperienceRevision, tuple[ExperienceRevision, ...]], ...] = (),
    *,
    mode: str = "publication",
) -> KnowledgeArtifact:
    """Reserve one local check durably; restart never resets the job allowance."""
    require(
        mode
        in {
            "publication",
            "unchanged_add_only",
            "replacement",
            "authorized_retirement",
            "candidate_rejection",
        },
        "Invalid review mode",
    )
    budget = store.put(
        make_artifact(
            "semantic-review-budget",
            {
                "version": VERSION,
                "policy": to_data(policy),
                "max_checks": policy.max_checks,
                "max_input_bytes": policy.max_input_bytes,
                "max_model_calls": 0,
                "max_model_tokens": 0,
                "started_epoch": artifact_body(manifest)["started_epoch"],
                "deadline_epoch": artifact_body(manifest)["deadline_epoch"],
            },
            (manifest.artifact_id,),
        )
    )
    request = store.put(
        make_artifact(
            "semantic-review-request",
            review_request_body(
                operation_id, plan, manifest, policy, text, sources, ancestry, mode
            ),
            (plan.artifact_id, budget.artifact_id),
        )
    )
    store.bind(uuid5(operation_id, "semantic-review/input"), request.artifact_id)
    key = uuid5(operation_id, "semantic-review/result")
    with _LOCK:
        saved = _saved(store, key, "semantic-review-result", request.artifact_id)
        if saved is not None:
            return saved
        reservation_key = uuid5(operation_id, "semantic-review/reservation")
        reservation = _saved(
            store, reservation_key, "semantic-review-reservation", request.artifact_id
        )
        reason = deadline_reason(manifest)
        if reservation is None and reason is None:
            reservations = [
                item
                for item in store.artifacts("semantic-review-reservation")
                if item.parents[:1] == (budget.artifact_id,)
            ]
            input_bytes = artifact_body(request)["input_bytes"]
            if len(reservations) >= policy.max_checks:
                reason = "review_check_budget_exhausted"
            elif (
                sum(artifact_body(item)["input_bytes"] for item in reservations) + input_bytes
                > policy.max_input_bytes
            ):
                reason = "review_input_budget_exhausted"
            else:
                reservation = store.put(
                    make_artifact(
                        "semantic-review-reservation",
                        {
                            "operation_id": str(operation_id),
                            "input_bytes": input_bytes,
                            "model_calls": 0,
                            "model_tokens": 0,
                        },
                        (budget.artifact_id, request.artifact_id),
                    )
                )
                store.bind(reservation_key, reservation.artifact_id)
        if reason is None:
            try:
                accepted, reason = _decision(text, sources, ancestry, policy, mode)
                verdict = "passed" if accepted else "rejected"
            except Exception:
                verdict, reason = "unverified", "reviewer_error"
            after = deadline_reason(manifest)
            if after is not None:
                verdict, reason = "unverified", after
        else:
            verdict = "unverified"
        preserved = verdict == "passed" and mode in {
            "publication",
            "replacement",
            "unchanged_add_only",
        }
        result = store.put(
            make_artifact(
                "semantic-review-result",
                {
                    "version": VERSION,
                    "operation_id": str(operation_id),
                    "verdict": verdict,
                    "reason": reason,
                    "verification_scope": VERSION,
                    "dimensions": {
                        key: "preserved_exactly" if preserved else "unverified"
                        for key in DIMENSIONS
                    },
                    "source_truth_verified": False,
                    "model_calls": 0,
                    "model_tokens": 0,
                    "reservation_id": reservation.artifact_id if reservation else None,
                },
                (request.artifact_id, *((reservation.artifact_id,) if reservation else ())),
            )
        )
        return store.bind(key, result.artifact_id)


def validate_review(
    store: LearningStore,
    result: KnowledgeArtifact,
    operation_id: UUID,
    plan: KnowledgeArtifact,
    manifest: KnowledgeArtifact,
    policy: "ConservativeSemanticGate",
    text: str,
    sources: tuple[ExperienceRevision, ...],
    ancestry: tuple[tuple[ExperienceRevision, tuple[ExperienceRevision, ...]], ...],
    mode: str,
) -> None:
    require(result.kind == "semantic-review-result", "Expected semantic review result")
    require(
        store.binding(uuid5(operation_id, "semantic-review/result")) == result,
        "Unbound semantic review",
    )
    request = store.artifact(result.parents[0])
    require(
        request.kind == "semantic-review-request"
        and artifact_body(request)
        == review_request_body(operation_id, plan, manifest, policy, text, sources, ancestry, mode)
        and request.parents[0] == plan.artifact_id
        and store.binding(uuid5(operation_id, "semantic-review/input")) == request,
        "Semantic review inputs changed",
    )
    body = artifact_body(result)
    accepted, expected_reason = _decision(text, sources, ancestry, policy, mode)
    preserved = mode in {"publication", "replacement", "unchanged_add_only"}
    require(
        body["verdict"] == "passed"
        and accepted
        and body["reason"] == expected_reason
        and body["version"] == VERSION
        and body["verification_scope"] == VERSION
        and body["operation_id"] == str(operation_id)
        and body["source_truth_verified"] is False
        and body["dimensions"]
        == {key: "preserved_exactly" if preserved else "unverified" for key in DIMENSIONS},
        "Semantic review did not pass",
    )
    reservation = store.artifact(body["reservation_id"])
    require(
        reservation.kind == "semantic-review-reservation"
        and reservation.parents == (request.parents[1], request.artifact_id)
        and store.binding(uuid5(operation_id, "semantic-review/reservation")) == reservation
        and artifact_body(reservation)
        == {
            "operation_id": str(operation_id),
            "input_bytes": artifact_body(request)["input_bytes"],
            "model_calls": 0,
            "model_tokens": 0,
        }
        and result.parents == (request.artifact_id, reservation.artifact_id),
        "Semantic review reservation changed",
    )
    budget = store.artifact(request.parents[1])
    require(
        budget.kind == "semantic-review-budget" and budget.parents == (manifest.artifact_id,),
        "Semantic review budget changed",
    )
    require(artifact_body(budget)["policy"] == to_data(policy), "Semantic review policy changed")
    budget_body, manifest_body = artifact_body(budget), artifact_body(manifest)
    require(
        budget_body["version"] == VERSION
        and budget_body["max_checks"] == policy.max_checks
        and budget_body["max_input_bytes"] == policy.max_input_bytes
        and budget_body["max_model_calls"] == budget_body["max_model_tokens"] == 0
        and budget_body["started_epoch"] == manifest_body["started_epoch"]
        and budget_body["deadline_epoch"] == manifest_body["deadline_epoch"],
        "Semantic review budget limits changed",
    )
    reservations = [
        item
        for item in store.artifacts("semantic-review-reservation")
        if item.parents[:1] == (budget.artifact_id,)
    ]
    require(
        len(reservations) <= policy.max_checks
        and sum(artifact_body(item)["input_bytes"] for item in reservations)
        <= policy.max_input_bytes,
        "Semantic review allowance exceeded",
    )
    # No provider state or mutable cache participates in a positive decision.
    require(body["model_calls"] == body["model_tokens"] == 0, "Unexpected semantic reviewer cost")
