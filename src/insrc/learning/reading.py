"""Snapshot-bound retrieval, optional text transformations and auditable prompt selection."""

import asyncio
import threading
from dataclasses import dataclass
from typing import ClassVar
from uuid import UUID, uuid5
from weakref import WeakKeyDictionary

from insrc.domain.codec import ContractError, from_data, require, strict_json, to_data
from insrc.domain.contracts import RunContext
from insrc.domain.hashing import sha256_bytes
from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import KnowledgeSnapshot, canonical, digest, revision_digest
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import (
    KnowledgeArtifact,
    LearningContract,
    artifact_body,
    make_artifact,
)
from insrc.learning.embedding_retry import DurableEmbedding
from insrc.learning.embeddings import (
    EmbeddingError,
    EmbeddingGateway,
    HashEmbedding,
    OpenAICompatibleEmbedding,
)
from insrc.learning.generation import TextExecutor, generated_text
from insrc.learning.generation_correction import (
    REWRITE_PROFILES,
    CorrectableValidationError,
    GenerationCorrectionPolicy,
)
from insrc.learning.reading_protocol import (
    READING_IMAGE_RECIPE,
    READING_IMAGE_RECIPE_V3,
    parse_reading_json,
)
from insrc.learning.retrieval import Index, Retriever
from insrc.learning.runtime import format_injection
from insrc.learning.skills import SkillBinding
from insrc.learning.store import LearningStore

MAX_ACTIVE_READINGS = 8
_ACTIVE_READINGS: WeakKeyDictionary[LearningStore, set[UUID]] = WeakKeyDictionary()
_ADMISSION = threading.Lock()


def _text_reference(item: dict[str, object]) -> dict[str, object]:
    text = item["text"]
    require(type(text) is str, "Expected knowledge text")
    encoded = str(text).encode("utf-8")
    return {
        "kind": item["kind"],
        "identity": item["identity"],
        "text_sha256": sha256_bytes(encoded),
        "text_utf8_bytes": len(encoded),
    }


def _embedding_audit(gateway: EmbeddingGateway) -> dict[str, object] | None:
    # Native gateways expose bounded audit records. Do not invoke arbitrary hooks.
    if not isinstance(gateway, (HashEmbedding, OpenAICompatibleEmbedding, DurableEmbedding)):
        return None
    result = gateway.snapshot()
    attempts = result.get("attempts")
    if isinstance(attempts, list):
        result["attempts"] = attempts[-1:]
    return result


def _retry_pending(executor: TextExecutor | None, output: KnowledgeArtifact) -> None:
    if (
        executor is not None
        and executor.retry_policy is not None
        and artifact_body(output).get("error_code")
        in {
            "generation_unknown_requires_decision",
            "generation_in_progress_or_interrupted",
        }
    ):
        raise StoreError("learning_retry_pending")


def _decomposition_shape(text: str, policy: "ReadingPolicy") -> None:
    document = (
        parse_reading_json(text, 16384)[0]
        if isinstance(policy, ReadingPolicyV2)
        else strict_json(text, 16384)
    )
    require(
        type(document) is dict
        and set(document) == {"queries"}
        and type(document["queries"]) is list
        and 1 <= len(document["queries"]) <= 3
        and all(
            type(x) is str and bool(x.strip()) and len(x.encode()) <= 4096
            for x in document["queries"]
        ),
        "Invalid task decomposition",
    )


def _rewrite_shape(text: str, policy: "ReadingPolicy") -> None:
    document = (
        parse_reading_json(text, 32768)[0]
        if isinstance(policy, ReadingPolicyV2)
        else strict_json(text, 32768)
    )
    require(
        type(document) is dict
        and all(type(x) is str and bool(x.strip()) for x in document.values()),
        "Invalid Experience rewrite shape",
    )


def validate_rewrite_contract(text: str, policy: "ReadingPolicy", allowed: frozenset[str]) -> None:
    """Validate the entire response against actual inputs; subsets remain valid."""
    try:
        _rewrite_shape(text, policy)
        document = (
            parse_reading_json(text, 32768)[0]
            if isinstance(policy, ReadingPolicyV2)
            else strict_json(text, 32768)
        )
        foreign = sorted(set(document) - allowed)
        if foreign:
            raise CorrectableValidationError(
                "rewrite_reference_outside_input",
                canonical(
                    {"foreign_key_count": len(foreign), "foreign_keys_sha256": digest(foreign)}
                ),
            )
    except CorrectableValidationError:
        raise
    except ContractError:
        raise CorrectableValidationError("invalid_rewrite_contract") from None


def _restore_experiences(
    references: object, snapshot: KnowledgeSnapshot, knowledge: KnowledgeStore
) -> list[dict[str, object]]:
    if not isinstance(references, list):
        raise ContractError("Invalid retrieval references")
    require(type(references) is list and len(references) <= 32, "Invalid retrieval references")
    members = {str(entry.revision_id): entry for entry in snapshot.entries}
    restored: list[dict[str, object]] = []
    seen: set[str] = set()
    for reference in references:
        require(type(reference) is dict, "Invalid retrieval reference")
        require(
            set(reference) == {"kind", "identity", "text_sha256", "text_utf8_bytes"}
            and reference["kind"] == "experience"
            and type(reference["identity"]) is str
            and type(reference["text_sha256"]) is str
            and type(reference["text_utf8_bytes"]) is int
            and reference["identity"] in members
            and reference["identity"] not in seen,
            "Foreign or duplicate retrieval reference",
        )
        member = members[reference["identity"]]
        revision = knowledge.revision(member.revision_id)
        require(revision_digest(revision) == member.revision_sha256, "Revision digest changed")
        item: dict[str, object] = {
            "kind": "experience",
            "identity": str(revision.revision_id),
            "text": revision.text,
        }
        require(reference == _text_reference(item), "Retrieval text reference changed")
        restored.append(item)
        seen.add(reference["identity"])
    return restored


@dataclass(frozen=True, kw_only=True)
class ReadingPolicy(LearningContract):
    mode: str = "raw"
    decompose: bool = False
    rewrite: bool = False
    top_k: int = 3
    total_k: int = 6  # 此处的上限6为INSRC自身设计
    min_similarity: float = 0.0
    projection: str = "full"
    max_injection_bytes: int = 16384

    def validate(self) -> None:
        require(
            self.mode in {"none", "experience", "skill", "raw", "adapt"}, "Invalid reading mode"
        )
        require(1 <= self.top_k <= 16 and 1 <= self.total_k <= 32, "Reading candidate limit")
        require(-1 <= self.min_similarity <= 1, "Similarity range")
        require(self.projection in {"full", "activation", "action"}, "Invalid text projection")
        require(0 <= self.max_injection_bytes <= 256 * 1024, "Injection byte budget")
        require(
            not (self.decompose or self.rewrite) or self.mode in {"experience", "raw", "adapt"},
            "Transformations require Experience mode",
        )


@dataclass(frozen=True, kw_only=True)
class ReadingPolicyV2(ReadingPolicy):
    """Explicit opt-in: multimodal prompts, bounded JSON envelopes and failure detail."""

    schema_version: ClassVar[str] = "insrc.reading-policy/v2"


@dataclass(frozen=True, kw_only=True)
class ReadingPolicyV3(ReadingPolicyV2):
    """Explicit opt-in to provenance-bound, bounded image derivatives."""

    schema_version: ClassVar[str] = "insrc.reading-policy/v3"


@dataclass(frozen=True, kw_only=True)
class ReadingPolicyV4(ReadingPolicyV3):
    """Explicit opt-in to domain-faithful, non-spoiling reading prompts."""

    schema_version: ClassVar[str] = "insrc.reading-policy/v4"


def _decision(
    policy: ReadingPolicy,
    output: KnowledgeArtifact,
    stage: str,
    status: str,
    *,
    validation_error: str | None = None,
    envelope: str | None = None,
    validation_phase: str | None = None,
) -> dict[str, object]:
    result: dict[str, object] = {
        "stage": stage,
        "status": status,
        "artifact_id": output.artifact_id,
    }
    if isinstance(policy, ReadingPolicyV2):
        body = artifact_body(output)
        succeeded = body.get("status") == "succeeded"
        result.update(
            {
                "generation_status": body.get("status"),
                "generation_error_code": body.get("error_code"),
                "may_have_been_sent": body.get("may_have_been_sent", False),
                "validation_status": (
                    "not_attempted" if not succeeded else "invalid" if validation_error else "valid"
                ),
                "validation_error": validation_error if succeeded else None,
                "validation_phase": validation_phase if succeeded else None,
                "response_envelope": envelope,
            }
        )
    return result


async def prepare_reading(
    context: RunContext,
    knowledge: KnowledgeStore,
    learning: LearningStore,
    embedding: EmbeddingGateway,
    *,
    operation_id: UUID,
    policy: ReadingPolicy | None = None,
    executor: TextExecutor | None = None,
    rewrite_contract_profile: str | None = None,
) -> KnowledgeArtifact:
    """Prepare one frozen reading; duplicate in-flight operations are refused.

    At most eight callers per store are admitted, without creating worker or
    waiting tasks. Cancellation releases admission only after local persistence.
    An interrupted retrieval is persisted as a failure, never implicitly retried.
    """
    require(isinstance(operation_id, UUID) and operation_id.int != 0, "Invalid reading operation")
    with _ADMISSION:
        active = _ACTIVE_READINGS.setdefault(learning, set())
        if operation_id in active:
            raise StoreError("reading_in_progress")
        if len(active) >= MAX_ACTIVE_READINGS:
            raise StoreError("reading_capacity")
        active.add(operation_id)
    try:
        return await _prepare_reading(
            context,
            knowledge,
            learning,
            embedding,
            operation_id=operation_id,
            policy=policy,
            executor=executor,
            rewrite_contract_profile=rewrite_contract_profile,
        )
    finally:
        with _ADMISSION:
            active.remove(operation_id)
            if not active:
                del _ACTIVE_READINGS[learning]


async def _prepare_reading(
    context: RunContext,
    knowledge: KnowledgeStore,
    learning: LearningStore,
    embedding: EmbeddingGateway,
    *,
    operation_id: UUID,
    policy: ReadingPolicy | None,
    executor: TextExecutor | None,
    rewrite_contract_profile: str | None = None,
) -> KnowledgeArtifact:
    policy = policy or ReadingPolicy()
    require(learning.knowledge_store_id == knowledge.store_id, "Foreign learning library")
    require(executor is None or executor.store is learning, "Foreign reading executor")
    require(
        rewrite_contract_profile in {None, *REWRITE_PROFILES}
        and (
            rewrite_contract_profile is None
            or (executor is not None and executor.retry_policy is not None)
        ),
        "Rewrite correction requires an explicit retry policy",
    )
    require(
        not (policy.decompose or policy.rewrite or policy.mode == "adapt") or executor is not None,
        "Text transformations require an explicit generator",
    )
    request = make_artifact(
        "reading-input",
        {
            "context": to_data(context),
            "policy": to_data(policy),
            "embedding_identity": embedding.identity,
            "embedding_dimensions": embedding.dimensions,
            "generator": executor.identity if executor else None,
            "scope_id": str(executor.scope_id) if executor else None,
            **(
                {"rewrite_contract_profile": rewrite_contract_profile}
                if rewrite_contract_profile
                else {}
            ),
            **(
                {"embedding_recovery_identity": embedding.recovery_identity}
                if isinstance(embedding, DurableEmbedding)
                else {}
            ),
        },
    )
    old_input = learning.binding(uuid5(operation_id, "input"))
    # 旧读取结果兼容分支，后续可以考虑删除
    if old_input is not None and old_input != request and executor is not None:
        legacy_body = artifact_body(request)
        legacy_body["generator"] = executor.legacy_identity
        legacy_request = make_artifact("reading-input", legacy_body)
        if executor.legacy_identity is not None and old_input == legacy_request:
            saved = learning.binding(uuid5(operation_id, "result"))
            if saved is None:
                raise StoreError("legacy_reading_incomplete")
            return saved
    learning.put(request)
    learning.bind(uuid5(operation_id, "input"), request.artifact_id)
    saved = learning.binding(uuid5(operation_id, "result"))
    if saved is not None:
        return saved
    plan = learning.binding(uuid5(operation_id, "plan"))
    if plan is None:
        experience_snapshot = knowledge.capture()
        skill_binding = learning.binding()
        plan = make_artifact(
            "reading-plan",
            {
                "experience_snapshot": to_data(experience_snapshot),
                "skill_binding": to_data(skill_binding) if skill_binding else None,
                "capture_semantics": "explicit-components-not-cross-store-atomic",
            },
            (request.artifact_id,),
        )
        learning.put(plan)
        learning.bind(uuid5(operation_id, "plan"), plan.artifact_id)
    plan_data = artifact_body(plan)
    snapshot = from_data(plan_data["experience_snapshot"], KnowledgeSnapshot)
    require(snapshot.store_id == knowledge.store_id, "Foreign Experience snapshot")
    skill_binding = (
        from_data(plan_data["skill_binding"], SkillBinding)
        if plan_data["skill_binding"] is not None
        else None
    )
    skill = learning.resolve_binding(skill_binding) if skill_binding else None
    skill_text = learning.text(skill.revision_id) if skill else ""
    outputs: list[KnowledgeArtifact] = []
    decisions: list[dict[str, object]] = []
    omitted: list[dict[str, object]] = []
    retrieved: list[dict[str, object]] = []
    adaptation_inputs: list[dict[str, object]] = []
    selected: list[dict[str, object]] = []
    queries = (context.input.text,)
    image_refs = [to_data(ref) for ref in context.input.images]
    # Both image profiles bind the exact originals; v3 declares its derivative recipe.
    task: dict[str, object] = {
        "question": context.input.text,
        "image_refs": image_refs,
        "image_mode": (
            READING_IMAGE_RECIPE_V3
            if isinstance(policy, ReadingPolicyV3)
            else READING_IMAGE_RECIPE
            if isinstance(policy, ReadingPolicyV2)
            else "references-only-no-pixels"
        ),
    }
    index_observation: dict[str, object] | None = None
    retrieval_observation: object = None
    use_experience = policy.mode in {"experience", "raw", "adapt"}
    use_skill = policy.mode in {"skill", "raw", "adapt"} and skill is not None
    if use_experience and policy.decompose and executor is not None:
        output = await executor.try_run(
            uuid5(operation_id, "decompose"),
            "decompose",
            task,
            parents=(plan.artifact_id,),
            validator=lambda text: _decomposition_shape(text, policy),
            validator_identity="reading-decomposition-shape/v1/" + type(policy).__name__,
        )
        _retry_pending(executor, output)
        outputs.append(output)
        envelope = None
        validation_phase = "json_parse"
        try:
            text = generated_text(output)
            if isinstance(policy, ReadingPolicyV2):
                document, envelope = parse_reading_json(text, 16384)
            else:
                document = strict_json(text, 16384)
            validation_phase = "operation_schema"
            require(
                type(document) is dict
                and set(document) == {"queries"}
                and type(document["queries"]) is list
                and 1
                <= len(document["queries"])
                <= 3  # XSkill中仅仅靠提示词约束；INSRC中严格代码约束
                and all(
                    type(item) is str and bool(item.strip()) and len(item.encode()) <= 4096
                    for item in document["queries"]
                ),
                "Invalid task decomposition",
            )
            queries = tuple(dict.fromkeys((context.input.text, *document["queries"])))
            decisions.append(_decision(policy, output, "decompose", "succeeded", envelope=envelope))
        except ContractError:
            executor.reject_result(output, reason="invalid_decomposition")
            decisions.append(
                _decision(
                    policy,
                    output,
                    "decompose",
                    "failed_raw_query",
                    validation_error="invalid_decomposition",
                    envelope=envelope,
                    validation_phase=validation_phase,
                )
            )
    experiences: list[dict[str, object]] = []
    selection: KnowledgeArtifact | None = None
    if use_experience:
        selection = learning.binding(uuid5(operation_id, "retrieval-selection"))
        if selection is not None:
            fixed = artifact_body(selection)
            require(
                selection.kind == "retrieval-selection"
                and bool(selection.parents)
                and selection.parents[0] == plan.artifact_id
                and fixed["version"] == "retrieval-selection/v1"
                and fixed["snapshot_id"] == snapshot.snapshot_id
                and fixed["queries"] == list(queries),
                "Retrieval selection binding mismatch",
            )
            retrieved = fixed["retrieved"]
            experiences = _restore_experiences(fixed["experience_refs"], snapshot, knowledge)
            require(
                [item["revision_id"] for item in retrieved]
                == [item["identity"] for item in experiences],
                "Retrieval hit/reference mismatch",
            )
            index_observation = fixed["index_observation"]
            retrieval_observation = fixed["retrieval_observation"]
            decisions.extend(fixed["decisions"])
        else:
            decision_offset = len(decisions)
            revisions = tuple(knowledge.revision(entry.revision_id) for entry in snapshot.entries)
            retrieval_stage = "index"
            cancelled = False
            try:
                index = await Index.build(
                    snapshot, revisions, embedding, learning, projection=policy.projection
                )
                index_observation = index.observations()
                retrieval_stage = "query"
                result = await Retriever(index).search(
                    queries,
                    top_k=policy.top_k,
                    total_k=policy.total_k,
                    min_similarity=policy.min_similarity,
                )
                retrieval_observation = {
                    "status": result.status,
                    "queries": list(result.queries),
                    "embedding_calls": result.embedding_calls,
                    "input_utf8_bytes": result.input_utf8_bytes,
                    "per_query_candidates": result.per_query_candidates,
                    "gateway": strict_json(result.gateway_observation_json),
                }
                by_id = {revision.revision_id: revision for revision in revisions}
                for hit in result.hits:
                    retrieved.append(
                        {
                            "revision_id": str(hit.revision_id),
                            "score": hit.score,
                            "query_index": hit.query_index,
                            "projection": hit.projection,
                            "effective_projection": hit.effective_projection,
                            "embedding_artifact_id": hit.embedding_artifact_id,
                        }
                    )
                    experiences.append(
                        {
                            "kind": "experience",
                            "identity": str(hit.revision_id),
                            "text": by_id[hit.revision_id].text,
                        }
                    )
            except (EmbeddingError, asyncio.CancelledError) as error:
                if isinstance(embedding, DurableEmbedding):
                    # Keep the fixed plan, but no failed selection/result that could
                    # hide a later explicit decision under the same durable scope.
                    if isinstance(error, asyncio.CancelledError):
                        raise
                    if error.code in {"durable_embedding_pending", "durable_embedding_active"}:
                        raise StoreError("learning_embedding_deferred") from None
                cancelled = isinstance(error, asyncio.CancelledError)
                error_code = error.code if isinstance(error, EmbeddingError) else "cancelled"
                decisions.append(
                    {"stage": "retrieval", "status": "failed", "error_code": error_code}
                )
                retrieval_observation = {
                    "status": "failed",
                    "stage": retrieval_stage,
                    "error_code": error_code,
                    "queries": list(queries),
                    "gateway": _embedding_audit(embedding),
                    "gateway_audit_scope": "instance-cumulative-counters-and-latest-attempt",
                }
            selection = make_artifact(
                "retrieval-selection",
                {
                    "version": "retrieval-selection/v1",
                    "snapshot_id": snapshot.snapshot_id,
                    "queries": list(queries),
                    "retrieved": retrieved,
                    "experience_refs": [_text_reference(item) for item in experiences],
                    "index_observation": index_observation,
                    "retrieval_observation": retrieval_observation,
                    "decisions": decisions[decision_offset:],
                },
                (plan.artifact_id, *(item.artifact_id for item in outputs)),
            )
            learning.put(selection)
            learning.bind(uuid5(operation_id, "retrieval-selection"), selection.artifact_id)
            if cancelled:
                raise asyncio.CancelledError
    if experiences and policy.rewrite and executor is not None:
        allowed = frozenset(str(item["identity"]) for item in experiences)
        correction = (
            GenerationCorrectionPolicy(
                profile=rewrite_contract_profile,
                context_json=canonical(
                    {
                        "snapshot_id": snapshot.snapshot_id,
                        "allowed_experience_revision_ids": sorted(allowed),
                    }
                ),
            )
            if rewrite_contract_profile
            else None
        )
        output = await executor.try_run(
            uuid5(operation_id, "rewrite"),
            "rewrite",
            {**task, "experiences": {str(item["identity"]): item["text"] for item in experiences}},
            parents=(plan.artifact_id,) + ((selection.artifact_id,) if selection else ()),
            validator=(
                (lambda text: validate_rewrite_contract(text, policy, allowed))
                if correction
                else (lambda text: _rewrite_shape(text, policy))
            ),
            validator_identity=(rewrite_contract_profile or "reading-rewrite-shape/v1")
            + "/"
            + type(policy).__name__,
            correction_policy=correction,
        )
        _retry_pending(executor, output)
        outputs.append(output)
        envelope = None
        validation_phase = "json_parse"
        try:
            text = generated_text(output)
            if isinstance(policy, ReadingPolicyV2):
                rewritten, envelope = parse_reading_json(text, 32768)
            else:
                rewritten = strict_json(text, 32768)
            validation_phase = "operation_schema"
            require(
                type(rewritten) is dict
                and set(rewritten) <= {item["identity"] for item in experiences}
                and all(type(text) is str and bool(text.strip()) for text in rewritten.values()),
                "Invalid Experience rewrite",
            )
            for item in experiences:
                if item["identity"] not in rewritten:
                    omitted.append(
                        {
                            "kind": "experience",
                            "identity": item["identity"],
                            "reason": "rewrite_removed",
                        }
                    )
            experiences = [
                {
                    "kind": "experience",
                    "identity": item["identity"],
                    "text": rewritten[item["identity"]],
                }
                for item in experiences
                if item["identity"] in rewritten
            ]
            decisions.append(_decision(policy, output, "rewrite", "succeeded", envelope=envelope))
        except ContractError:
            executor.reject_result(output, reason="invalid_rewrite")
            decisions.append(
                _decision(
                    policy,
                    output,
                    "rewrite",
                    "failed_raw_experience",
                    validation_error="invalid_rewrite",
                    envelope=envelope,
                    validation_phase=validation_phase,
                )
            )
    raw = list(experiences)
    if use_skill and skill is not None:
        raw.append({"kind": "skill", "identity": str(skill.revision_id), "text": skill_text})
    effective_mode = policy.mode
    adapted = False
    if policy.mode == "adapt" and use_skill and skill is not None and executor is not None:
        adaptation_inputs = [_text_reference(item) for item in raw]
        output = await executor.try_run(
            uuid5(operation_id, "adapt"),
            "adapt",
            {**task, "skill": skill_text, "experiences": experiences},
            parents=(
                plan.artifact_id,
                skill.output_artifact_id,
                *((selection.artifact_id,) if selection else ()),
                *(
                    item.artifact_id
                    for item in outputs
                    if artifact_body(item)["operation"] == "rewrite"
                ),
            ),
        )
        _retry_pending(executor, output)
        outputs.append(output)
        try:
            choice: list[dict[str, object]] = [
                {"kind": "adapted", "identity": output.artifact_id, "text": generated_text(output)}
            ]
            require(
                len(format_injection(choice).encode()) <= policy.max_injection_bytes,
                "Adapted Skill exceeds injection budget",
            )
            selected = choice
            adapted = True
            decisions.append(_decision(policy, output, "adapt", "succeeded"))
        except ContractError:
            executor.reject_result(output, reason="invalid_adaptation")
            effective_mode = "raw"
            decisions.append(
                _decision(
                    policy,
                    output,
                    "adapt",
                    "failed_or_oversize_raw_fallback",
                    validation_error="invalid_adaptation",
                    validation_phase="injection_budget",
                )
            )
    elif policy.mode == "adapt":
        effective_mode = "experience"
        decisions.append({"stage": "adapt", "status": "skipped_no_published_skill"})
    if not adapted:
        # Whole entries, deterministic Experience priority, no unreported text truncation.
        for item in raw:
            try:
                fits = (
                    len(format_injection([*selected, item]).encode()) <= policy.max_injection_bytes
                )
            except ContractError:
                fits = False
            if fits:
                selected.append(item)
            else:
                omitted.append(
                    {
                        "kind": item["kind"],
                        "identity": item["identity"],
                        "reason": "injection_budget",
                    }
                )
    hit_ids = {item["revision_id"] for item in retrieved}
    snapshot_reference = {
        "plan_artifact_id": plan.artifact_id,
        "experience_snapshot": {
            "store_id": str(snapshot.store_id),
            "snapshot_id": snapshot.snapshot_id,
            "entry_count": len(snapshot.entries),
            "retrieved_entries": [
                to_data(entry) for entry in snapshot.entries if str(entry.revision_id) in hit_ids
            ],
        },
        "skill_binding": plan_data["skill_binding"],
        "capture_semantics": plan_data["capture_semantics"],
    }
    reading = make_artifact(
        "reading",
        {
            "run_id": str(context.run_id),
            "context_sha256": digest(context),
            "task": to_data(context.input),
            # The complete membership manifest remains in the parent plan. Keep
            # actual hit publication references in the actor's portable copy.
            "snapshot": snapshot_reference,
            "mode": policy.mode,
            "effective_mode": effective_mode,
            "policy": to_data(policy),
            "queries": list(queries) if use_experience else [],
            "retrieved": retrieved,
            "adaptation_inputs": adaptation_inputs,
            "selected": selected,
            "omitted": omitted,
            "injection_text": format_injection(selected),
            "max_injection_bytes": policy.max_injection_bytes,
            "selection_policy": "experience-first-whole-items/v1",
            "decisions": decisions,
            "index_observation": index_observation,
            "retrieval_observation": retrieval_observation,
            "exposure_semantics": "selection-only-until-runtime-request-outcome",
        },
        (
            plan.artifact_id,
            *((selection.artifact_id,) if selection else ()),
            *(item.artifact_id for item in outputs),
        ),
    )
    learning.put(reading)
    return learning.bind(uuid5(operation_id, "result"), reading.artifact_id)
