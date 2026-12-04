"""Sample-scoped textual accumulation from canonical rollouts, without publication."""

import asyncio
import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID, uuid5

from insrc.domain.codec import ContractError, from_data, require, strict_json, to_data
from insrc.domain.contracts import ArtifactRef, RunStarted
from insrc.domain.model_io import RunStartedKnowledge
from insrc.durable.contracts import DurableEvent
from insrc.durable.storage_support import StoreError
from insrc.durable.store import RuntimeStore
from insrc.knowledge.contracts import (
    KnowledgeSnapshot,
    Producer,
    SnapshotEntry,
    canonical,
    digest,
    snapshot_digest,
)
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.caption_cache import (
    CAPTION_CACHE_PROFILE,
    caption_cache_key,
    validate_caption_cache_profile,
)
from insrc.learning.contracts import (
    KnowledgeArtifact,
    LearningContract,
    artifact_body,
    make_artifact,
)
from insrc.learning.contracts import SampleFeedback as SampleFeedback
from insrc.learning.experience import (
    CRITIQUE_REFERENCE_PROFILE,
    CRITIQUE_REFERENCE_PROFILES,
    MAX_CRITIQUE_BYTES,
    normalize_operations,
    persist_candidates,
    validate_experience_references,
)
from insrc.learning.generation import (
    ACCUMULATION_PROMPT_VERSION,
    ACCUMULATION_PROMPTS,
    GenerationBudget,
    GenerationScope,
    TextExecutor,
    TextGateway,
    gateway_prompt_text,
    gateway_prompt_version,
    generated_text,
)
from insrc.learning.generation_correction import GenerationCorrectionPolicy
from insrc.learning.output_protocol import validate_output_profile
from insrc.learning.production import (
    SkillPolicy,
    SkillSample,
    _sample_inputs,
    materialize_evidence,
    produce_skill,
)
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.runtime import freeze_trajectory, knowledge_usage, load_reading
from insrc.learning.store import LearningStore
from insrc.learning.training_feedback import group_rollout_feedback, materialize_rollout_feedback

_ACTIVE: set[tuple[UUID, UUID]] = set()
_LOCK = threading.RLock()


@dataclass(frozen=True, kw_only=True)
class AccumulationPolicy(LearningContract):
    workers: int = 1
    max_images_per_sample: int = 32
    produce_skill: bool = True
    experience_budget: GenerationBudget = GenerationBudget(
        max_calls=16, max_reserved_output_tokens=65536
    )
    skill_budget: GenerationBudget = GenerationBudget()
    caption_budget: GenerationBudget | None = None
    total_budget: GenerationBudget | None = None
    skill_policy: SkillPolicy = SkillPolicy()

    def validate(self) -> None:
        require(1 <= self.workers <= 8, "Accumulation worker limit")  # INSRC自身工程设计
        require(
            1 <= self.max_images_per_sample <= 64, "Accumulation image limit"
        )  # INSRC自身工程设计


def validate_caption_observer_timeout(value: float | None, policy: AccumulationPolicy) -> None:
    """An explicit observer execution limit never opts into a hard caption budget."""
    if value is not None:
        require(
            type(value) in (int, float) and 1 <= value <= 300 and math.isfinite(value),
            "Caption observer timeout bound",
        )
        require(
            policy.caption_budget is None, "Caption observer timeout conflicts with hard budget"
        )


def _sources(
    knowledge: KnowledgeStore,
    learning: LearningStore,
    sample: SkillSample,
    runtimes: Mapping[UUID, RuntimeStore],
) -> dict[str, Any]:
    trajectories = [learning.artifact(x) for x in sample.trajectory_ids]
    image_contexts: list[dict[str, Any]] = []
    originals: list[dict[str, Any]] = []
    originals_by_run: dict[str, list[dict[str, Any]]] = {}
    used: dict[str, dict[str, Any]] = {}
    entries: dict[UUID, SnapshotEntry] = {}
    readings: list[str] = []
    observations: list[dict[str, Any]] = []
    exposure_contexts: list[dict[str, Any]] = []
    for trajectory in trajectories:
        body = artifact_body(trajectory)
        first = from_data(body["events"][0], DurableEvent).fact.payload
        require(isinstance(first, RunStarted), "Missing task context")
        if not isinstance(first, RunStarted):
            raise ContractError("Missing task context")
        run_id = first.context.run_id
        runtime = runtimes.get(run_id)
        if runtime is not None:
            require(freeze_trajectory(runtime, run_id) == trajectory, "Runtime/trajectory mismatch")
        original = [to_data(x) for x in first.context.input.images]
        if not originals_by_run:
            originals = original
        originals_by_run[str(run_id)] = original
        for encoded in body["artifact_refs"]:
            ref = from_data(encoded, ArtifactRef)
            if ref.media_type.startswith("image/"):
                image_contexts.append(
                    {
                        "target": encoded,
                        "trajectory_id": trajectory.artifact_id,
                    }
                )
        if not isinstance(first, RunStartedKnowledge):
            continue
        require(runtime is not None, "Runtime required to verify actual reading exposure")
        if runtime is None:
            raise ContractError("Missing runtime")
        reading = load_reading(runtime, first.context, first.reading)
        require(
            learning.artifact(reading.artifact.artifact_id) == reading.artifact,
            "Reading provenance missing from learning store",
        )
        readings.append(reading.artifact.artifact_id)
        audit = knowledge_usage(runtime, run_id)
        observations.append(audit)
        exposed = {item for action in audit["actions"] for item in action["exposed_ids"]}
        selected = reading.body["selected"]
        exposed_selected = [x for x in selected if x["kind"] + "/" + x["identity"] in exposed]
        adapted_exposed = any(x["kind"] == "adapted" for x in exposed_selected)
        exposure_contexts.append(
            {
                "run_id": str(run_id),
                "trajectory_id": trajectory.artifact_id,
                "reading_id": reading.artifact.artifact_id,
                "exposed_selected": exposed_selected,
                "adaptation_inputs": reading.body["adaptation_inputs"] if adapted_exposed else [],
            }
        )
        actual = [
            (x, "direct_selection") for x in selected if "experience/" + x["identity"] in exposed
        ]
        if adapted_exposed:
            actual.extend(
                (x, "adaptation_source")
                for x in reading.body["adaptation_inputs"]
                if x["kind"] == "experience"
            )
        snapshot_ref = reading.body["snapshot"]["experience_snapshot"]
        require(snapshot_ref["store_id"] == str(knowledge.store_id), "Foreign exposure library")
        by_id = {
            x["revision_id"]: from_data(x, SnapshotEntry) for x in snapshot_ref["retrieved_entries"]
        }
        for item, role in actual:
            rid = item["identity"]
            require(rid in by_id, "Used Experience missing snapshot qualification")
            entry = by_id[rid]
            revision = knowledge.revision(entry.revision_id)
            require(digest(revision) == entry.revision_sha256, "Experience source digest mismatch")
            old = entries.get(entry.experience_id)
            require(
                old is None or old.revision_id == entry.revision_id,
                "Conflicting historical versions in one sample",
            )
            entries.setdefault(entry.experience_id, entry)
            record = used.setdefault(
                rid,
                {
                    "revision_id": rid,
                    "text": revision.text,
                    "text_role": "canonical_revision",
                    "roles": [],
                    "appearances": [],
                },
            )
            if role not in record["roles"]:
                record["roles"].append(role)
            record["appearances"].append(
                {
                    "run_id": str(run_id),
                    "trajectory_id": trajectory.artifact_id,
                    "reading_id": reading.artifact.artifact_id,
                    "role": role,
                }
            )
    members = tuple(sorted(entries.values(), key=lambda x: str(x.experience_id)))
    snapshot = KnowledgeSnapshot(
        store_id=knowledge.store_id,
        entries=members,
        snapshot_id=snapshot_digest(knowledge.store_id, members),
    )
    return {
        "images": image_contexts,
        "originals": originals,
        "originals_by_run": originals_by_run,
        "used_experiences": list(used.values()),
        "snapshot": to_data(snapshot),
        "readings": list(dict.fromkeys(readings)),
        "exposure": observations,
        "exposure_contexts": exposure_contexts,
    }


def _critique_structure(text: str) -> None:
    value = strict_json(text, MAX_CRITIQUE_BYTES)
    operations = value.get("operations") if type(value) is dict else value
    if not isinstance(operations, list):
        raise ContractError("Invalid critique JSON structure")
    require(all(type(item) is dict for item in operations), "Invalid critique operation shape")


def _critique_correction(
    source: dict[str, Any], profile: str = CRITIQUE_REFERENCE_PROFILE
) -> GenerationCorrectionPolicy:
    require(profile in CRITIQUE_REFERENCE_PROFILES, "Unknown critique reference profile")
    snapshot = from_data(source["snapshot"], KnowledgeSnapshot)
    skill_ids = {
        item["identity"]
        for exposure in source["exposure_contexts"]
        for item in (*exposure["exposed_selected"], *exposure["adaptation_inputs"])
        if item["kind"] == "skill"
    }
    return GenerationCorrectionPolicy(
        profile=profile,
        context_json=canonical(
            {
                "snapshot_id": snapshot.snapshot_id,
                "allowed_experience_revision_ids": sorted(
                    str(entry.revision_id) for entry in snapshot.entries
                ),
                "exposed_skill_revision_ids": sorted(skill_ids),
            }
        ),
    )


async def accumulate(
    knowledge: KnowledgeStore,
    learning: LearningStore,
    operation_id: UUID,
    samples: tuple[SkillSample, ...],
    *,
    gateway: TextGateway,
    created_at: datetime,
    caption_gateway: TextGateway | None = None,
    runtimes: Mapping[UUID, RuntimeStore] | None = None,
    feedback: tuple[SampleFeedback, ...] = (),
    rollout_feedback_ids: tuple[str, ...] = (),
    policy: AccumulationPolicy | None = None,
    output_profile: str | None = None,
    retry_policy: LearningRetryPolicy | None = None,
    caption_observer_timeout_seconds: float | None = None,
    critique_reference_profile: str | None = None,
    skill_build_profile: str | None = None,
    caption_cache_profile: str | None = None,
) -> KnowledgeArtifact:
    """One fixed job: caption siblings, per-sample summary/critique, independent SOPs."""
    validate_output_profile(output_profile)
    validate_caption_cache_profile(caption_cache_profile)
    require(
        critique_reference_profile in {None, *CRITIQUE_REFERENCE_PROFILES},
        "Unknown critique reference profile",
    )
    require(
        critique_reference_profile is None or retry_policy is not None,
        "Critique reference correction requires the existing retry policy",
    )
    policy = policy or AccumulationPolicy()
    from insrc.learning.global_skill import SKILL_BUILD_PROFILE

    require(skill_build_profile in {None, SKILL_BUILD_PROFILE}, "Unknown Skill build profile")
    require(skill_build_profile is None or policy.produce_skill, "Post-training Skill is disabled")
    validate_caption_observer_timeout(caption_observer_timeout_seconds, policy)
    require(
        isinstance(operation_id, UUID) and operation_id.int != 0, "Invalid accumulation operation"
    )
    key = (learning.store_id, operation_id)
    with _LOCK:
        if key in _ACTIVE:
            raise StoreError("accumulation_already_active")
        require(sum(x[0] == learning.store_id for x in _ACTIVE) < 8, "Accumulation job limit")
        _ACTIVE.add(key)
    try:
        return await _accumulate(
            knowledge,
            learning,
            operation_id,
            samples,
            gateway=gateway,
            caption_gateway=caption_gateway,
            created_at=created_at,
            runtimes=runtimes or {},
            feedback=feedback,
            rollout_feedback_ids=rollout_feedback_ids,
            policy=policy,
            output_profile=output_profile,
            retry_policy=retry_policy,
            caption_observer_timeout_seconds=caption_observer_timeout_seconds,
            critique_reference_profile=critique_reference_profile,
            skill_build_profile=skill_build_profile,
            caption_cache_profile=caption_cache_profile,
        )
    finally:
        with _LOCK:
            _ACTIVE.remove(key)


async def _accumulate(
    knowledge: KnowledgeStore,
    learning: LearningStore,
    operation_id: UUID,
    samples: tuple[SkillSample, ...],
    *,
    gateway: TextGateway,
    caption_gateway: TextGateway | None,
    created_at: datetime,
    runtimes: Mapping[UUID, RuntimeStore],
    feedback: tuple[SampleFeedback, ...],
    rollout_feedback_ids: tuple[str, ...],
    policy: AccumulationPolicy,
    output_profile: str | None,
    retry_policy: LearningRetryPolicy | None,
    caption_observer_timeout_seconds: float | None,
    critique_reference_profile: str | None,
    skill_build_profile: str | None,
    caption_cache_profile: str | None = None,
) -> KnowledgeArtifact:
    validate_caption_cache_profile(caption_cache_profile)
    require(learning.knowledge_store_id == knowledge.store_id, "Foreign knowledge library")
    require(created_at.utcoffset() is not None, "Timezone-aware accumulation timestamp")
    groups = _sample_inputs(learning, (), samples)
    require(bool(groups), "Accumulation requires samples")
    require(
        len({x.external_task_id for x in feedback}) == len(feedback), "Duplicate sample feedback"
    )
    require(
        {x.external_task_id for x in feedback} <= {x.external_task_id for x in samples},
        "Foreign feedback",
    )
    rollout_feedback = group_rollout_feedback(
        learning, rollout_feedback_ids, tuple(t for group in groups for t in group.trajectories)
    )
    for item in feedback:
        if item.role == "training_reference":
            for feedback_id in rollout_feedback.get(item.external_task_id, []):
                reference = artifact_body(learning.artifact(feedback_id))["reference"]
                require(
                    reference is None or reference == to_data(item),
                    "Conflicting training reference",
                )
    request = make_artifact(
        "accumulation-input",
        {
            "samples": [to_data(x) for x in samples],
            "feedback": [to_data(x) for x in feedback],
            **(
                {"rollout_feedback_ids": list(rollout_feedback_ids)} if rollout_feedback_ids else {}
            ),
            "policy": to_data(policy),
            **({"skill_build_profile": skill_build_profile} if skill_build_profile else {}),
            **(
                {"caption_cache_profile": caption_cache_profile}
                if caption_cache_profile is not None
                else {}
            ),
            **(
                {"caption_observer_timeout_seconds": caption_observer_timeout_seconds}
                if caption_observer_timeout_seconds is not None
                else {}
            ),
            **({"retry_policy": to_data(retry_policy)} if retry_policy else {}),
            **({"output_profile": output_profile} if output_profile else {}),
            **(
                {"critique_reference_profile": critique_reference_profile}
                if critique_reference_profile
                else {}
            ),
            "gateway": gateway.identity,
            "caption_gateway": caption_gateway.identity if caption_gateway else None,
            "prompt_version": gateway_prompt_version(gateway, "summary")
            if callable(getattr(gateway, "prompt_version", None))
            else ACCUMULATION_PROMPT_VERSION,
            "prompts_sha256": digest(
                {
                    key: gateway_prompt_text(gateway, key)
                    if key in {"summary", "critique"}
                    else value
                    for key, value in ACCUMULATION_PROMPTS.items()
                }
            ),
            "created_at": created_at.isoformat(),
            "knowledge_store_id": str(knowledge.store_id),
        },
        (*tuple(t for x in samples for t in x.trajectory_ids), *rollout_feedback_ids),
    )
    learning.put(request)
    learning.bind(uuid5(operation_id, "input"), request.artifact_id)
    saved = learning.binding(uuid5(operation_id, "result"))
    if saved is not None:
        return saved
    plan = learning.binding(uuid5(operation_id, "plan"))
    if plan is None:
        sources = {x.external_task_id: _sources(knowledge, learning, x, runtimes) for x in samples}
        require(
            all(
                len(x["images"]) <= policy.max_images_per_sample and len(x["originals"]) <= 16
                for x in sources.values()
            ),
            "Sample image budget exceeded",
        )
        require(
            all(
                1
                + sum(
                    ref != image["target"]
                    for ref in source["originals_by_run"][image["target"]["run_id"]]
                )
                <= 16
                for source in sources.values()
                for image in source["images"]
            ),
            "Caption target and original context exceed image limit",
        )
        require(
            caption_gateway is not None or all(not x["images"] for x in sources.values()),
            "Image accumulation requires caption gateway",
        )
        plan = make_artifact(
            "accumulation-plan",
            {"sources": sources},
            (
                request.artifact_id,
                *dict.fromkeys(r for x in sources.values() for r in x["readings"]),
            ),
        )
        learning.put(plan)
        learning.bind(uuid5(operation_id, "plan"), plan.artifact_id)
    sources = artifact_body(plan)["sources"]
    root = GenerationScope(learning, uuid5(operation_id, "budget"), policy.total_budget)
    exp_parent = GenerationScope(
        learning,
        uuid5(operation_id, "experience-budget"),
        policy.experience_budget,
        parent=root,
        category="experience",
    )
    caption = TextExecutor(
        learning,
        caption_gateway or gateway,
        uuid5(operation_id, "caption-budget"),
        policy.caption_budget
        or GenerationBudget(
            max_local_attempts=512,
            timeout_seconds=caption_observer_timeout_seconds
            if caption_observer_timeout_seconds is not None
            else GenerationBudget().timeout_seconds,
        ),
        parent=root,
        observe_only=policy.caption_budget is None,
        category="caption",
        retry_policy=retry_policy,
    )
    skill_executor = TextExecutor(
        learning,
        gateway,
        uuid5(operation_id, "skill-budget"),
        policy.skill_budget,
        parent=root,
        category="skill",
        retry_policy=retry_policy,
    )
    semaphore = asyncio.Semaphore(policy.workers)

    async def one(index: int) -> dict[str, Any]:
        async with semaphore:
            group = groups[index]
            sample = group.sample
            namespace = uuid5(operation_id, "sample/" + sample.external_task_id)
            source = sources[sample.external_task_id]
            captions = []
            caption_deferred = False
            caption_failed = False
            active_caption_gateway = caption.gateway_for("caption")
            for i, image in enumerate(source["images"]):
                question_text = str(artifact_body(group.trajectories[0])["task"]["text"])
                caption_image_refs = [
                    image["target"],
                    *[
                        x
                        for x in source["originals_by_run"][image["target"]["run_id"]]
                        if x != image["target"]
                    ],
                ]
                cache_key = (
                    caption_cache_key(
                        question=question_text,
                        image_refs=caption_image_refs,
                        gateway=active_caption_gateway,
                        prompt_version=gateway_prompt_version(active_caption_gateway, "caption"),
                        prompt_sha256=digest(
                            gateway_prompt_text(active_caption_gateway, "caption")
                        ),
                        output_limit=caption.output_limit("caption"),
                    )
                    if caption_cache_profile == CAPTION_CACHE_PROFILE
                    else None
                )
                output = await caption.try_run(
                    uuid5(namespace, f"caption/{i}"),
                    "caption",
                    {
                        "question": question_text,
                        "image_refs": caption_image_refs,
                        "trajectory_id": image["trajectory_id"],
                    },
                    parents=(image["trajectory_id"],),
                    cache_key=cache_key,
                )
                state = artifact_body(output)["status"]
                caption_deferred |= state == "deferred"
                caption_failed |= state not in {"succeeded", "deferred"}
                captions.append(
                    {
                        "ref": image["target"],
                        "output_id": output.artifact_id,
                        "status": state,
                    }
                )
            if caption_deferred:
                return {
                    "sample_id": sample.external_task_id,
                    "status": "deferred",
                    "stage": "caption",
                    "evidence_id": None,
                    "candidate_ids": [],
                    "output_ids": [x["output_id"] for x in captions],
                }
            evidence = make_artifact(
                "accumulation-evidence",
                {
                    "sample": to_data(sample),
                    "task_identity": group.task_identity,
                    "captions": captions,
                    "feedback": [
                        to_data(x)
                        for x in feedback
                        if x.external_task_id == sample.external_task_id
                    ],
                    **(
                        {"rollout_feedback_ids": rollout_feedback[sample.external_task_id]}
                        if sample.external_task_id in rollout_feedback
                        else {}
                    ),
                },
                (
                    *sample.trajectory_ids,
                    *dict.fromkeys(x["output_id"] for x in captions),
                    *rollout_feedback.get(sample.external_task_id, []),
                ),
            )
            learning.put(evidence)
            retry_attempts = retry_policy.max_attempts if retry_policy else 1
            executor = TextExecutor(
                learning,
                gateway,
                uuid5(namespace, "experience-budget"),
                GenerationBudget(  # 此处预算均为INSRC工程设计
                    max_calls=2 * retry_attempts,
                    max_input_bytes=512 * 1024 * retry_attempts,
                    max_reserved_output_tokens=65536 * retry_attempts,
                    max_local_attempts=2 * retry_attempts,
                    timeout_seconds=policy.experience_budget.timeout_seconds,
                ),
                parent=exp_parent,
                category="sample-experience",
                retry_policy=retry_policy,
            )
            record: dict[str, Any] = {
                "sample_id": sample.external_task_id,
                "status": "failed" if caption_failed else "completed",
                "stage": "caption" if caption_failed else "critique",
                "evidence_id": evidence.artifact_id,
                "candidate_ids": [],
                "output_ids": [x["output_id"] for x in captions],
            }
            if caption_failed:
                return record
            correction_policy = None
            if critique_reference_profile:
                try:
                    correction_policy = _critique_correction(
                        source, profile=critique_reference_profile
                    )
                except ContractError:
                    record.update(
                        status="failed",
                        stage="critique_reference_context",
                        error_code="invalid_or_oversized_reference_context",
                    )
                    return record
            summary = await executor.try_run(
                uuid5(namespace, "summary"),
                "summary",
                {
                    "trajectories": [artifact_body(x) for x in group.trajectories],
                    "evidence": materialize_evidence(learning, evidence),
                    "image_refs": source["originals"],
                },
                parents=(evidence.artifact_id,),
                holdback_calls=1 if retry_policy else 0,
                holdback_output_tokens=executor.output_limit("critique") if retry_policy else 0,
            )
            record["output_ids"].append(summary.artifact_id)
            state = artifact_body(summary)["status"]
            if state != "succeeded":
                record.update(
                    status="deferred" if state == "deferred" else "failed", stage="summary"
                )
                return record
            critique = await executor.try_run(
                uuid5(namespace, "critique"),
                "critique",
                {
                    "summary": generated_text(summary),
                    "sample_id": sample.external_task_id,
                    "feedback": artifact_body(evidence)["feedback"],
                    **(
                        {
                            "rollout_feedback": materialize_rollout_feedback(
                                learning, rollout_feedback[sample.external_task_id]
                            ),
                            "training_references": materialize_evidence(learning, evidence)[
                                "training_references"
                            ],
                        }
                        if sample.external_task_id in rollout_feedback
                        else {}
                    ),
                    "experiences": source["used_experiences"],
                    "exposure_contexts": source["exposure_contexts"],
                    "image_refs": source["originals"],
                },
                parents=(summary.artifact_id, plan.artifact_id),
                validator=(
                    lambda text: validate_experience_references(
                        text,
                        snapshot=from_data(source["snapshot"], KnowledgeSnapshot),
                        output_profile=output_profile,
                    )
                )
                if correction_policy
                else _critique_structure,
                validator_identity=critique_reference_profile
                if critique_reference_profile and correction_policy
                else "critique-json-structure/v1",
                correction_policy=correction_policy,
            )
            record["output_ids"].append(critique.artifact_id)
            state = artifact_body(critique)["status"]
            if state != "succeeded":
                record.update(status="deferred" if state == "deferred" else "failed")
                return record
            try:
                operations = normalize_operations(
                    generated_text(critique),
                    snapshot=from_data(source["snapshot"], KnowledgeSnapshot),
                    parents=(critique.artifact_id, evidence.artifact_id),
                    output_profile=output_profile,
                )
                learning.put(operations)
                candidates = persist_candidates(
                    knowledge,
                    learning,
                    uuid5(namespace, "candidates"),
                    operations,
                    source_event_refs=tuple(
                        UUID(artifact_body(x)["final_commit_event_id"]) for x in group.trajectories
                    ),
                    producer=Producer(kind="text-accumulation", version=gateway.identity),
                    created_at=created_at,
                )
            except ContractError:
                executor.reject_result(critique, reason="invalid_experience_operations")
                record.update(status="failed", stage="normalization")
                return record
            record["operations_id"] = operations.artifact_id
            record["candidate_ids"] = [str(x.revision_id) for x in candidates]
            receipt = learning.binding(
                uuid5(uuid5(namespace, "candidates"), "experience-candidates/result")
            )
            if receipt is not None:
                record["candidate_result_id"] = receipt.artifact_id
            return record

    tasks = [asyncio.create_task(one(i)) for i in range(len(groups))]
    try:
        records = await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    skill = None
    if policy.produce_skill and not skill_build_profile and all(x["evidence_id"] for x in records):
        skill = await produce_skill(
            learning,
            skill_executor,
            uuid5(operation_id, "skill"),
            samples=samples,
            created_at=created_at,
            policy=policy.skill_policy,
            evidence_ids={x["sample_id"]: x["evidence_id"] for x in records},
            output_profile=output_profile,
        )
    deferred = any(x["status"] == "deferred" for x in records) or (
        skill is not None and artifact_body(skill)["status"] == "deferred"
    )
    failed = any(x["status"] == "failed" for x in records) or (
        skill is not None and artifact_body(skill)["status"] == "failed"
    )
    record_ids = []
    for record in records:
        parents = list(record["output_ids"])
        for key in ("evidence_id", "operations_id", "candidate_result_id"):
            if record.get(key):
                parents.append(record[key])
        unit = learning.put(
            make_artifact("sample-accumulation", record, tuple(dict.fromkeys(parents)))
        )
        record_ids.append(unit.artifact_id)
    skill_source = None
    if skill_build_profile and not deferred:
        from insrc.learning.global_skill import stage_skill_sources

        skill_source = learning.put(
            stage_skill_sources(learning, request, operation_id, samples, tuple(record_ids))
        )
    result = make_artifact(
        "accumulation",
        {
            "operation_id": str(operation_id),
            "status": "deferred" if deferred else "partial" if failed else "completed",
            "samples": records,
            "skill_result_id": skill.artifact_id if skill else None,
            **(
                {
                    "skill_source_id": skill_source.artifact_id if skill_source else None,
                    "skill_build_stage": "scheduled-after-all-batches",
                }
                if skill_build_profile
                else {}
            ),
            "usage": {
                "job": root.usage(),
                "experience": exp_parent.usage(),
                "caption": caption.scope.usage(),
                "skill": skill_executor.scope.usage(),
            },
            "publication": "candidates-only",
            "semantic_quality_verified": False,
        },
        (
            plan.artifact_id,
            *record_ids,
            *((skill.artifact_id,) if skill else ()),
            *((skill_source.artifact_id,) if skill_source else ()),
        ),
    )
    learning.put(result)
    return result if deferred else learning.bind(uuid5(operation_id, "result"), result.artifact_id)
