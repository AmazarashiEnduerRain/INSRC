"""Frozen trajectories -> SOPs -> global merge/refine candidate, with explicit publication."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID, uuid5

from insrc.domain.codec import ContractError, from_data, require, strict_json, to_data
from insrc.domain.contracts import RunStarted
from insrc.domain.hashing import sha256_text
from insrc.durable.contracts import DurableEvent
from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import ExpectedTransition, MutationKind, digest
from insrc.learning.contracts import (
    KnowledgeArtifact,
    LearningContract,
    SampleFeedback,
    artifact_body,
    make_artifact,
    sha,
)
from insrc.learning.generation import PROMPT_VERSION, GenerationBudget, TextExecutor, generated_text
from insrc.learning.output_protocol import OUTPUT_PROFILE, validate_output_profile
from insrc.learning.runtime import validate_trajectory
from insrc.learning.skills import SkillBinding, SkillCommand, SkillReceipt, SkillRevision
from insrc.learning.store import LearningStore
from insrc.learning.training_feedback import group_rollout_feedback, materialize_rollout_feedback


@dataclass(frozen=True, kw_only=True)
class SkillPolicy(LearningContract):
    refine_enabled: bool = True
    refine_min_words: int = 1000
    final_batch: bool = False
    force_refine: bool = False
    required_fragments: tuple[str, ...] = ()

    def validate(self) -> None:
        require(1 <= self.refine_min_words <= 10000, "Skill refine threshold")
        require(not self.force_refine or self.refine_enabled, "Forced refine must be enabled")
        require(
            len(self.required_fragments) <= 32
            and all(0 < len(item.encode()) <= 1024 for item in self.required_fragments),
            "Skill validation fragment limit",
        )


@dataclass(frozen=True, kw_only=True)
class SkillSample(LearningContract):
    """An explicit sample whose completed rollouts contribute one single-task SOP."""

    external_task_id: str
    trajectory_ids: tuple[str, ...]

    def validate(self) -> None:
        require(
            bool(self.external_task_id.strip())
            and len(self.external_task_id.encode("utf-8")) <= 2048,
            "Invalid Skill sample identity",
        )
        require(
            1 <= len(self.trajectory_ids) <= 8
            and len(set(self.trajectory_ids)) == len(self.trajectory_ids),
            "Skill sample rollout limit or duplicate",
        )
        for item in self.trajectory_ids:
            sha(item)


@dataclass(frozen=True)
class _SampleInput:
    sample: SkillSample
    trajectories: tuple[KnowledgeArtifact, ...]
    task_identity: str


def _trajectory_task(trajectory: KnowledgeArtifact) -> tuple[str, str, str]:
    validate_trajectory(trajectory)
    body = artifact_body(trajectory)
    first = from_data(body["events"][0], DurableEvent).fact.payload
    require(isinstance(first, RunStarted), "Trajectory has no canonical task")
    if not isinstance(first, RunStarted):
        raise ContractError("Trajectory has no canonical task")
    context = first.context
    # Per-run message/artifact IDs differ across rollouts. Ordered image content
    # and the declared task ID must still describe precisely the same input.
    identity = digest(
        {
            "external_task_id": context.external_task_id,
            "text": context.input.text,
            "images": [
                {
                    "sha256": image.sha256,
                    "media_type": image.media_type,
                    "byte_size": image.byte_size,
                    "width": image.width,
                    "height": image.height,
                }
                for image in context.input.images
            ],
        }
    )
    return context.external_task_id, identity, str(context.run_id)


def _sample_inputs(
    store: LearningStore,
    trajectory_ids: tuple[str, ...],  # 兼容设计，后续考虑删除
    samples: tuple[SkillSample, ...] | None,
    *,
    max_samples: int = 8,
) -> tuple[_SampleInput, ...]:
    require(type(trajectory_ids) is tuple, "Immutable trajectory IDs required")
    if samples is None:  # 兼容的处理分支
        require(len(trajectory_ids) <= 1, "Multiple trajectories require explicit sample groups")
        if not trajectory_ids:
            return ()
        task_id, _, _ = _trajectory_task(store.artifact(trajectory_ids[0]))
        samples = (SkillSample(external_task_id=task_id, trajectory_ids=trajectory_ids),)
    else:
        require(not trajectory_ids, "Use either trajectory IDs or explicit sample groups")
        require(type(samples) is tuple, "Immutable Skill sample groups required")
    require(type(max_samples) is int and 1 <= max_samples <= 128, "Skill sample capacity")
    require(len(samples) <= max_samples, "Skill sample batch limit")
    result: list[_SampleInput] = []
    sample_ids: set[str] = set()
    sources: set[str] = set()
    runs: set[str] = set()
    for sample in samples:
        sample = from_data(to_data(sample), SkillSample)
        require(sample.external_task_id not in sample_ids, "Duplicate Skill sample identity")
        trajectories = tuple(store.artifact(item) for item in sample.trajectory_ids)
        identities: set[str] = set()
        for trajectory in trajectories:
            task_id, identity, run_id = _trajectory_task(trajectory)
            require(task_id == sample.external_task_id, "Skill sample task identity mismatch")
            require(
                trajectory.artifact_id not in sources and run_id not in runs,
                "Duplicate Skill rollout source",
            )
            sources.add(trajectory.artifact_id)
            runs.add(run_id)
            identities.add(identity)
        require(len(identities) == 1, "Skill sample contains different task inputs")
        result.append(_SampleInput(sample, trajectories, identities.pop()))
        sample_ids.add(sample.external_task_id)
    return tuple(result)


# 兼容函数，后续可以考虑删除
def _legacy_result(
    store: LearningStore,
    executor: TextExecutor,
    operation_id: UUID,
    trajectory_ids: tuple[str, ...],
    samples: tuple[SkillSample, ...] | None,
    created_at: datetime,
    policy: SkillPolicy,
) -> KnowledgeArtifact | None:
    old = store.binding(uuid5(operation_id, "input"))
    if old is None or "version" in artifact_body(old):
        return None
    require(samples is None, "Legacy production cannot change sample grouping")
    require(not executor.gateways, "Legacy production gateway mapping changed")
    old_model = artifact_body(old)["model"]
    require(
        isinstance(old_model, str)
        and old_model in {executor.gateway_for("extract").identity, executor.legacy_identity},
        "Legacy production model changed",
    )
    expected = make_artifact(
        "skill-production-input",
        {
            "trajectories": list(trajectory_ids),
            "policy": to_data(policy),
            "created_at": created_at.isoformat(),
            "model": old_model,
            "scope_id": str(executor.scope_id),
        },
        trajectory_ids,
    )
    require(old == expected, "Legacy production input changed")
    result = store.binding(uuid5(operation_id, "result"))
    if result is None:
        raise StoreError("legacy_production_incomplete")
    require(
        result.kind == "skill-production"
        and artifact_body(result)["operation_id"] == str(operation_id),
        "Legacy production result mismatch",
    )
    return result


def valid_sop(
    text: str, fragments: tuple[str, ...] = (), *, output_profile: str | None = None
) -> bool:
    validate_output_profile(output_profile)
    if (
        not text.strip()
        or len(text.encode()) > 32768
        or not all(item in text for item in fragments)
    ):
        return False
    sections: dict[str, list[str]] = {"# Workflow": [], "# Checks": [], "# Failure cases": []}
    headings = {
        (key.casefold() if output_profile == OUTPUT_PROFILE else key): key for key in sections
    }
    current = None
    fence = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            marker = stripped[:3]
            if fence is None:
                fence = marker
            elif fence == marker:
                fence = None
            continue
        heading = stripped.casefold() if output_profile == OUTPUT_PROFILE else stripped
        if fence is None and heading in headings:
            current = headings[heading]
        elif current is not None and stripped:
            sections[current].append(stripped)
    return fence is None and all(sections.values())


def materialize_evidence(store: LearningStore, evidence: KnowledgeArtifact) -> dict[str, object]:
    """Expand caption references only at the bounded model input boundary."""
    body = artifact_body(evidence)
    extra: dict[str, object] = {}
    if "rollout_feedback_ids" in body:
        feedback_ids = body["rollout_feedback_ids"]
        references = []
        for feedback_id in feedback_ids:
            reference = artifact_body(store.artifact(feedback_id))["reference"]
            if reference is not None and reference not in references:
                references.append(reference)
        extra = {
            "rollout_feedback": materialize_rollout_feedback(store, feedback_ids),
            "training_references": references,
        }
    return {
        **body,
        **extra,
        "captions": [
            {
                **item,
                "text": generated_text(store.artifact(item["output_id"]))
                if item["status"] == "succeeded"
                else None,
            }
            for item in body["captions"]
        ],
    }


def _output_bundle(
    store: LearningStore,
    outputs: list[KnowledgeArtifact],
    plan_id: str,
) -> KnowledgeArtifact:
    """Bounded complete provenance, without putting 128 SOPs plus a plan in one parent list."""
    previous = plan_id
    page = store.artifact(plan_id)
    for offset in range(0, len(outputs), 64):
        ids = tuple(item.artifact_id for item in outputs[offset : offset + 64])
        page = store.put(
            make_artifact(
                "global-skill-output-page",
                {
                    "offset": offset,
                    "output_ids": list(ids),
                },
                tuple(dict.fromkeys((plan_id, previous, *ids))),
            )
        )
        previous = page.artifact_id
    return page


def _physical_image_descriptor(ref: dict[str, Any]) -> tuple[object, ...]:
    """Return physical image identity tuple independent of per-run artifact IDs."""
    return (
        ref.get("sha256"),
        ref.get("media_type"),
        ref.get("byte_size"),
        ref.get("width"),
        ref.get("height"),
    )


def _caption_cache_matches_target(
    store: LearningStore,
    output: KnowledgeArtifact,
    request_body: dict[str, Any],
    target_ref: dict[str, Any],
    trajectory_ids: tuple[str, ...],
) -> bool:
    """Verify authorized content-context/v1 cache reuse provenance for a caption target."""
    source_key = request_body.get("cache_key")
    if type(source_key) is not str or len(source_key) != 64:
        return False
    source_target = strict_json(request_body["inputs_json"])["image_refs"][0]
    if _physical_image_descriptor(source_target) != _physical_image_descriptor(target_ref):
        return False
    for use in store.artifacts("generation-cache-use"):
        use_body = artifact_body(use)
        content_id = use_body.get("content_id")
        if (
            use_body.get("result_id") != output.artifact_id
            or use_body.get("cache_key") != source_key
            or output.artifact_id not in use.parents
            or type(content_id) is not str
            or content_id not in use.parents
        ):
            continue
        content = store.artifact(content_id)
        if content.kind != "generation-content":
            continue
        content_body = artifact_body(content)
        if content_body.get("operation") != "caption":
            continue
        content_inputs = strict_json(content_body["inputs_json"])
        if (
            content_inputs["image_refs"][0] == target_ref
            and content_inputs.get("trajectory_id") in trajectory_ids
        ):
            return True
    return False


async def produce_skill(
    store: LearningStore,
    executor: TextExecutor,
    operation_id: UUID,
    trajectory_ids: tuple[str, ...] = (),
    *,
    created_at: datetime,
    policy: SkillPolicy | None = None,
    samples: tuple[SkillSample, ...] | None = None,
    evidence_ids: dict[str, str] | None = None,
    output_profile: str | None = None,
    global_source_id: str | None = None,
) -> KnowledgeArtifact:
    """One SOP per explicit sample, then one batch merge/refine candidate.

    Terminal sample failures do not discard other samples. Temporary admission
    failures leave the operation resumable, without publishing or creating a revision.
    """
    policy = policy or SkillPolicy()
    if global_source_id is not None:
        from insrc.learning.global_skill import load_global_skill_sources

        expected_samples, expected_evidence = load_global_skill_sources(store, global_source_id)
        require(
            samples == expected_samples
            and evidence_ids == expected_evidence
            and not trajectory_ids,
            "Global Skill inputs differ from frozen sources",
        )
        require(
            not policy.final_batch and not policy.force_refine,
            "Post-training Skill refinement is size-only",
        )
    validate_output_profile(output_profile)
    require(
        isinstance(operation_id, UUID) and operation_id.int != 0, "Invalid production operation"
    )
    require(executor.store is store, "Foreign producer executor")
    require(created_at.utcoffset() is not None, "Producer timestamp must be timezone aware")
    require(not evidence_ids or samples is not None, "Evidence requires explicit samples")
    if output_profile is not None:
        old_input = store.binding(uuid5(operation_id, "input"))
        require(
            old_input is None or "version" in artifact_body(old_input),
            "Legacy production output profile changed",
        )
    legacy = _legacy_result(
        store, executor, operation_id, trajectory_ids, samples, created_at, policy
    )
    if legacy is not None:
        return legacy
    groups = _sample_inputs(
        store, trajectory_ids, samples, max_samples=128 if global_source_id else 8
    )
    evidence_ids = dict(evidence_ids or {})
    require(
        set(evidence_ids) <= {x.sample.external_task_id for x in groups}, "Foreign sample evidence"
    )
    for group in groups:
        if group.sample.external_task_id not in evidence_ids:
            continue
        evidence = store.artifact(evidence_ids[group.sample.external_task_id])
        body = artifact_body(evidence)
        require(
            evidence.kind == "accumulation-evidence"
            and set(body)
            in (
                {"sample", "task_identity", "captions", "feedback"},
                {"sample", "task_identity", "captions", "feedback", "rollout_feedback_ids"},
            )
            and body["sample"] == to_data(group.sample)
            and body["task_identity"] == group.task_identity
            and all(x in evidence.parents for x in group.sample.trajectory_ids),
            "Invalid sample evidence",
        )
        require(
            type(body["feedback"]) is list and len(body["feedback"]) <= 1,
            "Sample feedback limit",
        )
        for encoded in body["feedback"]:
            item = from_data(encoded, SampleFeedback)
            require(item.external_task_id == group.sample.external_task_id, "Foreign feedback")
        if "rollout_feedback_ids" in body:
            require(
                type(body["rollout_feedback_ids"]) is list
                and all(x in evidence.parents for x in body["rollout_feedback_ids"]),
                "Missing rollout feedback provenance",
            )
            group_rollout_feedback(store, tuple(body["rollout_feedback_ids"]), group.trajectories)
            for encoded in body["feedback"]:
                if encoded["role"] == "training_reference":
                    for feedback_id in body["rollout_feedback_ids"]:
                        reference = artifact_body(store.artifact(feedback_id))["reference"]
                        require(
                            reference is None or reference == encoded,
                            "Conflicting training reference",
                        )
        refs = [ref for t in group.trajectories for ref in artifact_body(t)["artifact_refs"]]
        require(
            type(body["captions"]) is list and len(body["captions"]) <= 64, "Caption evidence limit"
        )
        for caption in body["captions"]:
            require(
                type(caption) is dict
                and set(caption) == {"ref", "output_id", "status"}
                and caption["ref"] in refs
                and caption["output_id"] in evidence.parents,
                "Foreign caption evidence",
            )
            output = store.artifact(caption["output_id"])
            value = artifact_body(output)
            require(
                output.kind in {"generation", "generation-rejection"}
                and value.get("operation") == "caption"
                and caption["status"] == value.get("status"),
                "Caption output mismatch",
            )
            if output.kind == "generation":
                request_body = artifact_body(store.artifact(output.parents[0]))
                source_target = strict_json(request_body["inputs_json"])["image_refs"][0]
                require(
                    source_target == caption["ref"]
                    or _caption_cache_matches_target(
                        store,
                        output,
                        request_body,
                        caption["ref"],
                        group.sample.trajectory_ids,
                    ),
                    "Caption target mismatch",
                )
    all_trajectory_ids = tuple(item for group in groups for item in group.sample.trajectory_ids)
    request = make_artifact(
        "skill-production-input",
        {
            "version": "sample-skill-production/v2",
            **({"global_source_id": global_source_id} if global_source_id else {}),
            "samples": [to_data(group.sample) for group in groups],
            "task_identities": [group.task_identity for group in groups],
            "policy": to_data(policy),
            **({"output_profile": output_profile} if output_profile else {}),
            "created_at": created_at.isoformat(),
            "model": executor.identity,
            "scope_id": str(executor.scope_id),
            **({"evidence_ids": evidence_ids} if evidence_ids else {}),
        },
        (global_source_id,) if global_source_id else all_trajectory_ids,
    )
    store.put(request)
    store.bind(uuid5(operation_id, "input"), request.artifact_id)
    saved = store.binding(uuid5(operation_id, "result"))
    if saved is not None:
        return saved
    plan = store.binding(uuid5(operation_id, "plan"))
    if plan is None:
        base = store.binding()
        parents: tuple[str, ...] = (request.artifact_id,)
        if base is not None:
            parents += (store.resolve_binding(base).output_artifact_id,)
        plan = make_artifact(
            "skill-production-plan",
            {"input_id": request.artifact_id, "base": to_data(base) if base else None},
            parents,
        )
        store.put(plan)
        store.bind(uuid5(operation_id, "plan"), plan.artifact_id)
    base_data = artifact_body(plan)["base"]
    base = from_data(base_data, SkillBinding) if base_data is not None else None
    previous = store.resolve_binding(base) if base else None
    old_text = store.text(previous.revision_id) if previous else ""
    outputs: list[KnowledgeArtifact] = []
    sops: list[KnowledgeArtifact] = []
    accepted_trajectories: list[str] = []
    sample_outcomes: list[dict[str, object]] = []
    deferred = False
    failure = None
    required_refine = policy.refine_enabled and (policy.force_refine or policy.final_batch)
    holdback_calls = 1 + int(required_refine)
    holdback_output_tokens = executor.output_limit("merge") + (
        executor.output_limit("refine") if required_refine else 0
    )
    retry_attempts = executor.retry_policy.max_attempts if executor.retry_policy else 1
    for group in groups:
        sample = group.sample
        sample_scope_id = uuid5(operation_id, "sample/" + sample.external_task_id)
        # These are SOP-stage bounds, independent of the aggregate parent's
        # initial quota. Explicit parent extensions must not leave stale copies
        # of that smaller quota embedded in children on resume.
        sample_executor = executor.child(
            sample_scope_id,
            GenerationBudget(
                max_calls=retry_attempts,
                max_input_bytes=retry_attempts * 256 * 1024,
                max_reserved_output_tokens=retry_attempts * executor.output_limit("extract"),
                timeout_seconds=executor.budget.timeout_seconds,
                max_local_attempts=retry_attempts,
            ),
            category="sample-sop",
        )
        sample_input = make_artifact(
            "skill-sample-input",
            {
                "version": "skill-sample/v1",
                "sample": to_data(sample),
                "task_identity": group.task_identity,
                **(
                    {"evidence_id": evidence_ids[sample.external_task_id]}
                    if sample.external_task_id in evidence_ids
                    else {}
                ),
            },
            (
                *sample.trajectory_ids,
                *(
                    (evidence_ids[sample.external_task_id],)
                    if sample.external_task_id in evidence_ids
                    else ()
                ),
            ),
        )
        store.put(sample_input)
        output = await sample_executor.try_run(
            uuid5(sample_scope_id, "extract"),
            "extract",
            {
                "sample_id": sample.external_task_id,
                "task_identity": group.task_identity,
                "trajectories": [artifact_body(item) for item in group.trajectories],
                **(
                    {
                        "evidence": materialize_evidence(
                            store, store.artifact(evidence_ids[sample.external_task_id])
                        )
                    }
                    if sample.external_task_id in evidence_ids
                    else {}
                ),
            },
            parents=(sample_input.artifact_id,),
            holdback_calls=holdback_calls,
            holdback_output_tokens=holdback_output_tokens,
            validator=lambda text: require(
                valid_sop(text, output_profile=output_profile), "Invalid SOP structure"
            ),
            validator_identity="sop-structure/" + (output_profile or "strict/v1"),
        )
        outputs.append(output)
        outcome: dict[str, object] = {
            "sample_id": sample.external_task_id,
            "task_identity": group.task_identity,
            "trajectory_ids": list(sample.trajectory_ids),
            "scope_id": str(sample_scope_id),
            "output_artifact_id": output.artifact_id,
        }
        if artifact_body(output)["status"] == "deferred":
            deferred = True
            outcome.update(status="deferred", failure=artifact_body(output)["error_code"])
            sample_outcomes.append(outcome)
            continue
        try:
            require(
                valid_sop(generated_text(output), output_profile=output_profile),
                "Invalid single-task SOP",
            )
        except ContractError:
            sample_executor.reject_result(output, reason="invalid_sop")
            outcome.update(status="failed", failure="sop_generation_or_validation_failed")
            sample_outcomes.append(outcome)
            continue
        outcome.update(status="succeeded", failure=None)
        sample_outcomes.append(outcome)
        sops.append(output)
        accepted_trajectories.extend(sample.trajectory_ids)
    if deferred:
        failure = "sample_generation_deferred"
    elif groups and not sops:
        failure = "sop_generation_or_validation_failed"
    global_scope_id = uuid5(operation_id, "global-skill")
    global_steps = 1 + int(policy.refine_enabled)
    global_executor = executor.child(
        global_scope_id,
        GenerationBudget(
            max_calls=global_steps * retry_attempts,
            max_input_bytes=global_steps * retry_attempts * 256 * 1024,
            max_reserved_output_tokens=retry_attempts
            * (
                executor.output_limit("merge")
                + (executor.output_limit("refine") if policy.refine_enabled else 0)
            ),
            timeout_seconds=executor.budget.timeout_seconds,
            max_local_attempts=global_steps * retry_attempts,
        ),
        category="batch-global",
    )
    result_output = None
    sop_bundle = (
        _output_bundle(store, sops, plan.artifact_id) if global_source_id and sops else None
    )
    if failure is None and sops:
        inputs: dict[str, object] = {
            "previous_skill": old_text,
            "sops": [generated_text(item) for item in sops],
        }
        result_output = await global_executor.try_run(
            uuid5(operation_id, "merge"),
            "merge",
            inputs,
            parents=(plan.artifact_id, sop_bundle.artifact_id)
            if sop_bundle
            else (plan.artifact_id, *(item.artifact_id for item in sops)),
            holdback_calls=int(required_refine),
            holdback_output_tokens=executor.output_limit("refine") if required_refine else 0,
            validator=lambda text: require(
                valid_sop(text, output_profile=output_profile), "Invalid SOP structure"
            ),
            validator_identity="sop-structure/" + (output_profile or "strict/v1"),
        )
        outputs.append(result_output)
        if artifact_body(result_output)["status"] == "deferred":
            deferred = True
            failure = "merge_generation_deferred"
        else:
            try:
                require(
                    valid_sop(
                        generated_text(result_output),
                        policy.required_fragments,
                        output_profile=output_profile,
                    ),
                    "Invalid merged SOP",
                )
            except ContractError:
                global_executor.reject_result(result_output, reason="invalid_merge")
                failure = "merge_generation_or_validation_failed"
    text = (
        generated_text(result_output) if failure is None and result_output is not None else old_text
    )
    refine = (
        failure is None
        and bool(text)
        and policy.refine_enabled
        and (
            policy.force_refine
            or policy.final_batch
            or (
                len(text.split()) > policy.refine_min_words
                if global_source_id
                else len(text.split()) >= policy.refine_min_words
            )
        )
    )
    if refine:
        parents = (plan.artifact_id,) + ((result_output.artifact_id,) if result_output else ())
        result_output = await global_executor.try_run(
            uuid5(operation_id, "refine"),
            "refine",
            {"skill": text},
            parents=parents,
            validator=lambda text: require(
                valid_sop(text, output_profile=output_profile), "Invalid SOP structure"
            ),
            validator_identity="sop-structure/" + (output_profile or "strict/v1"),
        )
        outputs.append(result_output)
        if artifact_body(result_output)["status"] == "deferred":
            deferred = True
            failure = "refine_generation_deferred"
        else:
            try:
                require(
                    valid_sop(
                        generated_text(result_output),
                        policy.required_fragments,
                        output_profile=output_profile,
                    ),
                    "Invalid refined SOP",
                )
            except ContractError:
                global_executor.reject_result(result_output, reason="invalid_refine")
                failure = "refine_generation_or_validation_failed"
    output_bundle = (
        _output_bundle(store, outputs, plan.artifact_id) if global_source_id and outputs else None
    )
    validation = make_artifact(
        "skill-validation",
        {
            "accepted": failure is None and result_output is not None,
            "method": "structure-and-required-fragments/v2"
            if output_profile
            else "structure-and-required-fragments/v1",
            **({"output_profile": output_profile} if output_profile else {}),
            "required_fragments": list(policy.required_fragments),
            "failure": failure,
            "semantic_quality_verified": False,
        },
        tuple(
            dict.fromkeys(
                (
                    plan.artifact_id,
                    output_bundle.artifact_id,
                    *((result_output.artifact_id,) if result_output else ()),
                )
            )
        )
        if output_bundle
        else (plan.artifact_id, *(item.artifact_id for item in outputs)),
    )
    store.put(validation)
    revision_id = None
    expected: tuple[ExpectedTransition, ...] = ()
    if failure is None and result_output is not None:
        revision_id = uuid5(operation_id, "revision")
        revision = SkillRevision(
            skill_id=store.skill_id,
            revision_id=revision_id,
            parent_revision_id=previous.revision_id if previous else None,
            trajectory_ids=tuple(accepted_trajectories),
            sop_ids=tuple(item.artifact_id for item in sops),
            output_artifact_id=result_output.artifact_id,
            experience_refs=(),  # 当前该字段没有实际作用
            producer=PROMPT_VERSION + "/" + executor.identity,
            created_at=created_at,
        )
        receipt = store.execute(
            SkillCommand(
                operation_id=uuid5(operation_id, "candidate"),
                kind=MutationKind.CREATE,
                created_at=created_at,
                reason="Generated candidate passed configured structural checks; publication remains explicit",
                decision_ref=validation.artifact_id,
                revision=revision,
            )
        )
        expected = tuple(
            ExpectedTransition(revision_id=item.revision_id, transition_id=item.transition_id)
            for item in receipt.transitions
        )
        if base is not None:
            expected += (
                ExpectedTransition(revision_id=base.revision_id, transition_id=base.transition_id),
            )
    result = make_artifact(
        "skill-production",
        {
            "version": "sample-skill-production/v2",
            **({"global_source_id": global_source_id} if global_source_id else {}),
            "operation_id": str(operation_id),
            "status": "deferred"
            if deferred
            else "failed"
            if failure
            else "candidate"
            if revision_id
            else "unchanged",
            "sample_outcomes": sample_outcomes,
            "partial": bool(sops) and any(item["status"] == "failed" for item in sample_outcomes),
            "global_scope_id": str(global_scope_id),
            "revision_id": str(revision_id) if revision_id else None,
            "validation_id": validation.artifact_id,
            "expected": [to_data(item) for item in expected],
            "failure": failure,
            "refine_triggered": refine,
            "before_words": len(old_text.split()),
            "after_words": len(generated_text(result_output).split())
            if failure is None and result_output
            else len(old_text.split()),
            "experience_refs": [],  # 当前阶段该字段仍然没有明确作用
        },
        (plan.artifact_id, validation.artifact_id),
    )
    store.put(result)
    if deferred:
        return result
    return store.bind(uuid5(operation_id, "result"), result.artifact_id)


def publish_production(
    store: LearningStore,
    result: KnowledgeArtifact,
    *,
    operation_id: UUID,
    created_at: datetime,
    decision_ref: str,
    reason: str,
) -> SkillReceipt:
    require(
        store.artifact(result.artifact_id) == result and result.kind == "skill-production",
        "Unrecorded production result",
    )
    body = artifact_body(result)
    require(body["status"] == "candidate", "Production has no valid candidate")
    production_id = UUID(body["operation_id"])
    require(
        store.binding(uuid5(production_id, "result")) == result,
        "Production result binding mismatch",
    )
    candidate_id = UUID(body["revision_id"])
    candidate = store.revision(candidate_id)
    created = store.receipt(uuid5(production_id, "candidate"))
    require(created.created_revision_id == candidate_id, "Production candidate mismatch")
    expected = tuple(
        ExpectedTransition(revision_id=item.revision_id, transition_id=item.transition_id)
        for item in created.transitions
    )
    plan = store.binding(uuid5(production_id, "plan"))
    require(plan is not None, "Missing production plan")
    if plan is not None:
        base = artifact_body(plan)["base"]
        if base is not None:
            binding = from_data(base, SkillBinding)
            expected += (
                ExpectedTransition(
                    revision_id=binding.revision_id, transition_id=binding.transition_id
                ),
            )
    require(
        tuple(from_data(item, ExpectedTransition) for item in body["expected"]) == expected,
        "Production publication write set mismatch",
    )
    validation = store.artifact(body["validation_id"])
    validation_body = artifact_body(validation)
    output_profile = validation_body.get("output_profile")
    validate_output_profile(output_profile)
    production_input = store.binding(uuid5(production_id, "input"))
    require(
        production_input is not None
        and artifact_body(production_input).get("output_profile") == output_profile,
        "Skill validation output profile changed",
    )
    validation_method = (
        "structure-and-required-fragments/v2"
        if output_profile
        else "structure-and-required-fragments/v1"
    )
    require(
        validation.kind == "skill-validation"
        and validation_body["accepted"] is True
        and validation.artifact_id in result.parents
        and candidate.output_artifact_id in validation.parents
        and validation_body["method"] == validation_method
        and valid_sop(
            store.text(candidate_id),
            tuple(validation_body["required_fragments"]),
            output_profile=output_profile,
        ),
        "Skill validation did not pass",
    )
    return store.execute(
        SkillCommand(
            operation_id=operation_id,
            kind=MutationKind.PUBLISH,
            created_at=created_at,
            reason=reason,
            decision_ref=decision_ref,
            expected=expected,
        )
    )


def export_skill(store: LearningStore, binding: SkillBinding) -> tuple[str, str]:
    """SKILL.md content plus its manifest; a model frontmatter version is ordinary text."""
    revision = store.resolve_binding(binding)
    text = store.text(revision.revision_id)
    manifest = make_artifact(
        "skill-export",
        {
            "knowledge_store_id": str(store.knowledge_store_id),
            "binding": to_data(binding),
            "revision": to_data(revision),
            "text_sha256": sha256_text(text),
        },
    )
    return text, manifest.body_json
