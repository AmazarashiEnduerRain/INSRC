"""Durable, explicitly training-only answer assessments, separate from runtime success."""

import asyncio
import threading
from dataclasses import replace
from typing import Any
from uuid import UUID, uuid5

from insrc.domain.codec import ContractError, from_data, require, to_data
from insrc.domain.contracts import RunStarted, RunStatus
from insrc.domain.hashing import sha256_text
from insrc.durable.contracts import DurableEvent
from insrc.durable.storage_support import StoreError
from insrc.durable.store import RuntimeStore
from insrc.evaluation.judge import (
    JudgeConfig,
    JudgeGateway,
    JudgeOutcome,
    JudgeRequest,
    RetriedJudgeOutcome,
    RetryingJudgeConfig,
)
from insrc.learning.contracts import KnowledgeArtifact, SampleFeedback, artifact_body, make_artifact
from insrc.learning.runtime import freeze_trajectory, validate_trajectory
from insrc.learning.store import LearningStore

VERSION = "rollout-training-feedback/v1"
_ACTIVE: set[tuple[UUID, UUID]] = set()
_LOCK = threading.RLock()


def _outcome(data: object) -> JudgeOutcome:
    require(type(data) is dict, "Invalid training judge outcome")
    return from_data(
        data,
        RetriedJudgeOutcome
        if isinstance(data, dict) and data.get("type") == "RetriedJudgeOutcome"
        else JudgeOutcome,
    )


def _record(
    source: KnowledgeArtifact, planned: dict[str, Any], outcome: JudgeOutcome
) -> KnowledgeArtifact:
    request = artifact_body(source)
    reason = planned["reason"] or (
        "scored" if outcome.status == "scored" else "judge_" + outcome.status
    )
    assessment = (
        ("correct" if outcome.score == 1 else "incorrect")
        if outcome.status == "scored"
        else "unknown"
    )
    return make_artifact(
        "training-feedback",
        {
            "version": VERSION,
            "role": "training_assessment",
            "partition": "train",
            "operation_id": request["operation_id"],
            "input_id": source.artifact_id,
            **planned,
            "reason": reason,
            "assessment": assessment,
            "judge_version": request["judge_version"],
            "outcome": to_data(outcome),
            "source_ref": "training-assessment/"
            + request["operation_id"]
            + "/"
            + planned["run_id"],
            "semantic_quality_verified": False,
        },
        (source.artifact_id, *((planned["trajectory_id"],) if planned["trajectory_id"] else ())),
    )


async def collect_training_feedback(
    learning: LearningStore,
    runtime: RuntimeStore,
    operation_id: UUID,
    run_ids: tuple[UUID, ...],
    *,
    references: tuple[SampleFeedback, ...],
    judge: JudgeGateway,
    partition: str = "train",
) -> KnowledgeArtifact:
    """Assess frozen train answers once; an interrupted possible send is never replayed.

    The caller must declare the training partition. This does not infer a dataset
    split from a filename or claim to authenticate externally supplied references.
    Incomplete/failed runs are diagnostic unknowns and cannot become learnable SOP evidence.
    """
    require(partition == "train", "Training assessments require the train partition")
    require(
        isinstance(operation_id, UUID) and operation_id.int != 0, "Invalid assessment operation"
    )
    require(type(run_ids) is tuple and 1 <= len(run_ids) <= 64, "Training assessment run limit")
    require(all(isinstance(x, UUID) and x.int != 0 for x in run_ids), "Invalid assessment run")
    require(len(set(run_ids)) == len(run_ids), "Duplicate assessment run")
    require(type(references) is tuple and len(references) <= 64, "Training reference limit")
    references = tuple(from_data(to_data(x), SampleFeedback) for x in references)
    require(
        all(x.role == "training_reference" for x in references), "Only training references allowed"
    )
    require(
        len({x.external_task_id for x in references}) == len(references),
        "Duplicate training reference",
    )
    key = (learning.store_id, operation_id)
    with _LOCK:
        if key in _ACTIVE:
            raise StoreError("training_assessment_already_active")
        require(
            sum(x[0] == learning.store_id for x in _ACTIVE) < 8, "Training assessment job limit"
        )
        _ACTIVE.add(key)
    try:
        return await _collect(learning, runtime, operation_id, run_ids, references, judge)
    finally:
        with _LOCK:
            _ACTIVE.remove(key)


async def _collect(
    learning: LearningStore,
    runtime: RuntimeStore,
    operation_id: UUID,
    run_ids: tuple[UUID, ...],
    references: tuple[SampleFeedback, ...],
    judge: JudgeGateway,
) -> KnowledgeArtifact:
    by_task = {x.external_task_id: x for x in references}
    planned: list[dict[str, Any]] = []
    for run_id in run_ids:
        state = runtime.state(run_id, rebuild=True)
        result = state.result
        reference = by_task.get(state.context.external_task_id)
        trajectory = None
        request = None
        reason: str | None = "execution_not_completed"
        if result is not None and result.status is RunStatus.COMPLETED:
            trajectory = freeze_trajectory(runtime, run_id)
            learning.put(trajectory)
            if reference is not None and state.context.input.text.strip():
                if result.final_answer is None or result.final_commit_event_id is None:
                    raise ContractError("Missing final answer")
                request = JudgeRequest(
                    job_id=operation_id,
                    run_id=run_id,
                    final_commit_event_id=result.final_commit_event_id,
                    question=state.context.input.text,
                    expected_answer=reference.text,
                    final_answer=result.final_answer.text,
                )
                reason = None
            else:
                reason = "reference_unavailable" if reference is None else "question_unavailable"
        planned.append(
            {
                "run_id": str(run_id),
                "external_task_id": state.context.external_task_id,
                "run_status": state.status,
                "through_seq": state.seq,
                "trajectory_id": trajectory.artifact_id if trajectory else None,
                "final_commit_event_id": str(result.final_commit_event_id)
                if result and result.final_commit_event_id
                else None,
                "final_answer_sha256": sha256_text(result.final_answer.text)
                if result and result.final_answer
                else None,
                "reference": to_data(reference) if reference else None,
                "request": to_data(request) if request else None,
                "reason": reason,
            }
        )
    require(set(by_task) <= {x["external_task_id"] for x in planned}, "Foreign training reference")
    source = make_artifact(
        "training-assessment-input",
        {
            "version": VERSION,
            "operation_id": str(operation_id),
            "partition": "train",
            "runtime_identity": to_data(runtime.identity),
            "judge_config": to_data(judge.config),
            "judge_version": judge.config.version,
            "records": planned,
        },
        tuple(x["trajectory_id"] for x in planned if x["trajectory_id"]),
    )
    learning.put(source)
    learning.bind(uuid5(operation_id, "input"), source.artifact_id)
    saved = learning.binding(uuid5(operation_id, "result"))
    if saved is not None:
        return saved
    records = []
    feedback_ids: list[str] = []
    excluded: list[str] = []
    for item in planned:
        run_id = item["run_id"]
        binding = uuid5(operation_id, "feedback/" + run_id)
        output = learning.binding(binding)
        if output is None:
            cancelled = False
            pending_key = uuid5(operation_id, "pending/" + run_id)
            if item["request"] is None:
                outcome = JudgeOutcome(status="unavailable", explanation=item["reason"])
            elif learning.binding(pending_key) is not None:
                outcome = JudgeOutcome(
                    status="interrupted",
                    explanation="Previous judge send has no durable outcome; not replayed.",
                    may_have_been_sent=True,
                )
            else:
                pending = learning.put(
                    make_artifact(
                        "training-assessment-pending", {"run_id": run_id}, (source.artifact_id,)
                    )
                )
                learning.bind(pending_key, pending.artifact_id)
                task = asyncio.current_task()
                cancellations = task.cancelling() if task else 0
                deadline = asyncio.timeout(judge.config.timeout_seconds)
                try:
                    async with deadline:
                        outcome = await judge.judge(from_data(item["request"], JudgeRequest))
                    outcome = _outcome(to_data(outcome))
                except asyncio.CancelledError:
                    cancelled = True
                    outcome = JudgeOutcome(status="cancelled", may_have_been_sent=True)
                except TimeoutError:
                    outcome = JudgeOutcome(status="timeout", may_have_been_sent=True)
                except Exception:
                    # Persist a sanitized diagnostic, never turn judge execution failures into 0.
                    outcome = JudgeOutcome(
                        status="invalid",
                        explanation="Judge failed to return a valid assessment.",
                        may_have_been_sent=True,
                    )
                cancelled |= task is not None and task.cancelling() > cancellations
                if cancelled or deadline.expired():
                    # A gateway may catch CancelledError and return an outcome. Preserve
                    # its reported usage, but never accept a score beyond this boundary.
                    outcome = replace(
                        outcome,
                        status="cancelled" if cancelled else "timeout",
                        score=None,
                        explanation="Training assessment cancelled."
                        if cancelled
                        else "Training assessment deadline expired.",
                    )
            output = learning.put(_record(source, item, outcome))
            learning.bind(binding, output.artifact_id)
            if cancelled:
                raise asyncio.CancelledError
        body = artifact_body(output)
        (feedback_ids if item["trajectory_id"] else excluded).append(output.artifact_id)
        records.append(
            {
                "run_id": run_id,
                "assessment": body["assessment"],
                "reason": body["reason"],
                "feedback_id": output.artifact_id,
            }
        )
    collected = learning.put(
        make_artifact(
            "training-assessment",
            {
                "operation_id": str(operation_id),
                "partition": "train",
                "status": "partial"
                if any(x["assessment"] == "unknown" for x in records)
                else "completed",
                "feedback_ids": feedback_ids,
                "excluded_feedback_ids": excluded,
                "records": records,
                "semantic_quality_verified": False,
            },
            (source.artifact_id, *feedback_ids, *excluded),
        )
    )
    learning.bind(uuid5(operation_id, "result"), collected.artifact_id)
    return collected


def validate_rollout_feedback(
    learning: LearningStore, feedback_id: str, trajectory: KnowledgeArtifact
) -> dict[str, Any]:
    """Validate collected attribution and exact run/final-answer binding before learning."""
    validate_trajectory(trajectory)
    artifact = learning.artifact(feedback_id)
    body = artifact_body(artifact)
    require(
        artifact.kind == "training-feedback" and body.get("partition") == "train",
        "Invalid training feedback",
    )
    require(
        body.get("trajectory_id") == trajectory.artifact_id, "Feedback belongs to another rollout"
    )
    source_id = body.get("input_id")
    if not isinstance(source_id, str):
        raise ContractError("Missing feedback input")
    source = learning.artifact(source_id)
    source_body = artifact_body(source)
    require(
        source.kind == "training-assessment-input"
        and source_body.get("version") == VERSION
        and source_body.get("partition") == "train",
        "Invalid feedback source",
    )
    require(
        set(source_body)
        == {
            "version",
            "operation_id",
            "partition",
            "runtime_identity",
            "judge_config",
            "judge_version",
            "records",
        },
        "Invalid feedback source fields",
    )
    config_data = source_body["judge_config"]
    require(type(config_data) is dict, "Invalid feedback judge configuration")
    config = from_data(
        config_data,
        RetryingJudgeConfig if config_data.get("type") == "RetryingJudgeConfig" else JudgeConfig,
    )
    require(config.version == source_body["judge_version"], "Feedback judge version mismatch")
    require(
        type(source_body["records"]) is list and 1 <= len(source_body["records"]) <= 64,
        "Invalid feedback source records",
    )
    require(
        all(
            type(item) is dict
            and set(item)
            == {
                "run_id",
                "external_task_id",
                "run_status",
                "through_seq",
                "trajectory_id",
                "final_commit_event_id",
                "final_answer_sha256",
                "reference",
                "request",
                "reason",
            }
            for item in source_body["records"]
        ),
        "Invalid feedback source record fields",
    )
    candidates = [x for x in source_body["records"] if x["trajectory_id"] == trajectory.artifact_id]
    require(len(candidates) == 1, "Feedback belongs to another rollout")
    item = candidates[0]
    value = artifact_body(trajectory)
    first = from_data(value["events"][0], DurableEvent).fact.payload
    if not isinstance(first, RunStarted):
        raise ContractError("Missing feedback task")
    require(
        item["run_id"] == value["run_id"]
        and item["external_task_id"] == first.context.external_task_id
        and item["run_status"] == "completed"
        and item["through_seq"] == value["through_seq"]
        and item["final_commit_event_id"] == value["final_commit_event_id"]
        and item["final_answer_sha256"] == sha256_text(value["result"]["final_answer"]["text"]),
        "Feedback run or final answer mismatch",
    )
    require(
        source_body["runtime_identity"] == value["store_identity"]
        and trajectory.artifact_id in source.parents,
        "Feedback runtime source mismatch",
    )
    reference = (
        from_data(item["reference"], SampleFeedback) if item["reference"] is not None else None
    )
    require(
        reference is None
        or (
            reference.role == "training_reference"
            and reference.external_task_id == item["external_task_id"]
        ),
        "Foreign feedback reference",
    )
    outcome = _outcome(body.get("outcome"))
    try:
        operation_id = UUID(source_body["operation_id"])
    except (ValueError, TypeError, AttributeError):
        raise ContractError("Invalid feedback operation") from None
    if item["request"] is not None:
        require(reference is not None and item["reason"] is None, "Invalid feedback judge request")
        if reference is None:
            raise ContractError("Missing training reference")
        require(
            from_data(item["request"], JudgeRequest)
            == JudgeRequest(
                job_id=operation_id,
                run_id=UUID(value["run_id"]),
                final_commit_event_id=UUID(value["final_commit_event_id"]),
                question=value["task"]["text"],
                expected_answer=reference.text,
                final_answer=value["result"]["final_answer"]["text"],
            ),
            "Feedback judge request mismatch",
        )
        require(
            learning.binding(uuid5(operation_id, "pending/" + item["run_id"]))
            == make_artifact(
                "training-assessment-pending", {"run_id": item["run_id"]}, (source.artifact_id,)
            ),
            "Missing durable training judge attempt",
        )
    else:
        require(
            (
                (reference is None and item["reason"] == "reference_unavailable")
                or (
                    reference is not None
                    and not value["task"]["text"].strip()
                    and item["reason"] == "question_unavailable"
                )
            )
            and outcome.status == "unavailable",
            "Unjudged feedback cannot carry a score",
        )
    require(_record(source, item, outcome) == artifact, "Training feedback attribution mismatch")
    require(
        learning.binding(uuid5(operation_id, "input")) == source
        and learning.binding(uuid5(operation_id, "feedback/" + item["run_id"])) == artifact,
        "Unbound training feedback",
    )
    return body


def group_rollout_feedback(
    learning: LearningStore,
    feedback_ids: tuple[str, ...],
    trajectories: tuple[KnowledgeArtifact, ...],
) -> dict[str, list[str]]:
    require(
        type(feedback_ids) is tuple
        and len(feedback_ids) <= 64
        and len(set(feedback_ids)) == len(feedback_ids),
        "Duplicate or excessive rollout feedback",
    )
    by_id = {x.artifact_id: x for x in trajectories}
    grouped: dict[str, list[str]] = {}
    seen: set[str] = set()
    references: dict[str, object] = {}
    for feedback_id in feedback_ids:
        body = artifact_body(learning.artifact(feedback_id))
        trajectory_id = body.get("trajectory_id")
        if not isinstance(trajectory_id, str) or trajectory_id not in by_id:
            raise ContractError("Foreign rollout feedback")
        body = validate_rollout_feedback(learning, feedback_id, by_id[trajectory_id])
        require(body["run_id"] not in seen, "Duplicate rollout assessment")
        seen.add(body["run_id"])
        if body["reference"] is not None:
            previous = references.setdefault(body["external_task_id"], body["reference"])
            require(previous == body["reference"], "Conflicting rollout training references")
        grouped.setdefault(body["external_task_id"], []).append(feedback_id)
    return grouped


def materialize_rollout_feedback(
    learning: LearningStore, feedback_ids: list[str]
) -> list[dict[str, Any]]:
    """Model-facing attributed assessment, without copying the reference into each rollout."""
    fields = (
        "run_id",
        "external_task_id",
        "trajectory_id",
        "final_commit_event_id",
        "final_answer_sha256",
        "assessment",
        "reason",
        "judge_version",
        "source_ref",
        "semantic_quality_verified",
    )
    result = []
    for feedback_id in feedback_ids:
        body = artifact_body(learning.artifact(feedback_id))
        result.append(
            {
                "feedback_id": feedback_id,
                **{key: body[key] for key in fields},
                "explanation": body["outcome"]["explanation"],
                "reference_source_ref": body["reference"]["source_ref"]
                if body["reference"]
                else None,
            }
        )
    return result
