"""Versioned, answer-blind training eligibility from one fully settled attempt."""

from typing import Any
from uuid import uuid5

from insrc.domain.codec import ContractError, require, to_data
from insrc.domain.hashing import sha256_text
from insrc.experiments.manifest import TERMINAL_PARTIAL_POLICY, ExperimentManifest
from insrc.knowledge.contracts import digest
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.runtime import freeze_trajectory
from insrc.workflow.application import WorkflowSession

KIND = "experiment-rollout-selection"
COUNTS = (
    "requested_rollouts",
    "eligible_rollouts",
    "excluded_rollouts",
    "requested_samples",
    "eligible_samples",
    "uncovered_samples",
)


def build_selection(
    session: WorkflowSession, manifest: ExperimentManifest, index: int, attempt: int
) -> KnowledgeArtifact:
    """Reconstruct the exact proof; never call a model, mutate stores or inspect GT."""
    require(manifest.partial_policy == TERMINAL_PARTIAL_POLICY, "Selection policy mismatch")
    require(0 <= index < len(manifest.batches()), "Selection batch index")
    require(0 <= attempt < manifest.max_batch_attempts, "Selection attempt")
    source = make_artifact("experiment-manifest", to_data(manifest))
    attempt_artifact = session.learning.binding(manifest.step_id(index, "attempt", attempt))
    require(attempt_artifact is not None, "Missing selection attempt")
    if attempt_artifact is None:
        raise ContractError("Missing selection attempt")
    attempt_body = artifact_body(attempt_artifact)
    require(
        attempt_artifact.kind == "experiment-batch-attempt"
        and attempt_body["experiment_id"] == str(manifest.experiment_id)
        and attempt_body["batch_index"] == index
        and attempt_body["attempt"] == attempt,
        "Selection attempt changed",
    )
    records = []
    parents = [source.artifact_id, attempt_artifact.artifact_id]
    for shard_index, sample_index in manifest.batches()[index]:
        shard = manifest.shards[shard_index]
        for rollout_index in range(shard.selection.rollouts):
            run_id = manifest.rollout_id(
                "training", shard_index, sample_index, rollout_index, attempt
            )
            step = session.learning.binding(uuid5(run_id, "experiment-terminal/v1"))
            if step is None:
                raise ContractError("Selection requires every fixed rollout to be terminal")
            body = artifact_body(step)
            state = session.runtime.state(run_id, rebuild=True)
            require(
                step.kind == "experiment-step"
                and body["operation_id"] == str(run_id)
                and body["action"] == "infer"
                and body["terminal"] is True
                and body["status"] == state.status
                and state.status in {"completed", "failed"}
                and state.result is not None
                and state.context.external_task_id == shard.selection.sample_ids[sample_index]
                and not session.runtime.is_quarantined(run_id)
                and not state.blocked,
                "Selection requires settled, non-quarantined canonical rollouts",
            )
            require(
                all(
                    (action.model_prepared is None or action.model_outcome is not None)
                    and all(call.result is not None for call in action.calls)
                    for action in state.actions
                ),
                "Selection cannot exclude unresolved model or tool calls",
            )
            session.runtime.verify_dependencies(run_id)
            workflow_input = session.learning.binding(uuid5(run_id, "workflow-input/v1"))
            require(
                workflow_input is not None
                and body["workflow_input_id"] == workflow_input.artifact_id
                and workflow_input.artifact_id in step.parents
                and source.artifact_id in step.parents,
                "Selection rollout input changed",
            )
            if workflow_input is None:
                raise ContractError("Missing selection rollout input")
            request = artifact_body(workflow_input)["request"]
            require(
                request["operation_id"] == str(run_id)
                and request["action"] == "infer"
                and request["external_task_id"] == state.context.external_task_id
                and request["question"] == state.context.input.text
                and body["request_sha256"] == digest(request),
                "Selection actual rollout request changed",
            )
            eligible = state.status == "completed"
            trajectory = freeze_trajectory(session.runtime, run_id) if eligible else None
            result = state.result
            if result is None:
                raise ContractError("Selection requires a terminal result")
            records.append(
                {
                    "shard_index": shard_index,
                    "sample_index": sample_index,
                    "rollout_index": rollout_index,
                    "external_task_id": state.context.external_task_id,
                    "run_id": str(run_id),
                    "step_id": step.artifact_id,
                    "run_status": state.status,
                    "through_seq": state.seq,
                    "last_event_id": str(state.last_event_id),
                    "trajectory_id": trajectory.artifact_id if trajectory else None,
                    "final_commit_event_id": str(result.final_commit_event_id)
                    if result.final_commit_event_id
                    else None,
                    "final_answer_sha256": sha256_text(result.final_answer.text)
                    if result.final_answer
                    else None,
                    "eligible": eligible,
                    "reason": "completed-final-commit" if eligible else "execution-failed",
                    "failure_code": result.error.code.value if result.error else None,
                }
            )
            parents.append(step.artifact_id)
    samples = {(row["shard_index"], row["sample_index"]) for row in records}
    covered = {(row["shard_index"], row["sample_index"]) for row in records if row["eligible"]}
    eligible_ids = [row["run_id"] for row in records if row["eligible"]]
    excluded_ids = [row["run_id"] for row in records if not row["eligible"]]
    return make_artifact(
        KIND,
        {
            "policy": TERMINAL_PARTIAL_POLICY,
            "experiment_id": str(manifest.experiment_id),
            "batch_index": index,
            "attempt": attempt,
            "attempt_id": attempt_artifact.artifact_id,
            "records": records,
            "eligible_run_ids": eligible_ids,
            "excluded_run_ids": excluded_ids,
            "coverage": {
                "requested_rollouts": len(records),
                "eligible_rollouts": len(eligible_ids),
                "excluded_rollouts": len(excluded_ids),
                "requested_samples": len(samples),
                "eligible_samples": len(covered),
                "uncovered_samples": len(samples - covered),
            },
        },
        tuple(parents),
    )


def freeze_selection(
    session: WorkflowSession, manifest: ExperimentManifest, index: int, attempt: int
) -> KnowledgeArtifact:
    proof = build_selection(session, manifest, index, attempt)
    key = manifest.step_id(index, "rollout-selection", attempt)
    previous = session.learning.binding(key)
    require(previous is None or previous == proof, "Training selection changed")
    session.learning.put(proof)
    return session.learning.bind(key, proof.artifact_id)


def eligible_feedback(
    session: WorkflowSession, selection: KnowledgeArtifact, assessment: KnowledgeArtifact
) -> list[str]:
    """Check the full H1 partition; eligibility never depends on the judge's score."""
    selected = artifact_body(selection)
    body = artifact_body(assessment)["result"]["body"]
    rows = selected["records"]
    require(
        [row["run_id"] for row in body["records"]] == [row["run_id"] for row in rows],
        "Training assessment omitted or reordered fixed rollouts",
    )
    included, excluded = [], []
    for row, assessment_row in zip(rows, body["records"], strict=True):
        feedback_id = assessment_row["feedback_id"]
        feedback = session.learning.artifact(feedback_id)
        content = artifact_body(feedback)
        require(
            feedback.kind == "training-feedback"
            and content["run_id"] == row["run_id"]
            and content["run_status"] == row["run_status"]
            and content["trajectory_id"] == row["trajectory_id"]
            and content["final_commit_event_id"] == row["final_commit_event_id"]
            and content["final_answer_sha256"] == row["final_answer_sha256"],
            "Training feedback contradicts rollout selection",
        )
        if row["eligible"]:
            included.append(feedback_id)
        else:
            require(
                content["assessment"] == "unknown"
                and content["reason"] == "execution_not_completed",
                "Failed execution must remain a diagnostic unknown",
            )
            excluded.append(feedback_id)
    require(
        body["feedback_ids"] == included and body["excluded_feedback_ids"] == excluded,
        "Training feedback eligibility changed",
    )
    return included


def training_coverage(
    session: WorkflowSession, manifest: ExperimentManifest, batches: list[KnowledgeArtifact]
) -> dict[str, Any]:
    """Validate committed selection and actual H1 inputs before publishing readiness."""
    coverage: dict[str, Any] = {
        "policy": TERMINAL_PARTIAL_POLICY,
        "selection_ids": [],
        **dict.fromkeys(COUNTS, 0),
    }
    require(len(batches) == len(manifest.batches()), "Missing selected training batches")
    for index, batch in enumerate(batches):
        body = artifact_body(batch)
        require(
            batch.kind == "experiment-batch"
            and body["batch_index"] == index
            and session.learning.binding(manifest.step_id(index, "batch")) == batch,
            "Training batch binding changed",
        )
        attempt = body["attempt"]
        proof = build_selection(session, manifest, index, attempt)
        selected = artifact_body(proof)
        require(
            body["rollout_selection_id"] == proof.artifact_id
            and body["attempt_id"] == selected["attempt_id"]
            and selected["attempt_id"] in batch.parents
            and proof.artifact_id in batch.parents
            and session.learning.binding(manifest.step_id(index, "rollout-selection", attempt))
            == proof
            and bool(selected["eligible_run_ids"])
            and (not selected["excluded_run_ids"] or body["accepted_partial"] is True)
            and all(row["step_id"] in body["step_ids"] for row in selected["records"]),
            "Training batch selection changed",
        )
        assessment_op = manifest.step_id(index, "assessment", attempt)
        assessment = session.learning.binding(uuid5(assessment_op, "experiment-terminal/v1"))
        require(assessment is not None, "Missing selected training assessment")
        if assessment is None:
            raise ContractError("Missing selected training assessment")
        feedback_ids = eligible_feedback(session, proof, assessment)
        for action, operation, runs in (
            ("assess-training", assessment_op, [row["run_id"] for row in selected["records"]]),
            (
                "accumulate",
                manifest.step_id(index, "accumulation", attempt),
                selected["eligible_run_ids"],
            ),
        ):
            source = session.learning.binding(uuid5(operation, "workflow-input/v1"))
            require(source is not None, "Missing selected training workflow input")
            if source is None:
                raise ContractError("Missing selected training workflow input")
            request = artifact_body(source)["request"]
            step = session.learning.binding(uuid5(operation, "experiment-terminal/v1"))
            require(step is not None, "Missing selected training workflow receipt")
            if step is None:
                raise ContractError("Missing selected training workflow receipt")
            step_body = artifact_body(step)
            require(
                request["operation_id"] == str(operation)
                and request["action"] == action
                and request["run_ids"] == runs
                and step.artifact_id in body["step_ids"]
                and step.artifact_id in batch.parents
                and step_body["request_sha256"] == digest(request)
                and step_body["workflow_input_id"] == source.artifact_id
                and source.artifact_id in step.parents
                and step_body["terminal"] is True
                and step_body["status"] in {"completed", "partial"},
                "Training workflow selection changed",
            )
            if action == "accumulate":
                require(
                    request["rollout_feedback_ids"] == feedback_ids,
                    "Accumulation feedback selection changed",
                )
        coverage["selection_ids"].append(proof.artifact_id)
        for key in COUNTS:
            coverage[key] += selected["coverage"][key]
    return coverage
