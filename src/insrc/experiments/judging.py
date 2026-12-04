"""Evaluation-only judgments bound to canonical commits, epochs and scoring campaigns."""

import asyncio
import threading
from dataclasses import replace
from uuid import UUID, uuid5

from insrc.domain.codec import ContractError, from_data, require, to_data
from insrc.domain.contracts import RunStatus
from insrc.domain.hashing import sha256_text
from insrc.durable.storage_support import StoreError
from insrc.durable.store import RuntimeStore
from insrc.evaluation.judge import JudgeGateway, JudgeOutcome, JudgeRequest, RetriedJudgeOutcome
from insrc.knowledge.contracts import digest
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.store import LearningStore

VERSION = "experiment-judgment/v1"
_ACTIVE: set[tuple[UUID, UUID]] = set()
_LOCK = threading.RLock()


def _outcome(value: object) -> JudgeOutcome:
    require(type(value) is dict, "Invalid evaluation judgment outcome")
    return from_data(
        value,
        RetriedJudgeOutcome
        if isinstance(value, dict) and value.get("type") == "RetriedJudgeOutcome"
        else JudgeOutcome,
    )


def _bind(learning: LearningStore, key: UUID, artifact: KnowledgeArtifact) -> KnowledgeArtifact:
    previous = learning.binding(key)
    require(previous is None or previous == artifact, "Evaluation judgment input changed")
    learning.put(artifact)
    return learning.bind(key, artifact.artifact_id)


def _result(
    source: KnowledgeArtifact, attempts: tuple[KnowledgeArtifact, ...]
) -> KnowledgeArtifact:
    body = artifact_body(source)
    outcomes = tuple(_outcome(artifact_body(item)["outcome"]) for item in attempts)
    outcome = outcomes[-1] if outcomes else None
    scored = outcome is not None and outcome.status == "scored"
    assessment = (
        "not_requested"
        if body["run_status"] != "completed"
        else "missing_reference"
        if body["expected_answer"] is None
        else "scored"
        if scored
        else "judge_unknown"
    )
    return make_artifact(
        "evaluation-judgment",
        {
            "version": VERSION,
            "partition": "evaluation",
            "operation_id": body["operation_id"],
            "input_id": source.artifact_id,
            "epoch_id": body["epoch_id"],
            "campaign_id": body["campaign_id"],
            "epoch_artifact_id": body["epoch_artifact_id"],
            "campaign_artifact_id": body["campaign_artifact_id"],
            "run_id": body["run_id"],
            "external_task_id": body["external_task_id"],
            "run_status": body["run_status"],
            "through_seq": body["through_seq"],
            "final_commit_event_id": body["final_commit_event_id"],
            "final_answer_sha256": body["final_answer_sha256"],
            "reference_source": body["reference_source"],
            "reference_sha256": body["reference_sha256"],
            "input_validation_error": body["input_validation_error"],
            "assessment_status": assessment,
            "score": outcome.score if scored and outcome else None,
            "judge_version": body["judge_versions"][len(attempts) - 1] if attempts else None,
            "attempt_ids": [item.artifact_id for item in attempts],
            "attempts": [artifact_body(item) for item in attempts],
            "terminal": True,
            "semantic_quality_verified": False,
        },
        (source.artifact_id, *(item.artifact_id for item in attempts)),
    )


async def _call(judge: JudgeGateway, request: JudgeRequest) -> tuple[JudgeOutcome, bool]:
    task = asyncio.current_task()
    cancellations = task.cancelling() if task else 0
    cancelled = False
    deadline = asyncio.timeout(judge.config.timeout_seconds)
    try:
        async with deadline:
            outcome = _outcome(to_data(await judge.judge(request)))
    except asyncio.CancelledError:
        cancelled = True
        outcome = JudgeOutcome(status="cancelled", may_have_been_sent=True)
    except TimeoutError:
        outcome = JudgeOutcome(status="timeout", may_have_been_sent=True)
    except Exception:
        outcome = JudgeOutcome(
            status="invalid",
            may_have_been_sent=True,
            explanation="Judge failed to return a valid evaluation outcome.",
        )
    cancelled |= task is not None and task.cancelling() > cancellations
    if cancelled or deadline.expired():
        outcome = replace(
            outcome,
            status="cancelled" if cancelled else "timeout",
            score=None,
            explanation="Evaluation cancelled." if cancelled else "Evaluation deadline expired.",
        )
    return outcome, cancelled


async def judge_evaluation_run(
    learning: LearningStore,
    runtime: RuntimeStore,
    operation_id: UUID,
    run_id: UUID,
    *,
    epoch: KnowledgeArtifact,
    campaign: KnowledgeArtifact,
    external_task_id: str,
    question: str,
    expected_answer: str | None,
    reference_source: str,
    judges: tuple[JudgeGateway, ...],
    allow_calls: bool = True,
) -> KnowledgeArtifact:
    """Score a terminal run once; missing/running observations do not freeze its future.

    The application verifies epoch slot membership before calling this boundary.
    This function independently rebuilds the canonical run and binds its actual
    commit, answer, reference and every judge recipe. A pending send without an
    outcome becomes interrupted; neither it nor cancellation permits fallback.
    """
    require(isinstance(operation_id, UUID) and operation_id.int != 0, "Judgment operation identity")
    require(isinstance(run_id, UUID) and run_id.int != 0, "Judgment run identity")
    require(type(allow_calls) is bool, "Judgment call policy")
    require(type(judges) is tuple and 1 <= len(judges) <= 2, "Evaluation judge count")
    require(
        len({judge.config.version for judge in judges}) == len(judges), "Duplicate evaluation judge"
    )
    require(
        type(reference_source) is str and 0 < len(reference_source.encode()) <= 4096,
        "Evaluation reference source required",
    )
    require(
        expected_answer is None
        or type(expected_answer) is str
        and 0 < len(expected_answer.strip())
        and len(expected_answer.encode()) <= 65536,
        "Evaluation reference limit",
    )
    require(
        learning.artifact(epoch.artifact_id) == epoch
        and epoch.kind == "experiment-evaluation-epoch",
        "Unrecorded evaluation epoch",
    )
    require(
        learning.artifact(campaign.artifact_id) == campaign
        and campaign.kind == "experiment-scoring-campaign",
        "Unrecorded scoring campaign",
    )
    bound = artifact_body(campaign)
    require(
        bound["epoch_artifact_id"] == epoch.artifact_id
        and bound["epoch_id"] == artifact_body(epoch)["epoch_id"]
        and bound["judges"] == [to_data(judge.config) for judge in judges]
        and bound["judge_versions"] == [judge.config.version for judge in judges],
        "Scoring campaign judge/epoch mismatch",
    )
    key = (learning.store_id, operation_id)
    with _LOCK:
        if key in _ACTIVE:
            raise StoreError("evaluation_judgment_active")
        require(
            sum(store_id == learning.store_id for store_id, _ in _ACTIVE) < 8,
            "Evaluation judgment concurrency limit",
        )
        _ACTIVE.add(key)
    try:
        return await _judge(
            learning,
            runtime,
            operation_id,
            run_id,
            epoch,
            campaign,
            external_task_id,
            question,
            expected_answer,
            reference_source,
            judges,
            allow_calls,
        )
    finally:
        with _LOCK:
            _ACTIVE.remove(key)


async def _judge(
    learning: LearningStore,
    runtime: RuntimeStore,
    operation_id: UUID,
    run_id: UUID,
    epoch: KnowledgeArtifact,
    campaign: KnowledgeArtifact,
    external_task_id: str,
    question: str,
    expected_answer: str | None,
    reference_source: str,
    judges: tuple[JudgeGateway, ...],
    allow_calls: bool,
) -> KnowledgeArtifact:
    state = None
    try:
        state = runtime.state(run_id, rebuild=True)
    except StoreError as error:
        if error.code != "run_not_found":
            raise
    if state is not None:
        require(
            state.context.external_task_id == external_task_id
            and state.context.input.text == question,
            "Evaluation task or question changed",
        )
        require(not runtime.is_quarantined(run_id), "Evaluation run is quarantined")
        runtime.verify_dependencies(run_id)
    status = state.status if state is not None else "missing"
    result = state.result if state else None
    if status not in {"completed", "failed"}:
        require(
            learning.binding(uuid5(operation_id, "input")) is None,
            "Previously judged canonical run disappeared or changed",
        )
        return learning.put(
            make_artifact(
                "evaluation-judgment-observation",
                {
                    "version": VERSION,
                    "partition": "evaluation",
                    "operation_id": str(operation_id),
                    "epoch_id": artifact_body(epoch)["epoch_id"],
                    "epoch_artifact_id": epoch.artifact_id,
                    "campaign_id": artifact_body(campaign)["campaign_id"],
                    "campaign_artifact_id": campaign.artifact_id,
                    "run_id": str(run_id),
                    "external_task_id": external_task_id,
                    "run_status": status,
                    "final_commit_event_id": None,
                    "final_answer_sha256": None,
                    "reference_source": reference_source,
                    "reference_sha256": sha256_text(expected_answer)
                    if expected_answer is not None
                    else None,
                    "assessment_status": "not_requested",
                    "score": None,
                    "attempt_ids": [],
                    "attempts": [],
                    "terminal": False,
                },
                (epoch.artifact_id, campaign.artifact_id),
            )
        )
    require(state is not None and result is not None, "Terminal run has no canonical result")
    if state is None or result is None:
        raise ContractError("Terminal run has no canonical result")
    request = None
    input_validation_error = None
    answer = None
    commit = result.final_commit_event_id
    if result.status is RunStatus.COMPLETED:
        require(
            commit is not None and result.final_answer is not None,
            "Completed run has no final commit",
        )
        if commit is None or result.final_answer is None:
            raise ContractError("Completed run has no final commit")
        answer = result.final_answer.text
        if expected_answer is not None:
            try:
                request = JudgeRequest(
                    job_id=operation_id,
                    run_id=run_id,
                    final_commit_event_id=commit,
                    question=question,
                    expected_answer=expected_answer,
                    final_answer=answer,
                )
            except ContractError:
                # Canonical answers can exceed a judge's request limit. Keep their
                # complete identity without truncating or claiming an external send.
                input_validation_error = "judge_request_contract"
    source = make_artifact(
        "evaluation-judgment-input",
        {
            "version": VERSION,
            "partition": "evaluation",
            "operation_id": str(operation_id),
            "epoch_id": artifact_body(epoch)["epoch_id"],
            "epoch_artifact_id": epoch.artifact_id,
            "campaign_id": artifact_body(campaign)["campaign_id"],
            "campaign_artifact_id": campaign.artifact_id,
            "runtime_identity": to_data(runtime.identity),
            "run_id": str(run_id),
            "external_task_id": external_task_id,
            "run_status": status,
            "through_seq": state.seq,
            "final_commit_event_id": str(commit) if commit else None,
            "final_answer_sha256": sha256_text(answer) if answer is not None else None,
            "expected_answer": expected_answer,
            "reference_source": reference_source,
            "reference_sha256": sha256_text(expected_answer)
            if expected_answer is not None
            else None,
            "judges": [to_data(judge.config) for judge in judges],
            "judge_versions": [judge.config.version for judge in judges],
            "request": to_data(request) if request else None,
            "request_sha256": digest(to_data(request)) if request else None,
            "input_validation_error": input_validation_error,
        },
        (epoch.artifact_id, campaign.artifact_id),
    )
    _bind(learning, uuid5(operation_id, "input"), source)
    attempts: list[KnowledgeArtifact] = []
    cancelled = False
    if request is not None:
        for index, judge in enumerate(judges):
            attempt_input = make_artifact(
                "evaluation-judge-attempt-input",
                {
                    "operation_id": str(operation_id),
                    "judge_index": index,
                    "judge_version": judge.config.version,
                    "request_sha256": digest(to_data(request)),
                },
                (source.artifact_id,),
            )
            _bind(learning, uuid5(operation_id, f"judge-input/{index}"), attempt_input)
            outcome_key = uuid5(operation_id, f"judge-outcome/{index}")
            output = learning.binding(outcome_key) or learning.find(
                "evaluation-judge-attempt", attempt_input.artifact_id
            )
            pending_key = uuid5(operation_id, f"judge-pending/{index}")
            pending = make_artifact(
                "evaluation-judge-pending", {"judge_index": index}, (attempt_input.artifact_id,)
            )
            saved_pending = learning.binding(pending_key)
            if output is None:
                if saved_pending is not None:
                    require(saved_pending == pending, "Evaluation pending request changed")
                    outcome = JudgeOutcome(
                        status="interrupted",
                        may_have_been_sent=True,
                        explanation="Previous judge send has no durable outcome; not replayed.",
                    )
                else:
                    if not allow_calls:
                        observed = artifact_body(_result(source, tuple(attempts)))
                        observed.update(
                            terminal=False,
                            assessment_status="judge_unknown" if attempts else "not_requested",
                        )
                        return learning.put(
                            make_artifact(
                                "evaluation-judgment-observation",
                                observed,
                                (source.artifact_id, *(item.artifact_id for item in attempts)),
                            )
                        )
                    _bind(learning, pending_key, pending)
                    outcome, cancelled = await _call(judge, request)
                output = learning.put(
                    make_artifact(
                        "evaluation-judge-attempt",
                        {
                            "operation_id": str(operation_id),
                            "judge_index": index,
                            "judge_version": judge.config.version,
                            "run_id": str(run_id),
                            "outcome": to_data(outcome),
                        },
                        (attempt_input.artifact_id, source.artifact_id),
                    )
                )
            else:
                require(saved_pending == pending, "Missing durable evaluation judge send")
                body = artifact_body(output)
                outcome = _outcome(body["outcome"])
                require(
                    output
                    == make_artifact(
                        "evaluation-judge-attempt",
                        {
                            "operation_id": str(operation_id),
                            "judge_index": index,
                            "judge_version": judge.config.version,
                            "run_id": str(run_id),
                            "outcome": to_data(outcome),
                        },
                        (attempt_input.artifact_id, source.artifact_id),
                    ),
                    "Evaluation judge outcome changed",
                )
            learning.bind(outcome_key, output.artifact_id)
            attempts.append(output)
            if outcome.status in {"scored", "cancelled", "interrupted"}:
                break
    result_artifact = _result(source, tuple(attempts))
    _bind(learning, uuid5(operation_id, "result"), result_artifact)
    if cancelled:
        raise asyncio.CancelledError
    return result_artifact
