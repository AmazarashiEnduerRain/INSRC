"""Explicit terminal-rollout selection preserves failures and answer-blind learning."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest

import insrc.workflow.application as workflow_application
from insrc.domain.codec import ContractError
from insrc.domain.contracts import RunContext
from insrc.domain.model_io import ModelStatus
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreError
from insrc.durable.store import RuntimeStore
from insrc.evaluation.judge import ExactJudge, JudgeOutcome, JudgeRequest
from insrc.experiments.application import run_experiment
from insrc.experiments.manifest import TERMINAL_PARTIAL_POLICY, build_manifest
from insrc.experiments.selection import build_selection
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import KnowledgeArtifact, artifact_body
from insrc.learning.generation import TextReply
from insrc.learning.reading import prepare_reading
from insrc.learning.store import LearningStore
from insrc.workflow.application import WorkflowSession
from insrc.workflow.config import load_workflow_config
from insrc.workflow.fixtures import FixtureActor, WorkflowFixtureGateway
from tests.experiment_helpers import fixture_config, prepared_shard

POLICY = "accept-terminal-partial/v1"
PRIVATE_REFERENCE = "PRIVATE_TRAIN_REFERENCE_PARTIAL"


def invoke(root: Path, config: Path, shards: tuple[Path, ...], **options: Any) -> dict[str, Any]:
    return asyncio.run(run_experiment(root, config, shards, partial_policy=POLICY, **options))


def artifacts(root: Path, kind: str) -> tuple[KnowledgeArtifact, ...]:
    with (
        KnowledgeStore(root / "knowledge") as knowledge,
        LearningStore(root / "learning", knowledge.store_id) as learning,
    ):
        return learning.artifacts(kind)


def install_answers(
    monkeypatch: pytest.MonkeyPatch, answers: tuple[str | None, ...]
) -> list[dict[str, Any]]:
    """One recorded, deterministic HTTP response per fixed slot; no real transport."""
    wires: list[dict[str, Any]] = []

    def reply(self: FixtureActor, request: httpx.Request) -> httpx.Response:
        wires.append(json.loads(request.content))
        assert len(wires) <= len(answers), "Unexpected extra actor request"
        answer = answers[len(wires) - 1]
        if answer is None:
            return httpx.Response(401, json={"error": "synthetic actor unavailable"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": f"<answer>{answer}</answer>"},
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            },
        )

    monkeypatch.setattr(FixtureActor, "reply", reply)
    return wires


def forbid_calls(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("Replaying committed experiment evidence must not invoke a model")


def test_selection_keeps_correct_and_incorrect_answers_excludes_only_execution_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = fixture_config(tmp_path)
    train = prepared_shard(
        tmp_path, "train", ("covered", "uncovered"), answer=PRIVATE_REFERENCE, rollouts=2
    )
    evaluation = prepared_shard(
        tmp_path, "eval", ("evaluation",), role="evaluation", answer="EVALUATION_REFERENCE_PRIVATE"
    )
    shards = (train, evaluation)
    root = tmp_path / "experiment"
    wires = install_answers(monkeypatch, (PRIVATE_REFERENCE, "incorrect", None, None, "42"))
    judged: list[JudgeRequest] = []
    generated: list[tuple[str, dict[str, Any]]] = []
    original_judge, original_generate = ExactJudge.judge, WorkflowFixtureGateway.generate

    async def judge(self: ExactJudge, request: JudgeRequest) -> JudgeOutcome:
        judged.append(request)
        return await original_judge(self, request)

    async def generate(self: WorkflowFixtureGateway, operation: str, inputs_json: str) -> TextReply:
        generated.append((operation, json.loads(inputs_json)))
        return await original_generate(self, operation, inputs_json)

    monkeypatch.setattr(ExactJudge, "judge", judge)
    monkeypatch.setattr(WorkflowFixtureGateway, "generate", generate)
    result = invoke(root, config, shards)
    assert TERMINAL_PARTIAL_POLICY == POLICY
    assert result["status"] == "ready" and result["accepted_partial"] is True
    assert len(wires) == 4 and PRIVATE_REFERENCE not in json.dumps(wires)
    assert "EVALUATION_REFERENCE_PRIVATE" not in json.dumps(generated)

    (proof,) = artifacts(root, "experiment-rollout-selection")
    selected = artifact_body(proof)
    manifest, _ = build_manifest(shards, load_workflow_config(config), partial_policy=POLICY)
    run_ids = [
        str(manifest.rollout_id("training", 0, sample, rollout))
        for sample in range(2)
        for rollout in range(2)
    ]
    records = selected["records"]
    assert [row["run_id"] for row in records] == run_ids
    assert [(row["sample_index"], row["rollout_index"]) for row in records] == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    ]
    assert selected["eligible_run_ids"] == run_ids[:2]
    assert selected["excluded_run_ids"] == run_ids[2:]
    assert [row["reason"] for row in records] == [
        "completed-final-commit",
        "completed-final-commit",
        "execution-failed",
        "execution-failed",
    ]
    assert all(row["trajectory_id"] and row["final_commit_event_id"] for row in records[:2])
    assert all(
        row["trajectory_id"] is None
        and row["final_commit_event_id"] is None
        and row["final_answer_sha256"] is None
        and row["failure_code"]
        for row in records[2:]
    )
    (source,) = artifacts(root, "experiment-manifest")
    (attempt,) = artifacts(root, "experiment-batch-attempt")
    assert proof.parents == (
        source.artifact_id,
        attempt.artifact_id,
        *(r["step_id"] for r in records),
    )
    assert selected["attempt_id"] == attempt.artifact_id
    assert PRIVATE_REFERENCE not in proof.body_json
    assert not {"score", "correct", "assessment", "expected_answer"}.intersection(selected)

    feedback = {
        artifact_body(item)["run_id"]: item for item in artifacts(root, "training-feedback")
    }
    assert [artifact_body(feedback[rid])["assessment"] for rid in run_ids] == [
        "correct",
        "incorrect",
        "unknown",
        "unknown",
    ]
    assert [str(request.run_id) for request in judged] == run_ids[:2]
    assert all(request.expected_answer == PRIVATE_REFERENCE for request in judged)
    assert all(
        artifact_body(feedback[rid])["reason"] == "execution_not_completed" for rid in run_ids[2:]
    )
    requests = [artifact_body(item)["request"] for item in artifacts(root, "workflow-input")]
    (assess,) = [item for item in requests if item["action"] == "assess-training"]
    (accumulate,) = [item for item in requests if item["action"] == "accumulate"]
    assert assess["run_ids"] == run_ids
    assert accumulate["run_ids"] == run_ids[:2]
    assert accumulate["rollout_feedback_ids"] == [feedback[rid].artifact_id for rid in run_ids[:2]]
    assert all("references" not in item for item in requests if item["action"] == "infer")
    for operation in ("summary", "critique", "extract"):
        inputs = [body for name, body in generated if name == operation]
        assert inputs, operation
        encoded = json.dumps(inputs)
        assert all(run_id in encoded for run_id in run_ids[:2]), operation
        assert not any(run_id in encoded for run_id in run_ids[2:]), operation
        assert '"assessment": "correct"' in encoded
        assert '"assessment": "incorrect"' in encoded
    assert {artifact_body(t)["run_id"] for t in artifacts(root, "trajectory")} == set(run_ids[:2])

    coverage = {
        "policy": POLICY,
        "selection_ids": [proof.artifact_id],
        "requested_rollouts": 4,
        "eligible_rollouts": 2,
        "excluded_rollouts": 2,
        "requested_samples": 2,
        "eligible_samples": 1,
        "uncovered_samples": 1,
    }
    assert result["training_coverage"] == coverage
    (batch,) = artifacts(root, "experiment-batch")
    assert artifact_body(batch)["rollout_selection_id"] == proof.artifact_id
    assert proof.artifact_id in batch.parents and artifact_body(batch)["accepted_partial"] is True
    (ready,) = artifacts(root, "experiment-ready")
    assert artifact_body(ready)["training_coverage"] == coverage
    judge_path = tmp_path / "judge.toml"
    judge_path.write_text('[primary]\nkind="exact"\n', encoding="utf-8")
    scored = invoke(
        root, config, shards, phase="evaluate-scored", resume=True, judge_config_path=judge_path
    )
    assert scored["training_coverage"] == coverage
    assert scored["metrics"]["requested"] == scored["metrics"]["scored"] == 1
    assert scored["metrics"]["correct"] == 0
    (epoch,) = artifacts(root, "experiment-evaluation-epoch")
    assert artifact_body(epoch)["training_coverage"] == coverage
    for target, method in (
        (FixtureActor, "reply"),
        (WorkflowFixtureGateway, "generate"),
        (ExactJudge, "judge"),
    ):
        monkeypatch.setattr(target, method, forbid_calls)
    replayed = invoke(root, config, shards, resume=True)
    # The report includes live evaluation coverage, so its digest may change after evaluation.
    assert replayed["ready_id"] == result["ready_id"]
    assert replayed["training_coverage"] == coverage
    assert not any(replayed["calls_this_process"].values())
    assert invoke(root, config, shards, resume=True)["report_id"] == replayed["report_id"]
    for phase in ("report", "score", "evaluate-scored"):
        replayed = invoke(
            root, config, shards, phase=phase, resume=True, judge_config_path=judge_path
        )
        assert replayed["report_id"] == scored["report_id"]
        assert not any(replayed["calls_this_process"].values())


@pytest.mark.parametrize("policy", ("stop", "accept-partial"))
def test_legacy_policies_still_block_mixed_rollouts_and_cannot_be_changed_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    config = fixture_config(tmp_path)
    shards = (prepared_shard(tmp_path, "train", ("sample",), rollouts=2),)
    root = tmp_path / "experiment"
    wires = install_answers(monkeypatch, ("42", None))
    result = asyncio.run(run_experiment(root, config, shards, partial_policy=policy))
    assert result["status"] == "blocked" and result["blocked_stage"] == "rollout"
    assert len(wires) == 2
    for kind in (
        "experiment-rollout-selection",
        "training-feedback",
        "experiment-batch",
        "experiment-ready",
    ):
        assert not artifacts(root, kind)
    monkeypatch.setattr(FixtureActor, "reply", forbid_calls)
    repeated = asyncio.run(run_experiment(root, config, shards, partial_policy=policy, resume=True))
    assert repeated["report_id"] == result["report_id"]
    assert not any(repeated["calls_this_process"].values())
    with pytest.raises(ContractError, match="manifest changed"):
        invoke(root, config, shards, resume=True)


def test_zero_eligible_persists_gap_then_explicit_resample_uses_only_new_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = fixture_config(tmp_path)
    shards = (prepared_shard(tmp_path, "train", ("sample",), rollouts=2),)
    root = tmp_path / "experiment"
    wires = install_answers(monkeypatch, (None, None, "42", None))
    failed = invoke(root, config, shards)
    assert failed["status"] == "blocked" and failed["blocked_stage"] == "no-eligible-rollouts"
    (first,) = artifacts(root, "experiment-rollout-selection")
    assert artifact_body(first)["eligible_run_ids"] == []
    assert failed["rollout_selection_id"] == first.artifact_id
    assert not artifacts(root, "training-feedback")
    assert not artifacts(root, "experiment-ready")
    repeated = invoke(root, config, shards, resume=True)
    assert repeated["report_id"] == failed["report_id"] and len(wires) == 2
    resampled = invoke(
        root,
        config,
        shards,
        phase="resample",
        resume=True,
        batch_index=0,
        from_attempt=0,
        reason="Explicit synthetic retry after settled failures.",
    )
    assert resampled["status"] == "resampled" and len(wires) == 2
    trained = invoke(root, config, shards, resume=True)
    assert trained["status"] == "ready" and len(wires) == 4
    proofs = artifacts(root, "experiment-rollout-selection")
    assert first in proofs and len(proofs) == 2
    final = next(item for item in proofs if artifact_body(item)["attempt"] == 1)
    assert trained["training_coverage"]["selection_ids"] == [final.artifact_id]
    assert trained["training_coverage"]["requested_rollouts"] == 2
    old_ids = set(artifact_body(first)["excluded_run_ids"])
    new_ids = {row["run_id"] for row in artifact_body(final)["records"]}
    assert not old_ids & new_ids
    assert {
        artifact_body(item)["run_id"] for item in artifacts(root, "training-feedback")
    } == new_ids
    assert trained["shard_coverage"][0]["prior_attempt_terminal_rollouts"] == 2


@pytest.mark.parametrize(
    "kind", ("experiment-rollout-selection", "experiment-batch", "experiment-ready")
)
@pytest.mark.parametrize("after_bind", (False, True))
def test_selection_and_readiness_crash_windows_reuse_exact_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, after_bind: bool
) -> None:
    config = fixture_config(tmp_path)
    shards = (prepared_shard(tmp_path, "train", ("sample",), rollouts=2),)
    root = tmp_path / "experiment"
    wires = install_answers(monkeypatch, ("42", None))
    original = LearningStore.bind
    interrupted = False

    def interrupt(self: LearningStore, *args: Any, **kwargs: Any) -> KnowledgeArtifact:
        nonlocal interrupted
        if self.artifact(args[1]).kind == kind and not interrupted:
            interrupted = True
            if after_bind:
                original(self, *args, **kwargs)
            raise RuntimeError("Synthetic selection boundary crash")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(LearningStore, "bind", interrupt)
    with pytest.raises(RuntimeError, match="selection boundary"):
        invoke(root, config, shards)
    assert interrupted and len(wires) == 2
    (proof,) = artifacts(root, "experiment-rollout-selection")
    monkeypatch.setattr(FixtureActor, "reply", forbid_calls)
    recovered = invoke(root, config, shards, resume=True)
    assert recovered["status"] == "ready"
    assert artifacts(root, "experiment-rollout-selection") == (proof,)
    if kind != "experiment-rollout-selection":
        assert not any(recovered["calls_this_process"].values())
    monkeypatch.setattr(WorkflowFixtureGateway, "generate", forbid_calls)
    monkeypatch.setattr(ExactJudge, "judge", forbid_calls)
    repeated = invoke(root, config, shards, resume=True)
    assert repeated["report_id"] == recovered["report_id"]
    assert not any(repeated["calls_this_process"].values())


@pytest.mark.parametrize("stage", ("model_prepared", "execution_started"))
def test_interrupted_model_is_settled_without_resend_but_unknown_tool_still_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    config = fixture_config(tmp_path)
    shards = (prepared_shard(tmp_path, "train", ("sample",), rollouts=2),)
    root = tmp_path / "experiment"
    manifest, _ = build_manifest(shards, load_workflow_config(config), partial_policy=POLICY)
    interrupted_id = manifest.rollout_id("training", 0, 0, 1)
    original = DurableRollout.__init__
    interrupted = False

    def install(self: DurableRollout, *args: Any, **kwargs: Any) -> None:
        def fault(point: str) -> None:
            nonlocal interrupted
            if point == stage and self.context.run_id == interrupted_id and not interrupted:
                interrupted = True
                raise RuntimeError("Synthetic unknown call boundary")

        original(self, *args, **kwargs, fault=fault)

    monkeypatch.setattr(DurableRollout, "__init__", install)
    with pytest.raises(RuntimeError, match="unknown call boundary"):
        invoke(root, config, shards)
    assert interrupted
    assert not artifacts(root, "experiment-rollout-selection")
    original_reply = FixtureActor.reply
    wires: list[dict[str, Any]] = []

    def observe(self: FixtureActor, request: httpx.Request) -> httpx.Response:
        wires.append(json.loads(request.content))
        return original_reply(self, request)

    monkeypatch.setattr(FixtureActor, "reply", observe)
    result = invoke(root, config, shards, resume=True)
    if stage == "model_prepared":
        assert result["status"] == "ready"
        (proof,) = artifacts(root, "experiment-rollout-selection")
        assert artifact_body(proof)["excluded_run_ids"] == [str(interrupted_id)]

        async def check() -> None:
            async with WorkflowSession(
                root, load_workflow_config(config), namespaced=True
            ) as session:
                state = session.runtime.state(interrupted_id)
                assert state.status == "failed"
                assert state.actions[0].model_outcome is not None
                assert state.actions[0].model_outcome.status is ModelStatus.INTERRUPTED
                assert state.actions[0].model_outcome.request_may_have_been_sent is True
                assert len(state.actions) == 1

        asyncio.run(check())
    else:
        assert result["status"] == "blocked" and result["blocked_stage"] == "rollout"
        assert not artifacts(root, "experiment-rollout-selection")
        assert not artifacts(root, "training-feedback")
    # The first rollout is already complete and the interrupted second is never resent.
    assert not wires


@pytest.mark.parametrize("stage", ("infer", "maintain", "publish-skill"))
def test_nonterminal_or_publication_errors_are_not_waived_by_partial_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    config = fixture_config(tmp_path)
    shards = (prepared_shard(tmp_path, "train", ("sample/0", "sample/1")),)
    root = tmp_path / "experiment"
    original = WorkflowSession.run_request
    actions: list[str] = []

    async def fail(self: WorkflowSession, request: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        actions.append(request["action"])
        if request["action"] == stage:
            raise StoreError(
                "learning_embedding_deferred" if stage == "infer" else "synthetic_failure"
            )
        return await original(self, request, **kwargs)

    monkeypatch.setattr(WorkflowSession, "run_request", fail)
    result = invoke(root, config, shards, batch_size=1)
    assert result["status"] == "blocked"
    assert actions.count("infer") == 1
    assert not artifacts(root, "experiment-batch") and not artifacts(root, "experiment-ready")
    if stage == "infer":
        assert not artifacts(root, "experiment-rollout-selection")
        assert "assess-training" not in actions


def test_reading_deferred_is_not_excluded_even_when_another_rollout_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = fixture_config(tmp_path)
    shards = (prepared_shard(tmp_path, "train", ("deferred", "complete")),)
    root = tmp_path / "experiment"
    original = prepare_reading
    wires = install_answers(monkeypatch, ("42",))

    async def defer(context: RunContext, *args: Any, **kwargs: Any) -> KnowledgeArtifact:
        if context.external_task_id == "deferred":
            raise StoreError("learning_embedding_deferred")
        return await original(context, *args, **kwargs)

    monkeypatch.setattr(workflow_application, "prepare_reading", defer)
    result = invoke(root, config, shards)
    assert result["status"] == "blocked" and result["blocked_stage"] == "rollout"
    assert len(wires) == 1
    steps = [artifact_body(item) for item in artifacts(root, "experiment-step")]
    assert {item["status"] for item in steps} == {"deferred", "completed"}
    assert next(item for item in steps if item["status"] == "deferred")["terminal"] is False
    for kind in ("experiment-rollout-selection", "training-feedback", "experiment-ready"):
        assert not artifacts(root, kind)
    monkeypatch.setattr(FixtureActor, "reply", forbid_calls)
    repeated = invoke(root, config, shards, resume=True)
    assert repeated["status"] == "blocked"
    assert not any(repeated["calls_this_process"].values())


def test_multiple_batches_sum_selected_coverage_and_keep_the_actual_final_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = fixture_config(tmp_path)
    shards = (prepared_shard(tmp_path, "train", ("sample/0", "sample/1", "sample/2"), rollouts=2),)
    root = tmp_path / "experiment"
    wires = install_answers(monkeypatch, ("42", None, "41", None, "42", "41"))
    result = invoke(root, config, shards, batch_size=2)
    assert result["status"] == "ready" and result["accepted_partial"] is True
    assert len(wires) == 6
    proofs = sorted(
        artifacts(root, "experiment-rollout-selection"),
        key=lambda x: artifact_body(x)["batch_index"],
    )
    assert len(proofs) == 2
    assert result["training_coverage"] == {
        "policy": POLICY,
        "selection_ids": [item.artifact_id for item in proofs],
        "requested_rollouts": 6,
        "eligible_rollouts": 4,
        "excluded_rollouts": 2,
        "requested_samples": 3,
        "eligible_samples": 3,
        "uncovered_samples": 0,
    }
    batches = sorted(
        artifacts(root, "experiment-batch"), key=lambda x: artifact_body(x)["batch_index"]
    )
    assert [artifact_body(item)["accepted_partial"] for item in batches] == [True, False]
    requests = [artifact_body(item)["request"] for item in artifacts(root, "workflow-input")]
    accumulation = [item for item in requests if item["action"] == "accumulate"]
    assert [item["final_batch"] for item in accumulation] == [False, True]
    assert [item["run_ids"] for item in accumulation] == [
        artifact_body(p)["eligible_run_ids"] for p in proofs
    ]
    assert len(artifacts(root, "training-feedback")) == 6
    for target, method in (
        (FixtureActor, "reply"),
        (WorkflowFixtureGateway, "generate"),
        (ExactJudge, "judge"),
    ):
        monkeypatch.setattr(target, method, forbid_calls)
    repeated = invoke(root, config, shards, resume=True, batch_size=2)
    assert repeated["report_id"] == result["report_id"]
    assert not any(repeated["calls_this_process"].values())


@pytest.mark.parametrize(
    "defect", ("quarantine", "unresolved-model", "unresolved-tool", "unknown-tool")
)
def test_selection_revalidates_canonical_evidence_instead_of_trusting_terminal_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    config = fixture_config(tmp_path)
    shards = (prepared_shard(tmp_path, "train", ("sample",)),)
    root = tmp_path / "experiment"
    assert invoke(root, config, shards)["status"] == "ready"
    settings = load_workflow_config(config)
    manifest, _ = build_manifest(shards, settings, partial_policy=POLICY)
    run_id = manifest.rollout_id("training", 0, 0, 0)

    async def check() -> None:
        async with WorkflowSession(root, settings, namespaced=True) as session:
            before = session.learning.statistics()
            if defect == "quarantine":
                monkeypatch.setattr(RuntimeStore, "is_quarantined", lambda self, rid: rid == run_id)
            else:
                original = session.runtime.state
                state = original(run_id, rebuild=True)
                action = state.actions[0]
                if defect == "unresolved-model":
                    changed = replace(action, model_outcome=None)
                else:
                    call = action.calls[0]
                    if defect == "unknown-tool":
                        call = replace(
                            call,
                            attempts=(replace(call.attempts[0], unknown_event_id=uuid4()),),
                        )
                    changed = replace(
                        action, calls=(replace(call, result=None, result_event_id=None),)
                    )
                altered = replace(state, actions=(changed, *state.actions[1:]))

                def state_view(rid: UUID, **kwargs: Any) -> Any:
                    return altered if rid == run_id else original(rid, **kwargs)

                monkeypatch.setattr(session.runtime, "state", state_view)
            with pytest.raises(ContractError, match="Selection"):
                build_selection(session, manifest, 0, 0)
            assert session.learning.statistics() == before

    asyncio.run(check())
