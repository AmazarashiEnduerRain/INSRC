"""Per-rollout training attribution, unknown outcomes, recovery and learning boundaries."""

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4, uuid5

import pytest

from insrc.adapters.fakes import SumModel
from insrc.demo import demo_context
from insrc.domain.codec import ContractError, to_data
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreError, StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.evaluation.judge import ExactJudge, JudgeConfig, JudgeOutcome, JudgeRequest
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.accumulation import SampleFeedback, accumulate
from insrc.learning.contracts import artifact_body, make_artifact
from insrc.learning.generation import TextExecutor
from insrc.learning.production import SkillPolicy, produce_skill
from insrc.learning.store import LearningStore
from insrc.learning.training_feedback import (
    collect_training_feedback,
    group_rollout_feedback,
    validate_rollout_feedback,
)
from tests.test_accumulation import Gateway, policy
from tests.test_accumulation_operations import NOW
from tests.test_adapters import png
from tests.test_skill_sample_production import freeze_runs, sample


class Judge:
    config = JudgeConfig(kind="exact")

    def __init__(self, outcomes: tuple[JudgeOutcome, ...]) -> None:
        self.outcomes = outcomes
        self.calls: list[JudgeRequest] = []

    async def judge(self, request: JudgeRequest) -> JudgeOutcome:
        self.calls.append(request)
        return self.outcomes[len(self.calls) - 1]


def reference(text: str = "3", task: str = "a") -> SampleFeedback:
    return SampleFeedback(
        external_task_id=task,
        role="training_reference",
        text=text,
        source_ref="fixture/train/" + task,
    )


def collect(
    learning: LearningStore,
    runtime: RuntimeStore,
    run_ids: tuple[UUID, ...],
    judge: Any,
    **kwargs: Any,
) -> Any:
    return asyncio.run(
        collect_training_feedback(
            learning,
            runtime,
            kwargs.pop("operation_id", uuid4()),
            run_ids,
            judge=judge,
            references=kwargs.pop("references", (reference(),)),
            **kwargs,
        )
    )


def test_per_rollout_assessments_reach_summary_critique_and_skill_and_resume(
    tmp_path: Path,
) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("a", "question", ()),) * 3)
    run_ids = tuple(UUID(artifact_body(t)["run_id"]) for t in trajectories)
    judge = Judge(
        (
            JudgeOutcome(status="scored", score=1, explanation="equivalent"),
            JudgeOutcome(status="scored", score=0, explanation="wrong unit"),
            JudgeOutcome(status="transport_error", may_have_been_sent=True),
        )
    )
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        opid = uuid4()
        original_states = tuple(runtime.state(x, rebuild=True) for x in run_ids)
        result = collect(learning, runtime, run_ids, judge, operation_id=opid)
        body = artifact_body(result)
        assert [x["assessment"] for x in body["records"]] == ["correct", "incorrect", "unknown"]
        assert body["status"] == "partial" and body["excluded_feedback_ids"] == []
        assert collect(learning, runtime, run_ids, judge, operation_id=opid) == result
        assert len(judge.calls) == 3
        ids = tuple(body["feedback_ids"])
        for feedback_id, trajectory in zip(ids, trajectories, strict=True):
            checked = validate_rollout_feedback(learning, feedback_id, trajectory)
            assert checked["semantic_quality_verified"] is False
        gateway = Gateway()
        accumulated = asyncio.run(
            accumulate(
                knowledge,
                learning,
                uuid4(),
                (sample("a", *trajectories),),
                gateway=gateway,
                created_at=NOW,
                policy=policy(),
                rollout_feedback_ids=ids,
            )
        )
        assert artifact_body(accumulated)["status"] == "completed"
        for step, inputs in gateway.calls:
            if step in {"summary", "extract"}:
                evidence = inputs["evidence"]
            elif step == "critique":
                evidence = inputs
            else:
                continue
            assert [x["assessment"] for x in evidence["rollout_feedback"]] == [
                "correct",
                "incorrect",
                "unknown",
            ]
            assert [x["run_id"] for x in evidence["rollout_feedback"]] == [str(x) for x in run_ids]
            assert evidence["training_references"] == [to_data(reference())]
            assert all(
                x["semantic_quality_verified"] is False for x in evidence["rollout_feedback"]
            )
        # Assessments are learning artifacts; no runtime event or actor knowledge input is rewritten.
        assert tuple(runtime.state(x, rebuild=True) for x in run_ids) == original_states


def test_unanswered_and_missing_reference_are_unknown_without_judge_call(tmp_path: Path) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("a", "question", ()),))
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        LearningStore(tmp_path / "learning", uuid4()) as learning,
    ):
        context = replace(demo_context(), run_id=uuid4(), external_task_id="unanswered")
        DurableRollout(context, runtime, SumModel(), DurableFakeTools(runtime)).start()
        failed = replace(
            demo_context(),
            run_id=uuid4(),
            external_task_id="exhausted",
            config=replace(demo_context().config, max_steps=1),
        )
        asyncio.run(DurableRollout(failed, runtime, SumModel(), DurableFakeTools(runtime)).run())
        assert runtime.state(failed.run_id).status != "completed"
        judge = Judge(())
        run_ids = (UUID(artifact_body(trajectories[0])["run_id"]), context.run_id, failed.run_id)
        body = artifact_body(collect(learning, runtime, run_ids, judge, references=()))
        assert [x["reason"] for x in body["records"]] == [
            "reference_unavailable",
            "execution_not_completed",
            "execution_not_completed",
        ]
        assert all(x["assessment"] == "unknown" for x in body["records"])
        assert len(body["feedback_ids"]) == 1 and len(body["excluded_feedback_ids"]) == 2
        assert judge.calls == []
        with pytest.raises(ContractError, match="Foreign rollout"):
            group_rollout_feedback(learning, tuple(body["excluded_feedback_ids"]), trajectories)


@pytest.mark.parametrize("partition", ["test", "held_out", "validation", ""])
def test_nontraining_partition_rejected_before_any_call(tmp_path: Path, partition: str) -> None:
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        LearningStore(tmp_path / "learning", uuid4()) as learning,
    ):
        judge = Judge(())
        with pytest.raises(ContractError, match="train partition"):
            collect(learning, runtime, (uuid4(),), judge, partition=partition)
        assert judge.calls == []


def test_user_feedback_is_not_automatically_an_answer_reference(tmp_path: Path) -> None:
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        LearningStore(tmp_path / "learning", uuid4()) as learning,
    ):
        judge = Judge(())
        with pytest.raises(ContractError, match="Only training"):
            collect(
                learning,
                runtime,
                (uuid4(),),
                judge,
                references=(replace(reference(), role="user_feedback"),),
            )
        assert judge.calls == []


def test_interrupted_assessment_resumes_unknown_without_repeating_send(tmp_path: Path) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("a", "question", ()),))
    run_ids = (UUID(artifact_body(trajectories[0])["run_id"]),)

    class ProcessStopped(BaseException):
        pass

    class Interrupted(Judge):
        async def judge(self, request: JudgeRequest) -> JudgeOutcome:
            self.calls.append(request)
            raise ProcessStopped

    opid, judge = uuid4(), Interrupted(())
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        LearningStore(tmp_path / "learning", uuid4()) as learning,
    ):
        with pytest.raises(ProcessStopped):
            collect(learning, runtime, run_ids, judge, operation_id=opid)
        assert learning.binding(uuid5(opid, "pending/" + str(run_ids[0]))) is not None
        body = artifact_body(collect(learning, runtime, run_ids, judge, operation_id=opid))
        assert body["records"][0]["assessment"] == "unknown"
        assert body["records"][0]["reason"] == "judge_interrupted"
        assert len(judge.calls) == 1


def test_changed_assessment_input_cannot_reuse_operation(tmp_path: Path) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("a", "question", ()),))
    run_ids = (UUID(artifact_body(trajectories[0])["run_id"]),)
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        LearningStore(tmp_path / "learning", uuid4()) as learning,
    ):
        opid, judge = uuid4(), Judge((JudgeOutcome(status="scored", score=1),))
        collect(learning, runtime, run_ids, judge, operation_id=opid)
        with pytest.raises(StoreError):
            collect(
                learning,
                runtime,
                run_ids,
                judge,
                operation_id=opid,
                references=(reference("different"),),
            )
        assert len(judge.calls) == 1


def test_wrong_rollout_forged_score_and_duplicate_assessments_are_rejected(tmp_path: Path) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("a", "question", ()),) * 2)
    run_ids = tuple(UUID(artifact_body(x)["run_id"]) for x in trajectories)
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        LearningStore(tmp_path / "learning", uuid4()) as learning,
    ):
        body = artifact_body(
            collect(learning, runtime, run_ids, ExactJudge(JudgeConfig(kind="exact")))
        )
        feedback_id = body["feedback_ids"][0]
        with pytest.raises(ContractError, match="another rollout"):
            validate_rollout_feedback(learning, feedback_id, trajectories[1])
        with pytest.raises(ContractError, match="Duplicate"):
            group_rollout_feedback(learning, (feedback_id, feedback_id), trajectories)
        original = learning.artifact(feedback_id)
        forged = learning.put(
            make_artifact(
                "training-feedback",
                {**artifact_body(original), "assessment": "invented"},
                original.parents,
            )
        )
        with pytest.raises(ContractError, match="attribution"):
            validate_rollout_feedback(learning, forged.artifact_id, trajectories[0])
        second = artifact_body(
            collect(learning, runtime, (run_ids[0],), ExactJudge(JudgeConfig(kind="exact")))
        )["feedback_ids"][0]
        with pytest.raises(ContractError, match="Duplicate rollout"):
            group_rollout_feedback(learning, (feedback_id, second), trajectories)


def test_conflicting_reference_cannot_enter_accumulation_or_direct_skill(tmp_path: Path) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("a", "question", ()),))
    run_ids = (UUID(artifact_body(trajectories[0])["run_id"]),)
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        ids = tuple(
            artifact_body(
                collect(learning, runtime, run_ids, ExactJudge(JudgeConfig(kind="exact")))
            )["feedback_ids"]
        )
        gateway = Gateway()
        groups = (sample("a", *trajectories),)
        with pytest.raises(ContractError, match="Conflicting training"):
            asyncio.run(
                accumulate(
                    knowledge,
                    learning,
                    uuid4(),
                    groups,
                    gateway=gateway,
                    created_at=NOW,
                    feedback=(reference("other"),),
                    rollout_feedback_ids=ids,
                    policy=policy(),
                )
            )
        assert gateway.calls == []

        result = asyncio.run(
            accumulate(
                knowledge,
                learning,
                uuid4(),
                groups,
                gateway=gateway,
                created_at=NOW,
                rollout_feedback_ids=ids,
                policy=policy(produce_skill=False),
            )
        )
        original = learning.artifact(artifact_body(result)["samples"][0]["evidence_id"])
        forged = learning.put(
            make_artifact(
                "accumulation-evidence",
                {**artifact_body(original), "feedback": [to_data(reference("different"))]},
                original.parents,
            )
        )
        gateway.calls.clear()
        with pytest.raises(ContractError, match="Conflicting training"):
            asyncio.run(
                produce_skill(
                    learning,
                    TextExecutor(learning, gateway, uuid4()),
                    uuid4(),
                    samples=groups,
                    created_at=NOW,
                    policy=SkillPolicy(refine_enabled=False),
                    evidence_ids={"a": forged.artifact_id},
                )
            )
        assert gateway.calls == []


@pytest.mark.parametrize("failure", ["exception", "invalid-type"])
def test_judge_protocol_failures_are_unknown_and_durably_cached(
    tmp_path: Path, failure: str
) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("a", "question", ()),))
    run_ids = (UUID(artifact_body(trajectories[0])["run_id"]),)

    class Broken(Judge):
        async def judge(self, request: JudgeRequest) -> JudgeOutcome:
            self.calls.append(request)
            if failure == "exception":
                raise RuntimeError("do not persist provider secrets")
            return {"score": 0}  # type: ignore[return-value]

    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        LearningStore(tmp_path / "learning", uuid4()) as learning,
    ):
        judge, opid = Broken(()), uuid4()
        result = collect(learning, runtime, run_ids, judge, operation_id=opid)
        feedback_id = artifact_body(result)["feedback_ids"][0]
        body = validate_rollout_feedback(learning, feedback_id, trajectories[0])
        assert body["assessment"] == "unknown" and body["reason"] == "judge_invalid"
        assert "secrets" not in learning.artifact(feedback_id).body_json
        assert collect(learning, runtime, run_ids, judge, operation_id=opid) == result
        assert len(judge.calls) == 1


def test_unknown_or_mismatched_judge_configuration_in_source_is_rejected(tmp_path: Path) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("a", "question", ()),))
    run_ids = (UUID(artifact_body(trajectories[0])["run_id"]),)
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        LearningStore(tmp_path / "learning", uuid4()) as learning,
    ):
        result = collect(learning, runtime, run_ids, ExactJudge(JudgeConfig(kind="exact")))
        original = learning.artifact(artifact_body(result)["feedback_ids"][0])
        original_body = artifact_body(original)
        source = learning.artifact(original_body["input_id"])
        for version, config in (
            ("invented", artifact_body(source)["judge_config"]),
            (artifact_body(source)["judge_version"], {"type": "UnknownJudge"}),
        ):
            forged_source = learning.put(
                make_artifact(
                    source.kind,
                    {**artifact_body(source), "judge_version": version, "judge_config": config},
                    source.parents,
                )
            )
            forged = learning.put(
                make_artifact(
                    original.kind,
                    {**original_body, "input_id": forged_source.artifact_id},
                    (forged_source.artifact_id, trajectories[0].artifact_id),
                )
            )
            with pytest.raises(ContractError):
                validate_rollout_feedback(learning, forged.artifact_id, trajectories[0])


def test_image_only_question_is_unassessed_without_inventing_judge_input(tmp_path: Path) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("a", "", (png(),)),))
    run_ids = (UUID(artifact_body(trajectories[0])["run_id"]),)
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        LearningStore(tmp_path / "learning", uuid4()) as learning,
    ):
        judge = Judge(())
        result = collect(learning, runtime, run_ids, judge)
        body = validate_rollout_feedback(
            learning, artifact_body(result)["feedback_ids"][0], trajectories[0]
        )
        assert body["assessment"] == "unknown" and body["reason"] == "question_unavailable"
        assert judge.calls == []
