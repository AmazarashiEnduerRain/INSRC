"""Independent review: judge implementations may convert asyncio cancellation to outcomes."""

import asyncio
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from insrc.domain.codec import ContractError
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.evaluation.judge import ExactJudge, JudgeConfig, JudgeOutcome, JudgeRequest
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.store import LearningStore
from insrc.learning.training_feedback import collect_training_feedback, validate_rollout_feedback
from tests.test_h1_feedback import reference
from tests.test_skill_sample_production import freeze_runs


def test_swallowed_caller_cancellation_stops_further_judging_and_can_resume(tmp_path: Path) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("a", "question", ()),) * 2)
    run_ids = tuple(UUID(artifact_body(t)["run_id"]) for t in trajectories)

    class SwallowingJudge:
        config = JudgeConfig(kind="exact")

        def __init__(self) -> None:
            self.calls: list[JudgeRequest] = []

        async def judge(self, request: JudgeRequest) -> JudgeOutcome:
            self.calls.append(request)
            if len(self.calls) == 1:
                active = asyncio.current_task()
                assert active is not None
                active.cancel()
                try:
                    await asyncio.sleep(0)
                except asyncio.CancelledError:
                    # Matches OpenAICompatibleJudge's existing cancellation contract.
                    return JudgeOutcome(status="cancelled", may_have_been_sent=True)
            return JudgeOutcome(status="scored", score=1)

    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        LearningStore(tmp_path / "learning", uuid4()) as learning,
    ):
        judge, operation = SwallowingJudge(), uuid4()

        async def collect() -> KnowledgeArtifact:
            return await collect_training_feedback(
                learning,
                runtime,
                operation,
                run_ids,
                judge=judge,
                references=(reference(),),
            )

        with pytest.raises(asyncio.CancelledError):
            asyncio.run(collect())
        assert len(judge.calls) == 1
        result = asyncio.run(collect())
        records = artifact_body(result)["records"]
        assert [x["assessment"] for x in records] == ["unknown", "correct"]
        assert [call.run_id for call in judge.calls] == list(run_ids)


def test_swallowed_internal_deadline_is_timeout_unknown(tmp_path: Path) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("a", "question", ()),))
    run_ids = (UUID(artifact_body(trajectories[0])["run_id"]),)

    class SwallowingJudge:
        config = JudgeConfig(kind="exact", timeout_seconds=0.01)

        async def judge(self, request: JudgeRequest) -> JudgeOutcome:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return JudgeOutcome(status="cancelled", may_have_been_sent=True)
            raise AssertionError("unreachable")

    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        LearningStore(tmp_path / "learning", uuid4()) as learning,
    ):
        result = asyncio.run(
            collect_training_feedback(
                learning,
                runtime,
                uuid4(),
                run_ids,
                judge=SwallowingJudge(),
                references=(reference(),),
            )
        )
        record = artifact_body(result)["records"][0]
        assert record["assessment"] == "unknown"
        assert record["reason"] == "judge_timeout"


def test_self_consistent_changed_score_still_requires_original_durable_binding(
    tmp_path: Path,
) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("a", "question", ()),))
    run_ids = (UUID(artifact_body(trajectories[0])["run_id"]),)
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        LearningStore(tmp_path / "learning", uuid4()) as learning,
    ):
        result = asyncio.run(
            collect_training_feedback(
                learning,
                runtime,
                uuid4(),
                run_ids,
                judge=ExactJudge(JudgeConfig(kind="exact")),
                references=(reference(),),
            )
        )
        original = learning.artifact(artifact_body(result)["feedback_ids"][0])
        body = artifact_body(original)
        original_score = body["outcome"]["score"]
        body["outcome"]["score"] = 1 - original_score
        body["assessment"] = "incorrect" if original_score else "correct"
        forged = learning.put(make_artifact(original.kind, body, original.parents))
        with pytest.raises(ContractError, match="Unbound training feedback"):
            validate_rollout_feedback(learning, forged.artifact_id, trajectories[0])
        assert (
            validate_rollout_feedback(learning, original.artifact_id, trajectories[0])["outcome"][
                "score"
            ]
            == original_score
        )
