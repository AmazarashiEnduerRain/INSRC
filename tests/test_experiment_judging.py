"""Evaluation judgments bind real commits and never replay uncertain sends."""

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4, uuid5

import pytest

from insrc.adapters.fakes import Reply, ScriptedModel, SumModel
from insrc.demo import demo_context
from insrc.domain.codec import ContractError, to_data
from insrc.domain.hashing import sha256_text
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.evaluation.judge import JudgeConfig, JudgeOutcome, JudgeRequest
from insrc.experiments.judging import judge_evaluation_run
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.store import LearningStore
from tests.test_skill_sample_production import freeze_runs


class Crash(BaseException):
    pass


class Judge:
    def __init__(self, outcome: JudgeOutcome | None = None, timeout: float = 30) -> None:
        self.config = JudgeConfig(kind="exact", timeout_seconds=timeout)
        self.outcome = outcome or JudgeOutcome(status="scored", score=1)
        self.calls: list[JudgeRequest] = []

    async def judge(self, request: JudgeRequest) -> JudgeOutcome:
        self.calls.append(request)
        return self.outcome


@dataclass
class Case:
    learning: LearningStore
    runtime: RuntimeStore
    epoch: KnowledgeArtifact
    campaign: KnowledgeArtifact
    operation: UUID
    run_id: UUID
    judges: tuple[Judge, ...]

    async def score(self, **changes: Any) -> KnowledgeArtifact:
        kwargs: dict[str, Any] = {
            "epoch": self.epoch,
            "campaign": self.campaign,
            "external_task_id": "evaluation/one",
            "question": "How much?",
            "expected_answer": "3",
            "reference_source": "fixture/evaluation/one",
            "judges": self.judges,
        }
        kwargs.update(changes)
        return await judge_evaluation_run(
            self.learning,
            self.runtime,
            self.operation,
            self.run_id,
            **kwargs,
        )

    def invoke(self, **changes: Any) -> KnowledgeArtifact:
        return asyncio.run(self.score(**changes))


@contextmanager
def case(tmp_path: Path, judges: tuple[Judge, ...] | None = None) -> Iterator[Case]:
    judges = judges or (Judge(),)
    trajectory = freeze_runs(tmp_path / "runtime", (("evaluation/one", "How much?", ()),))[0]
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
    ):
        epoch = learning.put(
            make_artifact("experiment-evaluation-epoch", {"epoch_id": str(uuid4())})
        )
        campaign = learning.put(
            make_artifact(
                "experiment-scoring-campaign",
                {
                    "epoch_id": artifact_body(epoch)["epoch_id"],
                    "epoch_artifact_id": epoch.artifact_id,
                    "campaign_id": str(uuid4()),
                    "judges": [to_data(j.config) for j in judges],
                    "judge_versions": [j.config.version for j in judges],
                },
                (epoch.artifact_id,),
            )
        )
        yield Case(
            learning,
            runtime,
            epoch,
            campaign,
            uuid4(),
            UUID(artifact_body(trajectory)["run_id"]),
            judges,
        )


def test_commit_reference_and_campaign_binding_cache_are_real(tmp_path: Path) -> None:
    with case(tmp_path) as c:
        result = c.invoke()
        body = artifact_body(result)
        state = c.runtime.state(c.run_id)
        assert state.result is not None and state.result.final_answer is not None
        assert body["final_commit_event_id"] == str(state.result.final_commit_event_id)
        assert body["final_answer_sha256"] == sha256_text(state.result.final_answer.text)
        assert body["reference_sha256"] == sha256_text("3")
        assert body["assessment_status"] == "scored" and body["score"] == 1
        assert body["campaign_artifact_id"] == c.campaign.artifact_id
        assert c.invoke() == result and c.invoke(allow_calls=False) == result
        assert len(c.judges[0].calls) == 1
        assert not c.learning.artifacts("training-feedback")


@pytest.mark.parametrize("change", ("reference", "source", "question", "judge", "commit", "answer"))
def test_changed_scoring_input_cannot_reuse_saved_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    with case(tmp_path) as c:
        c.invoke()
        changes: dict[str, Any] = {}
        if change == "reference":
            changes["expected_answer"] = "4"
        elif change == "source":
            changes["reference_source"] = "another/source"
        elif change == "question":
            changes["question"] = "Changed question"
        elif change == "judge":
            changes["judges"] = (Judge(timeout=31),)
        else:
            state = c.runtime.state(c.run_id)
            assert state.result is not None and state.result.final_answer is not None
            changed = replace(
                state.result,
                **(
                    {"final_commit_event_id": uuid4()}
                    if change == "commit"
                    else {"final_answer": replace(state.result.final_answer, text="4")}
                ),
            )
            fake = SimpleNamespace(
                context=state.context, status=state.status, result=changed, seq=state.seq
            )
            monkeypatch.setattr(c.runtime, "state", lambda *a, **k: fake)
            monkeypatch.setattr(c.runtime, "verify_dependencies", lambda *a, **k: None)
        before = c.learning.statistics()
        with pytest.raises(ContractError):
            c.invoke(**changes)
        assert len(c.judges[0].calls) == 1
        assert c.learning.statistics() == before


@pytest.mark.parametrize("boundary", ("input", "judge-pending/0", "judge-outcome/0", "result"))
def test_put_to_bind_crashes_preserve_known_outcomes_and_never_resend_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    with case(tmp_path) as c:
        target = uuid5(c.operation, boundary)
        original = c.learning.bind

        def interrupted(key: UUID, artifact_id: str) -> KnowledgeArtifact:
            if key == target:
                if boundary == "judge-pending/0":
                    original(key, artifact_id)
                raise Crash()
            return original(key, artifact_id)

        monkeypatch.setattr(c.learning, "bind", interrupted)
        with pytest.raises(Crash):
            c.invoke()
        count = len(c.judges[0].calls)
        monkeypatch.setattr(c.learning, "bind", original)
        output = c.invoke()
        body = artifact_body(output)
        assert body["assessment_status"] == (
            "judge_unknown" if boundary == "judge-pending/0" else "scored"
        )
        assert len(c.judges[0].calls) == (1 if boundary == "input" else count)
        assert c.invoke() == output


def test_report_only_observation_does_not_start_or_lock_judge_call(tmp_path: Path) -> None:
    with case(tmp_path) as c:
        report = c.invoke(allow_calls=False)
        assert artifact_body(report)["assessment_status"] == "not_requested"
        assert not c.judges[0].calls
        assert not c.learning.artifacts("evaluation-judge-pending")
        assert c.learning.binding(uuid5(c.operation, "result")) is None
        assert artifact_body(c.invoke())["assessment_status"] == "scored"
        assert len(c.judges[0].calls) == 1


def test_fallback_preserves_primary_unknown_and_second_known_score(tmp_path: Path) -> None:
    judges = (Judge(JudgeOutcome(status="invalid", may_have_been_sent=True)), Judge(timeout=31))
    with case(tmp_path, judges) as c:
        output = c.invoke()
        body = artifact_body(output)
        assert [x["outcome"]["status"] for x in body["attempts"]] == ["invalid", "scored"]
        assert body["score"] == 1 and all(len(j.calls) == 1 for j in judges)
        assert c.invoke(allow_calls=False) == output
        assert all(len(j.calls) == 1 for j in judges)


def test_pending_unknown_never_uses_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with case(tmp_path, (Judge(), Judge(timeout=31))) as c:

        async def crash(request: JudgeRequest) -> JudgeOutcome:
            raise Crash()

        monkeypatch.setattr(c.judges[0], "judge", crash)
        with pytest.raises(Crash):
            c.invoke()
        output = c.invoke(allow_calls=False)
        assert artifact_body(output)["assessment_status"] == "judge_unknown"
        assert len(artifact_body(output)["attempts"]) == 1
        assert not c.judges[1].calls


def test_missing_reference_never_calls_judge(tmp_path: Path) -> None:
    with case(tmp_path) as c:
        result = c.invoke(expected_answer=None)
        assert artifact_body(result)["assessment_status"] == "missing_reference"
        assert artifact_body(result)["score"] is None and not c.judges[0].calls
        assert c.invoke(expected_answer=None) == result


def test_oversized_canonical_answer_is_unknown_without_a_judge_send(tmp_path: Path) -> None:
    with case(tmp_path) as c:
        answer = "x" * 65537
        context = replace(
            demo_context(),
            run_id=uuid4(),
            external_task_id="evaluation/one",
            input=replace(demo_context().input, message_id=uuid4(), text="How much?"),
        )
        c.run_id = context.run_id
        asyncio.run(
            DurableRollout(
                context,
                c.runtime,
                ScriptedModel((Reply(text=f"<answer>{answer}</answer>"),)),
                DurableFakeTools(c.runtime),
            ).run()
        )
        state = c.runtime.state(c.run_id, rebuild=True)
        assert state.result is not None and state.result.final_answer is not None
        assert state.result.final_answer.text == answer
        result = c.invoke()
        body = artifact_body(result)
        assert body["assessment_status"] == "judge_unknown" and body["score"] is None
        assert body["input_validation_error"] == "judge_request_contract"
        assert body["final_commit_event_id"] == str(state.result.final_commit_event_id)
        assert body["final_answer_sha256"] == sha256_text(answer)
        assert not body["attempts"] and not c.judges[0].calls
        assert not c.learning.artifacts("evaluation-judge-pending")
        assert c.invoke() == result and c.invoke(allow_calls=False) == result


def test_missing_then_completed_run_is_not_frozen_as_missing(tmp_path: Path) -> None:
    with case(tmp_path) as c:
        context = replace(
            demo_context(),
            run_id=uuid4(),
            external_task_id="evaluation/one",
            input=replace(demo_context().input, message_id=uuid4(), text="How much?"),
        )
        c.run_id = context.run_id
        observation = c.invoke()
        assert artifact_body(observation)["run_status"] == "missing"
        assert not c.judges[0].calls
        assert c.learning.binding(uuid5(c.operation, "input")) is None
        asyncio.run(
            DurableRollout(context, c.runtime, SumModel(), DurableFakeTools(c.runtime)).run()
        )
        assert artifact_body(c.invoke())["assessment_status"] == "scored"


def test_cancellation_is_durable_and_propagates_without_fallback(tmp_path: Path) -> None:
    with case(tmp_path, (Judge(), Judge(timeout=31))) as c:

        async def run() -> None:
            started = asyncio.Event()

            async def block(request: JudgeRequest) -> JudgeOutcome:
                started.set()
                await asyncio.Event().wait()
                return JudgeOutcome(status="scored", score=1)

            c.judges[0].judge = block  # type: ignore[method-assign]
            task = asyncio.create_task(c.score())
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(run())
        result = c.invoke()
        assert artifact_body(result)["assessment_status"] == "judge_unknown"
        assert artifact_body(result)["attempts"][0]["outcome"]["status"] == "cancelled"
        assert not c.judges[1].calls
