"""Actual sample accumulation boundaries, recovery, budgets and independent Skill output."""

import asyncio
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4, uuid5

import httpx
import pytest

from insrc.domain.codec import ContractError, strict_json
from insrc.domain.model_io import ModelUsage
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreError, StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.knowledge.contracts import PublicationState, canonical
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning import accumulation as accumulation_module
from insrc.learning.accumulation import AccumulationPolicy, SampleFeedback, accumulate
from insrc.learning.contracts import KnowledgeArtifact, make_artifact
from insrc.learning.embeddings import HashEmbedding
from insrc.learning.generation import GenerationBudget, GenerationScope, TextExecutor, TextReply
from insrc.learning.production import SkillPolicy, SkillSample
from insrc.learning.reading import ReadingPolicy, prepare_reading
from insrc.learning.runtime import freeze_trajectory, start_with_reading
from insrc.learning.store import LearningStore
from tests.test_accumulation_operations import NOW
from tests.test_adapters import png, response
from tests.test_knowledge_reading import publish_experiences
from tests.test_learning_runtime import model_for
from tests.test_skill_production import SOP
from tests.test_skill_sample_production import freeze_runs, sample


class Gateway:
    identity = "accumulation-fixture/v1"
    max_output_tokens = 128

    def __init__(
        self, reply: Callable[[str, dict[str, Any]], TextReply | None] | None = None
    ) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.reply = reply

    async def generate(self, operation: str, inputs_json: str) -> TextReply:
        inputs = strict_json(inputs_json)
        self.calls.append((operation, inputs))
        await asyncio.sleep(0)
        result = self.reply(operation, inputs) if self.reply is not None else None
        if result is not None:
            return result
        if operation == "critique":
            text = canonical(
                {"operations": [{"operation": "add", "text": "Check " + inputs["sample_id"]}]}
            )
        elif operation == "summary":
            text = "Compared all supplied trajectories and their visible tool outcomes."
        elif operation == "caption":
            text = "The visible image has a bounded rectangular region."
        else:
            text = SOP
        return TextReply(
            status="succeeded",
            text=text,
            may_have_been_sent=True,
            usage=ModelUsage(input_tokens=10, output_tokens=20, total_tokens=30),
        )


def policy(**changes: Any) -> AccumulationPolicy:
    return AccumulationPolicy(skill_policy=SkillPolicy(refine_enabled=False), **changes)


def run(
    knowledge: KnowledgeStore,
    learning: LearningStore,
    operation_id: UUID,
    groups: tuple[SkillSample, ...],
    gateway: Gateway,
    *,
    chosen_policy: AccumulationPolicy | None = None,
    caption: Gateway | None = None,
    feedback: tuple[SampleFeedback, ...] = (),
    runtimes: dict[UUID, RuntimeStore] | None = None,
) -> KnowledgeArtifact:
    return asyncio.run(
        accumulate(
            knowledge,
            learning,
            operation_id,
            groups,
            gateway=gateway,
            created_at=NOW,
            policy=chosen_policy or policy(),
            caption_gateway=caption,
            feedback=feedback,
            runtimes=runtimes,
        )
    )


def test_two_samples_two_rollouts_have_one_summary_critique_and_sop_per_sample(
    tmp_path: Path,
) -> None:
    trajectories = freeze_runs(
        tmp_path / "runtime",
        (("a", "first question", ()),) * 2 + (("b", "second question", ()),) * 2,
    )
    groups = (sample("a", *trajectories[:2]), sample("b", *trajectories[2:]))
    gateway, opid = Gateway(), uuid4()
    chosen = policy(workers=2)
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        for trajectory in trajectories:
            learning.put(trajectory)
        result = run(knowledge, learning, opid, groups, gateway, chosen_policy=chosen)
        body = strict_json(result.body_json)
        assert body["status"] == "completed"
        assert Counter(step for step, _ in gateway.calls) == {
            "summary": 2,
            "critique": 2,
            "extract": 2,
            "merge": 1,
        }
        assert all(
            len(inputs["trajectories"]) == 2
            for step, inputs in gateway.calls
            if step in {"summary", "extract"}
        )
        assert len(next(inputs for step, inputs in gateway.calls if step == "merge")["sops"]) == 2
        assert (
            body["publication"] == "candidates-only" and body["semantic_quality_verified"] is False
        )
        assert knowledge.capture().entries == () and learning.published() is None
        ids = [UUID(rid) for record in body["samples"] for rid in record["candidate_ids"]]
        assert len(ids) == 2
        assert all(knowledge.current(rid).state == PublicationState.CANDIDATE for rid in ids)
        for record, group in zip(body["samples"], groups, strict=True):
            item = knowledge.revision(UUID(record["candidate_ids"][0]))
            assert set(item.source_event_refs) == {
                UUID(strict_json(learning.artifact(tid).body_json)["final_commit_event_id"])
                for tid in group.trajectory_ids
            }
        assert body["usage"]["job"]["external_calls"] == 7
        assert body["usage"]["experience"]["external_calls"] == 4
        assert body["usage"]["skill"]["external_calls"] == 3
        before = knowledge.statistics()
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        assert run(knowledge, learning, opid, groups, gateway, chosen_policy=chosen) == result
        assert knowledge.statistics() == before
        assert len(gateway.calls) == 7


@pytest.mark.parametrize("failure", ["summary", "critique", "invalid-critique", "unknown-critique"])
def test_failed_experience_stage_preserves_independent_skill_candidate(
    tmp_path: Path, failure: str
) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("a", "question", ()),))
    groups = (sample("a", *trajectories),)

    def reply(step: str, inputs: dict[str, Any]) -> TextReply | None:
        if step == failure:
            return TextReply(status="failed", error_code="http_error", may_have_been_sent=True)
        if step == "critique" and failure == "invalid-critique":
            return TextReply(status="succeeded", text="non JSON critique", may_have_been_sent=True)
        if step == "critique" and failure == "unknown-critique":
            return TextReply(
                status="unknown", error_code="transport_error", may_have_been_sent=True
            )
        return None

    gateway, opid = Gateway(reply), uuid4()
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        learning.put(trajectories[0])
        result = run(knowledge, learning, opid, groups, gateway)
        body = strict_json(result.body_json)
        assert body["status"] == "partial" and body["samples"][0]["status"] == "failed"
        assert (
            body["samples"][0]["candidate_ids"] == [] and knowledge.statistics()["revisions"] == 0
        )
        assert (
            strict_json(learning.artifact(body["skill_result_id"]).body_json)["status"]
            == "candidate"
        )
        extract = next(inputs for step, inputs in gateway.calls if step == "extract")
        assert extract["trajectories"] == [strict_json(trajectories[0].body_json)]
        assert "summary" not in extract and "experiences" not in extract
        assert learning.published() is None
        calls = len(gateway.calls)
        if failure == "summary":
            assert not any(step == "critique" for step, _ in gateway.calls)
        if failure == "invalid-critique":
            assert len(learning.artifacts("generation-validation-failure")) == 1
    gateway.reply = None
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        assert run(knowledge, learning, opid, groups, gateway) == result
        assert len(gateway.calls) == calls


def test_caption_failure_is_audited_without_blocking_skill_or_faking_summary(
    tmp_path: Path,
) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("a", "visual question", (png(),)),))
    groups = (sample("a", *trajectories),)
    caption = Gateway(
        lambda *_: TextReply(
            status="failed", error_code="credential_unavailable", may_have_been_sent=False
        )
    )
    gateway = Gateway()
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        learning.put(trajectories[0])
        result = run(knowledge, learning, uuid4(), groups, gateway, caption=caption)
        body = strict_json(result.body_json)
        assert body["status"] == "partial" and body["samples"][0]["stage"] == "caption"
        assert [step for step, _ in gateway.calls] == ["extract", "merge"]
        assert len(caption.calls) == 1
        evidence = strict_json(learning.artifact(body["samples"][0]["evidence_id"]).body_json)
        assert evidence["captions"][0]["status"] == "failed"
        output = learning.artifact(evidence["captions"][0]["output_id"])
        assert strict_json(output.body_json)["text"] == ""
        assert gateway.calls[0][1]["evidence"]["captions"][0]["text"] is None
        assert (
            strict_json(learning.artifact(body["skill_result_id"]).body_json)["status"]
            == "candidate"
        )
        assert body["usage"]["caption"]["not_sent_attempts"] == 1


def test_caption_deferral_resumes_without_recapturing_finished_images(tmp_path: Path) -> None:
    trajectories = freeze_runs(
        tmp_path / "runtime", (("a", "visual question", (png(20, 20), png(21, 20))),)
    )
    groups = (sample("a", *trajectories),)
    gateway, caption, opid = Gateway(), Gateway(), uuid4()
    chosen = policy(caption_budget=GenerationBudget(max_calls=1))
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        learning.put(trajectories[0])
        first = run(
            knowledge, learning, opid, groups, gateway, caption=caption, chosen_policy=chosen
        )
        body = strict_json(first.body_json)
        assert body["status"] == "deferred" and body["samples"][0]["stage"] == "caption"
        assert body["skill_result_id"] is None and gateway.calls == [] and len(caption.calls) == 1
        assert learning.binding(uuid5(opid, "result")) is None
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        retry = run(
            knowledge, learning, opid, groups, gateway, caption=caption, chosen_policy=chosen
        )
        assert strict_json(retry.body_json)["status"] == "deferred" and len(caption.calls) == 1
        job = GenerationScope(learning, uuid5(opid, "budget"))
        cap = GenerationScope(
            learning,
            uuid5(opid, "caption-budget"),
            chosen.caption_budget,
            parent=job,
            category="caption",
        )
        cap.extend_budget(uuid4(), GenerationBudget(max_calls=2), reason="Explicit test grant")
        completed = run(
            knowledge, learning, opid, groups, gateway, caption=caption, chosen_policy=chosen
        )
        assert strict_json(completed.body_json)["status"] == "completed"
        assert len(caption.calls) == 2
        assert Counter(step for step, _ in gateway.calls) == {
            "summary": 1,
            "critique": 1,
            "extract": 1,
            "merge": 1,
        }


def test_started_summary_is_never_resent_after_reopen(tmp_path: Path) -> None:
    class Crash(BaseException):
        pass

    def interrupt(step: str, _: dict[str, Any]) -> TextReply | None:
        if step == "summary":
            raise Crash()
        return None

    trajectories = freeze_runs(tmp_path / "runtime", (("a", "question", ()),))
    groups = (sample("a", *trajectories),)
    gateway, opid = Gateway(interrupt), uuid4()
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        learning.put(trajectories[0])
        with pytest.raises(Crash):
            run(knowledge, learning, opid, groups, gateway)
        assert learning.binding(uuid5(opid, "result")) is None
    gateway.reply = None
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        first = run(knowledge, learning, opid, groups, gateway)
        assert strict_json(first.body_json)["status"] == "deferred"
        assert strict_json(first.body_json)["samples"][0]["stage"] == "summary"
        assert strict_json(first.body_json)["usage"]["experience"]["pending_attempts"] == 1
        calls = list(gateway.calls)
        second = run(knowledge, learning, opid, groups, gateway)
        assert strict_json(second.body_json)["status"] == "deferred"
        assert gateway.calls == calls
        assert Counter(step for step, _ in calls) == {"summary": 1, "extract": 1, "merge": 1}


def test_parent_budget_remains_spent_after_reopen_and_explicit_extension(tmp_path: Path) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("a", "question", ()),))
    groups = (sample("a", *trajectories),)
    gateway, opid = Gateway(), uuid4()
    chosen = policy(total_budget=GenerationBudget(max_calls=2))
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        learning.put(trajectories[0])
        result = run(knowledge, learning, opid, groups, gateway, chosen_policy=chosen)
        assert strict_json(result.body_json)["status"] == "deferred"
        assert len(gateway.calls) == 2
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        repeated = run(knowledge, learning, opid, groups, gateway, chosen_policy=chosen)
        assert strict_json(repeated.body_json)["usage"]["job"]["external_calls"] == 2
        assert len(gateway.calls) == 2
        job = GenerationScope(learning, uuid5(opid, "budget"), chosen.total_budget)
        job.extend_budget(uuid4(), GenerationBudget(max_calls=4), reason="Explicit test grant")
        completed = run(knowledge, learning, opid, groups, gateway, chosen_policy=chosen)
        assert strict_json(completed.body_json)["status"] == "completed"
        assert strict_json(completed.body_json)["usage"]["job"]["external_calls"] == 4
        assert Counter(step for step, _ in gateway.calls) == {
            "summary": 1,
            "critique": 1,
            "extract": 1,
            "merge": 1,
        }
        assert knowledge.statistics()["revisions"] == 1


def test_only_explicit_authorized_feedback_enters_knowledge_requests(tmp_path: Path) -> None:
    for role in ("ground_truth", "held_out_test", "evaluation", "judge"):
        with pytest.raises(ContractError):
            SampleFeedback(external_task_id="a", role=role, text="label", source_ref="test")
    trajectories = freeze_runs(
        tmp_path / "runtime", (("a", "first question", ()), ("b", "second question", ()))
    )
    groups = (sample("a", trajectories[0]), sample("b", trajectories[1]))
    feedback = (
        SampleFeedback(
            external_task_id="a",
            role="user_feedback",
            text="EXPLICIT_USER_FEEDBACK",
            source_ref="user-message/1",
        ),
        SampleFeedback(
            external_task_id="b",
            role="training_reference",
            text="EXPLICIT_TRAINING_REFERENCE",
            source_ref="training-split/1",
        ),
    )
    gateway = Gateway()
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        for trajectory in trajectories:
            learning.put(trajectory)
        learning.put(
            make_artifact(
                "unrelated-evaluation", {"ground_truth": "HELD_OUT_GT_SENTINEL", "judge_score": 1}
            )
        )
        run(knowledge, learning, uuid4(), groups, gateway, feedback=feedback)
        for step, inputs in gateway.calls:
            encoded = canonical(inputs)
            assert "HELD_OUT_GT_SENTINEL" not in encoded
            if step == "critique":
                expected = feedback[0] if inputs["sample_id"] == "a" else feedback[1]
                other = feedback[1] if inputs["sample_id"] == "a" else feedback[0]
                assert expected.text in encoded and other.text not in encoded
                assert inputs["feedback"][0]["role"] == expected.role


def test_changed_input_identity_is_refused_before_new_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("a", "question", ()),))
    groups = (sample("a", *trajectories),)
    gateway, opid = Gateway(), uuid4()
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        learning.put(trajectories[0])
        run(knowledge, learning, opid, groups, gateway)
        before = list(gateway.calls)
        with pytest.raises(StoreError, match="binding_conflict"):
            run(knowledge, learning, opid, groups, gateway, chosen_policy=policy(workers=2))
        with pytest.raises(StoreError, match="binding_conflict"):
            run(
                knowledge,
                learning,
                opid,
                groups,
                gateway,
                feedback=(
                    SampleFeedback(
                        external_task_id="a",
                        role="user_feedback",
                        text="new feedback",
                        source_ref="user/2",
                    ),
                ),
            )
        monkeypatch.setattr(accumulation_module, "ACCUMULATION_PROMPT_VERSION", "test-new-prompts")
        with pytest.raises(StoreError, match="binding_conflict"):
            run(knowledge, learning, opid, groups, gateway)
        assert gateway.calls == before


@pytest.mark.parametrize("operation", ["modify", "invalid-keep"])
def test_real_exposure_controls_modify_and_invalid_keep_is_sample_local(
    tmp_path: Path, operation: str
) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
    ):
        published = publish_experiences(knowledge, ("Check visible evidence before answering.",))[0]
        model, tools, context = model_for(runtime, lambda _: httpx.Response(200, json=response()))
        reading = asyncio.run(
            prepare_reading(
                context,
                knowledge,
                learning,
                HashEmbedding(),
                operation_id=uuid4(),
                policy=ReadingPolicy(mode="experience", min_similarity=-1),
            )
        )
        start_with_reading(context, runtime, reading)
        asyncio.run(DurableRollout(context, runtime, model, tools).run())
        trajectory = learning.put(freeze_trajectory(runtime, context.run_id))

        def reply(step: str, inputs: dict[str, Any]) -> TextReply | None:
            if step != "critique":
                return None
            assert inputs["experiences"][0]["revision_id"] == str(published)
            return TextReply(
                status="succeeded",
                text=canonical(
                    {
                        "operations": [
                            {
                                "operation": "keep" if operation == "invalid-keep" else "modify",
                                "text": "Check additional evidence.",
                                "modified_from": str(published),
                            }
                        ]
                    }
                ),
                may_have_been_sent=True,
            )

        result = run(
            knowledge,
            learning,
            uuid4(),
            (sample(context.external_task_id, trajectory),),
            Gateway(reply),
            runtimes={context.run_id: runtime},
        )
        body = strict_json(result.body_json)
        assert knowledge.current(published).state == PublicationState.PUBLISHED
        assert (
            strict_json(learning.artifact(body["skill_result_id"]).body_json)["status"]
            == "candidate"
        )
        if operation == "modify":
            created = knowledge.revision(UUID(body["samples"][0]["candidate_ids"][0]))
            assert created.parent_revision_ids == (published,)
            assert created.experience_id == knowledge.revision(published).experience_id
            assert knowledge.current(created.revision_id).state == PublicationState.CANDIDATE
        else:
            assert body["status"] == "partial" and body["samples"][0]["stage"] == "normalization"
            assert body["samples"][0]["candidate_ids"] == []
            assert learning.artifacts("generation-validation-failure")


def test_72_caption_batch_uses_bounded_parent_lists_and_deduplicates_summary_images(
    tmp_path: Path,
) -> None:
    images = tuple(png(20 + index, 20) for index in range(12))
    trajectories = freeze_runs(
        tmp_path / "runtime",
        tuple((name, "question " + name, images) for name in ("a", "a", "b", "b", "c", "c")),
    )
    groups = tuple(
        sample(name, *trajectories[index * 2 : index * 2 + 2])
        for index, name in enumerate(("a", "b", "c"))
    )
    gateway, caption = Gateway(), Gateway()
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        for trajectory in trajectories:
            learning.put(trajectory)
        result = run(knowledge, learning, uuid4(), groups, gateway, caption=caption)
        body = strict_json(result.body_json)
        assert body["status"] == "completed"
        assert len(caption.calls) == 72
        assert len(result.parents) < 128
        for step, inputs in gateway.calls:
            if step in {"summary", "critique"}:
                assert len(inputs["image_refs"]) == 12
                assert len({image["sha256"] for image in inputs["image_refs"]}) == 12
        for _, inputs in caption.calls:
            assert len(inputs["image_refs"]) == 12
            assert len({image["run_id"] for image in inputs["image_refs"]}) == 1
        assert body["usage"]["caption"]["external_calls"] == 72
        assert body["usage"]["experience"]["external_calls"] == 6
        assert body["usage"]["skill"]["external_calls"] == 4


def test_rewritten_exposure_keeps_canonical_source_and_each_rollout_text(tmp_path: Path) -> None:
    canonical_text = "CANONICAL: check visible evidence and compare the alternatives."
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
    ):
        published = publish_experiences(knowledge, (canonical_text,))[0]
        trajectories: list[KnowledgeArtifact] = []
        expected: dict[str, tuple[str, str, str]] = {}
        for index in range(2):
            model, tools, context = model_for(
                runtime, lambda _: httpx.Response(200, json=response())
            )
            rewritten_text = f"ACTUALLY_EXPOSED_ROLLOUT_{index}: use only its selected check."

            def rewrite_reply(
                step: str, _: dict[str, Any], text: str = rewritten_text
            ) -> TextReply | None:
                if step == "rewrite":
                    return TextReply(
                        status="succeeded",
                        text=canonical({str(published): text}),
                        may_have_been_sent=True,
                    )
                return None

            rewriting = Gateway(rewrite_reply)
            rewriting.identity = f"rewrite-fixture/{index}"
            reading = asyncio.run(
                prepare_reading(
                    context,
                    knowledge,
                    learning,
                    HashEmbedding(),
                    operation_id=uuid4(),
                    policy=ReadingPolicy(mode="experience", rewrite=True, min_similarity=-1),
                    executor=TextExecutor(learning, rewriting, uuid4()),
                )
            )
            assert strict_json(reading.body_json)["selected"][0]["text"] == rewritten_text
            start_with_reading(context, runtime, reading)
            asyncio.run(DurableRollout(context, runtime, model, tools).run())
            trajectory = learning.put(freeze_trajectory(runtime, context.run_id))
            trajectories.append(trajectory)
            expected[str(context.run_id)] = (
                trajectory.artifact_id,
                reading.artifact_id,
                rewritten_text,
            )
        gateway = Gateway()
        result = run(
            knowledge,
            learning,
            uuid4(),
            (sample(context.external_task_id, *trajectories),),
            gateway,
            runtimes={UUID(run_id): runtime for run_id in expected},
        )
        assert strict_json(result.body_json)["status"] == "completed"
        critique = next(inputs for step, inputs in gateway.calls if step == "critique")
        assert len(critique["experiences"]) == 1
        source = critique["experiences"][0]
        assert source["revision_id"] == str(published)
        assert source["text"] == canonical_text and source["text_role"] == "canonical_revision"
        assert len(source["appearances"]) == 2
        assert len(critique["exposure_contexts"]) == 2
        for appearance, exposure in zip(
            source["appearances"], critique["exposure_contexts"], strict=True
        ):
            trajectory_id, reading_id, actual_text = expected[appearance["run_id"]]
            assert appearance["role"] == "direct_selection"
            assert appearance["trajectory_id"] == exposure["trajectory_id"] == trajectory_id
            assert appearance["reading_id"] == exposure["reading_id"] == reading_id
            assert appearance["run_id"] == exposure["run_id"]
            assert exposure["exposed_selected"] == [
                {"kind": "experience", "identity": str(published), "text": actual_text}
            ]
            assert exposure["adaptation_inputs"] == []
