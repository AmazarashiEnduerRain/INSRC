"""U4 regression suite: rollout-reference/v4 feedback prompts and experience-reference/v2."""

import asyncio
import json
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest

from insrc.domain.codec import ContractError
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.evaluation.judge import JudgeOutcome
from insrc.knowledge.contracts import canonical
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.accumulation import accumulate
from insrc.learning.contracts import artifact_body
from insrc.learning.embeddings import HashEmbedding
from insrc.learning.experience import (
    CRITIQUE_REFERENCE_PROFILE,
    CRITIQUE_REFERENCE_PROFILE_V2,
)
from insrc.learning.feedback_prompts import (
    DIRECT_FEEDBACK_PROFILE,
    DIRECT_FEEDBACK_PROFILE_V3,
    DIRECT_FEEDBACK_PROFILE_V4,
    DIRECT_FEEDBACK_PROMPT_ADDITIONS,
    DIRECT_FEEDBACK_PROMPT_VERSION_V3,
    DIRECT_FEEDBACK_PROMPT_VERSION_V4,
    DIRECT_FEEDBACK_PROMPTS_V3,
    DIRECT_FEEDBACK_PROMPTS_V4,
    FEEDBACK_PROFILE,
    FEEDBACK_PROMPT_ADDITIONS,
    FEEDBACK_PROMPT_VERSION,
)
from insrc.learning.generation import (
    ACCUMULATION_PROMPT_VERSION,
    PROMPT_VERSION,
    OpenAITextGateway,
    TextExecutor,
    operation_prompt,
)
from insrc.learning.generation_correction import (
    INSTRUCTION_SHA256,
    INSTRUCTION_V2_SHA256,
    GenerationCorrectionPolicy,
    request_inputs,
)
from insrc.learning.output_prompts import OUTPUT_PROMPT_ADDITIONS, OUTPUT_PROMPT_VERSION
from insrc.learning.output_protocol import OUTPUT_PROFILE
from insrc.learning.reading import ReadingPolicy, prepare_reading
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.runtime import freeze_trajectory, start_with_reading
from insrc.learning.store import LearningStore
from insrc.workflow.config import load_workflow_config
from insrc.workflow.fixtures import WorkflowFixtureGateway
from tests.experiment_helpers import fixture_config
from tests.test_accumulation import policy
from tests.test_accumulation_operations import NOW
from tests.test_adapters import response
from tests.test_h1_feedback import Judge, collect
from tests.test_knowledge_reading import ScriptedText, publish_experiences
from tests.test_learning_runtime import model_for
from tests.test_skill_production import SOP
from tests.test_skill_sample_production import freeze_runs, sample


def _model() -> Any:
    from insrc.adapters.openai_compatible import ModelConfig

    return ModelConfig(
        base_url="http://127.0.0.1:9999/v1",
        model="fixture",
        api_key_env=None,
        allow_loopback_http=True,
        max_output_tokens=128,
    )


def test_v1_v2_v3_prompts_and_critique_v1_instruction_stay_frozen() -> None:
    v1 = OpenAITextGateway(_model(), feedback_profile=FEEDBACK_PROFILE)
    v2 = OpenAITextGateway(_model(), feedback_profile=DIRECT_FEEDBACK_PROFILE)
    v3 = OpenAITextGateway(_model(), feedback_profile=DIRECT_FEEDBACK_PROFILE_V3)
    v4 = OpenAITextGateway(_model(), feedback_profile=DIRECT_FEEDBACK_PROFILE_V4)
    assert len({v1.identity, v2.identity, v3.identity, v4.identity}) == 4
    for op in ("summary", "critique", "extract"):
        assert v1.prompt_text(op) == operation_prompt(op) + FEEDBACK_PROMPT_ADDITIONS[op]
        assert v1.prompt_version(op) == FEEDBACK_PROMPT_VERSION
        assert v2.prompt_text(op) == operation_prompt(op) + DIRECT_FEEDBACK_PROMPT_ADDITIONS[op]
        assert v2.prompt_version(op) == "rollout-reference-feedback/v2"
        assert v3.prompt_text(op) == DIRECT_FEEDBACK_PROMPTS_V3[op]
        assert v3.prompt_version(op) == DIRECT_FEEDBACK_PROMPT_VERSION_V3
        assert v4.prompt_text(op) == DIRECT_FEEDBACK_PROMPTS_V4[op]
        assert v4.prompt_version(op) == DIRECT_FEEDBACK_PROMPT_VERSION_V4
    for op in ("caption", "decompose", "rewrite", "adapt", "merge", "refine"):
        assert (
            v4.prompt_text(op)
            == v3.prompt_text(op)
            == v2.prompt_text(op)
            == v1.prompt_text(op)
            == operation_prompt(op)
        )
        assert v4.prompt_version(op) == v3.prompt_version(op) == v1.prompt_version(op)
    assert CRITIQUE_REFERENCE_PROFILE == "experience-reference/v1"
    assert CRITIQUE_REFERENCE_PROFILE_V2 == "experience-reference/v2"
    assert INSTRUCTION_V2_SHA256 != INSTRUCTION_SHA256
    corr = request_inputs(
        {},
        GenerationCorrectionPolicy(
            profile=CRITIQUE_REFERENCE_PROFILE_V2,
            context_json=canonical(
                {
                    "snapshot_id": "0" * 64,
                    "allowed_experience_revision_ids": [],
                    "exposed_skill_revision_ids": [],
                }
            ),
        ),
        None,
    )["generation_correction_context"]
    assert isinstance(corr, dict) and corr["profile"] == CRITIQUE_REFERENCE_PROFILE_V2
    assert "canonical revision in experiences" in str(corr["instruction"])
    assert "not task-adapted text in exposure_contexts" in str(corr["instruction"])


def test_v4_direct_supervision_wire_prompts_guardrail_4_and_gt_isolation(tmp_path: Path) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("a", "question", ()),) * 3)
    run_ids = tuple(UUID(artifact_body(t)["run_id"]) for t in trajectories)
    captured: list[dict[str, object]] = []

    def reply(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append(body)
        system = body["messages"][0]["content"]
        if system.startswith(DIRECT_FEEDBACK_PROMPTS_V4["summary"]):
            text = "Observed decisions and mistakes relative to the correct reference answer."
        elif system.startswith(DIRECT_FEEDBACK_PROMPTS_V4["critique"]):
            text = '{"operations": []}'
        else:
            text = SOP
        return httpx.Response(200, json=response(text))

    gateway = OpenAITextGateway(
        _model(),
        feedback_profile=DIRECT_FEEDBACK_PROFILE_V4,
        knowledge_output_profile=OUTPUT_PROFILE,
        transport=httpx.MockTransport(reply),
    )
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        before = tuple(runtime.state(run) for run in run_ids)
        assessment = collect(
            learning,
            runtime,
            run_ids,
            Judge(
                (
                    JudgeOutcome(status="scored", score=1, explanation="match"),
                    JudgeOutcome(status="scored", score=0, explanation="mismatch"),
                    JudgeOutcome(status="transport_error", may_have_been_sent=True),
                )
            ),
        )
        result = asyncio.run(
            accumulate(
                knowledge,
                learning,
                uuid4(),
                (sample("a", *trajectories),),
                gateway=gateway,
                created_at=NOW,
                policy=policy(produce_skill=True),
                rollout_feedback_ids=tuple(artifact_body(assessment)["feedback_ids"]),
                output_profile=OUTPUT_PROFILE,
            )
        )
        assert artifact_body(result)["status"] == "completed"
        assert len(captured) == 4
        contents = {
            artifact_body(item)["operation"]: artifact_body(item)
            for item in learning.artifacts("generation-content")
        }
        assert contents["summary"]["prompt_version"] == DIRECT_FEEDBACK_PROMPT_VERSION_V4
        assert (
            contents["critique"]["prompt_version"]
            == f"{DIRECT_FEEDBACK_PROMPT_VERSION_V4}+{OUTPUT_PROMPT_VERSION}"
        )
        assert (
            contents["extract"]["prompt_version"]
            == f"{DIRECT_FEEDBACK_PROMPT_VERSION_V4}+{OUTPUT_PROMPT_VERSION}"
        )
        assert contents["merge"]["prompt_version"] == f"{PROMPT_VERSION}+{OUTPUT_PROMPT_VERSION}"
        assert contents["summary"]["prompt_version"] != ACCUMULATION_PROMPT_VERSION

        summary_msg = captured[0]["messages"]
        assert isinstance(summary_msg, list)
        summary_sys = summary_msg[0]["content"]
        assert "application/vnd.insrc.reading+json" in summary_sys
        assert "provenance metadata rather than an actor tool or pre-extracted OCR output" in (
            summary_sys
        )

        critique_msg = captured[1]["messages"]
        assert isinstance(critique_msg, list)
        critique_sys = critique_msg[0]["content"]
        assert "canonical_revision" in critique_sys
        assert "exposure_contexts[].exposed_selected" in critique_sys
        assert "NEVER use modify to overwrite an unrelated canonical revision" in critique_sys
        assert "emit add (with modified_from omitted or null)" in critique_sys
        assert OUTPUT_PROMPT_ADDITIONS["critique"] in critique_sys

        extract_msg = captured[2]["messages"]
        assert isinstance(extract_msg, list)
        extract_sys = extract_msg[0]["content"]
        assert "four anti-hallucination guardrails" in extract_sys
        assert "(4) never treat internal runtime or trajectory metadata fields" in extract_sys
        assert "application/vnd.insrc.reading+json" in extract_sys
        assert "pre-extracted OCR data, or actor-callable artifacts" in extract_sys
        assert OUTPUT_PROMPT_ADDITIONS["extract"] in extract_sys

        assert tuple(runtime.state(run) for run in run_ids) == before


def test_accumulate_with_critique_reference_v2_preserves_exposure_contexts_and_retries(
    tmp_path: Path,
) -> None:
    canonical_text = "When reading an analog gauge, count tick marks carefully."
    rewritten_text = "Adapted preview shown during task rollout."
    added_lesson = "When counting dark pillars in shadows, crop ROI cleanly before binarizing."
    operation_id = uuid4()

    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
    ):
        published = publish_experiences(knowledge, (canonical_text,))[0]
        model, tools, context = model_for(runtime, lambda _: httpx.Response(200, json=response()))
        rewrite_model = ScriptedText({"rewrite": canonical({str(published): rewritten_text})})
        reading = asyncio.run(
            prepare_reading(
                context,
                knowledge,
                learning,
                HashEmbedding(),
                operation_id=uuid4(),
                policy=ReadingPolicy(mode="experience", rewrite=True, min_similarity=-1),
                executor=TextExecutor(learning, rewrite_model, uuid4()),
            )
        )
        start_with_reading(context, runtime, reading)
        asyncio.run(DurableRollout(context, runtime, model, tools).run())
        trajectory = learning.put(freeze_trajectory(runtime, context.run_id))

        foreign_id = str(uuid4())
        calls: list[dict[str, Any]] = []

        def reply(request: httpx.Request) -> httpx.Response:
            wire = json.loads(request.content)
            sys_prompt = wire["messages"][0]["content"]
            payload = json.loads(wire["messages"][1]["content"])
            if "Derive concise, general" in sys_prompt:
                calls.append(payload)
                text = (
                    canonical(
                        {
                            "operations": [
                                {
                                    "operation": "modify",
                                    "text": "Bad ref.",
                                    "modified_from": foreign_id,
                                }
                            ]
                        }
                    )
                    if len(calls) == 1
                    else canonical({"operations": [{"operation": "add", "text": added_lesson}]})
                )
            else:
                text = "Summary of rollout with rewritten experience exposure."
            return httpx.Response(200, json=response(text))

        gateway = OpenAITextGateway(
            _model(),
            feedback_profile=DIRECT_FEEDBACK_PROFILE_V4,
            knowledge_output_profile=OUTPUT_PROFILE,
            transport=httpx.MockTransport(reply),
        )
        retry = LearningRetryPolicy(
            max_format_retries=1, initial_delay_seconds=0, max_delay_seconds=0
        )

        def execute() -> Any:
            return asyncio.run(
                accumulate(
                    knowledge,
                    learning,
                    operation_id,
                    (sample(context.external_task_id, trajectory),),
                    gateway=gateway,
                    created_at=NOW,
                    runtimes={context.run_id: runtime},
                    policy=policy(produce_skill=False),
                    output_profile=OUTPUT_PROFILE,
                    retry_policy=retry,
                    critique_reference_profile=CRITIQUE_REFERENCE_PROFILE_V2,
                )
            )

        res = execute()
        body = artifact_body(res)
        assert body["status"] == "completed"
        assert len(calls) == 2
        # Canonical text & exposure_contexts shape stay unchanged for auditability.
        assert calls[0]["experiences"][0]["text"] == canonical_text
        assert calls[0]["experiences"][0]["text_role"] == "canonical_revision"
        assert calls[0]["exposure_contexts"][0]["exposed_selected"] == [
            {"kind": "experience", "identity": str(published), "text": rewritten_text}
        ]
        corr = calls[0]["generation_correction_context"]
        assert corr["profile"] == CRITIQUE_REFERENCE_PROFILE_V2
        assert "canonical revision in experiences" in corr["instruction"]
        assert calls[1]["validation_feedback"]["profile"] == CRITIQUE_REFERENCE_PROFILE_V2
        assert (
            calls[1]["validation_feedback"]["error_code"] == "experience_reference_outside_snapshot"
        )
        req_body = artifact_body(learning.artifacts("accumulation-input")[0])
        assert req_body["critique_reference_profile"] == CRITIQUE_REFERENCE_PROFILE_V2

        created_id = UUID(body["samples"][0]["candidate_ids"][0])
        created = knowledge.revision(created_id)
        assert created.parent_revision_ids == ()
        assert created.text == added_lesson

        # Zero-call reopen.
        before_calls = len(calls)
        reopen = execute()
        assert reopen == res
        assert len(calls) == before_calls


def test_v4_config_and_fixture_gateway_accept_and_reject_missing_retry(tmp_path: Path) -> None:
    path = fixture_config(tmp_path)
    raw = path.read_text(encoding="utf-8")
    v3_text = raw.replace(FEEDBACK_PROFILE, DIRECT_FEEDBACK_PROFILE_V3)
    path.write_text(v3_text, encoding="utf-8")
    v3_manifest = load_workflow_config(path).manifest()

    v4_text = (
        raw.replace(FEEDBACK_PROFILE, DIRECT_FEEDBACK_PROFILE_V4).replace(
            "[workflow]",
            '[workflow]\ncritique_reference_profile="experience-reference/v2"',
            1,
        )
        + "\n[learning_retry]\ninitial_delay_seconds=0\nmax_delay_seconds=0\n"
    )
    path.write_text(v4_text, encoding="utf-8")
    v4_cfg = load_workflow_config(path)
    assert v4_cfg.feedback_profile == DIRECT_FEEDBACK_PROFILE_V4
    assert v4_cfg.critique_reference_profile == CRITIQUE_REFERENCE_PROFILE_V2
    assert v4_cfg.manifest() != v3_manifest

    fx = WorkflowFixtureGateway(feedback_profile=DIRECT_FEEDBACK_PROFILE_V4)
    assert fx.prompt_text("critique") == DIRECT_FEEDBACK_PROMPTS_V4["critique"]
    assert fx.prompt_version("extract") == DIRECT_FEEDBACK_PROMPT_VERSION_V4

    path.write_text(
        raw.replace(
            "[workflow]",
            '[workflow]\ncritique_reference_profile="experience-reference/v2"',
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError):
        load_workflow_config(path)
