"""U3 regression suite: multimodal/v4 reading prompts, rewrite-contract/v2 and min_similarity filtering."""

import asyncio
import math
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest

from insrc.adapters.openai_compatible import ModelConfig
from insrc.domain.codec import ContractError, from_data, strict_json, to_data
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.knowledge.contracts import canonical, digest
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import artifact_body
from insrc.learning.generation import OpenAITextGateway, TextExecutor
from insrc.learning.generation_correction import (
    REWRITE_INSTRUCTION_SHA256,
    REWRITE_INSTRUCTION_V2_SHA256,
    REWRITE_PROFILE,
    REWRITE_PROFILE_V2,
    GenerationCorrectionPolicy,
    request_inputs,
)
from insrc.learning.multimodal import InputImageResolver, LargeImagePolicy, OpenAIReadingGateway
from insrc.learning.reading import (
    ReadingPolicyV2,
    ReadingPolicyV3,
    ReadingPolicyV4,
    prepare_reading,
)
from insrc.learning.reading_protocol import (
    READING_IMAGE_RECIPE,
    READING_IMAGE_RECIPE_V3,
    READING_PROMPT_VERSION,
    READING_PROMPT_VERSION_V3,
    READING_PROMPT_VERSION_V4,
    READING_PROMPTS,
    READING_PROMPTS_V3,
    READING_PROMPTS_V4,
)
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.store import LearningStore
from insrc.workflow.application import build_reading_gateway
from insrc.workflow.config import load_workflow_config
from tests.test_knowledge_reading import publish_experiences
from tests.test_learning_multimodal import config
from tests.test_learning_retrieval import FixtureVectors
from tests.test_reading_image_alignment import context_with_image, inputs

EXPECTED_LEGACY_REWRITE_INSTRUCTION_SHA256 = (
    "4b1829a00a42e6dea92fa7a623aa9afc1d0c637e9ce559fae933c5d282183066"
)


class _CosineMapEmbedding:
    identity = "fixture/reading-v4-cosine/v1"
    dimensions = 2

    def __init__(self, scores_by_text: dict[str, float], query_score: float = 1.0) -> None:
        self.scores_by_text = scores_by_text
        self.query_score = query_score
        self.calls = 0

    async def embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        self.calls += 1
        rows: list[tuple[float, ...]] = []
        for text in texts:
            score = self.scores_by_text.get(text)
            if score is None:
                rows.append((1.0, 0.0))
            else:
                rows.append((score, math.sqrt(max(0.0, 1.0 - score**2))))
        return tuple(rows)


def test_v2_v3_identities_and_rewrite_contract_v1_stay_byte_identical(tmp_path: Path) -> None:
    assert digest(READING_PROMPTS) == digest(
        {
            operation: prompt.replace("resized image derivatives", "original images")
            for operation, prompt in READING_PROMPTS_V3.items()
        }
    )
    v2 = ReadingPolicyV2(decompose=True, rewrite=True)
    v3 = ReadingPolicyV3(decompose=True, rewrite=True)
    v4 = ReadingPolicyV4(decompose=True, rewrite=True)
    assert to_data(v3)["type"] == "ReadingPolicyV3"
    assert to_data(v2)["type"] == "ReadingPolicyV2"
    assert REWRITE_INSTRUCTION_SHA256 == EXPECTED_LEGACY_REWRITE_INSTRUCTION_SHA256
    assert to_data(v4) == {
        **to_data(v3),
        "type": "ReadingPolicyV4",
        "schema_version": "insrc.reading-policy/v4",
    }
    assert from_data(to_data(v4), ReadingPolicyV4) == v4
    for old_cls in (ReadingPolicyV2, ReadingPolicyV3):
        with pytest.raises(ContractError):
            from_data(to_data(v4), old_cls)

    assert REWRITE_PROFILE == "rewrite-contract/v1"
    assert REWRITE_PROFILE_V2 == "rewrite-contract/v2"
    assert REWRITE_INSTRUCTION_V2_SHA256 != REWRITE_INSTRUCTION_SHA256
    corr_ctx = request_inputs(
        {},
        GenerationCorrectionPolicy(
            profile=REWRITE_PROFILE,
            context_json=canonical(
                {"snapshot_id": "0" * 64, "allowed_experience_revision_ids": []}
            ),
        ),
        None,
    )["generation_correction_context"]
    assert isinstance(corr_ctx, dict) and corr_ctx["profile"] == "rewrite-contract/v1"

    with RuntimeStore(tmp_path, StoreLimits.fake()) as runtime:
        context, _ = context_with_image(runtime)
        resolver = InputImageResolver(context, runtime)
        gw_v2 = OpenAIReadingGateway(config(), resolver)
        gw_v3 = OpenAIReadingGateway(config(), resolver, image_recipe=READING_IMAGE_RECIPE_V3)
        gw_v4 = OpenAIReadingGateway(
            config(),
            resolver,
            image_recipe=READING_IMAGE_RECIPE_V3,
            prompt_version=READING_PROMPT_VERSION_V4,
        )
        assert gw_v2.identity == "openai-reading-images/v2/" + digest(
            {
                "text_gateway": OpenAITextGateway(config()).identity,
                "resolver": resolver.identity,
                "policy": to_data(LargeImagePolicy()),
                "prompts": READING_PROMPTS,
                "version": READING_PROMPT_VERSION,
                "image_recipe": READING_IMAGE_RECIPE,
                "structured_json": True,
            }
        )
        assert gw_v3.identity == "openai-reading-images/v3/" + digest(
            {
                "text_gateway": OpenAITextGateway(config()).identity,
                "resolver": resolver.identity,
                "policy": to_data(LargeImagePolicy()),
                "prompts": READING_PROMPTS_V3,
                "version": READING_PROMPT_VERSION_V3,
                "image_recipe": READING_IMAGE_RECIPE_V3,
                "structured_json": True,
            }
        )
        assert gw_v4.identity.startswith("openai-reading-images/v4/")
        assert len({gw_v2.identity, gw_v3.identity, gw_v4.identity}) == 3
        assert gw_v4.prompt_version("rewrite") == READING_PROMPT_VERSION_V4
        assert gw_v4.prompt_text("rewrite") == READING_PROMPTS_V4["rewrite"]
        assert gw_v4.prompt_text("decompose") == READING_PROMPTS_V3["decompose"]
        assert "omit any experience from a different task domain" in gw_v4.prompt_text("rewrite")
        assert "never read, estimate, count, transcribe or compute" in gw_v4.prompt_text("rewrite")
        assert "Never read, count, transcribe, estimate or compute" in gw_v4.prompt_text("adapt")

        with pytest.raises(ContractError, match="Unknown reading prompt version"):
            OpenAIReadingGateway(config(), resolver, prompt_version="multimodal-reading/v9")
        with pytest.raises(ContractError, match="bounded image derivatives"):
            OpenAIReadingGateway(
                config(),
                resolver,
                image_recipe=READING_IMAGE_RECIPE,
                prompt_version=READING_PROMPT_VERSION_V4,
            )


def test_v4_wire_rewrite_contract_v2_retries_foreign_keys_and_accepts_empty_drop(
    tmp_path: Path,
) -> None:
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        context, _ = context_with_image(runtime)
        rid = str(publish_experiences(knowledge, ("Analog gauge tick-counting guidance.",))[0])
        requests: list[dict[str, Any]] = []

        def respond(request: httpx.Request) -> httpx.Response:
            wire = strict_json(request.content.decode())
            requests.append(wire)
            content = (
                canonical({"invented-foreign-id": "Off-domain hallucination."})
                if len(requests) == 1
                else "{}"
            )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": content},
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                },
            )

        gateway = OpenAIReadingGateway(
            config(),
            InputImageResolver(context, runtime),
            image_recipe=READING_IMAGE_RECIPE_V3,
            prompt_version=READING_PROMPT_VERSION_V4,
            transport=httpx.MockTransport(respond),
            attempt_telemetry=True,
        )
        executor = TextExecutor(
            learning,
            gateway,
            uuid4(),
            retry_policy=LearningRetryPolicy(
                max_format_retries=1, initial_delay_seconds=0, max_delay_seconds=0
            ),
        )
        operation = uuid4()
        policy = ReadingPolicyV4(mode="experience", rewrite=True)
        result = asyncio.run(
            prepare_reading(
                context,
                knowledge,
                learning,
                FixtureVectors(),
                operation_id=operation,
                policy=policy,
                executor=executor,
                rewrite_contract_profile=REWRITE_PROFILE_V2,
            )
        )
        body = artifact_body(result)
        assert len(requests) == 2
        assert READING_PROMPTS_V4["rewrite"] in requests[0]["messages"][0]["content"]
        first_payload = strict_json(requests[0]["messages"][1]["content"][0]["text"])
        corr = first_payload["generation_correction_context"]
        assert corr["profile"] == REWRITE_PROFILE_V2
        assert "omit any entry from a different task domain" in corr["instruction"]
        assert "never read, count, transcribe or compute" in corr["instruction"]
        second_payload = strict_json(requests[1]["messages"][1]["content"][0]["text"])
        assert second_payload["validation_feedback"]["profile"] == REWRITE_PROFILE_V2
        assert (
            second_payload["validation_feedback"]["error_code"] == "rewrite_reference_outside_input"
        )
        assert body["selected"] == []
        assert body["omitted"] == [
            {"kind": "experience", "identity": rid, "reason": "rewrite_removed"}
        ]
        assert body["injection_text"] == ""
        assert (
            artifact_body(learning.artifacts("reading-input")[0])["rewrite_contract_profile"]
            == REWRITE_PROFILE_V2
        )
        assert (
            asyncio.run(
                prepare_reading(
                    context,
                    knowledge,
                    learning,
                    FixtureVectors(),
                    operation_id=operation,
                    policy=policy,
                    executor=executor,
                    rewrite_contract_profile=REWRITE_PROFILE_V2,
                )
            )
            == result
        )
        assert len(requests) == 2


def test_v4_wire_rejects_mismatched_feedback_profile(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as runtime:
        context, _ = context_with_image(runtime)
        resolver = InputImageResolver(context, runtime)
        gateway = OpenAIReadingGateway(
            config(),
            resolver,
            image_recipe=READING_IMAGE_RECIPE_V3,
            prompt_version=READING_PROMPT_VERSION_V4,
        )
        base_inputs = strict_json(inputs(context, operation="rewrite"))
        policy_v2 = GenerationCorrectionPolicy(
            profile=REWRITE_PROFILE_V2,
            context_json=canonical(
                {"snapshot_id": "a" * 64, "allowed_experience_revision_ids": []}
            ),
        )
        wired = request_inputs(base_inputs, policy_v2, None)
        gateway.build_body("rewrite", canonical(wired))
        ctx_raw = wired["generation_correction_context"]
        assert isinstance(ctx_raw, dict)
        bad_wired: dict[str, object] = {
            **wired,
            "generation_correction_context": {
                **ctx_raw,
                "profile": REWRITE_PROFILE,
            },
        }
        with pytest.raises(ContractError, match="mismatch"):
            gateway.build_body("rewrite", canonical(bad_wired))


def test_v4_min_similarity_0_35_filters_irrelevant_entries_before_rewrite(tmp_path: Path) -> None:
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        unrelated_text = "Read analog gauge ticks."
        relevant_text = "Count pillars using clean crops."
        unrelated_id = publish_experiences(knowledge, (unrelated_text,))[0]

        # 1. All candidates < 0.35 -> 0 hits, 0 rewrite calls.
        context_low, _ = context_with_image(runtime)
        low_gateway = OpenAIReadingGateway(
            config(),
            InputImageResolver(context_low, runtime),
            image_recipe=READING_IMAGE_RECIPE_V3,
            prompt_version=READING_PROMPT_VERSION_V4,
            transport=httpx.MockTransport(
                lambda _: pytest.fail("No rewrite call expected when min_similarity filters all")
            ),
        )
        res_low = artifact_body(
            asyncio.run(
                prepare_reading(
                    context_low,
                    knowledge,
                    learning,
                    _CosineMapEmbedding({unrelated_text: 0.20}),
                    operation_id=uuid4(),
                    policy=ReadingPolicyV4(mode="experience", rewrite=True, min_similarity=0.35),
                    executor=TextExecutor(learning, low_gateway, uuid4()),
                )
            )
        )
        assert res_low["retrieved"] == [] and res_low["selected"] == []

        # 2. Mixed 0.20 and 0.55 -> only 0.55 reaches rewrite.
        relevant_id = publish_experiences(knowledge, (relevant_text,))[0]
        context_mixed, _ = context_with_image(runtime)
        rewrite_seen: list[dict[str, str]] = []

        def respond(request: httpx.Request) -> httpx.Response:
            wire = strict_json(request.content.decode())
            exps = strict_json(wire["messages"][1]["content"][0]["text"])["experiences"]
            rewrite_seen.append(exps)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": canonical(
                                    {str(relevant_id): "Use clean crops when counting items."}
                                ),
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                },
            )

        mixed_gateway = OpenAIReadingGateway(
            config(),
            InputImageResolver(context_mixed, runtime),
            image_recipe=READING_IMAGE_RECIPE_V3,
            prompt_version=READING_PROMPT_VERSION_V4,
            transport=httpx.MockTransport(respond),
        )
        res_mixed = artifact_body(
            asyncio.run(
                prepare_reading(
                    context_mixed,
                    knowledge,
                    learning,
                    _CosineMapEmbedding({unrelated_text: 0.20, relevant_text: 0.55}),
                    operation_id=uuid4(),
                    policy=ReadingPolicyV4(mode="experience", rewrite=True, min_similarity=0.35),
                    executor=TextExecutor(learning, mixed_gateway, uuid4()),
                )
            )
        )
        assert len(rewrite_seen) == 1
        assert list(rewrite_seen[0]) == [str(relevant_id)]
        assert str(unrelated_id) not in rewrite_seen[0]
        assert [item["identity"] for item in res_mixed["selected"]] == [str(relevant_id)]


def test_workflow_config_and_build_reading_gateway_dispatch_v4_vs_v3(tmp_path: Path) -> None:
    configs = Path(__file__).resolve().parents[1] / "configs"
    for src_name, dst_name in (
        ("adapter.example.toml", "actor.toml"),
        ("training-judge.example.toml", "training-judge.toml"),
    ):
        (tmp_path / dst_name).write_bytes((configs / src_name).read_bytes())
    v3_text = (configs / "workflow.c5-v3.example.toml").read_text(encoding="utf-8")
    cfg_v3 = tmp_path / "workflow_v3.toml"
    cfg_v3.write_text(v3_text, encoding="utf-8")
    cfg_v4 = tmp_path / "workflow_v4.toml"
    cfg_v4.write_text(
        v3_text.replace('profile = "multimodal/v3"', 'profile = "multimodal/v4"')
        .replace(
            'rewrite_contract_profile = "rewrite-contract/v1"',
            'rewrite_contract_profile = "rewrite-contract/v2"',
        )
        .replace("min_similarity = 0.0", "min_similarity = 0.35"),
        encoding="utf-8",
    )
    loaded_v4 = load_workflow_config(cfg_v4)
    loaded_v3 = load_workflow_config(cfg_v3)
    assert type(loaded_v4.reading) is ReadingPolicyV4
    assert loaded_v4.reading.min_similarity == 0.35
    assert loaded_v4.rewrite_contract_profile == REWRITE_PROFILE_V2
    assert type(loaded_v3.reading) is ReadingPolicyV3
    assert loaded_v4.manifest() != loaded_v3.manifest()

    with RuntimeStore(tmp_path / "rt", StoreLimits.fake()) as runtime:
        context, _ = context_with_image(runtime)
        gw_v4 = build_reading_gateway(loaded_v4, context, runtime)
        gw_v3 = build_reading_gateway(loaded_v3, context, runtime)
        assert isinstance(gw_v4, OpenAIReadingGateway) and isinstance(gw_v3, OpenAIReadingGateway)
        assert gw_v4.prompt_version("rewrite") == READING_PROMPT_VERSION_V4
        assert gw_v3.prompt_version("rewrite") == READING_PROMPT_VERSION_V3
        assert gw_v4.identity != gw_v3.identity
        assert gw_v4.identity.startswith("openai-reading-images/v4/")
        assert isinstance(gw_v4.config, ModelConfig)

    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text(
        '[workflow]\nprofile="fixture"\nrewrite_contract_profile="rewrite-contract/v2"\n',
        encoding="utf-8",
    )
    with pytest.raises(ContractError):
        load_workflow_config(bad_cfg)
