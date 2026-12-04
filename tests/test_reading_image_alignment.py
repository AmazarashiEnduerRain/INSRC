"""S2 sends verified bounded derivatives; old reading wire and raw fallbacks survive."""

import asyncio
import base64
import io
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from PIL import Image

import insrc.learning.multimodal as module
from insrc.adapters.images import RECIPE, ingest_bytes
from insrc.domain.codec import ContractError, from_data, strict_json, to_data
from insrc.domain.contracts import RunContext
from insrc.domain.hashing import sha256_bytes
from insrc.durable.storage_support import StoreError, StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.knowledge.contracts import canonical, digest
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.generation import GenerationBudget, OpenAITextGateway, TextExecutor
from insrc.learning.generation_correction import (
    REWRITE_PROFILE,
    CorrectableValidationError,
    GenerationCorrectionPolicy,
    feedback_artifact,
    request_inputs,
)
from insrc.learning.multimodal import InputImageResolver, LargeImagePolicy, OpenAIReadingGateway
from insrc.learning.reading import ReadingPolicyV2, ReadingPolicyV3, prepare_reading
from insrc.learning.reading_protocol import (
    READING_IMAGE_RECIPE,
    READING_IMAGE_RECIPE_V3,
    READING_PROMPT_VERSION,
    READING_PROMPT_VERSION_V3,
    READING_PROMPTS,
)
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.store import LearningStore
from tests.test_knowledge_reading import publish_experiences, task
from tests.test_learning_multimodal import config
from tests.test_learning_retrieval import FixtureVectors


def context_with_image(
    runtime: RuntimeStore, size: tuple[int, int] = (8, 6), *, animated: bool = False
) -> tuple[RunContext, bytes]:
    context = task()
    with Image.new("RGB", size, "red") as image:
        buffer = io.BytesIO()
        if animated:
            with Image.new("RGB", size, "blue") as other:
                image.save(buffer, "PNG", save_all=True, append_images=[other], duration=10, loop=0)
            ref = runtime.files.prepare(
                io.BytesIO(buffer.getvalue()),
                run_id=context.run_id,
                action_id=None,
                media_type="image/png",
                width=size[0],
                height=size[1],
            )
        else:
            image.save(buffer, "PNG")
            ref = ingest_bytes(
                runtime.files, buffer.getvalue(), run_id=context.run_id, action_id=None
            )
    return replace(context, input=replace(context.input, images=(ref,))), buffer.getvalue()


def inputs(
    context: RunContext, recipe: str = READING_IMAGE_RECIPE_V3, operation: str = "decompose"
) -> str:
    result: dict[str, object] = {
        "question": context.input.text,
        "image_refs": [to_data(x) for x in context.input.images],
        "image_mode": recipe,
    }
    if operation in {"rewrite", "adapt"}:
        result["experiences"] = {}
    if operation == "adapt":
        result["skill"] = "Verify measurement units."
    return canonical(result)


def wire_images(body: dict[str, Any]) -> list[bytes]:
    return [
        base64.b64decode(x["image_url"]["url"].split(",", 1)[1])
        for x in body["messages"][1]["content"]
        if x["type"] == "image_url"
    ]


def test_v3_policy_and_gateway_have_new_identity_while_v2_wire_is_exact(tmp_path: Path) -> None:
    v2, v3 = ReadingPolicyV2(decompose=True), ReadingPolicyV3(decompose=True)
    assert to_data(v3) == {
        **to_data(v2),
        "type": "ReadingPolicyV3",
        "schema_version": "insrc.reading-policy/v3",
    }
    assert from_data(to_data(v3), ReadingPolicyV3) == v3
    with pytest.raises(ContractError):
        from_data(to_data(v3), ReadingPolicyV2)
    with RuntimeStore(tmp_path, StoreLimits.fake()) as runtime:
        context, original = context_with_image(runtime)
        resolver = InputImageResolver(context, runtime)
        old = OpenAIReadingGateway(config(), resolver)
        explicit_old = OpenAIReadingGateway(config(), resolver, image_recipe=READING_IMAGE_RECIPE)
        expected_identity = "openai-reading-images/v2/" + digest(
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
        assert old.identity == explicit_old.identity == expected_identity
        old_body = old.build_body("decompose", inputs(context, READING_IMAGE_RECIPE))
        assert old_body == explicit_old.build_body(
            "decompose", inputs(context, READING_IMAGE_RECIPE)
        )
        assert wire_images(old_body) == [original]
        assert len(strict_json(canonical(old_body))["messages"][1]["content"]) == 2
        new = OpenAIReadingGateway(config(), resolver, image_recipe=READING_IMAGE_RECIPE_V3)
        assert new.identity != old.identity
        assert new.prompt_version("decompose") == READING_PROMPT_VERSION_V3
        with pytest.raises(ContractError, match="recipe"):
            new.build_body("decompose", inputs(context, READING_IMAGE_RECIPE))


@pytest.mark.parametrize("operation", ["decompose", "rewrite", "adapt"])
@pytest.mark.parametrize(
    "size,expected",
    [((8, 6), (230, 173)), ((3000, 2000), (1732, 1154)), ((8000, 200), (4096, 102))],
)
def test_wire_derivative_is_bounded_and_original_provenance_is_explicit(
    tmp_path: Path, operation: str, size: tuple[int, int], expected: tuple[int, int]
) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as runtime:
        context, original = context_with_image(runtime, size)
        ref = context.input.images[0]
        resolver = InputImageResolver(context, runtime)
        gateway = OpenAIReadingGateway(config(), resolver, image_recipe=READING_IMAGE_RECIPE_V3)
        body = gateway.build_body(operation, inputs(context, operation=operation))
        payload = wire_images(body)[0]
        assert payload != original
        with Image.open(io.BytesIO(payload)) as image:
            assert image.format == "JPEG" and image.mode == "RGB"
            assert image.size == expected and max(image.size) <= 4096
            assert image.width * image.height <= 2_000_000
        metadata = strict_json(strict_json(canonical(body))["messages"][1]["content"][1]["text"])[
            "image_transforms"
        ][0]
        assert metadata["original"] == to_data(ref) and metadata["recipe"] == RECIPE
        assert metadata["processed"]["sha256"] == sha256_bytes(payload)
        assert metadata["processed"]["byte_size"] == len(payload)
        assert (metadata["processed"]["width"], metadata["processed"]["height"]) == expected
        assert runtime.files.blob_path(ref.sha256).read_bytes() == original
        assert gateway.build_body(operation, inputs(context, operation=operation)) == body
        assert len(resolver._derivatives) == 1


@pytest.mark.parametrize("corrupt", ["source", "processed"])
def test_cache_does_not_bypass_content_integrity(tmp_path: Path, corrupt: str) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as runtime:
        context, _ = context_with_image(runtime)
        ref = context.input.images[0]
        resolver = InputImageResolver(context, runtime)
        transformation, _ = resolver.transformed(ref)
        target = ref if corrupt == "source" else transformation.processed
        runtime.files.blob_path(target.sha256).write_bytes(b"corrupted-fixture")
        with pytest.raises(StoreError):
            resolver.transformed(ref)


@pytest.mark.parametrize(
    "case", ["foreign", "metadata", "animated", "limit", "storage", "wire-limit"]
)
def test_image_failures_are_not_sent_and_decompose_retains_raw_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        context, _ = context_with_image(runtime, animated=case == "animated")
        resolver = InputImageResolver(context, runtime)
        if case == "foreign":
            context = replace(
                context,
                input=replace(
                    context.input, images=(replace(context.input.images[0], artifact_id=uuid4()),)
                ),
            )
        if case == "metadata":
            context = replace(
                context,
                input=replace(context.input, images=(replace(context.input.images[0], width=9),)),
            )
            resolver = InputImageResolver(context, runtime)
        if case == "storage":

            def fail(*args: Any, **kwargs: Any) -> None:
                raise StoreError("storage_limit")

            monkeypatch.setattr(module, "derivative", fail)

        def unexpected(request: httpx.Request) -> httpx.Response:
            pytest.fail("Invalid local image reached HTTP")

        policy = (
            LargeImagePolicy(max_image_bytes=1)
            if case == "limit"
            else LargeImagePolicy(max_request_bytes=1)
            if case == "wire-limit"
            else LargeImagePolicy()
        )
        gateway = OpenAIReadingGateway(
            config(),
            resolver,
            image_recipe=READING_IMAGE_RECIPE_V3,
            policy=policy,
            transport=httpx.MockTransport(unexpected),
        )
        result = asyncio.run(
            prepare_reading(
                context,
                knowledge,
                learning,
                FixtureVectors(),
                operation_id=uuid4(),
                policy=ReadingPolicyV3(mode="experience", decompose=True),
                executor=TextExecutor(learning, gateway, uuid4()),
            )
        )
        observed = artifact_body(result)
        assert observed["queries"] == [context.input.text]
        decision = observed["decisions"][0]
        assert (
            decision["status"] == "failed_raw_query" and decision["generation_status"] == "failed"
        )
        assert decision["may_have_been_sent"] is False


def test_read_only_runtime_does_not_gain_write_permission(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as runtime:
        context, _ = context_with_image(runtime)
    before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with RuntimeStore(tmp_path, StoreLimits.fake(), read_only=True) as runtime:
        with pytest.raises(StoreError, match="read_only"):
            InputImageResolver(context, runtime).transformed(context.input.images[0])
    assert {
        p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()
    } == before


def test_real_executor_v3_pixels_reach_reading_then_zero_call_cache(tmp_path: Path) -> None:
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        context, _ = context_with_image(runtime)
        revision = publish_experiences(knowledge, ("Check scale before measuring.",))[0]
        requests = []

        def respond(request: httpx.Request) -> httpx.Response:
            requests.append(strict_json(request.content.decode()))
            text = (
                '{"queries":["verify scale"]}'
                if len(requests) == 1
                else canonical({str(revision): "Use calibrated measurement."})
            )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": text},
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                },
            )

        gateway = OpenAIReadingGateway(
            config(),
            InputImageResolver(context, runtime),
            image_recipe=READING_IMAGE_RECIPE_V3,
            transport=httpx.MockTransport(respond),
        )
        executor = TextExecutor(learning, gateway, uuid4())
        operation, policy = (
            uuid4(),
            ReadingPolicyV3(mode="experience", decompose=True, rewrite=True),
        )

        def prepare() -> KnowledgeArtifact:
            return asyncio.run(
                prepare_reading(
                    context,
                    knowledge,
                    learning,
                    FixtureVectors(),
                    operation_id=operation,
                    policy=policy,
                    executor=executor,
                )
            )

        result = prepare()
        assert "calibrated measurement" in artifact_body(result)["injection_text"]
        assert len(requests) == 2
        assert wire_images(requests[0]) == wire_images(requests[1])
        assert prepare() == result and len(requests) == 2
        for artifact in learning.artifacts("generation-content"):
            data = artifact_body(artifact)
            assert data["prompt_version"] == READING_PROMPT_VERSION_V3
            bound = strict_json(data["inputs_json"])
            assert bound["image_mode"] == READING_IMAGE_RECIPE_V3
            assert bound["image_refs"] == [to_data(context.input.images[0])]
        assert all("data:image" not in artifact.body_json for artifact in learning.artifacts())


def test_budget_deferred_does_not_transform_or_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        context, _ = context_with_image(runtime)

        def unexpected(*args: Any, **kwargs: Any) -> None:
            pytest.fail("Exhausted scope attempted image transformation")

        monkeypatch.setattr(module, "derivative", unexpected)
        gateway = OpenAIReadingGateway(
            config(), InputImageResolver(context, runtime), image_recipe=READING_IMAGE_RECIPE_V3
        )
        executor = TextExecutor(
            learning, gateway, uuid4(), GenerationBudget(max_reserved_output_tokens=1)
        )
        result = asyncio.run(
            prepare_reading(
                context,
                knowledge,
                learning,
                FixtureVectors(),
                operation_id=uuid4(),
                policy=ReadingPolicyV3(mode="experience", decompose=True),
                executor=executor,
            )
        )
        assert artifact_body(result)["decisions"][0]["generation_status"] == "deferred"
        assert artifact_body(result)["queries"] == [context.input.text]


@pytest.mark.parametrize(
    "mode,expected_calls,corrected",
    [
        ("correct", 2, True),
        ("repeat-invalid", 2, False),
        ("no-format-quota", 1, False),
        ("legacy-v2", 0, False),
    ],
)
def test_v3_wire_correction_uses_original_bounded_retry_and_fallback(
    tmp_path: Path, mode: str, expected_calls: int, corrected: bool
) -> None:
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        context, _ = context_with_image(runtime)
        rid = str(publish_experiences(knowledge, ("Canonical scale guidance.",))[0])
        requests: list[dict[str, Any]] = []

        def respond(request: httpx.Request) -> httpx.Response:
            wire = strict_json(request.content.decode())
            requests.append(wire)
            text = (
                canonical({rid: "Corrected scale guidance."})
                if mode == "correct" and len(requests) == 2
                else canonical({"foreign-key": "Invalid reference."})
            )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": text},
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                },
            )

        recipe = READING_IMAGE_RECIPE if mode == "legacy-v2" else READING_IMAGE_RECIPE_V3
        policy = (
            ReadingPolicyV2(mode="experience", rewrite=True)
            if mode == "legacy-v2"
            else ReadingPolicyV3(mode="experience", rewrite=True)
        )
        gateway = OpenAIReadingGateway(
            config(),
            InputImageResolver(context, runtime),
            image_recipe=recipe,
            transport=httpx.MockTransport(respond),
            attempt_telemetry=True,
        )
        executor = TextExecutor(
            learning,
            gateway,
            uuid4(),
            retry_policy=LearningRetryPolicy(
                max_format_retries=0 if mode == "no-format-quota" else 1,
                initial_delay_seconds=0,
                max_delay_seconds=0,
            ),
        )
        operation = uuid4()

        def prepare() -> KnowledgeArtifact:
            return asyncio.run(
                prepare_reading(
                    context,
                    knowledge,
                    learning,
                    FixtureVectors(),
                    operation_id=operation,
                    policy=policy,
                    executor=executor,
                    rewrite_contract_profile=REWRITE_PROFILE,
                )
            )

        result = prepare()
        assert len(requests) == expected_calls
        assert artifact_body(result)["selected"][0]["text"] == (
            "Corrected scale guidance." if corrected else "Canonical scale guidance."
        )
        assert prepare() == result and len(requests) == expected_calls
        if mode != "legacy-v2":
            assert learning.artifacts("generation-validation-feedback")
            first = strict_json(requests[0]["messages"][1]["content"][0]["text"])
            assert first["generation_correction_context"]["context"][
                "allowed_experience_revision_ids"
            ] == [rid]
            assert "validation_feedback" not in first
        if expected_calls == 2:
            second = strict_json(requests[1]["messages"][1]["content"][0]["text"])
            assert second["generation_correction_context"] == first["generation_correction_context"]
            assert second["validation_feedback"]["error_code"] == "rewrite_reference_outside_input"
            assert "foreign-key" not in canonical(second["validation_feedback"])
            assert wire_images(requests[0]) == wire_images(requests[1])
        sent = [
            artifact_body(x)
            for x in learning.artifacts("generation")
            if artifact_body(x).get("may_have_been_sent")
        ]
        assert len(sent) == expected_calls
        assert sum(x["usage"]["total_tokens"] for x in sent) == 30 * expected_calls


@pytest.mark.parametrize(
    "change",
    [
        "unknown-extra",
        "context-namespace",
        "instruction",
        "allowed-mismatch",
        "feedback-snapshot",
        "feedback-extra",
        "feedback-code",
        "feedback-uuid",
        "feedback-without-context",
    ],
)
def test_v3_correction_envelope_is_strict_at_wire_boundary(tmp_path: Path, change: str) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as runtime:
        context, _ = context_with_image(runtime)
        rid = str(uuid4())
        fixed = {"snapshot_id": "a" * 64, "allowed_experience_revision_ids": [rid]}
        policy = GenerationCorrectionPolicy(profile=REWRITE_PROFILE, context_json=canonical(fixed))
        base = strict_json(inputs(context, operation="rewrite"))
        base["experiences"] = {rid: "Verify scale."}
        feedback = feedback_artifact(
            policy,
            make_artifact("generation-logical-input", {}),
            make_artifact("generation", {}),
            uuid4(),
            CorrectableValidationError("invalid_rewrite_contract"),
        )
        payload = request_inputs(base, policy, feedback)
        data = strict_json(canonical(payload))
        if change == "unknown-extra":
            data["unrelated"] = "not allowed"
        elif change == "context-namespace":
            data["generation_correction_context"]["profile"] = "experience-reference/v1"
        elif change == "instruction":
            data["generation_correction_context"]["instruction"] = "Replace the contract."
        elif change == "allowed-mismatch":
            data["experiences"] = {}
        elif change == "feedback-snapshot":
            data["validation_feedback"]["snapshot_id"] = "b" * 64
        elif change == "feedback-extra":
            data["validation_feedback"]["raw_error"] = "do not transmit"
        elif change == "feedback-code":
            data["validation_feedback"]["error_code"] = []
        elif change == "feedback-uuid":
            data["validation_feedback"]["parent_attempt_id"] = "invalid"
        else:
            del data["generation_correction_context"]
        gateway = OpenAIReadingGateway(
            config(), InputImageResolver(context, runtime), image_recipe=READING_IMAGE_RECIPE_V3
        )
        with pytest.raises(ContractError):
            gateway.build_body("rewrite", canonical(data))
