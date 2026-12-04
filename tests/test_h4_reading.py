"""H4 protocol envelopes, failure provenance and original-image input boundaries."""

import asyncio
import base64
import io
from dataclasses import replace
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest

from insrc.domain.codec import ContractError, strict_json, to_data
from insrc.domain.contracts import RunContext
from insrc.durable.storage_support import StoreError, StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.knowledge.contracts import canonical, digest
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import KnowledgeArtifact, artifact_body
from insrc.learning.generation import GenerationBudget, OpenAITextGateway, TextExecutor, TextReply
from insrc.learning.multimodal import InputImageResolver, OpenAIReadingGateway
from insrc.learning.reading import ReadingPolicy, ReadingPolicyV2, prepare_reading
from insrc.learning.reading_protocol import (
    READING_IMAGE_RECIPE,
    READING_PROMPT_VERSION,
    READING_PROMPTS,
    parse_reading_json,
)
from insrc.learning.store import LearningStore
from tests.test_knowledge_reading import ScriptedText, publish_experiences, task
from tests.test_learning_multimodal import config, png
from tests.test_learning_retrieval import FixtureVectors


@pytest.mark.parametrize("envelope", ["bare", "fence"])
def test_complete_bounded_json_envelopes(envelope: str) -> None:
    text = '{"queries":["verify scale before measurement"]}'
    if envelope == "fence":
        text = "```json\r\n" + text + "\r\n```"
    value, observed = parse_reading_json(text, 256)
    assert value == {"queries": ["verify scale before measurement"]}
    assert observed == ("json-fence" if envelope == "fence" else "bare-json")


@pytest.mark.parametrize(
    "text",
    [
        'Explanation\n{"queries":["a"]}',
        '```json\n{"queries":["a"]}\n```\nextra',
        '```json\n{"queries":["a"]}\n```\n```json\n{}\n```',
        '```json\n{"queries":["a"]}',
        '```python\n{"queries":["a"]}\n```',
        '{"queries":["a"],"queries":["b"]}',
        '```json\n{"queries":["a"],"queries":["b"]}\n```',
        '{"queries":[NaN]}',
        '{"queries":["a"]} {}',
    ],
)
def test_parser_does_not_repair_or_extract_untrusted_content(text: str) -> None:
    with pytest.raises(ContractError):
        parse_reading_json(text, 256)
    with pytest.raises(ContractError):
        parse_reading_json(" " * 257 + "{}", 256)


def test_v2_fences_work_legacy_results_stay_bound_and_cannot_upgrade_in_place(
    tmp_path: Path,
) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        revision = publish_experiences(knowledge, ("Inspect and verify scale.",))[0]
        model = ScriptedText(
            {
                "decompose": '```json\n{"queries":["measure with verified scale"]}\n```',
                "rewrite": "```json\n" + canonical({str(revision): "Check scale first."}) + "\n```",
            }
        )
        context, old_operation = task(), uuid4()
        executor = TextExecutor(learning, model, uuid4())
        old_policy = ReadingPolicy(mode="experience", decompose=True, rewrite=True)
        new_policy = ReadingPolicyV2(mode="experience", decompose=True, rewrite=True)

        def prepare(policy: ReadingPolicy, operation: UUID) -> KnowledgeArtifact:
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

        old = prepare(old_policy, old_operation)
        assert prepare(old_policy, old_operation) == old
        with pytest.raises(StoreError, match="binding_conflict"):
            prepare(new_policy, old_operation)
        new = prepare(new_policy, uuid4())
        assert old != new
        assert artifact_body(old)["queries"] == [context.input.text]
        new_body = artifact_body(new)
        assert new_body["queries"] == [context.input.text, "measure with verified scale"]
        assert new_body["selected"][0]["text"] == "Check scale first."
        assert all(decision["validation_status"] == "valid" for decision in new_body["decisions"])
        assert all(
            decision["response_envelope"] == "json-fence" for decision in new_body["decisions"]
        )


@pytest.mark.parametrize(
    ("response", "generation_status", "error_code", "validation"),
    [
        (
            TextReply(status="unknown", error_code="transport_error", may_have_been_sent=True),
            "unknown",
            "transport_error",
            "not_attempted",
        ),
        (
            TextReply(status="failed", error_code="http_error", may_have_been_sent=True),
            "failed",
            "http_error",
            "not_attempted",
        ),
        ('```json\n{"queries":[]}\n```', "succeeded", None, "invalid"),
    ],
)
def test_fallback_retains_actual_failure_category(
    tmp_path: Path,
    response: str | TextReply,
    generation_status: str,
    error_code: str | None,
    validation: str,
) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        executor = TextExecutor(learning, ScriptedText({"decompose": response}), uuid4())
        reading = asyncio.run(
            prepare_reading(
                task(),
                knowledge,
                learning,
                FixtureVectors(),
                operation_id=uuid4(),
                policy=ReadingPolicyV2(mode="experience", decompose=True),
                executor=executor,
            )
        )
        decision = artifact_body(reading)["decisions"][0]
        assert decision["status"] == "failed_raw_query"
        assert decision["generation_status"] == generation_status
        assert decision["generation_error_code"] == error_code
        assert decision["validation_status"] == validation
        failures = [a for a in learning.artifacts() if a.kind == "generation-validation-failure"]
        assert len(failures) == (1 if validation == "invalid" else 0)


def test_deferred_budget_is_not_invalid_model_output(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        model = ScriptedText()
        executor = TextExecutor(
            learning, model, uuid4(), GenerationBudget(max_reserved_output_tokens=1)
        )
        reading = asyncio.run(
            prepare_reading(
                task(),
                knowledge,
                learning,
                FixtureVectors(),
                operation_id=uuid4(),
                policy=ReadingPolicyV2(mode="experience", decompose=True),
                executor=executor,
            )
        )
        decision = artifact_body(reading)["decisions"][0]
        assert decision["generation_status"] == "deferred"
        assert decision["validation_status"] == "not_attempted"
        assert decision["generation_error_code"] is not None and not model.calls


def test_rewrite_foreign_ids_are_not_repaired_or_injected(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        publish_experiences(knowledge, ("Canonical guidance.",))
        model = ScriptedText(
            {"rewrite": "```json\n" + canonical({str(uuid4()): "Wrong ID"}) + "\n```"}
        )
        reading = asyncio.run(
            prepare_reading(
                task(),
                knowledge,
                learning,
                FixtureVectors(),
                operation_id=uuid4(),
                policy=ReadingPolicyV2(mode="experience", rewrite=True),
                executor=TextExecutor(learning, model, uuid4()),
            )
        )
        body = artifact_body(reading)
        assert body["decisions"][0]["validation_error"] == "invalid_rewrite"
        assert body["selected"][0]["text"] == "Canonical guidance."


def image_context(store: RuntimeStore) -> RunContext:
    context = task()
    ref = store.files.prepare(
        io.BytesIO(png()),
        run_id=context.run_id,
        action_id=None,
        media_type="image/png",
        width=8,
        height=6,
    )
    return replace(context, input=replace(context.input, images=(ref,)))


@pytest.mark.parametrize("operation", ["decompose", "rewrite", "adapt"])
def test_reading_sends_original_pixels_with_versioned_prompt_and_no_labels(
    tmp_path: Path,
    operation: str,
) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as runtime:
        context = image_context(runtime)
        ref = context.input.images[0]
        with pytest.raises(StoreError, match="artifact_not_registered"):
            runtime.artifact(ref.artifact_id)
        resolver = InputImageResolver(context, runtime)
        gateway = OpenAIReadingGateway(config(), resolver)
        payload: dict[str, object] = {
            "question": context.input.text,
            "image_refs": [to_data(ref)],
            "image_mode": READING_IMAGE_RECIPE,
        }
        if operation in {"rewrite", "adapt"}:
            payload["experiences"] = {}
        if operation == "adapt":
            payload["skill"] = "Check observations."
        body = gateway.build_body(operation, canonical(payload))
        wire = strict_json(canonical(body))
        assert READING_PROMPTS[operation] in wire["messages"][0]["content"]
        assert wire["messages"][1]["content"][1]["image_url"]["url"] == (
            "data:image/png;base64," + base64.b64encode(png()).decode()
        )
        assert ("response_format" in wire) == (operation != "adapt")
        assert gateway.prompt_version(operation) == READING_PROMPT_VERSION
        assert gateway.identity != OpenAITextGateway(config()).identity
        assert (
            gateway.identity
            != OpenAIReadingGateway(config(), resolver, structured_json=False).identity
        )
        with pytest.raises(ContractError, match="Unexpected reading input fields"):
            gateway.build_body(
                operation, canonical({**payload, "reference_answer": "SECRET_LABEL"})
            )
        with pytest.raises(ContractError, match="Undeclared reading input image"):
            resolver.read(replace(ref, artifact_id=uuid4()))
        with pytest.raises(ContractError, match="Undeclared reading input image"):
            resolver.read(replace(ref, run_id=uuid4()))


def test_image_integrity_failure_prevents_provider_request(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as runtime:
        context = image_context(runtime)
        ref = context.input.images[0]
        # The fixture owns this blob; corruption must fail before any HTTP request.
        runtime.files.blob_path(ref.sha256).write_bytes(b"corrupt")

        def unexpected(request: httpx.Request) -> httpx.Response:
            pytest.fail("corrupt input reached provider")

        gateway = OpenAIReadingGateway(
            config(),
            InputImageResolver(context, runtime),
            transport=httpx.MockTransport(unexpected),
        )
        reply = asyncio.run(
            gateway.generate(
                "decompose",
                canonical(
                    {
                        "question": context.input.text,
                        "image_refs": [to_data(ref)],
                        "image_mode": READING_IMAGE_RECIPE,
                    }
                ),
            )
        )
        assert reply.status == "failed" and not reply.may_have_been_sent


def test_wire_response_reaches_injection_with_original_provenance_and_no_persisted_pixels(
    tmp_path: Path,
) -> None:
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        context = image_context(runtime)
        revision = publish_experiences(knowledge, ("Inspect the scale before measurement.",))[0]
        requests: list[dict[str, object]] = []

        def respond(request: httpx.Request) -> httpx.Response:
            body = strict_json(request.content.decode())
            requests.append(body)
            text = (
                '{"queries":["verify scale calibration"]}'
                if len(requests) == 1
                else canonical({str(revision): "Validate the calibration before measuring."})
            )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "```json\n" + text + "\n```",
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                },
            )

        gateway = OpenAIReadingGateway(
            config(),
            InputImageResolver(context, runtime),
            transport=httpx.MockTransport(respond),
        )
        executor = TextExecutor(learning, gateway, uuid4())
        operation = uuid4()
        policy = ReadingPolicyV2(mode="experience", decompose=True, rewrite=True)
        result = asyncio.run(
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
        body = artifact_body(result)
        assert body["selected"] == [
            {
                "kind": "experience",
                "identity": str(revision),
                "text": "Validate the calibration before measuring.",
            }
        ]
        assert "Validate the calibration" in body["injection_text"]
        assert len(requests) == 2
        for artifact in learning.artifacts():
            assert "data:image" not in artifact.body_json
            assert base64.b64encode(png()).decode() not in artifact.body_json
            data = artifact_body(artifact)
            if artifact.kind in {"generation", "generation-content", "generation-request"}:
                assert data["prompt_version"] == READING_PROMPT_VERSION
            if artifact.kind in {"generation-content", "generation-request"}:
                assert data["prompt_sha256"] == digest(READING_PROMPTS[data["operation"]])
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
                )
            )
            == result
        )
        assert len(requests) == 2
