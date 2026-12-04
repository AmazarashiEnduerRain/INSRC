"""Offline accumulation image transport, source integrity and durable cache boundaries."""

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

from insrc.adapters.openai_compatible import ModelConfig
from insrc.demo import demo_context
from insrc.domain.codec import ContractError, strict_json, to_data
from insrc.domain.contracts import ArtifactRef, RunStarted
from insrc.durable.contracts import AppendCommand, Fact
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.knowledge.contracts import canonical
from insrc.learning.generation import GenerationBudget, OpenAITextGateway, TextExecutor
from insrc.learning.multimodal import (
    MultimodalPolicy,
    OpenAIMultimodalGateway,
    RuntimeImageResolver,
)
from insrc.learning.store import LearningStore


def config() -> ModelConfig:
    return ModelConfig(
        base_url="http://127.0.0.1:1/v1",
        model="offline-multimodal-fixture",
        api_key_env=None,
        allow_loopback_http=True,
        max_output_tokens=128,
    )


def png(color: str = "red") -> bytes:
    with Image.new("RGB", (8, 6), color) as image:
        stream = io.BytesIO()
        image.save(stream, "PNG")
        return stream.getvalue()


def register(
    store: RuntimeStore, payloads: tuple[bytes, ...], *, mime: str = "image/png", width: int = 8
) -> tuple[ArtifactRef, ...]:
    context = replace(demo_context(), run_id=uuid4())
    refs = tuple(
        store.files.prepare(
            io.BytesIO(data),
            run_id=context.run_id,
            action_id=None,
            media_type=mime,
            width=width,
            height=6,
        )
        for data in payloads
    )
    context = replace(context, input=replace(context.input, images=refs))
    store.append(
        AppendCommand(
            target=store.identity,
            command_id=uuid4(),
            run_id=context.run_id,
            kind="create",
            expected_seq=0,
            facts=(Fact(payload=RunStarted(context=context)),),
        )
    )
    return refs


class Transport:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(strict_json(request.content.decode()))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "Visible fixture evidence.",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 31, "completion_tokens": 7, "total_tokens": 38},
            },
        )


def test_caption_sends_target_then_original_and_keeps_pixels_out_of_learning_history(
    tmp_path: Path,
) -> None:
    image_bytes = (png(), png("blue"))
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        LearningStore(tmp_path / "learning", uuid4()) as learning,
    ):
        refs = register(runtime, image_bytes)
        transport = Transport()
        gateway = OpenAIMultimodalGateway(
            config(),
            RuntimeImageResolver({refs[0].run_id: runtime}),
            step_output_tokens={"caption": 64},
            transport=httpx.MockTransport(transport.respond),
        )
        executor = TextExecutor(learning, gateway, uuid4(), observe_only=True, category="caption")
        inputs: dict[str, object] = {
            "question": "Which object is red?",
            "image_refs": [to_data(ref) for ref in refs],
        }
        first = asyncio.run(executor.run(uuid4(), "caption", inputs))
        assert strict_json(first.body_json)["prompt_version"] == "text-accumulation/v1"
        assert asyncio.run(executor.run(uuid4(), "caption", inputs)) == first
        assert len(transport.requests) == 1
        wire = transport.requests[0]
        assert wire["max_completion_tokens"] == 64 and "tools" not in wire
        blocks = wire["messages"][1]["content"]
        assert strict_json(blocks[0]["text"])["question"] == inputs["question"]
        for block, payload in zip(blocks[1:], image_bytes, strict=True):
            assert (
                block["image_url"]["url"]
                == "data:image/png;base64," + base64.b64encode(payload).decode()
            )
        history = canonical([to_data(artifact) for artifact in learning.artifacts()])
        assert "data:image" not in history
        assert all(base64.b64encode(payload).decode() not in history for payload in image_bytes)
        usage = executor.scope.usage()
        assert usage["external_calls"] == 1 and usage["cache_hits"] == 1
        assert usage["known_input_tokens"] == 31 and usage["known_output_tokens"] == 7


@pytest.mark.parametrize("operation", ["summary", "critique"])
def test_sample_steps_support_text_only_and_multiple_declared_original_images(
    tmp_path: Path,
    operation: str,
) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake(), max_active_runs=8) as runtime:
        first = register(runtime, (png(),))[0]
        second = register(runtime, (png("blue"),))[0]
        transport = Transport()
        gateway = OpenAIMultimodalGateway(
            config(),
            RuntimeImageResolver({first.run_id: runtime, second.run_id: runtime}),
            transport=httpx.MockTransport(transport.respond),
        )
        reply = asyncio.run(
            gateway.generate(
                operation, canonical({"image_refs": [to_data(first), to_data(second)]})
            )
        )
        assert reply.status == "succeeded" and reply.usage.output_tokens == 7
        assert len(transport.requests[0]["messages"][1]["content"]) == 3
        text = OpenAITextGateway(config(), transport=httpx.MockTransport(transport.respond))
        assert asyncio.run(text.generate(operation, "{}")).status == "succeeded"
        rejected = asyncio.run(
            text.generate(operation, canonical({"image_refs": [to_data(first)]}))
        )
        assert rejected.status == "failed" and not rejected.may_have_been_sent
        assert len(transport.requests) == 2


@pytest.mark.parametrize(
    "mutation",
    [
        "absent",
        "duplicate",
        "count",
        "unregistered",
        "foreign",
        "width",
        "mime",
        "size",
        "sha",
        "path",
    ],
)
def test_bad_image_references_never_reach_transport(tmp_path: Path, mutation: str) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as runtime:
        ref = register(runtime, (png(),))[0]
        transport = Transport()
        refs: list[object] = [to_data(ref)]
        if mutation == "absent":
            refs = []
        elif mutation == "duplicate":
            refs *= 2
        elif mutation == "count":
            refs *= 17
        elif mutation == "path":
            refs = ["C:/private-image.png"]
        else:
            variants: dict[str, dict[str, Any]] = {
                "unregistered": {"artifact_id": uuid4()},
                "foreign": {"run_id": uuid4()},
                "width": {"width": 9},
                "mime": {"media_type": "image/jpeg"},
                "size": {"byte_size": ref.byte_size + 1},
                "sha": {"sha256": "0" * 64},
            }
            refs = [to_data(replace(ref, **variants[mutation]))]
        gateway = OpenAIMultimodalGateway(
            config(),
            RuntimeImageResolver({ref.run_id: runtime}),
            transport=httpx.MockTransport(transport.respond),
        )
        reply = asyncio.run(gateway.generate("caption", canonical({"image_refs": refs})))
        assert reply.status == "failed" and not reply.may_have_been_sent
        assert not transport.requests


@pytest.mark.parametrize("mismatch", ["mime", "dimensions", "invalid-bytes", "corrupt-blob"])
def test_registration_does_not_replace_actual_image_content_validation(
    tmp_path: Path,
    mismatch: str,
) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as runtime:
        ref = register(
            runtime,
            (b"not-an-image" if mismatch == "invalid-bytes" else png(),),
            mime="image/jpeg" if mismatch == "mime" else "image/png",
            width=9 if mismatch == "dimensions" else 8,
        )[0]
        if mismatch == "corrupt-blob":
            runtime.files.blob_path(ref.sha256).write_bytes(b"corrupt")
        transport = Transport()
        gateway = OpenAIMultimodalGateway(
            config(),
            RuntimeImageResolver({ref.run_id: runtime}),
            transport=httpx.MockTransport(transport.respond),
        )
        reply = asyncio.run(gateway.generate("caption", canonical({"image_refs": [to_data(ref)]})))
        assert reply.status == "failed" and not reply.may_have_been_sent
        assert not transport.requests


@pytest.mark.parametrize("limit", ["image", "total", "wire"])
def test_resource_limits_reject_whole_request_without_truncation_or_external_charge(
    tmp_path: Path,
    limit: str,
) -> None:
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        LearningStore(tmp_path / "learning", uuid4()) as learning,
    ):
        refs = register(runtime, (png(), png("blue")))
        policy = {
            "image": MultimodalPolicy(max_image_bytes=1),
            "total": MultimodalPolicy(max_total_image_bytes=refs[0].byte_size),
            "wire": MultimodalPolicy(max_request_bytes=1),
        }[limit]
        transport = Transport()
        gateway = OpenAIMultimodalGateway(
            config(),
            RuntimeImageResolver({refs[0].run_id: runtime}),
            policy=policy,
            transport=httpx.MockTransport(transport.respond),
        )
        executor = TextExecutor(learning, gateway, uuid4(), GenerationBudget(max_calls=1))
        result = asyncio.run(
            executor.run(uuid4(), "caption", {"image_refs": [to_data(ref) for ref in refs]})
        )
        assert strict_json(result.body_json)["status"] == "failed"
        assert not transport.requests
        assert executor.scope.usage()["external_calls"] == 0
        assert executor.scope.usage()["local_attempts"] == 1


def test_caption_cache_identity_covers_context_images_and_survives_reopen(tmp_path: Path) -> None:
    scope = uuid4()
    with RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime:
        refs = register(runtime, (png(), png("blue")))
        transport = Transport()
        gateway = OpenAIMultimodalGateway(
            config(),
            RuntimeImageResolver({refs[0].run_id: runtime}),
            transport=httpx.MockTransport(transport.respond),
        )
        inputs: dict[str, object] = {"question": "A", "image_refs": [to_data(refs[0])]}
        with LearningStore(tmp_path / "learning", uuid4()) as learning:
            executor = TextExecutor(learning, gateway, scope)
            first = asyncio.run(executor.run(uuid4(), "caption", inputs))
        with LearningStore(tmp_path / "learning") as learning:
            executor = TextExecutor(learning, gateway, scope)
            assert asyncio.run(executor.run(uuid4(), "caption", inputs)) == first
            asyncio.run(executor.run(uuid4(), "caption", {**inputs, "question": "B"}))
            asyncio.run(
                executor.run(
                    uuid4(), "caption", {**inputs, "image_refs": [to_data(ref) for ref in refs]}
                )
            )
            assert len(transport.requests) == 3
            assert executor.scope.usage()["external_calls"] == 3


def test_policy_rejects_unbounded_values() -> None:
    with pytest.raises(ContractError):
        MultimodalPolicy(max_images=17)
    with pytest.raises(ContractError):
        MultimodalPolicy(max_image_bytes=8 * 1024 * 1024 + 1)
    with pytest.raises(ContractError):
        MultimodalPolicy(max_total_image_bytes=16 * 1024 * 1024 + 1)


def test_multimodal_gateway_reuses_text_wire_for_skill_extraction(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as runtime:
        ref = register(runtime, (png(),))[0]
        transport = Transport()
        gateway = OpenAIMultimodalGateway(
            config(),
            RuntimeImageResolver({ref.run_id: runtime}),
            transport=httpx.MockTransport(transport.respond),
        )
        inputs = canonical(
            {
                "trajectories": [],
                "evidence": {"caption": "Red object", "image_refs": [to_data(ref)]},
            }
        )
        reply = asyncio.run(gateway.generate("extract", inputs))
        assert reply.status == "succeeded"
        assert transport.requests[0]["messages"][1]["content"] == inputs
        assert "data:image" not in canonical(transport.requests)
