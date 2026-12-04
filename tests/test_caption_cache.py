"""Auditable opt-in caption caching preserves per-trajectory provenance and C4 guards."""

import asyncio
import io
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from PIL import Image

from insrc.adapters.fakes import Reply, ScriptedModel
from insrc.adapters.http import JsonHttp
from insrc.adapters.images import ingest_bytes
from insrc.adapters.openai_compatible import ModelConfig
from insrc.adapters.registry import (
    ToolEvidence,
    ToolOutput,
    ToolRegistry,
    ToolSpec,
    object_schema,
)
from insrc.demo import demo_context
from insrc.domain.codec import ContractError, strict_json, to_data
from insrc.domain.contracts import RunContext, ToolCall
from insrc.domain.hashing import sha256_bytes
from insrc.durable.contracts import CallPolicy, QueryStatus, RecoveryKind
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.experiments.usage import experiment_usage
from insrc.knowledge.contracts import digest
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.accumulation import accumulate
from insrc.learning.budget import GenerationBudget
from insrc.learning.caption_cache import (
    CAPTION_CACHE_PROFILE,
    caption_cache_key,
    validate_caption_cache_profile,
)
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.generation import (
    ACCUMULATION_PROMPT_VERSION,
    ACCUMULATION_PROMPTS,
    MAINTENANCE_PROMPTS,
    PROMPTS,
    AuditedTextReply,
    TextExecutor,
    TextReply,
    operation_prompt,
)
from insrc.learning.multimodal import (
    MultimodalPolicy,
    OpenAIMultimodalGateway,
    RuntimeImageResolver,
)
from insrc.learning.production import SkillPolicy, SkillSample, _sample_inputs, produce_skill
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.runtime import freeze_trajectory
from insrc.learning.store import LearningStore
from insrc.workflow.application import WorkflowSession
from insrc.workflow.config import load_workflow_config
from insrc.workflow.fixtures import FixtureActor, WorkflowFixtureGateway
from insrc.workflow.observations import ObservedText
from tests.test_accumulation import Gateway, policy

NOW = datetime(2026, 12, 4, tzinfo=UTC)


def png(color: str = "red") -> bytes:
    """Create a deterministic in-memory PNG test image."""
    stream = io.BytesIO()
    with Image.new("RGB", (16, 16), color) as image:
        image.save(stream, format="PNG")
    return stream.getvalue()


CROP = ToolSpec(
    name="crop",
    description="Emit one cropped image observation.",
    schema_json=object_schema({"step": {"type": "integer", "minimum": 1, "maximum": 10}}),
    recovery=RecoveryKind.READ_ONLY,
)


class CropBackend:
    """Test tool backend returning a deterministic image payload on invoke."""

    version = "crop-fixture/v1"

    def __init__(self, image_bytes: bytes) -> None:
        self.image_bytes = image_bytes

    async def invoke(
        self,
        context: RunContext,
        call: ToolCall,
        policy: CallPolicy,
        attempt: UUID,
        commit_event: UUID,
        start_event: UUID,
    ) -> ToolOutput:
        return ToolOutput(text="cropped", images=(self.image_bytes,))

    async def reconcile(
        self,
        context: RunContext,
        call: ToolCall,
        policy: CallPolicy,
        attempt: UUID,
        query: UUID,
    ) -> ToolEvidence:
        return ToolEvidence(QueryStatus.UNKNOWN)


def _model_config(model: str = "caption-model") -> ModelConfig:
    return ModelConfig(
        base_url="http://127.0.0.1:1/v1",
        model=model,
        api_key_env=None,
        allow_loopback_http=True,
    )


def _completion_payload(
    text: str, *, prompt_tokens: int = 20, completion_tokens: int = 5
) -> dict[str, Any]:
    return {
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": text},
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _freeze_visual_rollout(
    runtime: RuntimeStore,
    *,
    question: str,
    original_images: tuple[bytes, ...],
    tool_calls: int = 0,
    tool_image: bytes | None = None,
    external_task_id: str = "sample-1",
) -> tuple[RunContext, KnowledgeArtifact]:
    run_id = uuid4()
    base = demo_context()
    orig_refs = tuple(
        ingest_bytes(runtime.files, raw, run_id=run_id, action_id=None) for raw in original_images
    )
    allowed = ("crop",) if tool_calls > 0 else ()
    context = replace(
        base,
        run_id=run_id,
        external_task_id=external_task_id,
        input=replace(base.input, text=question, images=orig_refs),
        config=replace(base.config, allowed_tools=allowed),
    )
    replies: tuple[Reply, ...] = tuple(
        Reply(calls=(("crop", json.dumps({"step": idx + 1})),)) for idx in range(tool_calls)
    ) + (Reply(text="<answer>42</answer>"),)
    backend_entries = ((CROP, CropBackend(tool_image or png("blue"))),) if tool_calls > 0 else ()
    tools = ToolRegistry(runtime, backend_entries)
    asyncio.run(DurableRollout(context, runtime, ScriptedModel(replies), tools).run())
    return context, freeze_trajectory(runtime, context.run_id)


def _sample(task_id: str, *trajectories: KnowledgeArtifact) -> SkillSample:
    return SkillSample(
        external_task_id=task_id,
        trajectory_ids=tuple(item.artifact_id for item in trajectories),
    )


def _run_pair_caption_cache(
    tmp_path: Path,
    *,
    caption_cache_profile: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    orig_png = png("red")
    tool_png = png("blue")
    requests_wire: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        wire = strict_json(request.content.decode())
        requests_wire.append(wire)
        content = wire["messages"][1]["content"]
        image_blocks = [item for item in content if item["type"] == "image_url"]
        label = "CAPTION_TOOL" if len(image_blocks) > 1 else "CAPTION_ORIG"
        return httpx.Response(200, json=_completion_payload(label))

    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        ctx1, t1 = _freeze_visual_rollout(
            runtime,
            question="Count the blue shapes carefully.",
            original_images=(orig_png,),
            tool_calls=2,
            tool_image=tool_png,
        )
        ctx2, t2 = _freeze_visual_rollout(
            runtime,
            question="Count the blue shapes carefully.",
            original_images=(orig_png,),
            tool_calls=1,
            tool_image=tool_png,
        )
        assert len(artifact_body(t1)["artifact_refs"]) == 3
        assert len(artifact_body(t2)["artifact_refs"]) == 2
        learning.put(t1)
        learning.put(t2)
        anchor = learning.put(t1)
        gateway = Gateway()
        caption_gw = OpenAIMultimodalGateway(
            _model_config(),
            RuntimeImageResolver({ctx1.run_id: runtime, ctx2.run_id: runtime}),
            transport=httpx.MockTransport(respond),
            attempt_telemetry=True,
        )
        result = asyncio.run(
            accumulate(
                knowledge,
                learning,
                uuid4(),
                (_sample("sample-1", t1, t2),),
                gateway=gateway,
                caption_gateway=caption_gw,
                created_at=NOW,
                policy=policy(),
                caption_cache_profile=caption_cache_profile,
            )
        )
        body = artifact_body(result)
        assert body["status"] == "completed"
        evidence = artifact_body(learning.artifact(body["samples"][0]["evidence_id"]))
        assert len(evidence["captions"]) == 5
        assert {row["ref"]["run_id"] for row in evidence["captions"]} == {
            str(ctx1.run_id),
            str(ctx2.run_id),
        }
        assert len(learning.artifacts("generation-content")) == 5 + 4
        selected = tuple(
            item.artifact_id
            for item in learning.artifacts_since(anchor.artifact_id)
            if item.kind != "trajectory"
        )
        usage = experiment_usage(
            runtime,
            learning,
            run_ids=(),
            learning_artifact_ids=selected,
            usage_audit_profile="explicit-usage-reasons/v1",
        )
        details = {
            "body": body,
            "evidence": evidence,
            "usage": usage,
            "cache_uses": [artifact_body(a) for a in learning.artifacts("generation-cache-use")],
            "gen_contents": [artifact_body(a) for a in learning.artifacts("generation-content")],
            "gen_inputs": [artifact_body(a) for a in learning.artifacts("generation-input")],
            "gen_requests": [artifact_body(a) for a in learning.artifacts("generation-request")],
            "accum_input": artifact_body(learning.artifacts("accumulation-input")[0]),
            "cache_use_parents": [a.parents for a in learning.artifacts("generation-cache-use")],
        }
    return requests_wire, details


def test_within_trajectory_and_cross_rollout_caption_cache_and_usage_v3_audit(
    tmp_path: Path,
) -> None:
    requests_wire, details = _run_pair_caption_cache(
        tmp_path, caption_cache_profile=CAPTION_CACHE_PROFILE
    )
    assert len(requests_wire) == 2
    assert details["accum_input"]["caption_cache_profile"] == CAPTION_CACHE_PROFILE
    assert len(details["cache_uses"]) == 3
    for use_body, parents in zip(details["cache_uses"], details["cache_use_parents"], strict=True):
        assert isinstance(use_body["cache_key"], str) and len(use_body["cache_key"]) == 64
        assert use_body["content_id"] in parents
        assert use_body["result_id"] in parents

    caption_contents = [item for item in details["gen_contents"] if item["operation"] == "caption"]
    assert len(caption_contents) == 5
    assert all("cache_key" not in item for item in caption_contents)
    traj_ids_seen = [strict_json(item["inputs_json"])["trajectory_id"] for item in caption_contents]
    assert len(set(traj_ids_seen)) == 2
    caption_inputs = [item for item in details["gen_inputs"] if item["operation"] == "caption"]
    caption_requests = [item for item in details["gen_requests"] if item["operation"] == "caption"]
    assert len(caption_inputs) == 5 and all(
        isinstance(item.get("cache_key"), str) for item in caption_inputs
    )
    assert len(caption_requests) == 2 and all(
        isinstance(item.get("cache_key"), str) for item in caption_requests
    )

    usage = details["usage"]
    assert usage["usage_version"] == "experiment-observed-usage/v3"
    caption_role = usage["roles"]["caption"]
    assert caption_role["http_attempts"] == 2
    assert caption_role["physical_attempts"] == 2
    assert caption_role["cache_hits"] == 3
    assert caption_role["known_total_tokens"] == 50
    cache_rows = [
        row for row in usage["call_rows"] if row["role"] == "caption" and row["cache_hit"]
    ]
    assert len(cache_rows) == 3
    for row in cache_rows:
        assert row["usage_missing_reasons"] == ["cache_reuse"]
        relations = {ref["relation"] for ref in row["source_refs"]}
        assert {"observation", "cache_source"} <= relations


def test_caption_cache_misses_when_question_changes(tmp_path: Path) -> None:
    orig_png = png("red")
    calls = 0

    def respond(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_completion_payload(f"DESC_{calls}"))

    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        ctx1, t1 = _freeze_visual_rollout(
            runtime,
            question="First question?",
            original_images=(orig_png,),
            external_task_id="q1",
        )
        ctx2, t2 = _freeze_visual_rollout(
            runtime,
            question="Second question?",
            original_images=(orig_png,),
            external_task_id="q2",
        )
        learning.put(t1)
        learning.put(t2)
        caption_gw = OpenAIMultimodalGateway(
            _model_config(),
            RuntimeImageResolver({ctx1.run_id: runtime, ctx2.run_id: runtime}),
            transport=httpx.MockTransport(respond),
            attempt_telemetry=True,
        )
        asyncio.run(
            accumulate(
                knowledge,
                learning,
                uuid4(),
                (_sample("q1", t1), _sample("q2", t2)),
                gateway=Gateway(),
                caption_gateway=caption_gw,
                created_at=NOW,
                policy=policy(),
                caption_cache_profile=CAPTION_CACHE_PROFILE,
            )
        )
        assert calls == 2
        assert not learning.artifacts("generation-cache-use")


def test_caption_cache_misses_on_original_context_image_change_or_reorder(
    tmp_path: Path,
) -> None:
    orig_a, orig_b, orig_c = png("red"), png("green"), png("yellow")
    tool_img = png("blue")
    caption_calls: list[int] = []

    def respond(request: httpx.Request) -> httpx.Response:
        wire = strict_json(request.content.decode())
        image_blocks = [
            item for item in wire["messages"][1]["content"] if item["type"] == "image_url"
        ]
        caption_calls.append(len(image_blocks))
        return httpx.Response(200, json=_completion_payload(f"DESC_{len(caption_calls)}"))

    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        ctx1, t1 = _freeze_visual_rollout(
            runtime,
            question="Compare views.",
            original_images=(orig_a, orig_b),
            tool_calls=1,
            tool_image=tool_img,
            external_task_id="base",
        )
        ctx2, t2 = _freeze_visual_rollout(
            runtime,
            question="Compare views.",
            original_images=(orig_a, orig_c),
            tool_calls=1,
            tool_image=tool_img,
            external_task_id="changed",
        )
        ctx3, t3 = _freeze_visual_rollout(
            runtime,
            question="Compare views.",
            original_images=(orig_b, orig_a),
            tool_calls=1,
            tool_image=tool_img,
            external_task_id="reordered",
        )
        resolver = RuntimeImageResolver(
            {ctx1.run_id: runtime, ctx2.run_id: runtime, ctx3.run_id: runtime}
        )
        caption_gw = OpenAIMultimodalGateway(
            _model_config(), resolver, transport=httpx.MockTransport(respond)
        )
        refs_base = artifact_body(t1)["artifact_refs"]
        refs_changed = artifact_body(t2)["artifact_refs"]
        refs_reordered = artifact_body(t3)["artifact_refs"]
        # Direct key check: changing or reordering original context images alters key for target tool image.
        k_base = caption_cache_key(
            question="Compare views.",
            image_refs=[refs_base[2], refs_base[0], refs_base[1]],
            gateway=caption_gw,
            prompt_version=ACCUMULATION_PROMPT_VERSION,
            prompt_sha256=digest(ACCUMULATION_PROMPTS["caption"]),
            output_limit=128,
        )
        k_changed = caption_cache_key(
            question="Compare views.",
            image_refs=[refs_changed[2], refs_changed[0], refs_changed[1]],
            gateway=caption_gw,
            prompt_version=ACCUMULATION_PROMPT_VERSION,
            prompt_sha256=digest(ACCUMULATION_PROMPTS["caption"]),
            output_limit=128,
        )
        k_reordered = caption_cache_key(
            question="Compare views.",
            image_refs=[refs_reordered[2], refs_reordered[0], refs_reordered[1]],
            gateway=caption_gw,
            prompt_version=ACCUMULATION_PROMPT_VERSION,
            prompt_sha256=digest(ACCUMULATION_PROMPTS["caption"]),
            output_limit=128,
        )
        assert len({k_base, k_changed, k_reordered}) == 3

        for item in (t1, t2, t3):
            learning.put(item)
        asyncio.run(
            accumulate(
                knowledge,
                learning,
                uuid4(),
                (_sample("base", t1), _sample("changed", t2), _sample("reordered", t3)),
                gateway=Gateway(),
                caption_gateway=caption_gw,
                created_at=NOW,
                policy=policy(),
                caption_cache_profile=CAPTION_CACHE_PROFILE,
            )
        )
        # All 3 tool-image captions (len == 3 image blocks each) missed cache and invoked transport.
        assert caption_calls.count(3) == 3


def test_caption_cache_misses_when_model_policy_prompt_or_output_limit_changes(
    tmp_path: Path,
) -> None:
    calls = 0

    def respond(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_completion_payload(f"DESC_{calls}"))

    orig_png = png("red")
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        ctx1, t1 = _freeze_visual_rollout(
            runtime, question="Q?", original_images=(orig_png,), external_task_id="a"
        )
        ctx2, t2 = _freeze_visual_rollout(
            runtime, question="Q?", original_images=(orig_png,), external_task_id="b"
        )
        ctx3, t3 = _freeze_visual_rollout(
            runtime, question="Q?", original_images=(orig_png,), external_task_id="c"
        )
        resolver = RuntimeImageResolver(
            {ctx1.run_id: runtime, ctx2.run_id: runtime, ctx3.run_id: runtime}
        )
        gw_m1 = OpenAIMultimodalGateway(
            _model_config("m1"), resolver, transport=httpx.MockTransport(respond)
        )
        gw_m2 = OpenAIMultimodalGateway(
            _model_config("m2"), resolver, transport=httpx.MockTransport(respond)
        )
        gw_policy = OpenAIMultimodalGateway(
            _model_config("m1"),
            resolver,
            policy=MultimodalPolicy(max_image_bytes=4096),
            transport=httpx.MockTransport(respond),
        )
        refs = [artifact_body(t1)["artifact_refs"][0]]
        base_sha = digest(ACCUMULATION_PROMPTS["caption"])
        keys = {
            caption_cache_key(
                question="Q?",
                image_refs=refs,
                gateway=gw_m1,
                prompt_version=ACCUMULATION_PROMPT_VERSION,
                prompt_sha256=base_sha,
                output_limit=128,
            ),
            caption_cache_key(
                question="Q?",
                image_refs=refs,
                gateway=gw_m2,
                prompt_version=ACCUMULATION_PROMPT_VERSION,
                prompt_sha256=base_sha,
                output_limit=128,
            ),
            caption_cache_key(
                question="Q?",
                image_refs=refs,
                gateway=gw_policy,
                prompt_version=ACCUMULATION_PROMPT_VERSION,
                prompt_sha256=base_sha,
                output_limit=128,
            ),
            caption_cache_key(
                question="Q?",
                image_refs=refs,
                gateway=gw_m1,
                prompt_version="text-accumulation/v2",
                prompt_sha256=base_sha,
                output_limit=128,
            ),
            caption_cache_key(
                question="Q?",
                image_refs=refs,
                gateway=gw_m1,
                prompt_version=ACCUMULATION_PROMPT_VERSION,
                prompt_sha256=digest("changed"),
                output_limit=128,
            ),
            caption_cache_key(
                question="Q?",
                image_refs=refs,
                gateway=gw_m1,
                prompt_version=ACCUMULATION_PROMPT_VERSION,
                prompt_sha256=base_sha,
                output_limit=256,
            ),
        }
        assert len(keys) == 6

        for item in (t1, t2, t3):
            learning.put(item)
        for sample_id, traj, cgw in (("a", t1, gw_m1), ("b", t2, gw_m2), ("c", t3, gw_policy)):
            asyncio.run(
                accumulate(
                    knowledge,
                    learning,
                    uuid4(),
                    (_sample(sample_id, traj),),
                    gateway=Gateway(),
                    caption_gateway=cgw,
                    created_at=NOW,
                    policy=policy(),
                    caption_cache_profile=CAPTION_CACHE_PROFILE,
                )
            )
        assert calls == 3
        assert not learning.artifacts("generation-cache-use")


def test_cross_batch_observed_text_hits_across_distinct_resolvers_and_reopen(
    tmp_path: Path,
) -> None:
    orig_png = png("red")
    calls = 0

    def respond(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_completion_payload("REUSED_CROSS_BATCH"))

    with (
        RuntimeStore(tmp_path / "rt1", StoreLimits.fake()) as rt1,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        ctx1, t1 = _freeze_visual_rollout(
            runtime=rt1, question="Same task", original_images=(orig_png,)
        )
        learning.put(t1)
        gw1 = OpenAIMultimodalGateway(
            _model_config(),
            RuntimeImageResolver({ctx1.run_id: rt1}),
            transport=httpx.MockTransport(respond),
            attempt_telemetry=True,
        )
        obs1 = ObservedText(gw1)
        asyncio.run(
            accumulate(
                knowledge,
                learning,
                uuid4(),
                (_sample("sample-1", t1),),
                gateway=Gateway(),
                caption_gateway=obs1,
                created_at=NOW,
                policy=policy(),
                caption_cache_profile=CAPTION_CACHE_PROFILE,
            )
        )
        id1, cache_id1 = obs1.identity, obs1.cache_identity
        assert calls == 1

    with (
        RuntimeStore(tmp_path / "rt2", StoreLimits.fake()) as rt2,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        ctx2, t2 = _freeze_visual_rollout(
            runtime=rt2, question="Same task", original_images=(orig_png,)
        )
        learning.put(t2)
        gw2 = OpenAIMultimodalGateway(
            _model_config(),
            RuntimeImageResolver({ctx2.run_id: rt2}),
            transport=httpx.MockTransport(respond),
            attempt_telemetry=True,
        )
        obs2 = ObservedText(gw2)
        assert obs1.identity != obs2.identity and gw1.identity != gw2.identity
        assert id1 != obs2.identity and cache_id1 == obs2.cache_identity
        second = asyncio.run(
            accumulate(
                knowledge,
                learning,
                uuid4(),
                (_sample("sample-1", t2),),
                gateway=Gateway(),
                caption_gateway=obs2,
                created_at=NOW,
                policy=policy(),
                caption_cache_profile=CAPTION_CACHE_PROFILE,
            )
        )
        assert calls == 1
        uses = learning.artifacts("generation-cache-use")
        assert len(uses) == 1
        ev = artifact_body(learning.artifact(artifact_body(second)["samples"][0]["evidence_id"]))
        assert (
            artifact_body(learning.artifact(ev["captions"][0]["output_id"]))["text"]
            == "REUSED_CROSS_BATCH"
        )


@pytest.mark.parametrize("use_retry", [False, True])
@pytest.mark.parametrize("uncertainty", ["unknown", "interrupted"])
def test_c4_unknown_or_interrupted_prior_blocks_same_cache_key_without_resend(
    tmp_path: Path, use_retry: bool, uncertainty: str
) -> None:
    class LostResponse(BaseException):
        pass

    calls = 0

    class UncertainGateway(Gateway):
        async def generate(self, operation: str, inputs_json: str) -> TextReply:
            nonlocal calls
            calls += 1
            if uncertainty == "interrupted":
                raise LostResponse
            return AuditedTextReply(
                status="unknown",
                error_code="transport_error",
                may_have_been_sent=True,
                transport_attempts=1,
                usage_incomplete=True,
            )

    orig_png = png("red")
    retry = (
        LearningRetryPolicy(max_attempts=2, initial_delay_seconds=0, max_delay_seconds=0)
        if use_retry
        else None
    )
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        _, t1 = _freeze_visual_rollout(
            runtime, question="Same question", original_images=(orig_png,), external_task_id="a"
        )
        _, t2 = _freeze_visual_rollout(
            runtime, question="Same question", original_images=(orig_png,), external_task_id="b"
        )
        learning.put(t1)
        learning.put(t2)
        caption_gw = UncertainGateway()
        if uncertainty == "interrupted":
            with pytest.raises(LostResponse):
                asyncio.run(
                    accumulate(
                        knowledge,
                        learning,
                        uuid4(),
                        (_sample("a", t1),),
                        gateway=Gateway(),
                        caption_gateway=caption_gw,
                        created_at=NOW,
                        policy=policy(),
                        retry_policy=retry,
                        caption_cache_profile=CAPTION_CACHE_PROFILE,
                    )
                )
        else:
            first = asyncio.run(
                accumulate(
                    knowledge,
                    learning,
                    uuid4(),
                    (_sample("a", t1),),
                    gateway=Gateway(),
                    caption_gateway=caption_gw,
                    created_at=NOW,
                    policy=policy(),
                    retry_policy=retry,
                    caption_cache_profile=CAPTION_CACHE_PROFILE,
                )
            )
            assert artifact_body(first)["status"] == ("deferred" if use_retry else "partial")
        calls_after_first = calls
        assert calls_after_first == 1

        blocked = asyncio.run(
            accumulate(
                knowledge,
                learning,
                uuid4(),
                (_sample("b", t2),),
                gateway=Gateway(),
                caption_gateway=Gateway(),
                created_at=NOW,
                policy=policy(),
                retry_policy=retry,
                caption_cache_profile=CAPTION_CACHE_PROFILE,
            )
        )
        assert artifact_body(blocked)["status"] == "deferred"
        assert calls == calls_after_first
        assert not learning.artifacts("generation-cache-use")


def test_failed_and_caller_rejected_caption_results_are_never_cached(tmp_path: Path) -> None:
    orig_png = png("red")
    attempt_num = 0

    class RecoveringCaptionGateway(Gateway):
        async def generate(self, operation: str, inputs_json: str) -> TextReply:
            nonlocal attempt_num
            attempt_num += 1
            if attempt_num == 1:
                return AuditedTextReply(
                    status="failed",
                    error_code="http_error",
                    http_status=500,
                    may_have_been_sent=True,
                    transport_attempts=1,
                )
            return TextReply(status="succeeded", text="RECOVERED_CAPTION")

    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        _, t1 = _freeze_visual_rollout(
            runtime, question="Q?", original_images=(orig_png,), external_task_id="a"
        )
        _, t2 = _freeze_visual_rollout(
            runtime, question="Q?", original_images=(orig_png,), external_task_id="b"
        )
        learning.put(t1)
        learning.put(t2)
        caption_gw = RecoveringCaptionGateway()
        failed_batch = asyncio.run(
            accumulate(
                knowledge,
                learning,
                uuid4(),
                (_sample("a", t1),),
                gateway=Gateway(),
                caption_gateway=caption_gw,
                created_at=NOW,
                policy=policy(),
                caption_cache_profile=CAPTION_CACHE_PROFILE,
            )
        )
        assert artifact_body(failed_batch)["status"] == "partial"
        second_batch = asyncio.run(
            accumulate(
                knowledge,
                learning,
                uuid4(),
                (_sample("b", t2),),
                gateway=Gateway(),
                caption_gateway=caption_gw,
                created_at=NOW,
                policy=policy(),
                caption_cache_profile=CAPTION_CACHE_PROFILE,
            )
        )
        assert artifact_body(second_batch)["status"] == "completed"
        assert attempt_num == 2

    # Caller-rejected succeeded caption must not serve subsequent cache_key lookups.
    with LearningStore(tmp_path / "rejected_learning", uuid4()) as store:
        responses = [
            TextReply(status="succeeded", text="REJECTED_CAPTION"),
            TextReply(status="succeeded", text="ACCEPTED_CAPTION"),
        ]

        class ScriptedCaptionGateway:
            identity = "caption-reject/v1"
            max_output_tokens = 128

            def __init__(self) -> None:
                self.calls = 0

            async def generate(self, operation: str, inputs_json: str) -> TextReply:
                reply = responses[self.calls]
                self.calls += 1
                return reply

        gw = ScriptedCaptionGateway()
        executor = TextExecutor(store, gw, uuid4(), GenerationBudget(max_calls=4))
        shared_key = "b" * 64
        first = asyncio.run(
            executor.run(uuid4(), "caption", {"trajectory_id": "t1"}, cache_key=shared_key)
        )
        executor.reject_result(first, reason="blank_caption")
        second = asyncio.run(
            executor.run(uuid4(), "caption", {"trajectory_id": "t2"}, cache_key=shared_key)
        )
        assert second != first
        assert artifact_body(second)["text"] == "ACCEPTED_CAPTION"
        assert gw.calls == 2
        assert not store.artifacts("generation-cache-use")


def test_default_none_caption_cache_profile_keeps_manifests_and_calls_unchanged(
    tmp_path: Path,
) -> None:
    fixture_toml = tmp_path / "fixture.toml"
    fixture_toml.write_text('[workflow]\nprofile = "fixture"\n', encoding="utf-8")
    base = load_workflow_config(fixture_toml)
    explicit_none = replace(base, caption_cache_profile=None)
    assert "caption_cache_profile" not in base.manifest()
    assert base.manifest() == explicit_none.manifest()

    v4_fixture = load_workflow_config(
        Path(__file__).resolve().parents[1] / "configs" / "workflow.c5-v4.fixture.toml"
    )
    assert v4_fixture.caption_cache_profile is None
    assert "caption_cache_profile" not in v4_fixture.manifest()

    requests_wire, details = _run_pair_caption_cache(tmp_path, caption_cache_profile=None)
    assert len(requests_wire) == 5
    assert "caption_cache_profile" not in details["accum_input"]
    assert details["cache_uses"] == []
    assert details["usage"]["roles"]["caption"]["http_attempts"] == 5
    assert details["usage"]["roles"]["caption"]["cache_hits"] == 0


def test_invalid_caption_cache_profile_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="caption cache profile"):
        validate_caption_cache_profile("unknown/v1")
    fixture_toml = tmp_path / "fixture.toml"
    fixture_toml.write_text('[workflow]\nprofile = "fixture"\n', encoding="utf-8")
    base = load_workflow_config(fixture_toml)
    with pytest.raises(ContractError, match="caption cache profile"):
        replace(base, caption_cache_profile="unknown/v1").manifest()

    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text(
        '[workflow]\nprofile = "fixture"\ncaption_cache_profile = "unknown/v1"\n',
        encoding="utf-8",
    )
    with pytest.raises(ContractError):
        load_workflow_config(bad_toml)

    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        with pytest.raises(ContractError, match="caption cache profile"):
            asyncio.run(
                accumulate(
                    knowledge,
                    learning,
                    uuid4(),
                    (),
                    gateway=Gateway(),
                    created_at=NOW,
                    caption_cache_profile="unknown/v1",
                )
            )


def test_toml_caption_cache_profile_loads_and_runs_through_workflow_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("C6_CAPTION_TEST_KEY", "offline-test-credential")
    (tmp_path / "actor.toml").write_text(
        '[model]\nbase_url="https://offline.example/v1"\nmodel="actor"\n'
        'api_key_env="C6_CAPTION_TEST_KEY" # pragma: allowlist secret\n'
        '[run]\nallowed_tools=["sum"]\nmax_steps=8\n',
        encoding="utf-8",
    )
    img_path = tmp_path / "shared.png"
    with Image.new("RGB", (16, 16), "red") as img:
        img.save(img_path)
    img_sha = sha256_bytes(img_path.read_bytes())

    cfg_path = tmp_path / "workflow.toml"
    cfg_path.write_text(
        """[workflow]
profile = "openai"
actor_config = "actor.toml"
caption_cache_profile = "content-context/v1"
structured_json = true
[generation]
base_url = "https://offline.example/v1"
model = "knowledge"
api_key_env = "C6_CAPTION_TEST_KEY" # pragma: allowlist secret
[caption]
base_url = "https://offline.example/v1"
model = "caption"
api_key_env = "C6_CAPTION_TEST_KEY" # pragma: allowlist secret
[embedding]
base_url = "https://offline.example/v1"
model = "embedding"
model_version = "test-v1"
dimensions = 4
api_key_env = "C6_CAPTION_TEST_KEY" # pragma: allowlist secret
[reading]
min_similarity = -1.0
[maintenance]
min_similarity = -1.0
[accumulation.skill_policy]
final_batch = true
""",
        encoding="utf-8",
    )
    cfg = load_workflow_config(cfg_path)
    assert cfg.caption_cache_profile == CAPTION_CACHE_PROFILE
    assert cfg.manifest()["caption_cache_profile"] == CAPTION_CACHE_PROFILE

    caption_calls = 0
    actor, knowledge = FixtureActor(), WorkflowFixtureGateway()

    async def reply(request: httpx.Request) -> httpx.Response:
        nonlocal caption_calls
        body = json.loads(request.content)
        if body["model"] == "actor":
            return actor.reply(request)
        if body["model"] == "embedding":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": i, "embedding": [1.0, 2.0, 3.0, 4.0]}
                        for i in range(len(body["input"]))
                    ]
                },
            )
        user = body["messages"][1]["content"]
        inputs = user[0]["text"] if isinstance(user, list) else user
        if body["model"] == "caption":
            caption_calls += 1
            text = "Visible red synthetic square."
        else:
            system = body["messages"][0]["content"]
            ops = [
                x
                for x in (*PROMPTS, *ACCUMULATION_PROMPTS, *MAINTENANCE_PROMPTS)
                if system.startswith(operation_prompt(x))
            ]
            assert len(ops) == 1
            text = (await knowledge.generate(ops[0], inputs)).text
        return httpx.Response(
            200, json=_completion_payload(text, prompt_tokens=20, completion_tokens=10)
        )

    original = JsonHttp.__init__

    def install(
        self: JsonHttp,
        base_url: str,
        *,
        api_key_env: str | None,
        allow_loopback_http: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        assert transport is None
        original(
            self,
            base_url,
            api_key_env=api_key_env,
            allow_loopback_http=allow_loopback_http,
            transport=httpx.MockTransport(reply),
        )

    monkeypatch.setattr(JsonHttp, "__init__", install)

    async def run() -> None:
        async with WorkflowSession(tmp_path / "store", cfg) as session:
            run_ids: list[str] = []
            for _ in range(2):
                out = await session.run_request(
                    {
                        "schema_version": "insrc.workflow-request/v1",
                        "operation_id": str(uuid4()),
                        "action": "infer",
                        "question": "What is 20 plus 22?",
                        "external_task_id": "session-vis-1",
                        "images": ["shared.png"],
                    },
                    image_root=tmp_path,
                    expected_image_sha256=(img_sha,),
                )
                run_ids.append(out["result"]["run_id"])
            acc = await session.run_request(
                {
                    "schema_version": "insrc.workflow-request/v1",
                    "operation_id": str(uuid4()),
                    "action": "accumulate",
                    "run_ids": run_ids,
                },
                image_root=tmp_path,
            )
            assert acc["status"] == "completed"
            assert caption_calls == 2
            assert acc["calls_this_process"]["caption"] == 2
            acc_inputs = session.learning.artifacts("accumulation-input")
            assert artifact_body(acc_inputs[0])["caption_cache_profile"] == CAPTION_CACHE_PROFILE
            assert len(session.learning.artifacts("generation-cache-use")) == 4
            caption_contents = [
                a
                for a in session.learning.artifacts("generation-content")
                if artifact_body(a)["operation"] == "caption"
            ]
            assert len(caption_contents) == 6

    asyncio.run(run())


def test_forged_caption_evidence_without_matching_cache_use_still_fails_produce_skill(
    tmp_path: Path,
) -> None:
    orig_png = png("red")

    def respond(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_completion_payload("CAPTURED_RED"))

    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        ctx1, t1 = _freeze_visual_rollout(
            runtime, question="Q?", original_images=(orig_png,), external_task_id="a"
        )
        _, t2 = _freeze_visual_rollout(
            runtime, question="Q?", original_images=(orig_png,), external_task_id="b"
        )
        learning.put(t1)
        learning.put(t2)
        caption_gw = OpenAIMultimodalGateway(
            _model_config(),
            RuntimeImageResolver({ctx1.run_id: runtime}),
            transport=httpx.MockTransport(respond),
        )
        first = asyncio.run(
            accumulate(
                knowledge,
                learning,
                uuid4(),
                (_sample("a", t1),),
                gateway=Gateway(),
                caption_gateway=caption_gw,
                created_at=NOW,
                policy=policy(),
                caption_cache_profile=CAPTION_CACHE_PROFILE,
            )
        )
        t1_ev = artifact_body(learning.artifact(artifact_body(first)["samples"][0]["evidence_id"]))
        t1_output_id = t1_ev["captions"][0]["output_id"]
        t2_ref = artifact_body(t2)["artifact_refs"][0]
        forged_sample = _sample("b", t2)
        forged_evidence = learning.put(
            make_artifact(
                "accumulation-evidence",
                {
                    "sample": to_data(forged_sample),
                    "task_identity": _sample_inputs(learning, (), (forged_sample,))[
                        0
                    ].task_identity,
                    "captions": [{"ref": t2_ref, "output_id": t1_output_id, "status": "succeeded"}],
                    "feedback": [],
                },
                parents=(t2.artifact_id, t1_output_id),
            )
        )
        executor = TextExecutor(learning, Gateway(), uuid4())
        with pytest.raises(ContractError, match="Caption target mismatch"):
            asyncio.run(
                produce_skill(
                    learning,
                    executor,
                    uuid4(),
                    samples=(forged_sample,),
                    created_at=NOW,
                    evidence_ids={"b": forged_evidence.artifact_id},
                    policy=SkillPolicy(refine_enabled=False),
                )
            )
