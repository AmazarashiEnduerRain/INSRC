"""Model transport, image provenance, tool policy and complete offline adapter runs."""

import asyncio
import hashlib
import io
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from PIL import Image

from insrc.adapters.config import load_config
from insrc.adapters.http import JsonHttp, TransportError, endpoint, json_bytes
from insrc.adapters.images import decode, derivative, ingest_bytes
from insrc.adapters.openai_compatible import PROMPT_VERSION, ModelConfig, OpenAICompatibleModel
from insrc.adapters.registry import (
    SUM,
    SumBackend,
    ToolRegistry,
    check_schema,
)
from insrc.demo import demo_context
from insrc.domain.codec import ContractError, to_json
from insrc.domain.contracts import RunContext, ToolCall
from insrc.domain.model_io import ModelStatus
from insrc.durable.backup import audit, backup, restore
from insrc.durable.contracts import RecoveryKind
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreError, StoreLimits
from insrc.durable.store import RuntimeStore


def response(
    text: str | None = "<answer>42</answer>",
    *,
    calls: list[dict[str, Any]] | None = None,
    finish: str | None = None,
) -> dict[str, Any]:
    return {
        "choices": [
            {
                "index": 0,
                "finish_reason": finish or ("tool_calls" if calls else "stop"),
                "message": {
                    "role": "assistant",
                    "content": text,
                    "tool_calls": calls or [],
                    "reasoning_content": "PRIVATE_REASONING",
                },
            }
        ],
        "usage": {
            "prompt_tokens": 37,
            "completion_tokens": 9,
            "total_tokens": 46,
            "completion_tokens_details": {"reasoning_tokens": 3},
        },
    }


def function(
    name: str = "sum", arguments: str = '{"a":20,"b":22}', call_id: str = "p1"
) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def model_config(**options: Any) -> ModelConfig:
    return ModelConfig(
        **dict(
            {
                "base_url": "http://127.0.0.1:1/v1",
                "model": "fixture-model",
                "api_key_env": None,
                "allow_loopback_http": True,
            },
            **options,
        )
    )


def context_for(model: OpenAICompatibleModel, **options: Any) -> RunContext:
    return replace(
        demo_context(),
        run_id=uuid4(),
        model_id=model.config.model,
        model_version=model.version,
        prompt_version=PROMPT_VERSION,
        **options,
    )


def setup(
    store: RuntimeStore,
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    config: ModelConfig | None = None,
) -> tuple[DurableRollout, ToolRegistry, OpenAICompatibleModel]:
    registry = ToolRegistry(store, ((SUM, SumBackend()),))
    model = OpenAICompatibleModel(
        store, registry, config or model_config(), transport=httpx.MockTransport(handler)
    )
    return DurableRollout(context_for(model), store, model, registry), registry, model


def png(width: int = 80, height: int = 60) -> bytes:
    with Image.new("RGB", (width, height), "red") as image:
        stream = io.BytesIO()
        image.save(stream, "PNG")
        return stream.getvalue()


class Boundary(Exception):
    pass


def stop_at(label: str) -> Callable[[str], None]:
    def fault(actual: str) -> None:
        if label == actual:
            raise Boundary(label)

    return fault


def test_model_tool_end_to_end_audit_replay_and_backup(tmp_path: Path) -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            return httpx.Response(200, json=response(None, calls=[function()]))
        assert payload["messages"][-1]["role"] == "tool"
        assert payload["messages"][-1]["content"] == "42"
        assert (
            payload["messages"][-2]["tool_calls"][0]["id"]
            == payload["messages"][-1]["tool_call_id"]
        )
        return httpx.Response(200, json=response())

    with RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as store:
        runtime, _, _ = setup(store, handler)
        state = asyncio.run(runtime.run())
        assert state.status == "completed" and state.executions == 1 and len(requests) == 2
        assert all(
            a.model_outcome and a.model_outcome.usage.total_tokens == 46 for a in state.actions
        )
        assert (
            state.actions[0].model_outcome
            and state.actions[0].model_outcome.usage.reasoning_output_tokens == 3
        )
        assert store.state(state.context.run_id, rebuild=True) == state
        assert "PRIVATE_REASONING" not in to_json(state)
        assert all(
            "PRIVATE_REASONING" not in to_json(event)
            for event in store.iter_events(state.context.run_id)
        )
        first = state.actions[0].model_prepared
        assert first and first.request_sha256 == hashlib.sha256(json_bytes(requests[0])).hexdigest()
        assert "max_completion_tokens" in requests[0] and "max_tokens" not in requests[0]
        assert not {"temperature", "top_p", "parallel_tool_calls"} & requests[0].keys()
        assert asyncio.run(runtime.run()) == state and len(requests) == 2
        audit(store)
        backup(store, tmp_path / "backup")
    restore(tmp_path / "backup", tmp_path / "restored", StoreLimits.fake())
    with RuntimeStore(tmp_path / "restored", StoreLimits.fake()) as restored:
        assert restored.state(state.context.run_id, rebuild=True) == state
        audit(restored)


@pytest.mark.parametrize(
    "document,status",
    [
        (response(""), ModelStatus.EMPTY),
        ({"choices": [], "usage": {"total_tokens": 5}}, ModelStatus.INVALID),
        (response(None, calls=[function(arguments="[]")]), ModelStatus.INVALID),
        (response(None, calls=[function(), function()]), ModelStatus.INVALID),
        (response(finish="length"), ModelStatus.INVALID),
        (response(finish="content_filter"), ModelStatus.INVALID),
        ({"choices": "invalid"}, ModelStatus.INVALID),
    ],
)
def test_bad_completions_do_not_execute(
    tmp_path: Path, document: dict[str, Any], status: ModelStatus
) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        runtime, _, _ = setup(store, lambda _: httpx.Response(200, json=document))
        state = asyncio.run(runtime.run())
        assert state.status == "failed" and state.executions == 0
        outcome = state.actions[0].model_outcome
        assert outcome and outcome.status is status
        if "usage" in document:
            assert outcome.usage.total_tokens == document["usage"]["total_tokens"]


@pytest.mark.parametrize("code", [301, 401, 403, 429, 500])
def test_http_failure_is_sanitized_and_never_retried(tmp_path: Path, code: int) -> None:
    count = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal count
        count += 1
        return httpx.Response(
            code, text="SENSITIVE_PROVIDER_ERROR", headers={"location": "https://other.test"}
        )

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        runtime, _, _ = setup(store, handler)
        state = asyncio.run(runtime.run())
        assert state.executions == 0 and count == 1
        assert "SENSITIVE_PROVIDER_ERROR" not in to_json(state)
        outcome = state.actions[0].model_outcome
        assert outcome and outcome.http_status == code and outcome.usage.total_tokens is None


def test_missing_key_fails_before_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INSRC_TEST_MISSING_KEY", raising=False)
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        runtime, _, _ = setup(
            store,
            lambda _: pytest.fail("network must not run"),
            config=model_config(api_key_env="INSRC_TEST_MISSING_KEY"),
        )
        state = asyncio.run(runtime.run())
        outcome = state.actions[0].model_outcome
        assert outcome and outcome.status is ModelStatus.PREFLIGHT_ERROR
        assert not outcome.request_may_have_been_sent and state.actions[0].model_prepared is None


def test_secret_echo_and_environment_proxy_are_not_exposed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Synthetic sentinel, deliberately not a usable API credential.
    secret = (
        "fixture-" + "credential-echo-sentinel"
    )  # pragma: allowlist secret - synthetic sentinel
    monkeypatch.setenv("INSRC_TEST_MODEL_AUTH", secret)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer " + secret
        return httpx.Response(200, json=response("<answer>" + secret + "</answer>"))

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        runtime, _, _ = setup(
            store, handler, config=model_config(api_key_env="INSRC_TEST_MODEL_AUTH")
        )
        state = asyncio.run(runtime.run())
        assert state.status == "failed" and secret not in to_json(state)


@pytest.mark.parametrize("cancel", [False, True])
def test_timeout_and_cancellation_are_recorded_without_resend(tmp_path: Path, cancel: bool) -> None:
    calls = 0

    async def run(store: RuntimeStore) -> RunContext:
        entered = asyncio.Event()

        async def handler(_: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            entered.set()
            await asyncio.sleep(10)
            return httpx.Response(200, json=response())

        registry = ToolRegistry(store, ())
        model = OpenAICompatibleModel(
            store, registry, model_config(), transport=httpx.MockTransport(handler)
        )
        context = context_for(
            model,
            config=replace(
                demo_context().config,
                allowed_tools=(),
                model_timeout_seconds=0.02 if not cancel else 2.0,
            ),
        )
        runtime = DurableRollout(context, store, model, registry)
        task = asyncio.create_task(runtime.run())
        await entered.wait()
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task
        outcome = runtime.state.actions[0].model_outcome
        assert outcome and outcome.status is (
            ModelStatus.CANCELLED if cancel else ModelStatus.TIMEOUT
        )
        assert outcome.usage.total_tokens is None and runtime.state.status == "failed"
        assert (await runtime.run()).status == "failed" and calls == 1
        return context

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        context = asyncio.run(run(store))
    with RuntimeStore(tmp_path, StoreLimits.fake()) as reopened:
        assert reopened.state(context.run_id).status == "failed"


@pytest.mark.parametrize("boundary,expected_calls", [("model_prepared", 0), ("model_returned", 1)])
def test_interrupted_model_is_unknown_and_never_resent(
    tmp_path: Path, boundary: str, expected_calls: int
) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=response())

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        runtime, _, _ = setup(store, handler)
        context = runtime.context
        runtime.fault = stop_at(boundary)
        with pytest.raises(Boundary):
            asyncio.run(runtime.run())
        assert calls == expected_calls
    with RuntimeStore(tmp_path, StoreLimits.fake()) as reopened:
        _, registry, model = setup(reopened, handler)
        state = asyncio.run(DurableRollout(context, reopened, model, registry).run())
        outcome = state.actions[0].model_outcome
        assert outcome and outcome.status is ModelStatus.INTERRUPTED
        assert outcome.elapsed_ms is None
        assert calls == expected_calls and state.status == "failed"


@pytest.mark.parametrize(
    "arguments", ['{"a":true,"b":2}', '{"a":1}', '{"a":1,"b":2,"extra":3}', '{"a":1e20,"b":2}']
)
def test_entire_batch_is_rejected_before_any_execution(tmp_path: Path, arguments: str) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        runtime, _, _ = setup(
            store,
            lambda _: httpx.Response(
                200,
                json=response(
                    None, calls=[function(), function(arguments=arguments, call_id="p2")]
                ),
            ),
        )
        state = asyncio.run(runtime.run())
        assert state.status == "failed" and state.executions == 0
        assert state.actions[0].rejection and len(state.actions[0].rejection.call_results) == 2


def test_registry_discovery_allowlist_uncommitted_and_changed_policy(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        runtime, registry, _ = setup(
            store, lambda _: httpx.Response(200, json=response(None, calls=[function()]))
        )
        assert (
            registry.describe(()) == []
            and registry.describe(("sum",))[0]["function"]["name"] == "sum"
        )
        with pytest.raises(ContractError):
            registry.describe(("shell",))
        runtime.start()
        call = ToolCall(call_id=uuid4(), name="sum", arguments_json='{"a":1,"b":2}')
        policy = registry.policy(runtime.context, call)
        with pytest.raises((ContractError, StoreError)):
            asyncio.run(registry.execute(runtime.context, call, policy, uuid4()))
        runtime.fault = stop_at("decision_stored")
        with pytest.raises(Boundary):
            asyncio.run(runtime.run())
        current = runtime.state.actions[-1].calls[0]
        changed = ToolRegistry(
            store, ((replace(SUM, description="changed schema release"), SumBackend()),)
        )
        assert not changed.compatible(current.policy)
        with pytest.raises(StoreError, match="adapter_changed"):
            asyncio.run(DurableRollout(runtime.context, store, runtime.model, changed).run())


def test_image_original_derivative_provenance_and_backup(tmp_path: Path) -> None:
    submitted: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        submitted.append(json.loads(request.content))
        return httpx.Response(200, json=response("<answer>red</answer>"))

    with RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as store:
        runtime, registry, model = setup(store, handler)
        original_bytes = png()
        ref = ingest_bytes(
            store.files, original_bytes, run_id=runtime.context.run_id, action_id=None
        )
        context = replace(runtime.context, input=replace(runtime.context.input, images=(ref,)))
        state = asyncio.run(DurableRollout(context, store, model, registry).run())
        prepared = state.actions[0].model_prepared
        assert prepared and len(prepared.images) == 1
        transformed = prepared.images[0]
        assert transformed.original == ref and transformed.processed.artifact_id != ref.artifact_id
        assert store.artifact(ref.artifact_id) == ref
        content = submitted[0]["messages"][-1]["content"]
        assert content[-1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        assert str(ref.artifact_id) in content[-2]["text"]
        with store.files.open_verified(ref) as stream:
            assert stream.read() == original_bytes
        assert transformed.processed.width and transformed.processed.height
        assert 39000 <= transformed.processed.width * transformed.processed.height <= 40000
        audit(store)
        backup(store, tmp_path / "backup")
    restore(tmp_path / "backup", tmp_path / "restored", StoreLimits.fake())
    with RuntimeStore(tmp_path / "restored", StoreLimits.fake()) as store:
        assert store.state(context.run_id, rebuild=True) == state
        audit(store)


@pytest.mark.parametrize(
    "data",
    [b"bad", b"GIF89a", b"<svg></svg>", b"x" * (8 * 1024 * 1024 + 1)],
    ids=["malformed", "unsupported-gif", "unsupported-svg", "oversized"],
)
def test_invalid_images_rejected(data: bytes) -> None:
    with pytest.raises(ContractError):
        decode(data)


def test_animation_and_extreme_image_limits(tmp_path: Path) -> None:
    with Image.new("RGB", (10, 10), "red") as first, Image.new("RGB", (10, 10), "blue") as second:
        stream = io.BytesIO()
        first.save(stream, "PNG", save_all=True, append_images=[second])
    with pytest.raises(ContractError):
        decode(stream.getvalue())
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        ref = ingest_bytes(store.files, png(16000, 1), run_id=uuid4(), action_id=None)
        derived = derivative(store.files, ref, action_id=uuid4())
        assert derived.processed.width == 4096 and derived.processed.height == 1
        with pytest.raises(ContractError):
            derivative(store.files, replace(ref, width=15999), action_id=uuid4())


@pytest.mark.parametrize(
    "value",
    [
        "http://example.com",
        "https://user:pass@example.com",  # pragma: allowlist secret - invalid URL fixture
        "https://example.com/?key=value",
        "https://example.com/#fragment",
        "file:///tmp/data",
        "https://example.com\\evil",
        "http://localhost:8000",
    ],
)
def test_unsafe_endpoint_rejected(value: str) -> None:
    with pytest.raises(ContractError):
        endpoint(value, True)


def test_unsupported_schema_and_unknown_config_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(ContractError):
        check_schema({"type": "string", "maxLength": 10, "pattern": "anything"})
    with pytest.raises(ContractError):
        replace(SUM, recovery=RecoveryKind.IDEMPOTENT)
    sample = Path(__file__).resolve().parents[1] / "configs/adapter.example.toml"
    config = load_config(sample)
    assert config.run.allowed_tools == ("sum",)
    local = tmp_path / "config.toml"
    local.write_text(
        sample.read_text(encoding="utf-8").replace(
            'model = "REPLACE_WITH_YOUR_MODEL"',
            'model = "m"\napi_key = "forbidden"',  # pragma: allowlist secret - rejected fixture
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError):
        load_config(local)


def test_response_byte_limit_and_transport_errors() -> None:
    async def run() -> None:
        for result in [
            httpx.Response(200, json={"text": "x" * 2000}),
            httpx.Response(
                200, content=b'{"x":1,"x":2}', headers={"content-type": "application/json"}
            ),
            httpx.Response(200, content=b"not json", headers={"content-type": "application/json"}),
        ]:

            def handler(_: httpx.Request, chosen: httpx.Response = result) -> httpx.Response:
                return chosen

            transport = httpx.MockTransport(handler)
            client = JsonHttp(
                "http://127.0.0.1:1",
                api_key_env=None,
                allow_loopback_http=True,
                transport=transport,
            )
            with pytest.raises(TransportError):
                await client.post("/route", b"{}", timeout=1, max_response_bytes=1000)

    asyncio.run(run())
