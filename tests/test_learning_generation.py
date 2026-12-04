"""Text gateway protocol, durable preflight and cancellation accounting boundaries."""

import asyncio
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4, uuid5

import httpx
import pytest

from insrc.adapters.openai_compatible import ModelConfig
from insrc.domain.codec import ContractError, strict_json, to_data
from insrc.domain.model_io import ModelUsage
from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import canonical, digest
from insrc.learning.contracts import make_artifact
from insrc.learning.generation import (
    LEGACY_PROMPTS,
    GenerationBudget,
    OpenAITextGateway,
    TextExecutor,
    TextReply,
)
from insrc.learning.store import LearningStore


def config() -> ModelConfig:
    return ModelConfig(
        base_url="http://127.0.0.1:1/v1",
        model="offline-text-fixture",
        api_key_env=None,
        allow_loopback_http=True,
        max_output_tokens=128,
    )


def completion() -> dict[str, Any]:
    return {
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Public guidance."},
            }
        ],
        "usage": {
            "prompt_tokens": 7,
            "completion_tokens": 11,
            "total_tokens": 18,
            "completion_tokens_details": {"reasoning_tokens": 2},
        },
    }


@pytest.mark.parametrize(
    "mutate",
    [
        lambda body: body.pop("choices"),
        lambda body: body.update(choices=[]),
        lambda body: body["choices"].append(body["choices"][0]),
        lambda body: body["choices"][0].update(index=False),
        lambda body: body["choices"][0].update(finish_reason="length"),
        lambda body: body["choices"][0]["message"].update(content=None),
        lambda body: body["choices"][0]["message"].update(content=" "),
        lambda body: body["choices"][0]["message"].update(content="中" * 10923),
        lambda body: body["choices"][0]["message"].update(refusal="refused"),
        lambda body: body["choices"][0]["message"].update(tool_calls=[{"id": "unexpected"}]),
    ],
    ids=[
        "missing-choices",
        "empty-choices",
        "multiple-choices",
        "bool-index",
        "truncated",
        "null-text",
        "blank-text",
        "utf8-overflow",
        "refusal",
        "unsolicited-tool",
    ],
)
def test_invalid_text_completion_preserves_known_usage(
    mutate: Callable[[dict[str, Any]], object],
) -> None:
    body = completion()
    mutate(body)
    gateway = OpenAITextGateway(
        config(), transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    )
    result = asyncio.run(gateway.generate("extract", "{}"))
    assert result.status == "failed" and result.error_code == "invalid_response"
    assert result.text == "" and result.may_have_been_sent
    assert result.usage.total_tokens == 18 and result.usage.reasoning_output_tokens == 2


@pytest.mark.parametrize("failure", ["http", "transport", "invalid-json", "response-limit"])
def test_transport_failures_are_single_attempt_and_sanitized(failure: str) -> None:
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if failure == "http":
            return httpx.Response(503, text="PRIVATE_PROVIDER_ERROR")
        if failure == "transport":
            raise httpx.ConnectError("PRIVATE_PROVIDER_ERROR", request=request)
        if failure == "invalid-json":
            return httpx.Response(
                200,
                content=b'{"choices":[],"choices":[]}',
                headers={"Content-Type": "application/json"},
            )
        return httpx.Response(200, json={"unexpected": "x" * (128 * 1024)})

    gateway = OpenAITextGateway(config(), transport=httpx.MockTransport(respond))
    result = asyncio.run(gateway.generate("extract", "{}"))
    assert calls == 1 and result.text == ""
    assert result.status == ("unknown" if failure == "transport" else "failed")
    assert (
        result.error_code
        == {
            "http": "http_error",
            "transport": "transport_error",
            "invalid-json": "invalid_response",
            "response-limit": "response_limit",
        }[failure]
    )
    assert "PRIVATE_PROVIDER_ERROR" not in canonical(result)


def test_missing_named_credential_never_sends_request(monkeypatch: pytest.MonkeyPatch) -> None:
    env_name = "INSRC_TEST_ABSENT_KNOWLEDGE_KEY"
    monkeypatch.delenv(env_name, raising=False)
    calls = 0

    def respond(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=completion())

    gateway = OpenAITextGateway(
        replace(config(), api_key_env=env_name), transport=httpx.MockTransport(respond)
    )
    result = asyncio.run(gateway.generate("extract", "{}"))
    assert calls == 0
    assert result.status == "failed" and result.error_code == "credential_unavailable"
    assert not result.may_have_been_sent


def test_swallowed_external_cancel_persists_billed_usage_before_reraising(tmp_path: Path) -> None:
    async def scenario(store: LearningStore) -> None:
        entered = asyncio.Event()
        calls = 0

        async def respond(_: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return httpx.Response(200, json=completion())
            raise AssertionError("unreachable")

        gateway = OpenAITextGateway(config(), transport=httpx.MockTransport(respond))
        executor = TextExecutor(store, gateway, uuid4())
        operation = uuid4()
        pending = asyncio.create_task(executor.run(operation, "extract", {}))
        await asyncio.wait_for(entered.wait(), 5)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        attempt = store.attempt(operation)
        assert attempt is not None and attempt.outcome_artifact_id is not None
        artifact = store.artifact(attempt.outcome_artifact_id)
        body = strict_json(artifact.body_json)
        assert body["status"] == "unknown" and body["error_code"] == "cancelled"
        assert body["text"] == "" and body["usage"]["total_tokens"] == 18
        assert await executor.run(operation, "extract", {}) == artifact
        assert calls == 1

    with LearningStore(tmp_path, uuid4()) as store:
        asyncio.run(scenario(store))


class CountingGateway:
    identity = "counting-fixture/v1"
    max_output_tokens = 128

    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, operation: str, inputs_json: str) -> TextReply:
        self.calls += 1
        return TextReply(status="succeeded", text="Public guidance.", may_have_been_sent=True)


@pytest.mark.parametrize("limit", ["input", "output"])
def test_budget_deferral_is_audited_without_provider_attempt_or_input_rebinding(
    tmp_path: Path, limit: str
) -> None:
    operation, scope = uuid4(), uuid4()
    budget = (
        GenerationBudget(max_input_bytes=1)
        if limit == "input"
        else GenerationBudget(max_reserved_output_tokens=127)
    )
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = CountingGateway()
        executor = TextExecutor(store, gateway, scope, budget)
        result = asyncio.run(executor.try_run(operation, "extract", {}))
        assert result.kind == "generation-rejection"
        assert strict_json(result.body_json)["error_code"] == "generation_budget_exhausted"
        assert strict_json(result.body_json)["status"] == "deferred"
        assert store.attempts() == () and gateway.calls == 0
    with LearningStore(tmp_path) as store:
        gateway = CountingGateway()
        executor = TextExecutor(store, gateway, scope, budget)
        assert asyncio.run(executor.try_run(operation, "extract", {})) == result
        with pytest.raises(StoreError, match="^binding_conflict$"):
            asyncio.run(executor.try_run(operation, "extract", {"changed": True}))
        assert store.attempts() == () and gateway.calls == 0


def test_cache_matches_canonical_inputs_and_actual_provenance(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        first_source = store.put(make_artifact("test-source", {"source": 1}))
        second_source = store.put(make_artifact("test-source", {"source": 2}))
        gateway = CountingGateway()
        executor = TextExecutor(store, gateway, uuid4())
        first = asyncio.run(
            executor.run(uuid4(), "extract", {"b": 2, "a": 1}, parents=(first_source.artifact_id,))
        )
        same = asyncio.run(
            executor.run(uuid4(), "extract", {"a": 1, "b": 2}, parents=(first_source.artifact_id,))
        )
        changed = asyncio.run(
            executor.run(uuid4(), "extract", {"a": 1, "b": 2}, parents=(second_source.artifact_id,))
        )
        assert first == same and changed != first
        assert gateway.calls == 2 and len(store.attempts()) == 2


def test_invalid_generation_operation_is_rejected_before_reservation(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = CountingGateway()
        executor = TextExecutor(store, gateway, uuid4())
        with pytest.raises(ContractError, match="Unknown generation operation"):
            asyncio.run(executor.run(uuid4(), "unexpected", {}))
        assert store.attempts() == () and gateway.calls == 0


def test_input_limit_failure_keeps_original_operation_identity(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = CountingGateway()
        executor = TextExecutor(store, gateway, uuid4())
        operation = uuid4()
        original: dict[str, object] = {"input": "x" * (256 * 1024)}
        rejected = asyncio.run(executor.try_run(operation, "extract", original))
        assert rejected.kind == "generation-rejection"
        assert strict_json(rejected.body_json)["status"] == "failed"
        assert strict_json(rejected.body_json)["error_code"] == "generation_input_limit"
        assert asyncio.run(executor.try_run(operation, "extract", original)) == rejected
        variants: tuple[dict[str, object], ...] = (
            {"input": "y" * (256 * 1024)},
            {"input": "short"},
        )
        for changed in variants:
            with pytest.raises(StoreError, match="binding_conflict"):
                asyncio.run(executor.try_run(operation, "extract", changed))
        assert not store.attempts() and gateway.calls == 0


def test_legacy_openai_identity_replays_committed_operation_without_http(tmp_path: Path) -> None:
    # Golden value independently computed from 1e84487's gateway recipe and prompts.
    legacy_identity = (
        "openai-text/v1/e0422ec425767205d91ac632aee9cd370591b3a61dee2f01f75e652f442d257f"
    )
    calls = 0

    def respond(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=completion())

    gateway = OpenAITextGateway(config(), transport=httpx.MockTransport(respond))
    assert gateway.legacy_identity == legacy_identity and gateway.identity != legacy_identity
    scope, operation = uuid4(), uuid4()
    budget = GenerationBudget(max_calls=2)
    serialized_budget = to_data(budget)
    serialized_budget.pop("max_local_attempts")
    with LearningStore(tmp_path, uuid4()) as store:
        budget_artifact = store.put(
            make_artifact(
                "generation-budget",
                {
                    "scope_id": str(scope),
                    "budget": serialized_budget,
                    "model": legacy_identity,
                    "max_output_tokens": 128,
                },
            )
        )
        store.bind(uuid5(scope, "generation-budget"), budget_artifact.artifact_id)
        request = store.put(
            make_artifact(
                "generation-request",
                {
                    "operation": "extract",
                    "inputs_json": "{}",
                    "model": legacy_identity,
                    "prompt_version": "text-knowledge/v1",
                    "prompt_sha256": digest(LEGACY_PROMPTS["extract"]),
                    "input_bytes": 2,
                    "reserved_output_tokens": 128,
                },
                (budget_artifact.artifact_id,),
            )
        )
        store.reserve(operation, request.artifact_id)
        original = store.put(
            make_artifact(
                "generation",
                {
                    "status": "succeeded",
                    "text": "Legacy public guidance.",
                    "operation": "extract",
                    "model": legacy_identity,
                    "prompt_version": "text-knowledge/v1",
                    "attempt_id": str(operation),
                    "error_code": None,
                    "usage": to_data(ModelUsage(input_tokens=7, output_tokens=11, total_tokens=18)),
                    "may_have_been_sent": True,
                    "elapsed_ms": 1,
                },
                (request.artifact_id,),
            )
        )
        store.finish(operation, original.artifact_id)
    with LearningStore(tmp_path) as store:
        executor = TextExecutor(store, gateway, scope, budget)
        assert asyncio.run(executor.run(operation, "extract", {})) == original
        assert calls == 0
        fresh = asyncio.run(executor.run(uuid4(), "extract", {}))
        assert strict_json(fresh.body_json)["prompt_version"] == "text-knowledge/v2"
        assert calls == 1  # New prompt semantics cannot reuse the old content as a new operation.
        assert executor.scope.usage()["external_calls"] == 2
