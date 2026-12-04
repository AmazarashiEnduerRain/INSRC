"""Bounded wire requests, indexed vectors and explicit provider failure accounting."""

import asyncio
import json
import time
from typing import cast

import httpx
import pytest

from insrc.domain.codec import ContractError, from_data, to_data
from insrc.learning.embeddings import (
    EmbeddingConfig,
    EmbeddingError,
    HashEmbedding,
    OpenAICompatibleEmbedding,
    validate_vectors,
)


def config(**overrides: object) -> EmbeddingConfig:
    baseline = EmbeddingConfig(
        base_url="http://127.0.0.1:4567/v1",
        model="fixture-embedding",
        model_version="deployment/v1",
        dimensions=2,
        api_key_env=None,
        allow_loopback_http=True,
    )
    return from_data({**to_data(baseline), **overrides}, EmbeddingConfig)


def response(vectors: object) -> httpx.Response:
    return httpx.Response(
        200, json={"data": vectors, "usage": {"prompt_tokens": 4, "total_tokens": 4}}
    )


def test_wire_indices_are_reordered_and_audited_without_hidden_retries() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return response([{"index": 1, "embedding": [0, 3]}, {"index": 0, "embedding": [2, 0]}])

    gateway = OpenAICompatibleEmbedding(
        config(request_dimensions=True), transport=httpx.MockTransport(handler)
    )
    result = asyncio.run(gateway.embed(("first", "second")))
    assert result == ((2.0, 0.0), (0.0, 3.0))
    assert len(calls) == 1
    assert calls[0].url.path == "/v1/embeddings"
    assert json.loads(calls[0].content) == {
        "model": "fixture-embedding",
        "input": ["first", "second"],
        "encoding_format": "float",
        "dimensions": 2,
    }
    audit = gateway.snapshot()
    attempts = cast(list[dict[str, object]], audit["attempts"])
    assert audit["calls"] == 1
    assert attempts[0]["status"] == "succeeded"
    assert attempts[0]["may_have_been_sent"] is True
    assert cast(dict[str, object], attempts[0]["usage"])["input_tokens"] == 4
    assert cast(dict[str, object], attempts[0]["usage"])["output_tokens"] is None
    attempts[0]["status"] = "corrupted by caller"
    assert cast(list[dict[str, object]], gateway.snapshot()["attempts"])[0]["status"] == "succeeded"


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"index": 0, "embedding": [1, 0]}, {"index": 0, "embedding": [0, 1]}],
        [{"index": 0, "embedding": [1, 0]}, {"index": 2, "embedding": [0, 1]}],
        [{"index": True, "embedding": [1, 0]}, {"index": 1, "embedding": [0, 1]}],
        [{"embedding": [1, 0]}, {"index": 1, "embedding": [0, 1]}],
        [{"index": 0, "embedding": [1]}, {"index": 1, "embedding": [0, 1]}],
        [{"index": 0, "embedding": [0, 0]}, {"index": 1, "embedding": [0, 1]}],
        [{"index": 0, "embedding": [True, 0]}, {"index": 1, "embedding": [0, 1]}],
    ],
)
def test_malformed_provider_vectors_are_not_success(rows: object) -> None:
    gateway = OpenAICompatibleEmbedding(
        config(), transport=httpx.MockTransport(lambda _: response(rows))
    )
    with pytest.raises(EmbeddingError):
        asyncio.run(gateway.embed(("first", "second")))
    assert gateway.snapshot()["calls"] == 1
    assert cast(list[dict[str, object]], gateway.snapshot()["attempts"])[0]["status"] != "succeeded"


@pytest.mark.parametrize(
    "vector", [[float("nan"), 1], [float("inf"), 1], [10**400, 1], [0, 0], ["1", 0], [True, 0]]
)
def test_nonfinite_zero_or_non_numeric_vectors_rejected(vector: object) -> None:
    with pytest.raises(EmbeddingError, match="invalid_vectors"):
        validate_vectors((vector,), 1, 2)


def test_http_failure_is_one_call_and_does_not_expose_body() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(503, text="private provider details")

    gateway = OpenAICompatibleEmbedding(config(), transport=httpx.MockTransport(handler))
    with pytest.raises(EmbeddingError, match="^http_error$"):
        asyncio.run(gateway.embed(("text",)))
    assert len(calls) == 1
    assert "private provider details" not in json.dumps(gateway.snapshot())


@pytest.mark.parametrize(
    "mode,code",
    [("timeout", "timeout"), ("oversize", "response_limit"), ("unexpected", "gateway_error")],
)
def test_transport_failures_are_bounded_and_audited(mode: str, code: str) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if mode == "timeout":
            raise httpx.ReadTimeout("private timeout message")
        if mode == "unexpected":
            raise RuntimeError("private adapter message")
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=b"x" * (2 * 1024 * 1024 + 1),
        )

    gateway = OpenAICompatibleEmbedding(config(), transport=httpx.MockTransport(handler))
    with pytest.raises(EmbeddingError, match=code):
        asyncio.run(gateway.embed(("text",)))
    assert len(calls) == 1
    attempts = cast(list[dict[str, object]], gateway.snapshot()["attempts"])
    assert attempts[0]["status"] == code
    assert "private" not in json.dumps(gateway.snapshot())


def test_call_and_total_input_budgets_prevent_further_requests() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return response([{"index": 0, "embedding": [1, 0]}])

    for options, code in (
        ({"max_calls": 1}, "call_budget"),
        ({"max_total_input_bytes": 1}, "input_budget"),
    ):
        gateway = OpenAICompatibleEmbedding(
            config(**options), transport=httpx.MockTransport(handler)
        )
        asyncio.run(gateway.embed(("x",)))
        with pytest.raises(EmbeddingError, match=code):
            asyncio.run(gateway.embed(("x",)))
        assert gateway.snapshot()["calls"] == 1
    assert len(calls) == 2


@pytest.mark.parametrize(
    "texts,code",
    [
        ((), "invalid_input"),
        (("x",) * 17, "invalid_input"),
        ((" ",), "empty_input"),
        (("\ud800",), "invalid_input"),
        (("x" * (1024 * 1024 + 1),), "input_limit"),
        (("\x00" * 65536,) * 16, "request_limit"),
    ],
)
def test_input_limits_run_before_http(texts: tuple[str, ...], code: str) -> None:
    def unexpected(_: httpx.Request) -> httpx.Response:
        raise AssertionError("preflight must prevent HTTP")

    gateway = OpenAICompatibleEmbedding(config(), transport=httpx.MockTransport(unexpected))
    with pytest.raises(EmbeddingError, match=code):
        asyncio.run(gateway.embed(texts))
    assert gateway.snapshot()["calls"] == 0


def test_missing_credential_is_audited_unsent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INSRC_TEST_EMBEDDING_MISSING", raising=False)
    gateway = OpenAICompatibleEmbedding(config(api_key_env="INSRC_TEST_EMBEDDING_MISSING"))
    with pytest.raises(EmbeddingError, match="credential_unavailable"):
        asyncio.run(gateway.embed(("text",)))
    assert (
        cast(list[dict[str, object]], gateway.snapshot()["attempts"])[0]["may_have_been_sent"]
        is False
    )


def test_identity_includes_provider_model_revision_dimensions_not_call_budget() -> None:
    baseline = OpenAICompatibleEmbedding(config()).identity
    assert OpenAICompatibleEmbedding(config(max_calls=1)).identity == baseline
    for changed in (
        config(base_url="http://127.0.0.1:4568/v1"),
        config(model="other"),
        config(model_version="deployment/v2"),
        config(dimensions=3),
        config(request_dimensions=True),
    ):
        assert OpenAICompatibleEmbedding(changed).identity != baseline


def test_cancel_and_inflight_admission_release_after_actual_request_exit() -> None:
    async def exercise() -> None:
        entered = asyncio.Event()
        calls = 0

        async def handler(_: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                entered.set()
                await asyncio.Event().wait()
            return response([{"index": 0, "embedding": [1, 0]}])

        gateway = OpenAICompatibleEmbedding(config(), transport=httpx.MockTransport(handler))
        task = asyncio.create_task(gateway.embed(("x",)))
        await entered.wait()
        with pytest.raises(EmbeddingError, match="inflight"):
            await gateway.embed(("y",))
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await gateway.embed(("z",)) == ((1.0, 0.0),)
        attempts = cast(list[dict[str, object]], gateway.snapshot()["attempts"])
        assert [item["status"] for item in attempts] == ["cancelled", "succeeded"]

    asyncio.run(exercise())


@pytest.mark.parametrize("cancelled", [False, True])
def test_suppressed_transport_cancellation_never_accepts_late_vectors(cancelled: bool) -> None:
    async def exercise() -> None:
        entered = asyncio.Event()
        calls = 0

        async def handler(_: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                pass
            return response([{"index": 0, "embedding": [1, 0]}])

        gateway = OpenAICompatibleEmbedding(
            config(timeout_seconds=10 if cancelled else 0.01),
            transport=httpx.MockTransport(handler),
        )
        task = asyncio.create_task(gateway.embed(("x",)))
        await entered.wait()
        if cancelled:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(EmbeddingError, match="^timeout$"):
                await task
        attempts = cast(list[dict[str, object]], gateway.snapshot()["attempts"])
        assert calls == 1 and gateway.snapshot()["calls"] == 1
        assert attempts[0]["status"] == ("cancelled" if cancelled else "timeout")
        assert attempts[0]["may_have_been_sent"] is True
        assert cast(dict[str, object], attempts[0]["usage"])["total_tokens"] == 4
        assert attempts[0]["http_status"] == 200
        assert isinstance(attempts[0]["elapsed_ms"], int)
        assert "output_count" not in attempts[0]

    asyncio.run(exercise())


@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.parametrize("failure", ["http", "json", "exception"])
def test_suppressed_cancel_then_provider_failure_preserves_stop_priority(
    cancelled: bool, failure: str
) -> None:
    async def exercise() -> None:
        entered = asyncio.Event()
        calls = 0

        async def handler(_: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                entered.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    pass
                if failure == "http":
                    return httpx.Response(503)
                if failure == "json":
                    return httpx.Response(
                        200, headers={"content-type": "application/json"}, content=b"{"
                    )
                raise RuntimeError("private fixture error")
            return response([{"index": 0, "embedding": [1, 0]}])

        gateway = OpenAICompatibleEmbedding(
            config(timeout_seconds=10 if cancelled else 0.01),
            transport=httpx.MockTransport(handler),
        )
        task = asyncio.create_task(gateway.embed(("x",)))
        await entered.wait()
        if cancelled:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(EmbeddingError, match="^timeout$"):
                await task
        attempt = cast(list[dict[str, object]], gateway.snapshot()["attempts"])[0]
        assert attempt["status"] == ("cancelled" if cancelled else "timeout")
        assert attempt["may_have_been_sent"] is True and attempt["usage"] is None
        if failure != "exception":
            assert attempt["http_status"] == (503 if failure == "http" else 200)
        assert isinstance(attempt["elapsed_ms"], int)
        assert calls == 1 and "private fixture error" not in json.dumps(gateway.snapshot())
        # Admission remains closed until the old call actually exits, then reopens.
        assert await gateway.embed(("y",)) == ((1.0, 0.0),)
        assert calls == 2

    asyncio.run(exercise())


def test_synchronous_transport_overrun_is_not_accepted_before_deadline_callback() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        time.sleep(0.03)
        return response([{"index": 0, "embedding": [1, 0]}])

    gateway = OpenAICompatibleEmbedding(
        config(timeout_seconds=0.01), transport=httpx.MockTransport(handler)
    )
    with pytest.raises(EmbeddingError, match="^timeout$"):
        asyncio.run(gateway.embed(("x",)))
    attempt = cast(list[dict[str, object]], gateway.snapshot()["attempts"])[0]
    assert calls == 1 and attempt["status"] == "timeout"
    assert cast(dict[str, object], attempt["usage"])["total_tokens"] == 4
    assert cast(int, attempt["elapsed_ms"]) >= 30
    assert "output_count" not in attempt


def test_hash_fixture_is_deterministic_explicitly_nonsemantic_and_bounded() -> None:
    first, second = HashEmbedding(33), HashEmbedding(33)
    assert asyncio.run(first.embed(("a", "b"))) == asyncio.run(second.embed(("a", "b")))
    assert first.snapshot()["semantic"] is False
    assert first.snapshot()["external_calls"] == 0
    limited = HashEmbedding(1, max_calls=1)
    asyncio.run(limited.embed(("x",)))
    with pytest.raises(EmbeddingError, match="call_budget"):
        asyncio.run(limited.embed(("x",)))
    with pytest.raises(ContractError):
        HashEmbedding(True)
