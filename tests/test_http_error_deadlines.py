"""Known HTTP failures survive optional diagnostics; caller cancellation still propagates."""

import asyncio
import time
from collections.abc import AsyncIterator
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from insrc.adapters.http import JsonHttp, RetryPolicy, TransportError
from insrc.learning.contracts import artifact_body
from insrc.learning.generation import AuditedTextReply, OpenAITextGateway, TextExecutor
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.store import LearningStore
from tests.test_learning_generation import completion, config


class StalledErrorBody(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self.entered.set()
        yield b'{"error":'
        await asyncio.Event().wait()

    async def aclose(self) -> None:
        self.closed = True


def _response(status: int, stream: httpx.AsyncByteStream) -> httpx.Response:
    return httpx.Response(status, stream=stream, headers={"content-type": "application/json"})


@pytest.mark.parametrize("status", [403, 503])
def test_slow_error_body_preserves_status_before_short_total_deadline(status: int) -> None:
    async def exercise() -> None:
        stream = StalledErrorBody()
        http = JsonHttp(
            "http://127.0.0.1:1",
            api_key_env=None,
            allow_loopback_http=True,
            transport=httpx.MockTransport(lambda _: _response(status, stream)),
        )
        started = time.monotonic()
        with pytest.raises(TransportError) as caught:
            await http.post("/chat/completions", b"{}", timeout=0.2, max_response_bytes=4096)
        assert caught.value.code == "http_error"
        assert caught.value.http_status == status
        assert caught.value.provider_error_code is None
        assert caught.value.sent and caught.value.attempts == 1
        assert stream.closed and time.monotonic() - started < 0.5

    asyncio.run(exercise())


def test_error_diagnostics_have_a_fixed_cap_even_with_long_request_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("insrc.adapters.http.MAX_ERROR_DIAGNOSTIC_SECONDS", 0.02)
    http = JsonHttp(
        "http://127.0.0.1:1",
        api_key_env=None,
        allow_loopback_http=True,
        transport=httpx.MockTransport(lambda _: _response(403, StalledErrorBody())),
    )
    started = time.monotonic()
    with pytest.raises(TransportError) as caught:
        asyncio.run(http.post("/chat/completions", b"{}", timeout=10, max_response_bytes=4096))
    assert caught.value.http_status == 403
    assert time.monotonic() - started < 0.5


@pytest.mark.parametrize("status", [403, 503])
def test_slow_error_body_keeps_durable_gateway_failure_and_retry_semantics(
    tmp_path: Path, status: int
) -> None:
    calls = 0

    def respond(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return (
            _response(status, StalledErrorBody())
            if calls == 1
            else httpx.Response(200, json=completion())
        )

    gateway = OpenAITextGateway(
        config(),
        timeout_seconds=0.2,
        transport=httpx.MockTransport(respond),
        attempt_telemetry=True,
    )
    with LearningStore(tmp_path / "learning", uuid4()) as store:
        executor = TextExecutor(
            store,
            gateway,
            uuid4(),
            retry_policy=LearningRetryPolicy(initial_delay_seconds=0, max_delay_seconds=0),
        )
        result = artifact_body(asyncio.run(executor.try_run(uuid4(), "summary", {})))
        assert result["status"] == ("failed" if status == 403 else "succeeded")
        assert calls == (1 if status == 403 else 2)
        first = artifact_body(store.artifacts("generation")[0])
        assert first["status"] == "failed" and first["http_status"] == status
        assert first["error_code"] == "http_error"
        assert not store.artifacts("generation-deferred")


def test_optional_diagnostics_leave_time_for_explicit_transport_retry() -> None:
    calls = 0

    def respond(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _response(503, StalledErrorBody()) if calls == 1 else httpx.Response(200, json={})

    http = JsonHttp(
        "http://127.0.0.1:1",
        api_key_env=None,
        allow_loopback_http=True,
        transport=httpx.MockTransport(respond),
        retry_policy=RetryPolicy(max_attempts=2, initial_delay_seconds=0, max_delay_seconds=0),
    )
    reply = asyncio.run(http.post("/chat/completions", b"{}", timeout=0.2, max_response_bytes=4096))
    assert calls == reply.attempts == 2
    assert reply.status == 200 and reply.usage_incomplete


@pytest.mark.parametrize("failure", ["stream_close", "transport_close", "transport_stall"])
def test_error_cleanup_cannot_replace_known_status(failure: str) -> None:
    class ErrorStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'{"error":{"code":"permission_denied"}}'

        async def aclose(self) -> None:
            if failure == "stream_close":
                raise httpx.ReadError("private close failure")

    class ErrorTransport(httpx.MockTransport):
        closed = False

        async def aclose(self) -> None:
            self.closed = True
            if failure == "transport_close":
                raise httpx.ReadError("private close failure")
            if failure == "transport_stall":
                await asyncio.Event().wait()

    transport = ErrorTransport(lambda _: _response(403, ErrorStream()))
    gateway = OpenAITextGateway(
        config(), timeout_seconds=0.2, transport=transport, attempt_telemetry=True
    )
    reply = asyncio.run(gateway.generate("summary", "{}"))
    assert isinstance(reply, AuditedTextReply)
    assert reply.status == "failed" and reply.http_status == 403
    assert reply.error_code == "http_error" and transport.closed


@pytest.mark.parametrize("cancel_phase", ["read", "close"])
def test_explicit_cancellation_of_error_diagnostics_is_not_suppressed(cancel_phase: str) -> None:
    async def exercise() -> None:
        stream = StalledErrorBody()
        close_entered = asyncio.Event()

        class ClosingTransport(httpx.MockTransport):
            async def aclose(self) -> None:
                close_entered.set()
                if cancel_phase == "close":
                    await asyncio.Event().wait()

        response = (
            _response(403, stream)
            if cancel_phase == "read"
            else httpx.Response(403, json={"error": {"code": "permission_denied"}})
        )
        http = JsonHttp(
            "http://127.0.0.1:1",
            api_key_env=None,
            allow_loopback_http=True,
            transport=ClosingTransport(lambda _: response),
        )
        task = asyncio.create_task(
            http.post("/chat/completions", b"{}", timeout=2, max_response_bytes=4096)
        )
        await (stream.entered if cancel_phase == "read" else close_entered).wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert close_entered.is_set()
        if cancel_phase == "read":
            assert stream.closed

    asyncio.run(exercise())
