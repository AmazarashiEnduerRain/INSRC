"""Transport retries are explicit, bounded, observable and never repeat tool execution."""

import asyncio
import json
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest

from insrc.adapters.http import MODEL_RETRY, JsonHttp, RetryPolicy, TransportError
from insrc.domain.codec import from_data, to_data, to_json
from insrc.domain.model_io import ModelOutcome, ModelStatus, RetriedModelOutcome
from insrc.durable.contracts import Fact
from insrc.evaluation.application import read_judges
from insrc.evaluation.contracts import JudgeAttempt
from insrc.evaluation.judge import (
    JudgeConfig,
    JudgeRequest,
    RetriedJudgeOutcome,
    RetryingJudgeConfig,
    build_judge,
)
from tests.test_evaluation_export import manifest

FAST_RETRY = RetryPolicy(max_attempts=3, initial_delay_seconds=0, max_delay_seconds=0)


def client(handler: Any, policy: RetryPolicy = FAST_RETRY) -> JsonHttp:
    return JsonHttp(
        "http://127.0.0.1:1",
        allow_loopback_http=True,
        api_key_env=None,
        transport=httpx.MockTransport(handler),
        retry_policy=policy,
    )


def send(http: JsonHttp, path: str = "/chat/completions", timeout: float = 1) -> Any:
    return asyncio.run(http.post(path, b'{"a":1}', timeout=timeout, max_response_bytes=1000))


@pytest.mark.parametrize("status", [408, 409, 429, 500, 502, 503, 504])
def test_transient_status_retries_same_bytes_and_reports_unknown_usage(status: int) -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.content)
        if len(requests) < 3:
            return httpx.Response(status, text="private error text")
        return httpx.Response(200, json={"ok": True})

    reply = send(client(handler))
    assert requests == [b'{"a":1}'] * 3
    assert reply.attempts == 3 and reply.usage_incomplete


@pytest.mark.parametrize("status", [301, 400, 401, 403, 404, 422, 501])
def test_permanent_status_is_not_retried_or_logged(status: int) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status, text="private response")

    with pytest.raises(TransportError) as caught:
        send(client(handler))
    assert calls == caught.value.attempts == 1
    assert caught.value.http_status == status
    assert str(caught.value) == "http_error"


@pytest.mark.parametrize("kind", [httpx.ConnectError, httpx.ReadError, httpx.ReadTimeout])
def test_network_attempts_have_finite_bound_and_honest_sent_status(kind: Any) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise kind("private transport details")

    with pytest.raises(TransportError) as caught:
        send(client(handler))
    assert calls == caught.value.attempts == 3
    assert caught.value.sent == (kind is not httpx.ConnectError)
    assert "private" not in str(caught.value)


def test_connect_failure_then_success_does_not_claim_lost_billed_usage() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("unreachable")
        return httpx.Response(200, json={})

    reply = send(client(handler))
    assert reply.attempts == 2 and not reply.usage_incomplete


@pytest.mark.parametrize("route", ["/execute", "/query", "/chat/completions"])
def test_default_never_repeats_unknown_outcome(route: str) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1  # Simulates an already accepted stateful execution.
        raise httpx.ReadError("receipt was lost")

    with pytest.raises(TransportError) as caught:
        send(client(handler, RetryPolicy()), route)
    assert calls == caught.value.attempts == 1 and caught.value.sent


def test_tool_route_cannot_inherit_inference_retry_policy() -> None:
    with pytest.raises(ValueError, match="inference route"):
        send(client(lambda _: pytest.fail("Tool request sent")), "/execute")


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"bad", headers={"content-type": "application/json"}),
        httpx.Response(200, json={"large": "x" * 2000}),
        httpx.Response(200, json={}, headers={"content-encoding": "br"}),
    ],
)
def test_invalid_success_body_is_not_retried(response: httpx.Response) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return response

    with pytest.raises(TransportError):
        send(client(handler))
    assert calls == 1


def test_retry_after_seconds_and_date_are_respected(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps = []

    async def record_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr("insrc.adapters.http.asyncio.sleep", record_sleep)
    for header in ("2", format_datetime(datetime.now(UTC) + timedelta(seconds=4))):
        calls = 0

        def handler(_: httpx.Request, retry_after: str = header) -> httpx.Response:
            nonlocal calls
            calls += 1
            return (
                httpx.Response(429, headers={"Retry-After": retry_after})
                if calls == 1
                else httpx.Response(200, json={})
            )

        assert send(client(handler), timeout=10).attempts == 2
    assert sleeps[0] == 2 and 2 <= sleeps[1] <= 4


def test_retry_after_beyond_deadline_does_not_retry_early() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, headers={"Retry-After": "20"})

    with pytest.raises(TransportError) as caught:
        send(client(handler), timeout=0.1)
    assert calls == 1 and caught.value.http_status == 429


def test_total_deadline_covers_all_attempts() -> None:
    calls = 0

    async def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.06)
        raise httpx.ReadError("lost")

    started = time.monotonic()
    with pytest.raises(TransportError) as caught:
        send(client(handler), timeout=0.1)
    assert time.monotonic() - started < 0.5
    assert calls == caught.value.attempts == 2
    assert caught.value.code == "timeout" and caught.value.usage_incomplete


def test_cancellation_during_backoff_propagates_without_resending() -> None:
    calls = 0

    async def exercise() -> None:
        entered = asyncio.Event()

        def handler(_: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            entered.set()
            return httpx.Response(429)

        task = asyncio.create_task(
            client(handler, MODEL_RETRY).post(
                "/chat/completions", b"{}", timeout=10, max_response_bytes=1000
            )
        )
        await entered.wait()
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(exercise())
    assert calls == 1


def test_missing_credentials_have_zero_physical_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INSRC_RETRY_TEST_KEY", raising=False)
    http = client(lambda _: pytest.fail("Request sent"))
    http.api_key_env = "INSRC_RETRY_TEST_KEY"  # pragma: allowlist secret - environment name
    with pytest.raises(TransportError) as caught:
        send(http)
    assert caught.value.attempts == 0 and not caught.value.sent


def test_retrying_judge_config_and_outcome_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "judge.toml"
    path.write_text(
        '[primary]\nkind="openai-compatible"\nretry_transient=true\n'
        '[primary.model]\nbase_url="http://127.0.0.1:1"\nmodel="fixture"\n'
        "allow_loopback_http=true\n",
        encoding="utf-8",
    )
    selected = read_judges(path)[0]
    assert isinstance(selected, RetryingJudgeConfig)
    assert selected.model
    selected = replace(selected, model=replace(selected.model, api_key_env=None))
    legacy = JudgeConfig(kind=selected.kind, model=selected.model)
    assert legacy.version != selected.version
    assert "retry" not in to_json(legacy).lower()
    old_manifest = manifest()
    new_manifest = replace(old_manifest, judges=(selected,), judge_versions=(selected.version,))
    assert new_manifest.job_id != old_manifest.job_id
    assert from_data(to_data(new_manifest), type(new_manifest)) == new_manifest
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, headers={"Retry-After": "0"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"score": 1, "explanation": "equivalent"}),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
            },
        )

    request = JudgeRequest(
        job_id=uuid4(),
        run_id=uuid4(),
        final_commit_event_id=uuid4(),
        question="count?",
        expected_answer="1",
        final_answer="1",
    )
    outcome = asyncio.run(build_judge(selected, httpx.MockTransport(handler)).judge(request))
    assert isinstance(outcome, RetriedJudgeOutcome)
    assert outcome.score == 1 and outcome.transport_attempts == 2 and outcome.usage_incomplete
    assert outcome.usage.total_tokens == 7  # Never multiply final-response usage by attempts.
    record = JudgeAttempt(
        attempt_id=uuid4(), judge_index=0, request_sha256="a" * 64, outcome=outcome
    )
    assert from_data(to_data(record), JudgeAttempt) == record


def test_model_outcome_union_preserves_legacy_and_retry_records() -> None:
    legacy = ModelOutcome(
        status=ModelStatus.SUCCEEDED, request_may_have_been_sent=True, elapsed_ms=3
    )
    assert "transport_attempts" not in to_data(legacy)
    newer = RetriedModelOutcome(
        status=legacy.status,
        request_may_have_been_sent=True,
        elapsed_ms=3,
        transport_attempts=2,
        usage_incomplete=True,
    )
    for outcome in (legacy, newer):
        fact = Fact(payload=outcome)
        assert from_data(to_data(fact), Fact) == fact
