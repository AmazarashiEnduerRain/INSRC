"""Judge protocol tests use synthetic text and a bounded in-process HTTP transport."""

import asyncio
import json
from dataclasses import replace
from typing import Any
from uuid import uuid4

import httpx
import pytest

from insrc.adapters.openai_compatible import ModelConfig
from insrc.domain.codec import ContractError, from_json, to_json
from insrc.domain.model_io import ModelUsage
from insrc.durable.contracts import fingerprint
from insrc.evaluation.judge import (
    DEFAULT_JUDGE_API_KEY_ENV,
    JUDGE_PROMPT_VERSION,
    ExactJudge,
    JudgeConfig,
    JudgeOutcome,
    JudgeRequest,
    build_judge,
)


def request(**options: Any) -> JudgeRequest:
    fields: dict[str, Any] = {
        "job_id": uuid4(),
        "run_id": uuid4(),
        "final_commit_event_id": uuid4(),
        "question": "What is 20 plus 22?",
        "expected_answer": "42",
        "final_answer": "42",
    }
    return JudgeRequest(**(fields | options))


def config(**options: Any) -> JudgeConfig:
    return JudgeConfig(
        kind="openai-compatible",
        model=ModelConfig(
            base_url="http://127.0.0.1:1/v1",
            model="judge-fixture",
            allow_loopback_http=True,
            api_key_env=None,
        ),
        **options,
    )


def response(content: str = '{"score":1,"explanation":"Equivalent."}') -> dict[str, Any]:
    return {
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": content,
                    "reasoning_content": "PRIVATE_JUDGE_REASONING",
                },
            }
        ],
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 8,
            "total_tokens": 20,
            "completion_tokens_details": {"reasoning_tokens": 3},
        },
    }


def evaluate(document: dict[str, Any]) -> JudgeOutcome:
    judge = build_judge(config(), httpx.MockTransport(lambda _: httpx.Response(200, json=document)))
    return asyncio.run(judge.judge(request()))


def test_contract_round_trip_and_configuration_identity() -> None:
    selected = config()
    assert from_json(to_json(selected), JudgeConfig) == selected
    assert selected.version.endswith(fingerprint(selected))
    assert JUDGE_PROMPT_VERSION in selected.version
    assert replace(selected, timeout_seconds=5.0).version != selected.version
    candidate = request()
    assert from_json(to_json(candidate), JudgeRequest) == candidate
    outcome = JudgeOutcome(status="scored", score=0)
    assert from_json(to_json(outcome), JudgeOutcome) == outcome


@pytest.mark.parametrize(
    "options",
    [
        {"kind": "other"},
        {"kind": "openai-compatible"},
        {"kind": "exact", "model": config().model},
        {"kind": "exact", "timeout_seconds": 0},
        {"kind": "exact", "timeout_seconds": 301},
        {"kind": "exact", "timeout_seconds": float("inf")},
    ],
)
def test_invalid_configuration(options: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        JudgeConfig(**options)


@pytest.mark.parametrize("field", ["question", "expected_answer", "final_answer"])
def test_input_is_bounded_in_utf8_bytes_and_cannot_be_blank(field: str) -> None:
    for value in (" ", "字" * 21846):
        with pytest.raises(ContractError):
            request(**{field: value})
    assert getattr(request(**{field: "x" * 65536}), field) == "x" * 65536


@pytest.mark.parametrize("score", [True, False, 10, 0.1, 1.0, "1", None])
def test_outcome_score_is_strict_binary_integer(score: Any) -> None:
    with pytest.raises(ContractError):
        JudgeOutcome(status="scored", score=score)


def test_outcome_state_metadata_and_explanation_validation() -> None:
    for options in (
        {"status": "invalid", "score": 0},
        {"status": "unknown"},
        {"status": "unavailable", "may_have_been_sent": True},
        {"status": "invalid", "explanation": "字" * 1366},
        {"status": "invalid", "elapsed_ms": -1},
        {"status": "invalid", "http_status": 999},
    ):
        with pytest.raises(ContractError):
            JudgeOutcome(**options)


@pytest.mark.parametrize("answer,score", [("42", 1), (" 42 ", 0), ("forty-two", 0), ("41", 0)])
def test_explicit_exact_baseline_has_no_semantic_normalization(answer: str, score: int) -> None:
    judge = build_judge(JudgeConfig(kind="exact"))
    assert isinstance(judge, ExactJudge)
    outcome = asyncio.run(judge.judge(request(final_answer=answer)))
    assert outcome.score == score and outcome.status == "scored"
    assert "baseline" in outcome.explanation and not outcome.may_have_been_sent
    assert outcome.usage == ModelUsage()


@pytest.mark.parametrize("score", [0, 1])
def test_legal_binary_outcome_preserves_public_usage_only(score: int) -> None:
    outcome = evaluate(response(json.dumps({"score": score, "explanation": "Visible."})))
    assert outcome.status == "scored" and outcome.score == score
    assert outcome.explanation == "Visible."
    assert outcome.usage.total_tokens == 20 and outcome.usage.reasoning_output_tokens == 3
    assert outcome.http_status == 200 and outcome.may_have_been_sent
    assert outcome.elapsed_ms is not None and outcome.elapsed_ms >= 0
    assert "PRIVATE_JUDGE_REASONING" not in to_json(outcome)


@pytest.mark.parametrize(
    "content",
    [
        '{"score":10,"explanation":"x"}',
        '{"score":0.1,"explanation":"x"}',
        '{"score":true,"explanation":"x"}',
        '{"score":"1","explanation":"x"}',
        '{"score":1.0,"explanation":"x"}',
        '{"score":1}',
        '{"score":1,"explanation":"x","extra":1}',
        '{"score":0,"score":1,"explanation":"x"}',
        '{"score":1,"explanation":null}',
        '{"score":1,"explanation":"' + "x" * 4097 + '"}',
        '```json\n{"score":1,"explanation":"x"}\n```',
        "Score: 1\nExplanation: x",
        "[]",
        "",
    ],
)
def test_bad_public_output_remains_unscored_and_keeps_visible_usage(content: str) -> None:
    outcome = evaluate(response(content))
    assert outcome.status == "invalid" and outcome.score is None
    assert outcome.usage.total_tokens == 20 and outcome.explanation == ""


def test_incomplete_refusal_tool_or_ambiguous_completion_is_unscored() -> None:
    documents: list[dict[str, Any]] = [{}, {"choices": []}]
    for field, value in (
        ("finish_reason", "length"),
        ("finish_reason", "content_filter"),
        ("index", True),
    ):
        document = response()
        document["choices"][0][field] = value
        documents.append(document)
    message_fields: tuple[tuple[str, Any], ...] = (
        ("role", "user"),
        ("refusal", "Refused"),
        ("tool_calls", [{"id": "unexpected"}]),
        ("function_call", {}),
        ("content", None),
    )
    for field, value in message_fields:
        document = response()
        document["choices"][0]["message"][field] = value
        documents.append(document)
    document = response()
    document["choices"].append(document["choices"][0])
    documents.append(document)
    for document in documents:
        outcome = evaluate(document)
        assert outcome.status == "invalid" and outcome.score is None


def test_request_contains_only_judge_text_and_explicit_model_parameters() -> None:
    captured: list[dict[str, Any]] = []

    def handler(raw: httpx.Request) -> httpx.Response:
        assert raw.url.path == "/v1/chat/completions"
        captured.append(json.loads(raw.content))
        return httpx.Response(200, json=response())

    selected = config()
    assert selected.model
    selected = replace(
        selected,
        model=replace(
            selected.model,
            temperature=0.1,
            top_p=0.5,
            token_parameter="max_tokens",  # noqa: S106 - API field name, not a credential.
            max_output_tokens=67,
        ),
    )
    candidate = request(expected_answer="LABEL-ONLY-FOR-JUDGE")
    outcome = asyncio.run(build_judge(selected, httpx.MockTransport(handler)).judge(candidate))
    assert outcome.status == "scored" and len(captured) == 1
    body = captured[0]
    assert body["max_tokens"] == 67 and body["temperature"] == 0.1 and body["top_p"] == 0.5
    assert body["response_format"] == {"type": "json_object"}
    assert (
        not {"tools", "tool_choice", "parallel_tool_calls", "max_completion_tokens"} & body.keys()
    )
    assert [message["role"] for message in body["messages"]] == ["system", "user"]
    assert json.loads(body["messages"][1]["content"]) == {
        "question": candidate.question,
        "expected_answer": candidate.expected_answer,
        "final_answer": candidate.final_answer,
    }
    assert str(candidate.job_id) not in json.dumps(body)


@pytest.mark.parametrize("http_status", [301, 400, 401, 429, 500])
def test_http_error_does_not_retry_or_echo_response(http_status: int) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(http_status, text="DO-NOT-PERSIST-REMOTE-ERROR")

    outcome = asyncio.run(build_judge(config(), httpx.MockTransport(handler)).judge(request()))
    assert outcome.status == "http_error" and outcome.http_status == http_status
    assert calls == 1 and outcome.score is None and outcome.may_have_been_sent
    assert "DO-NOT-PERSIST" not in to_json(outcome)


def test_missing_judge_credentials_does_not_use_actor_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(DEFAULT_JUDGE_API_KEY_ENV, raising=False)
    monkeypatch.setenv("INSRC_MODEL_API_KEY", "actor-only-test-fixture")
    selected = config()
    assert selected.model
    selected = replace(
        selected, model=replace(selected.model, api_key_env=DEFAULT_JUDGE_API_KEY_ENV)
    )

    def forbidden(_: httpx.Request) -> httpx.Response:
        pytest.fail("Request sent without judge credential")

    outcome = asyncio.run(build_judge(selected, httpx.MockTransport(forbidden)).judge(request()))
    assert outcome.status == "unavailable" and not outcome.may_have_been_sent
    assert "actor-only" not in to_json(outcome)


def test_transport_error_and_timeout_are_explicit_and_do_not_echo_exceptions() -> None:
    def failed(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("DO-NOT-PERSIST-TRANSPORT-DETAILS")

    outcome = asyncio.run(build_judge(config(), httpx.MockTransport(failed)).judge(request()))
    assert outcome.status == "transport_error" and "DO-NOT-PERSIST" not in to_json(outcome)

    async def slow(_: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1)
        return httpx.Response(200, json=response())

    outcome = asyncio.run(
        build_judge(config(timeout_seconds=0.01), httpx.MockTransport(slow)).judge(request())
    )
    assert outcome.status == "timeout" and outcome.may_have_been_sent


def test_cancel_returns_a_terminal_attempt_without_retry() -> None:
    async def exercise() -> JudgeOutcome:
        entered = asyncio.Event()

        async def blocked(_: httpx.Request) -> httpx.Response:
            entered.set()
            await asyncio.Event().wait()
            raise AssertionError("Should be cancelled")

        judge = build_judge(config(), httpx.MockTransport(blocked))
        task = asyncio.create_task(judge.judge(request()))
        await entered.wait()
        task.cancel()
        return await task

    outcome = asyncio.run(exercise())
    assert outcome.status == "cancelled" and outcome.score is None
    assert outcome.may_have_been_sent


def test_oversized_response_is_rejected_before_judge_parsing() -> None:
    outcome = evaluate(response("x" * (1024 * 1024)))
    assert outcome.status == "invalid" and outcome.score is None
    assert outcome.usage == ModelUsage()


def test_secret_echo_is_not_saved(monkeypatch: pytest.MonkeyPatch) -> None:
    fixture_value = "judge-credential-fixture-echo"
    monkeypatch.setenv(DEFAULT_JUDGE_API_KEY_ENV, fixture_value)
    selected = config()
    assert selected.model
    selected = replace(
        selected, model=replace(selected.model, api_key_env=DEFAULT_JUDGE_API_KEY_ENV)
    )
    judge = build_judge(
        selected,
        httpx.MockTransport(
            lambda _: httpx.Response(
                200, json=response(json.dumps({"score": 1, "explanation": fixture_value}))
            )
        ),
    )
    outcome = asyncio.run(judge.judge(request()))
    assert outcome.status == "invalid" and fixture_value not in to_json(outcome)
