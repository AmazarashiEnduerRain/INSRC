"""Sanitized closed-enum HTTP error classification across gateway, durable retries and usage audit."""

import asyncio
import gzip
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest

from insrc.adapters.http import (
    MAX_ERROR_SNIPPET_BYTES,
    PROVIDER_ERROR_CODES,
    JsonHttp,
    TransportError,
    classify_provider_error,
)
from insrc.domain.codec import ContractError, to_data
from insrc.domain.model_io import ModelUsage
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.experiments.usage import experiment_usage
from insrc.experiments.usage_audit import USAGE_AUDIT_PROFILE
from insrc.learning.contracts import artifact_body, make_artifact
from insrc.learning.embedding_retry import DurableEmbedding
from insrc.learning.embeddings import EmbeddingConfig, EmbeddingError, OpenAICompatibleEmbedding
from insrc.learning.generation import AuditedTextReply, OpenAITextGateway, TextExecutor
from insrc.learning.multimodal import OpenAIMultimodalGateway, RuntimeImageResolver
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.store import LearningStore
from tests.test_learning_generation import config
from tests.test_learning_multimodal import png, register


def _http(handler: Any, *, api_key_env: str | None = None) -> JsonHttp:
    return JsonHttp(
        "http://127.0.0.1:1",
        allow_loopback_http=True,
        api_key_env=api_key_env,
        transport=httpx.MockTransport(handler),
    )


def test_closed_enum_has_exact_ten_values() -> None:
    assert PROVIDER_ERROR_CODES == {
        "insufficient_balance",
        "rate_limit",
        "authentication",
        "permission_denied",
        "content_filter",
        "context_length",
        "model_unavailable",
        "invalid_request",
        "upstream_error",
        "unknown_provider_error",
    }


@pytest.mark.parametrize(
    "payload,expected",
    [
        (
            {"error": {"code": "insufficient_quota", "type": "insufficient_quota"}},
            "insufficient_balance",
        ),
        (
            {"error": {"message": "Account balance is not enough, please top up."}},
            "insufficient_balance",
        ),
        ({"error": {"code": "rate_limit_exceeded", "message": "RPM reached"}}, "rate_limit"),
        ({"error": {"message": "Too many requests in flight"}}, "rate_limit"),
        ({"error": {"code": "invalid_api_key"}}, "authentication"),
        ({"error": {"message": "Incorrect API key provided"}}, "authentication"),
        ({"error": {"code": "permission_denied"}}, "permission_denied"),
        ({"error": {"message": "Your region not supported"}}, "permission_denied"),
        ({"error": {"code": "data_inspection_failed"}}, "content_filter"),
        (
            {"error": {"message": "Blocked by content management policy / content filter"}},
            "content_filter",
        ),
        (
            {"error": {"code": "context_length_exceeded", "type": "invalid_request_error"}},
            "context_length",
        ),
        (
            {
                "error": {
                    "type": "invalid_request_error",
                    "message": "This model's maximum context length is 8192",
                }
            },
            "context_length",
        ),
        ({"error": {"code": "model_not_found"}}, "model_unavailable"),
        ({"error": {"message": "Selected server is busy right now"}}, "model_unavailable"),
        (
            {"error": {"type": "invalid_request_error", "message": "Missing required field stop"}},
            "invalid_request",
        ),
        ({"error": {"type": "server_error"}}, "upstream_error"),
        ({"error": {"message": "Bad gateway from backend worker"}}, "upstream_error"),
        (
            {"error": {"code": "weird_vendor_42", "message": "opaque failure"}},
            "unknown_provider_error",
        ),
    ],
)
def test_classify_all_ten_categories_and_priority_without_echoing_raw_text(
    payload: dict[str, Any], expected: str
) -> None:
    assert classify_provider_error(payload) == expected


@pytest.mark.parametrize("document", [{}, {"error": {}}, {"error": ""}, {"ok": False}, ["list"]])
def test_empty_or_signalless_error_body_returns_none(document: object) -> None:
    assert classify_provider_error(document) is None


def test_http_error_boundaries_preserve_status_and_redact_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def post_once(handler: Any, *, api_key_env: str | None = None) -> TransportError:
        with pytest.raises(TransportError) as caught:
            await _http(handler, api_key_env=api_key_env).post(
                "/chat/completions", b"{}", timeout=2, max_response_bytes=4096
            )
        return caught.value

    # 1. Empty JSON object -> code=None, str(error)=="http_error".
    err = asyncio.run(post_once(lambda _: httpx.Response(400, json={})))
    assert err.code == "http_error" and str(err) == "http_error"
    assert err.http_status == 400 and err.provider_error_code is None

    # 2. Private provider error message never leaks in str(err).
    private = "PRIVATE-BILLING-ACCOUNT-ID-98765"
    err = asyncio.run(
        post_once(
            lambda _: httpx.Response(
                402,
                json={"error": {"code": "insufficient_balance", "message": private}},
            )
        )
    )
    assert str(err) == "http_error"
    assert err.http_status == 402 and err.provider_error_code == "insufficient_balance"
    assert private not in str(err)

    # 3. Non-JSON and non-identity encoding -> None.
    for resp in (
        httpx.Response(502, text="<html>Bad Gateway rate limit</html>"),
        httpx.Response(
            429,
            content=gzip.compress(b'{"error":{"code":"rate_limit_exceeded"}}'),
            headers={"content-type": "application/json", "content-encoding": "gzip"},
        ),
        httpx.Response(400, content=b"{bad json", headers={"content-type": "application/json"}),
    ):
        caught = asyncio.run(post_once(lambda _, r=resp: r))
        assert caught.provider_error_code is None

    # 4. Oversized > MAX_ERROR_SNIPPET_BYTES -> None.
    oversized = json.dumps(
        {"error": {"code": "rate_limit_exceeded", "message": "x" * (MAX_ERROR_SNIPPET_BYTES + 16)}}
    ).encode()
    assert len(oversized) > MAX_ERROR_SNIPPET_BYTES
    caught = asyncio.run(
        post_once(
            lambda _: httpx.Response(
                429, content=oversized, headers={"content-type": "application/json"}
            )
        )
    )
    assert caught.http_status == 429 and caught.provider_error_code is None

    # 5. Raw or JSON-escaped secret in error body -> suppressed cleanly (None) and never leaked.
    secret = "fixture-provider-secret-sentinel"  # noqa: S105 # pragma: allowlist secret - synthetic
    monkeypatch.setenv("INSRC_TEST_ERROR_AUTH", secret)
    raw_secret_body = {"error": {"code": "authentication_error", "message": f"bad {secret}"}}
    escaped_payload = json.dumps(raw_secret_body).replace(
        secret, "".join(f"\\u{ord(ch):04x}" for ch in secret)
    )
    for body_bytes in (json.dumps(raw_secret_body).encode(), escaped_payload.encode()):
        caught = asyncio.run(
            post_once(
                lambda _, b=body_bytes: httpx.Response(
                    401, content=b, headers={"content-type": "application/json"}
                ),
                api_key_env="INSRC_TEST_ERROR_AUTH",  # pragma: allowlist secret - env name
            )
        )
        assert caught.http_status == 401
        assert caught.provider_error_code is None
        assert secret not in str(caught)

    # 6. Error body stream read interruption never masks original HTTP status code.
    class BrokenErrorStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'{"error":'
            raise httpx.ReadError("truncated error stream")

    broken = httpx.Response(
        503,
        stream=BrokenErrorStream(),
        headers={"content-type": "application/json"},
    )
    caught = asyncio.run(post_once(lambda _: broken))
    assert caught.code == "http_error" and str(caught) == "http_error"
    assert caught.http_status == 503 and caught.provider_error_code is None


def test_validation_rejects_unknown_provider_error_code() -> None:
    with pytest.raises(ContractError):
        TransportError("http_error", 400, provider_error_code="arbitrary_vendor_string")
    with pytest.raises(ContractError):
        AuditedTextReply(
            status="failed",
            error_code="http_error",
            http_status=400,
            transport_attempts=1,
            may_have_been_sent=True,
            provider_error_code="arbitrary_vendor_string",
        )


def test_text_caption_and_usage_audit_persist_classified_code_and_keep_empty_identical(
    tmp_path: Path,
) -> None:
    private_msg = "PRIVATE-TEXT-SHOULD-NOT-APPEAR"

    def respond_402(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            402,
            json={"error": {"code": "insufficient_balance", "message": private_msg}},
        )

    def respond_empty_400(_: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={})

    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        LearningStore(tmp_path / "learning", uuid4()) as learning,
    ):
        gw_err = OpenAITextGateway(
            config(), transport=httpx.MockTransport(respond_402), attempt_telemetry=True
        )
        ex_err = TextExecutor(learning, gw_err, uuid4())
        gen_err = asyncio.run(ex_err.run(uuid4(), "summary", {}))
        err_body = artifact_body(gen_err)
        assert err_body["status"] == "failed"
        assert err_body["error_code"] == "http_error"
        assert err_body["http_status"] == 402
        assert err_body["provider_error_code"] == "insufficient_balance"
        assert private_msg not in gen_err.body_json

        # Empty {} response keeps generation artifact without provider_error_code key.
        gw_empty = OpenAITextGateway(
            config(), transport=httpx.MockTransport(respond_empty_400), attempt_telemetry=True
        )
        ex_empty = TextExecutor(learning, gw_empty, uuid4())
        gen_empty = asyncio.run(ex_empty.run(uuid4(), "summary", {}))
        empty_body = artifact_body(gen_empty)
        assert empty_body["http_status"] == 400
        assert "provider_error_code" not in empty_body

        # Multimodal / caption channel inherits TransportError propagation automatically.
        refs = register(runtime, (png(),))
        mm_gw = OpenAIMultimodalGateway(
            config(),
            RuntimeImageResolver({refs[0].run_id: runtime}),
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    429,
                    json={"error": {"code": "rate_limit_exceeded", "message": private_msg}},
                )
            ),
            attempt_telemetry=True,
        )
        mm_ex = TextExecutor(learning, mm_gw, uuid4())
        gen_cap = asyncio.run(mm_ex.run(uuid4(), "caption", {"image_refs": [to_data(refs[0])]}))
        assert artifact_body(gen_cap)["provider_error_code"] == "rate_limit"
        assert artifact_body(gen_cap)["http_status"] == 429

        # Inject an invalid provider_error_code in a synthetic artifact to verify closed-enum filter.
        fake_id = uuid4()
        fake_req = learning.put(
            make_artifact(
                "generation-request",
                {"operation": "summary", "model": "remote-model", "attempt_id": str(fake_id)},
            )
        )
        learning.reserve(fake_id, fake_req.artifact_id)
        fake_gen = learning.put(
            make_artifact(
                "generation",
                {
                    "version": "learning-attempt/v1",
                    "operation": "summary",
                    "model": "remote-model",
                    "attempt_id": str(fake_id),
                    "status": "failed",
                    "text": "",
                    "error_code": "http_error",
                    "http_status": 418,
                    "provider_error_code": "non_enum_vendor_leak",
                    "usage": to_data(ModelUsage()),
                    "may_have_been_sent": True,
                    "usage_incomplete": False,
                    "transport_attempts": 1,
                },
                (fake_req.artifact_id,),
            )
        )
        learning.finish(fake_id, fake_gen.artifact_id)
        artifact_ids = tuple(x.artifact_id for x in learning.artifacts())

        legacy = experiment_usage(
            runtime,
            learning,
            run_ids=(),
            learning_artifact_ids=artifact_ids,
            usage_audit_profile=None,
        )
        assert "call_rows" not in legacy

        audited = experiment_usage(
            runtime,
            learning,
            run_ids=(),
            learning_artifact_ids=artifact_ids,
            usage_audit_profile=USAGE_AUDIT_PROFILE,
        )
        by_op = {(row["role"], row["http_status"]): row for row in audited["call_rows"]}
        assert by_op[("knowledge_generation", 402)]["provider_error_code"] == "insufficient_balance"
        assert "provider_error_code" not in by_op[("knowledge_generation", 400)]
        assert "provider_error_code" not in by_op[("knowledge_generation", 418)]
        assert by_op[("caption", 429)]["provider_error_code"] == "rate_limit"
        assert private_msg not in json.dumps(audited)


def test_embedding_retry_and_usage_audit_persist_provider_error_code(tmp_path: Path) -> None:
    private_msg = "PRIVATE-EMBEDDING-KEY-ERR"

    def emb_cfg() -> EmbeddingConfig:
        return EmbeddingConfig(
            base_url="http://127.0.0.1:1/v1",
            model="embed-v1",
            model_version="1",
            dimensions=2,
            api_key_env=None,
            allow_loopback_http=True,
        )

    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        LearningStore(tmp_path / "learning", uuid4()) as learning,
    ):
        gw_auth = OpenAICompatibleEmbedding(
            emb_cfg(),
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    401, json={"error": {"type": "authentication_error", "message": private_msg}}
                )
            ),
        )
        durable_auth = DurableEmbedding(
            learning,
            uuid4(),
            gw_auth,
            policy=LearningRetryPolicy(
                max_attempts=1, initial_delay_seconds=0, max_delay_seconds=0
            ),
            max_calls=2,
            max_input_bytes=4096,
            timeout_seconds=10,
        )
        with pytest.raises(EmbeddingError, match="durable_embedding_http_error"):
            asyncio.run(durable_auth.embed(("hello",)))

        attempts_auth = gw_auth.snapshot()["attempts"]
        assert isinstance(attempts_auth, list) and isinstance(attempts_auth[0], dict)
        assert attempts_auth[0]["provider_error_code"] == "authentication"
        outcome_auth = artifact_body(learning.artifacts("durable-embedding-outcome")[0])
        assert outcome_auth["provider_error_code"] == "authentication"
        assert outcome_auth["http_status"] == 401
        assert private_msg not in json.dumps(outcome_auth)

        gw_empty = OpenAICompatibleEmbedding(
            emb_cfg(),
            transport=httpx.MockTransport(lambda _: httpx.Response(400, json={})),
        )
        durable_empty = DurableEmbedding(
            learning,
            uuid4(),
            gw_empty,
            policy=LearningRetryPolicy(
                max_attempts=1, initial_delay_seconds=0, max_delay_seconds=0
            ),
            max_calls=2,
            max_input_bytes=4096,
            timeout_seconds=10,
        )
        with pytest.raises(EmbeddingError, match="durable_embedding_http_error"):
            asyncio.run(durable_empty.embed(("world",)))

        attempts_empty = gw_empty.snapshot()["attempts"]
        assert isinstance(attempts_empty, list) and isinstance(attempts_empty[0], dict)
        assert "provider_error_code" not in attempts_empty[0]
        outcome_empty = artifact_body(
            next(
                item
                for item in learning.artifacts("durable-embedding-outcome")
                if artifact_body(item)["http_status"] == 400
            )
        )
        assert "provider_error_code" not in outcome_empty

        audited = experiment_usage(
            runtime,
            learning,
            run_ids=(),
            learning_artifact_ids=tuple(x.artifact_id for x in learning.artifacts()),
            usage_audit_profile=USAGE_AUDIT_PROFILE,
        )
        by_status = {row["http_status"]: row for row in audited["call_rows"]}
        assert by_status[401]["provider_error_code"] == "authentication"
        assert "provider_error_code" not in by_status[400]
