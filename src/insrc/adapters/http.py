"""Bounded transport with explicit retries for repeatable inference requests only."""

import asyncio
import math
import os
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from random import SystemRandom
from typing import Any
from urllib.parse import urlsplit

import httpx

from insrc.domain.codec import ContractError, require, strict_json
from insrc.domain.codec import json_bytes as json_bytes


def endpoint(value: str, allow_loopback_http: bool = False) -> str:
    try:
        parsed = urlsplit(value)
        require(
            len(value) <= 2048
            and value.isascii()
            and not any(c.isspace() for c in value)
            and bool(parsed.hostname)
            and parsed.username is None
            and parsed.password is None
            and not parsed.query
            and not parsed.fragment
            and "\\" not in value
            and (parsed.port is None or 1 <= parsed.port <= 65535),
            "Invalid service endpoint",
        )
        require(
            parsed.scheme == "https"
            or (
                allow_loopback_http
                and parsed.scheme == "http"
                and parsed.hostname in {"127.0.0.1", "::1"}
            ),
            "HTTPS required outside explicit loopback development",
        )
    except ValueError:
        raise ContractError("Invalid service endpoint") from None
    return value.rstrip("/")


def credential(env_name: str | None) -> str | None:
    if env_name is None:
        return None
    require(
        re.fullmatch(r"[A-Z][A-Z0-9_]{0,127}", env_name) is not None,
        "Invalid credential environment name",
    )
    value = os.environ.get(env_name)
    require(
        value is not None
        and 0 < len(value) <= 4096
        and value.isascii()
        and not any(c.isspace() or ord(c) < 33 for c in value),
        "Credential unavailable or invalid",
    )
    return value


MAX_ERROR_SNIPPET_BYTES = 8192
MAX_ERROR_DIAGNOSTIC_SECONDS = 0.25
PROVIDER_ERROR_CODES = frozenset(
    {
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
)

_PROVIDER_ERROR_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "insufficient_balance",
        (
            "insufficient_quota",
            "insufficient_balance",
            "insufficient_funds",
            "billing_hard_limit_reached",
            "quota_exceeded",
            "account_deactivated",
            "credit_balance",
            "out_of_credit",
            "arrears",
            "overdue",
        ),
        (
            "insufficient balance",
            "insufficient quota",
            "insufficient credit",
            "insufficient funds",
            "exceeded your current quota",
            "billing hard limit",
            "credit balance",
            "out of credits",
            "balance is not enough",
            "quota exceeded",
            "arrears",
            "top up",
        ),
    ),
    (
        "rate_limit",
        (
            "rate_limit_exceeded",
            "rate_limit",
            "too_many_requests",
            "throttling",
            "rpm_limit",
            "tpm_limit",
            "concurrency_limit",
        ),
        (
            "rate limit",
            "too many requests",
            "requests per min",
            "tokens per min",
            "throttl",
        ),
    ),
    (
        "authentication",
        (
            "invalid_api_key",
            "authentication_error",
            "unauthorized",
            "unauthenticated",
            "invalid_token",
            "expired_api_key",
            "missing_api_key",
        ),
        (
            "invalid api key",
            "incorrect api key",
            "api key not valid",
            "invalid_api_key",
            "authentication",
            "unauthorized",
            "invalid token",
            "missing bearer",
            "expired token",
        ),
    ),
    (
        "permission_denied",
        (
            "permission_denied",
            "forbidden",
            "access_denied",
            "insufficient_permissions",
            "organization_restricted",
            "region_restricted",
            "unsupported_country_region_territory",
        ),
        (
            "permission denied",
            "access denied",
            "forbidden",
            "unsupported_country_region_territory",
            "region not supported",
            "do not have access",
        ),
    ),
    (
        "content_filter",
        (
            "content_filter",
            "content_policy_violation",
            "safety",
            "moderation",
            "sensitive_content",
            "data_inspection_failed",
        ),
        (
            "content filter",
            "content_filter",
            "content policy",
            "data inspection",
            "inappropriate content",
            "moderation",
            "safety",
        ),
    ),
    (
        "context_length",
        (
            "context_length_exceeded",
            "max_tokens_exceeded",
            "string_above_max_length",
            "prompt_too_long",
            "input_too_long",
            "token_limit",
        ),
        (
            "maximum context length",
            "context length",
            "context window",
            "too many tokens",
            "token limit exceeded",
            "prompt is too long",
            "input is too long",
            "max_tokens",
        ),
    ),
    (
        "model_unavailable",
        (
            "model_not_found",
            "model_unavailable",
            "engine_not_found",
            "deployment_not_found",
            "no_such_model",
            "model_overloaded",
            "overloaded",
            "service_unavailable",
        ),
        (
            "model not found",
            "model_not_found",
            "model is overloaded",
            "currently unavailable",
            "server is busy",
            "deployment not found",
            "engine not found",
            "does not exist",
        ),
    ),
    (
        "invalid_request",
        (
            "invalid_request_error",
            "invalid_request",
            "bad_request",
            "invalid_parameter",
            "invalid_argument",
            "unsupported_parameter",
            "malformed_request",
            "unprocessable_entity",
        ),
        (
            "invalid request",
            "invalid parameter",
            "missing required",
            "unsupported value",
            "unrecognized request argument",
            "malformed",
            "bad request",
        ),
    ),
    (
        "upstream_error",
        (
            "server_error",
            "internal_error",
            "internal_server_error",
            "upstream_error",
            "bad_gateway",
            "gateway_timeout",
            "api_connection_error",
            "timeout",
        ),
        (
            "internal server error",
            "bad gateway",
            "gateway timeout",
            "upstream",
            "temporarily unavailable",
            "server had an error",
            "please try again later",
        ),
    ),
)


def classify_provider_error(document: object) -> str | None:
    """Map an untrusted JSON error object to a closed enum without retaining raw text."""
    if not isinstance(document, dict):
        return None
    nested = document.get("error")
    nested_dict = nested if isinstance(nested, dict) else {}
    structured: list[str] = []
    messages: list[str] = []
    for source in (nested_dict, document):
        for key in ("code", "type", "error_code", "status"):
            value = source.get(key)
            if type(value) is str and value.strip():
                structured.append(value.strip().casefold())
        for key in ("message", "detail", "error_description"):
            value = source.get(key)
            if type(value) is str and value.strip():
                messages.append(value.strip().casefold())
    if type(nested) is str and nested.strip():
        structured.append(nested.strip().casefold())
        messages.append(nested.strip().casefold())
    if not structured and not messages:
        return None
    joined = " ".join(messages)
    for category, code_tokens, keywords in _PROVIDER_ERROR_RULES:
        if any(token in structured_item for structured_item in structured for token in code_tokens):
            return category
        if any(keyword in joined for keyword in keywords):
            return category
    return "unknown_provider_error"


async def _read_provider_error_code(response: httpx.Response, *, secret: str | None) -> str | None:
    """Safely classify a bounded JSON error body; failures never mask the HTTP status."""
    try:
        if response.headers.get("content-encoding", "identity").lower() != "identity":
            return None
        content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            return None
        chunks = bytearray()
        async for chunk in response.aiter_bytes(chunk_size=4096):
            if len(chunks) + len(chunk) > MAX_ERROR_SNIPPET_BYTES:
                return None
            chunks.extend(chunk)
        if not chunks:
            return None
        if secret is not None and secret.encode("ascii") in chunks:
            return None
        document = strict_json(chunks.decode("utf-8"), MAX_ERROR_SNIPPET_BYTES)
        if type(document) is not dict:
            return None
        if secret is not None:
            pending: list[object] = [document]
            while pending:
                item = pending.pop()
                if isinstance(item, dict):
                    pending.extend(item.keys())
                    pending.extend(item.values())
                elif isinstance(item, list):
                    pending.extend(item)
                elif isinstance(item, str) and secret in item:
                    return None
        return classify_provider_error(document)
    except asyncio.CancelledError:
        raise
    except Exception:
        return None


async def _close_error_resource(close: Callable[[], Awaitable[None]], deadline: float) -> None:
    """Best-effort cleanup after known HTTP failure, without consuming its whole deadline."""
    try:
        remaining = max(0.0, deadline - time.monotonic())
        async with asyncio.timeout(min(MAX_ERROR_DIAGNOSTIC_SECONDS, remaining / 2)):
            await close()
    except Exception:
        # Cleanup diagnostics cannot replace the already received failure. In particular,
        # CancelledError is a BaseException and still propagates on explicit cancellation.
        return


class TransportError(RuntimeError):
    def __init__(
        self,
        code: str,
        http_status: int | None = None,
        *,
        sent: bool = True,
        attempts: int = 1,
        usage_incomplete: bool = False,
        retry_after: float | None = None,
        provider_error_code: str | None = None,
    ) -> None:
        require(
            provider_error_code is None
            or type(provider_error_code) is str
            and provider_error_code in PROVIDER_ERROR_CODES,
            "Invalid provider error classification",
        )
        self.code, self.http_status, self.sent = code, http_status, sent
        self.attempts, self.usage_incomplete = attempts, usage_incomplete
        self.retry_after = retry_after
        self.provider_error_code = provider_error_code
        super().__init__(code)


@dataclass(frozen=True)
class HttpReply:
    status: int
    document: dict[str, Any]
    attempts: int = 1
    usage_incomplete: bool = False


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 1
    initial_delay_seconds: float = 1.0
    max_delay_seconds: float = 8.0

    def __post_init__(self) -> None:
        require(type(self.max_attempts) is int and 1 <= self.max_attempts <= 3, "Retry limit")
        require(
            all(
                type(x) in (int, float) and math.isfinite(x)
                for x in (self.initial_delay_seconds, self.max_delay_seconds)
            )
            and 0 <= self.initial_delay_seconds <= self.max_delay_seconds <= 60,
            "Retry delay limit",
        )


NO_RETRY = RetryPolicy()
MODEL_RETRY = RetryPolicy(max_attempts=3)
_RANDOM = SystemRandom()


def _retry_after(value: str | None) -> float | None:
    if value is None or len(value) > 128:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            parsed = parsedate_to_datetime(value)
            if parsed.tzinfo is None:
                return None
            seconds = (parsed - datetime.now(UTC)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return None
    return max(0.0, seconds) if math.isfinite(seconds) and seconds >= 0 else None


class JsonHttp:
    def __init__(
        self,
        base_url: str,
        *,
        api_key_env: str | None,
        allow_loopback_http: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
        retry_policy: RetryPolicy = NO_RETRY,
    ) -> None:
        self.base_url = endpoint(base_url, allow_loopback_http)
        self.api_key_env, self.transport = api_key_env, transport
        self.retry_policy = retry_policy

    async def post(
        self,
        path: str,
        body: bytes,
        *,
        timeout: float,
        max_response_bytes: int,
        max_request_bytes: int = 32 * 1024 * 1024,
    ) -> HttpReply:
        require(
            path.startswith("/") and "?" not in path and ".." not in path, "Invalid adapter route"
        )
        require(len(body) <= max_request_bytes, "Request limit")
        require(type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0, "Timeout")
        # A retry policy is never authorization to repeat stateful tool execution.
        require(
            self.retry_policy.max_attempts == 1 or path == "/chat/completions",
            "Retry policy requires an inference route",
        )
        try:
            secret = credential(self.api_key_env)
        except ContractError:
            raise TransportError("credential_unavailable", sent=False, attempts=0) from None
        deadline = time.monotonic() + timeout
        attempts, sent, incomplete, in_flight = 0, False, False, False
        try:
            async with asyncio.timeout(timeout):
                for index in range(self.retry_policy.max_attempts):
                    if time.monotonic() >= deadline:
                        raise TimeoutError
                    attempts = index + 1
                    try:
                        in_flight = True
                        reply = await self._post_once(
                            path,
                            body,
                            timeout=max(0.001, deadline - time.monotonic()),
                            max_response_bytes=max_response_bytes,
                            secret=secret,
                        )
                        return replace(reply, attempts=attempts, usage_incomplete=incomplete)
                    except TransportError as error:
                        in_flight = False
                        sent = sent or error.sent
                        incomplete = incomplete or error.sent
                        error.attempts, error.sent = attempts, sent
                        error.usage_incomplete = incomplete
                        transient = error.code in {"transport_error", "timeout"} or (
                            error.code == "http_error"
                            and error.http_status in {408, 409, 429, 500, 502, 503, 504}
                        )
                        if not transient or attempts == self.retry_policy.max_attempts:
                            raise
                        delay = error.retry_after
                        if delay is None:
                            delay = min(
                                self.retry_policy.max_delay_seconds,
                                self.retry_policy.initial_delay_seconds * 2**index,
                            ) * _RANDOM.uniform(0.75, 1.0)
                        # Never retry earlier than Retry-After or extend the total deadline.
                        if delay > 60 or delay >= deadline - time.monotonic():
                            raise
                        await asyncio.sleep(delay)
        except TimeoutError:
            raise TransportError(
                "timeout",
                sent=sent or in_flight,
                attempts=attempts,
                usage_incomplete=incomplete or in_flight,
            ) from None
        raise AssertionError("Retry loop ended without an outcome")

    async def _post_once(
        self,
        path: str,
        body: bytes,
        *,
        timeout: float,
        max_response_bytes: int,
        secret: str | None,
    ) -> HttpReply:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Accept-Encoding": "identity",
        }
        if secret is not None:
            headers["Authorization"] = "Bearer " + secret
        deadline = time.monotonic() + timeout
        known_error: TransportError | None = None
        response: httpx.Response | None = None
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout),
            follow_redirects=False,
            trust_env=False,
            limits=httpx.Limits(max_connections=1, max_keepalive_connections=0),
            transport=self.transport,
        )
        try:
            async with asyncio.timeout(timeout):
                try:
                    response = await client.send(
                        client.build_request(
                            "POST", self.base_url + path, content=body, headers=headers
                        ),
                        stream=True,
                    )
                    if response.status_code != 200:
                        # Save the definite outcome before optional diagnostics. A slow or
                        # broken error body must not turn an HTTP failure into an unknown send.
                        known_error = TransportError(
                            "http_error",
                            response.status_code,
                            retry_after=_retry_after(response.headers.get("retry-after")),
                        )
                        remaining = max(0.0, deadline - time.monotonic())
                        try:
                            async with asyncio.timeout(
                                min(MAX_ERROR_DIAGNOSTIC_SECONDS, remaining / 4)
                            ):
                                known_error.provider_error_code = await _read_provider_error_code(
                                    response, secret=secret
                                )
                        except TimeoutError:
                            pass
                        raise known_error
                    if response.headers.get("content-encoding", "identity").lower() != "identity":
                        raise TransportError("invalid_response", response.status_code)
                    content_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
                    if content_type != "application/json":
                        raise TransportError("invalid_response", response.status_code)
                    chunks = bytearray()
                    async for chunk in response.aiter_bytes(chunk_size=65536):
                        if len(chunks) + len(chunk) > max_response_bytes:
                            raise TransportError("response_limit", response.status_code)
                        chunks.extend(chunk)
                    if secret is not None and secret.encode("ascii") in chunks:
                        raise TransportError("invalid_response", response.status_code)
                    document = strict_json(chunks.decode("utf-8"), max_response_bytes)
                    require(type(document) is dict, "Expected response object")
                    if secret is not None:
                        pending = [document]
                        while pending:
                            item = pending.pop()
                            if isinstance(item, dict):
                                pending.extend(item.keys())
                                pending.extend(item.values())
                            elif isinstance(item, list):
                                pending.extend(item)
                            elif isinstance(item, str) and secret in item:
                                raise TransportError("invalid_response", response.status_code)
                    return HttpReply(response.status_code, document)
                finally:
                    if known_error is not None:
                        try:
                            if response is not None:
                                await _close_error_resource(response.aclose, deadline)
                        finally:
                            await _close_error_resource(client.aclose, deadline)
                    else:
                        try:
                            if response is not None:
                                await response.aclose()
                        finally:
                            await client.aclose()
        except (httpx.ConnectTimeout, httpx.PoolTimeout):
            raise known_error or TransportError("timeout", sent=False) from None
        except (TimeoutError, httpx.TimeoutException):
            raise known_error or TransportError("timeout") from None
        except httpx.ConnectError:
            raise known_error or TransportError("transport_error", sent=False) from None
        except httpx.HTTPError:
            raise known_error or TransportError("transport_error") from None
        except (ContractError, UnicodeError):
            raise TransportError("invalid_response", 200) from None
