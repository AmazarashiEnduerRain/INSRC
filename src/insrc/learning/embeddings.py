"""Bounded embedding gateways; the deterministic fixture is not semantic retrieval.

XSkill's MIT-licensed experience_retriever.py informed the compatibility boundary.
This implementation uses INSRC's single-request transport and strict indexed replies.
"""

import asyncio
import hashlib
import json
import math
import time
from dataclasses import dataclass
from typing import ClassVar, NoReturn, Protocol

import httpx

from insrc.adapters.http import JsonHttp, TransportError, endpoint, json_bytes
from insrc.adapters.openai_compatible import usage_from
from insrc.domain.codec import Contract, require, to_data
from insrc.domain.hashing import sha256_bytes
from insrc.knowledge.contracts import digest

MAX_BATCH = 16
MAX_DIMENSIONS = 4096
MAX_INPUT_BYTES = 1024 * 1024
MAX_REQUEST_BYTES = 2 * 1024 * 1024
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
Vectors = tuple[tuple[float, ...], ...]


class EmbeddingError(RuntimeError):
    """A fixed error code, without provider response text or credentials."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class EmbeddingGateway(Protocol):
    @property
    def identity(self) -> str: ...
    @property
    def dimensions(self) -> int: ...
    async def embed(self, texts: tuple[str, ...]) -> Vectors: ...


def input_size(texts: tuple[str, ...]) -> int:
    if type(texts) is not tuple or not 1 <= len(texts) <= MAX_BATCH:
        raise EmbeddingError("invalid_input")
    total = 0
    for text in texts:
        if type(text) is not str:
            raise EmbeddingError("invalid_input")
        if not text.strip():
            raise EmbeddingError("empty_input")
        try:
            total += len(text.encode("utf-8"))
        except UnicodeError:
            raise EmbeddingError("invalid_input") from None
        if total > MAX_INPUT_BYTES:
            raise EmbeddingError("input_limit")
    return total


def validate_vectors(value: object, count: int, dimensions: int) -> Vectors:
    if (
        type(dimensions) is not int
        or not 1 <= dimensions <= MAX_DIMENSIONS
        or not isinstance(value, (list, tuple))
        or len(value) != count
    ):
        raise EmbeddingError("invalid_vectors")
    result = []
    for vector in value:
        if not isinstance(vector, (list, tuple)) or len(vector) != dimensions:
            raise EmbeddingError("invalid_vectors")
        converted = []
        for number in vector:
            if type(number) not in (int, float):
                raise EmbeddingError("invalid_vectors")
            try:
                coordinate = float(number)
            except (OverflowError, ValueError):
                raise EmbeddingError("invalid_vectors") from None
            if not math.isfinite(coordinate):
                raise EmbeddingError("invalid_vectors")
            converted.append(coordinate)
        norm = math.hypot(*converted)
        if not math.isfinite(norm) or norm <= 0:
            raise EmbeddingError("invalid_vectors")
        result.append(tuple(converted))
    return tuple(result)


# 本地测试所使用的Embedding网关。后续可以考虑删除
class HashEmbedding:
    """Deterministic pseudo-vectors for offline fixtures; no semantic quality claim."""

    def __init__(self, dimensions: int = 64, *, max_calls: int = 128) -> None:
        require(
            type(dimensions) is int and 1 <= dimensions <= MAX_DIMENSIONS, "Embedding dimension"
        )
        require(type(max_calls) is int and 1 <= max_calls <= 256, "Embedding call limit")
        self.dimensions, self.max_calls = dimensions, max_calls
        self.identity = "fixture/hash-embedding/v1:" + str(dimensions)
        self.calls = 0
        self.input_bytes = 0

    async def embed(self, texts: tuple[str, ...]) -> Vectors:
        size = input_size(texts)
        if self.calls >= self.max_calls:
            raise EmbeddingError("call_budget")
        if self.input_bytes + size > 32 * 1024 * 1024:
            raise EmbeddingError("input_budget")
        self.calls += 1
        self.input_bytes += size
        result = []
        for text in texts:
            seed = hashlib.sha256(text.encode("utf-8")).digest()
            values: list[float] = []
            for index in range((self.dimensions + 31) // 32):
                block = hashlib.sha256(seed + index.to_bytes(4, "big")).digest()
                values.extend((number - 127.5) / 127.5 for number in block)
            result.append(tuple(values[: self.dimensions]))
        return tuple(result)

    def snapshot(self) -> dict[str, object]:
        return {
            "identity": self.identity,
            "dimensions": self.dimensions,
            "calls": self.calls,
            "max_calls": self.max_calls,
            "input_bytes": self.input_bytes,
            "max_total_input_bytes": 32 * 1024 * 1024,
            "external_calls": 0,
            "semantic": False,
        }


@dataclass(frozen=True, kw_only=True)
class EmbeddingConfig(Contract):
    schema_version: ClassVar[str] = "insrc.embedding-config/v1"
    base_url: str
    model: str
    model_version: str
    dimensions: int
    api_key_env: str | None = "INSRC_EMBEDDING_API_KEY"
    allow_loopback_http: bool = False
    request_dimensions: bool = False
    timeout_seconds: float = 60.0
    max_calls: int = 128
    max_total_input_bytes: int = 8 * 1024 * 1024

    def validate(self) -> None:
        endpoint(self.base_url, self.allow_loopback_http)
        for value in (self.model, self.model_version):
            require(bool(value.strip()) and len(value.encode("utf-8")) <= 256, "Embedding model")
        require(1 <= self.dimensions <= MAX_DIMENSIONS, "Embedding dimension")
        require(0 < self.timeout_seconds <= 300, "Embedding timeout")
        require(1 <= self.max_calls <= 256, "Embedding call limit")
        require(1 <= self.max_total_input_bytes <= 32 * 1024 * 1024, "Embedding total input limit")
        require(
            self.api_key_env is not None
            or self.base_url.startswith(("http://127.0.0.1:", "http://[::1]:")),
            "Remote embedding credential reference required",
        )


class OpenAICompatibleEmbedding:
    """One bounded HTTP request per embed; no retries or implicit model fallback."""

    def __init__(
        self,
        config: EmbeddingConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        audit_version: int = 1,
    ) -> None:
        require(type(audit_version) is int and audit_version in {1, 2}, "Embedding audit version")
        self.audit_version = audit_version
        self.config = config
        self.dimensions = config.dimensions
        self.identity = "openai-compatible-embedding/v1:" + digest(
            {
                "endpoint": endpoint(config.base_url, config.allow_loopback_http),
                "model": config.model,
                "model_version": config.model_version,
                "dimensions": config.dimensions,
                "request_dimensions": config.request_dimensions,
                "encoding_format": "float",
            }
        )
        self.http = JsonHttp(
            config.base_url,
            api_key_env=config.api_key_env,
            allow_loopback_http=config.allow_loopback_http,
            transport=transport,
        )
        self._attempts: list[dict[str, object]] = []
        self._input_bytes = 0
        self._busy = False
        self._rejections: dict[str, int] = {}

    def _reject(self, code: str) -> NoReturn:
        self._rejections[code] = self._rejections.get(code, 0) + 1
        raise EmbeddingError(code)

    async def embed(self, texts: tuple[str, ...]) -> Vectors:
        try:
            size = input_size(texts)
        except EmbeddingError as error:
            self._reject(error.code)
        if self._busy:
            self._reject("inflight")
        if len(self._attempts) >= self.config.max_calls:
            self._reject("call_budget")
        if self._input_bytes + size > self.config.max_total_input_bytes:
            self._reject("input_budget")
        payload: dict[str, object] = {
            "model": self.config.model,
            "input": list(texts),
            "encoding_format": "float",
        }
        if self.config.request_dimensions:
            payload["dimensions"] = self.dimensions
        body = json_bytes(payload)
        if len(body) > MAX_REQUEST_BYTES:
            self._reject("request_limit")
        attempt: dict[str, object] = {
            "request_sha256": sha256_bytes(body),
            "input_count": len(texts),
            "input_utf8_bytes": size,
            "request_bytes": len(body),
            "status": "started",
            "may_have_been_sent": False,
            "usage": None,
            "canonical_response_bytes": None,
        }
        if self.audit_version == 2:
            attempt.update(transport_attempts=None, usage_incomplete=True, retry_after=None)
        self._attempts.append(attempt)
        self._input_bytes += size
        self._busy = True
        started = time.perf_counter()
        task = asyncio.current_task()
        cancellations = task.cancelling() if task is not None else 0
        deadline = asyncio.timeout(self.config.timeout_seconds)

        def interruption() -> None:
            # Cancellation dominates provider errors: callers must not continue
            # into a reading fallback after a transport suppresses cancellation.
            if task is not None and task.cancelling() > cancellations:
                attempt.update(status="cancelled", may_have_been_sent=True)
                raise asyncio.CancelledError from None
            if deadline.expired() or time.perf_counter() - started >= self.config.timeout_seconds:
                attempt.update(status="timeout", may_have_been_sent=True)
                raise EmbeddingError("timeout") from None

        try:
            async with deadline:
                reply = await self.http.post(
                    "/embeddings",
                    body,
                    timeout=self.config.timeout_seconds,
                    max_request_bytes=MAX_REQUEST_BYTES,
                    max_response_bytes=MAX_RESPONSE_BYTES,
                )
            attempt.update(
                may_have_been_sent=True,
                http_status=reply.status,
                usage=to_data(usage_from(reply.document)),
                canonical_response_bytes=len(json_bytes(reply.document)),
            )
            if self.audit_version == 2:
                attempt.update(
                    transport_attempts=reply.attempts, usage_incomplete=reply.usage_incomplete
                )
            # A transport can swallow cancellation and return a billable response.
            # Preserve observed usage, but never promote late vectors into retrieval.
            interruption()
            rows = reply.document.get("data")
            if type(rows) is not list or len(rows) != len(texts):
                raise EmbeddingError("invalid_response")
            vectors: list[object] = [None] * len(texts)
            seen: set[int] = set()
            for row in rows:
                if type(row) is not dict:
                    raise EmbeddingError("invalid_response")
                index = row.get("index")
                if type(index) is not int or not 0 <= index < len(texts) or index in seen:
                    raise EmbeddingError("invalid_response")
                seen.add(index)
                vectors[index] = row.get("embedding")
            result = validate_vectors(vectors, len(texts), self.dimensions)
            attempt.update(status="succeeded", output_count=len(result), dimensions=self.dimensions)
            return result
        except asyncio.CancelledError:
            attempt.update(status="cancelled", may_have_been_sent=True)
            raise
        except TimeoutError:
            interruption()
            attempt.update(status="timeout", may_have_been_sent=True)
            raise EmbeddingError("timeout") from None
        except TransportError as error:
            attempt["http_status"] = error.http_status
            if self.audit_version == 2:
                attempt.update(
                    transport_attempts=error.attempts,
                    usage_incomplete=error.usage_incomplete,
                    retry_after=error.retry_after,
                )
                if error.provider_error_code is not None:
                    attempt["provider_error_code"] = error.provider_error_code
            interruption()
            attempt.update(
                status=error.code, may_have_been_sent=error.sent, http_status=error.http_status
            )
            raise EmbeddingError(error.code) from None
        except EmbeddingError as error:
            interruption()
            attempt["status"] = error.code
            raise
        except Exception:
            interruption()
            attempt.update(status="gateway_error", may_have_been_sent=True)
            raise EmbeddingError("gateway_error") from None
        finally:
            attempt["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
            self._busy = False

    def snapshot(self) -> dict[str, object]:
        # Deep-copy nested audit values: callers cannot mutate the gateway's record.
        return {
            "identity": self.identity,
            "dimensions": self.dimensions,
            "calls": len(self._attempts),
            "max_calls": self.config.max_calls,
            "input_bytes": self._input_bytes,
            "max_total_input_bytes": self.config.max_total_input_bytes,
            "max_batch": MAX_BATCH,
            "max_request_bytes": MAX_REQUEST_BYTES,
            "max_response_bytes": MAX_RESPONSE_BYTES,
            "attempts": json.loads(json_bytes(self._attempts)),
            "rejections": dict(self._rejections),
        }
