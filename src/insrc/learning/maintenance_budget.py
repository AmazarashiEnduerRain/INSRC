"""Durable maintenance embedding reservations, independent of model-token budgets.

An interrupted reservation never authorizes a blind retry. Successful vectors are
stored individually, so a 16 by 4096 result cannot overflow one artifact envelope.
"""

import asyncio
import threading
import time
from typing import Any
from uuid import UUID, uuid5

from insrc.domain.codec import from_data, require
from insrc.domain.model_io import ModelUsage
from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import digest
from insrc.learning.budget import trustworthy_usage
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.embedding_retry import DurableEmbedding
from insrc.learning.embeddings import (
    EmbeddingError,
    EmbeddingGateway,
    HashEmbedding,
    OpenAICompatibleEmbedding,
    Vectors,
    input_size,
    validate_vectors,
)
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.store import LearningStore

_ACTIVE: set[tuple[UUID, str]] = set()
_LOCK = threading.RLock()


_body = artifact_body


def _outcome(store: LearningStore, request: KnowledgeArtifact) -> KnowledgeArtifact | None:
    result = store.find("maintenance-embedding-result", request.artifact_id)
    if result is not None:
        return result
    body = _body(request)
    vectors = [
        item
        for item in store.artifacts("maintenance-embedding-vector")
        if item.parents == (request.artifact_id,)
    ]
    by_index = {_body(item)["index"]: item for item in vectors}
    if len(by_index) != body["input_count"] or set(by_index) != set(range(body["input_count"])):
        return None
    # All vector commits survived; reconstruct the absent terminal envelope locally.
    ordered = [by_index[i] for i in range(body["input_count"])]
    validate_vectors(tuple(_body(x)["vector"] for x in ordered), len(ordered), body["dimensions"])
    return store.put(
        make_artifact(
            "maintenance-embedding-result",
            {
                "status": "succeeded",
                "vector_ids": [x.artifact_id for x in ordered],
                "error_code": None,
                "may_have_been_sent": True,
                "usage": None,
                "recovered_vectors": True,
            },
            (request.artifact_id, *(x.artifact_id for x in ordered)),
        )
    )


def resolve_embedding_interrupted(
    store: LearningStore, request_id: str, *, reason: str
) -> KnowledgeArtifact:
    """Explicitly close a dead request as unknown; a NEW job may then retry it.

    This does not release the original job's call/input quota or turn the old
    request into success. The owner must first establish that its worker stopped.
    """
    require(bool(reason.strip()) and len(reason.encode()) <= 2048, "Recovery reason required")
    with _LOCK:
        if (store.store_id, request_id) in _ACTIVE:
            raise StoreError("embedding_still_active")
        request = store.artifact(request_id)
        require(request.kind == "maintenance-embedding-request", "Expected embedding request")
        saved = _outcome(store, request)
        if saved is not None:
            return saved
        return store.put(
            make_artifact(
                "maintenance-embedding-result",
                {
                    "status": "unknown",
                    "vector_ids": [],
                    "error_code": "interrupted",
                    "may_have_been_sent": True,
                    "usage": None,
                    "recovery_reason": reason,
                },
                (request_id,),
            )
        )


class MaintenanceEmbedding:
    """Per-job persisted quota, while retaining the provider's cache identity."""

    def __init__(
        self,
        store: LearningStore,
        manifest: KnowledgeArtifact,
        operation_id: UUID,
        gateway: EmbeddingGateway,
        *,
        max_calls: int,
        max_input_bytes: int,
        timeout_seconds: float,
        retry_policy: LearningRetryPolicy | None = None,
    ) -> None:
        self.store, self.manifest, self.operation_id = store, manifest, operation_id
        self.gateway = gateway
        self.identity, self.dimensions = gateway.identity, gateway.dimensions
        self.max_calls, self.max_input_bytes = max_calls, max_input_bytes
        self.timeout_seconds = timeout_seconds
        self._durable = (
            DurableEmbedding(
                store,
                operation_id,
                gateway,
                policy=retry_policy,
                max_calls=max_calls,
                max_input_bytes=max_input_bytes,
                timeout_seconds=timeout_seconds,
            )
            if retry_policy
            else None
        )

    @property
    def recovery_identity(self) -> str | None:
        return self._durable.recovery_identity if self._durable else None

    def snapshot(self) -> dict[str, Any] | None:
        return self._durable.snapshot() if self._durable else None

    def requests(self) -> tuple[KnowledgeArtifact, ...]:
        if self._durable is not None:
            return self._durable.requests()
        return tuple(
            item
            for item in self.store.artifacts("maintenance-embedding-request")
            if _body(item)["job_id"] == str(self.operation_id)
        )

    def usage(self) -> dict[str, Any]:
        if self._durable is not None:
            return self._durable.usage()
        result: dict[str, Any] = {
            "physical_attempts": 0,
            "calls": 0,
            "input_bytes": 0,
            "known_input_tokens": 0,
            "unknown_usage_attempts": 0,
            "pending_request_ids": [],
            "not_sent_attempts": 0,
            "max_calls": self.max_calls,
            "max_input_bytes": self.max_input_bytes,
            "fixture": isinstance(self.gateway, HashEmbedding),  # 本地测试使用
        }
        for request in self.requests():
            result["physical_attempts"] += 1
            request_body = _body(request)
            outcome = _outcome(self.store, request)
            body = _body(outcome) if outcome is not None else None
            usage = (
                from_data(body["usage"], ModelUsage)
                if body is not None and body.get("usage") is not None
                else ModelUsage()
            )
            positive_usage = any(
                x is not None and x > 0
                for x in (usage.input_tokens, usage.output_tokens, usage.total_tokens)
            )
            if body is not None and not body["may_have_been_sent"] and not positive_usage:
                result["not_sent_attempts"] += 1
                continue
            result["calls"] += 1
            result["input_bytes"] += request_body["input_bytes"]
            if trustworthy_usage(usage) and usage.input_tokens is not None:
                result["known_input_tokens"] += usage.input_tokens
            else:
                result["unknown_usage_attempts"] += 1
            if body is None:
                result["pending_request_ids"].append(request.artifact_id)
        return result

    def _audit(self, before_count: int | None) -> dict[str, Any]:
        if isinstance(self.gateway, OpenAICompatibleEmbedding):
            observation = self.gateway.snapshot()
            attempts = observation["attempts"]
            if isinstance(attempts, list) and before_count is not None:
                if len(attempts) == before_count:
                    return {"may_have_been_sent": False, "usage": None}
                last: dict[str, Any] = attempts[before_count]
                return {
                    "may_have_been_sent": last["may_have_been_sent"],
                    "usage": last["usage"],
                    "gateway_status": last["status"],
                }
        return {"may_have_been_sent": True, "usage": None}

    def _vectors(self, result: KnowledgeArtifact) -> Vectors:
        body = _body(result)
        if body["status"] != "succeeded":
            raise EmbeddingError("maintenance_embedding_" + body["error_code"])
        vectors = tuple(_body(self.store.artifact(x))["vector"] for x in body["vector_ids"])
        return validate_vectors(vectors, len(vectors), self.dimensions)

    async def embed(self, texts: tuple[str, ...]) -> Vectors:
        if self._durable is not None:
            return await self._durable.embed(texts)
        size = input_size(texts)
        if self.gateway.identity != self.identity or self.gateway.dimensions != self.dimensions:
            raise EmbeddingError("identity_changed")
        content = make_artifact(
            "maintenance-embedding-content",
            {
                "identity": self.identity,
                "dimensions": self.dimensions,
                "text_digests": [digest(text) for text in texts],
                "input_count": len(texts),
                "input_bytes": size,
            },
        )
        request = make_artifact(
            "maintenance-embedding-request",
            {**_body(content), "job_id": str(self.operation_id), "content_id": content.artifact_id},
            (self.manifest.artifact_id, content.artifact_id),
        )
        with _LOCK:
            existing = next(
                (x for x in self.requests() if x.artifact_id == request.artifact_id), None
            )
            if existing is not None:
                saved = _outcome(self.store, existing)
                if saved is None:
                    raise EmbeddingError("maintenance_embedding_pending")
                return self._vectors(saved)
        # Index cache commits are independent of this durable provider result.
        # Rebatching its missing tail after a crash must reuse the already-known
        # vectors, including when they came from another completed job.
        wanted = tuple(digest(text) for text in texts)
        covered: dict[str, tuple[float, ...]] = {}
        for prior in self.store.artifacts("maintenance-embedding-request"):
            prior_body = _body(prior)
            if (
                prior_body["identity"] != self.identity
                or prior_body["dimensions"] != self.dimensions
            ):
                continue
            if not set(wanted).intersection(prior_body["text_digests"]):
                continue
            outcome = _outcome(self.store, prior)
            if outcome is None or _body(outcome)["status"] != "succeeded":
                continue
            for key, vector in zip(prior_body["text_digests"], self._vectors(outcome), strict=True):
                if key not in wanted:
                    continue
                if key in covered and covered[key] != vector:
                    raise EmbeddingError("maintenance_embedding_cache_conflict")
                covered[key] = vector
        if covered:
            missing = dict.fromkeys(
                text for text, key in zip(texts, wanted, strict=True) if key not in covered
            )
            if missing:
                vectors = await self.embed(tuple(missing))
                covered.update(
                    (digest(text), vector) for text, vector in zip(missing, vectors, strict=True)
                )
            return tuple(covered[key] for key in wanted)
        key = uuid5(self.operation_id, "embedding/" + content.artifact_id)
        with _LOCK:
            existing = next(
                (x for x in self.requests() if x.artifact_id == request.artifact_id), None
            )
            if existing is not None:
                saved = _outcome(self.store, existing)
                if saved is None:
                    raise EmbeddingError("maintenance_embedding_pending")
                return self._vectors(saved)
            # Rebatching after a partial vector commit must not resend the missing tail.
            hashes = set(_body(content)["text_digests"])
            for prior in self.store.artifacts("maintenance-embedding-request"):
                body = _body(prior)
                if (
                    body["identity"] == self.identity
                    and body["dimensions"] == self.dimensions
                    and hashes.intersection(body["text_digests"])
                    and _outcome(self.store, prior) is None
                ):
                    raise EmbeddingError("maintenance_embedding_pending")
            usage = self.usage()
            if (
                usage["calls"] + 1 > self.max_calls
                or usage["input_bytes"] + size > self.max_input_bytes
            ):
                raise EmbeddingError("maintenance_embedding_budget_exhausted")
            self.store.put(content)
            self.store.put(request)
            self.store.bind(key, request.artifact_id)
            _ACTIVE.add((self.store.store_id, request.artifact_id))
        before_count = None
        if isinstance(self.gateway, OpenAICompatibleEmbedding):
            observation = self.gateway.snapshot()
            attempts = observation["attempts"]
            if isinstance(attempts, list):
                before_count = len(attempts)
        started = time.monotonic()
        try:
            task = asyncio.current_task()
            cancellations = task.cancelling() if task is not None else 0
            deadline = asyncio.timeout(self.timeout_seconds)
            try:
                async with deadline:
                    vectors = validate_vectors(
                        await self.gateway.embed(texts), len(texts), self.dimensions
                    )
                if task is not None and task.cancelling() > cancellations:
                    raise asyncio.CancelledError
                if deadline.expired() or time.monotonic() - started >= self.timeout_seconds:
                    raise TimeoutError
                if (
                    self.gateway.identity != self.identity
                    or self.gateway.dimensions != self.dimensions
                ):
                    raise EmbeddingError("identity_changed")
            except (Exception, asyncio.CancelledError) as error:
                code = (
                    error.code
                    if isinstance(error, EmbeddingError)
                    else (
                        "cancelled"
                        if isinstance(error, asyncio.CancelledError)
                        else "timeout"
                        if isinstance(error, TimeoutError)
                        else "gateway_error"
                    )
                )
                self.store.put(
                    make_artifact(
                        "maintenance-embedding-result",
                        {
                            "status": "unknown",
                            "vector_ids": [],
                            "error_code": code,
                            **self._audit(before_count),
                            "elapsed_ms": int((time.monotonic() - started) * 1000),
                        },
                        (request.artifact_id,),
                    )
                )
                if isinstance(error, asyncio.CancelledError):
                    raise
                raise EmbeddingError("maintenance_embedding_" + code) from None
            vector_artifacts = tuple(
                self.store.put(
                    make_artifact(
                        "maintenance-embedding-vector",
                        {"index": i, "vector": list(vector)},
                        (request.artifact_id,),
                    )
                )
                for i, vector in enumerate(vectors)
            )
            result = self.store.put(
                make_artifact(
                    "maintenance-embedding-result",
                    {
                        "status": "succeeded",
                        "vector_ids": [x.artifact_id for x in vector_artifacts],
                        "error_code": None,
                        **self._audit(before_count),
                        "elapsed_ms": int((time.monotonic() - started) * 1000),
                    },
                    (request.artifact_id, *(x.artifact_id for x in vector_artifacts)),
                )
            )
            return self._vectors(result)
        finally:
            with _LOCK:
                _ACTIVE.discard((self.store.store_id, request.artifact_id))
