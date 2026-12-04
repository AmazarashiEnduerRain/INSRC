"""Opt-in durable embedding attempts; retries never reset the owning scope quota."""

import asyncio
import threading
import time
from typing import Any
from uuid import UUID, uuid5

from insrc.domain.codec import from_data, require, to_data
from insrc.domain.model_io import ModelUsage
from insrc.knowledge.contracts import digest
from insrc.learning.budget import trustworthy_usage
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.embeddings import (
    EmbeddingError,
    EmbeddingGateway,
    HashEmbedding,
    OpenAICompatibleEmbedding,
    Vectors,
    input_size,
    validate_vectors,
)
from insrc.learning.retry import LearningRetryPolicy, retry_delay
from insrc.learning.store import LearningStore

VERSION = "durable-embedding/v1"
_LOCK = threading.RLock()
_ACTIVE: set[tuple[UUID, str]] = set()
_ROOT_ACTIVE: set[tuple[UUID, str]] = set()


def _held_resources(
    store: LearningStore, requests: tuple[KnowledgeArtifact, ...]
) -> tuple[int, int]:
    calls = used_bytes = 0
    for request in requests:
        result = store.find("durable-embedding-outcome", request.artifact_id)
        body = artifact_body(result) if result else {}
        usage = from_data(body["usage"], ModelUsage) if body.get("usage") else ModelUsage()
        positive = any(
            x is not None and x > 0
            for x in (
                usage.input_tokens,
                usage.output_tokens,
                usage.total_tokens,
                usage.cached_input_tokens,
                usage.reasoning_output_tokens,
            )
        )
        if body.get("may_have_been_sent") is False and not positive:
            continue
        calls += 1
        used_bytes += artifact_body(request)["input_bytes"]
    return calls, used_bytes


def durable_embedding_identity(
    gateway: EmbeddingGateway,
    *,
    policy: LearningRetryPolicy,
    max_calls: int,
    max_input_bytes: int,
    timeout_seconds: float,
) -> str:
    return (
        VERSION
        + ":"
        + digest(
            {
                "identity": gateway.identity,
                "dimensions": gateway.dimensions,
                "policy": to_data(policy),
                "max_calls": max_calls,
                "max_input_bytes": max_input_bytes,
                "timeout_seconds": timeout_seconds,
            }
        )
    )


class DurableEmbedding:
    """One semantic provider identity, durable logical calls and separately charged attempts.

    Successful vectors may be reused across scopes. Unresolved overlapping attempts
    block rebatching; only an explicit decision in their owning scope can authorize
    another attempt. No vector cache or restart replenishes the persisted quotas.
    """

    def __init__(
        self,
        store: LearningStore,
        operation_id: UUID,
        gateway: EmbeddingGateway,
        *,
        policy: LearningRetryPolicy,
        max_calls: int,
        max_input_bytes: int,
        timeout_seconds: float,
    ) -> None:
        require(
            isinstance(operation_id, UUID) and operation_id.int != 0, "Embedding scope identity"
        )
        require(type(max_calls) is int and 0 <= max_calls <= 256, "Embedding call quota")
        require(
            type(max_input_bytes) is int and 1 <= max_input_bytes <= 32 * 1024 * 1024,
            "Embedding input quota",
        )
        require(0 < timeout_seconds <= 300, "Embedding attempt timeout")
        self.store, self.operation_id, self.gateway = store, operation_id, gateway
        self.policy = policy
        self.identity, self.dimensions = gateway.identity, gateway.dimensions
        self.max_calls, self.max_input_bytes = max_calls, max_input_bytes
        self.timeout_seconds = timeout_seconds
        self.recovery_identity = durable_embedding_identity(
            gateway,
            policy=policy,
            max_calls=max_calls,
            max_input_bytes=max_input_bytes,
            timeout_seconds=timeout_seconds,
        )
        self.scope = make_artifact(
            "durable-embedding-scope",
            {
                "version": VERSION,
                "scope_id": str(operation_id),
                "identity": self.identity,
                "dimensions": self.dimensions,
                "policy": to_data(policy),
                "limits": {
                    "max_calls": max_calls,
                    "max_input_bytes": max_input_bytes,
                    "timeout_seconds": timeout_seconds,
                },
                "recovery_identity": self.recovery_identity,
            },
        )
        key = uuid5(operation_id, VERSION)
        old = store.binding(key)
        require(old is None or old == self.scope, "Embedding recovery policy changed")
        orphans = [
            x
            for x in store.artifacts("durable-embedding-scope")
            if artifact_body(x)["scope_id"] == str(operation_id)
        ]
        require(all(x == self.scope for x in orphans), "Unbound embedding policy changed")
        store.put(self.scope)
        store.bind(key, self.scope.artifact_id)
        if isinstance(gateway, OpenAICompatibleEmbedding):
            gateway.audit_version = 2

    def requests(self) -> tuple[KnowledgeArtifact, ...]:
        return tuple(
            x
            for x in self.store.artifacts("durable-embedding-attempt")
            if artifact_body(x)["scope_id"] == str(self.operation_id)
        )

    def _outcome(self, request: KnowledgeArtifact) -> KnowledgeArtifact | None:
        saved = self.store.find("durable-embedding-outcome", request.artifact_id)
        if saved is not None:
            return saved
        # Reconstruct only after all vector commits. A partial tail stays unknown.
        vectors = [
            x
            for x in self.store.artifacts("durable-embedding-vector")
            if x.parents == (request.artifact_id,)
        ]
        count = artifact_body(request)["input_count"]
        by_index = {artifact_body(x)["index"]: x for x in vectors}
        require(len(by_index) == len(vectors), "Conflicting durable embedding vectors")
        if len(by_index) != count or set(by_index) != set(range(count)):
            return None
        ordered = [by_index[n] for n in range(count)]
        validate_vectors(tuple(artifact_body(x)["vector"] for x in ordered), count, self.dimensions)
        return self.store.put(
            make_artifact(
                "durable-embedding-outcome",
                {
                    "version": "learning-attempt/v1",
                    "status": "succeeded",
                    "error_code": None,
                    "vector_ids": [x.artifact_id for x in ordered],
                    "may_have_been_sent": True,
                    "usage": None,
                    "transport_attempts": None,
                    "usage_incomplete": True,
                    "http_status": None,
                    "retry_after": None,
                    "elapsed_ms": None,
                    "recovered_vectors": True,
                },
                (request.artifact_id, *(x.artifact_id for x in ordered)),
            )
        )

    def _vectors(self, outcome: KnowledgeArtifact) -> Vectors:
        body = artifact_body(outcome)
        require(body["status"] == "succeeded", "Embedding result is not successful")
        return validate_vectors(
            tuple(artifact_body(self.store.artifact(key))["vector"] for key in body["vector_ids"]),
            len(body["vector_ids"]),
            self.dimensions,
        )

    def usage(self) -> dict[str, Any]:
        report: dict[str, Any] = dict(
            physical_attempts=0,
            calls=0,
            input_bytes=0,
            known_input_tokens=0,
            unknown_usage_attempts=0,
            not_sent_attempts=0,
            known_http_attempts=0,
            unknown_http_attempts=0,
            pending_request_ids=[],
            max_calls=self.max_calls,
            max_input_bytes=self.max_input_bytes,
            fixture=isinstance(self.gateway, HashEmbedding),
        )
        for request in self.requests():
            report["physical_attempts"] += 1
            outcome = self._outcome(request)
            body = artifact_body(outcome) if outcome else {}
            usage = from_data(body["usage"], ModelUsage) if body.get("usage") else ModelUsage()
            positive = any(
                x is not None and x > 0
                for x in (
                    usage.input_tokens,
                    usage.output_tokens,
                    usage.total_tokens,
                    usage.cached_input_tokens,
                    usage.reasoning_output_tokens,
                )
            )
            if body.get("transport_attempts") is not None:
                report["known_http_attempts"] += body["transport_attempts"]
            else:
                report["unknown_http_attempts"] += 1
            if body.get("may_have_been_sent") is False and not positive:
                report["not_sent_attempts"] += 1
                continue
            report["calls"] += 1
            report["input_bytes"] += artifact_body(request)["input_bytes"]
            if trustworthy_usage(usage) and usage.input_tokens is not None:
                report["known_input_tokens"] += usage.input_tokens
            if (
                not trustworthy_usage(usage)
                or usage.input_tokens is None
                or body.get("usage_incomplete")
            ):
                report["unknown_usage_attempts"] += 1
            if outcome is None:
                report["pending_request_ids"].append(request.artifact_id)
        return report

    def snapshot(self) -> dict[str, Any]:
        return {
            "protocol": VERSION,
            "identity": self.identity,
            "dimensions": self.dimensions,
            "scope_id": str(self.operation_id),
            "recovery_identity": self.recovery_identity,
            "request_ids": [x.artifact_id for x in self.requests()],
            **self.usage(),
        }

    def _attempts(self, logical: KnowledgeArtifact) -> tuple[KnowledgeArtifact, ...]:
        attempts = tuple(x for x in self.requests() if x.parents == (logical.artifact_id,))
        require(
            [artifact_body(x)["attempt_index"] for x in attempts] == list(range(len(attempts))),
            "Embedding attempt chain changed",
        )
        return attempts

    def _pending_code(self, count: int, input_bytes: int = 0) -> str:
        if count >= self.policy.max_attempts:
            return "durable_embedding_attempt_limit_unknown"
        usage = self.usage()
        if (
            usage["calls"] >= self.max_calls
            or usage["input_bytes"] + input_bytes > self.max_input_bytes
        ):
            return "durable_embedding_budget_exhausted"
        return "durable_embedding_pending"

    def _failure_code(self, outcome: KnowledgeArtifact | None, count: int) -> str:
        body = artifact_body(outcome) if outcome else {}
        if outcome is None or body["status"] == "unknown" and body["may_have_been_sent"]:
            size = (
                artifact_body(self.store.artifact(outcome.parents[0]))["input_bytes"]
                if outcome
                else 0
            )
            return self._pending_code(count, size)
        return "durable_embedding_" + str(body["error_code"])

    def authorize_retry(self, parent_attempt_id: str, *, reason: str) -> KnowledgeArtifact:
        """Caller explicitly accepts possible prior spending; never restores any quota."""
        return authorize_embedding_retry(self.store, parent_attempt_id, reason=reason)

    async def _cached(self, logical: KnowledgeArtifact, texts: tuple[str, ...]) -> Vectors | None:
        wanted = tuple(digest(text) for text in texts)
        covered: dict[str, tuple[float, ...]] = {}
        sources: set[str] = set()
        for call in self.store.artifacts("durable-embedding-call"):
            body = artifact_body(call)
            if body["identity"] != self.identity or body["dimensions"] != self.dimensions:
                continue
            if not set(wanted).intersection(body["text_digests"]):
                continue
            attempts = tuple(
                x
                for x in self.store.artifacts("durable-embedding-attempt")
                if x.parents == (call.artifact_id,)
            )
            if attempts:
                latest = self._outcome(attempts[-1])
                latest_body = artifact_body(latest) if latest else {}
                if (
                    latest is None
                    or latest_body.get("status") == "unknown"
                    and latest_body.get("may_have_been_sent")
                ):
                    source_scope = artifact_body(self.store.artifact(call.parents[0]))
                    source_policy = from_data(
                        source_scope["policy"],
                        LearningRetryPolicy,
                    )
                    if len(attempts) >= source_policy.max_attempts:
                        raise EmbeddingError("durable_embedding_attempt_limit_unknown")
                    scoped = tuple(
                        x
                        for x in self.store.artifacts("durable-embedding-attempt")
                        if artifact_body(x)["scope_id"] == source_scope["scope_id"]
                    )
                    calls, used_bytes = _held_resources(self.store, scoped)
                    if (
                        calls + 1 > source_scope["limits"]["max_calls"]
                        or used_bytes + body["input_bytes"]
                        > source_scope["limits"]["max_input_bytes"]
                    ):
                        raise EmbeddingError("durable_embedding_budget_exhausted")
                    raise EmbeddingError("durable_embedding_pending")
            for attempt in attempts:
                outcome = self._outcome(attempt)
                if outcome is None:
                    raise EmbeddingError("durable_embedding_pending")
                if artifact_body(outcome)["status"] != "succeeded":
                    continue
                for key, vector in zip(body["text_digests"], self._vectors(outcome), strict=True):
                    if key in wanted:
                        require(
                            key not in covered or covered[key] == vector,
                            "Embedding vector cache conflict",
                        )
                        covered[key] = vector
                        sources.add(outcome.artifact_id)
        if covered and not set(wanted) <= covered.keys():
            missing = tuple(
                dict.fromkeys(
                    text for text, key in zip(texts, wanted, strict=True) if key not in covered
                )
            )
            # This child sends only the missing inputs of an already admitted
            # caller. Its logical busy guard remains independent, but it must
            # not consume a second outer concurrency slot.
            await self._embed(missing, internal=True)
            return await self._cached(logical, texts)
        if set(wanted) <= covered.keys():
            self.store.put(
                make_artifact(
                    "durable-embedding-cache-use",
                    {
                        "logical_id": artifact_body(logical)["logical_id"],
                        "scope_id": str(self.operation_id),
                        "source_outcome_ids": sorted(sources),
                    },
                    (logical.artifact_id,),
                )
            )
            return tuple(covered[key] for key in wanted)
        return None

    def _audit(self, before: int | None) -> dict[str, Any]:
        if isinstance(self.gateway, HashEmbedding):
            return {
                "may_have_been_sent": False,
                "usage": None,
                "transport_attempts": 0,
                "usage_incomplete": False,
                "http_status": None,
                "retry_after": None,
            }
        if isinstance(self.gateway, OpenAICompatibleEmbedding) and before is not None:
            attempts = self.gateway.snapshot()["attempts"]
            if isinstance(attempts, list):
                if len(attempts) == before:
                    return {
                        "may_have_been_sent": False,
                        "usage": None,
                        "transport_attempts": 0,
                        "usage_incomplete": False,
                        "http_status": None,
                        "retry_after": None,
                    }
                value = attempts[before]
                result = {
                    key: value.get(key)
                    for key in (
                        "may_have_been_sent",
                        "usage",
                        "transport_attempts",
                        "usage_incomplete",
                        "http_status",
                        "retry_after",
                    )
                }
                if value.get("provider_error_code") is not None:
                    result["provider_error_code"] = value["provider_error_code"]
                return result
        return {
            "may_have_been_sent": True,
            "usage": None,
            "transport_attempts": None,
            "usage_incomplete": True,
            "http_status": None,
            "retry_after": None,
        }

    async def _call(self, request: KnowledgeArtifact, texts: tuple[str, ...]) -> KnowledgeArtifact:
        before = None
        if isinstance(self.gateway, OpenAICompatibleEmbedding):
            value = self.gateway.snapshot()["attempts"]
            if isinstance(value, list):
                before = len(value)
        started = time.monotonic()
        task = asyncio.current_task()
        cancellations = task.cancelling() if task else 0
        deadline = asyncio.timeout(self.timeout_seconds)
        cancelled = False
        vectors: Vectors | None = None
        error_code: str | None = None
        try:
            async with deadline:
                vectors = validate_vectors(
                    await self.gateway.embed(texts), len(texts), self.dimensions
                )
            if task and task.cancelling() > cancellations:
                raise asyncio.CancelledError
            if deadline.expired() or time.monotonic() - started >= self.timeout_seconds:
                raise TimeoutError
            if self.gateway.identity != self.identity or self.gateway.dimensions != self.dimensions:
                raise EmbeddingError("identity_changed")
        except (Exception, asyncio.CancelledError) as error:
            cancelled = isinstance(error, asyncio.CancelledError) or bool(
                task and task.cancelling() > cancellations
            )
            error_code = (
                "cancelled"
                if cancelled
                else "timeout"
                if deadline.expired() or isinstance(error, TimeoutError)
                else error.code
                if isinstance(error, EmbeddingError)
                else "gateway_error"
            )
            vectors = None
        audit = self._audit(before)
        vector_artifacts = tuple(
            self.store.put(
                make_artifact(
                    "durable-embedding-vector",
                    {"index": n, "vector": list(vector)},
                    (request.artifact_id,),
                )
            )
            for n, vector in enumerate(vectors or ())
        )
        result = self.store.put(
            make_artifact(
                "durable-embedding-outcome",
                {
                    "version": "learning-attempt/v1",
                    "status": "succeeded"
                    if vectors is not None
                    else "unknown"
                    if error_code in {"cancelled", "timeout", "gateway_error"}
                    or audit["may_have_been_sent"]
                    and audit["http_status"] is None
                    else "failed",
                    "error_code": error_code,
                    "vector_ids": [x.artifact_id for x in vector_artifacts],
                    **audit,
                    "elapsed_ms": int((time.monotonic() - started) * 1000),
                },
                (request.artifact_id, *(x.artifact_id for x in vector_artifacts)),
            )
        )
        if cancelled:
            raise asyncio.CancelledError
        return result

    async def embed(self, texts: tuple[str, ...]) -> Vectors:
        return await self._embed(texts, internal=False)

    async def _embed(self, texts: tuple[str, ...], *, internal: bool) -> Vectors:
        size = input_size(texts)
        require(
            self.gateway.identity == self.identity and self.gateway.dimensions == self.dimensions,
            "Embedding identity changed",
        )
        fields = {
            "scope_id": str(self.operation_id),
            "identity": self.identity,
            "dimensions": self.dimensions,
            "text_digests": [digest(x) for x in texts],
            "input_count": len(texts),
            "input_bytes": size,
        }
        logical_id = uuid5(self.operation_id, "embedding/" + digest(fields))
        logical = self.store.put(
            make_artifact(
                "durable-embedding-call",
                {**fields, "logical_id": str(logical_id)},
                (self.scope.artifact_id,),
            )
        )
        key = (self.store.store_id, logical.artifact_id)
        with _LOCK:
            if key in _ACTIVE:
                raise EmbeddingError("durable_embedding_active")
            if not internal:
                require(
                    sum(s == self.store.store_id for s, _ in _ROOT_ACTIVE) < 8,
                    "Embedding concurrency limit",
                )
                _ROOT_ACTIVE.add(key)
            _ACTIVE.add(key)
        try:
            attempts = self._attempts(logical)
            if attempts:
                last = self._outcome(attempts[-1])
                if last is None:
                    raise EmbeddingError(self._pending_code(len(attempts), size))
                if artifact_body(last)["status"] == "succeeded":
                    return self._vectors(last)
            else:
                cached = await self._cached(logical, texts)
                if cached is not None:
                    return cached
            for index in range(len(attempts), self.policy.max_attempts):
                parent = attempts[-1] if attempts else None
                if parent is not None:
                    outcome = self._outcome(parent)
                    if outcome is None:
                        raise EmbeddingError("durable_embedding_pending")
                    body = artifact_body(outcome)
                    decision = self.store.find(
                        "durable-embedding-retry-decision", parent.artifact_id
                    )
                    delay = retry_delay(
                        self.policy,
                        index - 1,
                        http_status=body.get("http_status"),
                        error_code=body.get("error_code"),
                        may_have_been_sent=body["may_have_been_sent"],
                        retry_after=body.get("retry_after"),
                    )
                    if decision is None and delay is None:
                        raise EmbeddingError(self._failure_code(outcome, len(attempts)))
                    if decision is None and delay:
                        await asyncio.sleep(delay)
                with _LOCK:
                    usage = self.usage()
                    if (
                        usage["calls"] + 1 > self.max_calls
                        or usage["input_bytes"] + size > self.max_input_bytes
                        or usage["physical_attempts"]
                        >= max(1, self.max_calls) * self.policy.max_attempts
                    ):
                        raise EmbeddingError("durable_embedding_budget_exhausted")
                    request = self.store.put(
                        make_artifact(
                            "durable-embedding-attempt",
                            {
                                **fields,
                                "logical_id": str(logical_id),
                                "attempt_index": index,
                                "parent_attempt_id": parent.artifact_id if parent else None,
                            },
                            (logical.artifact_id,),
                        )
                    )
                outcome = await self._call(request, texts)
                attempts = (*attempts, request)
                body = artifact_body(outcome)
                if body["status"] == "succeeded":
                    return self._vectors(outcome)
            final = self._outcome(attempts[-1])
            raise EmbeddingError(self._failure_code(final, len(attempts)))
        finally:
            with _LOCK:
                _ACTIVE.discard(key)
                if not internal:
                    _ROOT_ACTIVE.discard(key)


def authorize_embedding_retry(
    store: LearningStore,
    parent_attempt_id: str,
    *,
    reason: str,
    logical_operation_id: UUID | None = None,
) -> KnowledgeArtifact:
    """Record explicit continuation against the original stored scope and its remaining quota."""
    require(
        type(reason) is str and 0 < len(reason.strip()) and len(reason.encode()) <= 2048,
        "Embedding retry decision reason required",
    )
    with _LOCK:
        parent = store.artifact(parent_attempt_id)
        require(parent.kind == "durable-embedding-attempt", "Expected embedding attempt")
        parent_body = artifact_body(parent)
        require(
            logical_operation_id is None or parent_body["logical_id"] == str(logical_operation_id),
            "Embedding logical operation changed",
        )
        logical = store.artifact(parent.parents[0])
        scope = store.artifact(logical.parents[0])
        scope_body = artifact_body(scope)
        scope_id = UUID(scope_body["scope_id"])
        require(store.binding(uuid5(scope_id, VERSION)) == scope, "Unbound embedding scope")
        decision = make_artifact(
            "durable-embedding-retry-decision",
            {
                "scope_id": str(scope_id),
                "logical_id": artifact_body(logical)["logical_id"],
                "parent_attempt_id": parent_attempt_id,
                "reason": reason,
                "next_attempt_index": parent_body["attempt_index"] + 1,
                "accepts_unknown_cost": True,
            },
            (parent_attempt_id,),
        )
        existing = store.find("durable-embedding-retry-decision", parent_attempt_id)
        require(existing is None or existing == decision, "Embedding retry decision changed")
        if existing is not None:
            return existing
        requests = tuple(
            x
            for x in store.artifacts("durable-embedding-attempt")
            if artifact_body(x)["scope_id"] == str(scope_id)
        )
        attempts = tuple(x for x in requests if x.parents == (logical.artifact_id,))
        require(attempts[-1] == parent, "Stale embedding retry parent")
        require((store.store_id, logical.artifact_id) not in _ACTIVE, "Embedding call still active")
        policy = from_data(scope_body["policy"], LearningRetryPolicy)
        require(len(attempts) < policy.max_attempts, "Embedding retry attempt limit")
        outcome = store.find("durable-embedding-outcome", parent_attempt_id)
        vectors = [
            x
            for x in store.artifacts("durable-embedding-vector")
            if x.parents == (parent_attempt_id,)
        ]
        require(
            outcome is not None or len(vectors) < parent_body["input_count"],
            "Successful embedding cannot be retried",
        )
        require(
            outcome is None
            or artifact_body(outcome)["status"] == "unknown"
            and artifact_body(outcome)["may_have_been_sent"],
            "Only unknown embedding attempts accept explicit continuation",
        )
        calls, used_bytes = _held_resources(store, requests)
        require(
            calls + 1 <= scope_body["limits"]["max_calls"]
            and used_bytes + parent_body["input_bytes"] <= scope_body["limits"]["max_input_bytes"],
            "Embedding retry exceeds remaining scope budget",
        )
        if outcome is None:
            store.put(
                make_artifact(
                    "durable-embedding-outcome",
                    {
                        "version": "learning-attempt/v1",
                        "status": "unknown",
                        "error_code": "interrupted",
                        "vector_ids": [],
                        "may_have_been_sent": True,
                        "usage": None,
                        "transport_attempts": None,
                        "usage_incomplete": True,
                        "http_status": None,
                        "retry_after": None,
                        "elapsed_ms": None,
                    },
                    (parent_attempt_id,),
                )
            )
        return store.put(decision)
