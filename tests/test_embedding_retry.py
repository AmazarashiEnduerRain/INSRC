"""Durable embedding attempts, scope quotas, explicit unknown recovery and cache integrity."""

import asyncio
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest

from insrc.domain.codec import ContractError
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.embedding_retry import (
    DurableEmbedding,
    authorize_embedding_retry,
    durable_embedding_identity,
)
from insrc.learning.embeddings import EmbeddingConfig, EmbeddingError, OpenAICompatibleEmbedding
from insrc.learning.maintenance_budget import MaintenanceEmbedding
from insrc.learning.retrieval import Index, Retriever
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.store import LearningStore
from tests.test_learning_retrieval import fixture

POLICY = LearningRetryPolicy(initial_delay_seconds=0, max_delay_seconds=0)


def gateway(handler: Any, **options: Any) -> OpenAICompatibleEmbedding:
    return OpenAICompatibleEmbedding(
        EmbeddingConfig(
            base_url="http://127.0.0.1:8123/v1",
            model="fixture",
            model_version="v1",
            dimensions=2,
            api_key_env=None,
            allow_loopback_http=True,
            **options,
        ),
        transport=httpx.MockTransport(handler),
    )


def reply(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "data": [
                {"index": n, "embedding": [1.0, 2.0]}
                for n, _ in enumerate(json.loads(request.content)["input"])
            ],
            "usage": {"prompt_tokens": 11, "total_tokens": 11},
        },
    )


def wrapper(store: LearningStore, native: Any, **options: Any) -> DurableEmbedding:
    settings: dict[str, Any] = dict(
        policy=POLICY, max_calls=6, max_input_bytes=4096, timeout_seconds=2.0
    )
    settings.update(options)
    return DurableEmbedding(store, uuid4(), native, **settings)


@pytest.mark.parametrize("status,retried", [(429, True), (503, True), (401, False), (400, False)])
def test_http_classification_and_each_attempt_consumes_same_scope(
    tmp_path: Path, status: int, retried: bool
) -> None:
    calls = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(status, json={}) if len(calls) == 1 else reply(request)

    with LearningStore(tmp_path, uuid4()) as store:
        embedding = wrapper(store, gateway(handle))
        if retried:
            assert asyncio.run(embedding.embed(("text",))) == ((1.0, 2.0),)
            assert embedding.usage()["known_input_tokens"] == 11
        else:
            with pytest.raises(EmbeddingError, match="http_error"):
                asyncio.run(embedding.embed(("text",)))
        assert len(calls) == (2 if retried else 1)
        assert embedding.usage()["physical_attempts"] == embedding.usage()["calls"] == len(calls)
        assert embedding.usage()["known_http_attempts"] == len(calls)
        assert embedding.usage()["input_bytes"] == 4 * len(calls)
        before = len(calls)
        try:
            asyncio.run(embedding.embed(("text",)))
        except EmbeddingError:
            pass
        assert len(calls) == before


def test_unsent_connection_failure_retries_without_duplicating_billed_reservation(
    tmp_path: Path,
) -> None:
    calls = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ConnectError("offline fixture", request=request)
        return reply(request)

    with LearningStore(tmp_path, uuid4()) as store:
        embedding = wrapper(store, gateway(handle), max_calls=1)
        asyncio.run(embedding.embed(("text",)))
        assert len(calls) == 2 and embedding.usage()["calls"] == 1
        assert embedding.usage()["not_sent_attempts"] == 1
        assert embedding.usage()["physical_attempts"] == 2


def test_max_attempts_and_scope_quota_bound_repeated_transient_errors(tmp_path: Path) -> None:
    calls = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(503, json={})

    with LearningStore(tmp_path, uuid4()) as store:
        embedding = wrapper(store, gateway(handle), max_calls=2)
        with pytest.raises(EmbeddingError, match="budget_exhausted"):
            asyncio.run(embedding.embed(("text",)))
        assert len(calls) == 2 and embedding.usage()["calls"] == 2
        with pytest.raises(ContractError, match="unknown embedding"):
            embedding.authorize_retry(embedding.requests()[-1].artifact_id, reason="Accept retry")


def test_unknown_read_timeout_requires_explicit_same_scope_continuation(tmp_path: Path) -> None:
    calls = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ReadTimeout("offline fixture", request=request)
        return reply(request)

    native = gateway(handle)
    with LearningStore(tmp_path, uuid4()) as store:
        embedding = wrapper(store, native)
        for _ in range(2):
            with pytest.raises(EmbeddingError, match="pending"):
                asyncio.run(embedding.embed(("text",)))
        assert len(calls) == 1
        foreign = wrapper(store, gateway(handle))
        with pytest.raises(EmbeddingError, match="pending"):
            asyncio.run(foreign.embed(("text",)))
        parent = embedding.requests()[0]
        decision = authorize_embedding_retry(
            store, parent.artifact_id, reason="Prior call stopped; accept unknown spend"
        )
        assert artifact_body(decision)["accepts_unknown_cost"] is True
        assert asyncio.run(embedding.embed(("text",))) == ((1.0, 2.0),)
        assert len(calls) == 2 and embedding.usage()["calls"] == 2
        assert embedding.usage()["unknown_usage_attempts"] == 1
        assert (
            authorize_embedding_retry(
                store, parent.artifact_id, reason="Prior call stopped; accept unknown spend"
            )
            == decision
        )
        with pytest.raises(ContractError, match="decision changed"):
            authorize_embedding_retry(store, parent.artifact_id, reason="Different decision")
        # Reuse after successful continuation is safe and has no foreign-scope spending.
        assert asyncio.run(foreign.embed(("text",))) == ((1.0, 2.0),)
        assert foreign.usage()["calls"] == 0


class Crash(BaseException):
    pass


@pytest.mark.parametrize("point", ["request", "partial-vector", "complete-vectors", "outcome"])
def test_crash_boundaries_preserve_known_vectors_and_do_not_resend_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    point: str,
) -> None:
    calls = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return reply(request)

    scope_id = uuid4()
    with LearningStore(tmp_path, uuid4()) as store:
        embedding = DurableEmbedding(
            store,
            scope_id,
            gateway(handle),
            policy=POLICY,
            max_calls=3,
            max_input_bytes=4096,
            timeout_seconds=2,
        )
        original = store.put

        def put(item: KnowledgeArtifact) -> KnowledgeArtifact:
            if point == "complete-vectors" and item.kind == "durable-embedding-outcome":
                raise Crash()
            if (
                point == "partial-vector"
                and item.kind == "durable-embedding-vector"
                and artifact_body(item)["index"] == 1
            ):
                raise Crash()
            saved = original(item)
            if point == "request" and item.kind == "durable-embedding-attempt":
                raise Crash()
            if point == "outcome" and item.kind == "durable-embedding-outcome":
                raise Crash()
            return saved

        monkeypatch.setattr(store, "put", put)
        with pytest.raises(Crash):
            asyncio.run(embedding.embed(("first", "second")))
    with LearningStore(tmp_path) as reopened:
        embedding = DurableEmbedding(
            reopened,
            scope_id,
            gateway(handle),
            policy=POLICY,
            max_calls=3,
            max_input_bytes=4096,
            timeout_seconds=2,
        )
        before = len(calls)
        if point in {"complete-vectors", "outcome"}:
            assert asyncio.run(embedding.embed(("first", "second"))) == ((1.0, 2.0), (1.0, 2.0))
        else:
            with pytest.raises(EmbeddingError, match="pending"):
                asyncio.run(embedding.embed(("first", "second")))
            with pytest.raises(EmbeddingError, match="pending"):
                asyncio.run(wrapper(reopened, gateway(handle)).embed(("second",)))
        assert len(calls) == before


def test_successful_partial_cache_rebatches_only_missing_inputs(tmp_path: Path) -> None:
    sent = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["input"])
        return reply(request)

    with LearningStore(tmp_path, uuid4()) as store:
        embedding = wrapper(store, gateway(handle))
        asyncio.run(embedding.embed(("first", "second")))
        assert asyncio.run(embedding.embed(("second", "third"))) == ((1.0, 2.0), (1.0, 2.0))
        assert sent == [["first", "second"], ["third"]]
        assert len(store.artifacts("durable-embedding-cache-use")) == 1


def test_cancelled_late_response_keeps_usage_but_never_returns_vectors(tmp_path: Path) -> None:
    async def scenario(store: LearningStore) -> None:
        entered = asyncio.Event()

        async def handle(request: httpx.Request) -> httpx.Response:
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return reply(request)
            raise AssertionError("Unreleased fixture")

        embedding = wrapper(store, gateway(handle))
        task = asyncio.create_task(embedding.embed(("text",)))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        outcome = artifact_body(store.artifacts("durable-embedding-outcome")[0])
        assert outcome["status"] == "unknown" and outcome["error_code"] == "cancelled"
        assert outcome["usage"]["input_tokens"] == 11 and outcome["transport_attempts"] == 1
        assert not store.artifacts("durable-embedding-vector")

    with LearningStore(tmp_path, uuid4()) as store:
        asyncio.run(scenario(store))


def test_policy_identity_is_pure_and_drift_refused(tmp_path: Path) -> None:
    native = gateway(reply)
    expected = durable_embedding_identity(
        native, policy=POLICY, max_calls=4, max_input_bytes=4096, timeout_seconds=2
    )
    with LearningStore(tmp_path, uuid4()) as store:
        scope_id = uuid4()
        first = DurableEmbedding(
            store,
            scope_id,
            native,
            policy=POLICY,
            max_calls=4,
            max_input_bytes=4096,
            timeout_seconds=2,
        )
        assert first.recovery_identity == expected and first.identity == native.identity
        with pytest.raises(ContractError, match="policy changed"):
            DurableEmbedding(
                store,
                scope_id,
                native,
                policy=POLICY,
                max_calls=5,
                max_input_bytes=4096,
                timeout_seconds=2,
            )


def test_index_and_maintenance_expose_durable_audit_without_legacy_double_reservations(
    tmp_path: Path,
) -> None:
    snapshot, revisions = fixture(("first", "second"))
    with LearningStore(tmp_path, snapshot.store_id) as store:
        manifest = store.put(make_artifact("maintenance-input", {"fixture": True}))
        embedding = MaintenanceEmbedding(
            store,
            manifest,
            uuid4(),
            gateway(reply),
            max_calls=4,
            max_input_bytes=4096,
            timeout_seconds=2,
            retry_policy=POLICY,
        )
        index = asyncio.run(Index.build(snapshot, revisions, embedding, store))
        result = asyncio.run(Retriever(index).search(("query",)))
        assert (
            json.loads(result.gateway_observation_json)["gateway_audit"]["protocol"]
            == "durable-embedding/v1"
        )
        assert not store.artifacts("maintenance-embedding-request")
        observation = artifact_body(store.artifacts("embedding-observation")[0])
        assert observation["gateway_audit"]["protocol"] == "durable-embedding/v1"
        assert embedding.usage()["physical_attempts"] == 2


def test_native_legacy_audit_keeps_original_fields(tmp_path: Path) -> None:
    native = gateway(reply)
    asyncio.run(native.embed(("text",)))
    snapshot = native.snapshot()
    attempts = snapshot["attempts"]
    assert isinstance(attempts, list)
    assert not {"transport_attempts", "usage_incomplete", "retry_after"}.intersection(attempts[0])


def test_unknown_without_remaining_quota_or_attempts_is_terminally_bounded(tmp_path: Path) -> None:
    def failed(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("offline fixture", request=request)

    with LearningStore(tmp_path, uuid4()) as store:
        embedding = wrapper(store, gateway(failed), max_calls=1)
        with pytest.raises(EmbeddingError, match="budget_exhausted"):
            asyncio.run(embedding.embed(("quota-limited",)))
        with pytest.raises(ContractError, match="remaining scope budget"):
            embedding.authorize_retry(embedding.requests()[0].artifact_id, reason="Accept unknown")
        second = wrapper(store, gateway(failed), policy=LearningRetryPolicy(max_attempts=1))
        with pytest.raises(EmbeddingError, match="attempt_limit_unknown"):
            asyncio.run(second.embed(("attempt-limited",)))
        assert second.usage()["physical_attempts"] == 1


def test_authorization_checks_logical_identity_and_active_state_before_writing(
    tmp_path: Path,
) -> None:
    async def scenario(store: LearningStore) -> None:
        entered, release = asyncio.Event(), asyncio.Event()

        async def handle(request: httpx.Request) -> httpx.Response:
            entered.set()
            await release.wait()
            raise httpx.ReadTimeout("offline fixture", request=request)

        embedding = wrapper(store, gateway(handle))
        task = asyncio.create_task(embedding.embed(("text",)))
        await entered.wait()
        parent = embedding.requests()[0]
        with pytest.raises(ContractError, match="still active"):
            authorize_embedding_retry(store, parent.artifact_id, reason="Not stopped")
        release.set()
        with pytest.raises(EmbeddingError, match="pending"):
            await task
        before = store.artifacts()
        with pytest.raises(ContractError, match="logical operation changed"):
            authorize_embedding_retry(
                store, parent.artifact_id, reason="Foreign operation", logical_operation_id=uuid4()
            )
        assert store.artifacts() == before

    with LearningStore(tmp_path, uuid4()) as store:
        asyncio.run(scenario(store))


def test_parallel_calls_share_inflight_reservation(tmp_path: Path) -> None:
    async def scenario(store: LearningStore) -> None:
        entered, release = asyncio.Event(), asyncio.Event()

        async def handle(request: httpx.Request) -> httpx.Response:
            entered.set()
            await release.wait()
            return reply(request)

        embedding = wrapper(store, gateway(handle), max_calls=1)
        first = asyncio.create_task(embedding.embed(("first",)))
        await entered.wait()
        with pytest.raises(EmbeddingError, match="budget_exhausted"):
            await embedding.embed(("second",))
        assert len(embedding.requests()) == 1
        release.set()
        await first

    with LearningStore(tmp_path, uuid4()) as store:
        asyncio.run(scenario(store))


def test_retry_after_is_not_shortened_and_authorization_cannot_retry_known_response(
    tmp_path: Path,
) -> None:
    calls = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(429, headers={"Retry-After": "60"}, json={})

    with LearningStore(tmp_path, uuid4()) as store:
        embedding = wrapper(store, gateway(handle))
        with pytest.raises(EmbeddingError, match="http_error"):
            asyncio.run(embedding.embed(("text",)))
        assert len(calls) == 1
        with pytest.raises(ContractError, match="unknown embedding"):
            embedding.authorize_retry(
                embedding.requests()[0].artifact_id, reason="Not an unknown call"
            )


def test_eight_partial_cache_callers_do_not_double_count_admission(tmp_path: Path) -> None:
    async def scenario(store: LearningStore) -> None:
        started, release = asyncio.Event(), asyncio.Event()
        sent: list[list[str]] = []

        async def handle(request: httpx.Request) -> httpx.Response:
            sent.append(json.loads(request.content)["input"])
            if len(sent) == 8:
                started.set()
            await release.wait()
            return reply(request)

        warmup = wrapper(store, gateway(reply))
        await warmup.embed(("cached",))
        callers = [wrapper(store, gateway(handle), max_calls=1) for _ in range(8)]
        tasks = [
            asyncio.create_task(item.embed(("cached", f"unique-{index}")))
            for index, item in enumerate(callers)
        ]
        try:
            await asyncio.wait_for(started.wait(), 5)
            # The internal missing-only calls do not double the external capacity.
            assert sent == [[f"unique-{index}"] for index in range(8)]
            with pytest.raises(ContractError, match="concurrency limit"):
                await wrapper(store, gateway(handle)).embed(("ninth",))
            release.set()
            assert await asyncio.gather(*tasks) == [((1.0, 2.0), (1.0, 2.0))] * 8
        finally:
            release.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        for index, item in enumerate(callers):
            assert item.usage()["physical_attempts"] == item.usage()["calls"] == 1
            assert item.usage()["input_bytes"] == len(f"unique-{index}".encode())
            assert item.usage()["known_input_tokens"] == 11
        # Every external and internal guard was released.
        assert await wrapper(store, gateway(reply)).embed(("after",)) == ((1.0, 2.0),)

    with LearningStore(tmp_path, uuid4()) as store:
        asyncio.run(scenario(store))
