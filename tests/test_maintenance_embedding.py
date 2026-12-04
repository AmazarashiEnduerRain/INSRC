"""Embedding quota ownership, conservative interruption and vector cache recovery."""

import asyncio
import json
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest

from insrc.domain.codec import strict_json
from insrc.durable.storage_support import StoreError
from insrc.learning.contracts import KnowledgeArtifact, make_artifact
from insrc.learning.embeddings import (
    EmbeddingConfig,
    EmbeddingError,
    OpenAICompatibleEmbedding,
    Vectors,
)
from insrc.learning.maintenance_budget import MaintenanceEmbedding, resolve_embedding_interrupted
from insrc.learning.retrieval import Index
from insrc.learning.store import LearningStore
from tests.test_learning_retrieval import FixtureVectors, fixture


def budget(
    store: LearningStore,
    job_id: UUID,
    gateway: Any,
    *,
    max_calls: int = 4,
) -> MaintenanceEmbedding:
    manifest = store.put(make_artifact("maintenance-input", {"job_id": str(job_id)}))
    return MaintenanceEmbedding(
        store,
        manifest,
        job_id,
        gateway,
        max_calls=max_calls,
        max_input_bytes=4096,
        timeout_seconds=2,
    )


def config(**options: Any) -> EmbeddingConfig:
    return EmbeddingConfig(
        base_url="http://127.0.0.1:8123/v1",
        model="fixture",
        model_version="v1",
        dimensions=2,
        api_key_env=None,
        allow_loopback_http=True,
        **options,
    )


def reply(request: httpx.Request, tokens: int = 11) -> httpx.Response:
    texts = json.loads(request.content)["input"]
    return httpx.Response(
        200,
        json={
            "data": [
                {"index": index, "embedding": [1.0, float(index + 1)]}
                for index in range(len(texts))
            ],
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        },
    )


def test_success_replay_and_new_job_index_cache_do_not_spend_twice(tmp_path: Path) -> None:
    snapshot, revisions = fixture(("first", "second"))
    gateway, job_id = FixtureVectors(), uuid4()
    with LearningStore(tmp_path, snapshot.store_id) as store:
        wrapper = budget(store, job_id, gateway, max_calls=1)
        first = asyncio.run(Index.build(snapshot, revisions, wrapper, store))
        assert wrapper.usage()["calls"] == 1
        assert asyncio.run(wrapper.embed(("first", "second"))) == ((1.0, 0.0), (1.0, 0.0))
        assert len(gateway.calls) == 1
    with LearningStore(tmp_path) as store:
        new_job = budget(store, uuid4(), gateway, max_calls=1)
        second = asyncio.run(Index.build(snapshot, revisions, new_job, store))
        assert second.entries == first.entries and second.cache_hits == 2
        assert new_job.usage()["calls"] == 0 and len(gateway.calls) == 1
        assert budget(store, job_id, gateway, max_calls=1).usage()["calls"] == 1


def test_pending_reopen_requires_explicit_resolution_and_only_new_job_can_retry(
    tmp_path: Path,
) -> None:
    class Crash(BaseException):
        pass

    class Interrupted(FixtureVectors):
        async def embed(self, texts: tuple[str, ...]) -> Vectors:
            self.calls.append(texts)
            raise Crash()

    gateway, old_id, new_id = Interrupted(), uuid4(), uuid4()
    with LearningStore(tmp_path, uuid4()) as store:
        old = budget(store, old_id, gateway, max_calls=1)
        with pytest.raises(Crash):
            asyncio.run(old.embed(("first", "second")))
        request_id = old.requests()[0].artifact_id
        assert old.usage()["calls"] == 1 and old.usage()["pending_request_ids"] == [request_id]
    replacement = FixtureVectors()
    with LearningStore(tmp_path) as store:
        old = budget(store, old_id, replacement, max_calls=1)
        new = budget(store, new_id, replacement, max_calls=1)
        for wrapper, texts in ((old, ("first", "second")), (new, ("second",))):
            with pytest.raises(EmbeddingError, match="maintenance_embedding_pending"):
                asyncio.run(wrapper.embed(texts))
        assert replacement.calls == []
        resolved = resolve_embedding_interrupted(
            store, request_id, reason="Prior worker was terminated"
        )
        assert strict_json(resolved.body_json)["status"] == "unknown"
        assert (
            resolve_embedding_interrupted(
                store, request_id, reason="Repeated explicit acknowledgement"
            )
            == resolved
        )
        with pytest.raises(EmbeddingError, match="maintenance_embedding_interrupted"):
            asyncio.run(old.embed(("first", "second")))
        assert asyncio.run(new.embed(("first", "second"))) == ((1.0, 0.0), (1.0, 0.0))
        assert old.usage()["calls"] == new.usage()["calls"] == 1
        assert old.usage()["unknown_usage_attempts"] == 1
        assert old.usage()["pending_request_ids"] == []
        assert len(replacement.calls) == 1
        with pytest.raises(EmbeddingError, match="maintenance_embedding_interrupted"):
            asyncio.run(old.embed(("first", "second")))


def test_active_request_cannot_be_explicitly_resolved(tmp_path: Path) -> None:
    async def scenario(store: LearningStore) -> None:
        entered, release = asyncio.Event(), asyncio.Event()

        class Holding(FixtureVectors):
            async def embed(self, texts: tuple[str, ...]) -> Vectors:
                entered.set()
                await release.wait()
                return await super().embed(texts)

        wrapper = budget(store, uuid4(), Holding())
        task = asyncio.create_task(wrapper.embed(("first",)))
        await entered.wait()
        with pytest.raises(StoreError, match="embedding_still_active"):
            resolve_embedding_interrupted(
                store, wrapper.requests()[0].artifact_id, reason="Not actually stopped"
            )
        release.set()
        assert await task == ((1.0, 0.0),)

    with LearningStore(tmp_path, uuid4()) as store:
        asyncio.run(scenario(store))


def test_known_not_sent_does_not_charge_but_does_not_auto_retry_same_content(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key_name = "INSRC_MAINTENANCE_EMBED_TEST_KEY"
    monkeypatch.delenv(key_name, raising=False)
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return reply(request)

    gateway = OpenAICompatibleEmbedding(
        EmbeddingConfig(
            base_url="http://127.0.0.1:8123/v1",
            model="fixture",
            model_version="v1",
            dimensions=2,
            api_key_env=key_name,
            allow_loopback_http=True,
        ),
        transport=httpx.MockTransport(handler),
    )
    with LearningStore(tmp_path, uuid4()) as store:
        wrapper = budget(store, uuid4(), gateway, max_calls=1)
        with pytest.raises(EmbeddingError, match="credential_unavailable"):
            asyncio.run(wrapper.embed(("first",)))
        assert wrapper.usage()["not_sent_attempts"] == 1
        assert wrapper.usage()["calls"] == wrapper.usage()["input_bytes"] == 0
        monkeypatch.setenv(key_name, "fixture-test-key")
        with pytest.raises(EmbeddingError, match="credential_unavailable"):
            asyncio.run(wrapper.embed(("first",)))
        assert calls == []
        assert asyncio.run(wrapper.embed(("second",))) == ((1.0, 1.0),)
        assert len(calls) == 1
        assert wrapper.usage()["physical_attempts"] == 2
        assert wrapper.usage()["calls"] == 1 and wrapper.usage()["known_input_tokens"] == 11


def test_unknown_http_failure_keeps_call_and_input_reservation(tmp_path: Path) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("offline failure fixture", request=request)

    gateway = OpenAICompatibleEmbedding(config(), transport=httpx.MockTransport(handler))
    with LearningStore(tmp_path, uuid4()) as store:
        wrapper = budget(store, uuid4(), gateway, max_calls=1)
        with pytest.raises(EmbeddingError, match="timeout"):
            asyncio.run(wrapper.embed(("first",)))
        assert wrapper.usage()["calls"] == 1 and wrapper.usage()["input_bytes"] == 5
        assert wrapper.usage()["unknown_usage_attempts"] == 1
        with pytest.raises(EmbeddingError, match="timeout"):
            asyncio.run(wrapper.embed(("first",)))
        with pytest.raises(EmbeddingError, match="budget_exhausted"):
            asyncio.run(wrapper.embed(("second",)))
        assert calls == 1


def test_shared_gateway_inflight_rejection_never_borrows_another_stores_usage(
    tmp_path: Path,
) -> None:
    async def scenario(first_store: LearningStore, second_store: LearningStore) -> None:
        entered, release = asyncio.Event(), asyncio.Event()
        calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            number = calls
            if number == 1:
                entered.set()
                await release.wait()
            return reply(request, tokens=number * 13)

        gateway = OpenAICompatibleEmbedding(config(), transport=httpx.MockTransport(handler))
        first = budget(first_store, uuid4(), gateway)
        second = budget(second_store, uuid4(), gateway)
        active = asyncio.create_task(first.embed(("first",)))
        await entered.wait()
        with pytest.raises(EmbeddingError, match="inflight"):
            await second.embed(("rejected",))
        assert second.usage()["calls"] == second.usage()["known_input_tokens"] == 0
        assert second.usage()["not_sent_attempts"] == 1
        release.set()
        await active
        await second.embed(("second",))
        assert first.usage()["known_input_tokens"] == 13
        assert second.usage()["known_input_tokens"] == 26
        assert first.usage()["calls"] == second.usage()["calls"] == 1
        assert first.usage()["input_bytes"] == 5 and second.usage()["input_bytes"] == 6

    with (
        LearningStore(tmp_path / "first", uuid4()) as first,
        LearningStore(tmp_path / "second", uuid4()) as second,
    ):
        asyncio.run(scenario(first, second))


@pytest.mark.parametrize("persisted_vectors", [1, 2])
def test_partial_vector_commits_never_resend_and_full_vector_set_recovers_locally(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    persisted_vectors: int,
) -> None:
    class Crash(BaseException):
        pass

    gateway, job_id = FixtureVectors(), uuid4()
    with LearningStore(tmp_path, uuid4()) as store:
        wrapper = budget(store, job_id, gateway)
        put = store.put
        count = 0

        def fail_after_vectors(artifact: KnowledgeArtifact) -> KnowledgeArtifact:
            nonlocal count
            result = put(artifact)
            if artifact.kind == "maintenance-embedding-vector":
                count += 1
                if count == persisted_vectors:
                    raise Crash()
            return result

        with monkeypatch.context() as patch:
            patch.setattr(store, "put", fail_after_vectors)
            with pytest.raises(Crash):
                asyncio.run(wrapper.embed(("first", "second")))
    with LearningStore(tmp_path) as store:
        wrapper = budget(store, job_id, gateway)
        if persisted_vectors == 2:
            assert asyncio.run(wrapper.embed(("first", "second"))) == ((1.0, 0.0), (1.0, 0.0))
            assert wrapper.usage()["pending_request_ids"] == []
        else:
            for texts in (("first", "second"), ("second",)):
                with pytest.raises(EmbeddingError, match="pending"):
                    asyncio.run(wrapper.embed(texts))
            assert len(wrapper.usage()["pending_request_ids"]) == 1
        assert len(gateway.calls) == 1 and wrapper.usage()["calls"] == 1


def test_index_partial_cache_commit_reuses_already_persisted_success_vectors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Crash(BaseException):
        pass

    snapshot, revisions = fixture(("first", "second", "third"))
    gateway, job_id = FixtureVectors(), uuid4()
    with LearningStore(tmp_path, snapshot.store_id) as store:
        wrapper = budget(store, job_id, gateway, max_calls=1)
        put = store.put

        def stop_during_index_cache(artifact: KnowledgeArtifact) -> KnowledgeArtifact:
            result = put(artifact)
            if artifact.kind == "embedding":
                raise Crash()
            return result

        with monkeypatch.context() as patch:
            patch.setattr(store, "put", stop_during_index_cache)
            with pytest.raises(Crash):
                asyncio.run(Index.build(snapshot, revisions, wrapper, store))
        assert len(store.artifacts("maintenance-embedding-result")) == 1
        assert len(store.artifacts("embedding")) == 1
    with LearningStore(tmp_path) as store:
        wrapper = budget(store, job_id, gateway, max_calls=1)
        rebuilt = asyncio.run(Index.build(snapshot, revisions, wrapper, store))
        assert len(rebuilt.entries) == 3
        assert len(gateway.calls) == 1
        assert wrapper.usage()["calls"] == 1


def test_large_embedding_result_is_split_below_artifact_envelope(tmp_path: Path) -> None:
    class Large(FixtureVectors):
        dimensions = 4096

        async def embed(self, texts: tuple[str, ...]) -> Vectors:
            self.calls.append(texts)
            vector = (1.2345678901234567,) * self.dimensions
            return tuple(vector for _ in texts)

    gateway = Large()
    with LearningStore(tmp_path, uuid4()) as store:
        wrapper = budget(store, uuid4(), gateway, max_calls=1)
        texts = tuple("text " + str(index) for index in range(16))
        result = asyncio.run(wrapper.embed(texts))
        assert len(result) == 16 and len(result[0]) == 4096
        assert len(store.artifacts("maintenance-embedding-vector")) == 16
        assert (
            len(store.artifacts("maintenance-embedding-result")[0].body_json.encode()) < 1024 * 1024
        )
        assert asyncio.run(wrapper.embed(texts)) == result and len(gateway.calls) == 1


def test_exact_success_replay_preserves_each_index_for_repeated_text(tmp_path: Path) -> None:
    gateway = OpenAICompatibleEmbedding(config(), transport=httpx.MockTransport(reply))
    with LearningStore(tmp_path, uuid4()) as store:
        wrapper = budget(store, uuid4(), gateway, max_calls=1)
        first = asyncio.run(wrapper.embed(("same", "same")))
        assert first == ((1.0, 1.0), (1.0, 2.0))
        assert asyncio.run(wrapper.embed(("same", "same"))) == first
        assert wrapper.usage()["calls"] == 1
        other_job = budget(store, uuid4(), gateway, max_calls=1)
        with pytest.raises(EmbeddingError, match="maintenance_embedding_cache_conflict"):
            asyncio.run(other_job.embed(("same",)))
        assert other_job.usage()["calls"] == 0 and gateway.snapshot()["calls"] == 1


def test_rebatched_success_only_requests_missing_text_and_preserves_order(tmp_path: Path) -> None:
    gateway = FixtureVectors({"aa": (1.0, 0.0), "bb": (0.0, 1.0), "ccc": (1.0, 1.0)})
    with LearningStore(tmp_path, uuid4()) as store:
        wrapper = budget(store, uuid4(), gateway, max_calls=2)
        assert asyncio.run(wrapper.embed(("aa", "bb"))) == ((1.0, 0.0), (0.0, 1.0))
        assert asyncio.run(wrapper.embed(("bb", "ccc", "aa"))) == (
            (0.0, 1.0),
            (1.0, 1.0),
            (1.0, 0.0),
        )
        assert gateway.calls == [("aa", "bb"), ("ccc",)]
        assert wrapper.usage()["calls"] == 2 and wrapper.usage()["input_bytes"] == 7
