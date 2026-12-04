"""Canonical snapshot membership, projection cache and bounded deterministic ranking."""

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4, uuid5

import pytest

from insrc.domain.codec import ContractError, strict_json
from insrc.knowledge.contracts import (
    ExperienceRevision,
    KnowledgeSnapshot,
    Producer,
    SnapshotEntry,
    revision_digest,
    snapshot_digest,
)
from insrc.learning.contracts import KnowledgeArtifact, make_artifact
from insrc.learning.embeddings import EmbeddingError, HashEmbedding, Vectors
from insrc.learning.retrieval import Index, Retriever, project
from insrc.learning.store import LearningStore


def fixture(
    texts: tuple[str, ...], store_id: UUID | None = None
) -> tuple[KnowledgeSnapshot, tuple[ExperienceRevision, ...]]:
    store_id = store_id or uuid4()
    revisions = tuple(
        ExperienceRevision(
            experience_id=uuid5(store_id, f"experience/{i}"),
            revision_id=uuid5(store_id, f"revision/{i}"),
            parent_revision_ids=(),
            source_event_refs=(),
            import_sources=(),
            producer=Producer(kind="fixture", version="v1"),
            text=text,
            created_at=datetime(2026, 10, 25, tzinfo=UTC),
        )
        for i, text in enumerate(texts)
    )
    entries = tuple(
        SnapshotEntry(
            experience_id=r.experience_id,
            revision_id=r.revision_id,
            transition_id=uuid5(r.revision_id, "published"),
            revision_sha256=revision_digest(r),
        )
        for r in revisions
    )
    return KnowledgeSnapshot(
        store_id=store_id, snapshot_id=snapshot_digest(store_id, entries), entries=entries
    ), revisions


class FixtureVectors:
    identity = "controlled-vectors/v1"
    dimensions = 2

    def __init__(
        self, values: dict[str, tuple[float, float]] | None = None, fail_call: int | None = None
    ) -> None:
        self.values = values or {}
        self.calls: list[tuple[str, ...]] = []
        self.fail_call = fail_call

    async def embed(self, texts: tuple[str, ...]) -> Vectors:
        self.calls.append(texts)
        await asyncio.sleep(0)
        if len(self.calls) == self.fail_call:
            raise EmbeddingError("timeout")
        return tuple(self.values.get(text, (1.0, 0.0)) for text in texts)


def test_index_batches_cache_and_reopen_preserve_exact_vectors(tmp_path: Path) -> None:
    snapshot, revisions = fixture(tuple(f"text {i}" for i in range(17)))
    gateway = FixtureVectors()
    with LearningStore(tmp_path / "cache", snapshot.store_id) as cache:
        built = asyncio.run(Index.build(snapshot, tuple(reversed(revisions)), gateway, cache))
        assert [len(batch) for batch in gateway.calls] == [16, 1]
        assert built.embedding_calls == 2 and built.cache_hits == 0
        assert tuple(entry.revision_id for entry in built.entries) == tuple(
            r.revision_id for r in revisions
        )
        again = asyncio.run(Index.build(snapshot, revisions, gateway, cache))
        assert again.entries == built.entries
        assert again.cache_hits == 17 and again.embedding_calls == 0
    with LearningStore(tmp_path / "cache") as reopened:
        other = FixtureVectors()
        rebuilt = asyncio.run(Index.build(snapshot, revisions, other, reopened))
        assert other.calls == []
        assert rebuilt.entries == built.entries


def test_same_store_concurrent_builds_share_cache_without_duplicate_calls(tmp_path: Path) -> None:
    snapshot, revisions = fixture(("one", "two"))
    with LearningStore(tmp_path / "cache", snapshot.store_id) as cache:
        first, second = FixtureVectors(), FixtureVectors()

        async def exercise() -> tuple[Index, Index]:
            left, right = await asyncio.gather(
                Index.build(snapshot, revisions, first, cache),
                Index.build(snapshot, revisions, second, cache),
            )
            return left, right

        left, right = asyncio.run(exercise())
        assert len(first.calls) + len(second.calls) == 1
        assert left.entries == right.entries
        assert left.cache_hits + right.cache_hits == 2


def test_cancelled_index_builder_releases_gate_and_preserves_requests(tmp_path: Path) -> None:
    snapshot, revisions = fixture(("text",))
    with LearningStore(tmp_path / "cache", snapshot.store_id) as cache:

        async def exercise() -> Index:
            entered = asyncio.Event()

            class WaitingGateway(FixtureVectors):
                async def embed(self, texts: tuple[str, ...]) -> Vectors:
                    entered.set()
                    await asyncio.Event().wait()
                    return await super().embed(texts)

            active = asyncio.create_task(Index.build(snapshot, revisions, WaitingGateway(), cache))
            await entered.wait()
            subsequent = asyncio.create_task(
                Index.build(snapshot, revisions, FixtureVectors(), cache)
            )
            active.cancel()
            with pytest.raises(asyncio.CancelledError):
                await active
            return await subsequent

        result = asyncio.run(exercise())
        assert result.embedding_calls == 1 and len(result.entries) == 1


@pytest.mark.parametrize(
    "projection,text,expected,effective",
    [
        ("full", "full text", "full text", "full"),
        ("activation", "Activation: dark image\nAction: zoom", "dark image", "activation"),
        ("action", "Activation: dark image\nAction: zoom", "zoom", "action"),
        ("activation", "no explicit field", "no explicit field", "full"),
        ("activation", " Activation: indented", " Activation: indented", "full"),
        ("action", "Action:   ", "Action:   ", "full"),
        ("action", "Action: a\nAction: b", "Action: a\nAction: b", "full"),
    ],
)
def test_projection_is_explicit_text_not_inferred_symbols(
    projection: str, text: str, expected: str, effective: str
) -> None:
    assert project(text, projection) == (expected, effective)


def test_projection_cache_identity_and_fallback_are_recorded(tmp_path: Path) -> None:
    snapshot, revisions = fixture(("Activation: dark\nAction: zoom", "plain text"))
    gateway = FixtureVectors()
    with LearningStore(tmp_path / "cache", snapshot.store_id) as cache:
        full = asyncio.run(Index.build(snapshot, revisions, gateway, cache))
        activation = asyncio.run(
            Index.build(snapshot, revisions, gateway, cache, projection="activation")
        )
        assert gateway.calls == [(revisions[0].text, "plain text"), ("dark", "plain text")]
        assert activation.observations()["fallback_to_full"] == 1
        assert activation.entries[1].effective_projection == "full"
        assert full.entries[0].embedding_artifact_id != activation.entries[0].embedding_artifact_id
        changed = FixtureVectors()
        changed.identity = "controlled-vectors/v2"
        fresh = asyncio.run(Index.build(snapshot, revisions, changed, cache))
        assert fresh.cache_hits == 0 and len(changed.calls) == 1


def test_snapshot_members_and_content_validate_before_calls_or_writes(tmp_path: Path) -> None:
    snapshot, revisions = fixture(("a", "b"))
    with LearningStore(tmp_path / "cache", snapshot.store_id) as cache:
        original = cache.statistics()
        gateway = FixtureVectors()
        for selected in (
            revisions[:1],
            (revisions[0], revisions[0]),
            (revisions[0], replace(revisions[1], text="tampered")),
            (revisions[0], replace(revisions[1], experience_id=uuid4())),
        ):
            with pytest.raises(ContractError):
                asyncio.run(Index.build(snapshot, selected, gateway, cache))
        assert gateway.calls == []
        assert cache.statistics() == original


def test_wrong_knowledge_store_is_rejected(tmp_path: Path) -> None:
    snapshot, revisions = fixture(("text",))
    with LearningStore(tmp_path / "cache", uuid4()) as cache:
        with pytest.raises(ContractError, match="store mismatch"):
            asyncio.run(Index.build(snapshot, revisions, FixtureVectors(), cache))


@pytest.mark.parametrize("texts", [("valid", ""), ("valid", " \n\t")])
def test_empty_source_is_explicit_failure_before_partial_index(
    tmp_path: Path, texts: tuple[str, ...]
) -> None:
    snapshot, revisions = fixture(texts)
    gateway = FixtureVectors()
    with LearningStore(tmp_path / "cache", snapshot.store_id) as cache:
        before = cache.statistics()
        with pytest.raises(EmbeddingError, match="empty_input"):
            asyncio.run(Index.build(snapshot, revisions, gateway, cache))
        assert gateway.calls == []
        assert cache.statistics() == before


def test_capacity_is_checked_before_remote_or_cache_work(tmp_path: Path) -> None:
    for index, texts in enumerate((("x",) * 1025, ("x" * 65536,) * 65)):
        snapshot, revisions = fixture(texts)
        gateway = FixtureVectors()
        with LearningStore(tmp_path / str(index), snapshot.store_id) as cache:
            before = cache.statistics()
            with pytest.raises(ContractError, match="limit"):
                asyncio.run(Index.build(snapshot, revisions, gateway, cache))
            assert gateway.calls == []
            assert cache.statistics() == before


def test_partial_failure_is_explicit_and_retry_uses_only_successful_cache(tmp_path: Path) -> None:
    snapshot, revisions = fixture(tuple(f"text {i}" for i in range(17)))
    failing = FixtureVectors(fail_call=2)
    with LearningStore(tmp_path / "cache", snapshot.store_id) as cache:
        with pytest.raises(EmbeddingError, match="timeout"):
            asyncio.run(Index.build(snapshot, revisions, failing, cache))
        retry = FixtureVectors()
        recovered = asyncio.run(Index.build(snapshot, revisions, retry, cache))
        assert recovered.cache_hits == 16
        assert retry.calls == [("text 16",)]


def test_corrupt_cache_does_not_silently_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot, revisions = fixture(("text",))
    gateway = FixtureVectors()
    with LearningStore(tmp_path / "cache", snapshot.store_id) as cache:
        built = asyncio.run(Index.build(snapshot, revisions, gateway, cache))
        original = cache.artifact(built.entries[0].embedding_artifact_id)
        body = strict_json(original.body_json)
        body["revision_digest"] = "0" * 64
        corrupted = make_artifact("embedding", body, original.parents)
        monkeypatch.setattr(cache, "find", lambda *_: corrupted)
        with pytest.raises(EmbeddingError, match="cache_invalid"):
            asyncio.run(Index.build(snapshot, revisions, gateway, cache))
        assert len(gateway.calls) == 1


def test_multiquery_dedup_total_budget_ties_and_query_attribution(tmp_path: Path) -> None:
    snapshot, revisions = fixture(("a", "b", "c"))
    gateway = FixtureVectors({"a": (1, 0), "b": (1, 1), "c": (0, 1), "qa": (1, 0), "qc": (0, 1)})
    with LearningStore(tmp_path / "cache", snapshot.store_id) as cache:
        index = asyncio.run(Index.build(snapshot, revisions, gateway, cache))
        result = asyncio.run(Retriever(index).search(("qa", "qc"), top_k=2, total_k=3))
        assert result.status == "matched" and result.queries == ("qa", "qc")
        assert result.per_query_candidates == (2, 2)
        assert [hit.revision_id for hit in result.hits] == [
            r.revision_id for r in (revisions[0], revisions[2], revisions[1])
        ]
        assert [hit.query_index for hit in result.hits] == [0, 1, 0]
        assert result.hits[2].score == pytest.approx(2**-0.5)
        limited = asyncio.run(Retriever(index).search(("qa", "qc"), top_k=2, total_k=1))
        assert limited.hits == result.hits[:1]


def test_empty_no_match_and_embedding_failure_are_distinct(tmp_path: Path) -> None:
    snapshot, revisions = fixture(())
    gateway = FixtureVectors()
    with LearningStore(tmp_path / "empty", snapshot.store_id) as cache:
        index = asyncio.run(Index.build(snapshot, revisions, gateway, cache))
        result = asyncio.run(Retriever(index).search(("query",)))
        assert result.status == "empty_library" and result.embedding_calls == 0
        assert gateway.calls == []
    snapshot, revisions = fixture(("negative",))
    gateway = FixtureVectors({"negative": (-1, 0)})
    with LearningStore(tmp_path / "full", snapshot.store_id) as cache:
        index = asyncio.run(Index.build(snapshot, revisions, gateway, cache))
        result = asyncio.run(Retriever(index).search(("query",)))
        assert result.status == "no_match" and result.embedding_calls == 1
        gateway.fail_call = 3
        with pytest.raises(EmbeddingError, match="timeout"):
            asyncio.run(Retriever(index).search(("query",)))


def test_qualification_scope_is_not_widened_by_cached_old_snapshot(tmp_path: Path) -> None:
    snapshot, revisions = fixture(("eligible then", "still eligible"))
    with LearningStore(tmp_path / "cache", snapshot.store_id) as cache:
        old = asyncio.run(Index.build(snapshot, revisions, HashEmbedding(2), cache))
        entries = snapshot.entries[1:]
        newer = replace(
            snapshot, entries=entries, snapshot_id=snapshot_digest(snapshot.store_id, entries)
        )
        fresh = asyncio.run(Index.build(newer, revisions[1:], HashEmbedding(2), cache))
        assert len(old.entries) == 2 and len(fresh.entries) == 1
        assert fresh.cache_hits == 1
        assert fresh.entries[0].revision_id == revisions[1].revision_id


def test_gateway_identity_cannot_change_after_index_build(tmp_path: Path) -> None:
    snapshot, revisions = fixture(("text",))
    gateway = FixtureVectors()
    with LearningStore(tmp_path / "cache", snapshot.store_id) as cache:
        index = asyncio.run(Index.build(snapshot, revisions, gateway, cache))
        gateway.identity = "changed"
        with pytest.raises(EmbeddingError, match="identity_changed"):
            asyncio.run(Retriever(index).search(("query",)))


def test_search_parameter_boundaries_are_checked_even_for_empty_library(tmp_path: Path) -> None:
    snapshot, revisions = fixture(())
    with LearningStore(tmp_path / "cache", snapshot.store_id) as cache:
        index = asyncio.run(Index.build(snapshot, revisions, FixtureVectors(), cache))
        for queries in ((), ("q",) * 5, ("x" * 65537,)):
            with pytest.raises(ContractError):
                asyncio.run(Retriever(index).search(queries))
        for threshold in (float("nan"), float("inf"), -1.1, 1.1, True, 10**400):
            with pytest.raises(ContractError):
                asyncio.run(Retriever(index).search(("q",), min_similarity=threshold))
        for key, value in (("top_k", 0), ("top_k", 33), ("total_k", 65)):
            with pytest.raises(ContractError):
                asyncio.run(Retriever(index).search(("q",), **{key: value}))


def test_successful_cache_artifacts_are_deterministic_not_audit_timestamp_dependent(
    tmp_path: Path,
) -> None:
    snapshot, revisions = fixture(("text",))
    outputs: list[KnowledgeArtifact] = []
    for name in ("first", "second"):
        with LearningStore(tmp_path / name, snapshot.store_id) as cache:
            index = asyncio.run(Index.build(snapshot, revisions, HashEmbedding(2), cache))
            outputs.append(cache.artifact(index.entries[0].embedding_artifact_id))
    assert outputs[0] == outputs[1]
