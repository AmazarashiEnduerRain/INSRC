"""Rebuildable text projections and snapshot-scoped bounded cosine retrieval.

XSkill's MIT-licensed retrieval flow is the reference; no symbolic inference is
performed. A cache never grants publication: callers obtain snapshots from the
canonical knowledge repository before constructing an index.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import UUID
from weakref import WeakKeyDictionary

from insrc.domain.codec import from_data, require, to_data
from insrc.domain.hashing import sha256_text
from insrc.knowledge.contracts import (
    ExperienceRevision,
    KnowledgeSnapshot,
    canonical,
    revision_digest,
)
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.embedding_retry import DurableEmbedding
from insrc.learning.embeddings import (
    MAX_BATCH,
    MAX_DIMENSIONS,
    EmbeddingError,
    EmbeddingGateway,
    HashEmbedding,
    OpenAICompatibleEmbedding,
    input_size,
    validate_vectors,
)
from insrc.learning.maintenance_budget import MaintenanceEmbedding

if TYPE_CHECKING:
    from insrc.learning.store import LearningStore

MAX_INDEX_ENTRIES = 1024
MAX_INDEX_TEXT_BYTES = 4 * 1024 * 1024
PROJECTION_VERSION = "explicit-activation-action-lines/v1"
_BUILD_GATES: WeakKeyDictionary[LearningStore, tuple[asyncio.AbstractEventLoop, asyncio.Lock]] = (
    WeakKeyDictionary()
)


def _build_gate(cache: LearningStore) -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    prior = _BUILD_GATES.get(cache)
    if prior is not None and prior[0] is not loop and prior[1].locked():
        raise EmbeddingError("index_busy")
    if prior is None or prior[0] is not loop:
        prior = (loop, asyncio.Lock())
        _BUILD_GATES[cache] = prior
    return prior[1]


def project(text: str, projection: str) -> tuple[str, str]:
    """Use exact column-zero Activation:/Action: line fields, otherwise full text.

    Only one occurrence of the requested field is accepted. Its content is the
    same-line suffix (without boundary whitespace); duplicate/empty fields fall
    back to full text. These are textual hints, never parsed symbols or clauses.
    """
    require(projection in {"full", "activation", "action"}, "Unknown text projection")
    if projection == "full":
        return text, "full"
    marker = "Activation:" if projection == "activation" else "Action:"
    fields = [line[len(marker) :].strip() for line in text.splitlines() if line.startswith(marker)]
    if len(fields) != 1 or not fields[0]:
        return text, "full"
    return fields[0], projection


def _hash(text: str) -> str:
    return sha256_text(text)


def _audit(gateway: EmbeddingGateway) -> dict[str, object] | None:
    if isinstance(gateway, (DurableEmbedding, MaintenanceEmbedding)):
        # Explicit protocol marker references durable attempts; accounting must not
        # bill this derived index/query view as another provider invocation.
        return gateway.snapshot()
    if isinstance(gateway, (HashEmbedding, OpenAICompatibleEmbedding)):
        observation = gateway.snapshot()
        attempts = observation.get("attempts")
        if isinstance(attempts, list):
            observation["attempts"] = attempts[-1:]
        return observation
    return None  # Third-party gateways must provide their own provider audit.


def _unit(vector: tuple[float, ...]) -> tuple[float, ...]:
    norm = math.hypot(*vector)
    return tuple(number / norm for number in vector)


@dataclass(frozen=True, kw_only=True)
class IndexedRevision:
    revision_id: UUID
    vector: tuple[float, ...]
    embedding_artifact_id: str
    projection: str
    effective_projection: str


@dataclass(frozen=True, kw_only=True)
class Index:
    snapshot: KnowledgeSnapshot
    entries: tuple[IndexedRevision, ...]
    embedding_identity: str
    dimensions: int
    projection: str
    projection_version: str
    cache_hits: int
    embedding_calls: int
    input_utf8_bytes: int
    gateway: EmbeddingGateway

    @classmethod
    async def build(
        cls,
        snapshot: KnowledgeSnapshot,
        revisions: tuple[ExperienceRevision, ...],
        gateway: EmbeddingGateway,
        cache: LearningStore,
        *,
        projection: str = "full",
    ) -> Index:
        # A shared store serializes index builders without spawning additional Tasks.
        # Successful vectors are published once; another builder rechecks the cache.
        async with _build_gate(cache):
            return await cls._build(snapshot, revisions, gateway, cache, projection=projection)

    @classmethod
    async def _build(
        cls,
        snapshot: KnowledgeSnapshot,
        revisions: tuple[ExperienceRevision, ...],
        gateway: EmbeddingGateway,
        cache: LearningStore,
        *,
        projection: str,
    ) -> Index:
        require(type(snapshot) is KnowledgeSnapshot, "Expected knowledge snapshot")
        require(cache.knowledge_store_id == snapshot.store_id, "Snapshot cache store mismatch")
        require(len(snapshot.entries) <= MAX_INDEX_ENTRIES, "Index entry limit")
        snapshot = from_data(to_data(snapshot), KnowledgeSnapshot)
        require(type(revisions) is tuple, "Expected immutable revision tuple")
        require(len(revisions) == len(snapshot.entries), "Snapshot member count mismatch")
        require(
            type(gateway.identity) is str
            and bool(gateway.identity.strip())
            and len(gateway.identity.encode("utf-8")) <= 1024,
            "Invalid embedding identity",
        )
        require(
            type(gateway.dimensions) is int and 1 <= gateway.dimensions <= MAX_DIMENSIONS,
            "Invalid embedding dimensions",
        )
        project("", projection)
        identity, dimensions = gateway.identity, gateway.dimensions
        checked = tuple(from_data(to_data(revision), ExperienceRevision) for revision in revisions)
        by_id = {revision.revision_id: revision for revision in checked}
        require(len(by_id) == len(checked), "Duplicate index revision")
        require(
            set(by_id) == {entry.revision_id for entry in snapshot.entries}, "Snapshot mismatch"
        )
        require(
            sum(len(revision.text.encode("utf-8")) for revision in checked) <= MAX_INDEX_TEXT_BYTES,
            "Index text byte limit",
        )
        plans: list[tuple[UUID, str, str, KnowledgeArtifact]] = []
        for entry in snapshot.entries:
            revision = by_id[entry.revision_id]
            require(
                revision.experience_id == entry.experience_id
                and revision_digest(revision) == entry.revision_sha256,
                "Snapshot revision digest mismatch",
            )
            text, effective = project(revision.text, projection)
            input_size((text,))  # Validate every source before any remote request/cache write.
            request = make_artifact(
                "embedding-request",
                {
                    "embedding_identity": identity,
                    "dimensions": dimensions,
                    "projection": projection,
                    "effective_projection": effective,
                    "projection_version": PROJECTION_VERSION,
                    "revision_id": str(revision.revision_id),
                    "revision_digest": entry.revision_sha256,
                    "text_digest": _hash(text),
                },
            )
            plans.append((revision.revision_id, text, effective, request))
        vectors: dict[UUID, IndexedRevision] = {}
        missing = []
        cache_hits = 0
        for revision_id, text, effective, request in plans:
            cache.put(request)
            cached = cache.find("embedding", request.artifact_id)
            if cached is None:
                missing.append((revision_id, text, effective, request))
                continue
            cached = from_data(to_data(cached), KnowledgeArtifact)
            body = artifact_body(cached)
            expected = artifact_body(request)
            if (
                cached.kind != "embedding"
                or not cached.parents
                or cached.parents[0] != request.artifact_id
                or type(body) is not dict
                or set(body) != set(expected) | {"vector"}
                or any(body[key] != value for key, value in expected.items())
            ):
                raise EmbeddingError("cache_invalid")
            vector = validate_vectors((body["vector"],), 1, dimensions)[0]
            vectors[revision_id] = IndexedRevision(
                revision_id=revision_id,
                vector=_unit(vector),
                embedding_artifact_id=cached.artifact_id,
                projection=projection,
                effective_projection=effective,
            )
            cache_hits += 1
        calls = 0
        input_bytes = 0
        for offset in range(0, len(missing), MAX_BATCH):
            batch = missing[offset : offset + MAX_BATCH]
            texts = tuple(item[1] for item in batch)
            size = input_size(texts)
            calls += 1
            input_bytes += size
            observation: dict[str, object] = {
                "embedding_identity": identity,
                "input_count": len(texts),
                "input_utf8_bytes": size,
                "max_batch": MAX_BATCH,
                "dimensions": dimensions,
            }
            parents = tuple(item[3].artifact_id for item in batch)
            try:
                if gateway.identity != identity or gateway.dimensions != dimensions:
                    raise EmbeddingError("identity_changed")
                returned = validate_vectors(await gateway.embed(texts), len(texts), dimensions)
                if gateway.identity != identity or gateway.dimensions != dimensions:
                    raise EmbeddingError("identity_changed")
            except asyncio.CancelledError:
                observation.update(status="cancelled", gateway_audit=_audit(gateway))
                cache.put(make_artifact("embedding-observation", observation, parents))
                raise
            except Exception as error:
                code = error.code if isinstance(error, EmbeddingError) else "gateway_error"
                observation.update(status=code, gateway_audit=_audit(gateway))
                cache.put(make_artifact("embedding-observation", observation, parents))
                raise EmbeddingError(code) from None
            observation.update(status="succeeded", gateway_audit=_audit(gateway))
            audit = make_artifact("embedding-observation", observation, parents)
            cache.put(audit)
            for (revision_id, _, effective, request), vector in zip(batch, returned, strict=True):
                embedded = make_artifact(
                    "embedding",
                    {**artifact_body(request), "vector": list(vector)},
                    (request.artifact_id,),
                )
                # A provider must not silently replace a cached vector under one identity.
                prior = cache.find("embedding", request.artifact_id)
                if prior is not None and prior != embedded:
                    raise EmbeddingError("cache_conflict")
                cache.put(embedded)
                vectors[revision_id] = IndexedRevision(
                    revision_id=revision_id,
                    vector=_unit(vector),
                    embedding_artifact_id=embedded.artifact_id,
                    projection=projection,
                    effective_projection=effective,
                )
        return cls(
            snapshot=snapshot,
            entries=tuple(vectors[entry.revision_id] for entry in snapshot.entries),
            embedding_identity=identity,
            dimensions=dimensions,
            projection=projection,
            projection_version=PROJECTION_VERSION,
            cache_hits=cache_hits,
            embedding_calls=calls,
            input_utf8_bytes=input_bytes,
            gateway=gateway,
        )

    def observations(self) -> dict[str, object]:
        return {
            "snapshot_id": self.snapshot.snapshot_id,
            "indexed": len(self.entries),
            "cache_hits": self.cache_hits,
            "embedding_calls": self.embedding_calls,
            "input_utf8_bytes": self.input_utf8_bytes,
            "max_entries": MAX_INDEX_ENTRIES,
            "max_text_bytes": MAX_INDEX_TEXT_BYTES,
            "max_batch": MAX_BATCH,
            "dimensions": self.dimensions,
            "projection": self.projection,
            "projection_version": self.projection_version,
            "fallback_to_full": sum(
                entry.effective_projection != entry.projection for entry in self.entries
            ),
        }


@dataclass(frozen=True, kw_only=True)
class RetrievalHit:
    revision_id: UUID
    score: float
    query_index: int
    projection: str
    effective_projection: str
    embedding_artifact_id: str


@dataclass(frozen=True, kw_only=True)
class RetrievalResult:
    status: str
    snapshot_id: str
    queries: tuple[str, ...]
    hits: tuple[RetrievalHit, ...]
    per_query_candidates: tuple[int, ...]
    embedding_calls: int
    input_utf8_bytes: int
    gateway_observation_json: str


class Retriever:
    def __init__(self, index: Index) -> None:
        self.index = index

    async def search(
        self,
        queries: tuple[str, ...],
        *,
        top_k: int = 3,
        total_k: int = 6,
        min_similarity: float = 0.0,
    ) -> RetrievalResult:
        require(type(queries) is tuple and 1 <= len(queries) <= 4, "Query count limit")
        require(type(top_k) is int and 1 <= top_k <= 32, "Per-query result limit")
        require(type(total_k) is int and 1 <= total_k <= 64, "Total result limit")
        require(
            type(min_similarity) in (int, float) and -1 <= min_similarity <= 1,
            "Invalid cosine threshold",
        )
        size = input_size(queries)
        require(
            all(len(query.encode("utf-8")) <= 65536 for query in queries), "Query text byte limit"
        )
        index = self.index
        if not index.entries:
            return RetrievalResult(
                status="empty_library",
                snapshot_id=index.snapshot.snapshot_id,
                queries=queries,
                hits=(),
                per_query_candidates=tuple(0 for _ in queries),
                embedding_calls=0,
                input_utf8_bytes=0,
                gateway_observation_json=canonical({"called": False}),
            )
        if (
            index.gateway.identity != index.embedding_identity
            or index.gateway.dimensions != index.dimensions
        ):
            raise EmbeddingError("identity_changed")
        returned = validate_vectors(
            await index.gateway.embed(queries), len(queries), index.dimensions
        )
        if (
            index.gateway.identity != index.embedding_identity
            or index.gateway.dimensions != index.dimensions
        ):
            raise EmbeddingError("identity_changed")
        selected: dict[UUID, RetrievalHit] = {}
        counts = []
        for query_index, raw_vector in enumerate(returned):
            vector = _unit(raw_vector)
            candidates = []
            for entry in index.entries:
                score = max(
                    -1.0,
                    min(1.0, math.fsum(a * b for a, b in zip(vector, entry.vector, strict=True))),
                )
                if score >= min_similarity:
                    candidates.append((score, entry))
            candidates.sort(key=lambda item: (-item[0], str(item[1].revision_id)))
            counts.append(min(top_k, len(candidates)))
            for score, entry in candidates[:top_k]:
                hit = RetrievalHit(
                    revision_id=entry.revision_id,
                    score=score,
                    query_index=query_index,
                    projection=entry.projection,
                    effective_projection=entry.effective_projection,
                    embedding_artifact_id=entry.embedding_artifact_id,
                )
                previous = selected.get(entry.revision_id)
                if previous is None or score > previous.score:
                    selected[entry.revision_id] = hit
        hits = tuple(
            sorted(
                selected.values(),
                key=lambda hit: (-hit.score, hit.query_index, str(hit.revision_id)),
            )[:total_k]
        )
        return RetrievalResult(
            status="matched" if hits else "no_match",
            snapshot_id=index.snapshot.snapshot_id,
            queries=queries,
            hits=hits,
            per_query_candidates=tuple(counts),
            embedding_calls=1,
            input_utf8_bytes=size,
            gateway_observation_json=canonical(
                {"called": True, "gateway_audit": _audit(index.gateway)}
            ),
        )
