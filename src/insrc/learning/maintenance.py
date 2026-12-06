"""Bounded textual incremental consolidation, old-old reduce and library refine.

XSkill's MIT-licensed maintenance flow is the reference, not a source of product
capacity defaults. A fixed manifest and committed local deltas define all inputs;
the live library is measured separately and never silently added to that manifest.
"""

import asyncio
import math
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, ClassVar
from uuid import UUID, uuid5

from insrc.domain.codec import ContractError, from_data, require, strict_json, to_data
from insrc.domain.hashing import sha256_text
from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import (
    ActiveCapacity,
    ExpectedTransition,
    KnowledgeSnapshot,
    PublicationState,
    SnapshotEntry,
    canonical,
    digest,
    snapshot_digest,
)
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import (
    KnowledgeArtifact,
    LearningContract,
    artifact_body,
    make_artifact,
)
from insrc.learning.embeddings import EmbeddingError, EmbeddingGateway
from insrc.learning.generation import (
    MAINTENANCE_PROMPT_VERSION,
    MAINTENANCE_PROMPTS,
    GenerationBudget,
    TextExecutor,
    gateway_prompt_text,
    generated_text,
)
from insrc.learning.maintenance_budget import MaintenanceEmbedding
from insrc.learning.maintenance_budget import (
    resolve_embedding_interrupted as resolve_embedding_interrupted,
)
from insrc.learning.maintenance_prompts import (
    SEMANTIC_PUBLICATION_PROFILE,
    maintenance_binding,
    maintenance_prompt_version,
)
from insrc.learning.mutation import (
    ConservativeSemanticGate,
    MutationProposal,
    SemanticMaintenanceGate,
    TextGatePolicy,
    apply_mutation,
    decode_text_gate,
)
from insrc.learning.retrieval import Index
from insrc.learning.semantic_gate import SOURCE_BLOCK_HEADER, source_block
from insrc.learning.store import LearningStore

VERSION = "text-maintenance-job/v1"
INCREMENTAL_PROFILE = "published-parent-frontier/v1"
_ACTIVE_LIBRARIES: set[UUID] = set()
_LOCK = threading.RLock()


def _validate_proposal_shape(text: str) -> None:
    raw = strict_json(text, 32768)
    require(
        type(raw) is dict
        and set(raw) <= {"action", "parent_ids", "text", "reason", "replacement_id"}
        and {"action", "parent_ids", "reason"} <= set(raw),
        "Maintenance proposal shape",
    )
    require(
        type(raw["parent_ids"]) is list and all(type(x) is str for x in raw["parent_ids"]),
        "Maintenance parent shape",
    )
    require(
        raw.get("replacement_id") is None or type(raw["replacement_id"]) is str,
        "Maintenance replacement shape",
    )
    MutationProposal(
        action=raw["action"],
        parent_ids=tuple(UUID(x) for x in raw["parent_ids"]),
        text=raw.get("text"),
        reason=raw["reason"],
        replacement_id=UUID(raw["replacement_id"])
        if raw.get("replacement_id") is not None
        else None,
    )


@dataclass(frozen=True, kw_only=True)
class MaintenanceTrigger(LearningContract):
    kind: str = "explicit"
    periodic_due: bool = False

    def validate(self) -> None:
        require(
            self.kind in {"explicit", "batch_end", "periodic", "incremental"}, "Maintenance trigger"
        )

    @property
    def refine_due(self) -> bool:
        return (
            self.kind in {"explicit", "batch_end"} or self.kind == "periodic" and self.periodic_due
        )


# 注意，此处的维护组织方式并非对于XSkill的严格对齐组织方式；
# XSkill 的全库 refine 将整库文本输入，顺序应用多条 merge / delete；
# 其增量 add 使用候选与 top-k 邻居，reduce 则逐对合并，不能一概视为整库调用。
# 而INSRC选择或者使用整库组，或者进行多个分组，每组提出一个操作，逐组单元处理。后续需要实验比较该方式与XSKill的优劣
@dataclass(frozen=True, kw_only=True)
class MaintenancePolicy(LearningContract):
    # 此处的一系列上限字段均为INSRC设定的工程默认值和保护边界。
    incremental: bool = True
    reduce: bool = True
    refine: bool = True
    target_count: int | None = None
    target_bytes: int | None = None
    capacity: ActiveCapacity | None = None
    top_k: int = 3  # XSKill默认10
    min_similarity: float = 0.5  # XSkill对reduce默认0.60，其他默认0.70
    group_size: int = 8  # XSkill将整库文本一次性送入
    small_library_size: int = 16
    cross_group_top_k: int = 2
    max_rounds: int = 3  # Per reduce/refine path, not a resettable per invocation allowance.
    max_pairs: int = 128
    max_comparisons: int = 65536
    max_groups: int = 32
    max_units: int = 256
    max_index_entries: int = 1024
    max_index_bytes: int = 4 * 1024 * 1024
    max_input_bytes: int = 256 * 1024
    max_model_calls: int = 32
    max_model_input_bytes: int = 2 * 1024 * 1024
    max_model_output_tokens: int = 65536
    max_embedding_calls: int = 64
    max_embedding_input_bytes: int = 4 * 1024 * 1024
    embedding_timeout_seconds: float = 30
    max_seconds: float = 300

    def effective_reduce_max_rounds(self) -> int:
        return self.max_rounds

    def effective_refine_max_rounds(self) -> int:
        return self.max_rounds

    def effective_incremental_min_similarity(self) -> float:
        return self.min_similarity

    def effective_reduce_min_similarity(self) -> float:
        return self.min_similarity

    def effective_refine_cross_group_min_similarity(self) -> float:
        return self.min_similarity

    def effective_incremental_publish_without_neighbors(self) -> bool:
        return False

    def effective_refine_min_entries(self) -> int:
        return 1

    def validate(self) -> None:
        for value in (self.target_count, self.target_bytes):
            require(value is None or type(value) is int and value >= 0, "Invalid soft target")
        bounds = (
            (self.top_k, 1, 16),
            (self.group_size, 2, 32),
            (self.small_library_size, 1, 32),
            (self.cross_group_top_k, 0, 8),
            (self.max_rounds, 1, 16),
            (self.max_pairs, 1, 1024),
            (self.max_comparisons, 1, 1048576),
            (self.max_groups, 1, 128),
            (self.max_units, 1, 512),
            (self.max_index_entries, 1, 1024),
            (self.max_index_bytes, 1, 4 * 1024 * 1024),
            (self.max_input_bytes, 1, 256 * 1024),
            (self.max_model_calls, 1, 256),
            (self.max_model_input_bytes, 1, 64 * 1024 * 1024),
            (self.max_model_output_tokens, 1, 1048576),
            (self.max_embedding_calls, 0, 256),
            (self.max_embedding_input_bytes, 1, 32 * 1024 * 1024),
        )
        require(
            all(type(v) is int and low <= v <= high for v, low, high in bounds),
            "Maintenance engineering bound",
        )
        require(
            math.isfinite(self.min_similarity) and -1 <= self.min_similarity <= 1,
            "Similarity threshold",
        )
        require(0 < self.embedding_timeout_seconds <= 300, "Embedding timeout")
        require(0 < self.max_seconds <= 3600, "Maintenance wall-clock limit")


@dataclass(frozen=True, kw_only=True)
class MaintenancePolicyV2(MaintenancePolicy):
    """Explicit phase-specific limits; all shared job budgets remain inherited."""

    schema_version: ClassVar[str] = "insrc.maintenance-policy/v2"
    reduce_max_rounds: int | None = None
    refine_max_rounds: int | None = None

    def validate(self) -> None:
        super().validate()
        require(
            all(
                value is None or type(value) is int and 1 <= value <= 16
                for value in (self.reduce_max_rounds, self.refine_max_rounds)
            ),
            "Maintenance phase round bound",
        )

    def effective_reduce_max_rounds(self) -> int:
        return self.max_rounds if self.reduce_max_rounds is None else self.reduce_max_rounds

    def effective_refine_max_rounds(self) -> int:
        return self.max_rounds if self.refine_max_rounds is None else self.refine_max_rounds


@dataclass(frozen=True, kw_only=True)
class MaintenancePolicyV3(MaintenancePolicyV2):
    """XSkill-aligned neighbor defaults, retaining bounded INSRC scheduling.

    The inherited min_similarity still controls refine cross-group selection.
    Whole-library and partition refine groups do not use a similarity threshold.
    """

    schema_version: ClassVar[str] = "insrc.maintenance-policy/v3"
    top_k: int = 10
    incremental_min_similarity: float = 0.70
    reduce_min_similarity: float = 0.60

    def validate(self) -> None:
        super().validate()
        require(
            all(
                type(value) in (int, float) and math.isfinite(value) and -1 <= value <= 1
                for value in (self.incremental_min_similarity, self.reduce_min_similarity)
            ),
            "Maintenance phase similarity threshold",
        )

    def effective_incremental_min_similarity(self) -> float:
        return self.incremental_min_similarity

    def effective_reduce_min_similarity(self) -> float:
        return self.reduce_min_similarity


@dataclass(frozen=True, kw_only=True)
class MaintenancePolicyV4(MaintenancePolicyV3):
    """XSkill-aligned cross-group threshold, no-neighbor direct admission and small-library skip.

    Direct admission only applies after a complete, untruncated neighborhood scan found
    no neighbor at the incremental threshold; any scan limit falls back to the model unit.
    """

    schema_version: ClassVar[str] = "insrc.maintenance-policy/v4"
    refine_cross_group_min_similarity: float = 0.60
    incremental_publish_without_neighbors: bool = True
    refine_min_entries: int = 10

    def validate(self) -> None:
        super().validate()
        require(
            type(self.refine_cross_group_min_similarity) in (int, float)
            and math.isfinite(self.refine_cross_group_min_similarity)
            and -1 <= self.refine_cross_group_min_similarity <= 1,
            "Cross-group refine similarity threshold",
        )
        require(
            type(self.incremental_publish_without_neighbors) is bool,
            "Incremental direct publication flag",
        )
        require(
            type(self.refine_min_entries) is int and 1 <= self.refine_min_entries <= 1024,
            "Refine minimum library size",
        )

    def effective_refine_cross_group_min_similarity(self) -> float:
        return self.refine_cross_group_min_similarity

    def effective_incremental_publish_without_neighbors(self) -> bool:
        return self.incremental_publish_without_neighbors

    def effective_refine_min_entries(self) -> int:
        return self.refine_min_entries


def decode_maintenance_policy(value: object) -> MaintenancePolicy:
    """Preserve the explicit policy type and verify its exact schema."""
    kind = value.get("type") if isinstance(value, dict) else None
    require(
        type(kind) is str
        and kind
        in {
            "MaintenancePolicy",
            "MaintenancePolicyV2",
            "MaintenancePolicyV3",
            "MaintenancePolicyV4",
        },
        "Unknown maintenance policy",
    )
    policy_type = (
        MaintenancePolicyV4
        if kind == "MaintenancePolicyV4"
        else MaintenancePolicyV3
        if kind == "MaintenancePolicyV3"
        else MaintenancePolicyV2
        if kind == "MaintenancePolicyV2"
        else MaintenancePolicy
    )
    return from_data(value, policy_type)


class _Deferred(RuntimeError):
    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


_body = artifact_body


def _saved(store: LearningStore, key: UUID, kind: str, parent: str) -> KnowledgeArtifact | None:
    saved = store.binding(key)
    if saved is None:
        saved = store.find(kind, parent)
        if saved is not None:
            store.bind(key, saved.artifact_id)
    return saved


def _snapshot(store_id: UUID, entries: tuple[SnapshotEntry, ...]) -> KnowledgeSnapshot:
    entries = tuple(sorted(entries, key=lambda x: str(x.revision_id)))
    return KnowledgeSnapshot(
        store_id=store_id, snapshot_id=snapshot_digest(store_id, entries), entries=entries
    )


def _save_snapshot(
    store: LearningStore, snapshot: KnowledgeSnapshot, parent: str
) -> KnowledgeArtifact:
    pages = tuple(
        store.put(
            make_artifact(
                "maintenance-snapshot-page",
                {"entries": [to_data(x) for x in snapshot.entries[i : i + 256]]},
            )
        )
        for i in range(0, len(snapshot.entries), 256)
    )
    return store.put(
        make_artifact(
            "maintenance-snapshot",
            {
                "store_id": str(snapshot.store_id),
                "snapshot_id": snapshot.snapshot_id,
                "entry_count": len(snapshot.entries),
                "pages": [x.artifact_id for x in pages],
            },
            (parent, *(x.artifact_id for x in pages)),
        )
    )


def _load_snapshot(store: LearningStore, artifact_id: str) -> KnowledgeSnapshot:
    body = _body(store.artifact(artifact_id))
    entries = tuple(
        from_data(x, SnapshotEntry)
        for page in body["pages"]
        for x in _body(store.artifact(page))["entries"]
    )
    result = _snapshot(UUID(body["store_id"]), entries)
    require(
        result.snapshot_id == body["snapshot_id"] and len(entries) == body["entry_count"],
        "Snapshot manifest changed",
    )
    return result


def _candidate_non_candidate_ancestors(
    knowledge: KnowledgeStore, candidate: UUID, candidate_ids: set[UUID]
) -> tuple[UUID, ...]:
    """Return non-candidate ancestor revisions reachable from candidate along candidate parents."""
    ancestors: set[UUID] = set()
    visited: set[UUID] = set()
    pending: list[tuple[UUID, frozenset[UUID]]] = [
        (parent, frozenset({candidate}))
        for parent in knowledge.revision(candidate).parent_revision_ids
    ]
    while pending:
        rid, path = pending.pop()
        require(rid not in path, "Cyclic candidate lineage")
        if rid in visited:
            continue
        visited.add(rid)
        require(len(visited) <= 128, "Candidate ancestry limit")
        if rid in candidate_ids:
            pending.extend(
                (parent, path | {rid}) for parent in knowledge.revision(rid).parent_revision_ids
            )
        else:
            ancestors.add(rid)
    return tuple(sorted(ancestors, key=str))


def _metrics(knowledge: KnowledgeStore, snapshot: KnowledgeSnapshot) -> dict[str, int]:
    return {
        "count": len(snapshot.entries),
        "utf8_bytes": sum(
            len(knowledge.revision(x.revision_id).text.encode()) for x in snapshot.entries
        ),
    }


def _semantic_review_summary(
    learning: LearningStore, manifest: KnowledgeArtifact, gate: ConservativeSemanticGate
) -> dict[str, object]:
    requests = [
        item
        for item in learning.artifacts("semantic-review-request")
        if _body(item)["manifest_id"] == manifest.artifact_id
    ]
    request_ids = {item.artifact_id for item in requests}
    results = [
        item
        for item in learning.artifacts("semantic-review-result")
        if item.parents and item.parents[0] in request_ids
    ]
    reservations = [
        item
        for item in learning.artifacts("semantic-review-reservation")
        if len(item.parents) == 2 and item.parents[1] in request_ids
    ]
    return {
        "policy": to_data(gate),
        "deadline_epoch": _body(manifest)["deadline_epoch"],
        "requests": len(requests),
        "checks_reserved": len(reservations),
        "input_bytes_reserved": sum(_body(item)["input_bytes"] for item in reservations),
        "verdicts": {
            verdict: sum(_body(item)["verdict"] == verdict for item in results)
            for verdict in ("passed", "rejected", "unverified")
        },
        "unfinished_requests": sorted(request_ids - {item.parents[0] for item in results}),
        "model_calls": 0,
        "model_tokens": 0,
        "result_ids": [item.artifact_id for item in results],
        "verification_scope": (
            "Exact source text and independent boundaries only; source truth and "
            "semantic equivalence of paraphrases are not verified."
        ),
    }


def _fixed_manifest(
    knowledge: KnowledgeStore,
    learning: LearningStore,
    operation_id: UUID,
    request: KnowledgeArtifact,
    candidate_ids: tuple[UUID, ...],
    policy: MaintenancePolicy,
) -> KnowledgeArtifact:
    key = uuid5(operation_id, "maintenance/manifest")
    saved = _saved(learning, key, "maintenance-manifest", request.artifact_id)
    if saved is not None:
        return saved
    snapshot = knowledge.capture()
    initial = _save_snapshot(learning, snapshot, request.artifact_id)
    closure: set[UUID] = set()
    pending = list(candidate_ids)
    expected = []
    while pending:
        rid = pending.pop()
        if rid in closure:
            continue
        revision, current = knowledge.revision(rid), knowledge.current(rid)
        if rid in candidate_ids:
            require(
                current.state == PublicationState.CANDIDATE, "Maintenance input is not a candidate"
            )
        if current.state != PublicationState.CANDIDATE:
            continue
        closure.add(rid)
        require(len(closure) <= 128, "Maintenance candidate ancestry limit")
        expected.append(ExpectedTransition(revision_id=rid, transition_id=current.transition_id))
        pending.extend(revision.parent_revision_ids)
    started = time.time()
    gate = decode_text_gate(_body(request)["gate"])
    semantic_budget = (
        {
            "policy": to_data(gate),
            "max_checks": gate.max_checks,
            "max_input_bytes": gate.max_input_bytes,
            "max_model_calls": gate.max_model_calls,
            "max_model_tokens": gate.max_model_tokens,
            "deadline_epoch": started + policy.max_seconds,
        }
        if isinstance(gate, ConservativeSemanticGate)
        else None
    )
    manifest = learning.put(
        make_artifact(
            "maintenance-manifest",
            {
                "initial_snapshot_artifact_id": initial.artifact_id,
                "candidate_ids": [str(x) for x in sorted(closure, key=str)],
                "candidate_expected": [
                    to_data(x) for x in sorted(expected, key=lambda x: str(x.revision_id))
                ],
                "started_epoch": started,
                "initial_knowledge_statistics": knowledge.statistics(),
                "initial_learning_statistics": learning.statistics(),
                "deadline_epoch": started + policy.max_seconds,
                "wall_clock_policy": "elapsed since initial manifest, including pauses; created_at is provenance only",
                **({"semantic_review_budget": semantic_budget} if semantic_budget else {}),
            },
            (request.artifact_id, initial.artifact_id),
        )
    )
    learning.bind(key, manifest.artifact_id)
    return manifest


class _Job:
    def __init__(
        self,
        knowledge: KnowledgeStore,
        learning: LearningStore,
        operation_id: UUID,
        manifest: KnowledgeArtifact,
        executor: TextExecutor,
        embedding: EmbeddingGateway,
        candidate_ids: tuple[UUID, ...],
        created_at: datetime,
        policy: MaintenancePolicy,
        gate: TextGatePolicy,
        trigger: MaintenanceTrigger,
    ) -> None:
        self.knowledge, self.learning, self.operation_id = knowledge, learning, operation_id
        self.manifest, self.policy, self.gate, self.trigger = manifest, policy, gate, trigger
        self.prompt_binding = _body(learning.artifact(manifest.parents[0])).get(
            "maintenance_prompt_policy"
        )
        self.incremental_profile = _body(learning.artifact(manifest.parents[0])).get(
            "incremental_profile"
        )
        self.created_at, self.requested_candidates = created_at, candidate_ids
        self.initial = _load_snapshot(learning, _body(manifest)["initial_snapshot_artifact_id"])
        self.snapshot = self.initial
        self.committed_snapshot = self.initial
        self.known_unit_ids: set[str] = set()
        self.candidate_ids = tuple(UUID(x) for x in _body(manifest)["candidate_ids"])
        self.candidate_expected = tuple(
            from_data(x, ExpectedTransition) for x in _body(manifest)["candidate_expected"]
        )
        self.executor = executor.child(
            uuid5(operation_id, "maintenance-model"),
            GenerationBudget(
                max_calls=policy.max_model_calls,
                max_input_bytes=policy.max_model_input_bytes,
                max_reserved_output_tokens=policy.max_model_output_tokens,
                timeout_seconds=min(executor.budget.timeout_seconds, policy.max_seconds),
                max_local_attempts=min(
                    1024,
                    policy.max_units
                    * (executor.retry_policy.max_attempts if executor.retry_policy else 1),
                ),
            ),
            category="maintenance",
        )
        self.embedding = MaintenanceEmbedding(
            learning,
            manifest,
            operation_id,
            embedding,
            max_calls=policy.max_embedding_calls,
            max_input_bytes=policy.max_embedding_input_bytes,
            timeout_seconds=policy.embedding_timeout_seconds,
            retry_policy=executor.retry_policy,
        )
        self.latest = manifest
        self.units: list[KnowledgeArtifact] = []
        self.index_ids: list[str] = []
        self.snapshot_ids: list[str] = [self.initial.snapshot_id]
        self.selection_ids: list[str] = []
        self.comparisons = 0
        self.selected_pairs = 0
        self.groups = 0
        self.refine_covered: set[UUID] = set()
        self.refine_planned_groups = 0
        self.refine_processed_groups = 0
        self.unprocessed_group_ids: list[str] = []
        self.truncations: list[dict[str, Any]] = []
        self.path_stops: dict[str, str] = {}
        self.pending_admissions: list[KnowledgeArtifact] = []
        self.final_candidates: dict[str, str] = {}

    def clock(self) -> float:
        now = time.time()
        body = _body(self.manifest)
        if now < body["started_epoch"]:
            raise _Deferred("wall_clock_moved_backwards")
        remaining: float = body["deadline_epoch"] - now
        if remaining <= 0:
            raise _Deferred("maintenance_time_exhausted")
        return remaining

    def persist(
        self, kind: str, body: dict[str, object], parents: tuple[str, ...] = ()
    ) -> KnowledgeArtifact:
        return self.learning.put(make_artifact(kind, body, parents))

    def restore_local(self) -> None:
        """Recover committed facts without applying elapsed-time or call budgets.

        In particular, a knowledge COMMIT may precede both the mutation result
        and the maintenance-unit result. Only an existing receipt authorizes
        local completion of that window; an uncommitted command is not executed.
        """
        self.snapshot, self.latest = self.initial, self.manifest
        self.committed_snapshot, self.known_unit_ids = self.initial, set()
        self.units, self.final_candidates = [], {}
        self.snapshot_ids = [self.initial.snapshot_id]
        requests = [
            item
            for item in self.learning.artifacts("maintenance-unit-input")
            if item.parents[:1] == (self.manifest.artifact_id,)
        ]
        for request in requests:
            unit_id = uuid5(self.operation_id, "unit/" + request.artifact_id)
            key = uuid5(unit_id, "result")
            saved = _saved(self.learning, key, "maintenance-unit", request.artifact_id)
            if saved is None:
                mutation_id = uuid5(unit_id, "mutation")
                mutation_input = self.learning.binding(uuid5(mutation_id, "text-mutation/input"))
                plan = self.learning.binding(uuid5(mutation_id, "text-mutation/plan"))
                if mutation_input is None or plan is None:
                    continue
                mutation = _saved(
                    self.learning,
                    uuid5(mutation_id, "text-mutation/result"),
                    "text-mutation",
                    plan.artifact_id,
                )
                if mutation is None:
                    command = self.learning.binding(uuid5(mutation_id, "text-mutation/command"))
                    if command is None:
                        continue
                    committed_id = UUID(_body(command)["command"]["operation_id"])
                    try:
                        self.knowledge.receipt(committed_id)
                    except StoreError as error:
                        if error.code != "missing_operation":
                            raise
                        continue
                    original = _body(mutation_input)
                    mutation = apply_mutation(
                        self.knowledge,
                        self.learning,
                        mutation_id,
                        from_data(original["proposal"], MutationProposal),
                        snapshot=from_data(original["snapshot"], KnowledgeSnapshot),
                        candidate_ids=tuple(UUID(x) for x in original["candidate_ids"]),
                        candidate_expected=tuple(
                            from_data(x, ExpectedTransition) for x in original["candidate_expected"]
                        ),
                        created_at=self.created_at,
                        gate=self.gate,
                        capacity=self.policy.capacity,
                        parents=mutation_input.parents,
                        semantic_manifest_id=self.manifest.artifact_id
                        if isinstance(self.gate, ConservativeSemanticGate)
                        else None,
                    )
                original = _body(mutation_input)
                requested = _body(request)
                inputs = requested["inputs"]
                generation_id = (
                    mutation_input.parents[1] if len(mutation_input.parents) > 1 else None
                )
                decision = _body(mutation)
                saved = self.persist(
                    "maintenance-unit",
                    {
                        "phase": requested["phase"],
                        "status": decision["status"],
                        "reason": decision["reason"],
                        "candidate_id": inputs["candidate_id"],
                        "revision_ids": [x["revision_id"] for x in inputs["items"]],
                        "generation_id": generation_id,
                        "mutation_id": mutation.artifact_id,
                        "proposal": original["proposal"],
                    },
                    (request.artifact_id, generation_id, mutation.artifact_id)
                    if generation_id is not None
                    else (request.artifact_id, mutation.artifact_id),
                )
                self.learning.bind(key, saved.artifact_id)
            self.record_unit(saved)
        self.index_ids = [
            x.artifact_id
            for x in self.learning.artifacts("maintenance-index")
            if x.parents[:1] == (self.manifest.artifact_id,)
        ]
        selections = [
            x
            for x in self.learning.artifacts("maintenance-selection")
            if x.parents[:1] == (self.manifest.artifact_id,)
        ]
        self.selection_ids = [x.artifact_id for x in selections]
        self.comparisons = sum(_body(x)["comparisons"] for x in selections)
        self.selected_pairs = sum(len(_body(x)["pairs"]) for x in selections)
        self.groups = sum(_body(x)["phase"] == "refine" for x in self.units)
        self.refine_processed_groups = self.groups
        self.refine_covered = {
            UUID(rid)
            for x in self.units
            if _body(x)["phase"] == "refine" and _body(x)["status"] in {"committed", "kept"}
            for rid in _body(x)["revision_ids"]
        }
        finished_groups = {
            digest(
                {
                    "snapshot": _body(x)["inputs"]["snapshot_id"],
                    "round": _body(x)["round"],
                    "kind": _body(x)["inputs"]["group_kind"],
                    "ids": [item["revision_id"] for item in _body(x)["inputs"].get("items", [])],
                }
            )
            for x in requests
            if _body(x)["phase"] == "refine"
            and self.learning.binding(
                uuid5(uuid5(self.operation_id, "unit/" + x.artifact_id), "result")
            )
            is not None
        }
        plans = [
            x
            for x in self.learning.artifacts("maintenance-refine-plan")
            if x.parents[:1] == (self.manifest.artifact_id,)
        ]
        self.refine_planned_groups = sum(len(_body(x)["groups"]) for x in plans)
        self.unprocessed_group_ids = [
            g["group_id"]
            for x in plans
            for g in _body(x)["groups"]
            if g["group_id"] not in finished_groups
        ]
        self.truncations = [
            {
                "phase": _body(x)["phase"],
                "round": _body(x)["round"],
                "reason": "index_boundary",
                "unindexed_count": len(_body(x)["omitted_ids"]),
                "index_plan_id": x.artifact_id,
            }
            for x in self.learning.artifacts("maintenance-index-plan")
            if x.parents[:1] == (self.manifest.artifact_id,) and _body(x)["omitted_ids"]
        ]
        self.truncations.extend(
            {
                "phase": _body(x)["phase"],
                "round": _body(x)["round"],
                "reason": "pair_boundary",
                "selection_id": x.artifact_id,
                "uncompared_pairs": _body(x)["uncompared_pairs"],
                "unselected_neighbor_pairs": _body(x)["unselected_neighbor_pairs"],
            }
            for x in selections
            if _body(x)["uncompared_pairs"] or _body(x)["unselected_neighbor_pairs"]
        )

    def record_unit(self, result: KnowledgeArtifact) -> None:
        body = _body(result)
        if result.artifact_id in {x.artifact_id for x in self.units}:
            return
        self.units.append(result)
        mutation_id = body.get("mutation_id")
        if mutation_id:
            mutation = _body(self.learning.artifact(mutation_id))
            entries = {x.revision_id: x for x in self.snapshot.entries}
            for removed in mutation["removed_ids"]:
                entries.pop(UUID(removed), None)
            for raw in mutation["added_entries"]:
                entry = from_data(raw, SnapshotEntry)
                entries[entry.revision_id] = entry
            self.snapshot = _snapshot(self.knowledge.store_id, tuple(entries.values()))
            if result.artifact_id not in self.known_unit_ids:
                committed = {x.revision_id: x for x in self.committed_snapshot.entries}
                for removed in mutation["removed_ids"]:
                    committed.pop(UUID(removed), None)
                for raw in mutation["added_entries"]:
                    entry = from_data(raw, SnapshotEntry)
                    committed[entry.revision_id] = entry
                self.committed_snapshot = _snapshot(
                    self.knowledge.store_id, tuple(committed.values())
                )
            self.snapshot_ids.append(self.snapshot.snapshot_id)
            outcomes = mutation["candidate_outcomes"]
            if isinstance(outcomes, dict):
                self.final_candidates.update(outcomes)
            elif isinstance(outcomes, list):
                for outcome in outcomes:
                    self.final_candidates[outcome["revision_id"]] = outcome["state"]
        self.known_unit_ids.add(result.artifact_id)
        if body.get("candidate_id") and body["status"] in {"committed", "rejected"}:
            self.final_candidates[body["candidate_id"]] = body["status"]
        self.latest = self.persist(
            "maintenance-progress",
            {
                "job_id": str(self.operation_id),
                "completed_units": len(self.units),
                "snapshot_id": self.snapshot.snapshot_id,
                "unit_id": result.artifact_id,
            },
            (self.latest.artifact_id, result.artifact_id),
        )

    async def index(
        self, phase: str, round_number: int
    ) -> tuple[Index, KnowledgeArtifact, KnowledgeArtifact]:
        self.clock()
        snapshot_artifact = _save_snapshot(self.learning, self.snapshot, self.manifest.artifact_id)
        selected: list[SnapshotEntry] = []
        omitted = []
        size = 0
        for entry in self.snapshot.entries:
            text = self.knowledge.revision(entry.revision_id).text
            length = len(text.encode())
            if (
                not text.strip()
                or len(selected) >= self.policy.max_index_entries
                or size + length > self.policy.max_index_bytes
            ):
                omitted.append(str(entry.revision_id))
            else:
                selected.append(entry)
                size += length
        plan = self.persist(
            "maintenance-index-plan",
            {
                "phase": phase,
                "round": round_number,
                "snapshot_id": self.snapshot.snapshot_id,
                "indexed_ids": [str(x.revision_id) for x in selected],
                "omitted_ids": omitted,
            },
            (self.manifest.artifact_id, snapshot_artifact.artifact_id),
        )
        if omitted:
            self.truncations.append(
                {
                    "phase": phase,
                    "round": round_number,
                    "reason": "index_boundary",
                    "unindexed_count": len(omitted),
                    "index_plan_id": plan.artifact_id,
                }
            )
        indexed = _snapshot(self.snapshot.store_id, tuple(selected))
        index = await Index.build(
            indexed,
            tuple(self.knowledge.revision(x.revision_id) for x in selected),
            self.embedding,
            self.learning,
        )
        pages = tuple(
            self.persist(
                "maintenance-index-page",
                {"embedding_ids": [x.embedding_artifact_id for x in index.entries[i : i + 100]]},
                tuple(x.embedding_artifact_id for x in index.entries[i : i + 100]),
            )
            for i in range(0, len(index.entries), 100)
        )
        artifact = self.persist(
            "maintenance-index",
            {
                "phase": phase,
                "round": round_number,
                "derived_snapshot_id": self.snapshot.snapshot_id,
                "index_snapshot_id": indexed.snapshot_id,
                "embedding_identity": index.embedding_identity,
                "indexed_ids": [str(x.revision_id) for x in index.entries],
                "omitted_ids": omitted,
                "index_plan_id": plan.artifact_id,
                "projection": index.projection,
                "projection_version": index.projection_version,
                "dimensions": index.dimensions,
                "text_bytes": size,
                "pages": [x.artifact_id for x in pages],
            },
            (
                self.manifest.artifact_id,
                snapshot_artifact.artifact_id,
                *(x.artifact_id for x in pages),
            ),
        )
        self.index_ids.append(artifact.artifact_id)
        return index, artifact, snapshot_artifact

    async def selection(
        self, index: Index, phase: str, round_number: int, *, groups: dict[UUID, int] | None = None
    ) -> tuple[list[dict[str, Any]], KnowledgeArtifact]:
        remaining = max(0, self.policy.max_comparisons - self.comparisons)
        candidates: list[dict[str, Any]] = []
        comparisons = 0
        eligible = 0
        node_top: dict[UUID, list[dict[str, Any]]] = {}
        for left_index, left in enumerate(index.entries):
            for right in index.entries[left_index + 1 :]:
                if groups is not None and groups[left.revision_id] == groups[right.revision_id]:
                    continue
                eligible += 1
                if comparisons >= remaining:
                    continue
                if comparisons % 32 == 0:
                    self.clock()
                    await asyncio.sleep(0)
                score = max(
                    -1.0,
                    min(
                        1.0,
                        math.fsum(a * b for a, b in zip(left.vector, right.vector, strict=True)),
                    ),
                )
                comparisons += 1
                threshold = (
                    self.policy.effective_reduce_min_similarity()
                    if phase == "reduce"
                    else self.policy.effective_refine_cross_group_min_similarity()
                    if phase == "refine_cross_group"
                    else self.policy.min_similarity
                )
                if score < threshold:
                    continue
                pair = {
                    "left": str(left.revision_id),
                    "right": str(right.revision_id),
                    "similarity": score,
                }
                for rid in (left.revision_id, right.revision_id):
                    ranked = node_top.setdefault(rid, [])
                    ranked.append(pair)
                    ranked.sort(key=lambda x: (-x["similarity"], x["left"], x["right"]))
                    del ranked[
                        (
                            self.policy.cross_group_top_k
                            if groups is not None
                            else self.policy.top_k
                        ) :
                    ]
        unique = {(x["left"], x["right"]): x for values in node_top.values() for x in values}
        candidates = sorted(
            unique.values(), key=lambda x: (-x["similarity"], x["left"], x["right"])
        )
        limit = max(0, self.policy.max_pairs - self.selected_pairs)
        selected = candidates[:limit]
        unselected = len(candidates) - len(selected)
        self.comparisons += comparisons
        self.selected_pairs += len(selected)
        artifact = self.persist(
            "maintenance-selection",
            {
                "phase": phase,
                "round": round_number,
                "snapshot_id": index.snapshot.snapshot_id,
                "pairs": selected,
                "eligible_pairs": eligible,
                "comparisons": comparisons,
                "uncompared_pairs": eligible - comparisons,
                "unselected_neighbor_pairs": unselected,
                "method": "bounded cosine top-k per endpoint; no semantic equivalence claim",
            },
            (self.manifest.artifact_id, self.index_ids[-1]),
        )
        self.selection_ids.append(artifact.artifact_id)
        if eligible > comparisons or unselected:
            self.truncations.append(
                {
                    "phase": phase,
                    "round": round_number,
                    "reason": "pair_boundary",
                    "uncompared_pairs": eligible - comparisons,
                    "unselected_neighbor_pairs": unselected,
                }
            )
        return selected, artifact

    def parse(
        self, text: str, ids: tuple[UUID, ...], phase: str, candidate: UUID | None
    ) -> MutationProposal:
        raw = strict_json(text, 32768)
        require(
            type(raw) is dict
            and set(raw) <= {"action", "parent_ids", "text", "reason", "replacement_id"},
            "Invalid maintenance proposal fields",
        )
        require(
            {"action", "parent_ids", "reason"} <= set(raw), "Missing maintenance proposal fields"
        )
        require(
            type(raw["parent_ids"]) is list and all(type(x) is str for x in raw["parent_ids"]),
            "Invalid proposal parent IDs",
        )
        require(
            raw.get("replacement_id") is None or type(raw["replacement_id"]) is str,
            "Invalid replacement ID",
        )
        proposal = MutationProposal(
            action=raw["action"],
            parent_ids=tuple(UUID(x) for x in raw["parent_ids"]),
            reason=raw["reason"],
            text=raw.get("text"),
            replacement_id=UUID(raw["replacement_id"])
            if raw.get("replacement_id") is not None
            else None,
        )
        members = set(ids)
        require(set(proposal.parent_ids) <= members, "Proposal parent outside bounded group")
        require(
            proposal.replacement_id is None or proposal.replacement_id in members,
            "Replacement outside bounded group",
        )
        if phase in {"incremental", "admission"}:
            require(
                proposal.action in {"keep", "merge", "reject", "defer"},
                "Invalid incremental action",
            )
            require(candidate in proposal.parent_ids, "Incremental proposal omitted candidate")
            require(
                proposal.action == "merge" or proposal.parent_ids == (candidate,),
                "Incremental action must select only candidate",
            )
        elif phase == "reduce":
            require(
                proposal.action in {"keep", "merge", "retire", "defer"}, "Invalid reduction action"
            )
        else:
            require(
                proposal.action in {"keep", "merge", "refine", "retire", "defer"},
                "Invalid library refinement action",
            )
        return proposal

    async def unit(
        self,
        phase: str,
        round_number: int,
        ids: tuple[UUID, ...],
        kind: str,
        snapshot_artifact: KnowledgeArtifact,
        index_artifact: KnowledgeArtifact,
        neighbors: list[dict[str, Any]],
        *,
        candidate: UUID | None = None,
        reused: KnowledgeArtifact | None = None,
        direct_publish: bool = False,
        direct_reject_reason: str | None = None,
    ) -> KnowledgeArtifact:
        require(
            not (direct_publish and direct_reject_reason is not None),
            "Conflicting direct maintenance actions",
        )
        require(
            not direct_publish
            or (
                phase == "incremental"
                and candidate is not None
                and ids == (candidate,)
                and reused is None
            ),
            "Direct publication requires a lone incremental candidate",
        )
        require(
            direct_reject_reason is None
            or (
                phase == "incremental"
                and candidate is not None
                and ids == (candidate,)
                and reused is None
                and bool(direct_reject_reason.strip())
            ),
            "Direct rejection requires a lone incremental candidate",
        )
        self.clock()
        if len(self.units) >= self.policy.max_units:
            raise _Deferred("maintenance_unit_limit")
        snapshot = _load_snapshot(self.learning, snapshot_artifact.artifact_id)
        inputs: dict[str, object] = {
            "phase": phase,
            "snapshot_id": snapshot.snapshot_id,
            "items": [
                {
                    "revision_id": str(rid),
                    "experience_id": str(self.knowledge.revision(rid).experience_id),
                    "text": self.knowledge.revision(rid).text,
                    "state": "published"
                    if rid in {x.revision_id for x in snapshot.entries}
                    else "candidate",
                    **(
                        {
                            "parent_revision_ids": [
                                str(p) for p in self.knowledge.revision(rid).parent_revision_ids
                            ]
                        }
                        if kind == "modify_parent"
                        else {}
                    ),
                    **(
                        {
                            "text_utf8_sha256": sha256_text(self.knowledge.revision(rid).text),
                            "source_block": source_block(self.knowledge.revision(rid).text),
                        }
                        if isinstance(self.gate, ConservativeSemanticGate)
                        else {}
                    ),
                }
                for rid in ids
            ],
            "candidate_id": str(candidate) if candidate else None,
            "neighbors": neighbors,
            "targets": {"count": self.policy.target_count, "utf8_bytes": self.policy.target_bytes},
            "group_kind": kind,
            **({"maintenance_policy": self.prompt_binding} if self.prompt_binding else {}),
            **(
                {"source_block_header": SOURCE_BLOCK_HEADER}
                if isinstance(self.gate, ConservativeSemanticGate)
                else {}
            ),
        }
        input_bytes = len(canonical(inputs).encode())
        bounded_inputs: dict[str, object] = (
            inputs
            if input_bytes <= self.policy.max_input_bytes
            else {
                "phase": phase,
                "snapshot_id": snapshot.snapshot_id,
                "revision_ids": [str(x) for x in ids],
                "inputs_sha256": digest(inputs),
                "group_kind": kind,
                "candidate_id": str(candidate) if candidate else None,
                "input_bytes": input_bytes,
                "omitted_text_reason": "maintenance_input_limit",
            }
        )
        request = self.persist(
            "maintenance-unit-input",
            {
                "phase": phase,
                "round": round_number,
                "inputs": bounded_inputs,
                "reused_unit_id": reused.artifact_id if reused else None,
                **({"direct_publish": True} if direct_publish else {}),
                **({"direct_reject": True} if direct_reject_reason is not None else {}),
            },
            (self.manifest.artifact_id, snapshot_artifact.artifact_id, index_artifact.artifact_id),
        )
        unit_id = uuid5(self.operation_id, "unit/" + request.artifact_id)
        key = uuid5(unit_id, "result")
        saved = _saved(self.learning, key, "maintenance-unit", request.artifact_id)
        if saved is not None:
            self.record_unit(saved)
            return saved
        if input_bytes > self.policy.max_input_bytes:
            result = self.persist(
                "maintenance-unit",
                {
                    "phase": phase,
                    "status": "deferred",
                    "reason": "maintenance_input_limit",
                    "candidate_id": str(candidate) if candidate else None,
                    "revision_ids": [str(x) for x in ids],
                    "generation_id": None,
                    "mutation_id": None,
                    "proposal": None,
                },
                (request.artifact_id,),
            )
            self.learning.bind(key, result.artifact_id)
            self.record_unit(result)
            return result
        generated: KnowledgeArtifact | None
        if reused is None and direct_publish and candidate is not None:
            # XSkill adds without any model merge when no neighbor reaches the threshold.
            # This is only reached after a complete, untruncated neighborhood scan.
            generated = None
            proposal = MutationProposal(
                action="keep",
                parent_ids=(candidate,),
                reason="no_similar_neighbors_direct_publish",
            )
        elif reused is None and direct_reject_reason is not None and candidate is not None:
            generated = None
            proposal = MutationProposal(
                action="reject",
                parent_ids=(candidate,),
                reason=direct_reject_reason,
            )
        elif reused is None:
            try:
                generated = await self.executor.try_run(
                    uuid5(unit_id, "generation"),
                    "maintenance_" + phase,
                    inputs,
                    parents=(request.artifact_id,),
                    validator=_validate_proposal_shape,
                    validator_identity="maintenance-proposal-shape/v1",
                )
            except StoreError as error:
                if error.code != "generation_in_progress_or_interrupted":
                    raise
                raise _Deferred(error.code) from None
            outcome = _body(generated)
            if generated.kind == "generation-rejection" and outcome["status"] == "deferred":
                raise _Deferred(outcome["error_code"])
            try:
                proposal = self.parse(generated_text(generated), ids, phase, candidate)
            except (ContractError, ValueError):
                if generated.kind == "generation" and outcome["status"] == "succeeded":
                    self.executor.reject_result(generated, reason="invalid_maintenance_proposal")
                result = self.persist(
                    "maintenance-unit",
                    {
                        "phase": phase,
                        "status": "deferred",
                        "reason": "invalid_or_failed_generation",
                        "candidate_id": str(candidate) if candidate else None,
                        "revision_ids": [str(x) for x in ids],
                        "generation_id": generated.artifact_id,
                        "mutation_id": None,
                        "proposal": None,
                    },
                    (request.artifact_id, generated.artifact_id),
                )
                self.learning.bind(key, result.artifact_id)
                self.record_unit(result)
                return result
        else:
            old = _body(reused)
            generated = (
                self.learning.artifact(old["generation_id"])
                if old["generation_id"] is not None
                else None
            )
            proposal = from_data(old["proposal"], MutationProposal)
        required = set(proposal.parent_ids)
        if proposal.replacement_id is not None:
            required.add(proposal.replacement_id)
        frontier = list(required)
        while frontier:
            rid = frontier.pop()
            if rid in self.candidate_ids:
                for parent in self.knowledge.revision(rid).parent_revision_ids:
                    if parent not in required:
                        required.add(parent)
                        frontier.append(parent)
        # Mutation validates only this group's immutable dependency closure. The
        # full fixed snapshot remains in the request DAG, not in every envelope.
        mutation_snapshot = _snapshot(
            snapshot.store_id, tuple(x for x in snapshot.entries if x.revision_id in required)
        )
        self.clock()
        mutation = apply_mutation(
            self.knowledge,
            self.learning,
            uuid5(unit_id, "mutation"),
            proposal,
            snapshot=mutation_snapshot,
            candidate_ids=self.candidate_ids,
            candidate_expected=self.candidate_expected,
            created_at=self.created_at,
            gate=self.gate,
            capacity=self.policy.capacity,
            parents=(request.artifact_id, generated.artifact_id)
            if generated is not None
            else (request.artifact_id,),
            semantic_manifest_id=self.manifest.artifact_id
            if isinstance(self.gate, ConservativeSemanticGate)
            else None,
        )
        decision = _body(mutation)
        if (
            generated is not None
            and decision["status"] == "deferred"
            and (
                proposal.action in {"merge", "refine"}
                or (
                    isinstance(self.gate, SemanticMaintenanceGate)
                    and proposal.action == "keep"
                    and candidate is not None
                    and bool(self.knowledge.revision(candidate).parent_revision_ids)
                )
            )
            and decision["reason"] != "active_capacity_exceeded"
        ):
            self.executor.reject_result(generated, reason="maintenance_text_gate_rejected")
        result = self.persist(
            "maintenance-unit",
            {
                "phase": phase,
                "status": decision["status"],
                "reason": decision["reason"],
                "candidate_id": str(candidate) if candidate else None,
                "revision_ids": [str(x) for x in ids],
                "generation_id": generated.artifact_id if generated is not None else None,
                "mutation_id": mutation.artifact_id,
                "proposal": to_data(proposal),
            },
            (request.artifact_id, generated.artifact_id, mutation.artifact_id)
            if generated is not None
            else (request.artifact_id, mutation.artifact_id),
        )
        self.learning.bind(key, result.artifact_id)
        self.record_unit(result)
        return result

    async def incremental(self) -> None:
        if not self.policy.incremental:
            self.path_stops["incremental"] = "disabled"
            return
        for number, candidate in enumerate(self.requested_candidates):
            if str(candidate) in self.final_candidates:
                continue
            candidate_rev = self.knowledge.revision(candidate)
            # Before the execution profile existed, both neighborhood and lineage
            # scheduling used the same job version. A persisted unit is authoritative:
            # changing its route would strand an already paid generation reservation.
            prior_units = [
                item
                for item in self.learning.artifacts("maintenance-unit-input")
                if item.parents[:1] == (self.manifest.artifact_id,)
                and _body(item)["phase"] == "incremental"
                and _body(item)["round"] == number
                and _body(item)["inputs"]["candidate_id"] == str(candidate)
                and _body(item)["reused_unit_id"] is None
            ]
            prior_inputs = _body(prior_units[0])["inputs"] if prior_units else None
            prior_kind = prior_inputs["group_kind"] if prior_inputs else None
            prior_lineage_selection = any(
                item.parents[:1] == (self.manifest.artifact_id,)
                and _body(item)["phase"] == "incremental"
                and _body(item)["round"] == number
                and _body(item).get("candidate_id") == str(candidate)
                and _body(item)["method"] == "modify_parent_lineage_review"
                for item in self.learning.artifacts("maintenance-selection")
            )
            lineage = (
                prior_kind in {"modify_parent", "modify_parent_stale"}
                if prior_kind is not None
                else self.incremental_profile == INCREMENTAL_PROFILE
                or isinstance(self.policy, MaintenancePolicyV4)
                or prior_lineage_selection
            )
            if candidate_rev.parent_revision_ids and lineage:
                # Modify candidates target their own parent lineage directly (like XSkill
                # batch_merge) rather than pairing against unrelated library neighbors.
                published_ids = {x.revision_id for x in self.snapshot.entries}
                if prior_inputs and prior_kind == "modify_parent":
                    # Replay the original reviewed group, including its exact order.
                    prior_ids = (
                        [item["revision_id"] for item in prior_inputs["items"]]
                        if "items" in prior_inputs
                        else prior_inputs["revision_ids"]
                    )
                    ancestors = tuple(UUID(rid) for rid in prior_ids if rid != str(candidate))
                else:
                    ancestors = _candidate_non_candidate_ancestors(
                        self.knowledge,
                        candidate,
                        set(self.candidate_ids)
                        if prior_kind == "modify_parent_stale"
                        else set(self.candidate_ids) - published_ids,
                    )
                snapshot_artifact = _save_snapshot(
                    self.learning, self.snapshot, self.manifest.artifact_id
                )
                selection = self.persist(
                    "maintenance-selection",
                    {
                        "phase": "incremental",
                        "round": number,
                        "snapshot_id": self.snapshot.snapshot_id,
                        "candidate_id": str(candidate),
                        "pairs": [],
                        "eligible_pairs": 0,
                        "comparisons": 0,
                        "uncompared_pairs": 0,
                        "unselected_neighbor_pairs": 0,
                        "method": "modify_parent_lineage_review",
                    },
                    (self.manifest.artifact_id, snapshot_artifact.artifact_id),
                )
                self.selection_ids.append(selection.artifact_id)
                stale_states = {
                    self.knowledge.current(anc).state
                    for anc in ancestors
                    if anc not in published_ids
                } & {
                    PublicationState.SUPERSEDED,
                    PublicationState.RETIRED,
                    PublicationState.REJECTED,
                }
                if ancestors and all(anc in published_ids for anc in ancestors):
                    result = await self.unit(
                        "incremental",
                        number,
                        (candidate, *ancestors),
                        "modify_parent",
                        snapshot_artifact,
                        selection,
                        [],
                        candidate=candidate,
                    )
                elif stale_states:
                    reject_reason = (
                        "modify_parent_already_superseded"
                        if PublicationState.SUPERSEDED in stale_states
                        else "modify_parent_already_retired"
                        if PublicationState.RETIRED in stale_states
                        else "modify_parent_already_rejected"
                    )
                    result = await self.unit(
                        "incremental",
                        number,
                        (candidate,),
                        "modify_parent_stale",
                        snapshot_artifact,
                        selection,
                        [],
                        candidate=candidate,
                        direct_reject_reason=reject_reason,
                    )
                else:
                    result = await self.unit(
                        "incremental",
                        number,
                        (candidate, *ancestors),
                        "modify_parent",
                        snapshot_artifact,
                        selection,
                        [],
                        candidate=candidate,
                    )
                if _body(result)["reason"] == "active_capacity_exceeded":
                    self.pending_admissions.append(result)
                continue
            index, index_artifact, snapshot_artifact = await self.index("incremental", number)
            neighbors: list[dict[str, Any]] = []
            compared = 0
            unselected = 0
            if index.entries:
                vector = (await self.embedding.embed((self.knowledge.revision(candidate).text,)))[0]
                norm = math.hypot(*vector)
                vector = tuple(x / norm for x in vector)
                available = max(0, self.policy.max_comparisons - self.comparisons)
                for entry in index.entries[:available]:
                    if compared % 32 == 0:
                        self.clock()
                        await asyncio.sleep(0)
                    score = max(
                        -1.0,
                        min(
                            1.0, math.fsum(a * b for a, b in zip(vector, entry.vector, strict=True))
                        ),
                    )
                    self.comparisons += 1
                    compared += 1
                    if score >= self.policy.effective_incremental_min_similarity():
                        neighbors.append(
                            {
                                "left": str(candidate),
                                "right": str(entry.revision_id),
                                "similarity": score,
                            }
                        )
                neighbors.sort(key=lambda x: (-x["similarity"], x["right"]))
                selected = neighbors[
                    : min(self.policy.top_k, max(0, self.policy.max_pairs - self.selected_pairs))
                ]
                unselected = min(self.policy.top_k, len(neighbors)) - len(selected)
                self.selected_pairs += len(selected)
                if available < len(index.entries) or len(selected) < min(
                    self.policy.top_k, len(neighbors)
                ):
                    self.truncations.append(
                        {
                            "phase": "incremental",
                            "reason": "pair_boundary",
                            "candidate_id": str(candidate),
                            "uncompared_pairs": max(0, len(index.entries) - available),
                        }
                    )
                neighbors = selected
            selection = self.persist(
                "maintenance-selection",
                {
                    "phase": "incremental",
                    "round": number,
                    "snapshot_id": index.snapshot.snapshot_id,
                    "candidate_id": str(candidate),
                    "pairs": neighbors,
                    "eligible_pairs": len(index.entries),
                    "comparisons": compared,
                    "uncompared_pairs": len(index.entries) - compared,
                    "unselected_neighbor_pairs": unselected,
                    "method": "bounded candidate cosine top-k",
                },
                (self.manifest.artifact_id, index_artifact.artifact_id),
            )
            self.selection_ids.append(selection.artifact_id)
            ids = (candidate, *(UUID(x["right"]) for x in neighbors))
            # Only a complete scan can prove that no neighbor exists; any index, comparison
            # or pair boundary keeps the original reviewed model path.
            complete_scan = (
                not _body(index_artifact)["omitted_ids"]
                and compared == len(index.entries)
                and unselected == 0
            )
            result = await self.unit(
                "incremental",
                number,
                ids,
                "candidate",
                snapshot_artifact,
                index_artifact,
                neighbors,
                candidate=candidate,
                direct_publish=(
                    self.policy.effective_incremental_publish_without_neighbors()
                    and not neighbors
                    and complete_scan
                ),
            )
            if _body(result)["reason"] == "active_capacity_exceeded":
                self.pending_admissions.append(result)
        self.path_stops["incremental"] = "reviewed_bounded_neighbors"

    def reduction_needed(self) -> bool:
        # Scheduling replays from the frozen set and this job's receipts. A live
        # measurement here would skip earlier commits when resuming a later phase.
        actual = _metrics(self.knowledge, self.snapshot)
        live = _metrics(self.knowledge, self.knowledge.capture())
        committed = _metrics(self.knowledge, self.committed_snapshot)
        # Exclude this job's known future replay effects when measuring external
        # capacity pressure. External text is never added to selection inputs.
        actual = {key: value + max(0, live[key] - committed[key]) for key, value in actual.items()}
        if self.policy.target_count is not None and actual["count"] > self.policy.target_count:
            return True
        if self.policy.target_bytes is not None and actual["utf8_bytes"] > self.policy.target_bytes:
            return True
        if self.policy.capacity is None:
            return False
        capacity = to_data(self.policy.capacity)
        count_need = 0
        bytes_need = 0
        for pending in self.pending_admissions:
            body = _body(pending)
            if body["candidate_id"] in self.final_candidates:
                continue
            proposal = from_data(body["proposal"], MutationProposal)
            text = (
                proposal.text
                if proposal.text is not None
                else self.knowledge.revision(UUID(body["candidate_id"])).text
            )
            published = {x.revision_id for x in self.snapshot.entries}
            consumed_ids = list(proposal.parent_ids)
            if proposal.action == "keep" and body.get("candidate_id"):
                cand_id = UUID(body["candidate_id"])
                if self.knowledge.revision(cand_id).parent_revision_ids:
                    consumed_ids.extend(
                        _candidate_non_candidate_ancestors(
                            self.knowledge, cand_id, set(self.candidate_ids) - published
                        )
                    )
            consumed = [
                self.knowledge.revision(rid)
                for rid in dict.fromkeys(consumed_ids)
                if rid in published
            ]
            count_need += max(0, 1 - len(consumed))
            bytes_need += max(0, len(text.encode()) - sum(len(x.text.encode()) for x in consumed))
        return (
            capacity["max_entries"] is not None
            and actual["count"] + count_need > capacity["max_entries"]
            or capacity["max_text_bytes"] is not None
            and actual["utf8_bytes"] + bytes_need > capacity["max_text_bytes"]
        )

    async def reduce(self) -> None:
        if not self.policy.reduce:
            self.path_stops["reduce"] = "disabled"
            return
        for round_number in range(self.policy.effective_reduce_max_rounds()):
            if not self.reduction_needed():
                self.path_stops["reduce"] = "target_or_admission_space_reached"
                return
            initial_id = self.snapshot.snapshot_id
            index, index_artifact, snapshot_artifact = await self.index("reduce", round_number)
            pairs, selection = await self.selection(index, "reduce", round_number)
            for pair in pairs:
                if not self.reduction_needed():
                    break
                ids = (UUID(pair["left"]), UUID(pair["right"]))
                if not set(ids) <= {x.revision_id for x in self.snapshot.entries}:
                    continue  # Overlapping parents are reconsidered from the next derived index.
                await self.unit(
                    "reduce", round_number, ids, "pair", snapshot_artifact, index_artifact, [pair]
                )
            self.latest = self.persist(
                "maintenance-round",
                {
                    "phase": "reduce",
                    "round": round_number,
                    "snapshot_id": self.snapshot.snapshot_id,
                },
                (self.latest.artifact_id, selection.artifact_id),
            )
            if self.snapshot.snapshot_id == initial_id:
                self.path_stops["reduce"] = "no_acceptable_progress"
                return
        self.path_stops["reduce"] = (
            "round_limit" if self.reduction_needed() else "target_or_admission_space_reached"
        )

    async def admit(self, *, after_refine: bool = False) -> None:
        for number, pending in enumerate(self.pending_admissions):
            body = _body(pending)
            candidate = UUID(body["candidate_id"])
            if str(candidate) in self.final_candidates:
                continue
            if self.snapshot.snapshot_id == self.initial.snapshot_id:
                continue
            proposal = from_data(body["proposal"], MutationProposal)
            snapshot_artifact = _save_snapshot(
                self.learning, self.snapshot, self.manifest.artifact_id
            )
            # Admission reuses the exact earlier proposal; no embedding or model is needed.
            evidence = self.persist(
                "maintenance-admission",
                {"source_unit_id": pending.artifact_id},
                (self.manifest.artifact_id, pending.artifact_id, snapshot_artifact.artifact_id),
            )
            await self.unit(
                "admission",
                number + (128 if after_refine else 0),
                proposal.parent_ids,
                "candidate",
                snapshot_artifact,
                evidence,
                [],
                candidate=candidate,
                reused=pending,
            )

    async def refine(self) -> None:
        if not self.policy.refine or not self.trigger.refine_due:
            self.path_stops["refine"] = "disabled" if not self.policy.refine else "trigger_not_due"
            return
        for round_number in range(self.policy.effective_refine_max_rounds()):
            initial_id = self.snapshot.snapshot_id
            # XSkill skips a small library before any model work. Check before indexing so
            # no refine embeddings are spent; this is a normal, complete stop. Preserve legacy
            # indexing behavior when effective_refine_min_entries() == 1.
            if self.policy.effective_refine_min_entries() > 1:
                if not self.snapshot.entries:
                    self.path_stops["refine"] = "empty_library"
                    return
                if len(self.snapshot.entries) < self.policy.effective_refine_min_entries():
                    self.path_stops["refine"] = "below_min_entries"
                    return
            index, index_artifact, snapshot_artifact = await self.index("refine", round_number)
            members = tuple(x.revision_id for x in index.entries)
            if not members:
                self.path_stops["refine"] = "empty_library"
                return
            if len(self.snapshot.entries) <= self.policy.small_library_size:
                groups: list[tuple[str, tuple[UUID, ...], list[dict[str, Any]]]]
                groups = [("whole", members, [])]
            else:
                partition = [
                    members[i : i + self.policy.group_size]
                    for i in range(0, len(members), self.policy.group_size)
                ]
                groups = [("partition", ids, []) for ids in partition]
                if self.policy.cross_group_top_k:
                    group_of = {rid: i for i, group in enumerate(partition) for rid in group}
                    pairs, _ = await self.selection(
                        index, "refine_cross_group", round_number, groups=group_of
                    )
                    groups.extend(
                        ("cross_group", (UUID(x["left"]), UUID(x["right"])), [x]) for x in pairs
                    )
            planned = [
                digest(
                    {
                        "snapshot": self.snapshot.snapshot_id,
                        "round": round_number,
                        "kind": kind,
                        "ids": [str(x) for x in ids],
                    }
                )
                for kind, ids, _ in groups
            ]
            self.refine_planned_groups += len(groups)
            self.persist(
                "maintenance-refine-plan",
                {
                    "round": round_number,
                    "snapshot_id": self.snapshot.snapshot_id,
                    "groups": [
                        {"group_id": gid, "kind": kind, "revision_ids": [str(x) for x in ids]}
                        for gid, (kind, ids, _) in zip(planned, groups, strict=True)
                    ],
                },
                (self.manifest.artifact_id, index_artifact.artifact_id),
            )
            for position, (kind, ids, neighbors) in enumerate(groups):
                if self.groups >= self.policy.max_groups:
                    self.unprocessed_group_ids.extend(planned[position:])
                    self.truncations.append(
                        {
                            "phase": "refine",
                            "reason": "group_boundary",
                            "unprocessed_group_count": len(groups) - position,
                        }
                    )
                    self.path_stops["refine"] = "group_limit"
                    return
                if not set(ids) <= {x.revision_id for x in self.snapshot.entries}:
                    self.unprocessed_group_ids.append(planned[position])
                    continue
                self.groups += 1
                result = await self.unit(
                    "refine", round_number, ids, kind, snapshot_artifact, index_artifact, neighbors
                )
                self.refine_processed_groups += 1
                if _body(result)["status"] in {"committed", "kept"}:
                    self.refine_covered.update(ids)
            if self.snapshot.snapshot_id == initial_id:
                self.path_stops["refine"] = "reviewed_without_change"
                return
        self.path_stops["refine"] = "round_limit"

    async def run(self) -> None:
        await self.incremental()
        await self.reduce()
        await self.admit()
        await self.refine()
        await self.admit(after_refine=True)

    def report(self, stop: str | None) -> KnowledgeArtifact:
        live = self.knowledge.capture()
        before, after = _metrics(self.knowledge, self.initial), _metrics(self.knowledge, live)
        derived = _metrics(self.knowledge, self.snapshot)
        excess = {
            "count": max(0, after["count"] - self.policy.target_count)
            if self.policy.target_count is not None
            else None,
            "utf8_bytes": max(0, after["utf8_bytes"] - self.policy.target_bytes)
            if self.policy.target_bytes is not None
            else None,
        }
        soft_target_reached = all(value in {None, 0} for value in excess.values())
        capacity_excess = {
            "count": max(0, after["count"] - self.policy.capacity.max_entries)
            if self.policy.capacity is not None and self.policy.capacity.max_entries is not None
            else None,
            "utf8_bytes": max(0, after["utf8_bytes"] - self.policy.capacity.max_text_bytes)
            if self.policy.capacity is not None and self.policy.capacity.max_text_bytes is not None
            else None,
        }
        capacity_compliant = (
            all(value in {None, 0} for value in capacity_excess.values())
            if self.policy.capacity is not None
            else None
        )
        target_reached = soft_target_reached and capacity_compliant is not False
        pending_candidates = [
            str(x) for x in self.requested_candidates if str(x) not in self.final_candidates
        ]
        unresolved = [
            x.artifact_id for x in self.units if _body(x)["status"] in {"deferred", "stale"}
        ]
        actionable_unresolved = [
            x
            for x in unresolved
            if _body(self.learning.artifact(x)).get("candidate_id") not in self.final_candidates
        ]
        enabled_pending = bool(pending_candidates and self.policy.incremental)
        incomplete = bool(
            enabled_pending
            or actionable_unresolved
            or self.truncations
            or self.unprocessed_group_ids
            or not target_reached
            or "round_limit" in self.path_stops.values()
        )
        status = "deferred" if stop else "partial" if incomplete else "completed"
        counters = dict.fromkeys(
            ("merged", "refined", "retired", "published", "rejected", "kept", "deferred", "stale"),
            0,
        )
        generation_ids = []
        mutation_ids = []
        for result in self.units:
            body = _body(result)
            if body.get("generation_id"):
                generation_ids.append(body["generation_id"])
            if body.get("mutation_id"):
                mutation_ids.append(body["mutation_id"])
            action = body["proposal"]["action"] if body.get("proposal") else None
            if body["status"] == "committed":
                counters[
                    {"merge": "merged", "refine": "refined", "retire": "retired"}.get(
                        str(action), "published"
                    )
                ] += 1
            elif body["status"] in counters:
                counters[body["status"]] += 1
        final_snapshot = _save_snapshot(self.learning, self.snapshot, self.latest.artifact_id)
        report = self.persist(
            "maintenance-report",
            {
                "version": VERSION,
                "job_id": str(self.operation_id),
                "status": status,
                "stop_reason": stop,
                "before": before,
                "after": after,
                "derived_after": derived,
                "target_reached": target_reached,
                "soft_target_reached": soft_target_reached,
                "capacity_compliant": capacity_compliant,
                "capacity_excess": capacity_excess,
                "excess": excess,
                "counters": counters,
                "initial_snapshot_id": self.initial.snapshot_id,
                "final_snapshot_id": self.snapshot.snapshot_id,
                "final_snapshot_artifact_id": final_snapshot.artifact_id,
                "live_snapshot_id": live.snapshot_id,
                "external_change_detected": live.snapshot_id != self.snapshot.snapshot_id,
                "coverage": {
                    "requested_candidate_ids": [str(x) for x in self.requested_candidates],
                    "candidate_outcomes": self.final_candidates,
                    "unprocessed_candidate_ids": pending_candidates,
                    "refine_reviewed_ids": sorted(str(x) for x in self.refine_covered),
                    "refine_planned_groups": self.refine_planned_groups,
                    "refine_processed_groups": self.refine_processed_groups,
                    "unprocessed_group_ids": self.unprocessed_group_ids,
                    "truncations": self.truncations,
                    "unresolved_unit_ids": actionable_unresolved,
                    "path_stops": self.path_stops,
                    "pending_paths": [
                        name
                        for name, enabled in (
                            ("incremental", self.policy.incremental),
                            ("reduce", self.policy.reduce),
                            ("refine", self.policy.refine and self.trigger.refine_due),
                        )
                        if enabled and name not in self.path_stops
                    ],
                },
                "resource_usage": {
                    "comparisons": self.comparisons,
                    "selected_pairs": self.selected_pairs,
                    "groups": self.groups,
                    "units": len(self.units),
                    "wall_seconds": max(0.0, time.time() - _body(self.manifest)["started_epoch"]),
                },
                "model_usage": self.executor.scope.usage(),
                "embedding_usage": self.embedding.usage(),
                "generation_ids": list(dict.fromkeys(generation_ids)),
                "mutation_ids": mutation_ids,
                "index_ids": list(dict.fromkeys(self.index_ids)),
                "selection_ids": self.selection_ids,
                "snapshot_ids": list(dict.fromkeys(self.snapshot_ids)),
                "history": self.knowledge.statistics(),
                "history_before": {
                    "knowledge": _body(self.manifest)["initial_knowledge_statistics"],
                    "learning": _body(self.manifest)["initial_learning_statistics"],
                },
                "history_after": {
                    "knowledge": self.knowledge.statistics(),
                    "learning": self.learning.statistics(),
                },
                "history_measurement": "After values are observed immediately before writing this report; the report itself and its final binding are excluded.",
                "semantic_quality_verified": False,
                **(
                    {
                        "semantic_review": _semantic_review_summary(
                            self.learning, self.manifest, self.gate
                        )
                    }
                    if isinstance(self.gate, ConservativeSemanticGate)
                    else {}
                ),
                "recovery": (
                    "After the prior worker stops, authorize-learning-retry may permit another "
                    "generation or embedding attempt within this operation's remaining attempts "
                    "and budgets. Preserve the original logical operation and parent attempt. "
                    "Unknown costs remain reserved; authorization does not replenish budgets "
                    "or extend the original job deadline. Wall time includes pauses."
                    if self.executor.retry_policy is not None
                    else "Resume this operation after an explicit ancestor budget grant. Pending embedding calls require explicit resolution after the worker stops; only a new job may retry a resolved unknown request. Wall time includes pauses."
                ),
            },
            (
                self.manifest.artifact_id,
                self.latest.artifact_id,
                final_snapshot.artifact_id,
                self.executor.scope.artifact.artifact_id,
            )
            if self.latest != self.manifest
            else (
                self.manifest.artifact_id,
                final_snapshot.artifact_id,
                self.executor.scope.artifact.artifact_id,
            ),
        )
        if stop is None:
            self.learning.bind(uuid5(self.operation_id, "maintenance/result"), report.artifact_id)
        return report


async def maintain(
    knowledge: KnowledgeStore,
    learning: LearningStore,
    operation_id: UUID,
    *,
    executor: TextExecutor,
    embedding: EmbeddingGateway,
    candidate_ids: tuple[UUID, ...] = (),
    created_at: datetime,
    policy: MaintenancePolicy | None = None,
    gate: TextGatePolicy | None = None,
    trigger: MaintenanceTrigger | None = None,
    prompt_profile: str | None = None,
) -> KnowledgeArtifact:
    """Run a serial, resumable job; another library can run its own job concurrently."""
    require(
        isinstance(operation_id, UUID) and operation_id.int != 0, "Invalid maintenance identity"
    )
    require(
        learning.knowledge_store_id == knowledge.store_id and executor.store is learning,
        "Foreign maintenance store",
    )
    require(created_at.utcoffset() is not None, "Timezone-aware maintenance timestamp required")
    require(
        type(candidate_ids) is tuple
        and len(candidate_ids) <= 128
        and len(set(candidate_ids)) == len(candidate_ids)
        and all(isinstance(x, UUID) and x.int for x in candidate_ids),
        "Maintenance candidate input limit",
    )
    policy, gate, trigger = (
        decode_maintenance_policy(to_data(policy or MaintenancePolicy())),
        decode_text_gate(to_data(gate or TextGatePolicy())),
        from_data(to_data(trigger or MaintenanceTrigger()), MaintenanceTrigger),
    )
    prompt_binding = maintenance_binding(prompt_profile, gate if prompt_profile else None)
    if isinstance(gate, ConservativeSemanticGate):
        require(
            prompt_profile == SEMANTIC_PUBLICATION_PROFILE,
            "Conservative gate requires source-preserving maintenance prompts",
        )
    for operation in MAINTENANCE_PROMPTS:
        gateway = executor.gateway_for(operation)
        binding_method = getattr(gateway, "maintenance_binding", None)
        actual = binding_method() if callable(binding_method) else None
        require(actual == prompt_binding, "Maintenance gateway policy binding mismatch")
    previous_input = learning.binding(uuid5(operation_id, "maintenance/input"))
    if previous_input is None:
        # put(request) may commit immediately before its binding is interrupted.
        unbound_inputs = [
            item
            for item in learning.artifacts("maintenance-input")
            if _body(item).get("job_id") == str(operation_id)
        ]
        require(len(unbound_inputs) <= 1, "Ambiguous maintenance input")
        previous_input = unbound_inputs[0] if unbound_inputs else None
    incremental_profile = (
        _body(previous_input).get("incremental_profile")
        if previous_input is not None
        else INCREMENTAL_PROFILE
    )
    require(
        incremental_profile in {None, INCREMENTAL_PROFILE},
        "Unknown maintenance incremental execution profile",
    )
    request = make_artifact(
        "maintenance-input",
        {
            "version": VERSION,
            **({"incremental_profile": incremental_profile} if incremental_profile else {}),
            "job_id": str(operation_id),
            "knowledge_store_id": str(knowledge.store_id),
            "candidate_ids": [str(x) for x in candidate_ids],
            "created_at": created_at.isoformat(),
            "policy": to_data(policy),
            "gate": to_data(gate),
            "trigger": to_data(trigger),
            "generator": executor.identity,
            "scope_id": str(executor.scope.scope_id),
            "embedding_identity": embedding.identity,
            "embedding_dimensions": embedding.dimensions,
            "prompt_version": maintenance_prompt_version(prompt_binding)
            if prompt_binding
            else MAINTENANCE_PROMPT_VERSION,
            "prompt_sha256": digest(
                {
                    operation: gateway_prompt_text(executor.gateway_for(operation), operation)
                    for operation in MAINTENANCE_PROMPTS
                }
            )
            if prompt_binding
            else digest(MAINTENANCE_PROMPTS),
            **({"maintenance_prompt_policy": prompt_binding} if prompt_binding else {}),
        },
    )
    if previous_input is not None and previous_input != request:
        raise StoreError("binding_conflict")
    with _LOCK:
        if knowledge.store_id in _ACTIVE_LIBRARIES:
            raise StoreError("maintenance_busy")
        _ACTIVE_LIBRARIES.add(knowledge.store_id)
    try:
        learning.put(request)
        learning.bind(uuid5(operation_id, "maintenance/input"), request.artifact_id)
        saved = learning.binding(uuid5(operation_id, "maintenance/result"))
        if saved is not None:
            return saved
        for prior in learning.artifacts("maintenance-report"):
            prior_body = _body(prior)
            if prior_body["job_id"] == str(operation_id) and prior_body["status"] != "deferred":
                learning.bind(uuid5(operation_id, "maintenance/result"), prior.artifact_id)
                return prior
        manifest = _fixed_manifest(
            knowledge, learning, operation_id, request, candidate_ids, policy
        )
        job = _Job(
            knowledge,
            learning,
            operation_id,
            manifest,
            executor,
            embedding,
            candidate_ids,
            created_at,
            policy,
            gate,
            trigger,
        )
        job.restore_local()
        stop = None
        try:
            remaining = job.clock()
            prior_snapshot, prior_units = job.committed_snapshot, job.known_unit_ids
            # Re-run the fixed schedule to restore its exact counters and pending
            # plans, while retaining a complete committed view for live pressure.
            job = _Job(
                knowledge,
                learning,
                operation_id,
                manifest,
                executor,
                embedding,
                candidate_ids,
                created_at,
                policy,
                gate,
                trigger,
            )
            job.committed_snapshot, job.known_unit_ids = prior_snapshot, set(prior_units)
            deadline = asyncio.timeout(remaining)
            async with deadline:
                await job.run()
            if deadline.expired():
                stop = "maintenance_time_exhausted"
        except TimeoutError:
            stop = "maintenance_time_exhausted"
        except (_Deferred, EmbeddingError) as error:
            stop = error.code
        if stop is not None:
            job.restore_local()
        return job.report(stop)
    finally:
        with _LOCK:
            _ACTIVE_LIBRARIES.discard(knowledge.store_id)
