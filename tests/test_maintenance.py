"""Three real maintenance paths, bounded coverage and durable recovery boundaries."""

import asyncio
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4, uuid5

import pytest

import insrc.learning.maintenance as module
from insrc.domain.codec import ContractError, strict_json
from insrc.domain.model_io import ModelUsage
from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import (
    ActiveCapacity,
    ExpectedTransition,
    ExperienceRevision,
    KnowledgeCommand,
    MutationKind,
    Producer,
    PublicationState,
    canonical,
)
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import KnowledgeArtifact
from insrc.learning.generation import GenerationBudget, TextExecutor, TextReply
from insrc.learning.maintenance import MaintenancePolicy, MaintenanceTrigger, maintain
from insrc.learning.mutation import TextGatePolicy
from insrc.learning.store import LearningStore

NOW = datetime(2026, 11, 24, tzinfo=UTC)
SCOPE = UUID("10000000-0000-4000-8000-000000000010")


def body(artifact: KnowledgeArtifact) -> dict[str, Any]:
    result: dict[str, Any] = strict_json(artifact.body_json)
    return result


@pytest.fixture
def stores(tmp_path: Path) -> Iterator[tuple[KnowledgeStore, LearningStore]]:
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        with LearningStore(tmp_path / "learning", knowledge.store_id) as learning:
            yield knowledge, learning


def seed(
    knowledge: KnowledgeStore, texts: tuple[str, ...], published: int
) -> tuple[ExperienceRevision, ...]:
    operation = uuid4()
    revisions = tuple(
        ExperienceRevision(
            experience_id=uuid5(operation, f"experience/{i}"),
            revision_id=uuid5(operation, f"revision/{i}"),
            parent_revision_ids=(),
            source_event_refs=(uuid5(operation, f"source/{i}"),),
            import_sources=(),
            producer=Producer(kind="maintenance-test", version="1"),
            text=text,
            created_at=NOW,
        )
        for i, text in enumerate(texts)
    )
    created = knowledge.execute(
        KnowledgeCommand(
            operation_id=operation,
            kind=MutationKind.CREATE,
            revisions=revisions,
            created_at=NOW,
            decision_ref="fixture",
            reason="Fixture input.",
        )
    )
    tokens = {x.revision_id: x.transition_id for x in created.transitions}
    for item in revisions[:published]:
        knowledge.execute(
            KnowledgeCommand(
                operation_id=uuid5(operation, "publish/" + str(item.revision_id)),
                kind=MutationKind.PUBLISH,
                expected=(
                    ExpectedTransition(
                        revision_id=item.revision_id, transition_id=tokens[item.revision_id]
                    ),
                ),
                created_at=NOW,
                decision_ref="fixture",
                reason="Fixture publication.",
            )
        )
    return revisions


class Embedding:
    identity = "fixture/maintenance-all-neighbors/v1"
    dimensions = 2

    def __init__(self) -> None:
        self.calls = 0

    async def embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        self.calls += 1
        await asyncio.sleep(0)
        return tuple((1.0, 0.0) for _ in texts)


class Gateway:
    identity = "fixture/maintenance-proposals/v1"
    max_output_tokens = 1024

    def __init__(self, respond: Callable[[dict[str, Any]], dict[str, Any]] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.respond = respond or self.default

    @staticmethod
    def default(data: dict[str, Any]) -> dict[str, Any]:
        items = data["items"]
        result: dict[str, Any] = {
            "action": "keep",
            "parent_ids": [items[0]["revision_id"]],
            "reason": "Retain supported text.",
        }
        if data["phase"] == "incremental":
            result["parent_ids"] = [data["candidate_id"]]
        elif data["phase"] == "reduce" and len(items) == 2 and items[0]["text"] == items[1]["text"]:
            result.update(
                action="merge", parent_ids=[x["revision_id"] for x in items], text=items[0]["text"]
            )
        elif data["phase"] == "refine":
            for item in items:
                lines = item["text"].splitlines()
                unique = list(dict.fromkeys(lines))
                if len(unique) < len(lines):
                    result.update(
                        action="refine", parent_ids=[item["revision_id"]], text="\n".join(unique)
                    )
                    break
        return result

    async def generate(self, operation: str, inputs_json: str) -> TextReply:
        await asyncio.sleep(0)
        data = strict_json(inputs_json)
        assert operation == "maintenance_" + data["phase"]
        self.calls.append(data)
        return TextReply(
            status="succeeded",
            text=canonical(self.respond(data)),
            may_have_been_sent=True,
            usage=ModelUsage(input_tokens=7, output_tokens=11, total_tokens=18),
        )


def execute(
    stores: tuple[KnowledgeStore, LearningStore],
    *,
    operation: UUID | None = None,
    gateway: Gateway | None = None,
    embedding: Embedding | None = None,
    candidates: tuple[UUID, ...] = (),
    policy: MaintenancePolicy | None = None,
    budget: GenerationBudget | None = None,
    trigger: MaintenanceTrigger | None = None,
) -> KnowledgeArtifact:
    knowledge, learning = stores
    return asyncio.run(
        maintain(
            knowledge,
            learning,
            operation or uuid4(),
            executor=TextExecutor(
                learning,
                gateway or Gateway(),
                SCOPE,
                budget or GenerationBudget(max_calls=32, max_reserved_output_tokens=65536),
            ),
            embedding=embedding or Embedding(),
            candidate_ids=candidates,
            created_at=NOW,
            policy=policy or MaintenancePolicy(refine=False),
            gate=TextGatePolicy(),
            trigger=trigger or MaintenanceTrigger(),
        )
    )


def test_incremental_keep_and_completed_reopen_are_zero_call(tmp_path: Path) -> None:
    operation = uuid4()
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        with LearningStore(tmp_path / "learning", knowledge.store_id) as learning:
            candidate = seed(knowledge, ("When counting, inspect all regions.",), 0)[0]
            gateway, embedding = Gateway(), Embedding()
            result = execute(
                (knowledge, learning),
                operation=operation,
                gateway=gateway,
                embedding=embedding,
                candidates=(candidate.revision_id,),
            )
            report = body(result)
            assert report["status"] == "completed" and report["after"]["count"] == 1
            assert report["counters"]["published"] == 1 and len(gateway.calls) == 1
            assert embedding.calls == 0
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        with LearningStore(tmp_path / "learning", knowledge.store_id) as learning:
            gateway, embedding = Gateway(), Embedding()
            again = execute(
                (knowledge, learning),
                operation=operation,
                gateway=gateway,
                embedding=embedding,
                candidates=(candidate.revision_id,),
            )
            assert again == result and not gateway.calls and embedding.calls == 0


def test_incremental_merge_consumes_candidate_and_published_atomically(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, _ = stores
    old, candidate = seed(knowledge, ("If blurry, zoom.\nIf still unclear, abstain.",) * 2, 1)

    def merge(data: dict[str, Any]) -> dict[str, Any]:
        return {
            "action": "merge",
            "parent_ids": [x["revision_id"] for x in data["items"]],
            "text": data["items"][0]["text"],
            "reason": "Exact duplicate conditions.",
        }

    result = execute(
        stores,
        gateway=Gateway(merge),
        candidates=(candidate.revision_id,),
        policy=MaintenancePolicy(
            reduce=False, refine=False, capacity=ActiveCapacity(max_entries=1)
        ),
    )
    assert body(result)["after"]["count"] == 1 and body(result)["counters"]["merged"] == 1
    assert knowledge.current(old.revision_id).state == PublicationState.SUPERSEDED
    assert knowledge.current(candidate.revision_id).state == PublicationState.SUPERSEDED
    replacement = knowledge.published()[0]
    assert replacement.experience_id not in {old.experience_id, candidate.experience_id}
    assert set(replacement.parent_revision_ids) == {old.revision_id, candidate.revision_id}


@pytest.mark.parametrize(
    "action,state", [("reject", PublicationState.REJECTED), ("defer", PublicationState.CANDIDATE)]
)
def test_incremental_reject_and_defer_are_explicit(
    stores: tuple[KnowledgeStore, LearningStore], action: str, state: PublicationState
) -> None:
    knowledge, _ = stores
    old, candidate = seed(knowledge, ("Keep rare exception.", "Unverified suggestion."), 1)
    gateway = Gateway(
        lambda data: {
            "action": action,
            "parent_ids": [data["candidate_id"]],
            "reason": "Insufficient evidence.",
        }
    )
    report = body(execute(stores, gateway=gateway, candidates=(candidate.revision_id,)))
    assert knowledge.current(candidate.revision_id).state == state
    assert knowledge.current(old.revision_id).state == PublicationState.PUBLISHED
    assert report["counters"]["rejected" if action == "reject" else "deferred"] == 1


def test_old_old_reduce_with_no_candidates(stores: tuple[KnowledgeStore, LearningStore]) -> None:
    knowledge, _ = stores
    old = seed(knowledge, ("When counting, inspect every region.\nExclude reflections.",) * 2, 2)
    gateway = Gateway()
    report = body(
        execute(
            stores,
            gateway=gateway,
            policy=MaintenancePolicy(incremental=False, refine=False, target_count=1),
        )
    )
    assert report["target_reached"] and report["counters"]["merged"] == 1
    assert report["after"]["count"] == 1 and len(gateway.calls) == 1
    assert all(knowledge.current(x.revision_id).state == PublicationState.SUPERSEDED for x in old)
    assert report["history"]["revisions"] == 3


def test_no_acceptable_reduce_reports_unmet_target_without_deleting_rare_text(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, _ = stores
    seed(
        knowledge,
        ("If label unreadable, report uncertainty.", "If chart rotated, inspect its axis."),
        2,
    )
    report = body(
        execute(stores, policy=MaintenancePolicy(incremental=False, refine=False, target_count=1))
    )
    assert report["status"] == "partial" and not report["target_reached"]
    assert report["excess"]["count"] == 1 and report["counters"]["retired"] == 0
    assert report["coverage"]["path_stops"]["reduce"] == "no_acceptable_progress"


def test_hard_capacity_frees_room_then_readmits_without_new_model_call(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, _ = stores
    _, _, candidate = seed(
        knowledge,
        (
            "If repeated, keep one exact copy.",
            "If repeated, keep one exact copy.",
            "If axis rotated, inspect orientation.",
        ),
        2,
    )
    gateway = Gateway()
    report = body(
        execute(
            stores,
            gateway=gateway,
            candidates=(candidate.revision_id,),
            policy=MaintenancePolicy(refine=False, capacity=ActiveCapacity(max_entries=2)),
        )
    )
    assert report["after"]["count"] == 2 and report["counters"]["merged"] == 1
    assert knowledge.current(candidate.revision_id).state == PublicationState.PUBLISHED
    assert [x["phase"] for x in gateway.calls] == ["incremental", "reduce"]
    assert not report["coverage"]["unprocessed_candidate_ids"]


def test_refine_can_free_byte_capacity_for_final_readmission(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, _ = stores
    line = "When counting, examine every region."
    original, candidate = seed(knowledge, (line + "\n" + line, "Read the axis."), 1)
    gateway = Gateway()
    policy = MaintenancePolicy(
        reduce=False, capacity=ActiveCapacity(max_text_bytes=len(original.text.encode()))
    )
    report = body(
        execute(stores, gateway=gateway, candidates=(candidate.revision_id,), policy=policy)
    )
    assert knowledge.current(candidate.revision_id).state == PublicationState.PUBLISHED
    assert report["counters"]["refined"] == 1
    assert report["after"]["utf8_bytes"] <= len(original.text.encode())
    assert sum(x["phase"] == "incremental" for x in gateway.calls) == 1


@pytest.mark.parametrize("duplicate", [False, True])
def test_hard_only_existing_excess_is_reduced_or_reported(
    stores: tuple[KnowledgeStore, LearningStore], duplicate: bool
) -> None:
    knowledge, _ = stores
    seed(
        knowledge,
        ("One condition.", "One condition." if duplicate else "Different rare condition."),
        2,
    )
    report = body(
        execute(
            stores,
            policy=MaintenancePolicy(
                incremental=False, refine=False, capacity=ActiveCapacity(max_entries=1)
            ),
        )
    )
    assert report["capacity_compliant"] is duplicate
    assert report["target_reached"] is duplicate
    assert report["capacity_excess"]["count"] == (0 if duplicate else 1)
    assert report["status"] == ("completed" if duplicate else "partial")
    assert (
        report["history_after"]["learning"]["journal_bytes"]
        > report["history_before"]["learning"]["journal_bytes"]
    )


def test_external_capacity_pressure_reduces_only_frozen_old_items(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, _ = stores
    _, _, candidate = seed(
        knowledge, ("Duplicate condition.", "Duplicate condition.", "Candidate condition."), 2
    )
    external: list[UUID] = []

    def respond(data: dict[str, Any]) -> dict[str, Any]:
        if not external:
            external.append(seed(knowledge, ("External condition.",), 1)[0].revision_id)
        assert str(external[0]) not in {item["revision_id"] for item in data["items"]}
        return Gateway.default(data)

    gateway = Gateway(respond)
    report = body(
        execute(
            stores,
            gateway=gateway,
            candidates=(candidate.revision_id,),
            policy=MaintenancePolicy(refine=False, capacity=ActiveCapacity(max_entries=3)),
        )
    )
    assert report["after"]["count"] == 3 and report["derived_after"]["count"] == 2
    assert report["counters"]["merged"] == 1 and report["capacity_compliant"]
    assert knowledge.current(candidate.revision_id).state == PublicationState.PUBLISHED
    assert report["external_change_detected"]
    assert [x["phase"] for x in gateway.calls] == ["incremental", "reduce"]


def test_budget_resume_after_committed_reduce_replays_before_refine(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, learning = stores
    seed(knowledge, ("Duplicate condition.", "Duplicate condition."), 2)
    operation = uuid4()
    gateway, embedding = Gateway(), Embedding()
    budget = GenerationBudget(max_calls=1, max_reserved_output_tokens=4096)
    executor = TextExecutor(learning, gateway, SCOPE, budget)
    policy = MaintenancePolicy(incremental=False, target_count=1)
    first = asyncio.run(
        maintain(
            knowledge,
            learning,
            operation,
            executor=executor,
            embedding=embedding,
            created_at=NOW,
            policy=policy,
        )
    )
    assert body(first)["status"] == "deferred" and body(first)["counters"]["merged"] == 1
    executor.scope.extend_budget(
        uuid4(), replace(budget, max_calls=2), reason="Complete frozen refinement."
    )
    second = asyncio.run(
        maintain(
            knowledge,
            learning,
            operation,
            executor=executor,
            embedding=embedding,
            created_at=NOW,
            policy=policy,
        )
    )
    assert body(second)["status"] == "completed" and body(second)["counters"]["merged"] == 1
    assert len(gateway.calls) == 2 and body(second)["derived_after"]["count"] == 1
    assert not body(second)["external_change_detected"]


def test_small_refine_is_whole_library_and_preserves_identity(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, _ = stores
    source = seed(knowledge, ("Inspect legend.\nInspect legend.", "Keep rare exceptions."), 2)
    gateway = Gateway()
    report = body(
        execute(stores, gateway=gateway, policy=MaintenancePolicy(incremental=False, reduce=False))
    )
    assert gateway.calls[0]["group_kind"] == "whole" and len(gateway.calls[0]["items"]) == 2
    assert report["counters"]["refined"] == 1 and report["after"]["count"] == 2
    refined = next(x for x in knowledge.published() if x.experience_id == source[0].experience_id)
    assert refined.revision_id != source[0].revision_id and refined.parent_revision_ids == (
        source[0].revision_id,
    )
    assert len(set(report["snapshot_ids"])) == 2 and len(report["index_ids"]) == 2


def test_large_refine_includes_cross_group_neighbors_and_discloses_group_cutoff(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, _ = stores
    seed(knowledge, tuple(f"Preserve condition {i}." for i in range(6)), 6)
    gateway = Gateway()
    report = body(
        execute(
            stores,
            gateway=gateway,
            policy=MaintenancePolicy(
                incremental=False, reduce=False, small_library_size=2, group_size=2, max_groups=4
            ),
        )
    )
    assert [x["group_kind"] for x in gateway.calls] == [
        "partition",
        "partition",
        "partition",
        "cross_group",
    ]
    assert report["coverage"]["unprocessed_group_ids"]
    assert len(report["coverage"]["refine_reviewed_ids"]) == 6
    assert report["status"] == "partial"  # Seeing every ID is not seeing every group/relation.


def test_full_refine_trigger_can_be_not_due(stores: tuple[KnowledgeStore, LearningStore]) -> None:
    knowledge, _ = stores
    seed(knowledge, ("Inspect.\nInspect.",), 1)
    gateway, embedding = Gateway(), Embedding()
    report = body(
        execute(
            stores,
            gateway=gateway,
            embedding=embedding,
            policy=MaintenancePolicy(incremental=False, reduce=False),
            trigger=MaintenanceTrigger(kind="periodic", periodic_due=False),
        )
    )
    assert not gateway.calls and embedding.calls == 0
    assert report["coverage"]["path_stops"]["refine"] == "trigger_not_due"


def test_refine_round_limit_reports_partial_while_completed_reduce_is_complete(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, _ = stores
    seed(knowledge, ("Preserve condition.\nPreserve condition.",) * 2, 2)
    report = body(
        execute(stores, policy=MaintenancePolicy(incremental=False, target_count=1, max_rounds=1))
    )
    assert report["counters"]["merged"] == 1 and report["counters"]["refined"] == 1
    assert report["target_reached"] and report["after"]["count"] == 1
    assert report["coverage"]["path_stops"]["reduce"] == "target_or_admission_space_reached"
    assert report["coverage"]["path_stops"]["refine"] == "round_limit"
    assert report["status"] == "partial"


def test_forged_parent_and_unsafe_text_never_publish(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, learning = stores
    seed(knowledge, ("If unclear, abstain.", "If labels conflict, check the legend."), 2)
    gateway = Gateway(
        lambda data: {
            "action": "merge",
            "parent_ids": [x["revision_id"] for x in data["items"]],
            "text": "Never " + data["items"][0]["text"],
            "reason": "Space pressure.",
        }
    )
    report = body(
        execute(
            stores,
            gateway=gateway,
            policy=MaintenancePolicy(incremental=False, refine=False, target_count=1),
        )
    )
    assert report["after"]["count"] == 2 and report["counters"]["merged"] == 0
    assert learning.artifacts("generation-validation-failure")
    bad = Gateway(
        lambda data: {"action": "retire", "parent_ids": [str(uuid4())], "reason": "Space pressure."}
    )
    second = body(
        execute(stores, gateway=bad, policy=MaintenancePolicy(incremental=False, reduce=False))
    )
    assert second["after"]["count"] == 2 and second["counters"]["retired"] == 0


def test_candidate_recall_is_top_k_and_comparison_bounded(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, _ = stores
    revisions = seed(knowledge, tuple(f"Condition {i}." for i in range(9)), 8)
    gateway = Gateway()
    report = body(
        execute(
            stores,
            gateway=gateway,
            candidates=(revisions[-1].revision_id,),
            policy=MaintenancePolicy(reduce=False, refine=False, top_k=2, max_comparisons=3),
        )
    )
    assert len(gateway.calls[0]["items"]) == 3
    assert (
        report["resource_usage"]["comparisons"] == 3
        and report["resource_usage"]["selected_pairs"] == 2
    )
    assert report["coverage"]["truncations"]


def test_oversized_whole_group_defers_before_full_artifact_or_model(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, learning = stores
    for i in range(20):
        seed(knowledge, (str(i) + "x" * 65520,), 1)
    gateway = Gateway()
    report = body(
        execute(
            stores,
            gateway=gateway,
            policy=MaintenancePolicy(incremental=False, reduce=False, small_library_size=32),
        )
    )
    assert not gateway.calls and report["status"] == "partial"
    unit = learning.artifacts("maintenance-unit-input")[0]
    assert body(unit)["inputs"]["omitted_text_reason"] == "maintenance_input_limit"
    assert len(unit.body_json.encode()) < 4096 and report["after"]["count"] == 20


def test_budget_deferred_can_resume_with_parent_grant_and_same_fixed_units(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, learning = stores
    revisions = seed(knowledge, ("First guidance.", "Second guidance."), 0)
    operation = uuid4()
    budget = GenerationBudget(max_calls=1, max_reserved_output_tokens=4096)
    policy = MaintenancePolicy(reduce=False, refine=False)
    gateway, embedding = Gateway(), Embedding()
    executor = TextExecutor(learning, gateway, SCOPE, budget)
    first = asyncio.run(
        maintain(
            knowledge,
            learning,
            operation,
            executor=executor,
            embedding=embedding,
            candidate_ids=tuple(x.revision_id for x in revisions),
            created_at=NOW,
            policy=policy,
        )
    )
    assert body(first)["status"] == "deferred" and body(first)["after"]["count"] == 1
    executor.scope.extend_budget(
        uuid4(), replace(budget, max_calls=2), reason="Explicit test grant."
    )
    second = asyncio.run(
        maintain(
            knowledge,
            learning,
            operation,
            executor=executor,
            embedding=embedding,
            candidate_ids=tuple(x.revision_id for x in revisions),
            created_at=NOW,
            policy=policy,
        )
    )
    assert body(second)["status"] == "completed" and body(second)["after"]["count"] == 2
    assert len(gateway.calls) == 2 and body(second)["model_usage"]["physical_attempts"] == 2
    assert body(second)["counters"]["published"] == 2


def test_changed_job_policy_conflicts_without_more_calls(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, _ = stores
    seed(knowledge, ("One.",), 1)
    operation = uuid4()
    gateway = Gateway()
    execute(stores, operation=operation, gateway=gateway)
    with pytest.raises(StoreError, match="binding_conflict"):
        execute(
            stores,
            operation=operation,
            gateway=gateway,
            policy=MaintenancePolicy(refine=False, target_count=1),
        )
    assert not gateway.calls


def test_external_publication_never_enters_fixed_job_inputs(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, _ = stores
    old = seed(knowledge, ("Old duplicate.", "Old duplicate."), 2)
    injected: list[UUID] = []

    def respond(data: dict[str, Any]) -> dict[str, Any]:
        if not injected:
            injected.append(
                seed(knowledge, ("External newly published knowledge.",), 1)[0].revision_id
            )
        assert not set(injected).intersection(UUID(x["revision_id"]) for x in data["items"])
        return Gateway.default(data)

    report = body(
        execute(
            stores,
            gateway=Gateway(respond),
            policy=MaintenancePolicy(incremental=False, target_count=1),
        )
    )
    assert report["external_change_detected"] and report["derived_after"]["count"] == 1
    assert report["after"]["count"] == 2
    assert all(knowledge.current(x.revision_id).state == PublicationState.SUPERSEDED for x in old)


def test_stale_external_parent_is_not_resurrected(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    knowledge, _ = stores
    old = seed(knowledge, ("Old duplicate.", "Old duplicate."), 2)

    def respond(data: dict[str, Any]) -> dict[str, Any]:
        target = old[0]
        knowledge.execute(
            KnowledgeCommand(
                operation_id=uuid4(),
                kind=MutationKind.RETIRE,
                expected=(
                    ExpectedTransition(
                        revision_id=target.revision_id,
                        transition_id=knowledge.current(target.revision_id).transition_id,
                    ),
                ),
                created_at=NOW,
                decision_ref="external-review",
                reason="Independent approved retirement.",
            )
        )
        return Gateway.default(data)

    report = body(
        execute(
            stores,
            gateway=Gateway(respond),
            policy=MaintenancePolicy(incremental=False, refine=False, target_count=1),
        )
    )
    assert report["counters"]["stale"] == 1 and report["counters"]["merged"] == 0
    assert knowledge.current(old[0].revision_id).state == PublicationState.RETIRED


def test_single_library_rejects_overlapping_job_but_other_library_can_run(tmp_path: Path) -> None:
    async def scenario() -> None:
        with (
            KnowledgeStore(tmp_path / "one-k") as knowledge,
            LearningStore(tmp_path / "one-l", knowledge.store_id) as learning,
        ):
            candidate = seed(knowledge, ("One.",), 0)[0]
            entered, release = asyncio.Event(), asyncio.Event()

            class Waiting(Gateway):
                async def generate(self, operation: str, inputs_json: str) -> TextReply:
                    entered.set()
                    await release.wait()
                    return await super().generate(operation, inputs_json)

            executor = TextExecutor(learning, Waiting(), SCOPE)
            arguments = {
                "executor": executor,
                "embedding": Embedding(),
                "candidate_ids": (candidate.revision_id,),
                "created_at": NOW,
                "policy": MaintenancePolicy(reduce=False, refine=False),
            }
            first = asyncio.create_task(maintain(knowledge, learning, uuid4(), **arguments))  # type: ignore[arg-type]
            await entered.wait()
            with pytest.raises(StoreError, match="maintenance_busy"):
                await maintain(knowledge, learning, uuid4(), **arguments)  # type: ignore[arg-type]
            with (
                KnowledgeStore(tmp_path / "two-k") as other,
                LearningStore(tmp_path / "two-l", other.store_id) as other_learning,
            ):
                source = seed(other, ("Two.",), 0)[0]
                result = await maintain(
                    other,
                    other_learning,
                    uuid4(),
                    executor=TextExecutor(other_learning, Gateway(), SCOPE),
                    embedding=Embedding(),
                    candidate_ids=(source.revision_id,),
                    created_at=NOW,
                    policy=MaintenancePolicy(reduce=False, refine=False),
                )
                assert body(result)["after"]["count"] == 1
            release.set()
            assert body(await first)["after"]["count"] == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("expired", [False, True])
def test_resume_recovers_committed_reduce_without_remote_call(
    stores: tuple[KnowledgeStore, LearningStore], monkeypatch: pytest.MonkeyPatch, expired: bool
) -> None:
    knowledge, learning = stores
    seed(knowledge, ("Duplicate.", "Duplicate."), 2)
    operation = uuid4()
    original_report = module._Job.report

    def crash(self: module._Job, stop: str | None) -> KnowledgeArtifact:
        raise RuntimeError("Crash before report.")

    monkeypatch.setattr(module._Job, "report", crash)
    policy = MaintenancePolicy(incremental=False, refine=False, target_count=1)
    with pytest.raises(RuntimeError, match="Crash before report"):
        execute(stores, operation=operation, policy=policy)
    assert len(knowledge.published()) == 1
    monkeypatch.setattr(module._Job, "report", original_report)
    manifest = learning.artifacts("maintenance-manifest")[0]
    if expired:
        monkeypatch.setattr(
            "insrc.learning.maintenance.time.time", lambda: body(manifest)["deadline_epoch"] + 1
        )
    gateway, embedding = Gateway(), Embedding()
    report = body(
        execute(stores, operation=operation, policy=policy, gateway=gateway, embedding=embedding)
    )
    assert report["status"] == ("deferred" if expired else "completed")
    assert report["derived_after"]["count"] == 1
    assert report["counters"]["merged"] == 1 and not report["external_change_detected"]
    assert not gateway.calls and embedding.calls == 0


def test_expired_resume_recovers_knowledge_commit_before_mutation_result(
    stores: tuple[KnowledgeStore, LearningStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    knowledge, learning = stores
    seed(knowledge, ("Duplicate.", "Duplicate."), 2)
    operation = uuid4()
    original_put = learning.put
    blocked = False

    def crash_on_result(artifact: KnowledgeArtifact) -> KnowledgeArtifact:
        nonlocal blocked
        if artifact.kind == "text-mutation" and not blocked:
            blocked = True
            raise RuntimeError("Crash after knowledge commit.")
        return original_put(artifact)

    monkeypatch.setattr(learning, "put", crash_on_result)
    policy = MaintenancePolicy(incremental=False, refine=False, target_count=1)
    with pytest.raises(RuntimeError, match="Crash after knowledge commit"):
        execute(stores, operation=operation, policy=policy)
    assert len(knowledge.published()) == 1 and not learning.artifacts("maintenance-unit")
    monkeypatch.setattr(learning, "put", original_put)
    manifest = learning.artifacts("maintenance-manifest")[0]
    monkeypatch.setattr(
        "insrc.learning.maintenance.time.time", lambda: body(manifest)["deadline_epoch"] + 1
    )
    gateway = Gateway()
    report = body(execute(stores, operation=operation, policy=policy, gateway=gateway))
    assert report["counters"]["merged"] == 1 and report["derived_after"]["count"] == 1
    assert not gateway.calls and not report["external_change_detected"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_count", -1),
        ("target_bytes", -1),
        ("max_groups", 0),
        ("max_rounds", 0),
        ("max_comparisons", 0),
        ("top_k", 17),
        ("max_seconds", float("inf")),
    ],
)
def test_invalid_policy_rejected_before_work(field: str, value: object) -> None:
    with pytest.raises(ContractError):
        MaintenancePolicy(**{field: value})  # type: ignore[arg-type]
