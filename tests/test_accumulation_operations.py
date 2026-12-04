"""Lossless textual operations, authoritative provenance and cross-store recovery."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4, uuid5

import pytest

from insrc.domain.codec import ContractError, strict_json
from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import (
    ExpectedTransition,
    ImportSource,
    KnowledgeCommand,
    KnowledgeSnapshot,
    MutationKind,
    Producer,
    PublicationState,
    canonical,
    snapshot_digest,
)
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import KnowledgeArtifact, make_artifact
from insrc.learning.experience import normalize_operations, persist_candidates
from insrc.learning.store import LearningStore
from tests.test_knowledge_lifecycle import create, publish, revision

NOW = datetime(2026, 11, 24, tzinfo=UTC)
PRODUCER = Producer(kind="accumulation", version="fixture-pipeline/v1")


def empty_snapshot(store_id: UUID | None = None) -> KnowledgeSnapshot:
    store_id = store_id or uuid4()
    return KnowledgeSnapshot(
        store_id=store_id, entries=(), snapshot_id=snapshot_digest(store_id, ())
    )


def persist(
    knowledge: KnowledgeStore,
    learning: LearningStore,
    operations: KnowledgeArtifact,
    operation_id: UUID,
) -> tuple[UUID, ...]:
    return tuple(
        item.revision_id
        for item in persist_candidates(
            knowledge,
            learning,
            operation_id,
            operations,
            source_event_refs=(uuid5(operation_id, "final-event"),),
            producer=PRODUCER,
            created_at=NOW,
        )
    )


def test_raw_root_and_operation_fields_are_lossless_and_aliases_are_explicit() -> None:
    raw = {
        "operations": [
            {
                "operation": "add",
                "option": "add",
                "text": "  中文\ncondition → action  ",
                "experience": "  中文\ncondition → action  ",
                "modified_from": None,
                "source": {"event": "model-claim", "score": 0.5},
                "producer": ["claimed-model", "claimed-prompt"],
                "future": {"ordered": [3, 1, 2], "symbol": "nested extension preserved"},
            }
        ],
        "future_root": {"arbitrary": False},
    }
    output = normalize_operations(canonical(raw), snapshot=empty_snapshot())
    body = strict_json(output.body_json)
    assert body["raw"] == raw
    assert body["operations"] == [
        {"operation": "add", "text": "  中文\ncondition → action  ", "modified_from": None}
    ]
    alias_only = normalize_operations(
        '[{"option":"add","experience":"unaltered"}]', snapshot=empty_snapshot()
    )
    assert strict_json(alias_only.body_json)["operations"][0]["text"] == "unaltered"


@pytest.mark.parametrize(
    "text",
    [
        "not JSON",
        '```json\n{"operations":[]}\n```',
        '{"operations":[],"operations":[]}',
        '{"operations":[{"operation":"add","text":"x","text":"y"}]}',
        '{"operations":null}',
        '{"operations":{},"extra":1}',
        '[{"operation":"delete","text":"x"}]',
        '[{"operation":"add","text":" "}]',
        '[{"operation":"add","text":false}]',
        '[{"operation":"add","text":"a","experience":"b"}]',
        '[{"operation":"add","option":"keep","text":"x"}]',
        '[{"operation":"modify","text":"x"}]',
        '[{"operation":"keep"}]',
        '[{"operation":"add","text":"ok"},null]',
        '{"operations":[],"extension":NaN}',
        '[{"operation":"add","text":"x","predicate":[]}]',
        '{"operations":[],"symbolic_sidecar":{}}',
    ],
)
def test_invalid_proposals_are_rejected_as_a_whole(text: str) -> None:
    with pytest.raises(ContractError):
        normalize_operations(text, snapshot=empty_snapshot())


def test_operation_and_text_resource_bounds() -> None:
    snapshot = empty_snapshot()
    with pytest.raises(ContractError, match="count limit"):
        normalize_operations(
            canonical([{"operation": "add", "text": "x"}] * 129), snapshot=snapshot
        )
    with pytest.raises(ContractError, match="text byte limit"):
        normalize_operations(
            canonical([{"operation": "add", "text": "汉" * (65536 // 3 + 1)}]),
            snapshot=snapshot,
        )


def test_add_modify_keep_preserve_identity_sources_and_never_publish(tmp_path: Path) -> None:
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        old = replace(
            revision("original"),
            import_sources=(ImportSource(document_sha256="a" * 64, key="old-key"),),
        )
        untouched = revision("untouched")
        create(knowledge, old, untouched)
        publish(knowledge, old)
        publish(knowledge, untouched)
        snapshot = knowledge.capture()
        old_transition = knowledge.current(old.revision_id)
        raw = {
            "operations": [
                {"operation": "add", "text": " 新知识 ", "source": ["forged"], "producer": "fake"},
                {"operation": "modify", "text": "修订知识", "modified_from": str(old.revision_id)},
                {
                    "operation": "keep",
                    "modified_from": str(untouched.revision_id),
                    "text": untouched.text,
                },
            ]
        }
        with LearningStore(tmp_path / "learning", knowledge.store_id) as learning:
            parents = tuple(
                learning.put(make_artifact(kind, {"fixture": True})).artifact_id
                for kind in ("summary", "critique", "sample-manifest")
            )
            operations = normalize_operations(canonical(raw), snapshot=snapshot, parents=parents)
            opid = uuid4()
            first = persist(knowledge, learning, operations, opid)
            before = knowledge.statistics()
            assert first == persist(knowledge, learning, operations, opid)
            assert knowledge.statistics() == before
            assert len(first) == 2
            added, modified = (knowledge.revision(rid) for rid in first)
            assert added.text == " 新知识 " and added.parent_revision_ids == ()
            assert added.source_event_refs == (uuid5(opid, "final-event"),)
            assert added.producer == modified.producer == PRODUCER
            assert modified.experience_id == old.experience_id
            assert modified.parent_revision_ids == (old.revision_id,)
            assert modified.import_sources == old.import_sources
            assert modified.source_event_refs == (
                *old.source_event_refs,
                uuid5(opid, "final-event"),
            )
            assert all(knowledge.current(rid).state == PublicationState.CANDIDATE for rid in first)
            assert knowledge.current(old.revision_id) == old_transition
            assert {item.revision_id for item in knowledge.published()} == {
                old.revision_id,
                untouched.revision_id,
            }
            result = learning.binding(uuid5(opid, "experience-candidates/result"))
            assert result is not None
            body = strict_json(result.body_json)
            assert body["kept_revision_ids"] == [str(untouched.revision_id)]
            plan = learning.artifact(result.parents[0])
            assert plan.parents == (operations.artifact_id,)
            assert learning.artifact(operations.artifact_id).parents == parents


def test_snapshot_membership_does_not_silently_turn_modify_into_add(tmp_path: Path) -> None:
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        item = revision("published-after-snapshot")
        snapshot = knowledge.capture()
        create(knowledge, item)
        publish(knowledge, item)
        for operation in ("modify", "keep", "add"):
            with pytest.raises(ContractError):
                normalize_operations(
                    canonical(
                        [
                            {
                                "operation": operation,
                                "text": "x",
                                "modified_from": str(item.revision_id),
                            }
                        ]
                    ),
                    snapshot=snapshot,
                )


def test_conflicting_operations_on_the_same_revision_are_rejected(tmp_path: Path) -> None:
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        item = revision("original")
        create(knowledge, item)
        publish(knowledge, item)
        with pytest.raises(ContractError, match="Repeated"):
            normalize_operations(
                canonical(
                    [
                        {
                            "operation": "modify",
                            "text": "new",
                            "modified_from": str(item.revision_id),
                        },
                        {"operation": "keep", "modified_from": str(item.revision_id)},
                    ]
                ),
                snapshot=knowledge.capture(),
            )


@pytest.mark.parametrize("keep_only", [False, True])
def test_no_operations_or_keep_only_does_not_write_knowledge(
    tmp_path: Path, keep_only: bool
) -> None:
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        item = revision("original")
        create(knowledge, item)
        publish(knowledge, item)
        raw = [{"operation": "keep", "modified_from": str(item.revision_id)}] if keep_only else []
        operations = normalize_operations(canonical(raw), snapshot=knowledge.capture())
        with LearningStore(tmp_path / "learning", knowledge.store_id) as learning:
            before = knowledge.statistics()
            assert persist(knowledge, learning, operations, uuid4()) == ()
            assert knowledge.statistics() == before


def test_keep_cannot_silently_discard_a_proposed_rewrite(tmp_path: Path) -> None:
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        item = revision("original")
        create(knowledge, item)
        publish(knowledge, item)
        operations = normalize_operations(
            canonical(
                [{"operation": "keep", "modified_from": str(item.revision_id), "text": "changed"}]
            ),
            snapshot=knowledge.capture(),
        )
        with LearningStore(tmp_path / "learning", knowledge.store_id) as learning:
            before = knowledge.statistics()
            with pytest.raises(ContractError, match="Keep cannot"):
                persist(knowledge, learning, operations, uuid4())
            assert knowledge.statistics() == before
            assert learning.artifacts() == ()


def test_retired_parent_remains_valid_frozen_source_on_reopen(tmp_path: Path) -> None:
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        item = revision("original")
        create(knowledge, item)
        publish(knowledge, item)
        snapshot = knowledge.capture()
        operations = normalize_operations(
            canonical(
                [
                    {
                        "operation": "modify",
                        "text": "new",
                        "modified_from": str(item.revision_id).upper(),
                    }
                ]
            ),
            snapshot=snapshot,
        )
        knowledge.execute(
            KnowledgeCommand(
                operation_id=uuid4(),
                kind=MutationKind.RETIRE,
                created_at=NOW,
                reason="test",
                decision_ref="test",
                expected=(
                    ExpectedTransition(
                        revision_id=item.revision_id,
                        transition_id=knowledge.current(item.revision_id).transition_id,
                    ),
                ),
            )
        )
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        created = persist(knowledge, learning, operations, uuid4())
        assert len(created) == 1
        assert knowledge.current(item.revision_id).state == PublicationState.RETIRED
        assert knowledge.current(created[0]).state == PublicationState.CANDIDATE
        raw = strict_json(operations.body_json)["raw"][0]
        assert raw["modified_from"] == str(item.revision_id).upper()


@pytest.mark.parametrize(
    "tamper", ["hash", "experience-id", "candidate-transition", "typed-operation", "wrong-store"]
)
def test_forged_snapshots_and_normalized_projections_never_create_candidates(
    tmp_path: Path, tamper: str
) -> None:
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        item = revision("original")
        initial = create(knowledge, item).transitions[0]
        publish(knowledge, item)
        snapshot = knowledge.capture()
        if tamper in {"hash", "experience-id", "candidate-transition"}:
            entry = snapshot.entries[0]
            if tamper == "hash":
                entry = replace(entry, revision_sha256="f" * 64)
            elif tamper == "experience-id":
                entry = replace(entry, experience_id=uuid4())
            else:
                entry = replace(entry, transition_id=initial.transition_id)
            snapshot = replace(
                snapshot, entries=(entry,), snapshot_id=snapshot_digest(snapshot.store_id, (entry,))
            )
        operations = normalize_operations('[{"operation":"add","text":"new"}]', snapshot=snapshot)
        if tamper == "typed-operation":
            body = strict_json(operations.body_json)
            body["operations"][0]["text"] = "forged"
            operations = make_artifact("experience-operations", body)
        with LearningStore(
            tmp_path / "learning", uuid4() if tamper == "wrong-store" else knowledge.store_id
        ) as learning:
            before = knowledge.statistics()
            with pytest.raises(ContractError):
                persist(knowledge, learning, operations, uuid4())
            assert knowledge.statistics() == before


def test_changed_request_under_same_operation_identity_is_refused(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        operations = normalize_operations(
            '[{"operation":"add","text":"first"}]', snapshot=knowledge.capture()
        )
        opid = uuid4()
        original = persist(knowledge, learning, operations, opid)
        changed = normalize_operations(
            '[{"operation":"add","text":"second"}]', snapshot=knowledge.capture()
        )
        before = knowledge.statistics()
        with pytest.raises(StoreError, match="binding_conflict"):
            persist(knowledge, learning, changed, opid)
        with pytest.raises(StoreError, match="binding_conflict"):
            persist_candidates(
                knowledge,
                learning,
                opid,
                operations,
                source_event_refs=(uuid5(opid, "final-event"),),
                producer=PRODUCER,
                created_at=NOW + timedelta(seconds=1),
            )
        assert knowledge.statistics() == before
        assert knowledge.revision(original[0]).text == "first"


@pytest.mark.parametrize("fault_stage", ["before_commit", "after_commit", "learning-result"])
def test_cross_store_commit_uncertainty_is_exactly_recoverable(
    tmp_path: Path, fault_stage: str
) -> None:
    class Crash(BaseException):
        pass

    armed = False

    def knowledge_fault(point: str) -> None:
        nonlocal armed
        if point == fault_stage:
            raise Crash()
        if fault_stage == "learning-result" and point == "after_commit":
            armed = True

    def learning_fault(point: str) -> None:
        if armed and point == "after_commit":
            raise Crash()

    opid = uuid4()
    with (
        KnowledgeStore(tmp_path / "knowledge", fault_hook=knowledge_fault) as knowledge,
        LearningStore(
            tmp_path / "learning", knowledge.store_id, fault_hook=learning_fault
        ) as learning,
    ):
        operations = normalize_operations(
            '[{"operation":"add","text":"new"}]', snapshot=knowledge.capture()
        )
        with pytest.raises(Crash):
            persist(knowledge, learning, operations, opid)
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        first = persist(knowledge, learning, operations, opid)
        before = knowledge.statistics()
        assert first == persist(knowledge, learning, operations, opid)
        assert knowledge.statistics() == before
        assert before["revisions"] == before["operations"] == 1
        assert knowledge.current(first[0]).state == PublicationState.CANDIDATE
