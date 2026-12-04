"""Global Skill identity, durable generation reservations and checked learning history."""

import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from threading import Barrier
from uuid import UUID, uuid4

import pytest

from insrc.domain.codec import Contract, ContractError, from_data, strict_json, to_data
from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import (
    ExpectedTransition,
    MutationKind,
    PublicationState,
    canonical,
    digest,
)
from insrc.learning.contracts import KnowledgeArtifact, make_artifact
from insrc.learning.skills import SkillCommand, SkillReceipt, SkillRevision
from insrc.learning.store import LearningStore

NOW = datetime(2026, 10, 25, tzinfo=UTC)


def request(
    store: LearningStore, operation: str, parents: tuple[str, ...] = ()
) -> KnowledgeArtifact:
    return store.put(make_artifact("generation-request", {"operation": operation}, parents))


def output(
    store: LearningStore, operation: str, text: str, parents: tuple[str, ...]
) -> KnowledgeArtifact:
    query = request(store, operation, parents)
    return store.put(
        make_artifact(
            "generation",
            {"status": "succeeded", "operation": operation, "text": text},
            (query.artifact_id,),
        )
    )


def candidate(
    store: LearningStore, label: str, parent: SkillRevision | None = None
) -> SkillRevision:
    trajectory = store.put(make_artifact("trajectory", {"task": label, "run": str(uuid4())}))
    sop = output(store, "extract", "SOP " + label, (trajectory.artifact_id,))
    parents = (sop.artifact_id,) if parent is None else (parent.output_artifact_id, sop.artifact_id)
    merged = output(store, "merge", "Merged " + label, parents)
    revision = SkillRevision(
        skill_id=store.skill_id,
        revision_id=uuid4(),
        parent_revision_id=parent.revision_id if parent else None,
        trajectory_ids=(trajectory.artifact_id,),
        sop_ids=(sop.artifact_id,),
        output_artifact_id=merged.artifact_id,
        experience_refs=(),
        producer="synthetic/v1",
        created_at=NOW,
    )
    store.execute(command(MutationKind.CREATE, revision=revision))
    return revision


def command(
    kind: MutationKind,
    *,
    revision: SkillRevision | None = None,
    expected: tuple[ExpectedTransition, ...] = (),
    rollback: UUID | None = None,
) -> SkillCommand:
    return SkillCommand(
        operation_id=uuid4(),
        kind=kind,
        created_at=NOW,
        reason="Explicit synthetic decision",
        decision_ref="fixture/v1",
        revision=revision,
        expected=expected,
        rollback_operation_id=rollback,
    )


def expected(store: LearningStore, *revisions: SkillRevision) -> tuple[ExpectedTransition, ...]:
    return tuple(
        ExpectedTransition(
            revision_id=item.revision_id,
            transition_id=store.current(item.revision_id).transition_id,
        )
        for item in revisions
    )


def publish(store: LearningStore, revision: SkillRevision) -> SkillReceipt:
    parents = (
        ()
        if revision.parent_revision_id is None
        else (store.revision(revision.parent_revision_id),)
    )
    return store.execute(
        command(MutationKind.PUBLISH, expected=expected(store, revision, *parents))
    )


def rollback(receipt: SkillReceipt) -> SkillCommand:
    return command(
        MutationKind.ROLLBACK,
        rollback=receipt.operation_id,
        expected=tuple(
            ExpectedTransition(revision_id=item.revision_id, transition_id=item.transition_id)
            for item in receipt.transitions
        ),
    )


def test_store_binding_owner_and_missing_identity(tmp_path: Path) -> None:
    with pytest.raises(StoreError, match="^knowledge_identity_required$"):
        LearningStore(tmp_path)
    assert not (tmp_path / "learning.sqlite").exists()
    knowledge_id = uuid4()
    with LearningStore(tmp_path, knowledge_id) as store:
        with pytest.raises(StoreError, match="^owner_busy$"):
            LearningStore(tmp_path, knowledge_id)
        skill_id = store.skill_id
    original = (tmp_path / "learning.sqlite").read_bytes()
    with pytest.raises(StoreError, match="^knowledge_store_mismatch$"):
        LearningStore(tmp_path, uuid4())
    assert (tmp_path / "learning.sqlite").read_bytes() == original
    with LearningStore(tmp_path) as reopened:
        assert reopened.knowledge_store_id == knowledge_id
        assert reopened.skill_id == skill_id
        assert reopened.published() is None


def test_artifact_parents_fixed_binding_and_exact_retry(tmp_path: Path) -> None:
    first = make_artifact("fixture", {"text": " \t原文\r\n"})
    child = make_artifact("fixture-child", {"value": 1}, (first.artifact_id,))
    key = uuid4()
    with LearningStore(tmp_path, uuid4()) as store:
        with pytest.raises(StoreError, match="^missing_artifact$"):
            store.put(child)
        assert store.statistics()["entries"] == 0
        assert store.put(first) == first
        assert store.put(first) == first
        store.put(child)
        assert store.bind(key, child.artifact_id) == child
        assert store.bind(key, child.artifact_id) == child
        with pytest.raises(StoreError, match="^binding_conflict$"):
            store.bind(key, first.artifact_id)
        assert store.find("fixture-child", first.artifact_id) == child
        assert store.statistics()["entries"] == 3
    with LearningStore(tmp_path) as reopened:
        assert reopened.binding(key) == child
        assert reopened.artifact(first.artifact_id) == first
        assert reopened.bind(key, child.artifact_id) == child


def test_attempt_started_survives_reopen_and_finish_is_exact(tmp_path: Path) -> None:
    operation = uuid4()
    with LearningStore(tmp_path, uuid4()) as store:
        query = request(store, "extract")
        started = store.reserve(operation, query.artifact_id)
        assert started.outcome_artifact_id is None
        assert store.reserve(operation, query.artifact_id) == started
        another = request(store, "merge")
        with pytest.raises(StoreError, match="^operation_conflict$"):
            store.reserve(operation, another.artifact_id)
    with LearningStore(tmp_path) as reopened:
        assert reopened.attempt(operation) == started
        assert reopened.attempts() == (started,)
        wrong = output(reopened, "merge", "wrong request", ())
        with pytest.raises(StoreError, match="^invalid_generation_outcome$"):
            reopened.finish(operation, wrong.artifact_id)
        outcome = reopened.put(
            make_artifact(
                "generation",
                {"status": "unknown", "operation": "extract", "text": ""},
                (query.artifact_id,),
            )
        )
        finished = reopened.finish(operation, outcome.artifact_id)
        assert reopened.reserve(operation, query.artifact_id) == finished
        assert reopened.finish(operation, outcome.artifact_id) == finished
        with pytest.raises(StoreError, match="^operation_conflict$"):
            reopened.finish(operation, wrong.artifact_id)
    with LearningStore(tmp_path) as final:
        assert final.attempt(operation) == finished


def test_cache_never_selects_arbitrary_conflicting_result(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        query = request(store, "extract")
        assert store.find("generation", query.artifact_id) is None
        first = store.put(make_artifact("generation", {"text": "one"}, (query.artifact_id,)))
        assert store.find("generation", query.artifact_id) == first
        store.put(make_artifact("generation", {"text": "two"}, (query.artifact_id,)))
        with pytest.raises(StoreError, match="^ambiguous_artifact$"):
            store.find("generation", query.artifact_id)


def test_skill_refine_preserves_global_identity_sources_and_old_binding(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        first = candidate(store, "first")
        assert store.published() is None
        publish(store, first)
        old_binding = store.binding()
        assert old_binding is not None
        refined = output(store, "refine", "Refined workflow", (first.output_artifact_id,))
        second = replace(
            first,
            revision_id=uuid4(),
            parent_revision_id=first.revision_id,
            trajectory_ids=(),
            sop_ids=(),
            output_artifact_id=refined.artifact_id,
        )
        store.execute(command(MutationKind.CREATE, revision=second))
        assert store.published() == first
        assert second.parent_revision_id is not None
        assert store.revision(second.parent_revision_id) == first
        replaced = publish(store, second)
        assert store.published() == second
        assert store.current(first.revision_id).state == PublicationState.SUPERSEDED
        assert store.resolve_binding(old_binding) == first
        assert store.text(first.revision_id) == "Merged first"
        assert store.text(second.revision_id) == "Refined workflow"
        assert first.skill_id == second.skill_id == store.skill_id
        undo = store.execute(rollback(replaced))
        assert store.published() == first
        assert store.binding() != old_binding
        assert store.resolve_binding(old_binding) == first
    with LearningStore(tmp_path) as reopened:
        assert reopened.receipt(undo.operation_id) == undo
        assert reopened.resolve_binding(old_binding) == first


@pytest.mark.parametrize(
    "problem",
    [
        "failed",
        "empty",
        "too_long",
        "unrelated_source",
        "wrong_sop",
        "wrong_global_id",
        "missing_parent_input",
    ],
)
def test_invalid_candidate_does_not_change_published_skill(tmp_path: Path, problem: str) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        first = candidate(store, "first")
        publish(store, first)
        query = request(store, "refine", (first.output_artifact_id,))
        body: dict[str, object] = {"status": "succeeded", "operation": "refine", "text": "valid"}
        if problem == "failed":
            body["status"] = "failed"
        elif problem == "empty":
            body["text"] = " \t"
        elif problem == "too_long":
            body["text"] = "x" * 32769
        elif problem == "missing_parent_input":
            query = request(store, "refine")
        generated = store.put(make_artifact("generation", body, (query.artifact_id,)))
        second = replace(
            first,
            revision_id=uuid4(),
            parent_revision_id=first.revision_id,
            trajectory_ids=(),
            sop_ids=(),
            output_artifact_id=generated.artifact_id,
        )
        if problem == "unrelated_source":
            other = store.put(make_artifact("trajectory", {"unrelated": True}))
            second = replace(second, trajectory_ids=(other.artifact_id,))
        elif problem == "wrong_sop":
            second = replace(second, sop_ids=(first.output_artifact_id,))
        elif problem == "wrong_global_id":
            second = replace(second, skill_id=uuid4())
        before = store.statistics()
        with pytest.raises(StoreError):
            store.execute(command(MutationKind.CREATE, revision=second))
        assert store.statistics() == before
        assert store.published() == first


def test_competing_candidates_have_exactly_one_published_head(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        first = candidate(store, "first")
        publish(store, first)
        left, right = candidate(store, "left", first), candidate(store, "right", first)
        commands = tuple(
            command(MutationKind.PUBLISH, expected=expected(store, item, first))
            for item in (left, right)
        )
        barrier = Barrier(2)

        def commit(request: SkillCommand) -> SkillReceipt | str:
            barrier.wait(timeout=10)
            try:
                return store.execute(request)
            except StoreError as exc:
                return exc.code

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = tuple(pool.map(commit, commands))
        assert sum(isinstance(item, SkillReceipt) for item in outcomes) == 1
        assert outcomes.count("cas_conflict") == 1
        assert store.published() in (left, right)
        assert store.current(first.revision_id).state == PublicationState.SUPERSEDED


def test_rollback_rejects_partial_write_set_later_changes_and_aba(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        first = candidate(store, "first")
        publish(store, first)
        child = candidate(store, "child", first)
        replaced = publish(store, child)
        undo = rollback(replaced)
        with pytest.raises(StoreError, match="^cas_conflict$"):
            store.execute(replace(undo, expected=undo.expected[:1]))
        restored = store.execute(undo)
        assert store.published() == first
        publish(store, child)
        with pytest.raises(StoreError, match="^cas_conflict$"):
            store.execute(rollback(replaced))
        with pytest.raises(StoreError, match="^cas_conflict$"):
            store.execute(rollback(restored))
        assert store.published() == child


def test_retirement_and_empty_head_aba_keep_historical_binding(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        first, stale = candidate(store, "first"), candidate(store, "stale")
        publish(store, first)
        binding = store.binding()
        assert binding is not None
        retired = store.execute(command(MutationKind.RETIRE, expected=expected(store, first)))
        assert store.published() is None
        assert store.resolve_binding(binding) == first
        with pytest.raises(StoreError, match="^cas_conflict$"):
            publish(store, stale)
        with pytest.raises(StoreError, match="^invalid_binding$"):
            store.resolve_binding(replace(binding, revision_sha256="0" * 64))
        store.execute(rollback(retired))
        assert store.published() == first


def test_reject_and_operation_identity_preserve_prior_head(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        first = candidate(store, "first")
        publish(store, first)
        child = candidate(store, "child", first)
        reject = command(MutationKind.REJECT, expected=expected(store, child))
        receipt = store.execute(reject)
        assert store.execute(reject) == receipt
        with pytest.raises(StoreError, match="^operation_conflict$"):
            store.execute(replace(reject, reason="different decision"))
        assert store.published() == first
        assert store.current(child.revision_id).state == PublicationState.REJECTED


@pytest.mark.parametrize("damage", ["tail", "body", "schema", "version"])
def test_corrupt_learning_journal_is_not_reset(tmp_path: Path, damage: str) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        store.put(make_artifact("fixture", {"one": 1}))
        store.put(make_artifact("fixture", {"two": 2}))
    path = tmp_path / "learning.sqlite"
    with sqlite3.connect(path) as connection:
        if damage == "tail":
            connection.execute("DELETE FROM journal WHERE sequence=2")
        elif damage == "body":
            connection.execute("UPDATE journal SET body=body || ' ' WHERE sequence=1")
        elif damage == "schema":
            connection.execute("CREATE TABLE extra(value TEXT)")
        else:
            connection.execute("UPDATE metadata SET version=999")
    damaged = path.read_bytes()
    for _ in range(2):
        with pytest.raises(StoreError, match="^integrity_error$"):
            LearningStore(tmp_path)
        assert path.read_bytes() == damaged


def test_live_external_commit_poisons_even_cached_reads(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        item = store.put(make_artifact("fixture", {"one": 1}))
        with sqlite3.connect(tmp_path / "learning.sqlite") as connection:
            connection.execute("UPDATE journal SET body=body || ' ' WHERE sequence=1")
        with pytest.raises(StoreError, match="^integrity_error$"):
            store.artifact(item.artifact_id)
        with pytest.raises(StoreError, match="^store_poisoned$"):
            store.attempts()


def test_replay_rejects_semantically_forged_receipt_even_with_recomputed_hashes(
    tmp_path: Path,
) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        candidate(store, "forgery")
    with sqlite3.connect(tmp_path / "learning.sqlite") as connection:
        for sequence, body in connection.execute("SELECT sequence,body FROM journal").fetchall():
            document = strict_json(body)
            if document["kind"] == "skill":
                document["receipt"]["transitions"][0]["state"] = "published"
                connection.execute(
                    "UPDATE journal SET body=? WHERE sequence=?", (canonical(document), sequence)
                )
        store_id, knowledge_id = connection.execute(
            "SELECT store_id,knowledge_store_id FROM metadata"
        ).fetchone()
        previous = digest(
            {
                "schema_version": "insrc.learning/v1",
                "store_id": store_id,
                "knowledge_store_id": knowledge_id,
            }
        )
        for sequence, body in connection.execute(
            "SELECT sequence,body FROM journal ORDER BY sequence"
        ).fetchall():
            entry_hash = digest({"sequence": sequence, "body": body, "previous": previous})
            connection.execute(
                "UPDATE journal SET previous_hash=?,entry_hash=? WHERE sequence=?",
                (previous, entry_hash, sequence),
            )
            previous = entry_hash
        connection.execute("UPDATE metadata SET head_hash=?", (previous,))
    with pytest.raises(StoreError, match="^integrity_error$"):
        LearningStore(tmp_path)


def test_near_limit_artifact_survives_escaped_journal_envelope(tmp_path: Path) -> None:
    item = make_artifact("fixture", {"text": '"' * 500000})
    assert len(item.body_json.encode()) < 1024 * 1024
    assert len(canonical(item).encode()) > 1024 * 1024
    with LearningStore(tmp_path, uuid4()) as store:
        store.put(item)
    with LearningStore(tmp_path) as reopened:
        assert reopened.artifact(item.artifact_id) == item


def test_entry_budget_rejection_keeps_retry_and_handle_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("insrc.learning.store.MAX_ENTRIES", 1)
    item = make_artifact("fixture", {"value": 1})
    with LearningStore(tmp_path, uuid4()) as store:
        store.put(item)
        assert store.put(item) == item
        with pytest.raises(StoreError, match="^capacity_exceeded$"):
            store.put(make_artifact("fixture", {"value": 2}))
        assert store.statistics()["entries"] == 1


@pytest.mark.parametrize("boundary", ["before_commit", "after_commit"])
def test_uncertain_commit_requires_reopen_and_resolves_by_identity(
    tmp_path: Path, boundary: str
) -> None:
    item = make_artifact("fixture", {"value": 1})

    def fault(point: str) -> None:
        if point == boundary:
            raise RuntimeError("synthetic fault")

    with LearningStore(tmp_path, uuid4(), fault_hook=fault) as store:
        with pytest.raises(RuntimeError, match="synthetic fault"):
            store.put(item)
        with pytest.raises(StoreError, match="^store_poisoned$"):
            store.statistics()
    with LearningStore(tmp_path) as reopened:
        assert reopened.statistics()["entries"] == int(boundary == "after_commit")
        assert reopened.put(item) == item
        assert reopened.statistics()["entries"] == 1


def perform(store: LearningStore, action: dict[str, object]) -> Contract:
    kind = action["kind"]
    if kind == "artifact":
        return store.put(from_data(action["value"], KnowledgeArtifact))
    if kind == "reserve":
        return store.reserve(UUID(str(action["operation_id"])), str(action["request_id"]))
    if kind == "finish":
        return store.finish(UUID(str(action["operation_id"])), str(action["outcome_id"]))
    if kind == "binding":
        return store.bind(UUID(str(action["key"])), str(action["artifact_id"]))
    return store.execute(from_data(action["value"], SkillCommand))


def crash_worker() -> None:
    root, action_file, boundary = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    action = strict_json(action_file.read_text(encoding="utf-8"))

    def fault(point: str) -> None:
        if point == boundary:
            os._exit(79)

    with LearningStore(root, fault_hook=fault) as store:
        perform(store, action)


@pytest.mark.parametrize("kind", ["artifact", "reserve", "finish", "publish", "binding"])
@pytest.mark.parametrize("boundary", ["before_commit", "after_commit"])
def test_actual_process_death_preserves_whole_records_and_retry(
    tmp_path: Path, kind: str, boundary: str
) -> None:
    root = tmp_path / "store"
    operation_id, binding_key = uuid4(), uuid4()
    with LearningStore(root, uuid4()) as store:
        first = candidate(store, "first")
        publish(store, first)
        child = candidate(store, "child", first)
        query = request(store, "extract")
        outcome = store.put(
            make_artifact(
                "generation",
                {"status": "unknown", "text": "", "operation": "extract"},
                (query.artifact_id,),
            )
        )
        action: dict[str, object] = {"kind": kind}
        if kind == "artifact":
            action["value"] = to_data(make_artifact("fixture", {"new": True}))
        elif kind == "reserve":
            action.update(operation_id=str(operation_id), request_id=query.artifact_id)
        elif kind == "finish":
            store.reserve(operation_id, query.artifact_id)
            action.update(operation_id=str(operation_id), outcome_id=outcome.artifact_id)
        elif kind == "binding":
            action.update(key=str(binding_key), artifact_id=query.artifact_id)
        else:
            action["value"] = to_data(
                command(MutationKind.PUBLISH, expected=expected(store, child, first))
            )
        count = store.statistics()["entries"]
    action_file = tmp_path / "action.json"
    action_file.write_text(canonical(action), encoding="utf-8")
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            "from tests.test_skill_store import crash_worker; crash_worker()",
            str(root),
            str(action_file),
            boundary,
        ],
        cwd=Path(__file__).parent.parent,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
        check=False,
    )
    assert process.returncode == 79, process.stderr
    with LearningStore(root) as recovered:
        committed = boundary == "after_commit"
        assert recovered.statistics()["entries"] == count + int(committed)
        if kind == "publish":
            assert recovered.published() == (child if committed else first)
            assert recovered.current(first.revision_id).state == (
                PublicationState.SUPERSEDED if committed else PublicationState.PUBLISHED
            )
        elif kind == "reserve":
            attempt = recovered.attempt(operation_id)
            assert (attempt is not None) == committed
            if attempt is not None:
                assert attempt.outcome_artifact_id is None
        elif kind == "finish":
            attempt = recovered.attempt(operation_id)
            assert attempt is not None
            assert attempt.outcome_artifact_id == (outcome.artifact_id if committed else None)
        elif kind == "binding":
            assert recovered.binding(binding_key) == (query if committed else None)
        result = perform(recovered, action)
        assert perform(recovered, action) == result
        assert recovered.statistics()["entries"] == count + 1


def test_skill_contract_rejects_naive_time_mutable_and_invalid_sources() -> None:
    with pytest.raises(ContractError):
        command(
            MutationKind.CREATE,
            expected=[ExpectedTransition(revision_id=uuid4(), transition_id=uuid4())],  # type: ignore[arg-type]
        )
    with pytest.raises(ContractError):
        replace(command(MutationKind.CREATE), created_at=datetime(2026, 10, 25))
