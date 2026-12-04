"""Actual process death before/after a knowledge commit, including multi-head changes."""

import subprocess
import sys
from pathlib import Path

import pytest

from insrc.domain.codec import to_json
from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import MutationKind, PublicationState
from insrc.knowledge.repository import KnowledgeStore
from tests.knowledge_crash_worker import CRASH_EXIT_CODE
from tests.test_knowledge_lifecycle import (
    command,
    create,
    current_expected,
    publish,
    revision,
    rollback_command,
)

WORKER = Path(__file__).with_name("knowledge_crash_worker.py")


@pytest.mark.parametrize("kind", ["create", "merge", "rollback", "freeze"])
@pytest.mark.parametrize("boundary", ["before_commit", "after_commit"])
def test_process_death_preserves_atomic_states_receipt_and_exact_retry(
    tmp_path: Path, kind: str, boundary: str
) -> None:
    root = tmp_path / "store"
    left, right = revision("crash-left"), revision("crash-right")
    merged = revision("crash-merged", parents=(left, right))
    new_items = (revision("crash-new-1"), revision("crash-new-2"))
    with KnowledgeStore(root) as store:
        create(store, left, right)
        publish(store, left)
        publish(store, right)
        create(store, merged)
        if kind == "create":
            request = command(MutationKind.CREATE, revisions=new_items)
        elif kind == "merge":
            request = command(
                MutationKind.PUBLISH, expected=current_expected(store, merged, left, right)
            )
        elif kind == "rollback":
            request = rollback_command(publish(store, merged, left, right))
        else:
            request = command(MutationKind.FREEZE)
        previous = tuple(store.current(item.revision_id) for item in (left, right, merged))
        published_before = store.published()
        operations_before = store.statistics()["operations"]
    command_file = tmp_path / "command.json"
    command_file.write_text(to_json(request), encoding="utf-8")
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.knowledge_crash_worker",
            str(root),
            str(command_file),
            boundary,
        ],
        cwd=WORKER.parent.parent,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
        check=False,
    )
    assert process.returncode == CRASH_EXIT_CODE, process.stderr
    with KnowledgeStore(root) as recovered:
        if boundary == "before_commit":
            assert recovered.statistics()["operations"] == operations_before
            assert tuple(recovered.current(t.revision_id) for t in previous) == previous
            assert recovered.published() == published_before
            with pytest.raises(StoreError, match="^missing_operation$"):
                recovered.receipt(request.operation_id)
            for item in request.revisions:
                with pytest.raises(StoreError, match="^missing_revision$"):
                    recovered.revision(item.revision_id)
        else:
            durable = recovered.receipt(request.operation_id)
            assert recovered.statistics()["operations"] == operations_before + 1
            for transition in durable.transitions:
                assert recovered.current(transition.revision_id) == transition
            for item in request.revisions:
                assert recovered.revision(item.revision_id) == item
            if durable.snapshot is not None:
                assert recovered.snapshot(durable.snapshot.snapshot_id) == durable.snapshot
        receipt = recovered.execute(request)
        assert recovered.execute(request) == receipt
        assert recovered.statistics()["operations"] == operations_before + 1
        if kind == "merge":
            assert recovered.published() == (merged,)
            assert all(
                recovered.current(item.revision_id).state == PublicationState.SUPERSEDED
                for item in (left, right)
            )
        elif kind == "rollback":
            assert set(recovered.published()) == {left, right}
            assert recovered.current(merged.revision_id).state == PublicationState.CANDIDATE
        elif kind == "create":
            assert recovered.published() == published_before
            assert all(
                recovered.current(item.revision_id).state == PublicationState.CANDIDATE
                for item in new_items
            )
        else:
            assert receipt.snapshot is not None
            assert {entry.revision_id for entry in receipt.snapshot.entries} == {
                item.revision_id for item in published_before
            }
    with KnowledgeStore(root) as reopened:
        assert reopened.receipt(request.operation_id) == receipt
        assert reopened.execute(request) == receipt


def test_second_process_cannot_mutate_an_owned_knowledge_store(tmp_path: Path) -> None:
    root = tmp_path / "store"
    request = command(MutationKind.CREATE, revisions=(revision("owner-conflict"),))
    command_file = tmp_path / "command.json"
    command_file.write_text(to_json(request), encoding="utf-8")
    with KnowledgeStore(root) as store:
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "tests.knowledge_crash_worker",
                str(root),
                str(command_file),
                "none",
            ],
            cwd=WORKER.parent.parent,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=20,
            check=False,
        )
        assert process.returncode != 0
        assert "owner_busy" in process.stderr
        assert store.statistics()["operations"] == 0
    with KnowledgeStore(root) as reopened:
        assert reopened.execute(request).created_revision_ids == (request.revisions[0].revision_id,)
