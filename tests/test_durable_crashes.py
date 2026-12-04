"""True process termination at durable barriers; external ledger counts real fake entries."""

import asyncio
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from insrc.adapters.fakes import SumModel
from insrc.demo import demo_context
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import SCHEMA, RuntimeStore

WORKER = Path(__file__).with_name("durable_crash_worker.py")


def kill_at(root: Path, boundary: str, mode: str) -> None:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    with subprocess.Popen(
        [sys.executable, "-I", str(WORKER), str(root), boundary, mode],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=root.parent,
        env=env,
    ) as child:
        assert child.stdout is not None
        with ThreadPoolExecutor(max_workers=1) as reader:
            line = reader.submit(child.stdout.readline)
            try:
                assert line.result(timeout=15).strip() == "READY"
                child.kill()
            finally:
                if child.poll() is None:
                    child.kill()
                _, error = child.communicate(timeout=5)
        assert child.returncode != 0 and not error


def invoked(root: Path) -> int:
    ledger = root.parent / "external.jsonl"
    if not ledger.exists():
        return 0
    return sum(json.loads(line)["kind"] == "invoked" for line in ledger.read_text().splitlines())


def test_second_process_cannot_acquire_coordinator(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()):
        code = """import sys
from pathlib import Path
from insrc.durable.store import RuntimeStore
from insrc.durable.storage_support import StoreLimits, StoreError
try:
    store = RuntimeStore(Path(sys.argv[1]), StoreLimits.fake())
except StoreError as error:
    print(error.code)
else:
    store.close()
    raise SystemExit(1)
"""
        result = subprocess.run(
            [sys.executable, "-I", "-c", code, str(tmp_path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        assert result.returncode == 0 and result.stdout.strip() == "owner_busy"


@pytest.mark.parametrize(
    "boundary",
    ["head_written", "event_written", "receipt_written", "before_commit", "after_commit"],
)
def test_killed_append_all_or_none(tmp_path: Path, boundary: str) -> None:
    root = tmp_path / "store"
    kill_at(root, boundary, "append")
    with RuntimeStore(root, StoreLimits.fake()) as store:
        service = DurableRollout(demo_context(), store, SumModel(), DurableFakeTools(store))
        receipt = store.get_receipt(service.command_id("create"))
        assert (receipt is not None) == (boundary == "after_commit")
        assert len(tuple(store.iter_events(demo_context().run_id))) == int(receipt is not None)
        service.start()
        assert store.state(demo_context().run_id).seq == 1
        assert invoked(root) == 0


@pytest.mark.parametrize(
    "boundary",
    [
        "model_requested",
        "proposal_stored",
        "decision_stored",
        "execution_started",
        "tool_returned",
        "result_stored",
        "observation_stored",
    ],
)
def test_killed_runtime_preserves_knowledge_of_execution(tmp_path: Path, boundary: str) -> None:
    root = tmp_path / "store"
    kill_at(root, boundary, "runtime")
    before = invoked(root)
    with RuntimeStore(root, StoreLimits.fake()) as store:
        tools = DurableFakeTools(store, ledger=tmp_path / "external.jsonl")
        service = DurableRollout(demo_context(), store, SumModel(), tools)
        state = asyncio.run(service.run())
        if boundary == "model_requested":
            assert state.status == "failed" and state.result and state.result.error
            assert "unknown" in state.result.error.message
            assert invoked(root) == 0
        elif boundary in {"execution_started", "tool_returned"}:
            assert state.blocked and invoked(root) == before
            assert not tools.invocations
            recovered = asyncio.run(service.run(recover=True))
            assert recovered.status == "completed" and invoked(root) == 1
            assert recovered.executions == (2 if boundary == "execution_started" else 1)
        else:
            assert state.status == "completed" and invoked(root) == 1
        assert store.state(demo_context().run_id, rebuild=True) == service.state


@pytest.mark.parametrize(
    "boundary",
    ["head_written", "event_written", "receipt_written", "before_commit", "after_commit"],
)
def test_killed_final_transaction_reuses_canonical_proposal(tmp_path: Path, boundary: str) -> None:
    root = tmp_path / "store"
    kill_at(root, boundary, "final")
    with RuntimeStore(root, StoreLimits.fake()) as store:
        state = store.state(demo_context().run_id, rebuild=True)
        assert (state.result is not None) == (boundary == "after_commit")
        service = DurableRollout(demo_context(), store, SumModel(), DurableFakeTools(store))
        assert asyncio.run(service.run()).status == "completed"
        assert invoked(root) == 1 and service.state.seq == 11


@pytest.mark.parametrize(
    "boundary", ["file_published", "artifact_registered", "before_commit", "after_commit"]
)
def test_killed_file_database_boundary_has_only_registered_or_orphan(
    tmp_path: Path, boundary: str
) -> None:
    root = tmp_path / "store"
    kill_at(root, boundary, "artifact")
    with RuntimeStore(root, StoreLimits.fake()) as store:
        references = [row[0] for row in store.connection.execute("SELECT sha256 FROM artifacts")]
        assert bool(references) == (boundary == "after_commit")
        assert len(list(store.files.orphan_paths(set(references)))) == int(not references)
        if references:
            state = store.state(demo_context().run_id, rebuild=True)
            store.files.verify(state.context.input.images[0])


@pytest.mark.parametrize(
    "boundary",
    [*(f"migration_statement:{i}" for i in range(1, len(SCHEMA) + 1)), "migration_before_commit"],
)
def test_killed_migration_is_restarted_atomically(tmp_path: Path, boundary: str) -> None:
    root = tmp_path / "store"
    kill_at(root, boundary, "migration")
    with RuntimeStore(root, StoreLimits.fake()) as store:
        assert store.connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert not store.recovery_candidates()
