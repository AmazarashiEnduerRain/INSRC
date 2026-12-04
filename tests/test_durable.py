"""Durable contracts, commands, artifact integrity, recovery and maintenance boundaries."""

import asyncio
import io
import json
import sqlite3
import threading
import time
import tracemalloc
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from insrc.adapters.fakes import Reply, ScriptedModel, SumModel
from insrc.demo import demo_context
from insrc.domain.codec import ContractError, from_json, to_json
from insrc.domain.contracts import (
    ModelRequested,
    RunStarted,
    ToolResult,
    ToolStatus,
)
from insrc.durable.backup import audit, backup, restore
from insrc.durable.contracts import (
    AppendCommand,
    AttemptCompleted,
    CallSkipped,
    DurableEvent,
    Fact,
    OutcomeUnknown,
    QueryStatus,
    RecoveryKind,
    RunState,
)
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreError, StoreLimits
from insrc.durable.store import RuntimeStore


class Boundary(Exception):
    pass


def stop_at(boundary: str) -> Callable[[str], None]:
    def fault(name: str) -> None:
        if name == boundary:
            raise Boundary(name)

    return fault


def create_command(store: RuntimeStore) -> AppendCommand:
    context = demo_context()
    return AppendCommand(
        target=store.identity,
        command_id=uuid4(),
        run_id=context.run_id,
        kind="create",
        expected_seq=0,
        facts=(Fact(payload=RunStarted(context=context)),),
    )


def prepare_call(
    store: RuntimeStore, tools: DurableFakeTools, *, boundary: str = "decision_stored"
) -> DurableRollout:
    service = DurableRollout(demo_context(), store, SumModel(), tools, fault=stop_at(boundary))
    with pytest.raises(Boundary):
        asyncio.run(service.run())
    service.fault = lambda _: None
    return service


def test_persistent_demo_roundtrip_and_repeat(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        tools, model = DurableFakeTools(store), SumModel()
        service = DurableRollout(demo_context(), store, model, tools)
        state = asyncio.run(service.run())
        assert state.status == "completed" and state.seq == 11
        assert state.result and state.result.final_answer and state.result.final_answer.text == "42"
        assert store.state(state.context.run_id, rebuild=True) == state
        assert from_json(to_json(state), RunState) == state
        events = tuple(store.iter_events(state.context.run_id))
        assert all(from_json(to_json(event), DurableEvent) == event for event in events)
        assert (
            store.get_action(state.context.run_id, state.actions[0].action_id) == state.actions[0]
        )
        assert asyncio.run(service.run()) == state and len(tools.invocations) == 1
        audit(store)
    with RuntimeStore(tmp_path, StoreLimits.fake()) as reopened:
        assert reopened.state(state.context.run_id, rebuild=True) == state
        new_tools = DurableFakeTools(reopened)
        assert (
            asyncio.run(DurableRollout(demo_context(), reopened, SumModel(), new_tools).run())
            == state
        )
        assert not new_tools.invocations


def test_receipts_conflicts_and_compare_and_swap(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        command = create_command(store)
        receipt = store.append(command)
        assert receipt.accepted and store.append(command) == receipt
        for changed in (
            replace(command, kind="other"),
            replace(command, run_id=uuid4()),
            replace(command, expected_seq=1),
        ):
            with pytest.raises(StoreError, match="command_conflict"):
                store.append(changed)
        stale = replace(command, command_id=uuid4())
        rejected = store.append(stale)
        assert rejected.error == "stale_sequence" and store.append(stale) == rejected
        with ThreadPoolExecutor(max_workers=4) as pool:
            replies = list(pool.map(store.append, [command] * 12))
        assert all(r == receipt for r in replies)
        state = store.state(command.run_id)

        def request() -> AppendCommand:
            action = uuid4()
            return replace(
                command,
                command_id=uuid4(),
                kind="request",
                expected_seq=1,
                facts=(
                    Fact(
                        payload=ModelRequested(action_id=action, proposal_id=uuid4(), step=1),
                        action_id=action,
                        cause_id=state.last_event_id,
                    ),
                ),
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            competition = list(pool.map(store.append, [request(), request()]))
        assert sum(r.accepted for r in competition) == 1
        assert store.state(command.run_id, rebuild=True).seq == 2


@pytest.mark.parametrize(
    "point", ["head_written", "event_written", "receipt_written", "before_commit"]
)
def test_transaction_exception_rolls_back(tmp_path: Path, point: str) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        command = create_command(store)
        store.fault = stop_at(point)
        with pytest.raises(Boundary):
            store.append(command)
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        assert store.get_receipt(command.command_id) is None
        assert not tuple(store.iter_events(command.run_id))
        assert store.append(command).accepted


def test_old_owner_completion_is_rejected(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        tools = DurableFakeTools(store)
        service = prepare_call(store, tools, boundary="execution_started")
        state = service.state
        action, call = state.actions[-1], state.actions[-1].calls[0]
        attempt = call.attempts[-1]
        output = asyncio.run(
            tools.execute(service.context, call.call, call.policy, attempt.attempt_id)
        )
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        command = AppendCommand(
            target=store.identity,
            command_id=uuid4(),
            run_id=state.context.run_id,
            expected_seq=state.seq,
            kind="late-result",
            facts=(
                Fact(
                    payload=AttemptCompleted(attempt_id=attempt.attempt_id, result=output),
                    action_id=action.action_id,
                    cause_id=attempt.start_event_id,
                ),
            ),
        )
        assert store.append(command).error == "invalid_transition"
        assert store.state(state.context.run_id).actions[-1].calls[0].result is None


def test_partial_batch_reconciled_failure_skips_remaining(tmp_path: Path) -> None:
    batch = Reply(calls=tuple(("sum", '{"a":1,"b":2}') for _ in range(3)))
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        tools = DurableFakeTools(store)
        model = ScriptedModel((batch, Reply(text="<answer>known failure</answer>")))

        def fail_second(name: str) -> None:
            if name == "result_stored" and len(tools.invocations) == 1:
                tools.fail = True
            if name == "tool_returned" and len(tools.invocations) == 2:
                raise Boundary(name)

        service = DurableRollout(demo_context(), store, model, tools, fault=fail_second)
        with pytest.raises(Boundary):
            asyncio.run(service.run())
        service.fault = lambda _: None
        assert asyncio.run(service.run()).blocked
        assert service.state.actions[0].calls[2].result is None
        state = asyncio.run(service.run(recover=True))
        assert [c.result.status if c.result else None for c in state.actions[0].calls] == [
            ToolStatus.SUCCEEDED,
            ToolStatus.FAILED,
            ToolStatus.SKIPPED,
        ]
        assert len(tools.invocations) == 2
        assert (
            sum(
                isinstance(e.fact.payload, CallSkipped)
                for e in store.iter_events(service.context.run_id)
            )
            == 1
        )


@pytest.mark.parametrize("mutation", ["action", "run", "cause", "attempt", "artifact"])
def test_cross_owner_result_facts_are_rejected(tmp_path: Path, mutation: str) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        tools = DurableFakeTools(store)
        service = prepare_call(store, tools, boundary="execution_started")
        state = service.state
        action, call = state.actions[0], state.actions[0].calls[0]
        attempt = call.attempts[0]
        output = ToolResult(call_id=call.call.call_id, status=ToolStatus.SUCCEEDED, text="42")
        if mutation == "artifact":
            ref = store.files.prepare(
                io.BytesIO(b"foreign owner"),
                run_id=state.context.run_id,
                action_id=uuid4(),
                media_type="text/plain",
            )
            output = replace(output, artifacts=(ref,))
        command = AppendCommand(
            target=store.identity,
            command_id=uuid4(),
            run_id=state.context.run_id,
            kind="result",
            expected_seq=state.seq,
            facts=(
                Fact(
                    payload=AttemptCompleted(
                        attempt_id=uuid4() if mutation == "attempt" else attempt.attempt_id,
                        result=output,
                    ),
                    action_id=uuid4() if mutation == "action" else action.action_id,
                    cause_id=uuid4() if mutation == "cause" else attempt.start_event_id,
                ),
            ),
        )
        if mutation == "run":
            command = replace(command, run_id=uuid4(), expected_seq=0)
        assert store.append(command).error == "invalid_transition"
        assert store.state(state.context.run_id, rebuild=True).seq == state.seq
        assert not tools.invocations


def test_duplicate_approval_new_command_and_lone_final_rejected(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        service = prepare_call(store, DurableFakeTools(store))
        decision = list(store.iter_events(service.context.run_id))[-1].fact
        assert not store.append(
            AppendCommand(
                target=store.identity,
                command_id=uuid4(),
                run_id=service.context.run_id,
                kind="duplicate",
                expected_seq=service.state.seq,
                facts=(decision,),
            )
        ).accepted
        asyncio.run(service.run())
        state = service.state
        events = tuple(store.iter_events(service.context.run_id))
        assert state.result and events[-2].fact.payload.final_answer == state.result.final_answer  # type: ignore[union-attr]
        assert events[-1].fact.cause_id == events[-2].event_id


def test_query_reservation_crash_is_charged_without_reissuing_query(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        tools = DurableFakeTools(store, recovery=RecoveryKind.UNCONFIRMED)
        service = prepare_call(store, tools, boundary="execution_started")
        service.fault = stop_at("query_requested")
        with pytest.raises(Boundary):
            asyncio.run(service.run(recover=True))
        assert not tools.queries
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        tools = DurableFakeTools(store, recovery=RecoveryKind.UNCONFIRMED)
        service = DurableRollout(demo_context(), store, SumModel(), tools)
        state = asyncio.run(service.run(recover=True))
        call = state.actions[0].calls[0]
        assert state.blocked and len(call.query_ids) == 1 and call.query_seconds == 3
        assert not tools.queries and call.pending_query is None


def test_stateful_policy_and_adapter_scope_changes_block(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        tools = DurableFakeTools(store, recovery=RecoveryKind.IDEMPOTENT)
        service = prepare_call(store, tools, boundary="execution_started")
        call = service.state.actions[0].calls[0]
        assert not tools.compatible(replace(call.policy, scope="different account"))
        assert not tools.compatible(replace(call.policy, session_ref="lost-session"))
        tools.recovery = RecoveryKind.UNCONFIRMED
        assert asyncio.run(service.run(recover=True)).blocked
        assert not tools.queries and not tools.invocations


def test_reader_limits_and_run_maintenance_exclusion(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        with RuntimeStore(tmp_path, StoreLimits.fake(), read_only=True):
            with RuntimeStore(tmp_path, StoreLimits.fake(), read_only=True):
                with pytest.raises(StoreError, match="reader_limit"):
                    RuntimeStore(tmp_path, StoreLimits.fake(), read_only=True)
        with store.claim_run(uuid4()):
            with pytest.raises(StoreError, match="run_busy"):
                with store.claim_run(uuid4()):
                    pytest.fail("second run admitted")
            with pytest.raises(StoreError, match="maintenance_busy"):
                backup(store, tmp_path.parent / (tmp_path.name + "-backup"))


def test_backpressure_bounds_pending_commands(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, replace(StoreLimits.fake(), max_pending_commands=1)) as store:
        entered, release = threading.Event(), threading.Event()

        def hold(name: str) -> None:
            if name == "head_written":
                entered.set()
                if not release.wait(3):
                    raise RuntimeError("Test release missing")

        store.fault = hold
        command = create_command(store)
        with ThreadPoolExecutor(max_workers=1) as worker:
            future = worker.submit(store.append, command)
            try:
                assert entered.wait(2)
                with pytest.raises(StoreError, match="backpressure"):
                    store.append(command)
            finally:
                release.set()
            assert future.result().accepted


@pytest.mark.parametrize("field,value", [("max_event_bytes", 700), ("max_state_bytes", 700)])
def test_event_and_history_limits_keep_rejected_receipt(
    tmp_path: Path, field: str, value: int
) -> None:
    with RuntimeStore(tmp_path, replace(StoreLimits.fake(), **{field: value})) as store:
        command = create_command(store)
        assert store.append(command).error == "invalid_transition"
        assert not tuple(store.iter_events(command.run_id))


@pytest.mark.parametrize(
    "field,value",
    [("max_transaction_bytes", 700), ("max_pending_bytes", 700), ("max_store_bytes", 100)],
)
def test_resource_refusals_do_not_create_success(tmp_path: Path, field: str, value: int) -> None:
    if field == "max_store_bytes":
        with pytest.raises(StoreError, match="storage_limit"):
            RuntimeStore(tmp_path, replace(StoreLimits.fake(), **{field: value}))
        return
    with RuntimeStore(tmp_path, replace(StoreLimits.fake(), **{field: value})) as store:
        command = create_command(store)
        with pytest.raises(StoreError, match="append_limit|backpressure|storage_limit"):
            store.append(command)
        assert store.get_receipt(command.command_id) is None


def test_large_artifact_uses_bounded_buffer(tmp_path: Path) -> None:
    source = io.BytesIO(b"x" * (6 * 1024 * 1024))
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        tracemalloc.start()
        try:
            ref = store.files.prepare(
                source, run_id=uuid4(), action_id=None, media_type="text/plain"
            )
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert ref.byte_size == 6 * 1024 * 1024 and peak < 1024 * 1024
        assert store.files.blob_path(ref.sha256).stat().st_size == ref.byte_size


def test_backup_missing_blob_and_incomplete_restore_are_rejected(tmp_path: Path) -> None:
    root = tmp_path / "live"
    with RuntimeStore(root, StoreLimits.fake()) as store:
        context = demo_context()
        ref = store.files.prepare(
            io.BytesIO(b"image"),
            run_id=context.run_id,
            action_id=None,
            media_type="image/png",
            width=1,
            height=1,
        )
        context = replace(context, input=replace(context.input, images=(ref,)))
        store.append(
            replace(create_command(store), facts=(Fact(payload=RunStarted(context=context)),))
        )
        backup(store, tmp_path / "backup")
    (tmp_path / "backup" / "blobs" / ref.sha256[:2] / ref.sha256).unlink()
    with pytest.raises(StoreError, match="backup_integrity"):
        restore(tmp_path / "backup", tmp_path / "restored", StoreLimits.fake())
    (root / "restore.incomplete").write_text("unfinished")
    with pytest.raises(StoreError, match="incomplete_restore"):
        RuntimeStore(root, StoreLimits.fake())


def test_path_traversal_and_unrecognized_database_are_preserved(tmp_path: Path) -> None:
    with pytest.raises(StoreError, match="unsafe_root"):
        RuntimeStore(tmp_path / ".." / "escape", StoreLimits.fake())
    path = tmp_path / "runtime.sqlite"
    other = sqlite3.connect(path)
    try:
        other.execute("CREATE TABLE unrelated(value TEXT)")
        other.commit()
    finally:
        other.close()
    original = path.read_bytes()
    with pytest.raises(StoreError, match="unrecognized_store"):
        RuntimeStore(tmp_path, StoreLimits.fake())
    assert path.read_bytes() == original


def test_windows_locked_blob_and_staging_io_failure(tmp_path: Path) -> None:
    import sys

    if sys.platform != "win32":
        pytest.skip("Windows byte-range locking fixture")
    import msvcrt

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        ref = store.files.prepare(
            io.BytesIO(b"locked bytes"), run_id=uuid4(), action_id=None, media_type="text/plain"
        )
        with store.files.blob_path(ref.sha256).open("r+b") as locked:
            msvcrt.locking(locked.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                with pytest.raises(StoreError, match="artifact_missing_or_io"):
                    store.files.verify(ref)
            finally:
                locked.seek(0)
                msvcrt.locking(locked.fileno(), msvcrt.LK_UNLCK, 1)


def test_busy_wait_is_bounded(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, replace(StoreLimits.fake(), write_timeout_seconds=0.04)) as store:
        command = create_command(store)
        other = sqlite3.connect(store.db_path, isolation_level=None)
        try:
            other.execute("BEGIN IMMEDIATE")
            start = time.monotonic()
            with pytest.raises(StoreError, match="store_busy"):
                store.append(command)
            assert time.monotonic() - start < 1
        finally:
            other.close()


def test_idempotent_retry_uses_original_key_and_single_fake_effect(tmp_path: Path) -> None:
    ledger = tmp_path / "external.jsonl"
    root = tmp_path / "runtime"
    with RuntimeStore(root, StoreLimits.fake()) as store:
        tools = DurableFakeTools(store, recovery=RecoveryKind.IDEMPOTENT, ledger=ledger)
        prepare_call(store, tools, boundary="tool_returned")
    with RuntimeStore(root, StoreLimits.fake()) as store:
        tools = DurableFakeTools(
            store, recovery=RecoveryKind.IDEMPOTENT, ledger=ledger, query_status=QueryStatus.UNKNOWN
        )
        service = DurableRollout(demo_context(), store, SumModel(), tools)
        state = asyncio.run(service.run(recover=True))
        assert state.status == "completed" and state.executions == 2
        entries = [json.loads(line) for line in ledger.read_text().splitlines()]
        assert sum(e["kind"] == "invoked" for e in entries) == 2
        assert sum(e["kind"] == "result" for e in entries) == 1
        assert len({e["key"] for e in entries}) == 1


def test_retry_budget_cannot_be_refreshed_by_restart(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        service = prepare_call(store, DurableFakeTools(store), boundary="execution_started")
        service.fault = stop_at("execution_started")
        with pytest.raises(Boundary):
            asyncio.run(service.run(recover=True))
    for _ in range(3):
        with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
            tools = DurableFakeTools(store)
            service = DurableRollout(demo_context(), store, SumModel(), tools)
            state = asyncio.run(service.run(recover=True))
            assert state.blocked and state.executions == 2 and not tools.invocations


def test_missing_input_stops_before_model_request(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        context = demo_context()
        ref = store.files.prepare(
            io.BytesIO(b"input"),
            run_id=context.run_id,
            action_id=None,
            media_type="image/png",
            width=1,
            height=1,
        )
        context = replace(context, input=replace(context.input, images=(ref,)))
        service = DurableRollout(context, store, SumModel(), DurableFakeTools(store))
        service.start()
        store.files.blob_path(ref.sha256).unlink()
        with pytest.raises(StoreError, match="artifact_missing_or_io"):
            asyncio.run(service.run())
        assert service.state.seq == 1


def test_changed_limits_require_explicit_maintenance_design(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()):
        pass
    with pytest.raises(StoreError, match="limits_mismatch"):
        RuntimeStore(tmp_path, replace(StoreLimits.fake(), max_store_bytes=256 * 1024 * 1024))


def test_backup_rejects_missing_receipt_even_with_valid_event_chain(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path / "live", StoreLimits.fake()) as store:
        command = create_command(store)
        store.append(command)
        store.connection.execute(
            "DELETE FROM receipts WHERE command_id=?", (str(command.command_id),)
        )
        with pytest.raises(StoreError, match="receipt_integrity"):
            backup(store, tmp_path / "backup")
        assert not (tmp_path / "backup").exists()


def test_disk_free_refusal_and_transaction_count_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        command = create_command(store)
        with pytest.raises(StoreError, match="append_limit"):
            store.append(replace(command, facts=command.facts * 65))
        usage = shutil.disk_usage(tmp_path)
        monkeypatch.setattr(shutil, "disk_usage", lambda _: usage._replace(free=0))
        with pytest.raises(StoreError, match="storage_limit"):
            store.append(command)
        with pytest.raises(StoreError, match="storage_limit"):
            store.files.prepare(
                io.BytesIO(b"content"), run_id=uuid4(), action_id=None, media_type="text/plain"
            )
        assert store.get_receipt(command.command_id) is None


def test_multiple_runs_keep_sequences_and_candidate_pagination_separate(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        commands = []
        for _ in range(8):
            context = replace(demo_context(), run_id=uuid4())
            commands.append(
                AppendCommand(
                    target=store.identity,
                    command_id=uuid4(),
                    run_id=context.run_id,
                    kind="create",
                    expected_seq=0,
                    facts=(Fact(payload=RunStarted(context=context)),),
                )
            )
        with ThreadPoolExecutor(max_workers=4) as pool:
            receipts = list(pool.map(store.append, commands))
        assert all(r.accepted for r in receipts)
        for command in commands:
            events = tuple(store.iter_events(command.run_id))
            assert len(events) == 1 and events[0].run_id == command.run_id and events[0].seq == 1
        ids: list[UUID] = []
        cursor: UUID | None = None
        while page := store.recovery_candidates(after=cursor, limit=3):
            ids.extend(page)
            cursor = page[-1]
        assert ids == sorted((c.run_id for c in commands), key=str)


def test_commit_ack_loss_reads_original_receipt(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        command = create_command(store)
        store.fault = stop_at("after_commit")
        with pytest.raises(StoreError, match="commit_unknown"):
            store.append(command)
        receipt = store.get_receipt(command.command_id)
        assert receipt and receipt.accepted
        assert store.append(command) == receipt
        assert store.state(command.run_id).seq == 1


def test_high_water_cursor_cache_repair_and_unknown_version(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        service = DurableRollout(demo_context(), store, SumModel(), DurableFakeTools(store))
        service.start()
        page = store.read_page(demo_context().run_id, limit=1)
        asyncio.run(service.run())
        assert not store.read_page(demo_context().run_id, page.cursor).events
        page = store.read_page(demo_context().run_id, limit=2)
        seqs = [e.seq for e in page.events]
        while page.has_more:
            page = store.read_page(demo_context().run_id, page.cursor, limit=2)
            seqs.extend(e.seq for e in page.events)
        assert seqs == list(range(1, 12))
        with pytest.raises(StoreError, match="cursor_mismatch"):
            store.read_page(uuid4(), page.cursor)
        with pytest.raises(StoreError, match="page_too_small"):
            store.read_page(demo_context().run_id, byte_limit=1)
        store.connection.execute("UPDATE runs SET state='{}'")
        assert store.state(demo_context().run_id).status == "completed"
        event = next(store.iter_events(demo_context().run_id))
        with pytest.raises(ContractError):
            from_json(
                to_json(event).replace('"insrc.runtime/v2"', '"insrc.runtime/v99"'), DurableEvent
            )
        store.connection.execute("UPDATE events SET sha256='corrupt' WHERE seq=1")
        with pytest.raises(StoreError, match="event_integrity"):
            store.state(demo_context().run_id, rebuild=True)


def test_execution_gate_rejects_forged_or_changed_input(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        tools = DurableFakeTools(store)
        service = prepare_call(store, tools)
        call = service.state.actions[-1].calls[0]
        with pytest.raises(StoreError, match="execution_not_authorized"):
            asyncio.run(tools.execute(service.context, call.call, call.policy, uuid4()))
        service.fault = stop_at("execution_started")
        with pytest.raises(Boundary):
            asyncio.run(service.run())
        call = service.state.actions[-1].calls[0]
        attempt = call.attempts[-1].attempt_id
        changed = replace(call.call, arguments_json='{"a":1,"b":2}')
        with pytest.raises(StoreError, match="execution_not_authorized"):
            asyncio.run(tools.execute(service.context, changed, call.policy, attempt))
        assert not tools.invocations
        output = asyncio.run(tools.execute(service.context, call.call, call.policy, attempt))
        assert output.text == "42"
        with pytest.raises(StoreError, match="execution_not_authorized"):
            asyncio.run(tools.execute(service.context, call.call, call.policy, attempt))


@pytest.mark.parametrize(
    "boundary", ["proposal_stored", "decision_stored", "result_stored", "observation_stored"]
)
def test_resume_known_boundaries_without_duplicate_execution(tmp_path: Path, boundary: str) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        tools = DurableFakeTools(store)
        service = prepare_call(store, tools, boundary=boundary)
        state = asyncio.run(service.run())
        assert state.status == "completed" and len(tools.invocations) == 1


@pytest.mark.parametrize(
    "recovery,status,expected",
    [
        (RecoveryKind.READ_ONLY, QueryStatus.UNKNOWN, "completed"),
        (RecoveryKind.IDEMPOTENT, QueryStatus.UNKNOWN, "completed"),
        (RecoveryKind.IDEMPOTENT, QueryStatus.PENDING, "recovery_blocked"),
        (RecoveryKind.UNCONFIRMED, QueryStatus.UNKNOWN, "recovery_blocked"),
        (RecoveryKind.UNCONFIRMED, QueryStatus.NOT_EXECUTED, "completed"),
    ],
)
def test_recovery_classifications(
    tmp_path: Path, recovery: RecoveryKind, status: QueryStatus, expected: str
) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        tools = DurableFakeTools(store, recovery=recovery, query_status=status)
        service = prepare_call(store, tools, boundary="execution_started")
        assert asyncio.run(service.run()).status == "recovery_blocked"
        assert not tools.invocations
        state = asyncio.run(service.run(recover=True))
        assert state.status == expected
        assert len(tools.invocations) == int(expected == "completed")
        assert len(state.actions[0].calls[0].attempts) == (2 if expected == "completed" else 1)
        assert store.state(service.context.run_id, rebuild=True) == state


def test_expired_key_stays_blocked_and_query_budget_survives_restart(tmp_path: Path) -> None:
    expired = datetime(2000, 1, 1, tzinfo=UTC)
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        tools = DurableFakeTools(store, recovery=RecoveryKind.IDEMPOTENT, valid_until=expired)
        service = prepare_call(store, tools, boundary="execution_started")
        assert asyncio.run(service.run(recover=True)).blocked
        assert not tools.invocations
    for _ in range(4):
        with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
            tools = DurableFakeTools(store, recovery=RecoveryKind.IDEMPOTENT, valid_until=expired)
            service = DurableRollout(demo_context(), store, SumModel(), tools)
            assert asyncio.run(service.run(recover=True)).blocked
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        call = store.state(demo_context().run_id).actions[0].calls[0]
        assert len(call.query_ids) == 3 and call.query_seconds == 9.0


def test_late_completion_requires_quiescence_and_reconciliation(tmp_path: Path) -> None:
    async def scenario(store: RuntimeStore) -> None:
        context = replace(
            demo_context(), config=replace(demo_context().config, tool_timeout_seconds=0.01)
        )
        tools = DurableFakeTools(store, delay=0.06, ignore_cancel=True)
        service = DurableRollout(context, store, SumModel(), tools)
        state = await service.run()
        assert state.blocked
        with pytest.raises(StoreError, match="execution_still_active"):
            store.close()
        assert (await service.run(recover=True)).blocked
        assert not tools.queries
        assert await service.drain()
        result = await service.run(recover=True)
        assert result.status == "completed" and len(tools.invocations) == 1
        assert len(tools.queries) == 1
        assert (
            sum(
                isinstance(e.fact.payload, AttemptCompleted)
                for e in store.iter_events(context.run_id)
            )
            == 0
        )
        assert (
            sum(
                isinstance(e.fact.payload, OutcomeUnknown)
                for e in store.iter_events(context.run_id)
            )
            == 1
        )

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        asyncio.run(scenario(store))


def test_partial_batch_waits_then_resumes_only_unstarted_members(tmp_path: Path) -> None:
    batch = Reply(calls=tuple(("sum", '{"a":1,"b":2}') for _ in range(3)))
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        tools = DurableFakeTools(store)
        model = ScriptedModel((batch, Reply(text="<answer>9</answer>")))

        def second_return(name: str) -> None:
            if name == "tool_returned" and len(tools.invocations) == 2:
                raise Boundary(name)

        service = DurableRollout(demo_context(), store, model, tools, fault=second_return)
        with pytest.raises(Boundary):
            asyncio.run(service.run())
        service.fault = lambda _: None
        state = asyncio.run(service.run())
        assert state.blocked and state.actions[0].calls[2].attempts == ()
        state = asyncio.run(service.run(recover=True))
        assert state.status == "completed" and len(tools.invocations) == 3
        assert all(
            c.result and c.result.status is ToolStatus.SUCCEEDED for c in state.actions[0].calls
        )


def test_artifact_dedup_provenance_orphans_and_integrity(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        context = demo_context()
        first = store.files.prepare(
            io.BytesIO(b"synthetic-image"),
            run_id=context.run_id,
            action_id=None,
            media_type="image/png",
            width=1,
            height=1,
        )
        second = store.files.prepare(
            io.BytesIO(b"synthetic-image"),
            run_id=uuid4(),
            action_id=None,
            media_type="image/png",
            width=1,
            height=1,
        )
        assert first.sha256 == second.sha256 and first.artifact_id != second.artifact_id
        assert len(list(store.files.orphan_paths(set()))) == 1
        context = replace(context, input=replace(context.input, images=(first,)))
        command = replace(create_command(store), facts=(Fact(payload=RunStarted(context=context)),))
        assert store.append(command).accepted
        assert store.artifact(first.artifact_id) == first
        assert not list(store.files.orphan_paths({first.sha256}))
        store.files.blob_path(first.sha256).write_bytes(b"tampered")
        with pytest.raises(StoreError, match="artifact_integrity"):
            store.files.verify(first)
        assert store.append(command).accepted  # Receipt retry does not reread mutable files.
        store.files.blob_path(first.sha256).unlink()
        with pytest.raises(StoreError, match="artifact_missing_or_io"):
            store.files.verify(first)


def test_backup_restore_fences_even_runs_absent_from_snapshot(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path / "live", StoreLimits.fake()) as store:
        old_command = create_command(store)
        old_cursor = store.read_page(old_command.run_id).cursor
        backup(store, tmp_path / "backup")
        assert store.append(old_command).accepted
    identity = restore(tmp_path / "backup", tmp_path / "restored", StoreLimits.fake())
    assert identity.store_id == old_command.target.store_id and identity != old_command.target
    with RuntimeStore(tmp_path / "restored", StoreLimits.fake()) as store:
        with pytest.raises(StoreError, match="generation_mismatch"):
            store.append(old_command)
        with pytest.raises(StoreError, match="cursor_mismatch"):
            store.read_page(old_command.run_id, old_cursor)
        assert store.get_receipt(old_command.command_id) is None
    with RuntimeStore(tmp_path / "live", StoreLimits.fake()) as store:
        backup(store, tmp_path / "backup2")
    restore(tmp_path / "backup2", tmp_path / "restored2", StoreLimits.fake())
    with RuntimeStore(tmp_path / "restored2", StoreLimits.fake()) as store:
        assert store.is_quarantined(old_command.run_id)
        assert not store.recovery_candidates()
        service = DurableRollout(demo_context(), store, SumModel(), DurableFakeTools(store))
        with pytest.raises(StoreError, match="restore_quarantined"):
            asyncio.run(service.run(recover=True))


def test_migration_owner_and_read_only_guards(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        with pytest.raises(StoreError, match="owner_busy"):
            RuntimeStore(tmp_path, StoreLimits.fake())
        with RuntimeStore(tmp_path, StoreLimits.fake(), read_only=True) as reader:
            assert reader.identity == store.identity
            with pytest.raises(StoreError, match="read_only"):
                reader.append(create_command(store))
        store.connection.execute("UPDATE store_meta SET checksum='changed'")
    with pytest.raises(StoreError, match="migration_mismatch"):
        RuntimeStore(tmp_path, StoreLimits.fake())


def test_limits_busy_and_failed_stream_do_not_fabricate_receipts(tmp_path: Path) -> None:
    limits = replace(StoreLimits.fake(), max_artifact_bytes=4)
    with RuntimeStore(tmp_path, limits) as store:
        with pytest.raises(StoreError, match="storage_limit"):
            store.files.prepare(
                io.BytesIO(b"12345"), run_id=uuid4(), action_id=None, media_type="text/plain"
            )
        assert len(list(store.files.orphan_paths(set()))) == 1
        other = sqlite3.connect(store.db_path, isolation_level=None)
        try:
            other.execute("BEGIN IMMEDIATE")
            command = create_command(store)
            with pytest.raises(StoreError, match="store_busy"):
                store.append(command)
            assert store.get_receipt(command.command_id) is None
        finally:
            other.close()
        assert store.append(command).accepted
