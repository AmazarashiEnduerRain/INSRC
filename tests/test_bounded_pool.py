"""Bounded execution, foreground admission, and cancellation that preserves permits."""

import asyncio
import json
from collections.abc import Callable
from typing import Any

import pytest

from insrc.domain.codec import ContractError, from_json, to_json
from insrc.durable.storage_support import StoreError
from insrc.evaluation.pool import (
    LATENCY_SAMPLES,
    MAX_ADMISSION_WAITERS,
    BoundedPool,
    PoolConfig,
)


async def until(predicate: Callable[[], bool]) -> None:
    async with asyncio.timeout(3):
        while not predicate():
            await asyncio.sleep(0)


class Gate:
    def __init__(self, *, resist: bool = False) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.resist = resist
        self.cancel_count = 0

    async def __call__(self) -> None:
        self.started.set()
        while True:
            try:
                await self.release.wait()
                return
            except asyncio.CancelledError:
                self.cancel_count += 1
                self.cancelled.set()
                if not self.resist:
                    raise


async def nothing() -> None:
    return


def test_config_round_trip_and_defaults() -> None:
    config = PoolConfig()
    assert (config.workers, config.queue_capacity, config.foreground_slots) == (8, 16, 1)
    assert from_json(to_json(config), PoolConfig) == config
    assert config.schema_version == "insrc.scheduler/v1"


@pytest.mark.parametrize(
    "options",
    [
        {"workers": 0},
        {"workers": 9},
        {"workers": True},
        {"queue_capacity": 0},
        {"queue_capacity": 257},
        {"foreground_slots": -1},
        {"foreground_slots": 8},
        {"workers": 1},
        {"foreground_slots": False},
    ],
)
def test_invalid_configuration_is_rejected(options: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        PoolConfig(**options)


def test_pool_requires_context_and_rejects_reopening() -> None:
    async def scenario() -> None:
        pool = BoundedPool(PoolConfig())
        with pytest.raises(StoreError, match="pool_not_started"):
            await pool.submit("new", nothing)
        async with pool:
            with pytest.raises(StoreError, match="pool_already_started"):
                await pool.__aenter__()
        assert pool.snapshot()["state"] == "closed"
        with pytest.raises(StoreError, match="pool_closed"):
            await pool.submit("closed", nothing)
        await pool.close()

    asyncio.run(scenario())


def test_execution_and_queue_are_bounded_without_waiting_work_tasks() -> None:
    async def scenario() -> None:
        async with BoundedPool(PoolConfig(workers=2, queue_capacity=2, foreground_slots=0)) as pool:
            gates = [Gate() for _ in range(5)]
            tickets = [await pool.submit(str(i), gates[i]) for i in range(4)]
            await until(lambda: gates[0].started.is_set() and gates[1].started.is_set())
            submitter = asyncio.create_task(pool.submit("4", gates[4]))
            await until(lambda: pool.snapshot()["admission_waiters"] == 1)
            snapshot = pool.snapshot()
            assert snapshot["active"] == snapshot["queued"] == 2
            assert not submitter.done() and not gates[2].started.is_set()
            work_tasks = [
                task for task in asyncio.all_tasks() if task.get_name() == "insrc-pool-work"
            ]
            assert len(work_tasks) == 2
            gates[0].release.set()
            await tickets[0].wait()
            tickets.append(await submitter)
            assert pool.snapshot()["peak_active"] == pool.snapshot()["peak_queued"] == 2
            for gate in gates:
                gate.release.set()
            await asyncio.gather(*(ticket.wait() for ticket in tickets))
            assert pool.snapshot()["completed"] == 5
            assert pool.snapshot()["admission_waits"] == 1

    asyncio.run(scenario())


def test_foreground_uses_reserved_slot_when_background_queue_is_full() -> None:
    async def scenario() -> None:
        async with BoundedPool(PoolConfig(workers=2, queue_capacity=1, foreground_slots=1)) as pool:
            background, queued, foreground = Gate(), Gate(), Gate()
            first = await pool.submit("background", background)
            second = await pool.submit("queued", queued)
            await background.started.wait()
            front = await pool.submit("foreground", foreground, foreground=True)
            await foreground.started.wait()
            assert pool.snapshot()["active"] == 2
            assert pool.snapshot()["active_background"] == 1
            assert pool.snapshot()["queued"] == 1
            assert not queued.started.is_set()
            foreground.release.set()
            await front.wait()
            assert not queued.started.is_set()
            background.release.set()
            queued.release.set()
            await asyncio.gather(first.wait(), second.wait())

    asyncio.run(scenario())


def test_foreground_admission_precedes_waiting_background_and_queued_background() -> None:
    async def scenario() -> None:
        async with BoundedPool(PoolConfig(workers=1, queue_capacity=1, foreground_slots=0)) as pool:
            active, queued, waiter, front = Gate(), Gate(), Gate(), Gate()
            initial = await pool.submit("active", active)
            queue_ticket = await pool.submit("queued", queued)
            await active.started.wait()
            back_submit = asyncio.create_task(pool.submit("waiting-background", waiter))
            await until(lambda: pool.snapshot()["admission_waiters"] == 1)
            front_submit = asyncio.create_task(
                pool.submit("waiting-foreground", front, foreground=True)
            )
            await until(lambda: pool.snapshot()["admission_waiters"] == 2)
            active.release.set()
            await initial.wait()
            front_ticket = await front_submit
            await front.started.wait()
            assert not queued.started.is_set() and not waiter.started.is_set()
            assert not back_submit.done()
            front.release.set()
            await front_ticket.wait()
            queued.release.set()
            waiter.release.set()
            back_ticket = await back_submit
            await asyncio.gather(queue_ticket.wait(), back_ticket.wait())

    asyncio.run(scenario())


def test_admission_waiters_are_bounded_cancelable_and_deduplicated() -> None:
    async def scenario() -> None:
        async with BoundedPool(PoolConfig(workers=1, queue_capacity=1, foreground_slots=0)) as pool:
            active = Gate()
            first = await pool.submit("active", active)
            queued = await pool.submit("queued", nothing)
            waiters = [
                asyncio.create_task(pool.submit(f"wait-{i}", nothing))
                for i in range(MAX_ADMISSION_WAITERS)
            ]
            await until(lambda: pool.snapshot()["admission_waiters"] == MAX_ADMISSION_WAITERS)
            with pytest.raises(StoreError, match="pool_duplicate_key"):
                await pool.submit("wait-0", nothing)
            with pytest.raises(StoreError, match="pool_admission_limit"):
                await pool.submit("overflow", nothing)
            waiters[0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiters[0]
            assert pool.snapshot()["admission_waiters"] == MAX_ADMISSION_WAITERS - 1
            replacement = asyncio.create_task(pool.submit("wait-0", nothing))
            await until(lambda: pool.snapshot()["admission_waiters"] == MAX_ADMISSION_WAITERS)
            active.release.set()
            tickets = await asyncio.gather(*waiters[1:], replacement)
            await asyncio.gather(
                first.wait(), queued.wait(), *(ticket.wait() for ticket in tickets)
            )
            assert pool.snapshot()["peak_admission_waiters"] == MAX_ADMISSION_WAITERS

    asyncio.run(scenario())


def test_finished_keys_are_reusable_but_inflight_keys_are_unique() -> None:
    async def scenario() -> None:
        async with BoundedPool(PoolConfig()) as pool:
            gate = Gate()
            first = await pool.submit("repeat", gate)
            with pytest.raises(StoreError, match="pool_duplicate_key"):
                await pool.submit("repeat", nothing)
            gate.release.set()
            await first.wait()
            second = await pool.submit("repeat", nothing)
            await second.wait()
            assert pool.snapshot()["completed"] == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("key", ["", "   ", "x" * 513, "\ud800"])
def test_task_keys_are_bounded_valid_text(key: str) -> None:
    async def scenario() -> None:
        async with BoundedPool(PoolConfig()) as pool:
            with pytest.raises(ContractError):
                await pool.submit(key, nothing)
            assert pool.snapshot()["accepted"] == 0

    asyncio.run(scenario())


def test_queued_and_prestart_cancellation_leave_worker_budget_usable() -> None:
    async def scenario() -> None:
        async with BoundedPool(PoolConfig(workers=1, queue_capacity=1, foreground_slots=0)) as pool:
            not_started = Gate()
            first = await pool.submit("prestart", not_started)
            first.request_cancel()
            await first.cancel()
            assert not not_started.started.is_set()
            blocker = Gate()
            active = await pool.submit("active", blocker)
            never = Gate()
            queued = await pool.submit("queued", never)
            await queued.cancel()
            assert queued.future.cancelled() and not never.started.is_set()
            blocker.release.set()
            await active.wait()
            assert pool.snapshot()["cancelled"] == 2
            assert pool.snapshot()["completed"] == 1
            assert pool.snapshot()["active"] == pool.snapshot()["queued"] == 0

    asyncio.run(scenario())


def test_resistant_cancellation_retains_permit_and_waits_for_actual_exit() -> None:
    async def scenario() -> None:
        async with BoundedPool(PoolConfig(workers=1, queue_capacity=1, foreground_slots=0)) as pool:
            resistant, next_work = Gate(resist=True), Gate()
            ticket = await pool.submit("resistant", resistant)
            await resistant.started.wait()
            next_ticket = await pool.submit("next", next_work)
            cancelling = asyncio.create_task(ticket.cancel())
            await resistant.cancelled.wait()
            ticket.request_cancel()
            cancelling.cancel()
            await asyncio.sleep(0)
            assert not cancelling.done() and not next_work.started.is_set()
            assert pool.snapshot()["active"] == 1 and resistant.cancel_count == 1
            resistant.release.set()
            with pytest.raises(asyncio.CancelledError):
                await cancelling
            await next_work.started.wait()
            next_work.release.set()
            await next_ticket.wait()
            assert ticket.future.cancelled()

    asyncio.run(scenario())


def test_public_future_cancellation_does_not_complete_ticket_early() -> None:
    async def scenario() -> None:
        async with BoundedPool(PoolConfig(workers=1, foreground_slots=0)) as pool:
            gate = Gate(resist=True)
            ticket = await pool.submit("resistant", gate)
            await gate.started.wait()
            ticket.future.cancel()
            await gate.cancelled.wait()
            observer = asyncio.create_task(ticket.wait())
            await asyncio.sleep(0)
            assert not observer.done() and pool.snapshot()["active"] == 1
            gate.release.set()
            with pytest.raises(asyncio.CancelledError):
                await observer
            assert pool.snapshot()["active"] == 0

    asyncio.run(scenario())


def test_waiter_cancellation_does_not_cancel_work() -> None:
    async def scenario() -> None:
        async with BoundedPool(PoolConfig()) as pool:
            gate = Gate()
            ticket = await pool.submit("work", gate)
            await gate.started.wait()
            observer = asyncio.create_task(ticket.wait())
            await asyncio.sleep(0)
            observer.cancel()
            with pytest.raises(asyncio.CancelledError):
                await observer
            assert gate.cancel_count == 0 and not ticket.future.done()
            gate.release.set()
            await ticket.wait()

    asyncio.run(scenario())


def test_close_broadcasts_cancellation_and_waits_despite_its_own_cancellation() -> None:
    async def scenario() -> None:
        async with BoundedPool(PoolConfig(workers=2, queue_capacity=1, foreground_slots=0)) as pool:
            gates = [Gate(resist=True), Gate(resist=True), Gate()]
            tickets = [await pool.submit(str(i), gate) for i, gate in enumerate(gates)]
            await asyncio.gather(gates[0].started.wait(), gates[1].started.wait())
            pending = asyncio.create_task(pool.submit("waiting", nothing))
            await until(lambda: pool.snapshot()["admission_waiters"] == 1)
            closing = asyncio.create_task(pool.close())
            await asyncio.gather(gates[0].cancelled.wait(), gates[1].cancelled.wait())
            with pytest.raises(StoreError, match="pool_closed"):
                await pending
            closing.cancel()
            await asyncio.sleep(0)
            assert not closing.done()
            assert pool.snapshot()["state"] == "closing"
            assert pool.snapshot()["active"] == 2 and pool.snapshot()["queued"] == 0
            assert not gates[2].started.is_set()
            for gate in gates:
                gate.release.set()
            with pytest.raises(asyncio.CancelledError):
                await closing
            assert all(ticket.future.cancelled() for ticket in tickets)
            assert pool.snapshot()["state"] == "closed"
            assert pool.snapshot()["cancelled"] == 3

    asyncio.run(scenario())


def test_worker_errors_are_observable_without_breaking_pool_or_unhandled_warnings() -> None:
    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        unhandled: list[dict[str, Any]] = []
        previous = loop.get_exception_handler()
        loop.set_exception_handler(lambda _, context: unhandled.append(context))
        try:
            async with BoundedPool(PoolConfig()) as pool:

                async def fail() -> None:
                    raise ValueError("fixture failure")

                ignored = await pool.submit("ignored-failure", fail)
                observed = await pool.submit("observed-failure", fail)
                good = await pool.submit("good", nothing)
                await good.wait()
                with pytest.raises(ValueError, match="fixture failure"):
                    await observed.wait()
                await until(ignored.future.done)
                assert pool.snapshot()["failed"] == 2
                assert pool.snapshot()["completed"] == 1
            await asyncio.sleep(0)
            assert not unhandled
        finally:
            loop.set_exception_handler(previous)

    asyncio.run(scenario())


def test_nested_submission_including_inherited_task_context_is_rejected() -> None:
    async def scenario() -> None:
        async with BoundedPool(PoolConfig(workers=1, foreground_slots=0)) as pool:

            async def work() -> None:
                with pytest.raises(StoreError, match="pool_nested_submit"):
                    await pool.submit("nested", nothing)
                child = asyncio.create_task(pool.submit("child", nothing))
                with pytest.raises(StoreError, match="pool_nested_submit"):
                    await child
                with pytest.raises(StoreError, match="pool_nested_close"):
                    await pool.close()
                assert pool.in_worker()
                with pytest.raises(StoreError, match="pool_nested_start"):
                    async with BoundedPool(PoolConfig()):
                        pass

            ticket = await pool.submit("parent", work)
            await ticket.wait()
            assert pool.snapshot()["accepted"] == 1

    asyncio.run(scenario())


def test_existing_other_pools_cannot_bypass_nested_worker_budget() -> None:
    async def scenario() -> None:
        async with (
            BoundedPool(PoolConfig(workers=1, foreground_slots=0)) as first,
            BoundedPool(PoolConfig(workers=1, foreground_slots=0)) as second,
        ):

            async def work() -> None:
                with pytest.raises(StoreError, match="pool_nested_submit"):
                    await second.submit("cross-pool", nothing)
                with pytest.raises(StoreError, match="pool_nested_close"):
                    await second.close()

            ticket = await first.submit("parent", work)
            await ticket.wait()
            assert second.snapshot()["accepted"] == 0
            assert not first.in_worker() and not second.in_worker()

    asyncio.run(scenario())


def test_pool_cannot_be_used_from_a_different_event_loop() -> None:
    original, foreign = asyncio.new_event_loop(), asyncio.new_event_loop()
    pool = BoundedPool(PoolConfig())
    try:
        original.run_until_complete(pool.__aenter__())
        with pytest.raises(StoreError, match="pool_wrong_loop"):
            foreign.run_until_complete(pool.submit("foreign", nothing))
        original.run_until_complete(pool.close())
    finally:
        original.close()
        foreign.close()


def test_shared_jobs_respect_one_pool_budget_and_latency_samples_stay_bounded() -> None:
    async def scenario() -> None:
        async with BoundedPool(PoolConfig(workers=2, queue_capacity=3, foreground_slots=0)) as pool:
            live = peak = 0

            async def work() -> None:
                nonlocal live, peak
                live += 1
                peak = max(peak, live)
                await asyncio.sleep(0)
                live -= 1

            async def job(prefix: str) -> None:
                tickets = []
                for index in range(LATENCY_SAMPLES):
                    tickets.append(await pool.submit(f"{prefix}-{index}", work))
                await asyncio.gather(*(ticket.wait() for ticket in tickets))

            await asyncio.gather(job("a"), job("b"))
            report = pool.snapshot()
            assert peak <= 2 and report["peak_active"] == 2
            assert report["completed"] == LATENCY_SAMPLES * 2
            for key in ("queue_wait_ms", "execution_ms", "admission_wait_ms"):
                values = report[key]
                assert isinstance(values, list) and len(values) == LATENCY_SAMPLES
                assert all(value >= 0 for value in values)
            json.dumps(report, allow_nan=False)

    asyncio.run(scenario())
