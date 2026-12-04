"""Control-plane races, shared-pool cancellation scope and poisoned job cleanup."""

import asyncio
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from uuid import UUID, uuid5

import pytest

from insrc.adapters.fakes import Reply, SumModel, make_proposal
from insrc.demo import demo_context
from insrc.domain.contracts import (
    ActionProposal,
    ModelRequested,
    RunContext,
    StateSnapshot,
    ToolCall,
    ToolResult,
    ToolStatus,
)
from insrc.durable.contracts import AttemptCompleted, CallPolicy
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.ports import DurableTools
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreError, StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.evaluation.concurrent import ConcurrentJob
from insrc.evaluation.judge import build_judge
from insrc.evaluation.pool import BoundedPool, PoolConfig
from insrc.evaluation.scheduler import ActorInput, RuntimeFactory
from insrc.evaluation.store import JobStore
from insrc.ports import ModelGateway
from tests.concurrent_crash_worker import crash_manifest


async def wait_until(predicate: Callable[[], bool]) -> None:
    async def poll() -> None:
        while not predicate():
            await asyncio.sleep(0)

    await asyncio.wait_for(poll(), 5)


def factory(store: RuntimeStore, model: ModelGateway, tools: DurableTools) -> RuntimeFactory:
    def create(actor: ActorInput, existing: RunContext | None) -> DurableRollout:
        base = demo_context()
        context = existing or replace(
            base,
            run_id=actor.run_id,
            external_task_id=actor.external_task_id,
            input=replace(base.input, message_id=uuid5(actor.run_id, "input"), text=actor.question),
        )
        return DurableRollout(context, store, model, tools)

    return create


class HeldModel:
    def __init__(self) -> None:
        self.calls: list[UUID] = []
        self.release = asyncio.Event()

    async def propose(
        self, context: RunContext, snapshot: StateSnapshot, request: ModelRequested
    ) -> ActionProposal:
        self.calls.append(context.run_id)
        await self.release.wait()
        return make_proposal(context, snapshot, request, Reply(text="<answer>42</answer>"))


class HeldTool(DurableFakeTools):
    def __init__(self, store: RuntimeStore) -> None:
        super().__init__(store)
        self.entered, self.release, self.cancel_seen = (
            asyncio.Event(),
            asyncio.Event(),
            asyncio.Event(),
        )

    async def execute(
        self, context: RunContext, call: ToolCall, policy: CallPolicy, attempt_id: UUID
    ) -> ToolResult:
        self.store.enter_execution(context, call, policy, attempt_id)
        self.invocations.append(attempt_id)
        self.entered.set()
        try:
            while not self.release.is_set():
                try:
                    await self.release.wait()
                except asyncio.CancelledError:
                    self.cancel_seen.set()
            return ToolResult(call_id=call.call_id, status=ToolStatus.SUCCEEDED, text="42")
        finally:
            self.store.leave_execution(attempt_id)


def test_cancel_during_admission_exits_own_job_without_cancelling_shared_pool_peer(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        manifest = crash_manifest()
        left_model, right_model = HeldModel(), HeldModel()
        judges = tuple(build_judge(config) for config in manifest.judges)
        with (
            RuntimeStore(
                tmp_path / "left" / "runtime", StoreLimits.fake(), max_active_runs=2
            ) as left,
            RuntimeStore(
                tmp_path / "right" / "runtime", StoreLimits.fake(), max_active_runs=2
            ) as right,
            JobStore(tmp_path / "left", left.identity, manifest) as left_job,
            JobStore(tmp_path / "right", right.identity, manifest) as right_job,
        ):
            async with BoundedPool(manifest.schedule) as pool:
                first = ConcurrentJob(
                    left_job,
                    left,
                    factory(left, left_model, DurableFakeTools(left)),
                    judges,
                    pool=pool,
                )
                second = ConcurrentJob(
                    right_job,
                    right,
                    factory(right, right_model, DurableFakeTools(right)),
                    judges,
                    pool=pool,
                )
                active_job = asyncio.create_task(second.run())
                waiting_job: asyncio.Task[None] | None = None
                try:
                    await wait_until(
                        lambda: len(right_model.calls) == 2 and pool.snapshot()["queued"] == 1
                    )
                    waiting_job = asyncio.create_task(first.run())
                    await wait_until(lambda: pool.snapshot()["admission_waiters"] == 1)
                    assert first.tickets == [] and bool(left_job.running)
                    await first.cancel()
                    assert not left_job.running and waiting_job.done()
                    with pytest.raises(asyncio.CancelledError):
                        await waiting_job
                    assert left_job.state.cancelled and not left_model.calls
                    assert right_job.running and not right_job.state.cancelled
                    assert len(right_model.calls) == 2
                    assert pool.snapshot()["active"] == 2
                    assert pool.snapshot()["queued"] == 1
                    assert pool.snapshot()["admission_waiters"] == 0
                    right_model.release.set()
                    await active_job
                    assert len(right_model.calls) == 3
                    assert all(record.score == 1 for record in right_job.state.records)
                    assert all(record.status == "pending" for record in left_job.state.records)
                finally:
                    left_model.release.set()
                    right_model.release.set()
                    await asyncio.gather(
                        *(task for task in (active_job, waiting_job) if task is not None),
                        return_exceptions=True,
                    )

    asyncio.run(scenario())


def test_repeated_cancel_keeps_lease_until_resistant_tool_exits(tmp_path: Path) -> None:
    async def scenario() -> None:
        manifest = replace(
            crash_manifest(), schedule=PoolConfig(workers=1, queue_capacity=1, foreground_slots=0)
        )
        with (
            RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
            JobStore(tmp_path, runtime.identity, manifest) as job,
        ):
            tools = HeldTool(runtime)
            async with BoundedPool(manifest.schedule) as pool:
                service = ConcurrentJob(
                    job,
                    runtime,
                    factory(runtime, SumModel(), tools),
                    tuple(build_judge(config) for config in manifest.judges),
                    pool=pool,
                )
                running = asyncio.create_task(service.run())
                controls: list[asyncio.Task[None]] = []
                marker_entered = asyncio.Event()

                async def marker() -> None:
                    marker_entered.set()

                try:
                    await asyncio.wait_for(tools.entered.wait(), 5)
                    controls.append(asyncio.create_task(service.cancel()))
                    await asyncio.wait_for(tools.cancel_seen.wait(), 5)
                    controls.append(asyncio.create_task(service.cancel()))
                    controls[0].cancel()
                    running.cancel()
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                    marker_ticket = await pool.submit("unrelated-marker", marker)
                    assert all(not task.done() for task in (*controls, running))
                    assert bool(job.running) and job.state.cancelled
                    assert pool.snapshot()["active"] == 1
                    assert not marker_entered.is_set()
                    assert len(tools.invocations) == 1 and runtime.active(tools.invocations[0])
                    tools.release.set()
                    results = await asyncio.gather(*controls, running, return_exceptions=True)
                    assert isinstance(results[0], asyncio.CancelledError)
                    assert results[1] is None
                    assert isinstance(results[2], asyncio.CancelledError)
                    await marker_ticket.wait()
                    assert marker_entered.is_set() and not job.running
                    assert len(tools.invocations) == 1 and not runtime.active(tools.invocations[0])
                finally:
                    tools.release.set()
                    await asyncio.gather(*controls, running, return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("boundary", ["before_job_commit", "after_job_commit"])
def test_failed_cancel_persistence_still_settles_resistant_tool(
    tmp_path: Path, boundary: str
) -> None:
    manifest = replace(
        crash_manifest(), schedule=PoolConfig(workers=1, queue_capacity=1, foreground_slots=0)
    )

    async def scenario() -> None:
        with (
            RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
            JobStore(tmp_path, runtime.identity, manifest) as job,
        ):
            tools = HeldTool(runtime)
            async with BoundedPool(manifest.schedule) as pool:
                service = ConcurrentJob(
                    job,
                    runtime,
                    factory(runtime, SumModel(), tools),
                    tuple(build_judge(config) for config in manifest.judges),
                    pool=pool,
                )
                running = asyncio.create_task(service.run())
                cancellation: asyncio.Task[None] | None = None

                def poison(name: str) -> None:
                    if name == boundary:
                        raise RuntimeError("Injected cancel persistence failure")

                try:
                    await asyncio.wait_for(tools.entered.wait(), 5)
                    job.fault = poison
                    cancellation = asyncio.create_task(service.cancel())
                    await asyncio.wait_for(tools.cancel_seen.wait(), 5)
                    assert job.poisoned and bool(job.running)
                    assert not cancellation.done() and not running.done()
                    assert pool.snapshot()["active"] == 1
                    assert runtime.active(tools.invocations[0])
                    tools.release.set()
                    results = await asyncio.gather(cancellation, running, return_exceptions=True)
                    assert isinstance(results[0], RuntimeError)
                    assert str(results[0]) == "Injected cancel persistence failure"
                    assert isinstance(results[1], StoreError)
                    assert results[1].code == "job_reopen_required"
                    assert not job.running and pool.snapshot()["active"] == 0
                    assert not runtime.active(tools.invocations[0])
                    assert not any(
                        isinstance(event.fact.payload, AttemptCompleted)
                        for event in runtime.iter_events(manifest.run_id(0, 0))
                    )
                finally:
                    tools.release.set()
                    await asyncio.gather(
                        *(task for task in (cancellation, running) if task is not None),
                        return_exceptions=True,
                    )

    asyncio.run(scenario())
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        JobStore(tmp_path, runtime.identity, manifest) as reopened,
    ):
        assert reopened.state.cancelled == (boundary == "after_job_commit")
