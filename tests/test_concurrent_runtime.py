"""Bounded shared-store runs and late external work remain isolated and observable."""

import asyncio
import io
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import cast
from uuid import UUID, uuid4, uuid5

import pytest

from insrc.adapters.fakes import Reply, SumModel, make_proposal
from insrc.demo import demo_context
from insrc.domain.codec import ContractError
from insrc.domain.contracts import (
    ActionProposal,
    ModelRequested,
    RunContext,
    StateSnapshot,
    ToolCall,
)
from insrc.durable.contracts import (
    AttemptCompleted,
    CallPolicy,
    DurableEvent,
    QueryEvidence,
    ReconciliationRecorded,
)
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreError, StoreLimits
from insrc.durable.store import RuntimeStore


def context_for(index: int) -> RunContext:
    base, run_id = demo_context(), uuid4()
    return replace(
        base,
        run_id=run_id,
        external_task_id=f"isolated-{index}",
        input=replace(base.input, message_id=uuid5(run_id, "input"), text=str(index)),
        model_id=f"synthetic/model-{index}",
        prompt_version=f"prompt-{index}/v1",
    )


class InterleavedModel:
    def __init__(self, count: int) -> None:
        self.count = count
        self.entered: set[UUID] = set()
        self.ready, self.release = asyncio.Event(), asyncio.Event()

    async def propose(
        self, context: RunContext, state: StateSnapshot, request: ModelRequested
    ) -> ActionProposal:
        assert state.run_id == context.run_id
        assert state.messages[0] == context.input
        index = int(context.input.text)
        assert context.model_id == f"synthetic/model-{index}"
        assert context.prompt_version == f"prompt-{index}/v1"
        if request.step == 1:
            self.entered.add(context.run_id)
            if len(self.entered) == self.count:
                self.ready.set()
            await self.release.wait()
            reply = Reply(calls=(("sum", f'{{"a":{index},"b":10}}'),))
        else:
            assert state.messages[-1].text == str(index + 10)
            reply = Reply(text=f"<answer>{state.messages[-1].text}</answer>")
        return make_proposal(context, state, request, reply)


@pytest.mark.parametrize("count", [2, 8])
def test_interleaved_runs_preserve_context_events_results_and_artifacts(
    tmp_path: Path, count: int
) -> None:
    async def scenario(store: RuntimeStore) -> None:
        model = InterleavedModel(count)
        tools = DurableFakeTools(store, delay=0.01)
        services: list[DurableRollout] = []
        for index in range(count):
            context = context_for(index)
            artifact = store.files.prepare(
                io.BytesIO(f"image-{index}".encode()),
                run_id=context.run_id,
                action_id=None,
                media_type="image/png",
                width=1,
                height=1,
            )
            context = replace(context, input=replace(context.input, images=(artifact,)))
            services.append(DurableRollout(context, store, model, tools))
        tasks = [asyncio.create_task(service.run()) for service in services]
        try:
            await asyncio.wait_for(model.ready.wait(), 5)
            assert len(store._running) == count
            assert all(service.state.step == 1 for service in services)
            model.release.set()
            states = await asyncio.gather(*tasks)
        finally:
            model.release.set()
            await asyncio.gather(*tasks, return_exceptions=True)
        all_events: set[UUID] = set()
        all_calls: set[UUID] = set()
        for index, (service, state) in enumerate(zip(services, states, strict=True)):
            assert state.result and state.result.final_answer
            assert state.result.final_answer.text == str(index + 10)
            assert store.state(service.context.run_id, rebuild=True) == state
            events = tuple(store.iter_events(service.context.run_id))
            assert [event.seq for event in events] == list(range(1, state.seq + 1))
            assert all(event.run_id == service.context.run_id for event in events)
            event_ids = {event.event_id for event in events}
            call_ids = {call.call.call_id for action in state.actions for call in action.calls}
            assert not (event_ids & all_events or call_ids & all_calls)
            all_events.update(event_ids)
            all_calls.update(call_ids)
            image = service.context.input.images[0]
            assert store.artifact(image.artifact_id) == image
            assert store.files.blob_path(image.sha256).read_bytes() == f"image-{index}".encode()
            assert await service.drain(0)
            assert not service.pending_tasks()
        assert len(tools.invocations) == count
        assert not store._running

    with RuntimeStore(tmp_path, StoreLimits.fake(), max_active_runs=count) as store:
        asyncio.run(scenario(store))


@pytest.mark.parametrize("value", [0, 9, -1, True, False, 2.0, "2", None])
def test_invalid_capacity_is_rejected_before_creating_store(tmp_path: Path, value: object) -> None:
    root = tmp_path / "new-store"
    with pytest.raises(ContractError, match="max_active_runs"):
        RuntimeStore(root, StoreLimits.fake(), max_active_runs=cast(int, value))
    assert not root.exists()


def test_same_run_and_capacity_guards_release_after_failure(tmp_path: Path) -> None:
    first, second, third = uuid4(), uuid4(), uuid4()
    with RuntimeStore(tmp_path, StoreLimits.fake(), max_active_runs=2) as store:
        with store.claim_run(first):
            with pytest.raises(StoreError, match="run_busy"), store.claim_run(first):
                pytest.fail("Same run entered twice")
            with pytest.raises(RuntimeError, match="worker failed"), store.claim_run(second):
                with pytest.raises(StoreError, match="run_busy"), store.claim_run(third):
                    pytest.fail("Capacity exceeded")
                raise RuntimeError("worker failed")
            with store.claim_run(third):
                assert store._running == {first, third}
        assert not store._running
    with RuntimeStore(tmp_path, StoreLimits.fake()) as serial:
        assert serial.max_active_runs == 1
        with serial.claim_run(first):
            with pytest.raises(StoreError, match="run_busy"), serial.claim_run(second):
                pytest.fail("Default serial capacity changed")


def test_claimed_model_wait_blocks_close_and_maintenance(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake(), max_active_runs=2) as store:
        with store.claim_run(uuid4()), store.claim_run(uuid4()):
            with pytest.raises(StoreError, match="execution_still_active"):
                store.close()
            with pytest.raises(StoreError, match="maintenance_busy"), store.maintenance():
                pytest.fail("Maintenance entered while model work is admitted")
        with store.maintenance():
            assert not store._running


def test_verification_cache_is_bounded_and_avoids_cross_run_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake(), max_active_runs=2) as store:
        services = [
            DurableRollout(context_for(i), store, SumModel(), DurableFakeTools(store))
            for i in range(3)
        ]
        for service in services[:2]:
            service.start()
        original = store.iter_events
        replayed: list[UUID] = []

        def counted(run_id: UUID, through_seq: int | None = None) -> Iterator[DurableEvent]:
            replayed.append(run_id)
            yield from original(run_id, through_seq)

        monkeypatch.setattr(store, "iter_events", counted)
        for service in (services[0], services[1], services[0]):
            assert service.state.seq == 1
        assert not replayed
        services[2].start()
        assert set(store._trusted_cache) == {services[0].context.run_id, services[2].context.run_id}
        assert all(
            type(stamp[0]) is int and type(stamp[1]) is str
            for stamp in store._trusted_cache.values()
        )
        assert services[1].state.seq == 1
        assert replayed == [services[1].context.run_id]
        assert len(store._trusted_cache) == 2


@pytest.mark.parametrize("corruption", ["body", "hash", "head"])
def test_cached_projection_still_verifies_body_hash_and_sequence(
    tmp_path: Path, corruption: str
) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake(), max_active_runs=2) as store:
        service = DurableRollout(context_for(1), store, SumModel(), DurableFakeTools(store))
        service.start()
        original = service.state
        if corruption == "body":
            store.connection.execute("UPDATE runs SET state='{}'")
        elif corruption == "hash":
            store.connection.execute("UPDATE runs SET state_hash='changed'")
        else:
            store.connection.execute("UPDATE runs SET head=head+1")
            with pytest.raises(StoreError, match="event_gap"):
                _ = service.state
            return
        assert service.state == original
        store.connection.execute("UPDATE events SET sha256='corrupt'")
        with pytest.raises(StoreError, match="event_integrity"):
            _ = service.state


class HeldQueryTools(DurableFakeTools):
    def __init__(self, store: RuntimeStore, resist_cancel: bool) -> None:
        super().__init__(store)
        self.resist_cancel = resist_cancel
        self.entered, self.release, self.cancelled = (
            asyncio.Event(),
            asyncio.Event(),
            asyncio.Event(),
        )

    async def query(
        self,
        context: RunContext,
        call: ToolCall,
        policy: CallPolicy,
        attempt_id: UUID,
        query_id: UUID,
    ) -> QueryEvidence:
        self.entered.set()
        while not self.release.is_set():
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled.set()
                if not self.resist_cancel:
                    raise
        return await super().query(context, call, policy, attempt_id, query_id)


@pytest.mark.parametrize("resist_cancel", [False, True])
def test_cancelled_query_remains_tracked_until_settled_without_fabricated_receipt(
    tmp_path: Path, resist_cancel: bool
) -> None:
    async def scenario(store: RuntimeStore) -> None:
        def stop_before_execution(name: str) -> None:
            if name == "execution_started":
                raise RuntimeError("stopped before execution")

        tools = HeldQueryTools(store, resist_cancel)
        service = DurableRollout(
            context_for(1), store, SumModel(), tools, fault=stop_before_execution
        )
        with pytest.raises(RuntimeError, match="stopped before execution"):
            await service.run()
        service.fault = lambda _: None
        assert (await service.run()).blocked
        call_id = service.state.actions[-1].calls[0].call.call_id
        recovery = asyncio.create_task(service.run(recover=True))
        try:
            await asyncio.wait_for(tools.entered.wait(), 5)
            assert len(service.pending_tasks()) == 1
            assert store.query_active(call_id)
            recovery.cancel()
            with pytest.raises(asyncio.CancelledError):
                await recovery
            assert tools.cancelled.is_set()
            if resist_cancel:
                assert not await service.drain(0)
                assert len(service.pending_tasks()) == 1
                with pytest.raises(StoreError, match="execution_still_active"):
                    store.close()
                with pytest.raises(StoreError, match="maintenance_busy"), store.maintenance():
                    pytest.fail("Live query allowed maintenance")
            tools.release.set()
            assert await service.drain(1)
            assert not service.pending_tasks()
            assert not store.query_active(call_id)
            assert not service.query_tasks
            assert service.state.actions[-1].calls[0].pending_query is not None
            assert not any(
                isinstance(event.fact.payload, (AttemptCompleted, ReconciliationRecorded))
                for event in store.iter_events(service.context.run_id)
            )
        finally:
            tools.release.set()
            await asyncio.gather(recovery, return_exceptions=True)
            assert await service.drain(1)

    with RuntimeStore(tmp_path, StoreLimits.fake(), max_active_runs=2) as store:
        asyncio.run(scenario(store))
