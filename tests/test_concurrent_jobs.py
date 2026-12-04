"""Concurrent coordinator boundaries, identities, cancellation, and settled leases."""

import asyncio
from dataclasses import replace
from pathlib import Path
from uuid import uuid5

import pytest

from insrc.adapters.fakes import Reply, ScriptedModel, SumModel
from insrc.demo import demo_context
from insrc.domain.codec import ContractError, to_data, to_json
from insrc.domain.contracts import RunContext
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreError, StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.evaluation.concurrent import ConcurrentJob
from insrc.evaluation.contracts import ConcurrentManifest, evaluation_status, read_manifest
from insrc.evaluation.export import metrics, read_export, write_export
from insrc.evaluation.judge import JudgeOutcome, JudgeRequest
from insrc.evaluation.pool import BoundedPool, PoolConfig
from insrc.evaluation.scheduler import ActorInput, RuntimeFactory, SerialJob
from insrc.evaluation.store import JobStore
from tests.evaluation_crash_worker import LedgerJudge, fixture_factory, fixture_manifest


def concurrent_manifest(workers: int = 2, samples: int = 6) -> ConcurrentManifest:
    base = fixture_manifest()
    return ConcurrentManifest(
        spec=replace(
            base.spec,
            samples=tuple(
                replace(base.spec.samples[0], external_task_id=f"task/{i}") for i in range(samples)
            ),
        ),
        actor_config_json=base.actor_config_json,
        judges=base.judges,
        judge_versions=base.judge_versions,
        schedule=PoolConfig(workers=workers, queue_capacity=2, foreground_slots=0),
    )


def runtime_factory(store: RuntimeStore, models: list[ScriptedModel]) -> RuntimeFactory:
    def create(item: ActorInput, existing: RunContext | None) -> DurableRollout:
        template = demo_context()
        ctx = existing or replace(
            template,
            run_id=item.run_id,
            external_task_id=item.external_task_id,
            input=replace(
                template.input, message_id=uuid5(item.run_id, "input"), text=item.question
            ),
        )
        model = ScriptedModel((Reply(text="<answer>42</answer>"),), delay=0.02)
        models.append(model)
        return DurableRollout(ctx, store, model, DurableFakeTools(store))

    return create


@pytest.mark.parametrize("workers", [1, 2, 8])
def test_concurrent_results_order_resume_and_export(tmp_path: Path, workers: int) -> None:
    async def scenario() -> None:
        manifest = concurrent_manifest(workers, 10)
        with RuntimeStore(tmp_path / "runtime", StoreLimits.fake(), max_active_runs=workers) as rt:
            with JobStore(tmp_path, rt.identity, manifest) as job:
                models: list[ScriptedModel] = []
                judges = tuple(LedgerJudge(c, tmp_path / "judge.jsonl") for c in manifest.judges)
                async with BoundedPool(manifest.schedule) as pool:
                    service = ConcurrentJob(job, rt, runtime_factory(rt, models), judges, pool=pool)
                    await service.run()
                    first = job.state
                    await service.run(resume=True)
                    assert first == job.state and sum(m.calls for m in models) == 10
                    assert all(r.score == 1 for r in job.state.records)
                    assert pool.snapshot()["peak_active"] == workers
                    assert [r.run_id for r in first.records] == [
                        manifest.run_id(i, 0) for i in range(10)
                    ]
                write_export(tmp_path / "export.json", manifest, first)
                assert read_export(tmp_path / "export.json") == (manifest, first)
                assert metrics(manifest, first)["score_coverage"] == 1
                for record in first.records:
                    state = rt.state(record.run_id, rebuild=True)
                    assert state.result == record.result
                    assert state.context.external_task_id == f"task/{record.sample_index}"
        with RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as rt:
            with JobStore(tmp_path, rt.identity) as job:
                assert job.manifest == manifest and job.state == first

    asyncio.run(scenario())


def test_manifest_version_preserves_serial_bytes_and_binds_policy() -> None:
    old = fixture_manifest()
    encoded = to_json(old)
    assert "schedule" not in to_data(old)
    assert read_manifest(to_data(old)) == old and to_json(read_manifest(to_data(old))) == encoded
    new = concurrent_manifest()
    assert read_manifest(to_data(new)) == new
    assert replace(new, schedule=replace(new.schedule, queue_capacity=3)).job_id != new.job_id
    assert replace(new, foreground_sample_ids=("task/1",)).job_id != new.job_id
    with pytest.raises(ContractError):
        replace(new, foreground_sample_ids=("missing",))
    with pytest.raises(ContractError):
        replace(new, scheduler_version="serial/v1")
    with pytest.raises(ContractError):
        read_manifest({**to_data(new), "schema_version": "insrc.evaluation/v1"})


def test_worker_exception_stops_admission_and_resume_repairs_judge(tmp_path: Path) -> None:
    async def scenario() -> None:
        manifest = concurrent_manifest()
        once = True

        def fault(boundary: str) -> None:
            nonlocal once
            if boundary == "judge_returned" and once:
                once = False
                raise RuntimeError("injected worker failure")

        with RuntimeStore(tmp_path / "runtime", StoreLimits.fake(), max_active_runs=2) as rt:
            with JobStore(tmp_path, rt.identity, manifest) as job:
                models: list[ScriptedModel] = []
                judges = tuple(LedgerJudge(c, tmp_path / "judge.jsonl") for c in manifest.judges)
                async with BoundedPool(manifest.schedule) as pool:
                    service = ConcurrentJob(
                        job, rt, runtime_factory(rt, models), judges, pool=pool, fault=fault
                    )
                    with pytest.raises(RuntimeError, match="injected"):
                        await service.run()
                    assert not job.running and not job.state.cancelled
                    assert any(r.status == "pending" for r in job.state.records)
                    first = job.state.records[0]
                    assert first.attempts[0].outcome is None
                    await service.run()
                    assert evaluation_status(manifest, job.state.records[0]) == "judge_interrupted"
                    assert job.state.records[0].result == first.result
                    assert sum(m.calls for m in models) == 6
                    assert all(r.score == 1 for r in job.state.records[1:])

    asyncio.run(scenario())


@pytest.mark.parametrize("cancel_via_api", [False, True])
def test_cancel_siblings_pending_and_no_rescore(tmp_path: Path, cancel_via_api: bool) -> None:
    async def scenario() -> None:
        manifest = concurrent_manifest()
        entered = asyncio.Event()
        count = 0

        class BlockingJudge(LedgerJudge):
            async def judge(self, request: JudgeRequest) -> JudgeOutcome:
                nonlocal count
                count += 1
                if count <= 2:
                    if count == 2:
                        entered.set()
                    await asyncio.Event().wait()
                return JudgeOutcome(status="scored", score=1)

        with RuntimeStore(tmp_path / "runtime", StoreLimits.fake(), max_active_runs=2) as rt:
            with JobStore(tmp_path, rt.identity, manifest) as job:
                models: list[ScriptedModel] = []
                judges = (
                    BlockingJudge(manifest.judges[0], tmp_path / "calls.jsonl"),
                    LedgerJudge(manifest.judges[1], tmp_path / "fallback.jsonl"),
                )
                async with BoundedPool(manifest.schedule) as pool:
                    service = ConcurrentJob(job, rt, runtime_factory(rt, models), judges, pool=pool)
                    task = asyncio.create_task(service.run())
                    await asyncio.wait_for(entered.wait(), 5)
                    with pytest.raises(StoreError, match="job_active"):
                        await service.run()
                    with pytest.raises(StoreError, match="job_active"):
                        job.close()
                    if cancel_via_api:
                        await service.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await task
                    else:
                        task.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await task
                    assert bool(job.state.cancelled) and int(count) == 2
                    assert all(
                        evaluation_status(manifest, r) == "judge_cancelled"
                        for r in job.state.records[:2]
                    )
                    assert all(r.status == "pending" for r in job.state.records[2:])
                    await service.run()
                    assert int(count) == 2
                    await service.run(resume=True)
                    assert int(count) == 6 and not job.state.cancelled
                    assert all(r.score == 1 for r in job.state.records[2:])
                    assert not (tmp_path / "fallback.jsonl").exists()

    asyncio.run(scenario())


def test_late_tool_keeps_worker_slot_until_actual_exit(tmp_path: Path) -> None:
    async def scenario() -> None:
        manifest = concurrent_manifest(1, 2)
        template = replace(
            demo_context(), config=replace(demo_context().config, tool_timeout_seconds=0.01)
        )
        import json

        actor = json.loads(manifest.actor_config_json)
        actor["run"] = to_data(template.config)
        manifest = replace(manifest, actor_config_json=json.dumps(actor))
        with RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as rt:
            with JobStore(tmp_path, rt.identity, manifest) as job:
                created: list[DurableFakeTools] = []

                def create(item: ActorInput, existing: RunContext | None) -> DurableRollout:
                    assert all(not rt.active(a) for t in created for a in t.invocations)
                    ctx = existing or replace(
                        template,
                        run_id=item.run_id,
                        external_task_id=item.external_task_id,
                        input=replace(
                            template.input,
                            message_id=uuid5(item.run_id, "input"),
                            text=item.question,
                        ),
                    )
                    tools = DurableFakeTools(rt, delay=0.08, ignore_cancel=True)
                    created.append(tools)
                    return DurableRollout(ctx, rt, SumModel(), tools)

                async with BoundedPool(manifest.schedule) as pool:
                    service = ConcurrentJob(
                        job,
                        rt,
                        create,
                        tuple(LedgerJudge(c, tmp_path / "j.jsonl") for c in manifest.judges),
                        pool=pool,
                    )
                    await service.run()
                    assert len(created) == 2 and all(
                        r.status == "recovery_blocked" for r in job.state.records
                    )
                    assert pool.snapshot()["peak_active"] == 1
                    assert all(not rt.active(a) for t in created for a in t.invocations)

    asyncio.run(scenario())


def test_wrong_policy_and_capacity_cannot_start(tmp_path: Path) -> None:
    async def scenario() -> None:
        manifest = concurrent_manifest()
        with RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as rt:
            with JobStore(tmp_path, rt.identity, manifest) as job:
                factory = fixture_factory(rt, tmp_path / "calls.jsonl")
                judges = tuple(LedgerJudge(c, tmp_path / "calls.jsonl") for c in manifest.judges)
                async with BoundedPool(manifest.schedule) as pool:
                    with pytest.raises(ContractError, match="capacity"):
                        ConcurrentJob(job, rt, factory, judges, pool=pool)
                    with pytest.raises(ContractError, match="Serial"):
                        await SerialJob(job, rt, factory, judges).run()

    asyncio.run(scenario())
