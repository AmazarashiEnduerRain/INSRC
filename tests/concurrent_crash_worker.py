"""Two live external mock calls before process death; the parent owns termination."""

import asyncio
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from uuid import UUID, uuid5

from insrc.adapters.fakes import Reply, make_proposal
from insrc.demo import demo_context
from insrc.domain.contracts import ActionProposal, ModelRequested, RunContext, StateSnapshot
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.evaluation.concurrent import ConcurrentJob
from insrc.evaluation.contracts import ConcurrentManifest
from insrc.evaluation.judge import JudgeConfig, JudgeOutcome, JudgeRequest
from insrc.evaluation.pool import BoundedPool, PoolConfig
from insrc.evaluation.scheduler import ActorInput, RuntimeFactory
from insrc.evaluation.store import JobStore
from tests.evaluation_crash_worker import fixture_manifest


def crash_manifest() -> ConcurrentManifest:
    base = fixture_manifest()
    return ConcurrentManifest(
        spec=replace(
            base.spec,
            samples=tuple(
                replace(base.spec.samples[0], external_task_id=f"sample/{i}") for i in range(3)
            ),
        ),
        actor_config_json=base.actor_config_json,
        judges=base.judges,
        judge_versions=base.judge_versions,
        schedule=PoolConfig(workers=2, queue_capacity=1, foreground_slots=0),
    )


def record_call(path: Path, run_id: UUID, role: str) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"run_id": str(run_id), "role": role}) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


class TwoCalls:
    def __init__(self, manifest: ConcurrentManifest, phase: str | None) -> None:
        self.phase = phase
        self.first = manifest.run_id(0, 0)
        self.second = manifest.run_id(1, 0)
        self.entered: set[UUID] = set()
        self.ready = asyncio.Event()
        self.release = asyncio.Event()

    async def actor(self, run_id: UUID) -> None:
        if self.phase not in {"actor", "canonical"} or run_id not in {self.first, self.second}:
            return
        self.entered.add(run_id)
        if len(self.entered) == 2:
            self.ready.set()
            if self.phase == "actor":
                print("READY", flush=True)
        await self.ready.wait()
        if self.phase == "actor" or run_id == self.second:
            await self.release.wait()

    async def judge(self, run_id: UUID) -> None:
        if self.phase != "judge" or run_id not in {self.first, self.second}:
            return
        self.entered.add(run_id)
        if len(self.entered) == 2:
            print("READY", flush=True)
        await self.release.wait()


class CountingModel:
    def __init__(self, ledger: Path, barrier: TwoCalls) -> None:
        self.ledger, self.barrier = ledger, barrier

    async def propose(
        self, context: RunContext, snapshot: StateSnapshot, request: ModelRequested
    ) -> ActionProposal:
        record_call(self.ledger, context.run_id, "actor")
        await self.barrier.actor(context.run_id)
        return make_proposal(context, snapshot, request, Reply(text="<answer>42</answer>"))


class CountingJudge:
    def __init__(self, config: JudgeConfig, ledger: Path, barrier: TwoCalls) -> None:
        self.config, self.ledger, self.barrier = config, ledger, barrier

    async def judge(self, request: JudgeRequest) -> JudgeOutcome:
        record_call(self.ledger, request.run_id, "judge")
        await self.barrier.judge(request.run_id)
        return JudgeOutcome(status="scored", score=1)


def crash_factory(store: RuntimeStore, ledger: Path, barrier: TwoCalls) -> RuntimeFactory:
    def factory(actor: ActorInput, existing: RunContext | None) -> DurableRollout:
        template = demo_context()
        context = existing or replace(
            template,
            run_id=actor.run_id,
            external_task_id=actor.external_task_id,
            input=replace(
                template.input, message_id=uuid5(actor.run_id, "input"), text=actor.question
            ),
        )
        return DurableRollout(
            context, store, CountingModel(ledger, barrier), DurableFakeTools(store)
        )

    return factory


async def run(root: Path, phase: str) -> None:
    manifest = crash_manifest()
    ledger, barrier = root / "calls.jsonl", TwoCalls(manifest, phase)

    def fault(boundary: str) -> None:
        if phase == "canonical" and boundary == "rollout_returned":
            # The other worker has already entered its external model mock and
            # remains suspended. No synchronous barrier prevents its admission.
            assert len(barrier.entered) == 2
            print("READY", flush=True)
            raise RuntimeError("Committed final before the job snapshot update")

    with (
        RuntimeStore(root / "runtime", StoreLimits.fake(), max_active_runs=2) as runtime,
        JobStore(root, runtime.identity, manifest) as job,
    ):
        async with BoundedPool(manifest.schedule) as pool:
            service = ConcurrentJob(
                job,
                runtime,
                crash_factory(runtime, ledger, barrier),
                tuple(CountingJudge(config, ledger, barrier) for config in manifest.judges),
                pool=pool,
                fault=fault,
            )
            await service.run()


if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1]), sys.argv[2]))
