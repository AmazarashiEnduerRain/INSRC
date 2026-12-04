"""Synthetic job crash worker: parent kills at a flushed boundary; ledgers count calls."""

import asyncio
import json
import os
import sys
import threading
from dataclasses import replace
from pathlib import Path
from uuid import uuid5

from insrc.adapters.fakes import SumModel
from insrc.demo import demo_context
from insrc.domain.codec import to_data
from insrc.domain.contracts import ActionProposal, ModelRequested, RunContext, StateSnapshot
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.evaluation.contracts import JobManifest, JobSpec, Sample
from insrc.evaluation.judge import JudgeConfig, JudgeOutcome, JudgeRequest
from insrc.evaluation.scheduler import ActorInput, RuntimeFactory, SerialJob
from insrc.evaluation.store import JobStore


def record_call(path: Path, role: str) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"role": role}) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


class LedgerModel(SumModel):
    def __init__(self, ledger: Path) -> None:
        self.ledger = ledger

    async def propose(
        self, context: RunContext, snapshot: StateSnapshot, request: ModelRequested
    ) -> ActionProposal:
        record_call(self.ledger, "actor")
        return await super().propose(context, snapshot, request)


class LedgerJudge:
    def __init__(self, config: JudgeConfig, ledger: Path, score: int = 1) -> None:
        self.config, self.ledger, self.score = config, ledger, score

    async def judge(self, request: JudgeRequest) -> JudgeOutcome:
        record_call(self.ledger, "judge")
        return JudgeOutcome(status="scored", score=self.score)


class CancelLedgerJudge(LedgerJudge):
    async def judge(self, request: JudgeRequest) -> JudgeOutcome:
        record_call(self.ledger, "judge")
        return JudgeOutcome(status="cancelled", may_have_been_sent=True)


def fixture_manifest(judges: tuple[JudgeConfig, ...] | None = None) -> JobManifest:
    context = demo_context()
    configurations = (
        judges
        if judges is not None
        else (JudgeConfig(kind="exact"), JudgeConfig(kind="exact", timeout_seconds=15.0))
    )
    return JobManifest(
        spec=JobSpec(
            dataset="synthetic-sum",
            dataset_version="1",
            split="synthetic",
            provenance="Synthetic integer sum; no benchmark data.",
            samples=(
                Sample(
                    external_task_id="synthetic-sum",
                    question=context.input.text,
                    expected_answer="42",
                ),
            ),
        ),
        actor_config_json=json.dumps(
            {
                "kind": "synthetic",
                "run": to_data(context.config),
                "model_id": context.model_id,
                "model_version": context.model_version,
                "prompt_version": context.prompt_version,
                "adapters": {},
            },
            sort_keys=True,
        ),
        judges=configurations,
        judge_versions=tuple(config.version for config in configurations),
    )


def fixture_factory(store: RuntimeStore, ledger: Path) -> RuntimeFactory:
    def factory(actor: ActorInput, existing: RunContext | None) -> DurableRollout:
        context = existing or replace(
            demo_context(),
            run_id=actor.run_id,
            external_task_id=actor.external_task_id,
            input=replace(
                demo_context().input, message_id=uuid5(actor.run_id, "input"), text=actor.question
            ),
        )
        return DurableRollout(context, store, LedgerModel(ledger), DurableFakeTools(store))

    return factory


def fixture_cancel_manifest() -> JobManifest:
    manifest = fixture_manifest()
    return replace(
        manifest,
        spec=replace(
            manifest.spec,
            samples=(
                manifest.spec.samples[0],
                replace(manifest.spec.samples[0], external_task_id="second"),
            ),
        ),
    )


def main() -> None:
    root, boundary = Path(sys.argv[1]), sys.argv[2]
    cancelled = len(sys.argv) > 3 and sys.argv[3] == "cancelled"

    def barrier(actual: str) -> None:
        if actual == boundary:
            print("READY", flush=True)
            if not threading.Event().wait(30):
                raise RuntimeError("Parent did not terminate worker")

    manifest = fixture_cancel_manifest() if cancelled else fixture_manifest()
    ledger = root / "calls.jsonl"
    with (
        RuntimeStore(root / "runtime", StoreLimits.fake()) as runtime,
        JobStore(root, runtime.identity, manifest) as job,
    ):
        service = SerialJob(
            job,
            runtime,
            fixture_factory(runtime, ledger),
            tuple(
                (CancelLedgerJudge if cancelled else LedgerJudge)(config, ledger)
                for config in manifest.judges
            ),
            fault=barrier,
        )
        asyncio.run(service.run())


if __name__ == "__main__":
    main()
