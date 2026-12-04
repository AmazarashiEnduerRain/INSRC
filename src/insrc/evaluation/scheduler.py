"""Serial coordination and shared per-record logic; reserve judge attempts before I/O."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, replace
from uuid import UUID, uuid5

from insrc.domain.codec import ContractError, require, to_json
from insrc.domain.contracts import RunContext
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreError
from insrc.durable.store import RuntimeStore
from insrc.evaluation.contracts import (
    ImageInput,
    JudgeAttempt,
    digest,
    evaluation_status,
    judge_request,
    validate_context,
)
from insrc.evaluation.judge import JudgeGateway, JudgeOutcome
from insrc.evaluation.store import JobStore


@dataclass(frozen=True)
class ActorInput:
    run_id: UUID
    external_task_id: str
    question: str
    images: tuple[ImageInput, ...]


RuntimeFactory = Callable[[ActorInput, RunContext | None], DurableRollout]


def reconcile(job: JobStore, runtime: RuntimeStore) -> None:
    """Verify canonical state and repair only a snapshot lagging committed facts."""
    require(job.state.target == runtime.identity, "Runtime identity changed")
    require(runtime.root == job.root / "runtime", "Job ledger must own its runtime directory")
    for index, record in enumerate(job.state.records):
        try:
            state = runtime.state(record.run_id, rebuild=True)
        except StoreError as error:
            if error.code != "run_not_found":
                raise
            require(
                record.status in {"pending", "running"} and record.result is None,
                "Canonical run missing",
            )
            continue
        validate_context(job.manifest, record, state.context)
        require(
            not runtime.is_quarantined(record.run_id), "Restored run requires independent review"
        )
        runtime.verify_dependencies(record.run_id)
        require(record.result is None or record.result == state.result, "Canonical final changed")
        updated = replace(record, status=state.status, result=state.result)
        job.update(index, updated)


class SerialJob:
    def __init__(
        self,
        job: JobStore,
        runtime: RuntimeStore,
        factory: RuntimeFactory,
        judges: tuple[JudgeGateway, ...],
        *,
        fault: Callable[[str], None] | None = None,
    ) -> None:
        require(
            tuple(j.config for j in judges) == job.manifest.judges, "Judge configuration mismatch"
        )
        self.job, self.runtime, self.factory, self.judges = job, runtime, factory, judges
        self.fault = fault or (lambda _: None)

    def _interrupt_unfinished_judges(self) -> None:
        for index, record in enumerate(self.job.state.records):
            if record.attempts and record.attempts[-1].outcome is None:
                attempt = replace(
                    record.attempts[-1],
                    outcome=JudgeOutcome(status="interrupted", may_have_been_sent=True),
                )
                self.job.update(index, replace(record, attempts=(*record.attempts[:-1], attempt)))

    async def _judge(self, index: int) -> None:
        if bool(self.job.state.cancelled):
            return
        record = self.job.state.records[index]
        if evaluation_status(self.job.manifest, record) != "unjudged":
            return
        try:
            request = judge_request(self.job.manifest, record)
        except ContractError:
            self.job.update(index, replace(record, judge_error="input_invalid"))
            return
        for judge_index in range(len(record.attempts), len(self.judges)):
            if self.job.state.cancelled:
                return
            attempt = JudgeAttempt(
                attempt_id=uuid5(record.run_id, f"judge/{judge_index}"),
                judge_index=judge_index,
                request_sha256=digest(to_json(request)),
            )
            record = replace(record, attempts=(*record.attempts, attempt))
            self.job.update(index, record)
            self.fault("judge_started")
            try:
                deadline = asyncio.timeout(self.judges[judge_index].config.timeout_seconds)
                async with deadline:
                    outcome = await self.judges[judge_index].judge(request)
                if deadline.expired():
                    outcome = replace(outcome, status="timeout", score=None)
            except asyncio.CancelledError:
                outcome = JudgeOutcome(status="cancelled", may_have_been_sent=True)
            except TimeoutError:
                outcome = JudgeOutcome(status="timeout", may_have_been_sent=True)
            except Exception:
                # Adapter bugs/errors are uncertain calls, not valid zero scores.
                outcome = JudgeOutcome(status="invalid", may_have_been_sent=True)
            self.fault("judge_returned")
            record = replace(
                record, attempts=(*record.attempts[:-1], replace(attempt, outcome=outcome))
            )
            self.job.update(index, record, cancel=outcome.status == "cancelled")
            self.fault("judge_finished")
            if outcome.status in {"scored", "cancelled", "interrupted"}:
                return

    async def run(self, *, resume: bool = False, recover: bool = False) -> None:
        if self.job.running:
            raise StoreError("job_active")
        self.job.running = True
        try:
            await self._run(resume=resume, recover=recover)
        finally:
            self.job.running = False

    async def _run(self, *, resume: bool, recover: bool) -> None:
        require(self.job.manifest.scheduler_version == "serial/v1", "Serial policy required")
        reconcile(self.job, self.runtime)
        self._interrupt_unfinished_judges()
        if self.job.state.cancelled:
            if not resume:
                return
            self.job.cancel(False)
        try:
            for index in range(len(self.job.state.records)):
                if self.job.state.cancelled:
                    break
                await self._run_record(index, recover=recover)
                # Give cancellation a boundary even when fake adapters never suspend.
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            self.job.cancel()
            reconcile(self.job, self.runtime)
            raise

    async def _drain_service(self, service: DurableRollout) -> None:
        await service.drain()

    async def _run_record(self, index: int, *, recover: bool) -> None:
        record = self.job.state.records[index]
        if record.result is None and (record.status != "recovery_blocked" or recover):
            sample = self.job.manifest.spec.samples[record.sample_index]
            try:
                context = self.runtime.state(record.run_id).context
            except StoreError as error:
                if error.code != "run_not_found":
                    raise
                context = None
            actor_input = ActorInput(
                record.run_id, sample.external_task_id, sample.question, sample.images
            )
            service = self.factory(actor_input, context)
            require(
                service.store is self.runtime and service.target == self.runtime.identity,
                "Actor runtime store mismatch",
            )
            validate_context(self.job.manifest, record, service.context)
            self.job.update(index, replace(record, status="running"))
            self.fault("rollout_started")
            try:
                state = await service.run(recover=recover)
                self.fault("rollout_returned")
                self.job.update(index, replace(record, status=state.status, result=state.result))
            finally:
                await self._drain_service(service)
        await self._judge(index)
