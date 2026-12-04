"""One coordinator, a shared bounded pool, and exclusive per-record execution.

Workers include actor, tool/reconciliation and judge work in one lease. All SQLite
mutations execute synchronously on the coordinator loop. No child creates a pool.
"""

import asyncio
from collections.abc import Callable
from functools import partial

from insrc.domain.codec import ContractError, require
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreError
from insrc.durable.store import RuntimeStore
from insrc.evaluation.contracts import ConcurrentManifest, evaluation_status
from insrc.evaluation.judge import JudgeGateway
from insrc.evaluation.pool import BoundedPool, Ticket
from insrc.evaluation.scheduler import RuntimeFactory, SerialJob, reconcile
from insrc.evaluation.store import JobStore


class ConcurrentJob(SerialJob):
    def __init__(
        self,
        job: JobStore,
        runtime: RuntimeStore,
        factory: RuntimeFactory,
        judges: tuple[JudgeGateway, ...],
        *,
        pool: BoundedPool,
        fault: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(job, runtime, factory, judges, fault=fault)
        if not isinstance(job.manifest, ConcurrentManifest):
            raise ContractError("Concurrent policy required")
        require(job.manifest.schedule == pool.config, "Shared pool policy mismatch")
        require(
            runtime.max_active_runs == pool.config.workers,
            "Runtime and scheduler capacity mismatch",
        )
        self.pool = pool
        self.tickets: list[Ticket] = []  # At most the manifest's 256 records.
        self.failed = False
        self._coordinator: asyncio.Task[object] | None = None
        self._exited = asyncio.Event()
        self._exited.set()

    async def run(self, *, resume: bool = False, recover: bool = False) -> None:
        if self.job.running:
            raise StoreError("job_active")
        self._coordinator = asyncio.current_task()
        self._exited = asyncio.Event()
        try:
            await super().run(resume=resume, recover=recover)
        finally:
            self._coordinator = None
            self._exited.set()

    async def _drain_service(self, service: DurableRollout) -> None:
        # An adapter may suppress cancellation. Keep its worker lease until the
        # underlying operations actually finish; deadlines cannot prove remote exit.
        async def settle() -> None:
            tasks = service.pending_tasks()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            # Also flush callbacks for just-finished recovery queries before
            # returning the execution lease or closing the runtime owner.
            await service.drain(0)

        settled = asyncio.create_task(settle())
        cancelled = False
        while not settled.done():
            try:
                await asyncio.shield(settled)
            except asyncio.CancelledError:
                cancelled = True
        settled.result()
        if cancelled:
            raise asyncio.CancelledError

    def _stop_tickets(self) -> None:
        for ticket in self.tickets:
            ticket.request_cancel()

    def _finished(self, future: asyncio.Future[None]) -> None:
        # A durable user cancellation (including a cancelled judge) broadcasts
        # cancellation to siblings; an ordinary worker error stops new admission.
        if self.job.state.cancelled:
            self._stop_tickets()

    async def _work(self, index: int, *, recover: bool) -> None:
        if self.job.state.cancelled or self.failed:
            return
        try:
            await self._run_record(index, recover=recover)
        except asyncio.CancelledError:
            self.job.cancel()
            raise
        except BaseException:
            self.failed = True
            raise

    async def cancel(self) -> None:
        """External control: persist intent and wait for the whole coordinator to exit."""
        if self.pool.in_worker() or asyncio.current_task() is self._coordinator:
            raise StoreError("job_self_cancel")
        coordinator, exited = self._coordinator, self._exited
        try:
            self.job.cancel()
        finally:
            self._stop_tickets()
            if coordinator is not None:
                # Also interrupt an admission wait whose ticket has not yet returned.
                coordinator.cancel()
                waiter = asyncio.create_task(exited.wait())
                cancelled = False
                while not waiter.done():
                    try:
                        await asyncio.shield(waiter)
                    except asyncio.CancelledError:
                        cancelled = True
                if cancelled:
                    raise asyncio.CancelledError

    async def _settle_tickets(self) -> list[BaseException | None]:
        if not self.tickets:
            return []
        settled = asyncio.gather(*(t.wait() for t in self.tickets), return_exceptions=True)
        while not settled.done():
            try:
                await asyncio.shield(settled)
            except asyncio.CancelledError:
                # Repeated cancellation must not drop live work or release stores.
                self._stop_tickets()
        return settled.result()

    async def _run(self, *, resume: bool, recover: bool) -> None:
        manifest = self.job.manifest
        if not isinstance(manifest, ConcurrentManifest):
            raise ContractError("Concurrent policy required")
        # Global repair happens only before workers start, and after they all exit.
        reconcile(self.job, self.runtime)
        self._interrupt_unfinished_judges()
        if self.job.state.cancelled:
            if not resume:
                return
            self.job.cancel(False)
        self.tickets = []
        self.failed = False
        foreground = set(manifest.foreground_sample_ids)
        indices = sorted(
            range(len(self.job.state.records)),
            key=lambda i: (
                manifest.spec.samples[self.job.state.records[i].sample_index].external_task_id
                not in foreground
            ),
        )
        try:
            for index in indices:
                if bool(self.job.state.cancelled) or bool(self.failed):
                    break
                record = self.job.state.records[index]
                if (
                    record.result is not None and evaluation_status(manifest, record) != "unjudged"
                ) or (record.status == "recovery_blocked" and not recover):
                    continue
                ticket = await self.pool.submit(
                    f"{self.runtime.identity.store_id}/{record.run_id}",
                    partial(self._work, index, recover=recover),
                    foreground=manifest.spec.samples[record.sample_index].external_task_id
                    in foreground,
                )
                self.tickets.append(ticket)
                ticket.future.add_done_callback(self._finished)
                if bool(self.job.state.cancelled) or bool(self.failed):
                    ticket.request_cancel()
            # Shield futures: cancellation of the coordinator must go through
            # tickets so that execution leases outlive cancellation requests.
            await asyncio.shield(
                asyncio.gather(*(t.future for t in self.tickets), return_exceptions=True)
            )
        except asyncio.CancelledError:
            try:
                self.job.cancel()
            finally:
                self._stop_tickets()
                await self._settle_tickets()
            reconcile(self.job, self.runtime)
            raise
        except BaseException:
            self._stop_tickets()
            await self._settle_tickets()
            raise
        results = await self._settle_tickets()
        reconcile(self.job, self.runtime)
        for result in results:
            if isinstance(result, BaseException) and not isinstance(result, asyncio.CancelledError):
                raise result
