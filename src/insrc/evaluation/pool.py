"""A single-event-loop pool with bounded admission, queues, and actual execution."""

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass
from types import TracebackType
from typing import ClassVar

from insrc.domain.codec import Contract, require
from insrc.durable.storage_support import StoreError

MAX_ADMISSION_WAITERS = 8
LATENCY_SAMPLES = 128
_CURRENT_POOL: ContextVar[object | None] = ContextVar("insrc_current_pool", default=None)
Work = Callable[[], Awaitable[None]]


@dataclass(frozen=True, kw_only=True)
class PoolConfig(Contract):
    schema_version: ClassVar[str] = "insrc.scheduler/v1"
    workers: int = 8
    queue_capacity: int = 16
    foreground_slots: int = 1

    def validate(self) -> None:
        require(1 <= self.workers <= 8, "Worker limit")
        require(1 <= self.queue_capacity <= 256, "Queue capacity limit")
        require(0 <= self.foreground_slots < self.workers, "Foreground reservation limit")


async def _wait_for_exit(completion: asyncio.Future[None]) -> None:
    """A caller's cancellation never converts outstanding work into completed work."""
    cancelled = False
    while not completion.done():
        try:
            await asyncio.shield(completion)
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError


class Ticket:
    def __init__(self, pool: "BoundedPool", key: str, work: Work, foreground: bool) -> None:
        self._pool, self._key, self._work = pool, key, work
        self._foreground = foreground
        self._admitted_at = pool._loop.time()
        self._started_at: float | None = None
        self._task: asyncio.Task[None] | None = None
        self._cancel_requested = False
        self._work_cancelled = False
        self._error: BaseException | None = None
        self.future: asyncio.Future[None] = pool._loop.create_future()
        self._completion: asyncio.Future[None] = pool._loop.create_future()
        self.future.add_done_callback(self._observe_future)

    def _observe_future(self, future: asyncio.Future[None]) -> None:
        if future.cancelled():
            self.request_cancel()
        else:
            # Exceptions remain available to awaiters, without unobserved-future warnings.
            future.exception()

    def request_cancel(self) -> None:
        """Request once; active work keeps its permit until it actually exits."""
        if self._completion.done() or self._cancel_requested:
            return
        self._pool._check_loop()
        self._cancel_requested = True
        self._pool._counts["cancel_requests"] += 1
        if self._task is None:
            queue = self._pool._foreground if self._foreground else self._pool._background
            queue.remove(self)
            self._pool._finish(self)
        else:
            self._task.cancel()

    async def cancel(self) -> None:
        if asyncio.current_task() is self._task:
            raise StoreError("pool_self_wait")
        self.request_cancel()
        await _wait_for_exit(self._completion)

    async def wait(self) -> None:
        """Observe real completion; cancelling this observer does not cancel the work."""
        if asyncio.current_task() is self._task:
            raise StoreError("pool_self_wait")
        await asyncio.shield(self._completion)
        self.future.result()


@dataclass(eq=False)
class _Admission:
    key: str
    foreground: bool
    started_at: float


class BoundedPool:
    def __init__(self, config: PoolConfig) -> None:
        require(isinstance(config, PoolConfig), "Pool configuration required")
        self.config = config
        self._state = "new"
        self._loop: asyncio.AbstractEventLoop
        self._changed: asyncio.Event
        self._closed: asyncio.Future[None]
        self._foreground: deque[Ticket] = deque()
        self._background: deque[Ticket] = deque()
        self._foreground_admission: deque[_Admission] = deque()
        self._background_admission: deque[_Admission] = deque()
        self._active: dict[str, Ticket] = {}
        self._keys: set[str] = set()
        self._active_background = 0
        self._counts = dict.fromkeys(
            ("accepted", "completed", "failed", "cancelled", "cancel_requests", "admission_waits"),
            0,
        )
        self._peaks = dict.fromkeys(
            ("active", "active_background", "queued", "admission_waiters"), 0
        )
        self._latencies: dict[str, deque[float]] = {
            name: deque(maxlen=LATENCY_SAMPLES)
            for name in ("queue_wait_ms", "execution_ms", "admission_wait_ms")
        }

    async def __aenter__(self) -> "BoundedPool":
        if self.in_worker():
            raise StoreError("pool_nested_start")
        if self._state != "new":
            raise StoreError("pool_already_started")
        self._loop = asyncio.get_running_loop()
        self._changed = asyncio.Event()
        self._closed = self._loop.create_future()
        self._state = "open"
        return self

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    def _check_loop(self) -> None:
        if self._state == "new":
            raise StoreError("pool_not_started")
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            raise StoreError("pool_wrong_loop") from None
        if current is not self._loop:
            raise StoreError("pool_wrong_loop")

    def in_worker(self) -> bool:
        """Inherited child task contexts also retain the pool-worker boundary."""
        return _CURRENT_POOL.get() is not None

    def _queued(self) -> int:
        return len(self._foreground) + len(self._background)

    def _admitting(self) -> int:
        return len(self._foreground_admission) + len(self._background_admission)

    def _signal(self) -> None:
        previous, self._changed = self._changed, asyncio.Event()
        previous.set()
        if (
            self._state == "closing"
            and not self._active
            and not self._admitting()
            and not self._queued()
        ):
            self._state = "closed"
            if not self._closed.done():
                self._closed.set_result(None)

    def _remember_peaks(self) -> None:
        values = {
            "active": len(self._active),
            "active_background": self._active_background,
            "queued": self._queued(),
            "admission_waiters": self._admitting(),
        }
        for name, value in values.items():
            self._peaks[name] = max(self._peaks[name], value)

    def _can_admit(self, admission: _Admission) -> bool:
        priority = self._foreground_admission or self._background_admission
        return bool(priority and priority[0] is admission) and (
            self._queued() < self.config.queue_capacity
            or (admission.foreground and len(self._active) < self.config.workers)
        )

    async def submit(self, key: str, work: Work, *, foreground: bool = False) -> Ticket:
        self._check_loop()
        if self.in_worker():
            raise StoreError("pool_nested_submit")
        if self._state != "open":
            raise StoreError("pool_closed")
        require(type(key) is str and bool(key.strip()), "Task key required")
        try:
            require(len(key.encode("utf-8")) <= 512, "Task key byte limit")
        except UnicodeError:
            require(False, "Invalid task key encoding")
        require(callable(work) and type(foreground) is bool, "Invalid work submission")
        if key in self._keys:
            raise StoreError("pool_duplicate_key")
        if self._admitting() >= MAX_ADMISSION_WAITERS:
            raise StoreError("pool_admission_limit")
        admission = _Admission(key, foreground, self._loop.time())
        admissions = self._foreground_admission if foreground else self._background_admission
        admissions.append(admission)
        self._keys.add(key)
        accepted = False
        waited = False
        try:
            while not self._can_admit(admission):
                if self._state != "open":
                    raise StoreError("pool_closed")
                if not waited:
                    waited = True
                    self._counts["admission_waits"] += 1
                    self._remember_peaks()
                await self._changed.wait()
            if self._state != "open":
                raise StoreError("pool_closed")
            ticket = Ticket(self, key, work, foreground)
            admissions.remove(admission)
            accepted = True
            self._counts["accepted"] += 1
            self._latencies["admission_wait_ms"].append(
                (self._loop.time() - admission.started_at) * 1000
            )
            if self._queued() == self.config.queue_capacity:
                # A foreground request may directly use an idle reserved slot even when
                # every queue slot is occupied by background work.
                self._start(ticket)
            else:
                (self._foreground if foreground else self._background).append(ticket)
                self._remember_peaks()
                self._pump()
            self._signal()
            return ticket
        finally:
            if not accepted:
                admissions.remove(admission)
                self._keys.discard(key)
                self._pump()
                self._signal()

    def _start(self, ticket: Ticket) -> None:
        self._active[ticket._key] = ticket
        self._active_background += int(not ticket._foreground)
        task = self._loop.create_task(self._execute(ticket), name="insrc-pool-work")
        ticket._task = task
        task.add_done_callback(lambda done: self._task_exited(ticket, done))
        self._remember_peaks()

    def _pump(self) -> None:
        while self._state == "open" and len(self._active) < self.config.workers:
            if self._foreground:
                ticket = self._foreground.popleft()
            elif (
                self._background
                and not self._foreground_admission
                and self._active_background < self.config.workers - self.config.foreground_slots
            ):
                ticket = self._background.popleft()
            else:
                break
            self._start(ticket)

    async def _execute(self, ticket: Ticket) -> None:
        token = _CURRENT_POOL.set(self)
        ticket._started_at = self._loop.time()
        self._latencies["queue_wait_ms"].append((ticket._started_at - ticket._admitted_at) * 1000)
        try:
            await ticket._work()
        except asyncio.CancelledError:
            ticket._work_cancelled = True
        except BaseException as error:
            ticket._error = error
        finally:
            _CURRENT_POOL.reset(token)

    def _task_exited(self, ticket: Ticket, task: asyncio.Task[None]) -> None:
        # Task callbacks also run if cancellation occurs before the coroutine first runs.
        if task.cancelled():
            ticket._work_cancelled = True
        else:
            error = task.exception()
            if error is not None:
                ticket._error = error
        self._active.pop(ticket._key)
        self._active_background -= int(not ticket._foreground)
        if ticket._started_at is not None:
            self._latencies["execution_ms"].append((self._loop.time() - ticket._started_at) * 1000)
        self._finish(ticket)

    def _finish(self, ticket: Ticket) -> None:
        if ticket._error is not None:
            status = "failed"
            if not ticket.future.done():
                ticket.future.set_exception(ticket._error)
        elif ticket._cancel_requested or ticket._work_cancelled or ticket.future.cancelled():
            status = "cancelled"
            if not ticket.future.done():
                ticket.future.cancel()
        else:
            status = "completed"
            if not ticket.future.done():
                ticket.future.set_result(None)
        self._counts[status] += 1
        self._keys.discard(ticket._key)
        # Release the callable and duplicate error reference; the result future retains errors.
        ticket._work = _nothing
        ticket._error = None
        ticket._completion.set_result(None)
        self._pump()
        self._signal()

    async def close(self) -> None:
        self._check_loop()
        if self.in_worker():
            raise StoreError("pool_nested_close")
        if self._state == "open":
            self._state = "closing"
            tickets = (*self._foreground, *self._background, *self._active.values())
            for ticket in tickets:
                ticket.request_cancel()
            self._signal()
        await _wait_for_exit(self._closed)

    def snapshot(self) -> dict[str, object]:
        return {
            "state": self._state,
            "workers": self.config.workers,
            "queue_capacity": self.config.queue_capacity,
            "foreground_slots": self.config.foreground_slots,
            "max_admission_waiters": MAX_ADMISSION_WAITERS,
            "latency_sample_limit": LATENCY_SAMPLES,
            "active": len(self._active),
            "active_background": self._active_background,
            "active_foreground": len(self._active) - self._active_background,
            "queued": self._queued(),
            "queued_background": len(self._background),
            "queued_foreground": len(self._foreground),
            "admission_waiters": self._admitting(),
            **self._counts,
            **{"peak_" + name: value for name, value in self._peaks.items()},
            **{
                name: [round(value, 3) for value in samples]
                for name, samples in self._latencies.items()
            },
        }


async def _nothing() -> None:
    """Release a finished ticket's original callable without retaining its closure."""
