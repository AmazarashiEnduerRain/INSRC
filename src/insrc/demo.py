"""Composition root for the reproducible, side-effect-free demonstration."""

from datetime import UTC, datetime
from uuid import NAMESPACE_URL, uuid5

from insrc.adapters.fakes import DefaultAutoController, FakeToolGateway, SumModel
from insrc.adapters.memory import MemoryEventSink
from insrc.domain.contracts import Message, Role, RolloutEvent, RolloutResult, RunConfig, RunContext
from insrc.runtime import RolloutService


def demo_context() -> RunContext:
    run_id = uuid5(NAMESPACE_URL, "insrc:stage2.3:sum-demo/v1")
    return RunContext(
        run_id=run_id,
        external_task_id="synthetic-sum-20-22",
        input=Message(message_id=uuid5(run_id, "input"), role=Role.USER, text="求 20+22"),
        config=RunConfig(),
        model_id="fake/sum",
        model_version="1",
        prompt_version="sum/v1",
    )


async def run_demo() -> tuple[RolloutResult, tuple[RolloutEvent, ...]]:
    events = MemoryEventSink()
    context = demo_context()
    service = RolloutService(
        context,
        SumModel(),
        FakeToolGateway(events),
        events,
        DefaultAutoController(),
        clock=lambda: datetime(2026, 9, 16, tzinfo=UTC),
    )
    return await service.run(), events.read(context.run_id)
