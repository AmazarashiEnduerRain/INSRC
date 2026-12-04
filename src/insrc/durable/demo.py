"""Composition root for the persistent, local-only synthetic sum demonstration."""

from pathlib import Path

from insrc.adapters.fakes import SumModel
from insrc.demo import demo_context
from insrc.domain.codec import to_data
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore


async def run_durable_demo(
    root: Path, *, recover: bool = False, events: bool = False
) -> dict[str, object]:
    with RuntimeStore(root, StoreLimits.fake()) as store:
        tools = DurableFakeTools(store)
        service = DurableRollout(demo_context(), store, SumModel(), tools)
        state = await service.run(recover=recover)
        document: dict[str, object] = {
            "target": to_data(store.identity),
            "status": state.status,
            "result": to_data(state.result) if state.result else None,
            "seq": state.seq,
            "fake_invocations_this_process": len(tools.invocations),
            "fake_queries_this_process": len(tools.queries),
        }
        if events:
            document["events"] = [
                to_data(event) for event in store.iter_events(state.context.run_id)
            ]
        return document
