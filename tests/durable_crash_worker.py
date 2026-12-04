"""Subprocess-only crash fixture. Parent observes stdout barrier, then kills this process."""

import asyncio
import io
import sys
import threading
from dataclasses import replace
from pathlib import Path

from insrc.adapters.fakes import SumModel
from insrc.demo import demo_context
from insrc.domain.contracts import RunStarted
from insrc.durable.contracts import AppendCommand, Fact
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore


def main() -> None:
    root, boundary, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    occurrences: dict[str, int] = {}

    def barrier(name: str) -> None:
        occurrences[name] = occurrences.get(name, 0) + 1
        if name == boundary or f"{name}:{occurrences[name]}" == boundary:
            print("READY", flush=True)
            if not threading.Event().wait(30):
                raise RuntimeError("Parent failed to terminate crash fixture")

    if mode == "migration":
        with RuntimeStore(root, StoreLimits.fake(), fault=barrier):
            pass
        return
    with RuntimeStore(root, StoreLimits.fake()) as store:
        tools = DurableFakeTools(store, ledger=root.parent / "external.jsonl")
        service = DurableRollout(demo_context(), store, SumModel(), tools, fault=barrier)
        if mode == "append":
            store.fault = barrier
            service.start()
        elif mode == "artifact":
            context = demo_context()
            ref = store.files.prepare(
                io.BytesIO(b"synthetic artifact"),
                run_id=context.run_id,
                action_id=None,
                media_type="image/png",
                width=1,
                height=1,
            )
            barrier("file_published")
            context = replace(context, input=replace(context.input, images=(ref,)))
            store.fault = barrier
            store.append(
                AppendCommand(
                    target=store.identity,
                    command_id=service.command_id("create"),
                    run_id=context.run_id,
                    expected_seq=0,
                    kind="create",
                    facts=(Fact(payload=RunStarted(context=context)),),
                )
            )
        elif mode == "final":

            def final_fault(name: str) -> None:
                row = store.connection.execute("SELECT finished FROM runs").fetchone()
                if row and row[0]:
                    barrier(name)

            store.fault = final_fault
            asyncio.run(service.run())
        else:
            asyncio.run(service.run())


if __name__ == "__main__":
    main()
