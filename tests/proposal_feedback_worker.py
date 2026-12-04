"""Process-death fixture at durable proposal correction barriers."""

import asyncio
import sys
import threading
from dataclasses import replace
from pathlib import Path

from insrc.adapters.fakes import Reply, ScriptedModel
from insrc.demo import demo_context
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.proposal_feedback import FEEDBACK_PROFILE
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore


def main() -> None:
    root, boundary = Path(sys.argv[1]), sys.argv[2]

    def fault(name: str) -> None:
        if name == boundary:
            print("READY", flush=True)
            threading.Event().wait()

    with RuntimeStore(root, StoreLimits.fake()) as store:
        context = replace(demo_context(), prompt_version=FEEDBACK_PROFILE)
        model = ScriptedModel((Reply(text="<answer>open"),))
        asyncio.run(
            DurableRollout(context, store, model, DurableFakeTools(store), fault=fault).run()
        )


if __name__ == "__main__":
    main()
