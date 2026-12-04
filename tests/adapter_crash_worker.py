"""Actual process-death probe for the durable model I/O boundary (synthetic HTTP only)."""

import asyncio
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from uuid import UUID

import httpx

from insrc.adapters.openai_compatible import PROMPT_VERSION, ModelConfig, OpenAICompatibleModel
from insrc.adapters.registry import ToolRegistry
from insrc.demo import demo_context
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore


def main() -> None:
    root, boundary = Path(sys.argv[1]), sys.argv[2]
    ledger = root.parent / "model-calls.jsonl"

    def handler(_: httpx.Request) -> httpx.Response:
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"invoked": True}) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "<answer>ok</answer>"},
                    }
                ]
            },
        )

    def fault(name: str) -> None:
        if name == boundary:
            os._exit(77)

    with RuntimeStore(root, StoreLimits.fake()) as store:
        registry = ToolRegistry(store, ())
        config = ModelConfig(
            base_url="http://127.0.0.1:1/v1",
            model="crash-fixture",
            api_key_env=None,
            allow_loopback_http=True,
        )
        model = OpenAICompatibleModel(
            store, registry, config, transport=httpx.MockTransport(handler)
        )
        context = replace(
            demo_context(),
            run_id=UUID("fb98c480-8eb6-4f97-913b-c09cba27a22d"),
            model_id=config.model,
            model_version=model.version,
            prompt_version=PROMPT_VERSION,
            config=replace(demo_context().config, allowed_tools=()),
        )
        state = asyncio.run(DurableRollout(context, store, model, registry, fault=fault).run())
        print(json.dumps({"status": state.status, "executions": state.executions}))


if __name__ == "__main__":
    main()
