"""Isolated process-death probe; only a local MockTransport is ever invoked."""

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
from insrc.domain.codec import to_data
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.knowledge.contracts import digest
from insrc.learning.contracts import make_artifact
from insrc.learning.runtime import format_injection, knowledge_usage, start_with_reading


def main() -> None:
    root, boundary, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    ledger = root.parent / "calls.jsonl"

    def handler(request: httpx.Request) -> httpx.Response:
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"sha256": digest(json.loads(request.content))}) + "\n")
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

    def fault(label: str) -> None:
        if label == boundary:
            os._exit(77)

    with RuntimeStore(root, StoreLimits.fake()) as store:
        tools = ToolRegistry(store, ())
        config = ModelConfig(
            base_url="http://127.0.0.1:1/v1",
            model="reading-crash-fixture",
            api_key_env=None,
            allow_loopback_http=True,
        )
        model = OpenAICompatibleModel(store, tools, config, transport=httpx.MockTransport(handler))
        context = replace(
            demo_context(),
            run_id=UUID("4d6a6512-1d98-4926-906c-6ec9f7661aa2"),
            model_id=config.model,
            model_version=model.version,
            prompt_version=PROMPT_VERSION,
            config=replace(demo_context().config, allowed_tools=()),
        )
        selected = [
            {
                "kind": "experience",
                "identity": "ab40cd3e-67c1-49a7-ac80-98d5e84a7641",
                "text": "Use the image labels as evidence.",
            }
        ]
        artifact = make_artifact(
            "reading",
            {
                "run_id": str(context.run_id),
                "task": to_data(context.input),
                "context_sha256": digest(context),
                "snapshot": {"snapshot_id": "a" * 64},
                "selected": selected,
                "injection_text": format_injection(selected),
                "max_injection_bytes": 4096,
            },
        )
        if mode == "bind":
            store.fault = fault
        start_with_reading(context, store, artifact)
        if mode == "bind":
            print(json.dumps({"seq": store.state(context.run_id).seq}))
            return
        state = asyncio.run(DurableRollout(context, store, model, tools, fault=fault).run())
        print(json.dumps({"status": state.status, "usage": knowledge_usage(store, context.run_id)}))


if __name__ == "__main__":
    main()
