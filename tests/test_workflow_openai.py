"""Real adapter assembly over mock HTTP, including images and offline receipt replay."""

import asyncio
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from PIL import Image

from insrc.adapters.http import JsonHttp
from insrc.domain.codec import ContractError
from insrc.learning.generation import (
    ACCUMULATION_PROMPTS,
    MAINTENANCE_PROMPTS,
    PROMPTS,
    operation_prompt,
)
from insrc.workflow.application import run_workflow
from insrc.workflow.config import load_workflow_config
from insrc.workflow.fixtures import FixtureActor, WorkflowFixtureGateway


def test_openai_profile_full_image_loop_and_offline_completed_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    roles = ("ACTOR_TEST", "KNOWLEDGE_TEST", "CAPTION_TEST", "EMBEDDING_TEST")
    for role in roles:
        monkeypatch.setenv(role, "offline-test-credential")
    actor_config = tmp_path / "actor.toml"
    actor_config.write_text(
        """[model]
base_url="https://offline.example/v1"
model="actor"
api_key_env="ACTOR_TEST" # pragma: allowlist secret
[run]
allowed_tools=["sum"]
max_steps=8
""",
        encoding="utf-8",
    )
    config = tmp_path / "workflow.toml"
    config.write_text(
        """[workflow]
profile="openai"
actor_config="actor.toml"
generation_timeout_seconds=123.0
caption_timeout_seconds=87.0
structured_json=true
[generation]
base_url="https://offline.example/v1"
model="knowledge"
api_key_env="KNOWLEDGE_TEST" # pragma: allowlist secret
[caption]
base_url="https://offline.example/v1"
model="caption"
api_key_env="CAPTION_TEST" # pragma: allowlist secret
[embedding]
base_url="https://offline.example/v1"
model="embedding"
model_version="test-v1"
dimensions=4
api_key_env="EMBEDDING_TEST" # pragma: allowlist secret
[reading]
min_similarity=-1.0
[maintenance]
min_similarity=-1.0
[accumulation.skill_policy]
final_batch=true
""",
        encoding="utf-8",
    )
    with Image.new("RGB", (160, 80), "white") as image:
        image.save(tmp_path / "input.png")
    observed: list[dict[str, Any]] = []
    actor, knowledge = FixtureActor(), WorkflowFixtureGateway()

    async def reply(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["model"] in {"knowledge", "caption"}:
            expected_timeout = 123.0 if body["model"] == "knowledge" else 87.0
            assert request.extensions["timeout"]["read"] == expected_timeout
        observed.append(body)
        if body["model"] == "actor":
            return actor.reply(request)
        if body["model"] == "embedding":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": i, "embedding": [1.0, 2.0, 3.0, 4.0]}
                        for i in range(len(body["input"]))
                    ]
                },
            )
        system = body["messages"][0]["content"]
        operations = [
            x
            for x in (*PROMPTS, *ACCUMULATION_PROMPTS, *MAINTENANCE_PROMPTS)
            if system.startswith(operation_prompt(x))
        ]
        assert len(operations) == 1
        operation = operations[0]
        if operation == "critique" or operation.startswith("maintenance_"):
            assert body["response_format"] == {"type": "json_object"}
        else:
            assert "response_format" not in body
        user = body["messages"][1]["content"]
        inputs = user[0]["text"] if isinstance(user, list) else user
        if operation == "caption":
            assert body["model"] == "caption"
            assert isinstance(user, list) and any(x["type"] == "image_url" for x in user)
            text = "A plain white synthetic image; no visible arithmetic expression."
        else:
            assert body["model"] == "knowledge"
            text = (await knowledge.generate(operation, inputs)).text
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": text},
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            },
        )

    original = JsonHttp.__init__

    def install(
        self: JsonHttp,
        base_url: str,
        *,
        api_key_env: str | None,
        allow_loopback_http: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        assert transport is None
        original(
            self,
            base_url,
            api_key_env=api_key_env,
            allow_loopback_http=allow_loopback_http,
            transport=httpx.MockTransport(reply),
        )

    monkeypatch.setattr(JsonHttp, "__init__", install)
    store = tmp_path / "store"
    requests: list[Path] = []

    async def action(name: str, **kwargs: Any) -> dict[str, Any]:
        path = tmp_path / f"request-{len(requests)}.json"
        requests.append(path)
        path.write_text(
            json.dumps(
                {
                    "schema_version": "insrc.workflow-request/v1",
                    "operation_id": str(uuid4()),
                    "action": name,
                    **kwargs,
                }
            ),
            encoding="utf-8",
        )
        output = await run_workflow(store, config, path)
        assert output["status"] == "completed", output
        return output

    async def run() -> None:
        first = await action(
            "infer",
            question="What is 20 plus 22?",
            external_task_id="image-task",
            images=["input.png"],
        )
        second = await action(
            "infer",
            question="What is 20 plus 22?",
            external_task_id="image-task",
            images=["input.png"],
        )
        accumulated = await action(
            "accumulate", run_ids=[first["result"]["run_id"], second["result"]["run_id"]]
        )
        assert accumulated["calls_this_process"]["caption"] > 0
        assert accumulated["calls_this_process"]["generation"] >= 5
        body = accumulated["result"]["body"]
        candidates = [rid for item in body["samples"] for rid in item["candidate_ids"]]
        assert candidates
        await action("maintain", candidate_ids=candidates)
        await action(
            "publish-skill",
            result_id=body["skill_result_id"],
            decision_ref="mock-validation/v1",
            reason="Explicit synthetic validation",
        )
        after = await action("infer", question="What is 20 plus 22?", external_task_id="after")
        assert after["result"]["answer"] == "42"
        assert after["result"]["model_calls"]
        assert any(x["exposed_ids"] for x in after["result"]["knowledge_usage"]["actions"])
        assert after["calls_this_process"]["actor"] == 2
        assert after["calls_this_process"]["embedding"] > 0
        sent = len(observed)
        for role in roles:
            monkeypatch.delenv(role)
        replay = await run_workflow(store, config, requests[-1], resume=True)
        assert replay["result"] == after["result"]
        assert replay["external_calls"] == 0
        assert len(observed) == sent

    asyncio.run(run())


@pytest.mark.parametrize("value", ["true", '"120"', "0", "301", "nan", "inf", "-inf"])
@pytest.mark.parametrize("field", ["generation_timeout_seconds", "caption_timeout_seconds"])
def test_generation_timeout_configuration_bounds(tmp_path: Path, field: str, value: str) -> None:
    path = tmp_path / "workflow.toml"
    path.write_text(f'[workflow]\nprofile="fixture"\n{field}={value}\n', encoding="utf-8")
    with pytest.raises(ContractError):
        load_workflow_config(path)


def test_caption_deadline_defaults_to_shared_generation_deadline(tmp_path: Path) -> None:
    path = tmp_path / "workflow.toml"
    path.write_text(
        '[workflow]\nprofile="fixture"\ngeneration_timeout_seconds=120\n', encoding="utf-8"
    )
    config = load_workflow_config(path)
    assert config.generation_timeout_seconds == config.caption_timeout_seconds == 120
    assert config.manifest()["generation_timeout_seconds"] == 120.0
    assert config.manifest()["caption_timeout_seconds"] == 120.0


@pytest.mark.parametrize("value", ["1", '"true"', "[]", "{}"])
def test_structured_json_requires_boolean(tmp_path: Path, value: str) -> None:
    path = tmp_path / "workflow.toml"
    path.write_text(f'[workflow]\nprofile="fixture"\nstructured_json={value}\n', encoding="utf-8")
    with pytest.raises(ContractError):
        load_workflow_config(path)
