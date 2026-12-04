"""Actor interaction profiles bind workflow identity without changing legacy manifests."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest

from insrc.adapters.http import JsonHttp
from insrc.adapters.interaction import LEGACY, TIR_PROFILE
from insrc.domain.codec import ContractError, json_bytes, to_data
from insrc.learning.store import LearningStore
from insrc.workflow.application import run_workflow
from insrc.workflow.config import load_workflow_config


def inputs(tmp_path: Path, profile: str) -> tuple[Path, Path, Path]:
    actor = tmp_path / "actor.toml"
    actor.write_text(
        '[model]\nbase_url="http://127.0.0.1:1/v1"\nmodel="offline-actor"\n'
        'allow_loopback_http=true\napi_key_env="OFFLINE_PROFILE_KEY"\n'  # pragma: allowlist secret
        '[run]\nallowed_tools=["code_interpreter"]\nmax_tool_calls=1\n'
        '[tools]\nbase_url="http://127.0.0.1:1"\nallow_loopback_http=true\n'
        'deployment_id="offline-fixture"\nsandbox_attested=true\n'
        f'[interaction]\nprofile="{profile}"\n',
        encoding="utf-8",
    )
    config = tmp_path / "workflow.toml"
    config.write_text(
        '[workflow]\nprofile="openai"\nactor_config="actor.toml"\n'
        '[generation]\nbase_url="http://127.0.0.1:1/v1"\nmodel="offline-generation"\n'
        'allow_loopback_http=true\napi_key_env="OFFLINE_PROFILE_KEY"\n'  # pragma: allowlist secret
        '[embedding]\nbase_url="http://127.0.0.1:1/v1"\nmodel="offline-embedding"\n'
        'model_version="offline/v1"\ndimensions=4\nallow_loopback_http=true\n'
        'api_key_env="OFFLINE_PROFILE_KEY"\n',  # pragma: allowlist secret
        encoding="utf-8",
    )
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "schema_version": "insrc.workflow-request/v1",
                "operation_id": str(uuid4()),
                "action": "infer",
                "question": "How many objects?",
                "external_task_id": "profile-fixture",
            }
        ),
        encoding="utf-8",
    )
    return actor, config, request


def test_legacy_actor_manifest_bytes_keep_the_pre_profile_recipe(tmp_path: Path) -> None:
    actor_path, config_path, _ = inputs(tmp_path, LEGACY)
    config = load_workflow_config(config_path)
    assert config.actor is not None
    expected: dict[str, Any] = {
        "model": to_data(config.actor.model),
        "run": to_data(config.actor.run),
        "tools": to_data(config.actor.tools) if config.actor.tools else None,
    }
    assert json_bytes(config.manifest()["actor"]) == json_bytes(expected)
    original = json_bytes(config.manifest())
    actor_path.write_text(
        actor_path.read_text(encoding="utf-8").split("[interaction]")[0], encoding="utf-8"
    )
    assert json_bytes(load_workflow_config(config_path).manifest()) == original
    newer = replace(config, actor=replace(config.actor, interaction_profile=TIR_PROFILE))
    expected["interaction_profile"] = TIR_PROFILE
    assert json_bytes(newer.manifest()["actor"]) == json_bytes(expected)
    assert json_bytes(newer.manifest()) != original


@pytest.mark.parametrize("first,changed", [(LEGACY, TIR_PROFILE), (TIR_PROFILE, LEGACY)])
def test_completed_inference_rejects_changed_interaction_profile_before_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: str, changed: str
) -> None:
    monkeypatch.setenv("OFFLINE_PROFILE_KEY", "offline-fixture-value")
    monkeypatch.setenv("INSRC_TOOLS_API_KEY", "offline-fixture-value")
    actor_path, config_path, request_path = inputs(tmp_path, first)
    observed: list[dict[str, Any]] = []

    def reply(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["model"] == "offline-actor", "Unexpected non-actor call"
        observed.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "<answer>3</answer>"},
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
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
    root = tmp_path / "store"
    completed = asyncio.run(run_workflow(root, config_path, request_path))
    assert completed["status"] == "completed" and len(observed) == 1
    unchanged = asyncio.run(run_workflow(root, config_path, request_path, resume=True))
    assert unchanged["result"] == completed["result"] and unchanged["external_calls"] == 0
    with LearningStore(root / "learning") as learning:
        before = learning.statistics()
    actor_path.write_text(
        actor_path.read_text(encoding="utf-8").replace(
            f'profile="{first}"', f'profile="{changed}"'
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="Workflow resume inputs changed"):
        asyncio.run(run_workflow(root, config_path, request_path, resume=True))
    assert len(observed) == 1
    with LearningStore(root / "learning") as learning:
        assert learning.statistics() == before
