"""Public workflow uses versioned output validation and the actual maintenance policy."""

import asyncio
import json
from pathlib import Path
from typing import Any
from uuid import UUID, uuid5

import httpx
import pytest

from insrc.adapters.http import JsonHttp, RetryPolicy
from insrc.domain.codec import ContractError, to_data
from insrc.knowledge.contracts import PublicationState
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import artifact_body
from insrc.learning.fakes import FIXTURE_SOP
from insrc.learning.mutation import SemanticMaintenanceGate, TextGatePolicy
from insrc.learning.store import LearningStore
from insrc.workflow.application import WorkflowResumeError, run_workflow
from insrc.workflow.config import load_workflow_config
from insrc.workflow.fixtures import QUESTION, FixtureActor
from tests.test_knowledge_workflow import request
from tests.test_semantic_maintenance import seed


@pytest.mark.parametrize("gate", [TextGatePolicy(), SemanticMaintenanceGate()])
def test_config_profiles_are_explicit_and_legacy_manifest_has_no_new_keys(
    tmp_path: Path,
    gate: TextGatePolicy,
) -> None:
    path = tmp_path / "workflow.toml"
    legacy = '[workflow]\nprofile="fixture"\n'
    path.write_text(legacy, encoding="utf-8")
    original = load_workflow_config(path).manifest()
    assert "knowledge_output_profile" not in original
    assert "maintenance_prompt_profile" not in original
    path.write_text(
        legacy + 'knowledge_output_profile="compatible/v2"\n'
        'maintenance_prompt_profile="policy-aware/v2"\n'
        + (
            '[gate]\nmode="semantic-maintenance/v1"\n'
            if isinstance(gate, SemanticMaintenanceGate)
            else ""
        ),
        encoding="utf-8",
    )
    updated = load_workflow_config(path)
    assert updated.knowledge_output_profile == "compatible/v2"
    assert updated.maintenance_prompt_profile == "policy-aware/v2"
    assert updated.gate == gate
    assert updated.manifest() != original


@pytest.mark.parametrize("field", ["knowledge_output_profile", "maintenance_prompt_profile"])
def test_unknown_profile_is_rejected(tmp_path: Path, field: str) -> None:
    path = tmp_path / "workflow.toml"
    path.write_text(f'[workflow]\nprofile="fixture"\n{field}="unknown"\n', encoding="utf-8")
    with pytest.raises(ContractError):
        load_workflow_config(path)


def test_fixture_can_use_policy_aware_maintenance_and_resume(tmp_path: Path) -> None:
    config = tmp_path / "fixture.toml"
    config.write_text(
        '[workflow]\nprofile="fixture"\nmaintenance_prompt_profile="policy-aware/v2"\n'
        '[gate]\nmode="semantic-maintenance/v1"\n',
        encoding="utf-8",
    )
    path = request(tmp_path, "maintain")

    async def run() -> None:
        first = await run_workflow(tmp_path / "store", config, path)
        assert first["status"] == "completed"
        again = await run_workflow(tmp_path / "store", config, path, resume=True)
        assert again["result"] == first["result"]
        assert not any(again["calls_this_process"].values())

    asyncio.run(run())


def test_mock_http_outputs_flow_through_normalization_publication_and_semantic_merge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("C1_MODEL_ENV", "offline-fixture-value")
    (tmp_path / "actor.toml").write_text(
        '[model]\nbase_url="https://offline.example/v1"\nmodel="actor"\n'
        'api_key_env="C1_MODEL_ENV"\n[run]\nallowed_tools=["sum"]\n',  # pragma: allowlist secret - env name
        encoding="utf-8",
    )
    config = tmp_path / "workflow.toml"
    config.write_text(
        '[workflow]\nprofile="openai"\nactor_config="actor.toml"\n'
        'knowledge_output_profile="compatible/v2"\nmaintenance_prompt_profile="policy-aware/v2"\n'
        'feedback_profile="rollout/v1"\nstructured_json=true\n'
        '[generation]\nbase_url="https://offline.example/v1"\nmodel="knowledge"\n'
        'api_key_env="C1_MODEL_ENV"\n[embedding]\nbase_url="https://offline.example/v1"\n'  # pragma: allowlist secret - env name
        'model="embedding"\nmodel_version="fixture/v1"\ndimensions=2\napi_key_env="C1_MODEL_ENV"\n'  # pragma: allowlist secret - env name
        '[reading]\nmode="none"\n[maintenance]\nreduce=false\nrefine=false\nmin_similarity=-1.0\n'
        '[gate]\nmode="semantic-maintenance/v1"\n',
        encoding="utf-8",
    )
    actor = FixtureActor()
    requests: list[dict[str, Any]] = []
    sop = FIXTURE_SOP.replace("# Failure cases", "# Failure Cases")

    def reply(wire: httpx.Request) -> httpx.Response:
        body = json.loads(wire.content)
        requests.append(body)
        if body["model"] == "actor":
            return actor.reply(wire)
        if body["model"] == "embedding":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": i, "embedding": [1.0, 0.0]} for i in range(len(body["input"]))
                    ]
                },
            )
        user = body["messages"][1]["content"]
        data = json.loads(user[0]["text"] if isinstance(user, list) else user)
        prompt = body["messages"][0]["content"]
        if "phase" in data:
            assert data["maintenance_policy"] == {
                "profile": "policy-aware/v2",
                "gate": to_data(SemanticMaintenanceGate()),
            }
            assert "reordering of complete source lines only" not in prompt
            text = json.dumps(
                {
                    "action": "merge",
                    "parent_ids": [x["revision_id"] for x in data["items"]],
                    "text": "When evidence is unclear, zoom and verify observations before answering.",
                    "reason": "Integrate compatible evidence checks.",
                }
            )
        elif prompt.startswith("Summarize"):
            text = "The observed rollout inspected the operands and checked the result."
        elif prompt.startswith("Derive"):
            assert '"operation"' in prompt
            text = '{"operations":[{"op":"add","text":"Verify observations before answering."}]}'
        else:
            text = sop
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
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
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
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        original(
            self,
            base_url,
            api_key_env=api_key_env,
            allow_loopback_http=allow_loopback_http,
            transport=httpx.MockTransport(reply),
            **({"retry_policy": retry_policy} if retry_policy is not None else {}),
        )

    monkeypatch.setattr(JsonHttp, "__init__", install)
    root = tmp_path / "store"
    with KnowledgeStore(root / "knowledge") as knowledge:
        old, _ = seed(knowledge)

    async def run() -> None:
        inferred = await run_workflow(
            root,
            config,
            request(tmp_path, "infer", question=QUESTION, external_task_id="c1/sample"),
        )
        accumulation_request = request(
            tmp_path, "accumulate", run_ids=[inferred["result"]["run_id"]], final_batch=True
        )
        accumulated = await run_workflow(root, config, accumulation_request)
        assert accumulated["status"] == "completed", accumulated
        skill_result = accumulated["result"]["body"]["skill_result_id"]
        published = await run_workflow(
            root,
            config,
            request(
                tmp_path,
                "publish-skill",
                result_id=skill_result,
                decision_ref="offline-c1-test",
                reason="Test versioned publication.",
            ),
        )
        assert published["status"] == "completed"
        candidates = [
            rid
            for item in accumulated["result"]["body"]["samples"]
            for rid in item["candidate_ids"]
        ]
        assert candidates
        maintained = await run_workflow(
            root, config, request(tmp_path, "maintain", candidate_ids=candidates)
        )
        assert maintained["status"] == "completed", maintained
        with (
            KnowledgeStore(root / "knowledge") as knowledge,
            LearningStore(root / "learning", knowledge.store_id) as learning,
        ):
            assert knowledge.current(old.revision_id).state is PublicationState.SUPERSEDED
            binding = learning.binding()
            assert binding is not None
            assert "# Failure Cases" in learning.text(binding.revision_id)
            accumulation_id = uuid5(
                UUID(json.loads(accumulation_request.read_text())["operation_id"]), "accumulation"
            )
            frozen = learning.binding(uuid5(accumulation_id, "input"))
            assert frozen is not None and artifact_body(frozen)["output_profile"] == "compatible/v2"
        count = len(requests)
        monkeypatch.delenv("C1_MODEL_ENV")
        repeated = await run_workflow(root, config, accumulation_request, resume=True)
        assert repeated["result"] == accumulated["result"] and len(requests) == count
        config.write_text(
            config.read_text().replace('knowledge_output_profile="compatible/v2"\n', ""),
            encoding="utf-8",
        )
        with pytest.raises(WorkflowResumeError, match="changed"):
            await run_workflow(root, config, accumulation_request, resume=True)

    asyncio.run(run())
