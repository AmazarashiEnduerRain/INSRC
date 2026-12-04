"""Knowledge-loop composition: attribution, pixels, immutable resume, and batch boundaries."""

import asyncio
import json
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4, uuid5

import httpx
import pytest
from PIL import Image

from insrc.adapters.http import JsonHttp, RetryPolicy
from insrc.adapters.openai_compatible import ModelConfig
from insrc.domain.codec import ContractError
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import artifact_body
from insrc.learning.feedback_prompts import FEEDBACK_PROMPT_ADDITIONS, FEEDBACK_PROMPT_VERSION
from insrc.learning.generation import (
    ACCUMULATION_PROMPTS,
    MAINTENANCE_PROMPTS,
    PROMPTS,
    OpenAITextGateway,
    operation_prompt,
)
from insrc.learning.reading_protocol import READING_PROMPTS
from insrc.learning.store import LearningStore
from insrc.workflow.application import WorkflowResumeError, run_workflow
from insrc.workflow.config import load_request, load_workflow_config
from insrc.workflow.fixtures import QUESTION, FixtureActor, WorkflowFixtureGateway


def request(path: Path, action: str, **fields: Any) -> Path:
    target = path / f"{uuid4()}.json"
    target.write_text(
        json.dumps(
            {
                "schema_version": "insrc.workflow-request/v1",
                "operation_id": str(uuid4()),
                "action": action,
                **fields,
            }
        ),
        encoding="utf-8",
    )
    return target


def test_fixture_assessment_to_learning_and_batch_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "workflow.toml"
    config.write_text(
        '[workflow]\nprofile="fixture"\nfeedback_profile="rollout/v1"\n'
        "[accumulation.skill_policy]\nfinal_batch=true\n",
        encoding="utf-8",
    )
    root = tmp_path / "store"
    captured: list[tuple[str, Any]] = []
    original = WorkflowFixtureGateway.generate

    async def observe(self: WorkflowFixtureGateway, operation: str, inputs_json: str) -> Any:
        captured.append((operation, json.loads(inputs_json)))
        return await original(self, operation, inputs_json)

    monkeypatch.setattr(WorkflowFixtureGateway, "generate", observe)

    async def run() -> None:
        inferred = await run_workflow(
            root,
            config,
            request(tmp_path, "infer", question=QUESTION, external_task_id="train/sample"),
        )
        run_id = inferred["result"]["run_id"]
        reference = {
            "external_task_id": "train/sample",
            "role": "training_reference",
            "text": "41",
            "source_ref": "synthetic/train/reference",
        }
        assessment_request = request(
            tmp_path, "assess-training", run_ids=[run_id], references=[reference], partition="train"
        )
        assessment = await run_workflow(root, config, assessment_request)
        assert assessment["result"]["body"]["records"][0]["assessment"] == "incorrect"
        assert assessment["calls_this_process"]["judge"] == 1
        replay = await run_workflow(root, config, assessment_request, resume=True)
        assert replay["result"] == assessment["result"]
        assert not any(replay["calls_this_process"].values())
        feedback_ids = assessment["result"]["body"]["feedback_ids"]
        accumulated = await run_workflow(
            root,
            config,
            request(
                tmp_path,
                "accumulate",
                run_ids=[run_id],
                rollout_feedback_ids=feedback_ids,
                final_batch=False,
            ),
        )
        assert accumulated["status"] == "completed"
        with (
            KnowledgeStore(root / "knowledge") as knowledge,
            LearningStore(root / "learning", knowledge.store_id) as learning,
        ):
            result = learning.artifact(accumulated["result"]["body"]["skill_result_id"])
            assert artifact_body(result)["refine_triggered"] is False
        for operation in ("summary", "critique", "extract"):
            inputs = next(data for name, data in captured if name == operation)
            encoded = json.dumps(inputs)
            assert '"assessment": "incorrect"' in encoded
            assert run_id in encoded and "synthetic/train/reference" in encoded
        final = await run_workflow(
            root,
            config,
            request(
                tmp_path,
                "accumulate",
                run_ids=[run_id],
                rollout_feedback_ids=feedback_ids,
                final_batch=True,
            ),
        )
        with (
            KnowledgeStore(root / "knowledge") as knowledge,
            LearningStore(root / "learning", knowledge.store_id) as learning,
        ):
            assert (
                artifact_body(learning.artifact(final["result"]["body"]["skill_result_id"]))[
                    "refine_triggered"
                ]
                is True
            )
        config.write_text(
            config.read_text().replace('feedback_profile="rollout/v1"', ""), encoding="utf-8"
        )
        with pytest.raises(WorkflowResumeError, match="changed"):
            await run_workflow(root, config, assessment_request, resume=True)

    asyncio.run(run())


@pytest.mark.parametrize(
    "fields",
    [
        {"action": "infer", "question": QUESTION, "external_task_id": "x", "references": []},
        {
            "action": "assess-training",
            "run_ids": [str(uuid4())],
            "references": [],
            "partition": "test",
        },
        {
            "action": "assess-training",
            "run_ids": [str(uuid4())],
            "references": [],
            "partition": "train",
        },
        {"action": "accumulate", "run_ids": [str(uuid4())], "final_batch": 1},
        {"action": "accumulate", "run_ids": [str(uuid4())], "rollout_feedback_ids": ["not-a-hash"]},
    ],
)
def test_feedback_and_batch_request_boundaries(tmp_path: Path, fields: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        load_request(request(tmp_path, **fields))


def test_profile_defaults_and_prompt_audit_identity(tmp_path: Path) -> None:
    path = tmp_path / "workflow.toml"
    path.write_text('[workflow]\nprofile="fixture"\n', encoding="utf-8")
    manifest = load_workflow_config(path).manifest()
    assert "feedback_profile" not in manifest and "training_judge" not in manifest
    normalized = load_request(request(tmp_path, "accumulate", run_ids=[str(uuid4())]))
    assert "rollout_feedback_ids" not in normalized and "final_batch" not in normalized
    model = ModelConfig(base_url="https://offline.example/v1", model="knowledge")
    legacy = OpenAITextGateway(model)
    updated = OpenAITextGateway(model, feedback_profile="rollout/v1")
    assert legacy.identity != updated.identity and updated.legacy_identity is None
    assert legacy.prompt_text("summary") == ACCUMULATION_PROMPTS["summary"]
    assert updated.prompt_text("summary").endswith(FEEDBACK_PROMPT_ADDITIONS["summary"])
    assert updated.prompt_version("summary") == FEEDBACK_PROMPT_VERSION


@pytest.mark.parametrize(
    "judge_unavailable,crash_boundary",
    [
        (False, None),
        (True, None),
        (False, "pending"),
        (False, "result"),
    ],
)
def test_openai_reading_pixels_and_training_judge_are_separate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    judge_unavailable: bool,
    crash_boundary: str | None,
) -> None:
    monkeypatch.setenv("LOOP_TEST_KEY", "offline-test-value")
    (tmp_path / "actor.toml").write_text(
        '[model]\nbase_url="https://offline.example/v1"\nmodel="actor"\n'
        'api_key_env="LOOP_TEST_KEY"\n[run]\nallowed_tools=["sum"]\n',  # pragma: allowlist secret - env name
        encoding="utf-8",
    )
    (tmp_path / "judge.toml").write_text(
        '[primary]\nkind="openai-compatible"\n[primary.model]\n'
        'base_url="https://offline.example/v1"\nmodel="judge"\napi_key_env="LOOP_TEST_KEY"\n',  # pragma: allowlist secret - env name
        encoding="utf-8",
    )
    config = tmp_path / "workflow.toml"
    config.write_text(
        '[workflow]\nprofile="openai"\nactor_config="actor.toml"\n'
        'feedback_profile="rollout/v1"\ntraining_judge_config="judge.toml"\nstructured_json=true\n'
        '[generation]\nbase_url="https://offline.example/v1"\nmodel="knowledge"\n'
        'api_key_env="LOOP_TEST_KEY"\n[embedding]\nbase_url="https://offline.example/v1"\n'  # pragma: allowlist secret - env name
        'model="embedding"\nmodel_version="test-v1"\ndimensions=4\napi_key_env="LOOP_TEST_KEY"\n'  # pragma: allowlist secret - env name
        '[reading]\nprofile="multimodal/v2"\ndecompose=true\nrewrite=true\nmin_similarity=-1.0\n'
        "[maintenance]\nmin_similarity=-1.0\n",
        encoding="utf-8",
    )
    with Image.new("RGB", (40, 20), "white") as image:
        image.save(tmp_path / "input.png")
    seen: list[tuple[str, dict[str, Any]]] = []
    actor, knowledge = FixtureActor(), WorkflowFixtureGateway()

    async def reply(http_request: httpx.Request) -> httpx.Response:
        body = json.loads(http_request.content)
        role = body["model"]
        if role == "actor":
            seen.append((role, body))
            return actor.reply(http_request)
        if role == "embedding":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": i, "embedding": [1.0, 2.0, 3.0, 4.0]}
                        for i in range(len(body["input"]))
                    ]
                },
            )
        if role == "judge":
            seen.append((role, body))
            if judge_unavailable:
                return httpx.Response(503, json={"error": "offline unavailable"})
            text = '{"score":0,"explanation":"Offline attributed mismatch."}'
        else:
            system = body["messages"][0]["content"]
            matches = [
                name
                for name, prompt in {
                    **{
                        name: operation_prompt(name)
                        for name in (*PROMPTS, *ACCUMULATION_PROMPTS, *MAINTENANCE_PROMPTS)
                    },
                    **READING_PROMPTS,
                }.items()
                if system.startswith(prompt)
            ]
            assert len(matches) == 1
            operation = matches[0]
            seen.append((operation, body))
            user = body["messages"][1]["content"]
            inputs = user[0]["text"] if isinstance(user, list) else user
            if operation == "caption":
                text = "Plain white synthetic image."
            else:
                text = (await knowledge.generate(operation, inputs)).text
            if operation in {"decompose", "rewrite"}:
                assert body["response_format"] == {"type": "json_object"}
                assert any(part["type"] == "image_url" for part in user)
                text = "```json\n" + text + "\n```"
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

    async def run() -> None:
        first = await run_workflow(
            root,
            config,
            request(
                tmp_path,
                "infer",
                question=QUESTION,
                external_task_id="train/image",
                images=["input.png"],
            ),
        )
        run_id = first["result"]["run_id"]
        assessment_request = request(
            tmp_path,
            "assess-training",
            run_ids=[run_id],
            partition="train",
            references=[
                {
                    "external_task_id": "train/image",
                    "role": "training_reference",
                    "text": "PRIVATE_TRAIN_REFERENCE",
                    "source_ref": "synthetic/train/reference",
                }
            ],
        )
        if crash_boundary:
            original_bind = LearningStore.bind

            def interrupted(self: LearningStore, key: UUID, artifact_id: str) -> Any:
                kind = self.artifact(artifact_id).kind
                if crash_boundary == "pending" and kind == "training-assessment-pending":
                    original_bind(self, key, artifact_id)
                    raise RuntimeError("simulated crash after pending")
                if crash_boundary == "result" and kind == "workflow-result":
                    raise RuntimeError("simulated crash before workflow receipt")
                return original_bind(self, key, artifact_id)

            monkeypatch.setattr(LearningStore, "bind", interrupted)
            with pytest.raises(RuntimeError, match="simulated crash"):
                await run_workflow(root, config, assessment_request)
            monkeypatch.setattr(LearningStore, "bind", original_bind)
            monkeypatch.delenv("LOOP_TEST_KEY")
            assessed = await run_workflow(root, config, assessment_request, resume=True)
            assert not any(assessed["calls_this_process"].values())
            monkeypatch.setenv("LOOP_TEST_KEY", "offline-test-value")
        else:
            assessed = await run_workflow(root, config, assessment_request)
            assert assessed["calls_this_process"]["judge"] == 1
        assert not assessed["calls_this_process"]["actor"]
        assert assessed["status"] == (
            "partial" if judge_unavailable or crash_boundary == "pending" else "completed"
        )
        monkeypatch.delenv("LOOP_TEST_KEY")
        repeated = await run_workflow(root, config, assessment_request, resume=True)
        assert repeated["result"] == assessed["result"]
        assert not any(repeated["calls_this_process"].values())
        monkeypatch.setenv("LOOP_TEST_KEY", "offline-test-value")
        accumulated = await run_workflow(
            root,
            config,
            request(
                tmp_path,
                "accumulate",
                run_ids=[run_id],
                rollout_feedback_ids=assessed["result"]["body"]["feedback_ids"],
            ),
        )
        assert accumulated["status"] == "completed"
        candidates = [
            rid
            for sample in accumulated["result"]["body"]["samples"]
            for rid in sample["candidate_ids"]
        ]
        maintained = await run_workflow(
            root, config, request(tmp_path, "maintain", candidate_ids=candidates)
        )
        assert maintained["status"] == "completed"
        second_request = request(
            tmp_path,
            "infer",
            question=QUESTION,
            external_task_id="test/image",
            images=["input.png"],
        )
        second = await run_workflow(root, config, second_request)
        assert second["status"] == "completed"
        decisions = second["result"]["reading"]["decisions"]
        assert any(
            item["stage"] == "rewrite" and item["status"] == "succeeded" for item in decisions
        )
        with (
            KnowledgeStore(root / "knowledge") as knowledge_store,
            LearningStore(root / "learning", knowledge_store.store_id) as learning,
        ):
            reading_id = uuid5(UUID(second["result"]["run_id"]), "reading")
            attempt = learning.attempt(uuid5(reading_id, "decompose"))
            assert attempt is not None
            audit = artifact_body(learning.artifact(attempt.request_artifact_id))
            assert audit["prompt_version"] == "multimodal-reading/v2"
        count = len(seen)
        resumed = await run_workflow(root, config, second_request, resume=True)
        assert len(seen) == count and not any(resumed["calls_this_process"].values())

    asyncio.run(run())
    assert {"decompose", "rewrite", "summary", "critique", "extract"} <= {x[0] for x in seen}
    assert sum(name == "judge" for name, _ in seen) == (0 if crash_boundary == "pending" else 1)
    for name, body in seen:
        if name in {"actor", "decompose", "rewrite", "adapt"}:
            assert "PRIVATE_TRAIN_REFERENCE" not in json.dumps(body)
        if name in {"summary", "critique", "extract"}:
            assert FEEDBACK_PROMPT_ADDITIONS[name] in body["messages"][0]["content"]
            user = body["messages"][1]["content"]
            inputs = json.loads(user[0]["text"] if isinstance(user, list) else user)
            assessment = (
                "unknown" if judge_unavailable or crash_boundary == "pending" else "incorrect"
            )
            assert f'"assessment": "{assessment}"' in json.dumps(inputs)
