"""Durable experiment dependencies use real workflow composition and frozen shards."""

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from insrc.adapters.http import JsonHttp, RetryPolicy
from insrc.domain.codec import ContractError
from insrc.durable.storage_support import StoreError
from insrc.experiments.application import run_experiment
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import artifact_body
from insrc.learning.generation import ACCUMULATION_PROMPTS, PROMPTS, TextReply, operation_prompt
from insrc.learning.reading_protocol import READING_PROMPTS
from insrc.learning.store import LearningStore
from insrc.workflow.application import WorkflowSession
from insrc.workflow.fixtures import FixtureActor, WorkflowFixtureGateway
from insrc.workflow.observations import ObservedActor
from tests.experiment_helpers import fixture_config, prepared_shard


def test_dry_run_is_offline_and_does_not_create_experiment_store(tmp_path: Path) -> None:
    config = fixture_config(tmp_path)
    shard = prepared_shard(tmp_path, "train", ("train/0",))
    root = tmp_path / "experiment"
    result = asyncio.run(run_experiment(root, config, (shard,), dry_run=True))
    assert result["status"] in {"validated", "dry_run"}
    assert not root.exists()


def test_explicit_no_publication_and_exports_are_immutable(tmp_path: Path) -> None:
    config = fixture_config(tmp_path)
    shard = prepared_shard(tmp_path, "train", ("train/0",))
    root, output = tmp_path / "experiment", tmp_path / "reports"
    first = asyncio.run(
        run_experiment(root, config, (shard,), publication_policy="no-publish", output=output)
    )
    assert first["status"] == "ready"
    with (
        KnowledgeStore(root / "knowledge") as knowledge,
        LearningStore(root / "learning", knowledge.store_id) as learning,
    ):
        assert learning.binding() is None
        decision = learning.artifacts("experiment-no-publication")
        assert len(decision) == 1
        assert artifact_body(decision[0])["policy"] == "no-publish"
    files = {path.name: path.read_bytes() for path in output.glob("*.json")}
    assert set(files) == {first["report_id"] + ".json"}
    repeated = asyncio.run(
        run_experiment(
            root, config, (shard,), publication_policy="no-publish", output=output, resume=True
        )
    )
    assert repeated["report_id"] == first["report_id"]
    assert not any(repeated["calls_this_process"].values())
    assert {path.name: path.read_bytes() for path in output.glob("*.json")} == files


def test_configuration_drift_is_rejected_before_any_new_work(tmp_path: Path) -> None:
    config = fixture_config(tmp_path)
    shard = prepared_shard(tmp_path, "train", ("train/0",))
    root = tmp_path / "experiment"
    first = asyncio.run(run_experiment(root, config, (shard,)))
    assert first["status"] == "ready"
    config.write_text(config.read_text().replace("reduce=false", "reduce=true"), encoding="utf-8")
    with pytest.raises(ContractError, match="manifest changed"):
        asyncio.run(run_experiment(root, config, (shard,), resume=True))
    with (
        KnowledgeStore(root / "knowledge") as knowledge,
        LearningStore(root / "learning", knowledge.store_id) as learning,
    ):
        assert len(learning.artifacts("experiment-manifest")) == 1
        assert len(learning.artifacts("experiment-report")) == 1


def test_evaluation_reports_failed_rollouts_without_inventing_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = fixture_config(tmp_path)
    train = prepared_shard(tmp_path, "train", ("train/0",))
    evaluation = prepared_shard(tmp_path, "evaluation", ("test/0", "test/1"), role="evaluation")
    root = tmp_path / "experiment"
    assert asyncio.run(run_experiment(root, config, (train, evaluation)))["status"] == "ready"
    calls = 0

    def unavailable(self: FixtureActor, request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, json={"error": "synthetic unavailable"})

    monkeypatch.setattr(FixtureActor, "reply", unavailable)
    result = asyncio.run(
        run_experiment(root, config, (train, evaluation), phase="evaluate", resume=True)
    )
    assert result["status"] == "completed"
    assert result["failed_rollouts"] == 2
    assert result["scoring"] == "not-performed-C2"
    assert not {"accuracy", "score", "correct"}.intersection(result)
    assert calls == 2
    repeated = asyncio.run(
        run_experiment(root, config, (train, evaluation), phase="evaluate", resume=True)
    )
    assert repeated["failed_rollouts"] == 2 and repeated["report_id"] == result["report_id"]
    assert calls == 2


def test_cancelled_experiment_drains_work_and_releases_all_owners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = fixture_config(tmp_path)
    shard = prepared_shard(tmp_path, "train", ("train/0", "train/1"))
    root = tmp_path / "experiment"

    async def run() -> None:
        entered, drained = asyncio.Event(), asyncio.Event()

        async def hold(self: ObservedActor, *args: Any) -> Any:
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                drained.set()

        monkeypatch.setattr(ObservedActor, "complete", hold)
        task = asyncio.create_task(run_experiment(root, config, (shard,), workers=2))
        await asyncio.wait_for(entered.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        assert drained.is_set()

    asyncio.run(run())
    with (
        KnowledgeStore(root / "knowledge") as knowledge,
        LearningStore(root / "learning", knowledge.store_id) as learning,
    ):
        assert not learning.artifacts("experiment-ready")
        assert not learning.artifacts("experiment-batch")
    with pytest.raises((ContractError, StoreError)):
        asyncio.run(
            run_experiment(
                root,
                config,
                (shard,),
                workers=2,
                phase="resample",
                resume=True,
                batch_index=0,
                from_attempt=0,
                reason="Unknown sends cannot authorize resampling.",
            )
        )


@pytest.mark.parametrize(
    "stage", ("infer", "assess-training", "accumulate", "maintain", "publish-skill")
)
def test_each_committed_stage_resumes_after_missing_orchestration_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    config = fixture_config(tmp_path)
    shard = prepared_shard(tmp_path, "train", ("train/0",))
    root = tmp_path / "experiment"
    original = WorkflowSession.run_request
    crashed_operation: str | None = None
    observed: list[dict[str, Any]] = []

    async def interrupt(
        self: WorkflowSession,
        request: dict[str, Any],
        *,
        image_root: Path,
        resume: bool = False,
        recover: bool = False,
        expected_image_sha256: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        nonlocal crashed_operation
        output = await original(
            self,
            request,
            image_root=image_root,
            resume=resume,
            recover=recover,
            expected_image_sha256=expected_image_sha256,
        )
        observed.append(output)
        if request["action"] == stage and crashed_operation is None:
            crashed_operation = request["operation_id"]
            raise RuntimeError("synthetic crash after committed workflow stage")
        return output

    monkeypatch.setattr(WorkflowSession, "run_request", interrupt)
    with pytest.raises(RuntimeError, match="synthetic crash"):
        asyncio.run(run_experiment(root, config, (shard,)))
    assert crashed_operation is not None
    observed.clear()
    result = asyncio.run(run_experiment(root, config, (shard,), resume=True))
    assert result["status"] == "ready", result
    replay = [item for item in observed if item["operation_id"] == crashed_operation]
    assert len(replay) == 1
    assert replay[0]["resumed"] is True
    assert not any(replay[0]["calls_this_process"].values())
    observed.clear()
    again = asyncio.run(run_experiment(root, config, (shard,), resume=True))
    assert again["status"] == "ready"
    assert not any(any(item["calls_this_process"].values()) for item in observed)


def test_publication_failure_blocks_next_batch_and_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = fixture_config(tmp_path)
    train = prepared_shard(tmp_path, "train", ("train/0", "train/1"))
    evaluation = prepared_shard(tmp_path, "evaluation", ("test/0",), role="evaluation")
    root = tmp_path / "experiment"
    original = WorkflowSession.run_request
    requests: list[dict[str, Any]] = []

    async def fail_publication(
        self: WorkflowSession,
        request: dict[str, Any],
        *,
        image_root: Path,
        resume: bool = False,
        recover: bool = False,
        expected_image_sha256: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        requests.append(request)
        if request["action"] == "publish-skill":
            raise StoreError("synthetic_publication_failure")
        return await original(
            self,
            request,
            image_root=image_root,
            resume=resume,
            recover=recover,
            expected_image_sha256=expected_image_sha256,
        )

    monkeypatch.setattr(WorkflowSession, "run_request", fail_publication)
    blocked = asyncio.run(run_experiment(root, config, (train, evaluation), batch_size=1))
    assert blocked["status"] == "blocked", blocked
    assert [item["external_task_id"] for item in requests if item["action"] == "infer"] == [
        "train/0"
    ]
    count = len(requests)
    evaluated = asyncio.run(
        run_experiment(
            root, config, (train, evaluation), phase="evaluate", resume=True, batch_size=1
        )
    )
    assert evaluated["status"] == "blocked"
    assert len(requests) == count


def test_batches_cross_shard_boundaries_and_only_last_batch_is_final(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = fixture_config(tmp_path)
    one = prepared_shard(tmp_path, "one", ("train/0", "train/1"))
    two = prepared_shard(tmp_path, "two", ("train/2", "train/3", "train/4"))
    evaluation = prepared_shard(tmp_path, "evaluation", ("test/0",), role="evaluation")
    original = WorkflowSession.run_request
    requests: list[dict[str, Any]] = []

    async def observe(
        self: WorkflowSession,
        request: dict[str, Any],
        *,
        image_root: Path,
        resume: bool = False,
        recover: bool = False,
        expected_image_sha256: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        requests.append(request)
        return await original(
            self,
            request,
            image_root=image_root,
            resume=resume,
            recover=recover,
            expected_image_sha256=expected_image_sha256,
        )

    monkeypatch.setattr(WorkflowSession, "run_request", observe)
    root = tmp_path / "experiment"
    result = asyncio.run(
        run_experiment(root, config, (one, two, evaluation), batch_size=3, workers=2)
    )
    assert result["status"] == "ready", result
    accumulated = [item for item in requests if item["action"] == "accumulate"]
    assert [len(item["run_ids"]) for item in accumulated] == [3, 2]
    assert [item["final_batch"] for item in accumulated] == [False, True]
    assert all(item["rollout_feedback_ids"] for item in accumulated)
    inferred = {item["external_task_id"] for item in requests if item["action"] == "infer"}
    assert inferred == {f"train/{index}" for index in range(5)}
    requests.clear()
    result = asyncio.run(
        run_experiment(
            root,
            config,
            (one, two, evaluation),
            phase="evaluate",
            resume=True,
            batch_size=3,
            workers=2,
        )
    )
    assert result["status"] == "completed", result
    assert [item["external_task_id"] for item in requests if item["action"] == "infer"] == [
        "test/0"
    ]
    assert not any(
        item["action"] in {"assess-training", "accumulate", "maintain", "publish-skill"}
        for item in requests
    )


def test_resampling_is_explicit_and_preserves_failed_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = fixture_config(tmp_path)
    shard = prepared_shard(tmp_path, "train", ("train/0",))
    root = tmp_path / "experiment"
    original_reply = FixtureActor.reply
    original_run = WorkflowSession.run_request
    requests: list[dict[str, Any]] = []

    async def observe(
        self: WorkflowSession,
        request: dict[str, Any],
        *,
        image_root: Path,
        resume: bool = False,
        recover: bool = False,
        expected_image_sha256: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        requests.append(request)
        return await original_run(
            self,
            request,
            image_root=image_root,
            resume=resume,
            recover=recover,
            expected_image_sha256=expected_image_sha256,
        )

    def unavailable(self: FixtureActor, request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "synthetic unavailable"})

    monkeypatch.setattr(WorkflowSession, "run_request", observe)
    monkeypatch.setattr(FixtureActor, "reply", unavailable)
    first = asyncio.run(run_experiment(root, config, (shard,)))
    assert first["status"] == "blocked", first
    assert first["shard_coverage"][0]["selected_attempt_statuses"] == {
        "completed": 0,
        "failed": 1,
        "unresolved": 0,
    }
    assert first["shard_coverage"][0]["prior_attempt_terminal_rollouts"] == 0
    old = {item["operation_id"] for item in requests if item["action"] == "infer"}
    assert len(old) == 1
    assert not any(item["action"] == "assess-training" for item in requests)
    monkeypatch.setattr(FixtureActor, "reply", original_reply)
    result = asyncio.run(
        run_experiment(
            root,
            config,
            (shard,),
            phase="resample",
            resume=True,
            batch_index=0,
            from_attempt=0,
            reason="Retry after controlled offline failure.",
        )
    )
    assert result["status"] == "resampled"
    assert result["shard_coverage"][0]["selected_attempt_statuses"] == {
        "completed": 0,
        "failed": 0,
        "unresolved": 1,
    }
    assert result["shard_coverage"][0]["prior_attempt_terminal_rollouts"] == 1
    with pytest.raises((ContractError, StoreError)):
        asyncio.run(
            run_experiment(
                root,
                config,
                (shard,),
                phase="resample",
                resume=True,
                batch_index=0,
                from_attempt=0,
                reason="Stale selector.",
            )
        )
    requests.clear()
    final = asyncio.run(run_experiment(root, config, (shard,), resume=True))
    assert final["status"] == "ready", final
    assert final["shard_coverage"][0]["selected_attempt_statuses"] == {
        "completed": 1,
        "failed": 0,
        "unresolved": 0,
    }
    assert final["shard_coverage"][0]["prior_attempt_terminal_rollouts"] == 1
    new = {item["operation_id"] for item in requests if item["action"] == "infer"}
    assert new and not old.intersection(new)
    assert first["report_id"] != final["report_id"]
    with pytest.raises((ContractError, StoreError)):
        asyncio.run(
            run_experiment(
                root,
                config,
                (shard,),
                phase="resample",
                resume=True,
                batch_index=0,
                from_attempt=1,
                reason="Cannot replace learned runs.",
            )
        )


@pytest.mark.parametrize("partial_policy", ("stop", "accept-partial"))
@pytest.mark.parametrize("broken_operation", ("critique", "maintenance_incremental"))
def test_terminal_partial_requires_the_frozen_acceptance_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, partial_policy: str, broken_operation: str
) -> None:
    config = fixture_config(tmp_path)
    shard = prepared_shard(tmp_path, "train", ("train/0",))
    original = WorkflowFixtureGateway.generate
    calls: list[str] = []

    async def invalid_critique(
        self: WorkflowFixtureGateway, operation: str, inputs_json: str
    ) -> TextReply:
        calls.append(operation)
        if operation == broken_operation:
            return TextReply(status="succeeded", text="{}")
        return await original(self, operation, inputs_json)

    monkeypatch.setattr(WorkflowFixtureGateway, "generate", invalid_critique)
    root = tmp_path / "experiment"
    first = asyncio.run(run_experiment(root, config, (shard,), partial_policy=partial_policy))
    assert first["status"] == ("blocked" if partial_policy == "stop" else "ready"), first
    with (
        KnowledgeStore(root / "knowledge") as knowledge,
        LearningStore(root / "learning", knowledge.store_id) as learning,
    ):
        partials = [
            artifact_body(item)
            for item in learning.artifacts("experiment-step")
            if artifact_body(item)["status"] == "partial"
        ]
        assert len(partials) == 1 and partials[0]["terminal"] is True
    if partial_policy == "accept-partial":
        assert first["accepted_partial"] is True
    count = len(calls)
    repeated = asyncio.run(
        run_experiment(root, config, (shard,), partial_policy=partial_policy, resume=True)
    )
    assert repeated["status"] == first["status"]
    assert len(calls) == count


def test_real_workflow_assembly_keeps_pixels_feedback_and_references_in_their_roles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("C2_OFFLINE_MODEL_ENV", "synthetic-test-value")
    (tmp_path / "actor.toml").write_text(
        '[model]\nbase_url="https://offline.example/v1"\nmodel="actor"\n'
        'api_key_env="C2_OFFLINE_MODEL_ENV"\n[run]\nallowed_tools=["sum"]\n',  # pragma: allowlist secret - env name
        encoding="utf-8",
    )
    (tmp_path / "judge.toml").write_text(
        '[primary]\nkind="openai-compatible"\n[primary.model]\n'
        'base_url="https://offline.example/v1"\nmodel="judge"\n'
        'api_key_env="C2_OFFLINE_MODEL_ENV"\n',  # pragma: allowlist secret - env name
        encoding="utf-8",
    )
    config = tmp_path / "workflow.toml"
    config.write_text(
        '[workflow]\nprofile="openai"\nactor_config="actor.toml"\n'
        'feedback_profile="rollout/v1"\ntraining_judge_config="judge.toml"\nstructured_json=true\n'
        'knowledge_output_profile="compatible/v2"\nmaintenance_prompt_profile="policy-aware/v2"\n'
        '[generation]\nbase_url="https://offline.example/v1"\nmodel="knowledge"\n'
        'api_key_env="C2_OFFLINE_MODEL_ENV"\n[embedding]\n'  # pragma: allowlist secret - env name
        'base_url="https://offline.example/v1"\nmodel="embedding"\nmodel_version="test-v1"\n'
        'dimensions=4\napi_key_env="C2_OFFLINE_MODEL_ENV"\n'  # pragma: allowlist secret - env name
        '[reading]\nprofile="multimodal/v2"\ndecompose=true\nrewrite=true\nmin_similarity=-1.0\n'
        "[maintenance]\nreduce=false\nrefine=false\nmin_similarity=-1.0\n",
        encoding="utf-8",
    )
    train_reference = "PRIVATE_TRAIN_REFERENCE_C2"
    evaluation_reference = "PRIVATE_EVALUATION_REFERENCE_C2"
    train = prepared_shard(tmp_path, "train", ("train/image",), answer=train_reference, images=True)
    evaluation = prepared_shard(
        tmp_path,
        "evaluation",
        ("test/image",),
        role="evaluation",
        answer=evaluation_reference,
        images=True,
    )
    actor, knowledge = FixtureActor(), WorkflowFixtureGateway()
    seen: list[tuple[str, dict[str, Any]]] = []

    async def reply(wire: httpx.Request) -> httpx.Response:
        body = json.loads(wire.content)
        role = body["model"]
        if role == "actor":
            seen.append((role, body))
            return actor.reply(wire)
        if role == "embedding":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": index, "embedding": [1.0, 2.0, 3.0, 4.0]}
                        for index in range(len(body["input"]))
                    ]
                },
            )
        if role == "judge":
            seen.append((role, body))
            text = '{"score":1,"explanation":"Attributed offline test judgment."}'
        else:
            user = body["messages"][1]["content"]
            encoded = user[0]["text"] if isinstance(user, list) else user
            data = json.loads(encoded)
            if "phase" in data:
                operation = "maintenance_" + data["phase"]
            else:
                system = body["messages"][0]["content"]
                matches = [
                    name
                    for name, prompt in {
                        **{
                            name: operation_prompt(name)
                            for name in (*PROMPTS, *ACCUMULATION_PROMPTS)
                        },
                        **READING_PROMPTS,
                    }.items()
                    if system.startswith(prompt)
                ]
                assert len(matches) == 1, system
                operation = matches[0]
            seen.append((operation, body))
            text = (
                "A white synthetic image."
                if operation == "caption"
                else (await knowledge.generate(operation, encoded)).text
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": text,
                        },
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
    root = tmp_path / "experiment"
    trained = asyncio.run(run_experiment(root, config, (train, evaluation)))
    assert trained["status"] == "ready", trained
    evaluated = asyncio.run(
        run_experiment(root, config, (train, evaluation), phase="evaluate", resume=True)
    )
    assert evaluated["status"] == "completed", evaluated
    assert {"decompose", "rewrite", "summary", "critique", "extract", "judge"} <= {
        name for name, _ in seen
    }
    assert evaluation_reference not in json.dumps(seen)
    for name, body in seen:
        encoded = json.dumps(body)
        if name in {"actor", "decompose", "rewrite", "adapt", "caption"}:
            assert train_reference not in encoded
        if name in {"decompose", "rewrite"}:
            parts = body["messages"][1]["content"]
            assert isinstance(parts, list)
            assert any(item["type"] == "image_url" for item in parts)
    for name in ("summary", "critique", "extract"):
        body = next(body for operation, body in seen if operation == name)
        assert train_reference in json.dumps(body)
        assert '"assessment": "correct"' in json.dumps(
            json.loads(body["messages"][1]["content"][0]["text"])
            if isinstance(body["messages"][1]["content"], list)
            else json.loads(body["messages"][1]["content"])
        )
    calls = len(seen)
    repeated = asyncio.run(
        run_experiment(root, config, (train, evaluation), phase="evaluate", resume=True)
    )
    assert repeated["status"] == "completed"
    assert len(seen) == calls
