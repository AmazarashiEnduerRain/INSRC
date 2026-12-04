"""Owned workflow sessions retain CLI identities, admission and cleanup semantics."""

import asyncio
import json
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4, uuid5

import pytest
from PIL import Image

from insrc.domain.codec import ContractError
from insrc.domain.hashing import sha256_bytes
from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import digest
from insrc.learning.accumulation import accumulate
from insrc.learning.contracts import artifact_body
from insrc.workflow import application
from insrc.workflow.application import WorkflowResumeError, WorkflowSession, run_workflow
from insrc.workflow.config import load_request, load_workflow_config, validate_request
from insrc.workflow.fixtures import QUESTION
from insrc.workflow.observations import ObservedActor


def configuration(tmp_path: Path) -> Path:
    path = tmp_path / "workflow.toml"
    path.write_text('[workflow]\nprofile="fixture"\nfeedback_profile="rollout/v1"\n')
    return path


def request(action: str = "infer", **fields: Any) -> dict[str, Any]:
    result = {
        "schema_version": "insrc.workflow-request/v1",
        "operation_id": str(uuid4()),
        "action": action,
    }
    if action == "infer":
        result.update(question=QUESTION, external_task_id="session/sample")
    result.update(fields)
    return result


def test_request_contract_is_shared_and_detaches_nested_input(tmp_path: Path) -> None:
    original = request(images=[])
    file = tmp_path / "request.json"
    file.write_text(json.dumps(original))
    parsed = validate_request(original)
    assert parsed == load_request(file)
    parsed["images"].append("different.png")
    assert original["images"] == []
    for invalid in (
        {**original, "references": []},
        {**original, "images": [1]},
        {**original, "question": "x" * 65537},
        request("assess-training", run_ids=[], partition="test", references=[]),
    ):
        with pytest.raises(ContractError, match="Invalid workflow request"):
            validate_request(invalid)


def test_dry_run_keeps_normalized_operation_id_without_opening_stores(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    operation = uuid4()
    source = request(operation_id=str(operation).upper())
    path = tmp_path / "request.json"
    path.write_text(json.dumps(source))
    result = asyncio.run(run_workflow(tmp_path / "store", config, path, dry_run=True))
    assert result["operation_id"] == str(operation)
    assert not (tmp_path / "store").exists()


def test_prepared_image_change_is_rejected_before_input_or_adapter_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "actor.toml").write_text(
        '[model]\nbase_url="https://offline.example/v1"\nmodel="actor"\n'
        'api_key_env="C2_IMAGE_ENV"\n[run]\nallowed_tools=["sum"]\n'  # pragma: allowlist secret - env name
    )
    config_path = tmp_path / "workflow.toml"
    config_path.write_text(
        '[workflow]\nprofile="openai"\nactor_config="actor.toml"\n'
        '[generation]\nbase_url="https://offline.example/v1"\nmodel="knowledge"\n'
        'api_key_env="C2_IMAGE_ENV"\n'  # pragma: allowlist secret - env name
        '[embedding]\nbase_url="https://offline.example/v1"\nmodel="embedding"\n'
        'model_version="test/v1"\ndimensions=2\napi_key_env="C2_IMAGE_ENV"\n'  # pragma: allowlist secret - env name
    )
    config = load_workflow_config(config_path)
    image_path = tmp_path / "prepared.png"
    with Image.new("RGB", (16, 16), "white") as image:
        image.save(image_path)
    frozen_hash = sha256_bytes(image_path.read_bytes())
    with Image.new("RGB", (16, 16), "red") as image:
        image.save(image_path)
    source = request(images=["prepared.png"])

    def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Changed images must fail before credential preflight or adapters")

    monkeypatch.setattr(application, "_preflight", unexpected)

    async def run() -> None:
        async with WorkflowSession(tmp_path / "store", config) as session:
            before = session.learning.statistics()
            with pytest.raises(ContractError, match="image content changed"):
                await session.run_request(
                    source, image_root=tmp_path, expected_image_sha256=(frozen_hash,)
                )
            assert session.learning.statistics() == before
            assert not session.learning.artifacts("workflow-input")

    asyncio.run(run())


def test_session_reuses_owners_and_cli_can_resume_its_exact_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = configuration(tmp_path)
    config = load_workflow_config(config_path)
    counts = {name: 0 for name in ("KnowledgeStore", "LearningStore", "RuntimeStore")}
    for name in counts:
        original = getattr(application, name)

        def open_store(*args: Any, _name: str = name, _original: Any = original, **kw: Any) -> Any:
            counts[_name] += 1
            return _original(*args, **kw)

        monkeypatch.setattr(application, name, open_store)
    source = request()
    path = tmp_path / "infer.json"
    path.write_text(json.dumps(source))

    async def run() -> None:
        async with WorkflowSession(tmp_path / "store", config) as session:
            first = await session.run_request(source, image_root=tmp_path)
            assert first["input_sha256"] == digest(
                {
                    "request": validate_request(source),
                    "configuration": config.manifest(),
                    "images_sha256": [],
                }
            )
            again = await session.run(path, resume=True)
            assert again["result"] == first["result"]
            assert not any(again["calls_this_process"].values())
            second = await session.run_request(request(), image_root=tmp_path)
            assert second["result"]["answer"] == "42"
            await session.run_request(request("snapshot"), image_root=tmp_path)
            assert counts == dict.fromkeys(counts, 1)
        resumed = await run_workflow(tmp_path / "store", config_path, path, resume=True)
        assert resumed["input_sha256"] == first["input_sha256"]
        assert resumed["result"] == first["result"]
        with pytest.raises(ContractError, match="not open"):
            await session.run_request(source, image_root=tmp_path)
        with pytest.raises(ContractError, match="cannot be reopened"):
            async with session:
                pass

    asyncio.run(run())


@pytest.mark.parametrize("namespaced", [False, True])
def test_namespaced_composition_changes_actual_tool_policy_and_refuses_resume_change(
    tmp_path: Path, namespaced: bool
) -> None:
    config = load_workflow_config(configuration(tmp_path))
    source = request()
    operation = UUID(source["operation_id"])

    async def run() -> None:
        async with WorkflowSession(tmp_path / "store", config, namespaced=namespaced) as session:
            output = await session.run_request(source, image_root=tmp_path)
            assert output["status"] == "completed"
            frozen = session.learning.binding(uuid5(operation, "workflow-input/v1"))
            assert frozen is not None
            assert artifact_body(frozen).get("composition") == (
                "namespaced/v1" if namespaced else None
            )
            state = session.runtime.state(operation)
            policies = [call.policy for action in state.actions for call in action.calls]
            assert policies
            assert all(
                item.adapter_version.startswith("registry/v2/" if namespaced else "registry/v1/")
                for item in policies
            )
        async with WorkflowSession(
            tmp_path / "store", config, namespaced=not namespaced
        ) as changed:
            with pytest.raises(WorkflowResumeError, match="changed"):
                await changed.run_request(source, image_root=tmp_path, resume=True)

    asyncio.run(run())


def test_parallel_inference_admission_and_duplicate_ids_are_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_workflow_config(configuration(tmp_path))
    original = ObservedActor.complete

    async def run() -> None:
        entered = asyncio.Event()
        release = asyncio.Event()
        running: set[UUID] = set()

        async def hold(self: ObservedActor, context: Any, *args: Any) -> Any:
            running.add(context.run_id)
            if len(running) == 2:
                entered.set()
            await release.wait()
            return await original(self, context, *args)

        monkeypatch.setattr(ObservedActor, "complete", hold)
        async with WorkflowSession(tmp_path / "store", config, max_concurrency=2) as session:
            sources = [request(), request()]
            tasks = [
                asyncio.create_task(session.run_request(item, image_root=tmp_path))
                for item in sources
            ]
            await asyncio.wait_for(entered.wait(), 5)
            with pytest.raises(StoreError, match="operation_active"):
                await session.run_request(sources[0], image_root=tmp_path, resume=True)
            for rejected in (request(), request("snapshot")):
                with pytest.raises(StoreError, match="session_busy"):
                    await session.run_request(rejected, image_root=tmp_path)
                assert (
                    session.learning.binding(
                        uuid5(UUID(rejected["operation_id"]), "workflow-input/v1")
                    )
                    is None
                )
            release.set()
            completed = await asyncio.gather(*tasks)
            assert all(item["status"] == "completed" for item in completed)
            assert len(running) == 2
            assert (await session.run_request(request("snapshot"), image_root=tmp_path))[
                "status"
            ] == "completed"

    asyncio.run(run())


def test_learning_action_excludes_inference_until_it_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_workflow_config(configuration(tmp_path))
    original = accumulate

    async def run() -> None:
        entered, release = asyncio.Event(), asyncio.Event()

        async def hold(*args: Any, **kwargs: Any) -> Any:
            entered.set()
            await release.wait()
            return await original(*args, **kwargs)

        monkeypatch.setattr(application, "accumulate", hold)
        async with WorkflowSession(tmp_path / "store", config, max_concurrency=2) as session:
            inferred = await session.run_request(request(), image_root=tmp_path)
            accumulation = request("accumulate", run_ids=[inferred["result"]["run_id"]])
            task = asyncio.create_task(session.run_request(accumulation, image_root=tmp_path))
            await asyncio.wait_for(entered.wait(), 5)
            with pytest.raises(StoreError, match="session_busy"):
                await session.run_request(request(), image_root=tmp_path)
            release.set()
            assert (await task)["status"] == "completed"
            assert (await session.run_request(request(), image_root=tmp_path))[
                "status"
            ] == "completed"

    asyncio.run(run())


def test_session_exit_cancels_and_drains_before_releasing_owners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_workflow_config(configuration(tmp_path))

    async def run() -> None:
        entered, cancelled = asyncio.Event(), asyncio.Event()

        async def hold(self: ObservedActor, *args: Any) -> Any:
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        monkeypatch.setattr(ObservedActor, "complete", hold)
        async with WorkflowSession(tmp_path / "store", config) as session:
            task = asyncio.create_task(session.run_request(request(), image_root=tmp_path))
            await asyncio.wait_for(entered.wait(), 5)
        assert task.done() and cancelled.is_set()
        async with WorkflowSession(tmp_path / "store", config) as reopened:
            assert (await reopened.run_request(request("snapshot"), image_root=tmp_path))[
                "status"
            ] == "completed"

    asyncio.run(run())


@pytest.mark.parametrize("limit", [0, 9, True])
def test_invalid_session_capacity_does_not_open_store(tmp_path: Path, limit: int) -> None:
    config = load_workflow_config(configuration(tmp_path))
    with pytest.raises(ContractError, match="concurrency limit"):
        WorkflowSession(tmp_path / "store", config, max_concurrency=limit)
    assert not (tmp_path / "store").exists()
