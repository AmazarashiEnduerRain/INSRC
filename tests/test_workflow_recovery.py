"""Composition crash windows and operational recovery controls."""

import asyncio
import json
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4, uuid5

import pytest

from insrc.domain.codec import ContractError
from insrc.learning.contracts import KnowledgeArtifact
from insrc.learning.store import LearningStore
from insrc.workflow.application import run_workflow


def inputs(tmp_path: Path, action: str = "infer") -> tuple[Path, Path, UUID]:
    config = tmp_path / "workflow.toml"
    config.write_text('[workflow]\nprofile="fixture"\n', encoding="utf-8")
    op = uuid4()
    body: dict[str, Any] = {
        "schema_version": "insrc.workflow-request/v1",
        "operation_id": str(op),
        "action": action,
    }
    if action == "infer":
        body.update(question="What is 20 plus 22?", external_task_id="sample")
    request = tmp_path / "request.json"
    request.write_text(json.dumps(body), encoding="utf-8")
    return config, request, op


@pytest.mark.parametrize("action", ["infer", "snapshot", "maintain"])
def test_result_binding_crash_resumes_committed_suboperation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    config, request, op = inputs(tmp_path, action)
    original = LearningStore.bind
    once = True

    def crash(self: LearningStore, key: UUID, artifact_id: str) -> KnowledgeArtifact:
        nonlocal once
        if key == uuid5(op, "workflow-result/v1") and once:
            once = False
            raise RuntimeError("synthetic crash after sub-operation")
        return original(self, key, artifact_id)

    monkeypatch.setattr(LearningStore, "bind", crash)
    root = tmp_path / "run"
    with pytest.raises(RuntimeError, match="synthetic crash"):
        asyncio.run(run_workflow(root, config, request))
    output = asyncio.run(run_workflow(root, config, request, resume=True))
    assert output["status"] == "completed"
    assert all(value == 0 for value in output["calls_this_process"].values())
    if action == "infer":
        assert output["result"]["answer"] == "42"
    again = asyncio.run(run_workflow(root, config, request, resume=True))
    assert again["result"] == output["result"]
    assert again["external_calls"] == 0


def test_recover_is_runtime_control_not_frozen_input(tmp_path: Path) -> None:
    config, request, _ = inputs(tmp_path)
    first = asyncio.run(run_workflow(tmp_path / "run", config, request))
    second = asyncio.run(run_workflow(tmp_path / "run", config, request, resume=True, recover=True))
    assert first["input_sha256"] == second["input_sha256"]
    assert second["result"] == first["result"]
    assert not any(second["calls_this_process"].values())


@pytest.mark.parametrize("action,resume", [("infer", False), ("snapshot", True)])
def test_recovery_flag_requires_inference_resume(tmp_path: Path, action: str, resume: bool) -> None:
    config, request, _ = inputs(tmp_path, action)
    root = tmp_path / "store"
    with pytest.raises(ContractError):
        asyncio.run(run_workflow(root, config, request, recover=True, resume=resume))
    assert not root.exists()
