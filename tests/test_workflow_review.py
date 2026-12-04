"""Independent hostile-input and immutable workflow boundary regressions."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from insrc.adapters.application import adapter_limits
from insrc.domain.codec import ContractError
from insrc.durable.store import RuntimeStore
from insrc.learning.store import LearningStore
from insrc.workflow.application import run_workflow
from insrc.workflow.config import load_request, load_workflow_config


@pytest.mark.parametrize("value", ["1", "true", "[1]", '"not-a-uuid"'])
def test_bad_nested_retirement_id_is_configuration_error(tmp_path: Path, value: str) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        '[workflow]\nprofile="fixture"\n[[gate.retire_authorizations]]\n'
        f'revision_id={value}\nrevision_sha256="' + "a" * 64 + '"\n'
        'evidence_ref="review"\nbasis="explicit invalidity evidence"\n',
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="Invalid workflow configuration"):
        load_workflow_config(path)


def test_workflow_config_rejects_silently_ignored_external_settings(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        '[workflow]\nprofile="fixture"\n[generation]\nmodel="unintended"\n',
        encoding="utf-8",
    )
    with pytest.raises(ContractError):
        load_workflow_config(path)


def test_ground_truth_cannot_be_added_to_actor_request(tmp_path: Path) -> None:
    path = tmp_path / "request.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "insrc.workflow-request/v1",
                "operation_id": str(uuid4()),
                "action": "infer",
                "question": "What is visible?",
                "external_task_id": "task",
                "feedback": [{"role": "training_reference", "text": "answer"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError):
        load_request(path)


@pytest.mark.parametrize("role", ["test", "held_out", "judge_prediction"])
def test_unapproved_feedback_role_cannot_enter_accumulation(tmp_path: Path, role: str) -> None:
    path = tmp_path / "request.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "insrc.workflow-request/v1",
                "operation_id": str(uuid4()),
                "action": "accumulate",
                "run_ids": [str(uuid4())],
                "feedback": [
                    {
                        "role": role,
                        "text": "answer",
                        "external_task_id": "task",
                        "source_ref": "fixture",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError):
        load_request(path)


def test_unknown_optional_policy_cannot_silently_change_maintenance(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[workflow]\nprofile="fixture"\n[maintenance]\nmax_call=1\n', encoding="utf-8")
    with pytest.raises(ContractError):
        load_workflow_config(path)


def _inputs(tmp_path: Path, action: str = "snapshot") -> tuple[Path, Path]:
    config = tmp_path / "config.toml"
    config.write_text('[workflow]\nprofile="fixture"\n', encoding="utf-8")
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "schema_version": "insrc.workflow-request/v1",
                "operation_id": str(uuid4()),
                "action": action,
            }
        ),
        encoding="utf-8",
    )
    return config, request


def test_snapshot_dry_run_does_not_create_a_store(tmp_path: Path) -> None:
    config, request = _inputs(tmp_path)
    store = tmp_path / "absent"
    result = asyncio.run(run_workflow(store, config, request, dry_run=True))
    assert result["status"] == "dry_run"
    assert result["credentials_checked"] is result["store_state_checked"] is False
    assert result["external_calls"] == 0
    assert not store.exists()


def test_changed_config_on_resume_cannot_append_work(tmp_path: Path) -> None:
    config, request = _inputs(tmp_path)
    store = tmp_path / "store"
    asyncio.run(run_workflow(store, config, request))
    with LearningStore(store / "learning") as learning:
        before = learning.statistics()
    config.write_text(
        '[workflow]\nprofile="fixture"\n[maintenance]\ntarget_count=0\n', encoding="utf-8"
    )
    with pytest.raises(ContractError, match="resume inputs changed"):
        asyncio.run(run_workflow(store, config, request, resume=True))
    with LearningStore(store / "learning") as learning:
        assert learning.statistics() == before


def test_changed_action_on_resume_cannot_append_work(tmp_path: Path) -> None:
    config, request = _inputs(tmp_path)
    store = tmp_path / "store"
    asyncio.run(run_workflow(store, config, request))
    with LearningStore(store / "learning") as learning:
        before = learning.statistics()
    document = json.loads(request.read_text(encoding="utf-8"))
    document["action"] = "maintain"
    request.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ContractError, match="resume inputs changed"):
        asyncio.run(run_workflow(store, config, request, resume=True))
    with LearningStore(store / "learning") as learning:
        assert learning.statistics() == before


def test_duplicate_operation_requires_explicit_resume(tmp_path: Path) -> None:
    config, request = _inputs(tmp_path)
    store = tmp_path / "store"
    first = asyncio.run(run_workflow(store, config, request))
    with pytest.raises(ContractError, match="requires explicit resume"):
        asyncio.run(run_workflow(store, config, request))
    reopened = asyncio.run(run_workflow(store, config, request, resume=True))
    assert reopened["result"] == first["result"]
    assert reopened["calls_this_process"] == {
        "actor": 0,
        "generation": 0,
        "caption": 0,
        "embedding": 0,
    }


def test_empty_library_maintenance_needs_no_new_samples(tmp_path: Path) -> None:
    config, request = _inputs(tmp_path, "maintain")
    store = tmp_path / "store"
    result = asyncio.run(run_workflow(store, config, request))
    assert result["status"] == "completed"
    assert result["result"]["body"]["before"] == {"count": 0, "utf8_bytes": 0}
    assert result["result"]["body"]["after"] == {"count": 0, "utf8_bytes": 0}
    assert result["calls_this_process"] == {
        "actor": 0,
        "generation": 0,
        "caption": 0,
        "embedding": 0,
    }


@pytest.mark.parametrize("boundary", ["before", "after"])
def test_actual_process_exit_at_workflow_receipt_does_not_repeat_actor(
    tmp_path: Path, boundary: str
) -> None:
    config, request = _inputs(tmp_path, "infer")
    document = json.loads(request.read_text(encoding="utf-8"))
    document.update(question="What is 20 plus 22?", external_task_id="crash-probe")
    request.write_text(json.dumps(document), encoding="utf-8")
    store = tmp_path / "store"
    stopped = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("workflow_crash_worker.py")),
            str(store),
            str(config),
            str(request),
            boundary,
        ],
        capture_output=True,
        encoding="utf-8",
        check=False,
        timeout=30,
    )
    assert stopped.returncode == 75, stopped.stderr
    with RuntimeStore(store / "runtime", adapter_limits(), max_active_runs=8) as runtime:
        before = runtime.state(UUID(document["operation_id"]))
    assert before.result is not None
    resumed = asyncio.run(run_workflow(store, config, request, resume=True))
    assert resumed["status"] == "completed"
    assert resumed["result"]["answer"] == "42"
    assert resumed["calls_this_process"] == {
        "actor": 0,
        "generation": 0,
        "caption": 0,
        "embedding": 0,
    }
    with RuntimeStore(store / "runtime", adapter_limits(), max_active_runs=8) as runtime:
        assert runtime.state(UUID(document["operation_id"])) == before
