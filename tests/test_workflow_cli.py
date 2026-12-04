"""Public CLI failures, dry run and explicit immutable resume boundaries."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest


def invoke(root: Path, request: dict[str, Any], *options: str) -> subprocess.CompletedProcess[str]:
    path = root / "request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "insrc",
            "workflow",
            "--store",
            str(root / "store"),
            "--config",
            str(root / "workflow.toml"),
            "--request",
            str(path),
            *options,
        ],
        cwd=root,
        capture_output=True,
        encoding="utf-8",
        check=False,
        timeout=60,
    )


def request(action: str = "snapshot") -> dict[str, Any]:
    return {
        "schema_version": "insrc.workflow-request/v1",
        "operation_id": str(uuid4()),
        "action": action,
    }


def config(root: Path, text: str = '[workflow]\nprofile = "fixture"\n') -> None:
    (root / "workflow.toml").write_text(text, encoding="utf-8")


def test_dry_run_has_no_store_or_external_side_effects(tmp_path: Path) -> None:
    config(tmp_path)
    result = invoke(tmp_path, request(), "--dry-run")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "dry_run"
    assert not (tmp_path / "store").exists()


@pytest.mark.parametrize(
    "change",
    [
        {"action": "not-supported"},
        {"operation_id": "not-a-uuid"},
        {"schema_version": "unknown"},
        {"api_key": "PRIVATE_SENTINEL"},  # pragma: allowlist secret - invalid request fixture
        {"action": "infer", "question": "PRIVATE_SENTINEL"},
        {"action": "accumulate", "run_ids": []},
        {"action": "maintain", "candidate_ids": [{}]},
    ],
)
def test_invalid_request_sanitized_before_creating_store(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    config(tmp_path)
    result = invoke(tmp_path, {**request(), **change})
    assert result.returncode == 2
    assert json.loads(result.stdout)["error"] == "workflow_input_configuration_or_storage_invalid"
    assert not result.stderr and "PRIVATE_SENTINEL" not in result.stdout
    assert not (tmp_path / "store").exists()


@pytest.mark.parametrize(
    "invalid",
    [
        '[workflow]\nprofile = "unknown"',
        '[workflow]\nprofile = "fixture"\n[unexpected]',
        '[workflow]\nprofile = "fixture"\n[maintenance]\ntop_k = true',
        '[workflow]\nprofile = "fixture"\n[reading]\nmin_similarity = nan',
    ],
)
def test_invalid_config_is_sanitized(tmp_path: Path, invalid: str) -> None:
    config(tmp_path, invalid)
    result = invoke(tmp_path, request(), "--dry-run")
    assert result.returncode == 2 and not result.stderr
    assert not (tmp_path / "store").exists()


def test_snapshot_requires_explicit_resume_and_rejects_identity_drift(tmp_path: Path) -> None:
    config(tmp_path)
    document = request()
    first = invoke(tmp_path, document)
    assert first.returncode == 0, first.stderr
    duplicate = invoke(tmp_path, document)
    assert duplicate.returncode == 2
    reopened = invoke(tmp_path, document, "--resume")
    assert reopened.returncode == 0, reopened.stderr
    assert json.loads(first.stdout)["result"] == json.loads(reopened.stdout)["result"]
    changed = invoke(tmp_path, {**document, "action": "maintain"}, "--resume")
    assert changed.returncode == 2 and not changed.stderr


def test_unknown_operation_cannot_resume(tmp_path: Path) -> None:
    config(tmp_path)
    result = invoke(tmp_path, request(), "--resume")
    assert result.returncode == 2 and not result.stderr


def test_empty_library_maintenance_entry(tmp_path: Path) -> None:
    config(tmp_path)
    document = request("maintain")
    first = invoke(tmp_path, document)
    assert first.returncode == 0, first.stderr
    result = json.loads(first.stdout)
    assert result["status"] == "completed"
    second = invoke(tmp_path, document, "--resume")
    assert second.returncode == 0, second.stderr
    assert json.loads(second.stdout)["result"] == result["result"]
