"""Offline checks of deployment verifier controls; never execute submitted source."""

import json
import sys
from pathlib import Path
from typing import Any, cast

import pytest
from scripts import verify_python_tools as verification

from insrc.domain.hashing import sha256_bytes
from insrc.tool_server.config import ServerConfig
from insrc.tool_server.service import ToolServiceCore


def arguments(tmp_path: Path, *extra: str) -> list[str]:
    source = tmp_path / "frozen-worker.py"
    source.write_text("# frozen worker\n", encoding="utf-8")
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("Pillow==12.3.0\n", encoding="utf-8")
    return [
        "--image-id",
        "sha256:" + "a" * 64,
        "--state-dir",
        str(tmp_path / "state"),
        "--output",
        str(tmp_path / "evidence.json"),
        "--worker-source",
        str(source),
        "--requirements",
        str(requirements),
        *extra,
    ]


def fake_runner(monkeypatch: pytest.MonkeyPatch, *, failure: str = "") -> list[str]:
    calls: list[str] = []

    class FakeVerification(verification.Verification):
        def docker(self, *args: str) -> bytes:
            if args[0] == "version":
                return b'{"Version":"fixture","Os":"linux"}'
            assert args[:2] == ("image", "inspect")
            return self.config.image_id.encode()

        def stage(self, name: str) -> None:
            calls.append(name)
            self.check(name, name != failure)

        def normal(self) -> None:
            self.stage("normal")

        def timeout(self) -> None:
            self.stage("timeout")

        def lifetime(self) -> None:
            self.stage("absolute_lifetime")

        def orphan_cleanup(self) -> None:
            self.stage("orphan_cleanup")

        def large_images(self) -> None:
            self.stage("large_images")

        def concurrency(self) -> None:
            self.stage("concurrency")

    monkeypatch.setattr(verification, "Verification", FakeVerification)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("INSRC_VERIFY_HOST_SECRET", "fixture-restored-after-test")
    return calls


@pytest.mark.parametrize("profile", ["legacy", "confirmed-reset/v1"])
def test_profiles_keep_legacy_checks_and_select_new_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:
    calls = fake_runner(monkeypatch)
    assert verification.main(arguments(tmp_path, "--profile", profile)) == 0
    report = json.loads((tmp_path / "evidence.json").read_text())
    expected = ["normal", "timeout", "absolute_lifetime", "orphan_cleanup"]
    if profile == "confirmed-reset/v1":
        expected += ["large_images", "concurrency"]
    assert calls == expected and report["passed"] and report["model_calls"] == 0
    assert report["configuration"]["session_recovery"] == (
        "strict" if profile == "legacy" else profile
    )
    assert report["configuration"]["memory_mib"] == (512 if profile == "legacy" else 2048)
    assert report["expected_worker_sha256"] == sha256_bytes(
        (tmp_path / "frozen-worker.py").read_bytes()
    )


def test_failure_is_evidence_and_does_not_skip_other_safety_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = fake_runner(monkeypatch, failure="timeout")
    assert verification.main(arguments(tmp_path, "--profile", "confirmed-reset/v1")) == 1
    report = json.loads((tmp_path / "evidence.json").read_text())
    assert report["groups"]["timeout"] == "VerificationFailure"
    assert not report["passed"] and not report["checks"]["timeout"]
    assert calls[-1] == "concurrency" and report["checks"]["concurrency"]


@pytest.mark.parametrize("existing", ["state", "evidence.json"])
def test_existing_state_or_evidence_is_never_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: str
) -> None:
    calls = fake_runner(monkeypatch)
    argv = arguments(tmp_path)
    target = tmp_path / existing
    target.write_text("keep-existing", encoding="utf-8")
    assert verification.main(argv) == 2
    assert not calls and target.read_text() == "keep-existing"


@pytest.mark.parametrize(
    "extra", [("--memory-mib", "1"), ("--max-sessions", "1"), ("--max-sessions", "17")]
)
def test_invalid_resource_policy_never_starts_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: tuple[str, str]
) -> None:
    calls = fake_runner(monkeypatch)
    assert verification.main(arguments(tmp_path, *extra)) == 2
    assert not calls and not (tmp_path / "state").exists()


@pytest.mark.parametrize("fault", ["still-running", "unknown", "changed-query", "changed-replay"])
def test_confirmed_stop_requires_daemon_absence_and_immutable_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    config = ServerConfig(
        deployment_id="offline-verifier",
        state_dir=str(tmp_path),
        image_id="sha256:" + "a" * 64,
        session_recovery="confirmed-reset/v1",
    )
    verifier = verification.Verification(config)
    monkeypatch.setattr(
        verifier, "docker", lambda *args: b"container" if fault == "still-running" else b""
    )
    item = verification.request(config, "not executed")
    output: dict[str, Any] = {
        **{
            key: value
            for key, value in item.items()
            if key in verification.query(item) and key != "query_id"
        },
        "status": "unknown" if fault == "unknown" else "failed",
        "text": "sandbox confirmed stopped",
        "images": [],
    }

    class Core:
        def __init__(self) -> None:
            self.config = config
            self.engine = type("NoExecutionEngine", (), {"sessions": {}})()

        def query(self, request: dict[str, Any]) -> dict[str, Any]:
            return {
                **output,
                "query_id": request["query_id"],
                **({"text": "changed"} if fault == "changed-query" else {}),
            }

        def execute(self, request: dict[str, Any]) -> dict[str, Any]:
            return {**output, **({"text": "changed"} if fault == "changed-replay" else {})}

    with pytest.raises(verification.VerificationFailure):
        verifier.confirmed_stop(cast(ToolServiceCore, Core()), item, output, "offline")
