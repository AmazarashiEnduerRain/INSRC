"""Failure-injection tests never invoke Docker or execute model-supplied code."""

import io
import json
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, cast

import pytest

from insrc.tool_server.docker import DockerEngine, ExecutionUnknown, _Session, scope_label
from tests.test_tool_server import configuration


class Process:
    def __init__(self) -> None:
        self.stdin, self.stdout = io.BytesIO(), io.BytesIO()
        self.killed = False

    def poll(self) -> int | None:
        return 0 if self.killed else None

    def kill(self) -> None:
        self.killed = True

    def wait(self, timeout: float) -> int:
        return 0


@pytest.mark.parametrize("mode", ["timeout", "malformed", "wrong_identity"])
def test_unconfirmed_worker_is_killed_without_second_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    engine = DockerEngine(configuration(tmp_path, execution_seconds=1))
    process = Process()
    replies: queue.Queue[bytes | None] = queue.Queue(2)
    if mode == "malformed":
        replies.put(b"not json\n")
    elif mode == "wrong_identity":
        replies.put(
            json.dumps(
                {"request_token": "wrong", "status": "succeeded", "text": "", "images": []}
            ).encode()
        )
    reader = threading.Thread(target=lambda: None)
    reader.start()
    session = _Session(cast(Any, process), "insrc-python-fixture", replies, reader)
    engine.sessions["session"] = session
    commands: list[list[str]] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ExecutionUnknown):
        engine.execute(
            "session", {"code": "never executed by this test", "tool": "zoom", "images": []}
        )
    assert process.killed and "session" not in engine.sessions
    assert commands == [
        [engine.config.docker_executable, "rm", "--force", "insrc-python-fixture"],
        [engine.config.docker_executable, "ps", "-aq", "--filter", "name=^/insrc-python-fixture$"],
    ]
    assert engine.cleanup_confirmed


def test_unconfirmed_cleanup_disables_new_container_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = DockerEngine(configuration(tmp_path))
    process = Process()
    reader = threading.Thread(target=lambda: None)
    reader.start()
    engine.sessions["session"] = _Session(
        cast(Any, process), "insrc-python-fixture", queue.Queue(), reader
    )

    def unavailable(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        raise subprocess.TimeoutExpired(command, 10)

    monkeypatch.setattr(subprocess, "run", unavailable)
    engine.close_session("session")
    assert process.killed and not engine.cleanup_confirmed
    with pytest.raises(ExecutionUnknown, match="cleanup_lost"):
        engine.execute("new", {})


def test_startup_removes_only_owned_scope_and_confirms_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = configuration(tmp_path)
    engine = DockerEngine(config)
    container = "a" * 64
    commands: list[list[str]] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        commands.append(command)
        return subprocess.CompletedProcess(
            command, 0, (container + "\n").encode() if len(commands) == 1 else b"", b""
        )

    monkeypatch.setattr(subprocess, "run", run)
    engine.start_owned(tmp_path)
    assert engine.owned and engine.cleanup_confirmed
    assert commands[0] == commands[2]
    assert commands[0][-1] == "label=" + scope_label(config)
    assert commands[1] == [config.docker_executable, "rm", "--force", container]


def test_failed_startup_cleanup_never_enables_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = DockerEngine(configuration(tmp_path))

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(command, 1, b"", b"")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ExecutionUnknown, match="startup_cleanup"):
        engine.start_owned(tmp_path)
    assert not engine.owned and not engine.cleanup_confirmed


def test_absolute_session_lifetime_kills_idle_worker_and_forbids_recreation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = DockerEngine(configuration(tmp_path, session_wall_seconds=1))
    engine.owned = True
    process = Process()

    def popen(*args: Any, **kwargs: Any) -> Any:
        return process

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(subprocess, "run", run)
    engine._start("idle")
    deadline = time.monotonic() + 3
    while not process.killed and time.monotonic() < deadline:
        threading.Event().wait(0.05)
    assert process.killed and "idle" in engine.lost
    with pytest.raises(ExecutionUnknown, match="session_or_cleanup_lost"):
        engine.execute("idle", {})
