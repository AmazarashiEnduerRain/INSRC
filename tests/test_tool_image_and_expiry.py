"""Real JPEG decoding and deterministic expiry/execute cleanup race coverage."""

import base64
import io
import json
import queue
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import pytest
from PIL import Image

from insrc.domain.hashing import sha256_bytes
from insrc.tool_server.docker import DockerEngine, ExecutionStopped, ExecutionUnknown, _Session
from tests.test_tool_recovery_resilience import bare_worker
from tests.test_tool_server import configuration
from tests.test_tool_server_engine import Process


def encoded(raw: bytes) -> dict[str, Any]:
    return {
        "artifact_id": str(uuid4()),
        "sha256": sha256_bytes(raw),
        "data_base64": base64.b64encode(raw).decode("ascii"),
    }


@pytest.mark.parametrize("format", ["JPEG", "PNG", "WEBP"])
def test_static_image_formats_load_with_unchanged_identity_and_pixel_budget(format: str) -> None:
    stream = io.BytesIO()
    with Image.new("RGB", (13, 7), (125, 80, 40)) as image:
        image.save(stream, format=format)
    worker = bare_worker()
    item = encoded(stream.getvalue())
    worker.load_images([item], "code_interpreter")
    worker.load_images([item], "zoom")
    assert worker.image_map["original_image"].size == (13, 7)
    assert worker.image_map["original_image"] is worker.image_map[item["artifact_id"]]
    assert worker.artifact_hashes[item["artifact_id"]] == item["sha256"]
    assert worker.loaded_pixels == 91 and worker.counters["original_image"] == 1


def test_multiframe_image_is_still_rejected_before_loading() -> None:
    stream = io.BytesIO()
    with Image.new("RGB", (3, 4), "red") as first, Image.new("RGB", (3, 4), "blue") as second:
        first.save(stream, format="PNG", save_all=True, append_images=[second])
    worker = bare_worker()
    with pytest.raises(ValueError, match="frame count"):
        worker.load_images([encoded(stream.getvalue())], "zoom")
    assert not worker.image_map and not worker.artifact_hashes and worker.loaded_pixels == 0


@pytest.mark.parametrize("absent", [True, False])
@pytest.mark.parametrize("inflight", [True, False])
def test_expiry_and_execute_share_daemon_confirmation_without_global_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, absent: bool, inflight: bool
) -> None:
    engine = DockerEngine(configuration(tmp_path, session_recovery="confirmed-reset/v1"))
    engine.owned = True
    process = Process()
    reader = threading.Thread(target=lambda: None)
    reader.start()
    replies: queue.Queue[bytes | None] = queue.Queue()
    replies.put(None)
    session = _Session(cast(Any, process), "fixture-expiry", replies, reader)
    engine.sessions["key"] = session
    removing, release, closing_requested, waiting = (threading.Event() for _ in range(4))
    commands: list[str] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        commands.append(command[1])
        if command[1] == "rm":
            removing.set()
            assert release.wait(5)
        return subprocess.CompletedProcess(
            command, 0, b"still-running" if command[1] == "ps" and not absent else b"", b""
        )

    original_wait = engine._wait_closed

    def wait_closed(target: _Session) -> bool:
        waiting.set()
        return original_wait(target)

    original_close = engine.close_session

    def close(key: str) -> None:
        closing_requested.set()
        assert removing.wait(5)
        original_close(key)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(engine, "_wait_closed", wait_closed)
    if inflight:
        monkeypatch.setattr(engine, "close_session", close)
    payload = {"tool": "zoom", "images": [], "code": "not executed by this test"}
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            if inflight:
                execution = pool.submit(engine.execute, "key", payload)
                assert closing_requested.wait(5)
                cleanup = pool.submit(engine._close_session, "key", expected=session)
            else:
                cleanup = pool.submit(engine._close_session, "key", expected=session)
                assert removing.wait(5)
                execution = pool.submit(engine.execute, "key", payload)
            assert waiting.wait(5)
            assert not execution.done() and "key" not in engine.confirmed_stopped
            assert engine._lock.acquire(blocking=False)
            engine._lock.release()
        finally:
            release.set()
        cleanup.result(timeout=5)
        with pytest.raises(ExecutionStopped if absent else ExecutionUnknown):
            execution.result(timeout=5)
    assert commands == ["rm", "ps"]
    assert session.closed.is_set() and not engine.closing and not engine.sessions
    assert engine.cleanup_confirmed == absent
    assert ("key" in engine.confirmed_stopped) == absent


def test_cleanup_wait_timeout_preserves_unknown_and_forbids_reset(tmp_path: Path) -> None:
    engine = DockerEngine(configuration(tmp_path, session_recovery="confirmed-reset/v1"))
    engine.owned = True

    class UnconfirmedEvent:
        def wait(self, seconds: float) -> bool:
            assert seconds == 30
            return False

    session = _Session(cast(Any, Process()), "fixture", queue.Queue(), threading.Thread())
    session.closed = cast(threading.Event, UnconfirmedEvent())
    engine.closing["key"] = session
    engine.lost.add("key")
    with pytest.raises(ExecutionUnknown):
        engine.execute("key", {})
    assert not engine.cleanup_confirmed and not engine.confirmed_stopped
    with pytest.raises(ValueError, match="not confirmed"):
        engine.reset_session("key")


def test_closing_container_keeps_capacity_while_other_session_can_execute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = DockerEngine(
        configuration(tmp_path, max_sessions=2, session_recovery="confirmed-reset/v1")
    )
    engine.owned = True
    removing, release = threading.Event(), threading.Event()
    replies: queue.Queue[bytes | None] = queue.Queue()

    class ReplyStream(io.BytesIO):
        def flush(self) -> None:
            request = json.loads(self.getvalue())
            replies.put(
                json.dumps(
                    {
                        "request_token": request["request_token"],
                        "status": "succeeded",
                        "text": "independent",
                        "images": [],
                    }
                ).encode()
            )

    readers = [threading.Thread(target=lambda: None) for _ in range(2)]
    for reader in readers:
        reader.start()
    other = Process()
    other.stdin = ReplyStream()
    engine.sessions["retiring"] = _Session(
        cast(Any, Process()), "retiring", queue.Queue(), readers[0]
    )
    engine.sessions["other"] = _Session(cast(Any, other), "other", replies, readers[1])

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        if command[1] == "rm" and command[-1] == "retiring":
            removing.set()
            assert release.wait(5)
        return subprocess.CompletedProcess(command, 0, b"", b"")

    def forbidden_start(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("A closing container must still occupy its physical capacity slot")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", forbidden_start)
    with ThreadPoolExecutor(max_workers=1) as pool:
        cleanup = pool.submit(engine.close_session, "retiring")
        try:
            assert removing.wait(5)
            with pytest.raises(ValueError, match="capacity"):
                engine._start("extra")
            assert engine.execute(
                "other", {"code": "not executed", "tool": "zoom", "images": []}
            ) == {
                "status": "succeeded",
                "text": "independent",
                "images": [],
            }
        finally:
            release.set()
        cleanup.result(timeout=5)
    assert engine.cleanup_confirmed and not engine.closing
    engine.close()


def test_late_absence_cannot_reenable_engine_after_confirmation_wait_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = DockerEngine(configuration(tmp_path, session_recovery="confirmed-reset/v1"))
    engine.owned = True
    reader = threading.Thread(target=lambda: None)
    reader.start()
    session = _Session(cast(Any, Process()), "late-confirmation", queue.Queue(), reader)

    class ImmediateTimeout(threading.Event):
        def wait(self, timeout: float | None = None) -> bool:
            assert timeout == 30
            return False

    session.closed = ImmediateTimeout()
    engine.sessions["key"] = session
    removing, release = threading.Event(), threading.Event()

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        if command[1] == "rm":
            removing.set()
            assert release.wait(5)
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(subprocess, "run", run)
    with ThreadPoolExecutor(max_workers=1) as pool:
        cleanup = pool.submit(engine.close_session, "key")
        try:
            assert removing.wait(5)
            with pytest.raises(ExecutionUnknown):
                engine.execute("key", {})
            assert not engine.cleanup_confirmed
        finally:
            release.set()
        cleanup.result(timeout=5)
    assert session.closed.is_set() and "key" in engine.confirmed_stopped
    assert not engine.cleanup_confirmed
    with pytest.raises(ExecutionUnknown):
        engine.execute("key", {})
    with pytest.raises(ValueError, match="not confirmed"):
        engine.reset_session("key")
