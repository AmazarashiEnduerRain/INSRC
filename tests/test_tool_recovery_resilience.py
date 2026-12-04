"""Confirmed sandbox retirement is a failed observation, never a replay authorization."""

import asyncio
import base64
import io
import json
import queue
import sqlite3
import subprocess
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import httpx
import pytest
from PIL import Image

from insrc.adapters.fakes import Reply, ScriptedModel
from insrc.adapters.registry import ToolRegistry, _failure_message
from insrc.adapters.tool_service import ToolService, service_specs
from insrc.demo import demo_context
from insrc.domain.codec import ContractError
from insrc.domain.hashing import sha256_bytes
from insrc.durable.backup import audit
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.tool_server.docker import DockerEngine, ExecutionStopped, ExecutionUnknown, _Session
from insrc.tool_server.service import ToolServiceCore
from insrc.tool_server.worker import MAX_INPUT_PIXELS, MAX_PIXELS, OutputLimit, PythonWorker
from tests.test_tool_server import FakeEngine, configuration, execution, next_call, query
from tests.test_tool_server_engine import Process
from tests.test_tool_service import service_config


class ResetEngine(FakeEngine):
    """Trusted engine fixture; it cannot run submitted Python."""

    def __init__(self) -> None:
        super().__init__()
        self.reset: list[str] = []
        self.confirmed = True
        self.stop_next = True

    def execute(self, key: str, payload: dict[str, Any]) -> dict[str, Any]:
        result = super().execute(key, payload)
        if self.stop_next:
            self.stop_next = False
            raise ExecutionStopped("execution_timeout")
        return result

    def reset_session(self, key: str) -> None:
        if not self.confirmed:
            raise ExecutionUnknown("cleanup_unconfirmed")
        self.reset.append(key)


def test_confirmed_timeout_has_immutable_failure_and_next_call_only(tmp_path: Path) -> None:
    engine, request = ResetEngine(), execution()
    core = ToolServiceCore(configuration(tmp_path, session_recovery="confirmed-reset/v1"), engine)
    try:
        failed = core.execute(request)
        assert failed["status"] == "failed" and "deadline" in failed["text"]
        assert "variables/files have been discarded" in failed["text"]
        assert core.execute(request) == failed
        assert core.query(query(request))["text"] == failed["text"]
        assert len(engine.calls) == 1 and not engine.reset
        assert core.execute(next_call(request))["status"] == "succeeded"
        assert len(engine.calls) == 2 and len(engine.reset) == 1
        assert core.execute(request) == failed and len(engine.calls) == 2
    finally:
        core.close()


def test_transport_unknown_is_not_reclassified_without_cleanup_proof(tmp_path: Path) -> None:
    engine, request = ResetEngine(), execution()
    engine.fail, engine.confirmed = True, False
    core = ToolServiceCore(configuration(tmp_path, session_recovery="confirmed-reset/v1"), engine)
    try:
        with pytest.raises(ExecutionUnknown):
            core.execute(request)
        assert core.query(query(request))["status"] == "unknown"
        with pytest.raises(ExecutionUnknown, match="cleanup_unconfirmed"):
            core.execute(next_call(request))
        assert len(engine.calls) == 1
    finally:
        core.close()


def test_restart_resolves_abandoned_receipt_only_after_owned_cleanup(tmp_path: Path) -> None:
    config = configuration(tmp_path, session_recovery="confirmed-reset/v1")
    request, engine = execution(), ResetEngine()
    engine.fail = True
    core = ToolServiceCore(config, engine)
    with pytest.raises(ExecutionUnknown):
        core.execute(request)
    core.close()
    replacement = ResetEngine()
    replacement.stop_next = False
    reopened = ToolServiceCore(config, replacement)
    try:
        assert reopened.query(query(request))["status"] == "failed"
        assert reopened.execute(request)["status"] == "failed"
        assert not replacement.calls
        assert reopened.execute(next_call(request))["status"] == "succeeded"
        assert len(replacement.calls) == 1
    finally:
        reopened.close()


def test_failed_startup_cleanup_does_not_fabricate_failed_receipt(tmp_path: Path) -> None:
    config = configuration(tmp_path, session_recovery="confirmed-reset/v1")
    engine, request = ResetEngine(), execution()
    engine.fail = True
    core = ToolServiceCore(config, engine)
    with pytest.raises(ExecutionUnknown):
        core.execute(request)
    core.close()

    class Unavailable(ResetEngine):
        def start_owned(self, root: Path) -> None:
            raise ExecutionUnknown("startup_cleanup_unconfirmed")

    with pytest.raises(ExecutionUnknown, match="startup_cleanup"):
        ToolServiceCore(config, Unavailable())
    with sqlite3.connect(tmp_path / "receipts.sqlite") as db:
        assert db.execute("SELECT status FROM receipts").fetchall() == [("unknown",)]


@pytest.mark.parametrize("cause", ["restart", "eviction"])
def test_lost_successful_session_requires_notice_before_new_execution(
    tmp_path: Path, cause: str
) -> None:
    config = configuration(tmp_path, max_sessions=1, session_recovery="confirmed-reset/v1")
    request, engine = execution(), ResetEngine()
    engine.stop_next = False
    core = ToolServiceCore(config, engine)
    first = core.execute(request)
    if cause == "restart":
        core.close()
        engine = ResetEngine()
        engine.stop_next = False
        core = ToolServiceCore(config, engine)
    else:
        core.execute(execution())
    try:
        before = len(engine.calls)
        notice_request = next_call(request)
        notice = core.execute(notice_request)
        assert notice["status"] == "failed" and "fresh session" in notice["text"]
        assert core.execute(notice_request) == notice
        assert len(engine.calls) == before
        assert core.execute(next_call(request))["status"] == "succeeded"
        assert len(engine.calls) == before + 1
        assert core.execute(request) == first
    finally:
        core.close()


def test_service_policy_cannot_change_under_existing_receipts(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    core = ToolServiceCore(config, FakeEngine())
    core.close()
    with pytest.raises(ContractError, match="configuration changed"):
        ToolServiceCore(replace(config, session_recovery="confirmed-reset/v1"), ResetEngine())


@pytest.mark.parametrize("absent", [True, False])
def test_docker_dead_worker_requires_daemon_absence_even_when_rm_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, absent: bool
) -> None:
    engine = DockerEngine(configuration(tmp_path, session_recovery="confirmed-reset/v1"))
    engine.owned = True
    process = Process()
    process.killed = True
    reader = threading.Thread(target=lambda: None)
    reader.start()
    engine.sessions["key"] = _Session(cast(Any, process), "insrc-fixture", queue.Queue(), reader)
    commands: list[list[str]] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        commands.append(command)
        return subprocess.CompletedProcess(
            command, 0, b"still-present" if command[1] == "ps" and not absent else b"", b""
        )

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ExecutionStopped if absent else ExecutionUnknown):
        engine.execute("key", {"code": "not executed", "images": [], "tool": "zoom"})
    assert [c[1] for c in commands] == ["rm", "ps"]
    if absent:
        engine.reset_session("key")
        assert "key" not in engine.lost
    else:
        with pytest.raises(ContractError, match="not confirmed"):
            engine.reset_session("key")


def test_retired_lifetime_callback_cannot_close_replacement(tmp_path: Path) -> None:
    engine = DockerEngine(configuration(tmp_path))
    old = _Session(cast(Any, Process()), "old", queue.Queue(), threading.Thread())
    new = _Session(cast(Any, Process()), "new", queue.Queue(), threading.Thread())
    engine.sessions["key"] = new
    engine._close_session("key", expected=old)
    assert engine.sessions["key"] is new and not engine.lost


def test_failed_receipt_reaches_model_and_runtime_can_finish_without_replay(tmp_path: Path) -> None:
    engine = ResetEngine()
    core = ToolServiceCore(
        configuration(tmp_path / "service", session_recovery="confirmed-reset/v1"), engine
    )

    def transport(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=core.execute(json.loads(request.content)))

    try:
        with RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as store:
            cfg = service_config(deployment_id="test")
            backend = ToolService(store, cfg, transport=httpx.MockTransport(transport))
            registry = ToolRegistry(
                store, tuple((s, backend) for s in service_specs(("code_interpreter",), cfg))
            )
            context = replace(
                demo_context(),
                config=replace(demo_context().config, allowed_tools=("code_interpreter",)),
            )
            model = ScriptedModel(
                (
                    Reply(calls=(("code_interpreter", '{"code":"first"}'),)),
                    Reply(calls=(("code_interpreter", '{"code":"fresh"}'),)),
                    Reply(text="<answer>7</answer>"),
                )
            )
            state = asyncio.run(DurableRollout(context, store, model, registry).run())
            assert state.status == "completed" and state.executions == 2
            assert [c[1]["code"] for c in engine.calls] == ["first", "fresh"]
            assert "confirmed stopped" in model.states[1].messages[-1].text
            assert state.actions[0].calls[0].result is not None
            assert state.actions[0].calls[0].result.status.value == "failed"
            audit(store)
    finally:
        core.close()


def bare_worker() -> PythonWorker:
    worker = object.__new__(PythonWorker)
    worker.Image = Image
    worker.loaded_pixels = 0
    worker.image_map, worker.artifact_hashes, worker.names, worker.namespace = {}, {}, {}, {}
    worker.counters = {"original_image": 0, "tool_image": 0, "observation": 0}
    return worker


def image_entry(size: tuple[int, int]) -> dict[str, Any]:
    output = io.BytesIO()
    # A compressed, fixed 1-bit fixture uses little memory even above 16MP.
    Image.new("1", size).save(output, "PNG")
    raw = output.getvalue()
    return {
        "artifact_id": str(uuid4()),
        "sha256": sha256_bytes(raw),
        "data_base64": base64.b64encode(raw).decode(),
    }


def test_worker_accepts_large_source_without_relaxing_output_limit() -> None:
    worker = bare_worker()
    entry = image_entry((4100, 4100))
    worker.load_images([entry], "code_interpreter")
    assert worker.loaded_pixels > MAX_PIXELS
    assert worker.image_map[entry["artifact_id"]].size == (4100, 4100)
    with pytest.raises(OutputLimit, match="pixel limit"):
        worker.add_image(worker.image_map[entry["artifact_id"]])
    worker.load_images([entry], "code_interpreter")
    assert worker.loaded_pixels == 4100 * 4100


def test_worker_pixel_budget_is_cumulative_and_checks_before_decode() -> None:
    worker = bare_worker()
    worker.loaded_pixels = MAX_INPUT_PIXELS - 3
    entry = image_entry((2, 2))
    with pytest.raises(ValueError, match="dimensions"):
        worker.load_images([entry], "zoom")
    assert not worker.image_map and worker.loaded_pixels == MAX_INPUT_PIXELS - 3


def test_error_diagnostics_are_bounded_utf8_with_explicit_truncation() -> None:
    text = _failure_message("错误" * 3000)
    assert len(text.encode()) <= 4096 and text.endswith("[tool diagnostic truncated]")
    assert "错误" in text
    assert _failure_message(" ") == "Tool reported a known failure."
