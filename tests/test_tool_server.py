"""Host tests use a fake engine; submitted Python is executed only in real containers."""

import base64
import copy
import http.client
import importlib
import inspect
import io
import json
import socket
import sqlite3
import threading
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4, uuid5

import pytest
from PIL import Image

from insrc.domain.codec import ContractError
from insrc.domain.hashing import sha256_bytes
from insrc.durable.storage_support import StoreError, StoreOwner
from insrc.tool_server.config import ServerConfig
from insrc.tool_server.docker import ExecutionUnknown, container_command
from insrc.tool_server.http import ToolHTTPServer
from insrc.tool_server.service import ToolServiceCore
from insrc.tool_server.worker import BoundedText, OutputLimit, PythonWorker


class FakeEngine:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.closed: list[str] = []
        self.output: dict[str, Any] = {"status": "succeeded", "text": "7", "images": []}
        self.fail = False

    def start_owned(self, root: Path) -> None:
        pass

    def execute(self, key: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((key, payload))
        if self.fail:
            raise ExecutionUnknown("fixture")
        return self.output

    def close_session(self, key: str) -> None:
        self.closed.append(key)

    def close(self) -> None:
        pass


def configuration(path: Path, **values: Any) -> ServerConfig:
    return ServerConfig(
        **{
            "deployment_id": "test",
            "state_dir": str(path),
            "image_id": "sha256:" + "a" * 64,
            **values,
        }
    )


def execution(*, v2: bool = True) -> dict[str, Any]:
    run, store, generation = uuid4(), uuid4(), uuid4()
    result: dict[str, Any] = {
        "protocol": "insrc.tools/v2" if v2 else "insrc.tools/v1",
        "deployment_id": "test",
        "run_id": str(run),
        "call_id": str(uuid4()),
        "attempt_id": str(uuid4()),
        "input_sha256": "b" * 64,
        "session_ref": str(
            uuid5(store, f"{generation}/{run}/sandbox/session/v2")
            if v2
            else uuid5(run, "sandbox/session/v1")
        ),
        "tool": "code_interpreter",
        "arguments": {"code": "print(7)"},
        "commit_event_id": str(uuid4()),
        "start_event_id": str(uuid4()),
        "images": [],
    }
    if v2:
        result.update(store_id=str(store), generation=str(generation))
    return result


def query(request: dict[str, Any]) -> dict[str, Any]:
    omitted = {"tool", "arguments", "commit_event_id", "start_event_id", "images"}
    return {**{k: v for k, v in request.items() if k not in omitted}, "query_id": str(uuid4())}


def next_call(request: dict[str, Any], **values: Any) -> dict[str, Any]:
    return {**request, "call_id": str(uuid4()), "attempt_id": str(uuid4()), **values}


@pytest.mark.parametrize("v2", [False, True])
def test_receipt_exact_replay_query_and_identity_binding(tmp_path: Path, v2: bool) -> None:
    engine, request = FakeEngine(), execution(v2=v2)
    core = ToolServiceCore(configuration(tmp_path), engine)
    try:
        assert core.query(query(request))["status"] == "unknown"
        first = core.execute(request)
        assert core.execute(request) == first
        assert core.query(query(request))["text"] == "7"
        assert len(engine.calls) == 1
        for change in (
            {"arguments": {"code": "different"}},
            {"input_sha256": "c" * 64},
            {"start_event_id": str(uuid4())},
        ):
            with pytest.raises(ContractError, match="Changed execution"):
                core.execute({**request, **change})
        assert len(engine.calls) == 1
        with pytest.raises(ContractError, match="Changed query"):
            core.query({**query(request), "input_sha256": "d" * 64})
    finally:
        core.close()


def test_restart_retains_receipts_but_cannot_recreate_old_session(tmp_path: Path) -> None:
    config, request, engine = configuration(tmp_path), execution(), FakeEngine()
    core = ToolServiceCore(config, engine)
    first = core.execute(request)
    core.close()
    replacement = FakeEngine()
    reopened = ToolServiceCore(config, replacement)
    try:
        assert reopened.execute(request) == first
        assert reopened.execute(next_call(request))["status"] == "unknown"
        assert replacement.calls == []
        assert reopened.execute(execution())["status"] == "succeeded"
    finally:
        reopened.close()


@pytest.mark.parametrize("mode,equal", [("shared", True), ("per_tool", False)])
def test_session_namespace_separates_tools_by_policy(
    tmp_path: Path, mode: str, equal: bool
) -> None:
    engine, request = FakeEngine(), execution()
    core = ToolServiceCore(configuration(tmp_path, session_mode=mode), engine)
    try:
        core.execute(request)
        core.execute(next_call(request, tool="zoom"))
        assert (engine.calls[0][0] == engine.calls[1][0]) is equal
    finally:
        core.close()


def test_exception_and_malformed_output_mark_unknown_and_invalidate(tmp_path: Path) -> None:
    engine, request = FakeEngine(), execution()
    engine.fail = True
    core = ToolServiceCore(configuration(tmp_path), engine)
    try:
        with pytest.raises(ExecutionUnknown):
            core.execute(request)
        assert core.query(query(request))["status"] == "unknown"
        assert core.execute(request)["status"] == "unknown"
        assert core.execute(next_call(request))["status"] == "unknown"
        assert len(engine.calls) == 1 and len(engine.closed) == 1
        engine.fail = False
        engine.output = {"status": "succeeded", "text": "", "images": [{"data_base64": "bad"}]}
        malformed = execution()
        with pytest.raises(ValueError):
            core.execute(malformed)
        assert core.query(query(malformed))["status"] == "unknown"
        assert len(engine.closed) == 2
    finally:
        core.close()


def test_pending_query_never_executes_and_duplicate_never_restarts(tmp_path: Path) -> None:
    engine, request = FakeEngine(), execution()
    entered, release = threading.Event(), threading.Event()
    original = engine.execute

    def waiting(key: str, payload: dict[str, Any]) -> dict[str, Any]:
        entered.set()
        assert release.wait(3)
        return original(key, payload)

    engine.execute = waiting  # type: ignore[method-assign]
    core = ToolServiceCore(configuration(tmp_path), engine)
    thread = threading.Thread(target=core.execute, args=(request,))
    try:
        thread.start()
        assert entered.wait(3)
        assert core.query(query(request))["status"] == "pending"
        assert core.execute(request)["status"] == "pending"
        assert engine.calls == []
        release.set()
        thread.join(3)
        assert not thread.is_alive() and len(engine.calls) == 1
    finally:
        release.set()
        thread.join(3)
        core.close()


def test_capacity_evicts_idle_session_without_recreating_it(tmp_path: Path) -> None:
    engine, old, new = FakeEngine(), execution(), execution()
    core = ToolServiceCore(configuration(tmp_path, max_sessions=1), engine)
    try:
        core.execute(old)
        core.execute(new)
        assert len(engine.closed) == 1
        assert core.execute(next_call(old))["status"] == "unknown"
        assert len(engine.calls) == 2
    finally:
        core.close()


def test_deployment_owner_lock_is_acquired_before_engine_cleanup(tmp_path: Path) -> None:
    engine = FakeEngine()
    observed: list[bool] = []

    def owned(root: Path) -> None:
        with pytest.raises(StoreError, match="owner_busy"):
            StoreOwner(root)
        observed.append(True)

    engine.start_owned = owned  # type: ignore[method-assign]
    core = ToolServiceCore(configuration(tmp_path), engine)
    core.close()
    assert observed == [True]


def test_receipt_commit_failure_cannot_return_success_or_continue_execution(tmp_path: Path) -> None:
    engine, request = FakeEngine(), execution()
    core = ToolServiceCore(configuration(tmp_path), engine)
    core.db.execute(
        "CREATE TRIGGER fail_receipt BEFORE UPDATE ON receipts BEGIN SELECT RAISE(ABORT,'fixture'); END"
    )
    try:
        with pytest.raises(sqlite3.Error):
            core.execute(request)
        assert core.failed and not core.busy and len(engine.closed) == 1
        assert core.query(query(request))["status"] == "unknown"
        with pytest.raises(ContractError, match="persistence unavailable"):
            core.execute(next_call(request))
        assert len(engine.calls) == 1
    finally:
        core.close()


def test_untrusted_input_and_changed_deployment_rejected(tmp_path: Path) -> None:
    engine, request, config = FakeEngine(), execution(), configuration(tmp_path)
    core = ToolServiceCore(config, engine)
    try:
        for change in (
            {"tool": "shell"},
            {"arguments": {"code": "x", "cwd": "C:/"}},
            {"session_ref": str(uuid4())},
            {"extra": "bad"},
        ):
            with pytest.raises(ContractError):
                core.execute({**request, **change})
        bad = copy.deepcopy(request)
        bad["images"] = [
            {
                "artifact_id": str(uuid4()),
                "media_type": "image/png",
                "sha256": "0" * 64,
                "data_base64": base64.b64encode(b"image").decode(),
            }
        ]
        with pytest.raises(ContractError, match="content hash"):
            core.execute(bad)
        assert not engine.calls
    finally:
        core.close()
    with pytest.raises(ContractError, match="configuration changed"):
        ToolServiceCore(replace(config, image_id="sha256:" + "f" * 64), FakeEngine())


def test_image_provenance_passes_unchanged_and_output_limits(tmp_path: Path) -> None:
    engine, request = FakeEngine(), execution()
    image = {
        "artifact_id": str(uuid4()),
        "media_type": "image/png",
        "sha256": sha256_bytes(b"image"),
        "data_base64": base64.b64encode(b"image").decode(),
        "origin": "tool",
        "producer_tool": "zoom",
    }
    request["images"] = [image]
    core = ToolServiceCore(configuration(tmp_path), engine)
    try:
        core.execute(request)
        assert engine.calls[0][1]["images"] == [image]
        engine.output = {"status": "succeeded", "text": "界" * 65536, "images": []}
        with pytest.raises(ContractError, match="text limit"):
            core.execute(next_call(request))
    finally:
        core.close()


def test_container_command_has_no_host_mounts_or_credentials(tmp_path: Path) -> None:
    config = configuration(tmp_path, cpus=None, cpu_seconds=120)
    argv = container_command(config, "insrc-python-test")
    for flag, value in (
        ("--network", "none"),
        ("--cap-drop", "ALL"),
        ("--user", "65532:65532"),
        ("--security-opt", "no-new-privileges:true"),
    ):
        assert argv[argv.index(flag) + 1] == value
    assert "--read-only" in argv and "cpu=120:120" in argv
    assert not {"--volume", "-v", "--mount", "--env", "-e", "--privileged", "--cpus"} & set(argv)
    assert config.image_id in argv
    with pytest.raises(ContractError, match="Immutable"):
        replace(config, image_id="python:latest")
    with pytest.raises(ContractError, match="loopback"):
        replace(config, host="0.0.0.0")  # noqa: S104 - validates rejection, never binds


def test_stdout_capture_is_bounded_without_running_model_code() -> None:
    output = BoundedText()
    output.write("界" * 100)
    with pytest.raises(OutputLimit):
        output.write("x" * 65536)
    assert len(output.value().encode()) <= 65536


def test_matplotlib_lazy_backend_can_assign_show_signature_on_each_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Numerical packages are mocked. Only a fixed empty fixture is compiled here;
    # real/model-generated Python remains exclusive to the isolated container.
    class FixtureImage:
        pass

    pyplot = SimpleNamespace(show=lambda: None, close=lambda *_args: None)

    def lazy_backend() -> list[int]:
        # Matplotlib 3.10.6 does this when its backend is first selected.
        pyplot.show.__signature__ = inspect.Signature()
        return []

    pyplot.get_fignums = lazy_backend
    modules = {
        "PIL.Image": SimpleNamespace(Image=FixtureImage, DecompressionBombWarning=UserWarning),
        "numpy": SimpleNamespace(),
        "matplotlib": SimpleNamespace(use=lambda _backend: None),
        "matplotlib.pyplot": pyplot,
        "sympy": SimpleNamespace(),
    }
    with monkeypatch.context() as patch, warnings.catch_warnings():
        patch.setattr(importlib, "import_module", lambda name: modules[name])
        worker = PythonWorker()
    lazy_backend()  # The constructor must install a writable function.
    monkeypatch.setattr(worker, "saved_images", lambda: None)
    for _ in range(2):
        # execute() reinstalls the hook each turn, which must stay writable too.
        result = worker.execute({"tool": "code_interpreter", "images": [], "code": ""})
        assert result == {"status": "succeeded", "text": "", "images": []}


@pytest.mark.parametrize("tool", ["code_interpreter", "zoom"])
def test_xskill_image_aliases_follow_producer_across_both_tools(tool: str) -> None:
    # Only load fixed fixture images; do not import numerical runtimes or execute
    # submitted source in the host test process.
    worker = object.__new__(PythonWorker)
    worker.Image = Image
    worker.loaded_pixels = 0
    worker.image_map, worker.artifact_hashes, worker.names, worker.namespace = {}, {}, {}, {}
    worker.counters = {"original_image": 0, "tool_image": 0, "observation": 0}
    stream = io.BytesIO()
    Image.new("RGB", (2, 2), "red").save(stream, format="PNG")
    data = stream.getvalue()

    def entry(origin: str, producer: str | None = None) -> dict[str, Any]:
        return {
            "artifact_id": str(uuid4()),
            "data_base64": base64.b64encode(data).decode(),
            "sha256": sha256_bytes(data),
            "origin": origin,
            "producer_tool": producer,
        }

    original, code, zoom = entry("input"), entry("tool", "code_interpreter"), entry("tool", "zoom")
    second = entry("input")
    worker.load_images([original, second], tool)
    worker.load_images([original, second, code], tool)
    worker.load_images([original, second, code, zoom], tool)
    assert worker.image_map["original_image"] is worker.image_map[original["artifact_id"]]
    assert worker.image_map["original_image_1"] is worker.image_map[second["artifact_id"]]
    assert worker.image_map["tool_image_1"] is worker.image_map[code["artifact_id"]]
    assert worker.image_map["observation_1"] is worker.image_map[zoom["artifact_id"]]
    assert worker.counters == {"original_image": 2, "tool_image": 1, "observation": 1}


def test_http_authentication_and_receipt_reconciliation(tmp_path: Path) -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    engine, request = FakeEngine(), execution()
    core = ToolServiceCore(configuration(tmp_path, port=port), engine)
    token = "local-test-fixture-token-32-characters"  # noqa: S105 - fixture only
    server = ToolHTTPServer(core, token)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()

    def post(path: str, body: object, authenticated: bool = True) -> tuple[int, dict[str, Any]]:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        try:
            headers = {"Content-Type": "application/json"}
            if authenticated:
                headers["Authorization"] = "Bearer " + token
            connection.request("POST", path, json.dumps(body), headers)
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    try:
        assert post("/execute", request, False)[0] == 401
        assert post("/execute", {"malformed": True})[0] == 400
        assert post("/execute", request)[1]["status"] == "succeeded"
        assert post("/query", query(request))[1]["text"] == "7"
        assert len(engine.calls) == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(3)
        core.close()
