"""HTTP probe recovery uses mock transport and fake engine, never submitted host code."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
from scripts.verify_python_tools import fixture_image
from scripts.verify_tool_service_http import HTTPVerification, validate_endpoint

from insrc.adapters.tool_service import ToolServiceConfig
from insrc.domain.codec import ContractError
from insrc.tool_server.docker import ExecutionUnknown
from insrc.tool_server.service import ToolServiceCore, identity
from tests.test_tool_server import FakeEngine, configuration


class ProbeEngine(FakeEngine):
    """Fixed responses model worker behavior without evaluating source strings."""

    def __init__(self) -> None:
        super().__init__()
        self.counter = 0

    def execute(self, key: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((key, payload))
        if self.fail:
            raise ExecutionUnknown("fixture")
        code = payload["code"]
        images = []
        if code.startswith("counter = 40"):
            self.counter = 40
            text = "40\n"
            images = [{"data_base64": fixture_image(4, "red")["data_base64"]}]
        elif code.startswith("counter += 1"):
            self.counter += 1
            text = str(self.counter) + "\n"
        elif code == "print(counter)":
            text = str(self.counter) + "\n"
        elif payload["tool"] == "zoom":
            assert len(payload["images"]) == 3
            assert payload["images"][-1]["producer_tool"] == "code_interpreter"
            images = [{"data_base64": fixture_image(6, "red")["data_base64"]}]
            text = ""
        else:
            assert len(payload["images"]) == 4
            assert payload["images"][-1]["producer_tool"] == "zoom"
            text = "aliases-ok\n"
        return {"status": "succeeded", "text": text, "images": images}


class Fixture:
    def __init__(self, path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INSRC_HTTP_PROBE_TEST_KEY", "local-fixture-value")
        self.server = configuration(
            path / "service",
            port=8092,
            api_key_env="INSRC_HTTP_PROBE_TEST_KEY",  # pragma: allowlist secret - environment variable name only
        )
        self.tools = ToolServiceConfig(
            base_url="http://127.0.0.1:8092",
            api_key_env=self.server.api_key_env,
            allow_loopback_http=True,
            sandbox_attested=True,
            deployment_id="test",
        )
        self.engine = ProbeEngine()
        self.core = ToolServiceCore(self.server, self.engine)
        self.state = path / "probe"
        self.lose_response = False
        self.foreign_receipt = False
        self.reflect_error = False
        self.received: list[tuple[str, dict[str, Any]]] = []

    def handle(self, req: httpx.Request) -> httpx.Response:
        if req.headers.get("Authorization") != "Bearer local-fixture-value":
            return httpx.Response(401, json={"error": "authentication_required"})
        body = json.loads(req.content)
        self.received.append((req.url.path, body))
        if self.reflect_error:
            return httpx.Response(503, json={"error": "local-fixture-value"})
        if req.url.path == "/query":
            result = self.core.query(body)
        else:
            try:
                result = self.core.execute(body)
            except ExecutionUnknown:
                result = {**identity(body, "test", query=False), "status": "unknown"}
            if self.lose_response:
                self.lose_response = False
                raise httpx.ReadError("potential sensitive response", request=req)
        if self.foreign_receipt:
            result["deployment_id"] = "other-service"
        return httpx.Response(200, json=result)

    def run(self) -> dict[str, Any]:
        return HTTPVerification(
            self.server, self.tools, self.state, transport=httpx.MockTransport(self.handle)
        ).run()


def test_probe_receipts_replay_aliases_and_cached_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = Fixture(tmp_path, monkeypatch)
    try:
        first = fixture.run()
        assert first["success"], first
        assert len(fixture.engine.calls) == 5 and fixture.engine.counter == 41
        assert first["checks"]["replay_not_reexecuted"]
        assert first["checks"]["cross_tool_history_aliases"]
        assert first["checks"]["missing_auth_rejected"]
        assert first["checks"]["invalid_auth_rejected"]
        original_ids = [
            payload["call_id"] for route, payload in fixture.received if route == "/execute"
        ]
        fixture.received.clear()
        resumed = fixture.run()
        assert resumed["success"], resumed
        assert len(fixture.engine.calls) == 5 and fixture.engine.counter == 41
        assert all(route == "/query" for route, _ in fixture.received)
        assert len(set(original_ids)) == 5
        assert "local-fixture-value" not in json.dumps(resumed)
    finally:
        fixture.core.close()


def test_probe_lost_response_recovers_exact_receipt_without_reexecution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = Fixture(tmp_path, monkeypatch)
    try:
        fixture.lose_response = True
        first = fixture.run()
        assert first["error"] == "http_result_unknown_query_same_state"
        assert len(fixture.engine.calls) == 1
        initial_id = next(
            payload["call_id"] for route, payload in fixture.received if route == "/execute"
        )
        second = fixture.run()
        assert second["success"], second
        assert len(fixture.engine.calls) == 5
        assert (
            sum(
                route == "/execute" and payload["call_id"] == initial_id
                for route, payload in fixture.received
            )
            == 1
        )
    finally:
        fixture.core.close()


def test_unknown_execution_resume_does_not_create_new_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = Fixture(tmp_path, monkeypatch)
    try:
        fixture.engine.fail = True
        first = fixture.run()
        assert first["error"] == "initial_unresolved_query_only"
        assert len(fixture.engine.calls) == 1
        fixture.engine.fail = False
        fixture.received.clear()
        second = fixture.run()
        assert second["error"] == "initial_unresolved_query_only"
        assert len(fixture.engine.calls) == 1
        assert all(route == "/query" for route, _ in fixture.received)
    finally:
        fixture.core.close()


@pytest.mark.parametrize("fault", ["foreign_receipt", "reflect_error"])
def test_foreign_or_failed_receipt_is_rejected_without_disclosing_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    fixture = Fixture(tmp_path, monkeypatch)
    try:
        setattr(fixture, fault, True)
        result = fixture.run()
        assert not result["success"] and not fixture.engine.calls
        assert "local-fixture-value" not in json.dumps(result)
    finally:
        fixture.core.close()


def test_changed_deployment_or_endpoint_cannot_rebind_existing_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = Fixture(tmp_path, monkeypatch)
    try:
        assert fixture.run()["success"]
        server = replace(fixture.server, deployment_id="new")
        tools = replace(fixture.tools, deployment_id="new")
        result = HTTPVerification(
            server, tools, fixture.state, transport=httpx.MockTransport(fixture.handle)
        ).run()
        assert not result["success"] and len(fixture.engine.calls) == 5
        for changed in (
            replace(fixture.tools, base_url="http://127.0.0.1:8091"),
            replace(fixture.tools, deployment_id="foreign"),
        ):
            with pytest.raises(ContractError):
                validate_endpoint(fixture.server, changed)
    finally:
        fixture.core.close()
