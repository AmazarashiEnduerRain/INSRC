"""Verify an explicitly configured isolated tool HTTP service, without host exec."""

import argparse
import base64
import io
import json
import sys
from contextlib import closing
from pathlib import Path
from typing import Any, cast
from uuid import UUID, uuid5

import httpx
from PIL import Image

from insrc.adapters.config import load_config
from insrc.adapters.http import credential
from insrc.adapters.tool_service import ToolServiceConfig
from insrc.domain.codec import json_bytes, require, strict_json, to_data
from insrc.domain.hashing import sha256_bytes
from insrc.durable.storage_support import StoreOwner, safe_path
from insrc.files import write_once
from insrc.tool_server.config import ServerConfig
from insrc.tool_server.service import identity, validate_execution

try:
    from scripts.verify_python_tools import fixture_image, image_entry, query, request
except ModuleNotFoundError:  # Direct invocation puts scripts itself on sys.path.
    from verify_python_tools import (  # type: ignore[no-redef,import-not-found]
        fixture_image,
        image_entry,
        query,
        request,
    )

VERSION = "insrc.tool-http-verification/v1"
MAX_DOCUMENT = 1024 * 1024


class ProbeFailure(RuntimeError):
    """Only fixed diagnostic identifiers are exposed in the public report."""


def document(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        raw = stream.read(MAX_DOCUMENT + 1)
    require(len(raw) <= MAX_DOCUMENT, "Probe document size")
    value = strict_json(raw.decode(), MAX_DOCUMENT)
    require(type(value) is dict, "Probe document object")
    return cast(dict[str, Any], value)


def validate_endpoint(server: ServerConfig, tools: ToolServiceConfig) -> str:
    host = "[::1]" if server.host == "::1" else server.host
    expected = f"http://{host}:{server.port}"
    require(tools.base_url.rstrip("/") == expected, "Tool and server endpoint mismatch")
    require(tools.deployment_id == server.deployment_id, "Tool deployment mismatch")
    require(tools.api_key_env == server.api_key_env, "Tool credential reference mismatch")
    require(
        tools.sandbox_attested and tools.allow_loopback_http, "Isolated loopback service required"
    )
    require(
        server.session_mode == "per_tool" and server.max_sessions >= 2, "Two tool sessions required"
    )
    return expected


class HTTPVerification:
    """Persist requests before send; uncertain attempts can only be queried on resume."""

    def __init__(
        self,
        server: ServerConfig,
        tools: ToolServiceConfig,
        state: Path,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.server, self.tools, self.state = server, tools, state
        self.base_url = validate_endpoint(server, tools)
        self.token = credential(tools.api_key_env)
        require(self.token is not None, "Tool credential required")
        self.transport = transport
        self.checks: dict[str, bool] = {}
        self.exchanges: list[dict[str, Any]] = []
        self.outputs: dict[str, Any] = {}

    def check(self, name: str, condition: bool) -> None:
        self.checks[name] = bool(condition)
        if not condition:
            raise ProbeFailure(name)

    def save(self, name: str, value: dict[str, Any]) -> None:
        write_once(safe_path(self.state, self.state / name), json_bytes(value))

    def read(self, name: str) -> dict[str, Any] | None:
        path = safe_path(self.state, self.state / name)
        return document(path) if path.exists() else None

    def post(
        self, client: httpx.Client, route: str, payload: dict[str, Any], *, auth: str = "valid"
    ) -> tuple[int, dict[str, Any]]:
        headers = {}
        if auth != "missing":
            headers["Authorization"] = "Bearer " + (
                str(self.token) if auth == "valid" else "invalid-verification-credential"
            )
        entry: dict[str, Any] = {
            "route": route,
            "auth": auth,
            "call_id": payload.get("call_id"),
            "request_sha256": sha256_bytes(json_bytes(payload)),
            "http_status": None,
        }
        self.exchanges.append(entry)
        try:
            with client.stream(
                "POST", self.base_url + route, json=payload, headers=headers
            ) as response:
                entry["http_status"] = response.status_code
                chunks = bytearray()
                for chunk in response.iter_bytes():
                    chunks.extend(chunk)
                    if len(chunks) > MAX_DOCUMENT:
                        raise ProbeFailure("response_size_limit")
                value = strict_json(bytes(chunks).decode(), MAX_DOCUMENT)
                if type(value) is not dict:
                    raise ProbeFailure("response_shape")
                return response.status_code, cast(dict[str, Any], value)
        except httpx.HTTPError:
            # The local send marker remains. Never guess whether execution reached the worker.
            raise ProbeFailure("http_result_unknown_query_same_state") from None

    def receipt(
        self, client: httpx.Client, item: dict[str, Any], *, execute: bool
    ) -> dict[str, Any]:
        payload = item if execute else query(item)
        route = "/execute" if execute else "/query"
        status, body = self.post(client, route, payload)
        self.check("http_200" + route, status == 200)
        expected = identity(payload, self.server.deployment_id, query=not execute)
        self.check("receipt_identity" + route, all(body.get(k) == v for k, v in expected.items()))
        if not execute:
            self.check("query_identity", body.get("query_id") == payload["query_id"])
            body = {key: value for key, value in body.items() if key != "query_id"}
        self.check(
            "receipt_status", body.get("status") in {"unknown", "pending", "succeeded", "failed"}
        )
        return body

    def item(
        self,
        name: str,
        code: str,
        previous: dict[str, Any] | None = None,
        *,
        tool: str = "code_interpreter",
        images: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        value = self.read(name + "-request.json")
        if value is None:
            value = request(self.server, code, previous, tool=tool, images=images)
            self.save(name + "-request.json", value)
        identity(value, self.server.deployment_id, query=False)
        validate_execution(value)
        self.check(
            name + "_request_bound",
            value["arguments"] == {"code": code}
            and value["tool"] == tool
            and value["images"] == (images or []),
        )
        if previous:
            self.check(
                name + "_session_bound",
                all(
                    value[k] == previous[k]
                    for k in ("store_id", "generation", "run_id", "session_ref")
                ),
            )
        return value

    def run_step(self, client: httpx.Client, name: str, item: dict[str, Any]) -> dict[str, Any]:
        saved = self.read(name + "-result.json")
        observed = self.receipt(client, item, execute=False)
        if saved is not None:
            self.check(name + "_saved_receipt", observed == saved)
        elif observed["status"] in {"succeeded", "failed"}:
            self.save(name + "-result.json", observed)
        elif self.read(name + "-sent.json") is not None or observed["status"] == "pending":
            raise ProbeFailure(name + "_unresolved_query_only")
        else:
            self.save(name + "-sent.json", {"request_sha256": sha256_bytes(json_bytes(item))})
            observed = self.receipt(client, item, execute=True)
            if observed["status"] not in {"succeeded", "failed"}:
                raise ProbeFailure(name + "_unresolved_query_only")
            self.save(name + "-result.json", observed)
        self.check(name + "_succeeded", observed["status"] == "succeeded")
        self.outputs[name] = {
            "call_id": item["call_id"],
            "attempt_id": item["attempt_id"],
            "status": observed["status"],
            "response_sha256": sha256_bytes(json_bytes(observed)),
            "image_count": len(observed.get("images", [])),
        }
        return observed

    def history(
        self, item: dict[str, Any], output: dict[str, Any], producer: str
    ) -> dict[str, Any]:
        self.check(producer + "_image_count", len(output.get("images", [])) == 1)
        data = base64.b64decode(output["images"][0]["data_base64"], validate=True)
        result = image_entry(data, producer)
        result["artifact_id"] = str(uuid5(UUID(item["run_id"]), "http-probe/" + producer))
        with Image.open(io.BytesIO(data)) as image:
            self.check(
                producer + "_image_pixels",
                image.size == ((4, 4) if producer == "code_interpreter" else (6, 6))
                and image.getpixel((0, 0)) == (0, 255, 0),
            )
        return result

    def run(self) -> dict[str, Any]:
        error = None
        try:
            with closing(StoreOwner(self.state)) as owner:
                self.state = owner.root
                binding = {
                    "version": VERSION,
                    "endpoint": self.base_url,
                    "server_sha256": sha256_bytes(json_bytes(to_data(self.server))),
                }
                self.save("binding.json", binding)
                inputs = self.read("input-images.json")
                if inputs is None:
                    inputs = {"images": [fixture_image(8, "red"), fixture_image(5, "blue")]}
                    self.save("input-images.json", inputs)
                images = inputs["images"]
                first = self.item(
                    "initial",
                    "counter = 40\nprint(counter)\ndisplay(original_image.crop((0, 0, 4, 4)))",
                    images=images,
                )
                with httpx.Client(
                    transport=self.transport,
                    timeout=self.server.execution_seconds + 15,
                    follow_redirects=False,
                    trust_env=False,
                ) as client:
                    for auth in ("missing", "invalid"):
                        status, _ = self.post(client, "/query", query(first), auth=auth)
                        self.check(auth + "_auth_rejected", status == 401)
                    initial = self.run_step(client, "initial", first)
                    self.check("initial_value", initial.get("text", "").strip() == "40")
                    code_image = self.history(first, initial, "code_interpreter")
                    mutation = self.item("mutation", "counter += 1\nprint(counter)", first)
                    mutated = self.run_step(client, "mutation", mutation)
                    self.check("persistent_counter", mutated.get("text", "").strip() == "41")
                    replay = self.read("mutation-replay.json")
                    if replay is None:
                        replay = self.receipt(client, mutation, execute=True)
                        self.check("replay_receipt_unchanged", replay == mutated)
                        self.save("mutation-replay.json", replay)
                    self.check("replay_receipt_unchanged", replay == mutated)
                    checked = self.run_step(
                        client, "counter", self.item("counter", "print(counter)", first)
                    )
                    self.check("replay_not_reexecuted", checked.get("text", "").strip() == "41")
                    zoom = self.item(
                        "zoom",
                        "assert 'counter' not in globals()\nassert tool_image_1.size == (4, 4)\nassert original_image_1.size == (5, 5)\ndisplay(tool_image_1.resize((6, 6)))",
                        first,
                        tool="zoom",
                        images=[*images, code_image],
                    )
                    zoomed = self.run_step(client, "zoom", zoom)
                    zoom_image = self.history(first, zoomed, "zoom")
                    final = self.item(
                        "aliases",
                        "assert counter == 41\nassert observation_1.size == (6, 6)\nassert tool_image_1.size == (4, 4)\nprint('aliases-ok')",
                        first,
                        images=[*images, code_image, zoom_image],
                    )
                    result = self.run_step(client, "aliases", final)
                    self.check(
                        "cross_tool_history_aliases", result.get("text", "").strip() == "aliases-ok"
                    )
        except ProbeFailure as failure:
            error = str(failure)
        except Exception:
            error = "verification_local_or_protocol_error"
        return {
            "schema_version": VERSION,
            "success": error is None,
            "error": error,
            "deployment_id": self.server.deployment_id,
            "endpoint": self.base_url,
            "external_model_calls": 0,
            "submitted_code_host_execution": False,
            "docker_isolation_verified_here": False,
            "checks": self.checks,
            "exchanges": self.exchanges,
            "executions": self.outputs,
            "recovery": "Keep this state directory. Unknown sends are queried, never assigned new IDs.",
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-config", required=True, type=Path)
    parser.add_argument("--actor-config", required=True, type=Path)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        # The server's state path belongs to its host (e.g. WSL), not this HTTP client.
        server = ServerConfig(**document(args.server_config))
        actor = load_config(args.actor_config)
        if actor.tools is None:
            raise ProbeFailure("actor_tool_service_required")
        result = HTTPVerification(server, actor.tools, args.state).run()
    except Exception:
        result = {
            "schema_version": VERSION,
            "success": False,
            "error": "verification_configuration_invalid",
            "external_model_calls": 0,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(json_bytes(result) + b"\n")
    print(json.dumps({key: result[key] for key in ("schema_version", "success", "error")}))
    return 0 if result["success"] else 2


if __name__ == "__main__":
    sys.exit(main())
