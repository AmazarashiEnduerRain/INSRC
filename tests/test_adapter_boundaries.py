"""Real loopback HTTP, process death, legacy caches and resource/secret boundary regressions."""

import asyncio
import hashlib
import io
import json
import os
import sqlite3
import subprocess
import sys
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from insrc.adapters.application import adapter_limits
from insrc.adapters.fakes import SumModel
from insrc.adapters.images import decode, derivative, ingest_bytes
from insrc.adapters.registry import validate_arguments
from insrc.demo import demo_context
from insrc.domain.codec import ContractError, to_data, to_json
from insrc.domain.model_io import ModelStatus
from insrc.durable.backup import audit
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from tests.test_adapters import model_config, png, response, setup


def test_cli_uses_real_loopback_http_and_reopens_without_request(tmp_path: Path) -> None:
    requests: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            assert 0 < length <= 32 * 1024 * 1024
            assert self.path == "/v1/chat/completions"
            requests.append(json.loads(self.rfile.read(length)))
            body = json.dumps(response("<answer>red</answer>")).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    config = tmp_path / "adapter.toml"
    config.write_text(
        f"""[model]
base_url = "http://127.0.0.1:{server.server_port}/v1"
model = "loopback-fixture"
allow_loopback_http = true
api_key_env = "INSRC_TEST_CLI_AUTH" # pragma: allowlist secret - environment name only
[run]
allowed_tools = []
model_timeout_seconds = 5.0
tool_timeout_seconds = 1.0
""",
        encoding="utf-8",
    )
    image = tmp_path / "image.png"
    image.write_bytes(png())
    command = [
        sys.executable,
        "-I",
        "-m",
        "insrc",
        "run",
        "--config",
        str(config),
        "--store",
        str(tmp_path / "runtime"),
    ]
    environment = dict(os.environ, INSRC_TEST_CLI_AUTH="synthetic-loopback-fixture")
    try:
        first = subprocess.run(
            [*command, "--question", "What color?", "--image", str(image)],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert first.returncode == 0, first.stdout + first.stderr
        created = json.loads(first.stdout)
        second = subprocess.run(
            [*command, "--resume", created["run_id"]],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert second.returncode == 0 and json.loads(second.stdout) == created
        assert (
            len(requests) == 1 and requests[0]["messages"][-1]["content"][-1]["type"] == "image_url"
        )
        assert "synthetic-loopback-fixture" not in first.stdout + second.stdout
        with RuntimeStore(tmp_path / "runtime", adapter_limits()) as store:
            audit(store)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(3)


@pytest.mark.parametrize(
    "boundary,requests,status",
    [
        ("model_prepared", 0, "failed"),
        ("model_returned", 1, "failed"),
        ("proposal_stored", 1, "completed"),
    ],
)
def test_process_death_never_repeats_model_request(
    tmp_path: Path, boundary: str, requests: int, status: str
) -> None:
    worker = Path(__file__).with_name("adapter_crash_worker.py")
    root = tmp_path / "runtime"
    first = subprocess.run(
        [sys.executable, "-I", str(worker), str(root), boundary],
        capture_output=True,
        text=True,
        check=False,
    )
    assert first.returncode == 77, first.stderr
    second = subprocess.run(
        [sys.executable, "-I", str(worker), str(root), "none"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert second.returncode == 0 and json.loads(second.stdout)["status"] == status, second.stderr
    ledger = tmp_path / "model-calls.jsonl"
    assert (len(ledger.read_text().splitlines()) if ledger.exists() else 0) == requests
    with RuntimeStore(root, StoreLimits.fake()) as store:
        audit(store)


def test_old_v2_materialized_cache_rebuilds_from_unchanged_events(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        state = asyncio.run(
            DurableRollout(demo_context(), store, SumModel(), DurableFakeTools(store)).run()
        )
        events = tuple(to_json(event) for event in store.iter_events(state.context.run_id))
    legacy = to_data(state)
    legacy["schema_version"] = "insrc.runtime/v2"
    for action in legacy["actions"]:
        action["schema_version"] = "insrc.runtime/v2"
        for key in ("model_prepared", "model_prepared_event_id", "model_outcome"):
            del action[key]
    body = json.dumps(legacy, ensure_ascii=False, sort_keys=True)
    with sqlite3.connect(tmp_path / "runtime.sqlite") as db:
        db.execute(
            "UPDATE runs SET state=?, state_hash=?",
            (body, hashlib.sha256(body.encode()).hexdigest()),
        )
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        assert store.state(state.context.run_id) == state
        assert tuple(to_json(event) for event in store.iter_events(state.context.run_id)) == events
        audit(store)


def test_json_escaped_credential_echo_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "fixture-escaped-auth-value"  # noqa: S105 # pragma: allowlist secret - synthetic sentinel
    monkeypatch.setenv("INSRC_TEST_ESCAPED_AUTH", secret)
    document = json.dumps(response("<answer>" + secret + "</answer>"))
    escaped = document.replace(secret, "".join("\\u" + format(ord(char), "04x") for char in secret))
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        runtime, _, _ = setup(
            store,
            lambda _: httpx.Response(
                200, content=escaped, headers={"content-type": "application/json"}
            ),
            config=model_config(api_key_env="INSRC_TEST_ESCAPED_AUTH"),
        )
        state = asyncio.run(runtime.run())
        assert state.status == "failed" and secret not in to_json(state)


@pytest.mark.parametrize(
    "field,value", [("finish_reason", []), ("finish_reason", {}), ("index", False)]
)
def test_bad_provider_fields_keep_known_usage(tmp_path: Path, field: str, value: object) -> None:
    document = response()
    document["choices"][0][field] = value
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        runtime, _, _ = setup(store, lambda _: httpx.Response(200, json=document))
        state = asyncio.run(runtime.run())
        outcome = state.actions[0].model_outcome
        assert (
            outcome and outcome.status is ModelStatus.INVALID and outcome.usage.total_tokens == 46
        )


def test_image_count_refusal_happens_before_derivatives(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        runtime, registry, model = setup(store, lambda _: pytest.fail("image budget exceeded"))
        images = tuple(
            ingest_bytes(store.files, png(), run_id=runtime.context.run_id, action_id=None)
            for _ in range(17)
        )
        context = replace(runtime.context, input=replace(runtime.context.input, images=images))
        state = asyncio.run(DurableRollout(context, store, model, registry).run())
        assert state.actions[0].model_prepared is None
        assert (
            state.actions[0].model_outcome
            and state.actions[0].model_outcome.status is ModelStatus.PREFLIGHT_ERROR
        )
        assert not tuple(store.files.orphan_paths({ref.sha256 for ref in images}))


def test_exif_orientation_and_metadata_are_removed_from_model_derivative(tmp_path: Path) -> None:
    with Image.new("RGB", (100, 50), "red") as image:
        exif = Image.Exif()
        exif[274] = 6
        exif[270] = "PRIVATE_IMAGE_METADATA"
        source = io.BytesIO()
        image.save(source, "JPEG", exif=exif)
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        runtime, _, _ = setup(store, lambda _: httpx.Response(200, json=response()))
        ref = ingest_bytes(
            store.files, source.getvalue(), run_id=runtime.context.run_id, action_id=None
        )
        transformed = derivative(store.files, ref, action_id=runtime.context.run_id)
        with store.files.open_verified(transformed.processed) as stream:
            data = stream.read()
        decoded, _, size = decode(data)
        try:
            assert size[0] < size[1] and "exif" not in decoded.info
        finally:
            decoded.close()
        assert (
            b"PRIVATE_IMAGE_METADATA" not in data and b"PRIVATE_IMAGE_METADATA" in source.getvalue()
        )


def test_nested_schema_validation_rejects_unknown_and_wrong_types() -> None:
    schema = {
        "type": "array",
        "maxItems": 2,
        "items": {
            "type": "object",
            "required": ["label"],
            "properties": {"label": {"type": "string", "maxLength": 4, "enum": ["red", "blue"]}},
            "additionalProperties": False,
        },
    }
    validate_arguments([{"label": "red"}], schema)
    for value in [
        [{"label": "green"}],
        [{"label": True}],
        [{"label": "red", "extra": 1}],
        [{"label": "red"}] * 3,
    ]:
        with pytest.raises(ContractError):
            validate_arguments(value, schema)
