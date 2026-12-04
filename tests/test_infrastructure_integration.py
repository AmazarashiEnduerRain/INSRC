"""Versioned prompt, image provenance, resume guidance and durable transport telemetry."""

import asyncio
import io
import json
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from PIL import Image

from insrc.adapters.application import adapter_limits
from insrc.adapters.http import MODEL_RETRY
from insrc.adapters.images import derivative, ingest_bytes
from insrc.adapters.interaction import TIR_PROFILE, TIR_PROFILE_V2, TIR_PROMPT, TIR_PROMPT_V2
from insrc.domain.codec import ContractError
from insrc.domain.model_io import RetriedModelOutcome
from insrc.durable.backup import audit
from insrc.durable.storage_support import StoreError
from insrc.durable.store import RuntimeStore
from insrc.learning.multimodal import LargeImagePolicy, MultimodalPolicy
from tests.test_interaction_profile import assemble, function, response
from tests.test_workflow_cli import config, invoke, request


def test_v2_rejection_does_not_reintroduce_wrong_name_on_wire(tmp_path: Path) -> None:
    observed = []

    def handler(req: httpx.Request) -> httpx.Response:
        observed.append(json.loads(req.content))
        return httpx.Response(
            200,
            json=(
                response(None, calls=[function("google:python_interpreter", "{}")])
                if len(observed) == 1
                else response()
            ),
        )

    with RuntimeStore(tmp_path, adapter_limits()) as store:
        runtime, model = assemble(store, handler, TIR_PROFILE_V2)
        state = asyncio.run(runtime.run())
        assert state.status == "completed" and state.step == 2 and state.executions == 0
        assert state.actions[0].proposal is not None
        assert state.actions[0].proposal.message.tool_calls[0].name == "google:python_interpreter"
        assert "google:python_interpreter" not in json.dumps(observed)
        assert "default_api" not in json.dumps(observed)
        assert observed[0]["messages"][0]["content"] == TIR_PROMPT_V2
        assert model.prompt_version == TIR_PROFILE_V2
        assert all(isinstance(a.model_outcome, RetriedModelOutcome) for a in state.actions)
        audit(store)


def test_v2_retry_is_counted_and_replayable_without_repeating_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # This checks durable attempt accounting, not wall-clock backoff. The default
    # jitter can consume this fixture's entire one-second request deadline.
    monkeypatch.setattr(
        "insrc.adapters.openai_compatible.MODEL_RETRY",
        replace(MODEL_RETRY, initial_delay_seconds=0, max_delay_seconds=0),
    )
    count = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal count
        count += 1
        if count == 1:
            raise httpx.ReadError("lost", request=req)
        return httpx.Response(200, json=response())

    with RuntimeStore(tmp_path, adapter_limits()) as store:
        runtime, _ = assemble(store, handler, TIR_PROFILE_V2)
        state = asyncio.run(runtime.run())
        outcome = state.actions[0].model_outcome
        assert state.status == "completed" and state.step == 1 and count == 2
        assert isinstance(outcome, RetriedModelOutcome)
        assert outcome.transport_attempts == 2 and outcome.usage_incomplete
        assert store.state(state.context.run_id, rebuild=True) == state
        audit(store)


def test_v1_keeps_original_prompt_and_no_v2_identity(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, adapter_limits()) as store:
        runtime, model = assemble(
            store, lambda _: httpx.Response(200, json=response()), TIR_PROFILE
        )
        state = asyncio.run(runtime.run())
        assert model.system_prompt == TIR_PROMPT and "google:python_interpreter" in TIR_PROMPT
        assert model.version.endswith("/" + TIR_PROFILE)
        assert state.actions[0].model_outcome is not None
        assert not isinstance(state.actions[0].model_outcome, RetriedModelOutcome)


def test_large_original_preserved_with_bounded_model_derivative(tmp_path: Path) -> None:
    data = io.BytesIO()
    with Image.new("L", (4100, 4100), 127) as image:
        image.save(data, "PNG")
    raw = data.getvalue()
    with RuntimeStore(tmp_path, adapter_limits()) as store:
        original = ingest_bytes(store.files, raw, run_id=uuid4(), action_id=None)
        transformed = derivative(store.files, original, action_id=uuid4())
        assert original.width == original.height == 4100
        assert transformed.processed.width and transformed.processed.height
        assert transformed.processed.width * transformed.processed.height <= 2_000_000
        with store.files.open_verified(original) as stream:
            assert stream.read() == raw


def test_existing_runtime_retains_frozen_eight_megabyte_limits(tmp_path: Path) -> None:
    old = replace(adapter_limits(), max_artifact_bytes=8 * 1024 * 1024)
    with RuntimeStore(tmp_path, old) as store:
        identity = store.identity
    assert adapter_limits(tmp_path) == old
    with RuntimeStore(tmp_path, adapter_limits(tmp_path)) as store:
        assert store.identity == identity


def test_corrupt_existing_runtime_has_sanitized_failure(tmp_path: Path) -> None:
    (tmp_path / "runtime.sqlite").write_bytes(b"not a database")
    with pytest.raises(StoreError, match="store_integrity"):
        adapter_limits(tmp_path)


def test_large_knowledge_image_policy_is_explicit_and_bounded() -> None:
    with pytest.raises(ContractError):
        MultimodalPolicy(max_image_bytes=8 * 1024 * 1024 + 1)
    assert LargeImagePolicy().max_image_bytes == 16 * 1024 * 1024
    with pytest.raises(ContractError):
        LargeImagePolicy(max_image_bytes=16 * 1024 * 1024 + 1)


def test_cli_guides_same_operation_resume_without_nonce(tmp_path: Path) -> None:
    config(tmp_path)
    payload = request()
    first = invoke(tmp_path, payload)
    assert first.returncode == 0, first.stdout
    again = invoke(tmp_path, payload)
    value = json.loads(again.stdout)
    assert value["error"] == "workflow_resume_required" and "--resume" in value["hint"]
    resumed = invoke(tmp_path, payload, "--resume")
    assert resumed.returncode == 0, resumed.stdout
    assert json.loads(resumed.stdout)["external_calls"] == 0
