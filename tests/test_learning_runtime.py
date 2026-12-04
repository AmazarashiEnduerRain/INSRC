"""Knowledge reaches the real actor boundary, with frozen provenance and conservative exposure."""

import asyncio
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest

from insrc.adapters.fakes import SumModel
from insrc.adapters.http import json_bytes
from insrc.adapters.images import ingest_bytes
from insrc.adapters.openai_compatible import SYSTEM_PROMPT, OpenAICompatibleModel
from insrc.adapters.registry import SUM, SumBackend, ToolRegistry
from insrc.domain.codec import ContractError, from_json, to_data, to_json
from insrc.domain.contracts import RunContext, RunStarted
from insrc.domain.model_io import (
    KnowledgeModelPrepared,
    ModelPrepared,
    ModelStatus,
    RunStartedKnowledge,
)
from insrc.durable.backup import audit, backup, restore
from insrc.durable.contracts import AppendCommand, DurableEvent, Fact
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreError, StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.knowledge.contracts import canonical, digest
from insrc.learning.contracts import KnowledgeArtifact, make_artifact
from insrc.learning.runtime import (
    format_injection,
    freeze_trajectory,
    knowledge_usage,
    load_reading,
    start_with_reading,
    validate_trajectory,
)
from tests.test_adapters import (
    Boundary,
    context_for,
    function,
    model_config,
    png,
    response,
    stop_at,
)


def reading_for(context: RunContext, **changes: Any) -> KnowledgeArtifact:
    selected = changes.pop(
        "selected",
        [
            {"kind": "skill", "identity": str(uuid4()), "text": "Check the visible labels first."},
            {"kind": "adapted", "identity": "a" * 64, "text": "Compare the two measured values."},
        ],
    )
    body: dict[str, Any] = {
        "run_id": str(context.run_id),
        "task": to_data(context.input),
        "context_sha256": digest(context),
        "snapshot": {"knowledge_store_id": str(uuid4()), "snapshot_id": "b" * 64},
        "mode": "hybrid",
        "effective_mode": "hybrid",
        "retrieved": [{"kind": "experience", "identity": str(uuid4()), "text": "INPUT_ONLY"}],
        "adaptation_inputs": [{"text": "INPUT_ONLY"}],
        "selected": selected,
        "omitted": [{"text": "OMITTED_ONLY"}],
        "injection_text": format_injection(selected),
        "max_injection_bytes": 4096,
    }
    body.update(changes)
    return make_artifact("reading", body)


def model_for(
    store: RuntimeStore, handler: Any
) -> tuple[OpenAICompatibleModel, ToolRegistry, RunContext]:
    registry = ToolRegistry(store, ((SUM, SumBackend()),))
    model = OpenAICompatibleModel(
        store, registry, model_config(), transport=httpx.MockTransport(handler)
    )
    return model, registry, context_for(model)


def test_actual_actor_request_exposure_frozen_trajectory_and_reopen(tmp_path: Path) -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(
            200, json=response(None, calls=[function()]) if len(captured) == 1 else response()
        )

    root = tmp_path / "runtime"
    with RuntimeStore(root, StoreLimits.fake()) as store:
        model, tools, context = model_for(store, handler)
        # This label deliberately exists outside runtime/reading and must never enter the actor.
        (tmp_path / "evaluation-label.txt").write_text("HELD_OUT_GT_SENTINEL", encoding="utf-8")
        image = ingest_bytes(store.files, png(), run_id=context.run_id, action_id=None)
        context = replace(context, input=replace(context.input, images=(image,)))
        reading = reading_for(context)
        ref = start_with_reading(context, store, reading)
        assert start_with_reading(context, store, reading) == ref
        assert store.state(context.run_id).seq == 1
        runtime = DurableRollout(context, store, model, tools)
        state = asyncio.run(runtime.run())
        assert state.status == "completed" and state.executions == 1 and len(captured) == 2
        selected = json.loads(reading.body_json)["selected"]
        for payload, action in zip(captured, state.actions, strict=True):
            assert payload["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
            assert payload["messages"][1] == {
                "role": "user",
                "content": format_injection(selected),
            }
            assert payload["messages"][2]["content"][0]["text"] == context.input.text
            encoded = json.dumps(payload)
            assert not any(
                value in encoded for value in ("HELD_OUT_GT_SENTINEL", "INPUT_ONLY", "OMITTED_ONLY")
            )
            prepared = action.model_prepared
            assert isinstance(prepared, KnowledgeModelPrepared)
            assert (
                prepared.reading == ref
                and prepared.request_sha256 == hashlib.sha256(json_bytes(payload)).hexdigest()
            )
            injected = payload["messages"][1]["content"].encode("utf-8")
            assert prepared.injection_bytes == len(injected)
            assert prepared.injection_sha256 == hashlib.sha256(injected).hexdigest()
        assert all(
            action["status"] == "exposed"
            for action in knowledge_usage(store, context.run_id)["actions"]
        )
        assert knowledge_usage(store, context.run_id)["adaptation_inputs"] == [
            {"text": "INPUT_ONLY"}
        ]
        assert store.state(context.run_id, rebuild=True) == state
        trajectory = freeze_trajectory(store, context.run_id)
        body = json.loads(trajectory.body_json)
        assert body["store_identity"] == to_data(store.identity)
        assert body["task"] == to_data(context.input)
        assert body["through_seq"] == state.seq and body["events_sha256"] == digest(body["events"])
        assert state.result is not None
        assert body["final_commit_event_id"] == str(state.result.final_commit_event_id)
        assert (
            "HELD_OUT_GT_SENTINEL" not in trajectory.body_json
            and "PRIVATE_REASONING" not in trajectory.body_json
        )
        assert any(item["artifact_id"] == str(ref.artifact_id) for item in body["artifact_refs"])
        assert any(item["artifact_id"] == str(image.artifact_id) for item in body["artifact_refs"])
        audit(store)
        backup(store, tmp_path / "backup")
    with RuntimeStore(root, StoreLimits.fake()) as store:
        model, tools, _ = model_for(store, handler)
        assert asyncio.run(DurableRollout(context, store, model, tools).run()) == state
        assert len(captured) == 2 and freeze_trajectory(store, context.run_id) == trajectory
    restore(tmp_path / "backup", tmp_path / "restored", StoreLimits.fake())
    with RuntimeStore(tmp_path / "restored", StoreLimits.fake()) as store:
        assert load_reading(store, context, ref).artifact == reading
        audit(store)
        # Reading metadata remains inspectable, but restored runs stay quarantined.
        with pytest.raises(ContractError, match="non-quarantined"):
            freeze_trajectory(store, context.run_id)


def test_plain_v1_history_and_request_bytes_stay_compatible(tmp_path: Path) -> None:
    requests: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.content)
        return httpx.Response(200, json=response())

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        model, tools, context = model_for(store, handler)
        state = asyncio.run(DurableRollout(context, store, model, tools).run())
        events = tuple(store.iter_events(context.run_id))
        assert type(events[0].fact.payload) is RunStarted
        assert from_json(to_json(events[0]), DurableEvent) == events[0]
        prepared = state.actions[0].model_prepared
        assert type(prepared) is ModelPrepared
        expected = json_bytes(
            {
                "model": model.config.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": context.input.text},
                ],
                "max_completion_tokens": model.config.max_output_tokens,
                "tools": tools.describe(context.config.allowed_tools),
            }
        )
        assert requests == [expected]
        assert prepared.request_sha256 == hashlib.sha256(expected).hexdigest()
        assert knowledge_usage(store, context.run_id) == {"enabled": False, "actions": []}
        # An old cache is expendable; no historical fact is rewritten for the added binding.
        cache = to_data(state)
        del cache["reading"]
        cache["schema_version"] = "insrc.runtime.projection/v3"
        for action in cache["actions"]:
            action["schema_version"] = "insrc.runtime.projection/v3"
        text = json.dumps(cache)
        store.connection.execute(
            "UPDATE runs SET state=?,state_hash=? WHERE run_id=?",
            (text, hashlib.sha256(text.encode()).hexdigest(), str(context.run_id)),
        )
        store._trusted_cache.clear()
        assert store.state(context.run_id) == state
        assert tuple(store.iter_events(context.run_id)) == events


@pytest.mark.parametrize("change", ["run", "task", "config", "injection", "budget", "kind"])
def test_binding_rejects_mismatched_or_unreconstructible_reading(
    tmp_path: Path, change: str
) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        _, _, context = model_for(store, lambda _: httpx.Response(200, json=response()))
        reading = reading_for(context)
        body = json.loads(reading.body_json)
        if change == "run":
            body["run_id"] = str(uuid4())
        elif change == "task":
            body["task"]["text"] = "another task"
        elif change == "config":
            body["context_sha256"] = "0" * 64
        elif change == "injection":
            body["injection_text"] += "not recorded selected knowledge"
        elif change == "budget":
            body["max_injection_bytes"] = 1
        with pytest.raises(ContractError):
            start_with_reading(
                context, store, make_artifact("other" if change == "kind" else "reading", body)
            )
        with pytest.raises(StoreError, match="run_not_found"):
            store.state(context.run_id)


@pytest.mark.parametrize(
    "selected",
    [
        None,
        {},
        [None],
        [{"kind": [], "identity": "x", "text": "x"}],
        [{"kind": "skill", "identity": "bad", "text": "x"}],
        [{"kind": "skill", "identity": str(uuid4()), "text": "x", "extra": 1}],
        [{"kind": "adapted", "identity": "a" * 64, "text": "x" * 65537}],
    ],
)
def test_formatter_rejects_malformed_selection(selected: object) -> None:
    with pytest.raises(ContractError):
        format_injection(selected)


def test_existing_plain_run_and_changed_binding_cannot_be_retrofitted(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        model, tools, context = model_for(store, lambda _: httpx.Response(200, json=response()))
        DurableRollout(context, store, model, tools).start()
        with pytest.raises(ContractError, match="retrofit"):
            start_with_reading(context, store, reading_for(context))
        context = replace(context, run_id=uuid4())
        start_with_reading(context, store, reading_for(context))
        with pytest.raises(ContractError, match="binding changed"):
            start_with_reading(context, store, reading_for(context))


@pytest.mark.parametrize("damage", ["missing", "tamper"])
def test_missing_or_tampered_bound_blob_prevents_request(tmp_path: Path, damage: str) -> None:
    sent: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.content)
        return httpx.Response(200, json=response())

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        model, tools, context = model_for(store, handler)
        ref = start_with_reading(context, store, reading_for(context))
        path = store.files.blob_path(ref.sha256)
        if damage == "missing":
            path.unlink()
        else:
            path.write_bytes(b"corrupt")
        with pytest.raises(StoreError):
            asyncio.run(DurableRollout(context, store, model, tools).run())
        assert sent == []


@pytest.mark.parametrize(
    "boundary,sent_count", [("model_prepared", 0), ("model_returned", 1), ("proposal_stored", 1)]
)
def test_resume_never_resends_uncertain_request_and_does_not_claim_exposure(
    tmp_path: Path, boundary: str, sent_count: int
) -> None:
    sent: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.content)
        return httpx.Response(200, json=response())

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        model, tools, context = model_for(store, handler)
        start_with_reading(context, store, reading_for(context))
        with pytest.raises(Boundary):
            asyncio.run(DurableRollout(context, store, model, tools, fault=stop_at(boundary)).run())
        assert len(sent) == sent_count
        report = knowledge_usage(store, context.run_id)
        assert report["actions"][0]["status"] == (
            "exposed" if boundary == "proposal_stored" else "unknown"
        )
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        model, tools, _ = model_for(store, handler)
        state = asyncio.run(DurableRollout(context, store, model, tools).run())
        assert len(sent) == sent_count
        report = knowledge_usage(store, context.run_id)
        if boundary == "proposal_stored":
            assert state.status == "completed" and report["actions"][0]["exposed_ids"]
        else:
            assert state.status == "failed" and report["actions"][0]["status"] == "unknown"
            assert report["actions"][0]["exposed_ids"] == []
            with pytest.raises(ContractError):
                freeze_trajectory(store, context.run_id)


def test_empty_selection_sends_no_reference_and_exposes_no_ids(tmp_path: Path) -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json=response())

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        model, tools, context = model_for(store, handler)
        start_with_reading(context, store, reading_for(context, selected=[]))
        asyncio.run(DurableRollout(context, store, model, tools).run())
        assert len(captured[0]["messages"]) == 2
        assert knowledge_usage(store, context.run_id)["actions"][0]["exposed_ids"] == []


def test_injection_budget_covers_reference_prefix_as_well_as_selected_json(tmp_path: Path) -> None:
    selected = [{"kind": "experience", "identity": str(uuid4()), "text": "中文证据"}]
    full_size = len(format_injection(selected).encode("utf-8"))
    json_size = len(canonical(selected).encode("utf-8"))
    assert full_size > json_size
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        _, _, context = model_for(store, lambda _: httpx.Response(200, json=response()))
        for budget in (json_size, full_size - 1):
            reading = reading_for(context, selected=selected, max_injection_bytes=budget)
            with pytest.raises(ContractError, match="byte budget"):
                start_with_reading(context, store, reading)
        reading = reading_for(context, selected=selected, max_injection_bytes=full_size)
        ref = start_with_reading(context, store, reading)
        assert load_reading(store, context, ref).injection_bytes == full_size


def test_legacy_gateway_cannot_silently_ignore_bound_reading(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        _, tools, context = model_for(store, lambda _: httpx.Response(200, json=response()))
        start_with_reading(context, store, reading_for(context))
        with pytest.raises(ContractError, match="audited"):
            asyncio.run(DurableRollout(context, store, SumModel(), tools).run())
        assert store.state(context.run_id).seq == 1


def test_projection_rejects_prepared_record_without_bound_provenance(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        model, tools, context = model_for(store, lambda _: httpx.Response(200, json=response()))
        start_with_reading(context, store, reading_for(context))
        runtime = DurableRollout(context, store, model, tools, fault=stop_at("model_requested"))
        with pytest.raises(Boundary):
            asyncio.run(runtime.run())
        action = runtime.state.actions[-1]
        request = action.request
        record = model.prepare(context, runtime.snapshot(), request).record
        plain = ModelPrepared(
            adapter=record.adapter,
            adapter_version=record.adapter_version,
            effective_config_json=record.effective_config_json,
            request_sha256=record.request_sha256,
            request_bytes=record.request_bytes,
            images=record.images,
        )
        receipt = store.append(
            AppendCommand(
                target=store.identity,
                command_id=uuid4(),
                run_id=context.run_id,
                kind="model-prepared",
                expected_seq=runtime.state.seq,
                facts=(
                    Fact(
                        payload=plain, action_id=action.action_id, cause_id=action.request_event_id
                    ),
                ),
            )
        )
        assert not receipt.accepted and runtime.state.actions[-1].model_prepared is None


def test_foreign_reading_reference_is_not_loadable(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        _, _, context = model_for(store, lambda _: httpx.Response(200, json=response()))
        ref = start_with_reading(context, store, reading_for(context))
        with pytest.raises(ContractError):
            load_reading(store, replace(context, run_id=uuid4()), ref)
        with pytest.raises(StoreError):
            load_reading(store, context, replace(ref, artifact_id=uuid4()))
        assert type(next(store.iter_events(context.run_id)).fact.payload) is RunStartedKnowledge


def test_incomplete_run_has_no_canonical_trajectory(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        _, _, context = model_for(store, lambda _: httpx.Response(200, json=response()))
        start_with_reading(context, store, reading_for(context))
        with pytest.raises(ContractError):
            freeze_trajectory(store, context.run_id)


@pytest.mark.parametrize(
    "damage",
    [
        "extra_gt",
        "task",
        "result",
        "commit",
        "run",
        "store",
        "through",
        "boolean_seq",
        "hash",
        "refs",
        "image_claim",
        "events_missing",
        "events_reordered",
        "event_extra",
        "event_foreign",
        "event_duplicate",
    ],
)
def test_trajectory_rechecks_actual_events_not_kind_or_content_hash(
    tmp_path: Path, damage: str
) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        model, tools, context = model_for(store, lambda _: httpx.Response(200, json=response()))
        asyncio.run(DurableRollout(context, store, model, tools).run())
        trajectory = freeze_trajectory(store, context.run_id)
    # Pure validation must work without the runtime store open.
    validate_trajectory(trajectory)
    body = json.loads(trajectory.body_json)
    if damage == "extra_gt":
        body["ground_truth"] = "SECRET_LABEL"
    elif damage == "task":
        body["task"]["text"] = "substituted"
    elif damage == "result":
        body["result"]["steps"] += 1
    elif damage == "commit":
        body["final_commit_event_id"] = str(uuid4())
    elif damage == "run":
        body["run_id"] = str(uuid4())
    elif damage == "store":
        body["store_identity"]["extra"] = True
    elif damage == "through":
        body["through_seq"] -= 1
    elif damage == "boolean_seq":
        body["through_seq"] = True
    elif damage == "hash":
        body["events_sha256"] = "0" * 64
    elif damage == "refs":
        body["artifact_refs"] = ["invented"]
    elif damage == "image_claim":
        body["image_interpretation"] = "The image is a cat."
    elif damage == "events_missing":
        body["events"].pop()
    elif damage == "events_reordered":
        body["events"][1:3] = reversed(body["events"][1:3])
    elif damage == "event_extra":
        body["events"][1]["ground_truth"] = "SECRET_LABEL"
    elif damage == "event_foreign":
        body["events"][1]["run_id"] = str(uuid4())
    elif damage == "event_duplicate":
        body["events"][1]["event_id"] = body["events"][0]["event_id"]
    if damage.startswith("event"):
        body["events_sha256"] = digest(body["events"])
    # A recomputed artifact hash does not legitimize inconsistent event facts or metadata.
    forged = make_artifact("trajectory", body)
    with pytest.raises(ContractError):
        validate_trajectory(forged)


def test_trajectory_enforces_size_without_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import insrc.learning.runtime as learning_runtime

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        model, tools, context = model_for(store, lambda _: httpx.Response(200, json=response()))
        asyncio.run(DurableRollout(context, store, model, tools).run())
        original = freeze_trajectory(store, context.run_id)
        monkeypatch.setattr(
            learning_runtime, "MAX_BODY_BYTES", len(original.body_json.encode()) - 1
        )
        with pytest.raises(ContractError):
            freeze_trajectory(store, context.run_id)
        with pytest.raises(ContractError):
            validate_trajectory(original)


@pytest.mark.parametrize("status", ["timeout", "invalid"])
def test_non_successful_response_does_not_confirm_exposure(tmp_path: Path, status: str) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        if status == "timeout":
            raise httpx.ReadTimeout("fixture timeout")
        return httpx.Response(200, json={"choices": []})

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        model, tools, context = model_for(store, handler)
        start_with_reading(context, store, reading_for(context))
        state = asyncio.run(DurableRollout(context, store, model, tools).run())
        assert state.status == "failed"
        action = knowledge_usage(store, context.run_id)["actions"][0]
        assert action["status"] == "unknown" and action["exposed_ids"] == []


def test_prepared_request_with_lost_credential_is_known_not_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_name = "INSRC_LEARNING_FIXTURE_AUTH"  # pragma: allowlist secret
    monkeypatch.setenv(env_name, "fixture-only")
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=response())

    def fault(boundary: str) -> None:
        if boundary == "model_prepared":
            monkeypatch.delenv(env_name)

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        tools = ToolRegistry(store, ())
        model = OpenAICompatibleModel(
            store, tools, model_config(api_key_env=env_name), transport=httpx.MockTransport(handler)
        )
        context = context_for(model, config=replace(context_for(model).config, allowed_tools=()))
        start_with_reading(context, store, reading_for(context))
        state = asyncio.run(DurableRollout(context, store, model, tools, fault=fault).run())
        assert state.status == "failed" and calls == 0
        action = knowledge_usage(store, context.run_id)["actions"][0]
        assert action["status"] == "not_sent" and action["exposed_ids"] == []


@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.parametrize("http_status", [200, 503])
def test_audited_actor_rejects_late_reply_after_suppressed_cancellation(
    tmp_path: Path, cancelled: bool, http_status: int
) -> None:
    async def exercise() -> None:
        entered = asyncio.Event()
        calls = 0

        async def handler(_: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                pass
            return httpx.Response(http_status, json=response())

        with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
            model, tools, context = model_for(store, handler)
            context = replace(
                context,
                config=replace(context.config, model_timeout_seconds=10 if cancelled else 0.01),
            )
            start_with_reading(context, store, reading_for(context))
            runtime = DurableRollout(context, store, model, tools)
            task = asyncio.create_task(runtime.run())
            await entered.wait()
            if cancelled:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                await task
            state = runtime.state
            assert state.status == "failed" and state.executions == 0
            action = state.actions[0]
            assert action.proposal is None and action.commit_event_id is None
            assert action.model_outcome is not None
            outcome = action.model_outcome
            assert outcome.status is (ModelStatus.CANCELLED if cancelled else ModelStatus.TIMEOUT)
            assert outcome.request_may_have_been_sent is True
            assert outcome.usage.total_tokens == (46 if http_status == 200 else None)
            assert outcome.http_status == http_status
            assert outcome.elapsed_ms is not None and outcome.elapsed_ms >= 0
            usage = knowledge_usage(store, context.run_id)["actions"][0]
            assert usage["status"] == "unknown" and usage["exposed_ids"] == []
            assert await runtime.run() == state
            assert calls == 1 and store.state(context.run_id, rebuild=True) == state

    asyncio.run(exercise())


def test_audited_actor_sync_transport_overrun_cannot_commit_or_claim_exposure(
    tmp_path: Path,
) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        time.sleep(0.03)
        return httpx.Response(200, json=response())

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        model, tools, context = model_for(store, handler)
        context = replace(context, config=replace(context.config, model_timeout_seconds=0.01))
        start_with_reading(context, store, reading_for(context))
        state = asyncio.run(DurableRollout(context, store, model, tools).run())
        action = state.actions[0]
        assert state.status == "failed" and calls == 1
        assert action.proposal is None and action.commit_event_id is None
        assert action.model_outcome is not None
        assert action.model_outcome.status is ModelStatus.TIMEOUT
        assert action.model_outcome.usage.total_tokens == 46
        assert action.model_outcome.elapsed_ms is not None and action.model_outcome.elapsed_ms >= 30
        usage = knowledge_usage(store, context.run_id)["actions"][0]
        assert usage["status"] == "unknown" and usage["exposed_ids"] == []
