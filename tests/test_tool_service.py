"""Offline service protocol fixtures: persistent session identity, artifacts and reconciliation."""

import asyncio
import base64
import json
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest

from insrc.adapters.fakes import Reply, ScriptedModel
from insrc.adapters.http import json_bytes
from insrc.adapters.images import ingest_bytes
from insrc.adapters.openai_compatible import OpenAICompatibleModel
from insrc.adapters.registry import ToolRegistry
from insrc.adapters.tool_service import ToolService, ToolServiceConfig, service_specs
from insrc.demo import demo_context
from insrc.domain.codec import ContractError, to_json
from insrc.domain.contracts import ArtifactRef, ErrorCode, ToolCall
from insrc.domain.hashing import sha256_bytes
from insrc.domain.model_io import ModelStatus
from insrc.durable.backup import audit
from insrc.durable.contracts import RecoveryKind
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreError, StoreLimits
from insrc.durable.store import RuntimeStore
from tests.test_adapters import (
    Boundary,
    context_for,
    function,
    model_config,
    png,
    response,
    stop_at,
)

IDENTITY_FIELDS = (
    "protocol",
    "deployment_id",
    "run_id",
    "call_id",
    "attempt_id",
    "input_sha256",
    "session_ref",
)


def reply_to(payload: dict[str, Any], status: str = "succeeded", **values: Any) -> dict[str, Any]:
    identity = {key: payload[key] for key in IDENTITY_FIELDS}
    for key in ("store_id", "generation"):
        if key in payload:
            identity[key] = payload[key]
    if "query_id" in payload:
        identity["query_id"] = payload["query_id"]
    return dict(identity, status=status, **values)


def service_config(**values: Any) -> ToolServiceConfig:
    return ToolServiceConfig(
        **dict(
            {
                "base_url": "http://127.0.0.1:1/tools",
                "api_key_env": None,
                "allow_loopback_http": True,
                "deployment_id": "fixture-v1",
                "sandbox_attested": True,
            },
            **values,
        )
    )


def test_stateful_service_preserves_session_and_images_across_model_calls(tmp_path: Path) -> None:
    tool_requests: list[dict[str, Any]] = []
    model_requests: list[dict[str, Any]] = []

    def tools(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        tool_requests.append(payload)
        assert payload["commit_event_id"] and payload["start_event_id"]
        if len(tool_requests) == 1:
            assert payload["tool"] == "code_interpreter" and payload["arguments"] == {
                "code": "x = 7"
            }
            return httpx.Response(200, json=reply_to(payload, text="state retained"))
        assert payload["tool"] == "zoom" and payload["arguments"] == {"code": "print(7)"}
        assert payload["session_ref"] == tool_requests[0]["session_ref"]
        return httpx.Response(
            200,
            json=reply_to(
                payload, text="7", images=[{"data_base64": base64.b64encode(png()).decode()}]
            ),
        )

    def model(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        model_requests.append(payload)
        if len(model_requests) <= 2:
            name, code = (
                ("code_interpreter", "x = 7") if len(model_requests) == 1 else ("zoom", "print(7)")
            )
            return httpx.Response(
                200, json=response(None, calls=[function(name, json.dumps({"code": code}))])
            )
        assert payload["messages"][-2]["role"] == "tool"
        assert payload["messages"][-2]["content"] == "7"
        assert payload["messages"][-1]["role"] == "user"
        assert payload["messages"][-1]["content"][-1]["image_url"]["url"].startswith(
            "data:image/jpeg;base64,"
        )
        return httpx.Response(200, json=response("<answer>red</answer>"))

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        cfg = service_config()
        backend = ToolService(store, cfg, transport=httpx.MockTransport(tools))
        registry = ToolRegistry(
            store, tuple((s, backend) for s in service_specs(("code_interpreter", "zoom"), cfg))
        )
        gateway = OpenAICompatibleModel(
            store, registry, model_config(), transport=httpx.MockTransport(model)
        )
        context = context_for(
            gateway,
            config=replace(demo_context().config, allowed_tools=("code_interpreter", "zoom")),
        )
        state = asyncio.run(DurableRollout(context, store, gateway, registry).run())
        assert state.status == "completed" and state.executions == 2
        assert len(tool_requests) == 2 and len(model_requests) == 3
        assert state.actions[0].calls[0].policy.recovery is RecoveryKind.UNCONFIRMED
        assert state.actions[2].model_prepared and len(state.actions[2].model_prepared.images) == 1
        assert (
            state.actions[2].model_outcome
            and state.actions[2].model_outcome.status is ModelStatus.SUCCEEDED
        )
        audit(store)


@pytest.mark.parametrize("namespaced", [False, True])
def test_service_transmits_original_and_tool_image_provenance(
    tmp_path: Path, namespaced: bool
) -> None:
    requests: list[dict[str, Any]] = []
    image_bytes = png()

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        return httpx.Response(
            200,
            json=reply_to(
                payload,
                text="image ready",
                images=[{"data_base64": base64.b64encode(image_bytes).decode("ascii")}]
                if len(requests) <= 3
                else [],
            ),
        )

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        cfg = service_config()
        backend = ToolService(
            store, cfg, transport=httpx.MockTransport(handler), namespaced=namespaced
        )
        names = ("code_interpreter", "zoom", "image_search")
        registry = ToolRegistry(
            store,
            tuple((spec, backend) for spec in service_specs(names, cfg)),
            namespaced=namespaced,
        )
        context = replace(
            demo_context(),
            run_id=uuid4(),
            config=replace(demo_context().config, allowed_tools=names),
        )
        original = ingest_bytes(store.files, image_bytes, run_id=context.run_id, action_id=None)
        context = replace(context, input=replace(context.input, images=(original,)))
        model = ScriptedModel(
            (
                Reply(calls=(("code_interpreter", '{"code":"display(original_image)"}'),)),
                Reply(calls=(("zoom", '{"code":"display(original_image)"}'),)),
                Reply(calls=(("image_search", '{"query":"red bird"}'),)),
                Reply(calls=(("code_interpreter", '{"code":"print(len(image_map))"}'),)),
                Reply(text="<answer>red</answer>"),
            )
        )
        state = asyncio.run(DurableRollout(context, store, model, registry).run())
        assert state.status == "completed" and state.executions == 4
        assert [len(payload["images"]) for payload in requests] == [1, 2, 0, 4]
        assert requests[0]["images"][0] == requests[1]["images"][0]
        assert requests[1]["images"] == requests[3]["images"][:2]
        expected: list[tuple[ArtifactRef, str | None]] = [(original, None)]
        for action in state.actions[:3]:
            member = action.calls[0]
            assert member.result is not None
            expected.extend((ref, member.call.name) for ref in member.result.artifacts)
        for transmitted, (ref, producer) in zip(requests[3]["images"], expected, strict=True):
            assert transmitted == {
                "artifact_id": str(ref.artifact_id),
                "media_type": ref.media_type,
                "sha256": ref.sha256,
                "data_base64": base64.b64encode(image_bytes).decode("ascii"),
                "origin": "input" if producer is None else "tool",
                **({"producer_tool": producer} if producer is not None else {}),
            }
        audit(store)


@pytest.mark.parametrize("namespaced", [False, True])
def test_service_metadata_version_blocks_pending_calls_from_the_legacy_recipe(
    tmp_path: Path, namespaced: bool
) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        cfg = service_config()
        transport = httpx.MockTransport(lambda _: pytest.fail("pending legacy call must not run"))
        legacy = ToolService(store, cfg, transport=transport, namespaced=namespaced)
        # Freeze the pre-metadata recipe while keeping tool descriptions identical, so the
        # compatibility change must come from the adapter's explicit image metadata version.
        legacy.version = (
            legacy.protocol
            + "/"
            + sha256_bytes(
                json_bytes(
                    {
                        "endpoint": legacy.http.base_url,
                        "deployment_id": cfg.deployment_id,
                        "sandbox_attested": cfg.sandbox_attested,
                        "credential_ref": cfg.api_key_env,
                    }
                )
            )
        )
        specs = service_specs(("zoom",), cfg)
        registry = ToolRegistry(
            store, tuple((spec, legacy) for spec in specs), namespaced=namespaced
        )
        context = replace(
            demo_context(),
            run_id=uuid4(),
            config=replace(demo_context().config, allowed_tools=("zoom",)),
        )
        model = ScriptedModel((Reply(calls=(("zoom", '{"code":"print(1)"}'),)),))
        runtime = DurableRollout(context, store, model, registry, fault=stop_at("decision_stored"))
        with pytest.raises(Boundary):
            asyncio.run(runtime.run())
        current = ToolService(store, cfg, transport=transport, namespaced=namespaced)
        changed_registry = ToolRegistry(
            store, tuple((spec, current) for spec in specs), namespaced=namespaced
        )
        assert not changed_registry.compatible(runtime.state.actions[0].calls[0].policy)
        with pytest.raises(StoreError, match="adapter_changed"):
            asyncio.run(DurableRollout(context, store, model, changed_registry).run())


@pytest.mark.parametrize(
    "query_status", ["unknown", "pending", "not_executed", "succeeded", "http404"]
)
def test_stateful_timeout_reconciles_or_stays_blocked_without_reexecution(
    tmp_path: Path, query_status: str
) -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        if request.url.path.endswith("/execute"):
            raise httpx.ReadTimeout("never expose provider request or key", request=request)
        if query_status == "http404":
            return httpx.Response(404, text="lost receipt is not proof of non-execution")
        return httpx.Response(200, json=reply_to(payload, query_status, text="known receipt"))

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        cfg = service_config()
        backend = ToolService(store, cfg, transport=httpx.MockTransport(handler))
        registry = ToolRegistry(store, tuple((s, backend) for s in service_specs(("zoom",), cfg)))
        context = replace(
            demo_context(),
            run_id=uuid4(),
            config=replace(demo_context().config, allowed_tools=("zoom",)),
        )
        model = ScriptedModel(
            (Reply(calls=(("zoom", '{"code":"print(1)"}'),)), Reply(text="<answer>1</answer>"))
        )
        runtime = DurableRollout(context, store, model, registry)
        state = asyncio.run(runtime.run())
        assert state.status == "recovery_blocked" and len(requests) == 1
        state = asyncio.run(runtime.run(recover=True))
        assert state.status == ("completed" if query_status == "succeeded" else "recovery_blocked")
        assert state.executions == 1 and len(requests) == 2
        assert "never expose" not in to_json(state)
        audit(store)


def test_read_only_unknown_has_one_bounded_retry(tmp_path: Path) -> None:
    invocations = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal invocations
        payload = json.loads(request.content)
        if request.url.path.endswith("/query"):
            return httpx.Response(200, json=reply_to(payload, "unknown"))
        invocations += 1
        if invocations == 1:
            raise httpx.ReadTimeout("unknown")
        return httpx.Response(
            200, json=reply_to(payload, text="https://source.test: synthetic search result")
        )

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        cfg = service_config(sandbox_attested=False)
        backend = ToolService(store, cfg, transport=httpx.MockTransport(handler))
        registry = ToolRegistry(
            store, tuple((s, backend) for s in service_specs(("web_search",), cfg))
        )
        context = replace(
            demo_context(),
            run_id=uuid4(),
            config=replace(demo_context().config, allowed_tools=("web_search",)),
        )
        model = ScriptedModel(
            (
                Reply(calls=(("web_search", '{"query":"red bird"}'),)),
                Reply(text="<answer>bird</answer>"),
            )
        )
        runtime = DurableRollout(context, store, model, registry)
        assert asyncio.run(runtime.run()).blocked
        state = asyncio.run(runtime.run(recover=True))
        assert state.status == "completed" and invocations == 2 and state.executions == 2


@pytest.mark.parametrize(
    "fault", ["wrong_identity", "invalid_image", "oversized_text", "unresolved", "bad_base64"]
)
def test_malformed_tool_reply_remains_unknown(tmp_path: Path, fault: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        document = reply_to(payload, text="ok")
        if fault == "wrong_identity":
            document["attempt_id"] = str(uuid4())
        elif fault == "invalid_image":
            document["images"] = [{"data_base64": base64.b64encode(b"invalid PNG").decode()}]
        elif fault == "bad_base64":
            document["images"] = [{"data_base64": "!invalid!"}]
        elif fault == "oversized_text":
            document["text"] = "x" * 65537
        else:
            document["status"] = "pending"
        return httpx.Response(200, json=document)

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        cfg = service_config()
        backend = ToolService(store, cfg, transport=httpx.MockTransport(handler))
        registry = ToolRegistry(store, tuple((s, backend) for s in service_specs(("zoom",), cfg)))
        context = replace(
            demo_context(),
            run_id=uuid4(),
            config=replace(demo_context().config, allowed_tools=("zoom",)),
        )
        model = ScriptedModel((Reply(calls=(("zoom", '{"code":"print(1)"}'),)),))
        state = asyncio.run(DurableRollout(context, store, model, registry).run())
        assert state.blocked and state.executions == 1 and state.actions[0].calls[0].result is None
        audit(store)


def test_service_config_changes_and_unattested_python_are_blocked(tmp_path: Path) -> None:
    with pytest.raises(ContractError):
        service_specs(("zoom",), service_config(sandbox_attested=False))
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        cfg = service_config()
        backend = ToolService(
            store, cfg, transport=httpx.MockTransport(lambda _: pytest.fail("must not execute"))
        )
        specs = service_specs(("zoom",), cfg)
        registry = ToolRegistry(store, tuple((s, backend) for s in specs))
        context = replace(
            demo_context(),
            run_id=uuid4(),
            config=replace(demo_context().config, allowed_tools=("zoom",)),
        )
        model = ScriptedModel((Reply(calls=(("zoom", '{"code":"print(1)"}'),)),))
        runtime = DurableRollout(context, store, model, registry, fault=stop_at("decision_stored"))
        with pytest.raises(Boundary):
            asyncio.run(runtime.run())
        policy = runtime.state.actions[0].calls[0].policy
        changed = ToolService(store, replace(cfg, deployment_id="fixture-v2"))
        assert not ToolRegistry(store, tuple((s, changed) for s in specs)).compatible(policy)


def test_visit_malformed_url_is_a_rejection_not_an_uncaught_error(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        cfg = service_config(sandbox_attested=False)
        backend = ToolService(
            store,
            cfg,
            transport=httpx.MockTransport(
                lambda _: pytest.fail("invalid URL must not reach the service")
            ),
        )
        registry = ToolRegistry(store, tuple((s, backend) for s in service_specs(("visit",), cfg)))
        context = replace(
            demo_context(), config=replace(demo_context().config, allowed_tools=("visit",))
        )
        for url in (
            "http://[broken",
            "https://example.test:bad",
            "file:///private",
            "https://example.test:70000",
        ):
            call = ToolCall(call_id=uuid4(), name="visit", arguments_json=json.dumps({"url": url}))
            failure = registry.validate(context, call)
            assert failure is not None and failure.code is ErrorCode.INVALID_ARGUMENTS
