"""Independent review regressions for identities crossing local storage boundaries."""

import asyncio
import hashlib
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4, uuid5

import httpx
import pytest

from insrc.adapters.application import build_adapters
from insrc.adapters.config import AdapterConfig
from insrc.adapters.fakes import ScriptedModel
from insrc.adapters.http import json_bytes
from insrc.adapters.openai_compatible import PROMPT_VERSION
from insrc.adapters.registry import ToolRegistry
from insrc.adapters.tool_service import ToolService, ToolServiceConfig, service_specs
from insrc.demo import demo_context
from insrc.domain.codec import ContractError, strict_json, to_data
from insrc.domain.contracts import RunContext, ToolCall
from insrc.durable.contracts import QueryStatus, fingerprint
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.evaluation.application import actor_identity
from tests.test_adapters import model_config
from tests.test_concurrent_jobs import concurrent_manifest
from tests.test_tool_service import service_config


def test_identical_manifest_in_distinct_stores_has_independent_python_sessions(
    tmp_path: Path,
) -> None:
    manifest = concurrent_manifest(samples=1)
    context = demo_context()
    context = replace(
        context,
        run_id=manifest.run_id(0, 0),
        config=replace(context.config, allowed_tools=("code_interpreter", "zoom")),
    )
    config = ToolServiceConfig(
        base_url="http://127.0.0.1:1",
        api_key_env=None,
        allow_loopback_http=True,
        deployment_id="shared-fixture-service",
        sandbox_attested=True,
    )
    code = ToolCall(
        call_id=uuid5(context.run_id, "code"),
        name="code_interpreter",
        arguments_json='{"code":"x=1"}',
    )
    zoom = replace(code, call_id=uuid5(context.run_id, "zoom"), name="zoom")
    with (
        RuntimeStore(tmp_path / "first" / "runtime", StoreLimits.fake()) as first,
        RuntimeStore(tmp_path / "second" / "runtime", StoreLimits.fake()) as second,
    ):
        references = []
        for store in (first, second):
            backend = ToolService(store, config, namespaced=True)
            registry = ToolRegistry(
                store,
                tuple(
                    (spec, backend) for spec in service_specs(context.config.allowed_tools, config)
                ),
                namespaced=True,
            )
            code_policy, zoom_policy = (
                registry.policy(context, code),
                registry.policy(context, zoom),
            )
            assert code_policy.session_ref == zoom_policy.session_ref
            references.append(code_policy.session_ref)
        assert first.identity != second.identity
        assert references[0] != references[1]


def test_concurrent_manifest_requires_namespaced_actor_recipe() -> None:
    config = AdapterConfig(model=model_config(), run=demo_context().config)
    template = concurrent_manifest(samples=1)
    with pytest.raises(ContractError, match="namespaced"):
        replace(template, actor_config_json=actor_identity(config))
    assert replace(template, actor_config_json=actor_identity(config, namespaced=True))


def service(
    store: RuntimeStore,
    names: tuple[str, ...],
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    namespaced: bool = True,
    run_id: UUID | None = None,
) -> tuple[ToolService, ToolRegistry, RunContext]:
    cfg = service_config()
    backend = ToolService(store, cfg, transport=httpx.MockTransport(handler), namespaced=namespaced)
    registry = ToolRegistry(
        store, tuple((spec, backend) for spec in service_specs(names, cfg)), namespaced=namespaced
    )
    context = demo_context()
    context = replace(
        context, run_id=run_id or uuid4(), config=replace(context.config, allowed_tools=names)
    )
    DurableRollout(context, store, ScriptedModel(()), registry).start()
    return backend, registry, context


@pytest.mark.parametrize("name", ["code_interpreter", "web_search"])
def test_namespaced_execute_and_query_bind_store_generation_and_run(
    tmp_path: Path, name: str
) -> None:
    requests: list[dict[str, Any]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        return httpx.Response(200, json={**body, "status": "succeeded", "text": "fixture"})

    async def scenario() -> None:
        run_id = uuid4()
        for root in (tmp_path / "first", tmp_path / "second"):
            with RuntimeStore(root, StoreLimits.fake()) as store:
                backend, registry, context = service(store, (name,), handle, run_id=run_id)
                call = ToolCall(
                    call_id=uuid5(run_id, name),
                    name=name,
                    arguments_json=json.dumps(
                        {"code" if name == "code_interpreter" else "query": "fixture"}
                    ),
                )
                policy = registry.policy(context, call)
                attempt = uuid4()
                output = await backend.invoke(context, call, policy, attempt, uuid4(), uuid4())
                evidence = await backend.reconcile(context, call, policy, attempt, uuid4())
                assert output.text == "fixture" and evidence.status == QueryStatus.SUCCEEDED
                assert requests[-1]["store_id"] == str(store.identity.store_id)
                assert requests[-1]["generation"] == str(store.identity.generation)
                assert requests[-1]["run_id"] == str(run_id)
                assert requests[-1]["protocol"] == "insrc.tools/v2"
                assert requests[-2]["attempt_id"] == requests[-1]["attempt_id"]
        assert requests[0]["store_id"] != requests[2]["store_id"]
        assert requests[0]["generation"] != requests[2]["generation"]
        if name == "code_interpreter":
            assert requests[0]["session_ref"] != requests[2]["session_ref"]
        else:
            assert requests[0]["session_ref"] is requests[2]["session_ref"] is None

    asyncio.run(scenario())


@pytest.mark.parametrize("field", ["store_id", "generation", "protocol"])
@pytest.mark.parametrize("operation", ["execute", "query"])
def test_v2_receipts_reject_other_namespaces_and_legacy_protocol(
    tmp_path: Path,
    field: str,
    operation: str,
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        body[field] = "insrc.tools/v1" if field == "protocol" else str(uuid4())
        return httpx.Response(200, json={**body, "status": "succeeded", "text": "foreign"})

    async def scenario() -> None:
        with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
            backend, registry, context = service(store, ("web_search",), handle)
            call = ToolCall(
                call_id=uuid4(), name="web_search", arguments_json='{"query":"fixture"}'
            )
            policy = registry.policy(context, call)
            with pytest.raises(ContractError, match="Foreign tool service receipt"):
                if operation == "execute":
                    await backend.invoke(context, call, policy, uuid4(), uuid4(), uuid4())
                else:
                    await backend.reconcile(context, call, policy, uuid4(), uuid4())

    asyncio.run(scenario())


def test_v2_receipts_require_both_namespace_fields(tmp_path: Path) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        body.pop("store_id")
        body.pop("generation")
        return httpx.Response(200, json={**body, "status": "not_executed"})

    async def scenario() -> None:
        with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
            backend, registry, context = service(store, ("web_search",), handle)
            call = ToolCall(
                call_id=uuid4(), name="web_search", arguments_json='{"query":"fixture"}'
            )
            with pytest.raises(ContractError, match="Foreign tool service receipt"):
                await backend.reconcile(
                    context, call, registry.policy(context, call), uuid4(), uuid4()
                )

    asyncio.run(scenario())


def test_session_namespace_is_stable_on_reopen_and_distinct_between_runs(tmp_path: Path) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        raise AssertionError("No external invocation expected")

    run_id = uuid4()
    call = ToolCall(call_id=uuid4(), name="zoom", arguments_json='{"code":"fixture"}')
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        _, registry, context = service(store, ("zoom",), handle, run_id=run_id)
        original = registry.policy(context, call)
        assert (
            original.session_ref
            != registry.policy(replace(context, run_id=uuid4()), call).session_ref
        )
        identity = store.identity
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        assert store.identity == identity
        _, registry, context = service(store, ("zoom",), handle, run_id=run_id)
        assert registry.policy(context, call) == original


def test_v1_wire_identity_is_stable_but_image_metadata_invalidates_old_policy(
    tmp_path: Path,
) -> None:
    sent: list[bytes] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request.content)
        return httpx.Response(
            200, json={**json.loads(request.content), "status": "succeeded", "text": "ok"}
        )

    async def scenario() -> None:
        with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
            backend, registry, context = service(store, ("zoom",), handle, namespaced=False)
            cfg = service_config()
            backend_identity = {
                "endpoint": cfg.base_url,
                "deployment_id": cfg.deployment_id,
                "sandbox_attested": cfg.sandbox_attested,
                "credential_ref": cfg.api_key_env,
            }
            old_backend_version = (
                "insrc.tools/v1/" + hashlib.sha256(json_bytes(backend_identity)).hexdigest()
            )
            expected_backend_version = (
                "insrc.tools/v1/"
                + hashlib.sha256(
                    json_bytes(
                        dict(
                            backend_identity,
                            image_metadata_version="insrc.tool-image-metadata/v1",
                        )
                    )
                ).hexdigest()
            )
            assert backend.version == expected_backend_version
            assert backend.version != old_backend_version
            spec = service_specs(("zoom",), cfg)[0]
            # Hold the spec constant to isolate the image metadata recipe change,
            # independently of changes to the tool's human-facing description.
            registry_identity = {
                "name": spec.name,
                "schema": spec.schema_json,
                "description": spec.description,
                "recovery": spec.recovery.value,
                "stateful": spec.stateful,
                "backend": old_backend_version,
            }
            old_registry_version = (
                "registry/v1/" + hashlib.sha256(json_bytes(registry_identity)).hexdigest()
            )
            expected_registry_version = (
                "registry/v1/"
                + hashlib.sha256(
                    json_bytes(dict(registry_identity, backend=expected_backend_version))
                ).hexdigest()
            )
            call = ToolCall(call_id=uuid4(), name="zoom", arguments_json='{"code":"fixture"}')
            policy = registry.policy(context, call)
            assert policy.adapter_version == expected_registry_version
            assert policy.adapter_version != old_registry_version
            assert registry.compatible(policy)
            assert not registry.compatible(replace(policy, adapter_version=old_registry_version))
            assert policy.input_sha256 == fingerprint(call)
            assert policy.session_ref == str(uuid5(context.run_id, "sandbox/session/v1"))
            attempt, commit, start, query = uuid4(), uuid4(), uuid4(), uuid4()
            identity = {
                "protocol": "insrc.tools/v1",
                "deployment_id": cfg.deployment_id,
                "run_id": str(context.run_id),
                "call_id": str(call.call_id),
                "attempt_id": str(attempt),
                "input_sha256": fingerprint(call),
                "session_ref": policy.session_ref,
            }
            await backend.invoke(context, call, policy, attempt, commit, start)
            await backend.reconcile(context, call, policy, attempt, query)
            assert sent == [
                json_bytes(
                    dict(
                        identity,
                        tool="zoom",
                        arguments={"code": "fixture"},
                        commit_event_id=str(commit),
                        start_event_id=str(start),
                        images=[],
                    )
                ),
                json_bytes(dict(identity, query_id=str(query))),
            ]
            new_backend = ToolService(store, cfg, namespaced=True)
            new_registry = ToolRegistry(store, ((spec, new_backend),), namespaced=True)
            assert not new_registry.compatible(policy)
            assert not registry.compatible(new_registry.policy(context, call))

    asyncio.run(scenario())


def test_composition_and_actor_identity_explicitly_bind_new_tool_protocol(tmp_path: Path) -> None:
    context = demo_context()
    cfg = AdapterConfig(
        model_config(), replace(context.config, allowed_tools=("zoom",)), service_config()
    )
    assert cfg.tools is not None
    legacy_identity = json_bytes(
        {
            "kind": "openai-compatible",
            "run": to_data(cfg.run),
            "model_id": cfg.model.model,
            "model_version": "openai-compatible/v1/" + fingerprint(cfg.model),
            "prompt_version": PROMPT_VERSION,
            "adapters": {
                "model": to_data(cfg.model),
                "tools": to_data(cfg.tools),
                "registry_version": "tool-registry/v1",
                "service_version": "insrc.tools/v1",
            },
        }
    ).decode()
    assert actor_identity(cfg) == legacy_identity
    updated = strict_json(actor_identity(cfg, namespaced=True))
    assert updated["adapters"]["registry_version"] == "tool-registry/v2"
    assert updated["adapters"]["service_version"] == "insrc.tools/v2"
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        _, legacy = build_adapters(store, cfg)
        _, namespaced = build_adapters(store, cfg, namespaced=True)
        run = replace(context, config=cfg.run)
        call = ToolCall(call_id=uuid4(), name="zoom", arguments_json='{"code":"fixture"}')
        assert legacy.policy(run, call).adapter_version.startswith("registry/v1/")
        assert namespaced.policy(run, call).adapter_version.startswith("registry/v2/")
        assert legacy.policy(run, call).session_ref != namespaced.policy(run, call).session_ref
