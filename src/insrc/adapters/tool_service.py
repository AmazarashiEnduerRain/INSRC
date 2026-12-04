"""Opt-in external tool service client. This module never executes host Python."""

import base64
from dataclasses import dataclass
from typing import Any, ClassVar
from uuid import UUID

import httpx

from insrc.adapters.http import JsonHttp, TransportError, endpoint, json_bytes
from insrc.adapters.registry import ToolEvidence, ToolOutput, ToolSpec, object_schema
from insrc.domain.codec import Contract, require, strict_json
from insrc.domain.contracts import RunContext, ToolCall
from insrc.domain.hashing import sha256_bytes
from insrc.durable.contracts import CallPolicy, QueryStatus, RecoveryKind
from insrc.durable.store import RuntimeStore

PROTOCOL = "insrc.tools/v1"
NAMESPACED_PROTOCOL = "insrc.tools/v2"
IMAGE_METADATA_VERSION = "insrc.tool-image-metadata/v1"
MAX_TOOL_RESPONSE_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True, kw_only=True)
class ToolServiceConfig(Contract):
    schema_version: ClassVar[str] = "insrc.adapter-config/v1"
    base_url: str
    api_key_env: str | None = "INSRC_TOOLS_API_KEY"
    allow_loopback_http: bool = False
    deployment_id: str = ""
    sandbox_attested: bool = False

    def validate(self) -> None:
        endpoint(self.base_url, self.allow_loopback_http)
        require(0 < len(self.deployment_id) <= 128, "Tool deployment identity required")
        require(
            self.api_key_env is not None
            or self.base_url.startswith(
                (
                    "http://127.0.0.1:",
                    "http://[::1]:",
                )
            ),
            "Remote service credential reference required",
        )


def service_specs(names: tuple[str, ...], config: ToolServiceConfig) -> tuple[ToolSpec, ...]:
    code = {"code": {"type": "string", "minLength": 1, "maxLength": 32768}}
    query = {"query": {"type": "string", "minLength": 1, "maxLength": 4096}}
    schemas = {
        "code_interpreter": code,
        "zoom": code,
        "web_search": query,
        "image_search": query,
        "visit": {"url": {"type": "string", "minLength": 1, "maxLength": 2048}},
    }
    require(set(names) <= schemas.keys(), "Unknown external tool")
    require(
        config.sandbox_attested or not set(names) & {"code_interpreter", "zoom"},
        "Python tools require an explicitly attested isolated service",
    )
    descriptions = {
        "code_interpreter": "Execute Python in the configured isolated persistent run session. "
        "Python variables are separate per tool by default. "
        "Input images are available in image_map keyed by artifact UUID. "
        "Return displayed images as controlled artifacts.",
        "zoom": "Execute Python for visual inspection in the configured isolated persistent zoom "
        "session. Python variables are separate from code_interpreter by default. "
        "Use image_map keyed by artifact UUID; may emit images. This is not a crop-only tool.",
        "web_search": "Search the web through the configured read-only service; return source URLs.",
        "image_search": "Search images by text through the configured read-only service; "
        "return source URLs and fetched image bytes for visual inspection.",
        "visit": "Read an HTTP(S) page through the configured read-only service; "
        "return source URL, text and any fetched images.",
    }
    return tuple(
        ToolSpec(
            name=name,
            description=descriptions[name],
            schema_json=object_schema(schemas[name]),
            recovery=RecoveryKind.UNCONFIRMED
            if name in {"code_interpreter", "zoom"}
            else RecoveryKind.READ_ONLY,
            stateful=name in {"code_interpreter", "zoom"},
        )
        for name in names
    )


class ToolService:
    def __init__(
        self,
        store: RuntimeStore,
        config: ToolServiceConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        namespaced: bool = False,
    ) -> None:
        require(type(namespaced) is bool, "Invalid tool namespace policy")
        self.store, self.config = store, config
        self.namespaced = namespaced
        self.protocol = NAMESPACED_PROTOCOL if namespaced else PROTOCOL
        self.http = JsonHttp(
            config.base_url,
            api_key_env=config.api_key_env,
            allow_loopback_http=config.allow_loopback_http,
            transport=transport,
        )
        self.version = (
            self.protocol
            + "/"
            + sha256_bytes(
                json_bytes(
                    {
                        "endpoint": self.http.base_url,
                        "deployment_id": config.deployment_id,
                        "sandbox_attested": config.sandbox_attested,
                        "credential_ref": config.api_key_env,
                        "image_metadata_version": IMAGE_METADATA_VERSION,
                    }
                )
            )
        )

    def _identity(
        self,
        context: RunContext,
        call: ToolCall,
        policy: CallPolicy,
        attempt: UUID,
    ) -> dict[str, Any]:
        identity = {
            "protocol": self.protocol,
            "deployment_id": self.config.deployment_id,
            "run_id": str(context.run_id),
            "call_id": str(call.call_id),
            "attempt_id": str(attempt),
            "input_sha256": policy.input_sha256,
            "session_ref": policy.session_ref,
        }
        if self.namespaced:
            identity.update(
                store_id=str(self.store.identity.store_id),
                generation=str(self.store.identity.generation),
            )
        return identity

    def _check_identity(self, response: dict[str, Any], identity: dict[str, Any]) -> None:
        require(
            all(response.get(key) == value for key, value in identity.items()),
            "Foreign tool service receipt",
        )

    def _output(self, response: dict[str, Any]) -> ToolOutput:
        require(response.get("status") in {"succeeded", "failed"}, "Unresolved service result")
        text, images = response.get("text", ""), response.get("images", [])
        require(type(text) is str and len(text.encode("utf-8")) <= 65536, "Tool text limit")
        require(type(images) is list and len(images) <= 8, "Tool image count limit")
        decoded = []
        for image in images:
            require(
                type(image) is dict and type(image.get("data_base64")) is str,
                "Tool image bytes required",
            )
            decoded.append(base64.b64decode(image["data_base64"], validate=True))
        return ToolOutput(text=text, images=tuple(decoded), failed=response["status"] == "failed")

    async def invoke(
        self,
        context: RunContext,
        call: ToolCall,
        policy: CallPolicy,
        attempt: UUID,
        commit_event: UUID,
        start_event: UUID,
    ) -> ToolOutput:
        identity = self._identity(context, call, policy, attempt)
        payload = dict(
            identity,
            tool=call.name,
            arguments=strict_json(call.arguments_json),
            commit_event_id=str(commit_event),
            start_event_id=str(start_event),
            images=[],
        )
        if policy.session_ref is not None:
            require(self.config.sandbox_attested, "Sandbox deployment not attested")
            state = self.store.state(context.run_id)
            refs = tuple((image, None) for image in context.input.images) + tuple(
                (image, member.call.name)
                for action in state.actions
                for member in action.calls
                if member.result is not None
                for image in member.result.artifacts
                if image.media_type.startswith("image/")
            )
            require(
                sum(ref.byte_size for ref, _ in refs) <= 16 * 1024 * 1024,
                "Tool input image byte limit",
            )
            for ref, producer_tool in refs:
                with self.store.files.open_verified(ref) as stream:
                    encoded = base64.b64encode(stream.read(ref.byte_size)).decode("ascii")
                image = {
                    "artifact_id": str(ref.artifact_id),
                    "media_type": ref.media_type,
                    "sha256": ref.sha256,
                    "data_base64": encoded,
                    "origin": "input" if producer_tool is None else "tool",
                }
                if producer_tool is not None:
                    image["producer_tool"] = producer_tool
                payload["images"].append(image)
        reply = await self.http.post(
            "/execute",
            json_bytes(payload),
            timeout=context.config.tool_timeout_seconds,
            max_response_bytes=MAX_TOOL_RESPONSE_BYTES,
        )
        self._check_identity(reply.document, identity)
        return self._output(reply.document)

    async def reconcile(
        self,
        context: RunContext,
        call: ToolCall,
        policy: CallPolicy,
        attempt: UUID,
        query: UUID,
    ) -> ToolEvidence:
        identity = self._identity(context, call, policy, attempt)
        identity["query_id"] = str(query)
        try:
            reply = await self.http.post(
                "/query",
                json_bytes(identity),
                timeout=2.5,
                max_response_bytes=MAX_TOOL_RESPONSE_BYTES,
            )
        except TransportError:
            # Missing receipt (including 404) is never proof that code did not execute.
            return ToolEvidence(QueryStatus.UNKNOWN)
        self._check_identity(reply.document, identity)
        status = QueryStatus(reply.document["status"])
        return ToolEvidence(
            status,
            self._output(reply.document)
            if status in {QueryStatus.SUCCEEDED, QueryStatus.FAILED}
            else None,
        )
