"""Tool discovery, bounded schema validation and durable execution authorization."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlsplit
from uuid import UUID, uuid5

from insrc.adapters.http import json_bytes
from insrc.adapters.images import MAX_TOOL_IMAGES, ingest_bytes
from insrc.domain.codec import ContractError, require, strict_json
from insrc.domain.contracts import (
    ErrorCode,
    Failure,
    RunContext,
    ToolCall,
    ToolResult,
    ToolStatus,
)
from insrc.domain.hashing import sha256_bytes
from insrc.domain.projection import call_error
from insrc.durable.contracts import (
    CallPolicy,
    QueryEvidence,
    QueryStatus,
    RecoveryKind,
    fingerprint,
)
from insrc.durable.store import RuntimeStore


def _failure_message(text: str) -> str:
    """Keep bounded untrusted tool diagnostics in the existing error observation."""
    prefix = "Tool reported a known failure."
    if not text.strip():
        return prefix
    raw = (prefix + "\n" + text).encode("utf-8")
    if len(raw) <= 4096:
        return raw.decode("utf-8")
    suffix = "\n[tool diagnostic truncated]"
    return raw[: 4096 - len(suffix.encode())].decode("utf-8", errors="ignore") + suffix


def validate_arguments(value: object, schema: dict[str, Any], depth: int = 0) -> None:
    require(depth <= 8, "Argument nesting limit")
    kind = schema["type"]
    if kind == "object":
        require(type(value) is dict, "Expected object")
        if not isinstance(value, dict):
            raise ContractError("Expected object")
        properties = schema["properties"]
        require(set(schema["required"]) <= value.keys() <= properties.keys(), "Argument fields")
        for name, item in value.items():
            validate_arguments(item, properties[name], depth + 1)
    elif kind == "array":
        require(type(value) is list, "Expected array")
        if not isinstance(value, list):
            raise ContractError("Expected array")
        require(schema.get("minItems", 0) <= len(value) <= schema["maxItems"], "Array limit")
        for item in value:
            validate_arguments(item, schema["items"], depth + 1)
    elif kind == "string":
        require(type(value) is str, "Expected string")
        if not isinstance(value, str):
            raise ContractError("Expected string")
        require(schema.get("minLength", 0) <= len(value) <= schema["maxLength"], "String limit")
    elif kind in {"integer", "number"}:
        require(type(value) in ((int,) if kind == "integer" else (int, float)), "Expected number")
        if not isinstance(value, (int, float)):
            raise ContractError("Expected number")
        require(schema["minimum"] <= value <= schema["maximum"], "Numeric limit")
    elif kind == "boolean":
        require(type(value) is bool, "Expected boolean")
    else:
        raise ContractError("Unsupported schema type")
    if "enum" in schema:
        require(value in schema["enum"], "Value outside enum")


def check_schema(schema: dict[str, Any], depth: int = 0) -> None:
    """Accept only the implemented JSON Schema subset; never silently ignore constraints."""
    require(depth <= 8 and type(schema) is dict, "Schema depth/type limit")
    kind = schema.get("type")
    allowed = {"type", "description", "enum"}
    if kind == "object":
        allowed |= {"properties", "required", "additionalProperties"}
        require(
            schema.get("additionalProperties") is False
            and type(schema.get("properties")) is dict
            and type(schema.get("required")) is list,
            "Closed object schema required",
        )
        require(
            len(schema["properties"]) <= 32
            and len(set(schema["required"])) == len(schema["required"])
            and set(schema["required"]) <= schema["properties"].keys(),
            "Invalid required fields",
        )
        for child in schema["properties"].values():
            check_schema(child, depth + 1)
    elif kind == "array":
        allowed |= {"items", "minItems", "maxItems"}
        require(
            type(schema.get("maxItems")) is int and 0 <= schema["maxItems"] <= 64,
            "Bounded array schema required",
        )
        check_schema(schema["items"], depth + 1)
    elif kind == "string":
        allowed |= {"minLength", "maxLength"}
        require(
            type(schema.get("maxLength")) is int and 0 <= schema["maxLength"] <= 65536,
            "Bounded string schema required",
        )
    elif kind in {"integer", "number"}:
        allowed |= {"minimum", "maximum"}
        require(
            type(schema.get("minimum")) in (int, float)
            and type(schema.get("maximum")) in (int, float)
            and schema["minimum"] <= schema["maximum"],
            "Bounded number schema required",
        )
    else:
        require(kind == "boolean", "Unsupported schema type")
    require(schema.keys() <= allowed, "Unsupported schema keyword")
    if "description" in schema:
        require(
            type(schema["description"]) is str and len(schema["description"]) <= 2048,
            "Invalid schema description",
        )
    if "enum" in schema:
        require(
            type(schema["enum"]) is list and 0 < len(schema["enum"]) <= 64, "Invalid schema enum"
        )
    for lower, upper in (("minLength", "maxLength"), ("minItems", "maxItems")):
        if lower in schema:
            require(
                type(schema[lower]) is int and 0 <= schema[lower] <= schema[upper],
                "Invalid schema lower bound",
            )


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    schema_json: str
    recovery: RecoveryKind
    stateful: bool = False

    def __post_init__(self) -> None:
        import re

        require(re.fullmatch(r"[a-z][a-z0-9_]{0,63}", self.name) is not None, "Invalid tool name")
        require(0 < len(self.description) <= 2048, "Invalid tool description")
        schema = strict_json(self.schema_json, 32768)
        check_schema(schema)
        require(schema["type"] == "object", "Tool arguments must be object")
        require(
            self.recovery is not RecoveryKind.IDEMPOTENT,
            "Provider idempotency needs a separately verified adapter contract",
        )
        require(
            not self.stateful or self.recovery is RecoveryKind.UNCONFIRMED,
            "Stateful tool requires unconfirmed recovery",
        )

    def description_json(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": strict_json(self.schema_json),
            },
        }


@dataclass(frozen=True)
class ToolOutput:
    text: str = ""
    images: tuple[bytes, ...] = ()
    failed: bool = False


@dataclass(frozen=True)
class ToolEvidence:
    status: QueryStatus
    output: ToolOutput | None = None


class ToolBackend(Protocol):
    @property
    def version(self) -> str: ...
    async def invoke(
        self,
        context: RunContext,
        call: ToolCall,
        policy: CallPolicy,
        attempt: UUID,
        commit_event: UUID,
        start_event: UUID,
    ) -> ToolOutput: ...
    async def reconcile(
        self,
        context: RunContext,
        call: ToolCall,
        policy: CallPolicy,
        attempt: UUID,
        query: UUID,
    ) -> ToolEvidence: ...


class ToolRegistry:
    def __init__(
        self,
        store: RuntimeStore,
        entries: tuple[tuple[ToolSpec, ToolBackend], ...],
        *,
        namespaced: bool = False,
    ) -> None:
        require(type(namespaced) is bool, "Invalid tool namespace policy")
        require(
            len(entries) <= 32 and len({s.name for s, _ in entries}) == len(entries),
            "Duplicate/excess tool registration",
        )
        self.store = store
        self.namespaced = namespaced
        self._entries = {s.name: (s, b) for s, b in entries}

    def describe(self, allowed: tuple[str, ...]) -> list[dict[str, Any]]:
        require(set(allowed) <= self._entries.keys(), "Allowed tool is not registered")
        return [self._entries[name][0].description_json() for name in allowed]

    def validate(self, context: RunContext, call: ToolCall) -> Failure | None:
        common = call_error(context, call)
        if common is not None:
            return common
        if call.name not in self._entries:
            return Failure(code=ErrorCode.TOOL_NOT_ALLOWED, message="Tool is not registered.")
        try:
            spec = self._entries[call.name][0]
            validate_arguments(
                strict_json(call.arguments_json, 65536), strict_json(spec.schema_json)
            )
            if spec.name == "visit":
                url = strict_json(call.arguments_json)["url"]
                parsed = urlsplit(url)
                require(
                    parsed.scheme in {"http", "https"}
                    and bool(parsed.hostname)
                    and (parsed.port is None or 1 <= parsed.port <= 65535)
                    and parsed.username is None
                    and parsed.password is None
                    and not any(c.isspace() or ord(c) < 32 for c in url)
                    and "\\" not in url,
                    "Expected HTTP(S) page URL",
                )
        except (ValueError, KeyError, TypeError):
            return Failure(
                code=ErrorCode.INVALID_ARGUMENTS, message="Tool schema validation failed."
            )
        return None

    def _version(self, spec: ToolSpec, backend: ToolBackend) -> str:
        return ("registry/v2/" if self.namespaced else "registry/v1/") + sha256_bytes(
            json_bytes(
                {
                    "name": spec.name,
                    "schema": spec.schema_json,
                    "description": spec.description,
                    "recovery": spec.recovery.value,
                    "stateful": spec.stateful,
                    "backend": backend.version,
                }
            )
        )

    def policy(self, context: RunContext, call: ToolCall) -> CallPolicy:
        require(self.validate(context, call) is None, "Tool policy requires valid call")
        spec, backend = self._entries[call.name]
        return CallPolicy(
            call_id=call.call_id,
            input_sha256=fingerprint(call),
            adapter="registry/" + call.name,
            adapter_version=self._version(spec, backend),
            recovery=spec.recovery,
            session_ref=(
                str(
                    uuid5(
                        self.store.identity.store_id,
                        f"{self.store.identity.generation}/{context.run_id}/sandbox/session/v2",
                    )
                )
                if self.namespaced
                else str(uuid5(context.run_id, "sandbox/session/v1"))
            )
            if spec.stateful
            else None,
        )

    def compatible(self, policy: CallPolicy) -> bool:
        name = policy.adapter.removeprefix("registry/")
        if policy.adapter != "registry/" + name or name not in self._entries:
            return False
        spec, backend = self._entries[name]
        return (
            policy.adapter_version == self._version(spec, backend)
            and policy.recovery is spec.recovery
            and bool(policy.session_ref) == spec.stateful
        )

    def _result(self, context: RunContext, call: ToolCall, output: ToolOutput) -> ToolResult:
        require(
            len(output.text.encode("utf-8")) <= 65536 and len(output.images) <= 8,
            "Tool output limit",
        )
        state = self.store.state(context.run_id)
        prior_images = sum(
            len(c.result.artifacts) for a in state.actions for c in a.calls if c.result is not None
        )
        require(prior_images + len(output.images) <= MAX_TOOL_IMAGES, "Cumulative tool image limit")
        require(not output.failed or not output.images, "Failed tool cannot publish images")
        refs = tuple(
            ingest_bytes(
                self.store.files,
                data,
                run_id=context.run_id,
                action_id=state.actions[-1].action_id,
                artifact_id=uuid5(call.call_id, f"image/{index}"),
            )
            for index, data in enumerate(output.images)
        )
        return ToolResult(
            call_id=call.call_id,
            status=ToolStatus.FAILED if output.failed else ToolStatus.SUCCEEDED,
            text="" if output.failed else output.text,
            artifacts=refs,
            error=Failure(code=ErrorCode.TOOL_ERROR, message=_failure_message(output.text))
            if output.failed
            else None,
        )

    async def execute(
        self,
        context: RunContext,
        call: ToolCall,
        policy: CallPolicy,
        attempt_id: UUID,
    ) -> ToolResult:
        require(
            self.compatible(policy) and self.policy(context, call) == policy,
            "Tool configuration/policy changed",
        )
        self.store.enter_execution(context, call, policy, attempt_id)
        try:
            action = self.store.state(context.run_id).actions[-1]
            selected = next(c for c in action.calls if c.call == call)
            if action.commit_event_id is None:
                raise ContractError("Missing action commit")
            output = await self._entries[call.name][1].invoke(
                context,
                call,
                policy,
                attempt_id,
                action.commit_event_id,
                selected.attempts[-1].start_event_id,
            )
            return self._result(context, call, output)
        finally:
            self.store.leave_execution(attempt_id)

    async def query(
        self,
        context: RunContext,
        call: ToolCall,
        policy: CallPolicy,
        attempt_id: UUID,
        query_id: UUID,
    ) -> QueryEvidence:
        state = self.store.state(context.run_id)
        selected = next(c for c in state.actions[-1].calls if c.call.call_id == call.call_id)
        require(
            selected.call == call
            and selected.policy == policy
            and selected.pending_query == query_id
            and selected.attempts[-1].attempt_id == attempt_id
            and self.compatible(policy)
            and self.policy(context, call) == policy,
            "Query lacks matching durable reservation",
        )
        evidence = await self._entries[call.name][1].reconcile(
            context,
            call,
            policy,
            attempt_id,
            query_id,
        )
        return QueryEvidence(
            status=evidence.status,
            adapter=policy.adapter,
            adapter_version=policy.adapter_version,
            detail="Tool adapter reconciliation receipt.",
            result=self._result(context, call, evidence.output) if evidence.output else None,
        )


def object_schema(properties: Mapping[str, object]) -> str:
    return json_bytes(
        {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }
    ).decode()


SUM = ToolSpec(
    name="sum",
    description="Add two bounded integers locally.",
    schema_json=object_schema(
        {key: {"type": "integer", "minimum": -(10**12), "maximum": 10**12} for key in ("a", "b")}
    ),
    recovery=RecoveryKind.READ_ONLY,
)


class SumBackend:
    version = "local-sum/v1"

    async def invoke(
        self,
        context: RunContext,
        call: ToolCall,
        policy: CallPolicy,
        attempt: UUID,
        commit_event: UUID,
        start_event: UUID,
    ) -> ToolOutput:
        arguments = strict_json(call.arguments_json)
        return ToolOutput(text=str(arguments["a"] + arguments["b"]))

    async def reconcile(
        self,
        context: RunContext,
        call: ToolCall,
        policy: CallPolicy,
        attempt: UUID,
        query: UUID,
    ) -> ToolEvidence:
        return ToolEvidence(QueryStatus.UNKNOWN)
