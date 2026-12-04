"""An observable fake tool system, including optional external-to-runtime test receipts."""

import asyncio
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid5

from insrc.domain.codec import from_json, require, strict_json, to_json
from insrc.domain.contracts import ErrorCode, Failure, RunContext, ToolCall, ToolResult, ToolStatus
from insrc.domain.projection import call_error
from insrc.durable.contracts import (
    CallPolicy,
    QueryEvidence,
    QueryStatus,
    RecoveryKind,
    fingerprint,
)
from insrc.durable.storage_support import StoreError
from insrc.durable.store import RuntimeStore


class DurableFakeTools:
    def __init__(
        self,
        store: RuntimeStore,
        *,
        recovery: RecoveryKind = RecoveryKind.READ_ONLY,
        ledger: Path | None = None,
        query_status: QueryStatus | None = None,
        delay: float = 0.0,
        ignore_cancel: bool = False,
        fail: bool = False,
        valid_until: datetime | None = None,
    ) -> None:
        self.store, self.recovery, self.ledger = store, recovery, ledger
        self.query_status, self.delay, self.ignore_cancel, self.fail = (
            query_status,
            delay,
            ignore_cancel,
            fail,
        )
        self.valid_until = valid_until or datetime(2100, 1, 1, tzinfo=UTC)
        self.invocations: list[UUID] = []
        self.queries: list[UUID] = []
        self.results: dict[str, ToolResult] = {}

    def validate(self, context: RunContext, call: ToolCall) -> Failure | None:
        error = call_error(context, call)
        if error is not None:
            return error
        arguments = strict_json(call.arguments_json)
        if call.name != "sum":
            return Failure(code=ErrorCode.TOOL_NOT_ALLOWED, message="Fake implements sum only.")
        if set(arguments) != {"a", "b"} or any(type(arguments[k]) is not int for k in ("a", "b")):
            return Failure(code=ErrorCode.INVALID_ARGUMENTS, message="Expected integer a and b.")
        return None

    def policy(self, context: RunContext, call: ToolCall) -> CallPolicy:
        idempotent = self.recovery is RecoveryKind.IDEMPOTENT
        return CallPolicy(
            call_id=call.call_id,
            input_sha256=fingerprint(call),
            adapter="fake/sum",
            adapter_version="1",
            recovery=self.recovery,
            idempotency_key=str(uuid5(call.call_id, "fake-key")) if idempotent else None,
            scope="fake-ledger/v1" if idempotent else None,
            valid_until=self.valid_until if idempotent else None,
        )

    def compatible(self, policy: CallPolicy) -> bool:
        return (
            policy.adapter == "fake/sum"
            and policy.adapter_version == "1"
            and policy.recovery == self.recovery
            and policy.session_ref is None
            and (
                policy.recovery is not RecoveryKind.IDEMPOTENT
                or (
                    policy.scope == "fake-ledger/v1"
                    and policy.idempotency_key == str(uuid5(policy.call_id, "fake-key"))
                )
            )
        )

    def _record(self, kind: str, attempt: UUID, key: str, result: ToolResult | None = None) -> None:
        if self.ledger is not None:
            # A test-only external observation journal; it is not an INSRC event or receipt.
            document = {
                "kind": kind,
                "attempt": str(attempt),
                "key": key,
                "result": to_json(result) if result else None,
            }
            with self.ledger.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(document, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())

    def _lookup(self, key: str) -> ToolResult | None:
        if key in self.results:
            return self.results[key]
        if self.ledger is not None and self.ledger.exists():
            if self.ledger.stat().st_size > 1024 * 1024:
                raise StoreError("fake_ledger_limit")
            with self.ledger.open(encoding="utf-8") as stream:
                for line in stream:
                    entry = strict_json(line)
                    if entry["kind"] == "result" and entry["key"] == key:
                        return from_json(entry["result"], ToolResult)
        return None

    async def execute(
        self, context: RunContext, call: ToolCall, policy: CallPolicy, attempt_id: UUID
    ) -> ToolResult:
        require(
            self.compatible(policy) and self.validate(context, call) is None,
            "Fake policy/arguments mismatch",
        )
        self.store.enter_execution(context, call, policy, attempt_id)
        try:
            self.invocations.append(attempt_id)
            key = policy.idempotency_key or str(attempt_id)
            self._record("invoked", attempt_id, key)
            if policy.recovery is RecoveryKind.IDEMPOTENT:
                cached = self._lookup(key)
                if cached is not None:
                    return cached
            try:
                await asyncio.sleep(self.delay)
            except asyncio.CancelledError:
                if not self.ignore_cancel:
                    raise
                await asyncio.sleep(self.delay)
            arguments = strict_json(call.arguments_json)
            result = (
                ToolResult(
                    call_id=call.call_id,
                    status=ToolStatus.FAILED,
                    error=Failure(code=ErrorCode.TOOL_ERROR, message="Known fake failure."),
                )
                if self.fail
                else ToolResult(
                    call_id=call.call_id,
                    status=ToolStatus.SUCCEEDED,
                    text=str(arguments["a"] + arguments["b"]),
                )
            )
            self.results[key] = result
            self._record("result", attempt_id, key, result)
            return result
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
            and self.compatible(policy),
            "Query lacks matching durable reservation",
        )
        self.queries.append(query_id)
        self._record("queried", attempt_id, policy.idempotency_key or str(attempt_id))
        result = self._lookup(policy.idempotency_key or str(attempt_id))
        status = self.query_status
        if status is None:
            status = (
                (
                    QueryStatus.SUCCEEDED
                    if result.status is ToolStatus.SUCCEEDED
                    else QueryStatus.FAILED
                )
                if result
                else QueryStatus.UNKNOWN
            )
        if status not in {QueryStatus.SUCCEEDED, QueryStatus.FAILED}:
            result = None
        return QueryEvidence(
            status=status,
            adapter=policy.adapter,
            adapter_version=policy.adapter_version,
            detail="Synthetic query receipt.",
            result=result,
        )
