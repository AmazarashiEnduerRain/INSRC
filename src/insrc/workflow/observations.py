"""Invocation observations, without claiming provider billing or causal knowledge use."""

from typing import Any

from insrc.adapters.openai_compatible import OpenAICompatibleModel
from insrc.domain.codec import to_data
from insrc.domain.contracts import ModelRequested, RunContext, StateSnapshot
from insrc.durable.ports import ModelReply, PreparedCall
from insrc.evaluation.judge import JudgeGateway, JudgeOutcome, JudgeRequest
from insrc.learning.generation import (
    TextGateway,
    TextReply,
    gateway_prompt_text,
    gateway_prompt_version,
)


class ObservedActor:
    def __init__(self, model: OpenAICompatibleModel) -> None:
        self.model = model
        self.attempts: list[dict[str, Any]] = []

    def prepare(
        self, context: RunContext, snapshot: StateSnapshot, request: ModelRequested
    ) -> PreparedCall:
        return self.model.prepare(context, snapshot, request)

    async def complete(
        self,
        context: RunContext,
        snapshot: StateSnapshot,
        request: ModelRequested,
        prepared: PreparedCall,
    ) -> ModelReply:
        record: dict[str, Any] = {"outcome": None, "may_have_been_sent": True}
        self.attempts.append(record)
        reply = await self.model.complete(context, snapshot, request, prepared)
        record.update(
            outcome=to_data(reply.outcome),
            may_have_been_sent=reply.outcome.request_may_have_been_sent,
        )
        return reply


class ObservedText:
    def __init__(self, gateway: TextGateway) -> None:
        self.gateway = gateway
        self.identity = gateway.identity
        self.cache_identity = str(getattr(gateway, "cache_identity", self.identity))
        self.legacy_identity = getattr(gateway, "legacy_identity", self.identity)
        self.max_output_tokens = gateway.max_output_tokens
        self.attempts: list[dict[str, Any]] = []

    def output_limit(self, operation: str) -> int:
        method = getattr(self.gateway, "output_limit", None)
        return int(method(operation)) if method else self.max_output_tokens

    def prompt_version(self, operation: str) -> str:
        return gateway_prompt_version(self.gateway, operation)

    def prompt_text(self, operation: str) -> str:
        return gateway_prompt_text(self.gateway, operation)

    def maintenance_binding(self) -> dict[str, object] | None:
        method = getattr(self.gateway, "maintenance_binding", None)
        result = method() if method else None
        return result if isinstance(result, dict) else None

    async def generate(self, operation: str, inputs_json: str) -> TextReply:
        record: dict[str, Any] = {
            "operation": operation,
            "outcome": None,
            "may_have_been_sent": True,
        }
        self.attempts.append(record)
        reply = await self.gateway.generate(operation, inputs_json)
        record.update(
            outcome={
                "status": reply.status,
                "usage": to_data(reply.usage),
                "error_code": reply.error_code,
            },
            may_have_been_sent=reply.may_have_been_sent,
        )
        return reply


class ObservedJudge:
    def __init__(self, judge: JudgeGateway) -> None:
        self.gateway = judge
        self.config = judge.config
        self.attempts: list[dict[str, Any]] = []

    async def judge(self, request: JudgeRequest) -> JudgeOutcome:
        record: dict[str, Any] = {"run_id": str(request.run_id), "outcome": None}
        self.attempts.append(record)
        outcome = await self.gateway.judge(request)
        record["outcome"] = to_data(outcome)
        return outcome
