"""Maintenance uses the real compatible request builder, with an offline transport."""

import asyncio
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest

from insrc.domain.codec import strict_json
from insrc.learning.generation import OpenAITextGateway, TextExecutor, operation_prompt
from insrc.learning.store import LearningStore
from tests.test_learning_generation import completion, config


@pytest.mark.parametrize(
    "operation", ["maintenance_incremental", "maintenance_reduce", "maintenance_refine"]
)
def test_maintenance_wire_step_limit_usage_and_reopen(tmp_path: Path, operation: str) -> None:
    requests: list[dict[str, Any]] = []

    def reply(request: httpx.Request) -> httpx.Response:
        requests.append(strict_json(request.content.decode()))
        return httpx.Response(200, json=completion())

    gateway = OpenAITextGateway(
        config(), transport=httpx.MockTransport(reply), step_output_tokens={operation: 99}
    )
    kid, scope, opid = uuid4(), uuid4(), uuid4()
    with LearningStore(tmp_path / "learning", kid) as learning:
        executor = TextExecutor(learning, gateway, scope)
        result = asyncio.run(executor.run(opid, operation, {"items": [], "phase": operation}))
        assert strict_json(result.body_json)["status"] == "succeeded"
        assert executor.scope.usage()["external_calls"] == 1
    with LearningStore(tmp_path / "learning", kid) as learning:
        executor = TextExecutor(learning, gateway, scope)
        assert (
            asyncio.run(executor.run(opid, operation, {"items": [], "phase": operation})) == result
        )
    assert len(requests) == 1
    assert requests[0]["messages"][0]["content"].startswith(operation_prompt(operation))
    assert requests[0][config().token_parameter] == 99
    assert "tools" not in requests[0]
