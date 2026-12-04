"""Policy preflight and maintenance format repair keep source gates and unit limits."""

import asyncio
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from insrc.domain.codec import ContractError, strict_json
from insrc.knowledge.contracts import canonical
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import artifact_body
from insrc.learning.generation import TextExecutor, TextReply
from insrc.learning.maintenance import MaintenancePolicy, maintain
from insrc.learning.retry import LearningRetryPolicy, retry_delay
from insrc.learning.store import LearningStore
from tests.test_maintenance import NOW, Embedding, Gateway, seed


@pytest.mark.parametrize(
    "options",
    (
        {"max_attempts": 4},
        {"max_attempts": True},
        {"max_format_retries": 2},
        {"initial_delay_seconds": float("nan")},
        {"max_delay_seconds": float("inf")},
        {"initial_delay_seconds": 3, "max_delay_seconds": 2},
    ),
)
def test_invalid_retry_policy_rejected(options: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        LearningRetryPolicy(**options)


def test_delay_never_shortens_retry_after_or_retries_unknown_send() -> None:
    policy = LearningRetryPolicy()
    assert retry_delay(policy, 0, error_code="http_error", http_status=429, retry_after=3) is None
    assert retry_delay(policy, 0, error_code="http_error", http_status=429, retry_after=1.5) == 1.5
    assert retry_delay(policy, 0, error_code="timeout", may_have_been_sent=True) is None
    assert retry_delay(policy, 0, error_code="timeout", may_have_been_sent=False) == 0.25
    assert retry_delay(policy, 2, error_code="http_error", http_status=503) is None


@pytest.mark.parametrize("foreign", (False, True))
def test_maintenance_one_unit_can_repair_shape_but_never_retries_foreign_source(
    tmp_path: Path, foreign: bool
) -> None:
    class DamagedFirst(Gateway):
        sends = 0

        async def generate(self, operation: str, inputs_json: str) -> TextReply:
            self.sends += 1
            if self.sends == 1:
                text = (
                    canonical(
                        {"action": "keep", "parent_ids": [str(uuid4())], "reason": "Foreign source"}
                    )
                    if foreign
                    else "{broken"
                )
                return TextReply(status="succeeded", text=text, may_have_been_sent=True)
            return await super().generate(operation, inputs_json)

    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        with LearningStore(tmp_path / "learning", knowledge.store_id) as learning:
            candidate = seed(knowledge, ("Inspect all image regions.",), 0)[0]
            gateway = DamagedFirst()
            executor = TextExecutor(
                learning,
                gateway,
                uuid4(),
                retry_policy=LearningRetryPolicy(
                    initial_delay_seconds=0,
                    max_delay_seconds=0,
                ),
            )
            report = asyncio.run(
                maintain(
                    knowledge,
                    learning,
                    uuid4(),
                    executor=executor,
                    embedding=Embedding(),
                    candidate_ids=(candidate.revision_id,),
                    created_at=NOW,
                    policy=MaintenancePolicy(
                        reduce=False, refine=False, max_units=1, max_model_calls=2
                    ),
                )
            )
            assert gateway.sends == (1 if foreign else 2)
            assert artifact_body(report)["after"]["count"] == (0 if foreign else 1)
            assert len(learning.attempts()) == gateway.sends
            assert strict_json(report.body_json)["counters"]["published"] == (0 if foreign else 1)
