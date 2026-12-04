"""Maintenance reports describe the recovery protocol actually used by the job."""

import asyncio
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import artifact_body
from insrc.learning.generation import TextExecutor, TextReply
from insrc.learning.generation_retry import attempt_id, authorize_generation_retry
from insrc.learning.maintenance import MaintenancePolicy, maintain
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.store import LearningStore
from tests.test_maintenance import NOW, Embedding, Gateway, seed


@pytest.mark.parametrize("retry_enabled", (False, True))
def test_report_recovery_matches_actual_unknown_resume_protocol(
    tmp_path: Path, retry_enabled: bool
) -> None:
    class UnknownOnce(Gateway):
        sends = 0

        async def generate(self, operation: str, inputs_json: str) -> TextReply:
            self.sends += 1
            if self.sends == 1:
                return TextReply(status="unknown", error_code="timeout", may_have_been_sent=True)
            return await super().generate(operation, inputs_json)

    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        with LearningStore(tmp_path / "learning", knowledge.store_id) as learning:
            candidate = seed(knowledge, ("Read the full image before zooming.",), 0)[0]
            gateway = UnknownOnce()
            executor = TextExecutor(
                learning,
                gateway,
                uuid4(),
                retry_policy=LearningRetryPolicy() if retry_enabled else None,
            )
            operation_id = uuid4()

            def run() -> dict[str, Any]:
                return artifact_body(
                    asyncio.run(
                        maintain(
                            knowledge,
                            learning,
                            operation_id,
                            executor=executor,
                            embedding=Embedding(),
                            candidate_ids=(candidate.revision_id,),
                            created_at=NOW,
                            policy=MaintenancePolicy(reduce=False, refine=False),
                        )
                    )
                )

            report = run()
            assert gateway.sends == 1 and report["after"]["count"] == 0
            guidance = report["recovery"]
            if not retry_enabled:
                assert guidance == (
                    "Resume this operation after an explicit ancestor budget grant. Pending "
                    "embedding calls require explicit resolution after the worker stops; "
                    "only a new job may retry a resolved unknown request. Wall time includes pauses."
                )
                assert report["status"] == "partial"
                return

            assert report["status"] == "deferred"
            assert "authorize-learning-retry" in guidance
            assert "Unknown costs remain reserved" in guidance
            assert "original job deadline" in guidance
            assert "new job" not in guidance
            assert run()["status"] == "deferred" and gateway.sends == 1
            logical = UUID(
                artifact_body(learning.artifacts("generation-logical-input")[0])["operation_id"]
            )
            authorize_generation_retry(
                learning,
                logical,
                parent_attempt_id=attempt_id(logical, 0),
                reason="The first fixture call has ended; preserve its unknown cost.",
            )
            resumed = run()
            assert resumed["status"] == "completed" and resumed["after"]["count"] == 1
            assert resumed["recovery"] == guidance and gateway.sends == 2
            assert executor.scope.usage()["external_calls"] == 2
            assert run()["status"] == "completed" and gateway.sends == 2
