"""Content-key reuse must preserve authorized retry recovery and unknown-send guards."""

import asyncio
from pathlib import Path
from uuid import uuid4

import pytest

from insrc.learning.contracts import artifact_body
from insrc.learning.generation import GenerationBudget, TextExecutor, TextReply
from insrc.learning.generation_retry import attempt_id
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.store import LearningStore

KEY = "a" * 64
POLICY = LearningRetryPolicy(initial_delay_seconds=0, max_delay_seconds=0)


class InterruptedSend(BaseException):
    pass


class RecoveringCaption:
    identity = "caption-recovery-fixture/v1"
    max_output_tokens = 128

    def __init__(self, *, interrupted: bool = False, unknown_count: int = 1) -> None:
        self.calls = 0
        self.interrupted = interrupted
        self.unknown_count = unknown_count

    async def generate(self, operation: str, inputs_json: str) -> TextReply:
        self.calls += 1
        if self.calls <= self.unknown_count:
            if self.interrupted:
                raise InterruptedSend
            return TextReply(status="unknown", error_code="timeout", may_have_been_sent=True)
        return TextReply(status="succeeded", text="Recovered caption")


@pytest.mark.parametrize("interrupted", [False, True])
@pytest.mark.parametrize("consumer_retry", [False, True])
def test_authorized_caption_recovery_survives_reopen_and_is_reusable(
    tmp_path: Path, interrupted: bool, consumer_retry: bool
) -> None:
    gateway = RecoveringCaption(interrupted=interrupted)
    store_id, scope_id, operation_id = uuid4(), uuid4(), uuid4()
    original_inputs: dict[str, object] = {"trajectory_id": "original"}
    with LearningStore(tmp_path, store_id) as store:
        owner = TextExecutor(store, gateway, scope_id, retry_policy=POLICY)
        if interrupted:
            with pytest.raises(InterruptedSend):
                asyncio.run(owner.run(operation_id, "caption", original_inputs, cache_key=KEY))
        else:
            first = asyncio.run(
                owner.try_run(operation_id, "caption", original_inputs, cache_key=KEY)
            )
            assert artifact_body(first)["status"] == "deferred"
        assert gateway.calls == 1

    with LearningStore(tmp_path, store_id) as store:
        owner = TextExecutor(store, gateway, scope_id, retry_policy=POLICY)
        consumer = TextExecutor(
            store, gateway, uuid4(), retry_policy=POLICY if consumer_retry else None
        )
        consumer_id = uuid4()
        for authorized in (False, True):
            if authorized:
                owner.authorize_retry(
                    operation_id,
                    parent_attempt_id=attempt_id(operation_id, 0),
                    reason="Explicit recovery of the original caption",
                )
            else:
                pending = asyncio.run(
                    owner.try_run(operation_id, "caption", original_inputs, cache_key=KEY)
                )
                assert artifact_body(pending)["status"] == "deferred"
            # Authorization belongs to the original task, not a new scope/trajectory.
            pending = asyncio.run(
                consumer.try_run(consumer_id, "caption", {"trajectory_id": "new"}, cache_key=KEY)
            )
            assert artifact_body(pending)["status"] == "deferred"
            assert gateway.calls == 1
        recovered = asyncio.run(owner.run(operation_id, "caption", original_inputs, cache_key=KEY))
        assert artifact_body(recovered)["status"] == "succeeded"
        assert gateway.calls == 2 and len(store.attempts()) == 2

        reused = asyncio.run(
            consumer.run(consumer_id, "caption", {"trajectory_id": "new"}, cache_key=KEY)
        )
        assert reused == recovered and gateway.calls == 2
        assert consumer.scope.usage()["external_calls"] == 0
        assert consumer.scope.usage()["cache_hits"] == 1
        assert (
            asyncio.run(owner.run(operation_id, "caption", original_inputs, cache_key=KEY))
            == recovered
        )


def test_each_unknown_caption_attempt_needs_its_own_authorization(tmp_path: Path) -> None:
    gateway = RecoveringCaption(unknown_count=2)
    with LearningStore(tmp_path, uuid4()) as store:
        owner = TextExecutor(store, gateway, uuid4(), retry_policy=POLICY)
        consumer = TextExecutor(store, gateway, uuid4())
        operation_id = uuid4()
        for index in range(2):
            pending = asyncio.run(owner.try_run(operation_id, "caption", {}, cache_key=KEY))
            assert artifact_body(pending)["status"] == "deferred"
            assert gateway.calls == index + 1
            pending = asyncio.run(consumer.try_run(uuid4(), "caption", {}, cache_key=KEY))
            assert artifact_body(pending)["status"] == "deferred"
            owner.authorize_retry(
                operation_id,
                parent_attempt_id=attempt_id(operation_id, index),
                reason=f"Explicit recovery of attempt {index}",
            )
        recovered = asyncio.run(owner.run(operation_id, "caption", {}, cache_key=KEY))
        assert artifact_body(recovered)["status"] == "succeeded" and gateway.calls == 3
        assert asyncio.run(consumer.run(uuid4(), "caption", {}, cache_key=KEY)) == recovered
        assert gateway.calls == 3


def test_authorized_caption_retry_still_enforces_original_budget(tmp_path: Path) -> None:
    gateway = RecoveringCaption()
    with LearningStore(tmp_path, uuid4()) as store:
        owner = TextExecutor(
            store, gateway, uuid4(), GenerationBudget(max_calls=1), retry_policy=POLICY
        )
        operation_id = uuid4()
        first = asyncio.run(owner.try_run(operation_id, "caption", {}, cache_key=KEY))
        assert artifact_body(first)["status"] == "deferred"
        owner.authorize_retry(
            operation_id,
            parent_attempt_id=attempt_id(operation_id, 0),
            reason="Authorization does not enlarge the caption budget",
        )
        blocked = asyncio.run(owner.try_run(operation_id, "caption", {}, cache_key=KEY))
        assert artifact_body(blocked)["error_code"] == "generation_budget_exhausted"
        assert gateway.calls == 1 and len(store.attempts()) == 1
