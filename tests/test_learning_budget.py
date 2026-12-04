"""Physical model cost, cache reuse and recovery across generation budget boundaries."""

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4, uuid5

import httpx
import pytest

from insrc.adapters.openai_compatible import ModelConfig
from insrc.domain.codec import ContractError, strict_json, to_data
from insrc.domain.model_io import ModelUsage
from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import digest
from insrc.learning.contracts import KnowledgeArtifact, make_artifact
from insrc.learning.generation import (
    GenerationBudget,
    GenerationRejected,
    GenerationScope,
    OpenAITextGateway,
    TextExecutor,
    TextReply,
)
from insrc.learning.store import LearningStore


class Replies:
    identity = "budget-fixture/v1"
    max_output_tokens = 128

    def __init__(self, *replies: TextReply) -> None:
        self.replies = replies
        self.calls = 0

    async def generate(self, operation: str, inputs_json: str) -> TextReply:
        result = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return result


def succeeded(usage: ModelUsage | None = None) -> TextReply:
    return TextReply(
        status="succeeded",
        text="Public guidance.",
        may_have_been_sent=True,
        usage=usage or ModelUsage(),
    )


def test_cached_content_remains_available_after_external_call_budget_is_exhausted(
    tmp_path: Path,
) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Replies(succeeded())
        executor = TextExecutor(store, gateway, uuid4(), GenerationBudget(max_calls=1))
        original_id = uuid4()
        original = asyncio.run(executor.run(original_id, "extract", {"input": 1}))
        for _ in range(3):
            assert asyncio.run(executor.run(uuid4(), "extract", {"input": 1})) == original
        assert strict_json(original.body_json)["attempt_id"] == str(original_id)
        with pytest.raises(GenerationRejected, match="generation_budget_exhausted"):
            asyncio.run(executor.run(uuid4(), "extract", {"input": 2}))
        assert gateway.calls == 1


def test_successful_content_is_reused_across_budget_scopes(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Replies(succeeded())
        first = TextExecutor(store, gateway, uuid4(), GenerationBudget(max_calls=1))
        result = asyncio.run(first.run(uuid4(), "extract", {"input": 1}))
        second = TextExecutor(store, gateway, uuid4(), GenerationBudget(max_calls=1))
        assert asyncio.run(second.run(uuid4(), "extract", {"input": 1})) == result
        asyncio.run(second.run(uuid4(), "extract", {"input": 2}))
        assert gateway.calls == 2


def test_reported_output_usage_releases_unused_reservation_and_survives_reopen(
    tmp_path: Path,
) -> None:
    scope = uuid4()
    budget = GenerationBudget(max_reserved_output_tokens=140)
    gateway = Replies(succeeded(ModelUsage(input_tokens=7, output_tokens=11, total_tokens=18)))
    with LearningStore(tmp_path, uuid4()) as store:
        executor = TextExecutor(store, gateway, scope, budget)
        asyncio.run(executor.run(uuid4(), "extract", {"input": 1}))
    with LearningStore(tmp_path) as store:
        executor = TextExecutor(store, gateway, scope, budget)
        asyncio.run(executor.run(uuid4(), "extract", {"input": 2}))
        with pytest.raises(GenerationRejected, match="generation_budget_exhausted"):
            asyncio.run(executor.run(uuid4(), "extract", {"input": 3}))
        assert gateway.calls == 2


def test_usage_above_requested_output_cap_is_not_clamped_to_reservation(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Replies(
            succeeded(ModelUsage(input_tokens=7, output_tokens=300, total_tokens=307))
        )
        executor = TextExecutor(
            store, gateway, uuid4(), GenerationBudget(max_reserved_output_tokens=256)
        )
        asyncio.run(executor.run(uuid4(), "extract", {"input": 1}))
        assert executor.scope.usage()["known_output_tokens"] == 300
        assert executor.scope.usage()["output_tokens"] == 300
        with pytest.raises(GenerationRejected, match="generation_budget_exhausted"):
            asyncio.run(executor.run(uuid4(), "extract", {"input": 2}))
        assert gateway.calls == 1


def test_unknown_sent_usage_remains_reserved_after_reopen(tmp_path: Path) -> None:
    scope = uuid4()
    budget = GenerationBudget(max_reserved_output_tokens=140)
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Replies(
            TextReply(status="unknown", error_code="timeout", may_have_been_sent=True)
        )
        executor = TextExecutor(store, gateway, scope, budget)
        asyncio.run(executor.run(uuid4(), "extract", {"input": 1}))
    with LearningStore(tmp_path) as store:
        gateway = Replies(succeeded())
        executor = TextExecutor(store, gateway, scope, budget)
        usage = executor.scope.usage()
        assert usage["external_calls"] == 1 and usage["unknown_usage_attempts"] == 1
        assert usage["output_tokens"] == 128 and usage["known_output_tokens"] == 0
        with pytest.raises(GenerationRejected, match="generation_budget_exhausted"):
            asyncio.run(executor.run(uuid4(), "extract", {"input": 1}))
        assert gateway.calls == 0


@pytest.mark.parametrize(
    "usage",
    [
        ModelUsage(),
        ModelUsage(input_tokens=7, total_tokens=18),
        ModelUsage(input_tokens=7, output_tokens=11, total_tokens=9),
        ModelUsage(input_tokens=7, output_tokens=11, total_tokens=18, reasoning_output_tokens=12),
        ModelUsage(input_tokens=7, output_tokens=11, total_tokens=18, cached_input_tokens=8),
    ],
    ids=[
        "missing",
        "missing-output",
        "inconsistent-total",
        "reasoning-over-output",
        "cache-over-input",
    ],
)
def test_missing_or_inconsistent_usage_cannot_release_output_reservation(
    tmp_path: Path, usage: ModelUsage
) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Replies(succeeded(usage))
        executor = TextExecutor(
            store, gateway, uuid4(), GenerationBudget(max_reserved_output_tokens=140)
        )
        asyncio.run(executor.run(uuid4(), "extract", {"input": 1}))
        with pytest.raises(GenerationRejected, match="generation_budget_exhausted"):
            asyncio.run(executor.run(uuid4(), "extract", {"input": 2}))
        assert gateway.calls == 1


def test_known_unsent_failure_releases_external_quota_but_preserves_failed_operation(
    tmp_path: Path,
) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Replies(
            TextReply(status="failed", error_code="credential_unavailable"), succeeded()
        )
        executor = TextExecutor(
            store,
            gateway,
            uuid4(),
            GenerationBudget(max_calls=1, max_input_bytes=2, max_reserved_output_tokens=128),
        )
        old_id = uuid4()
        failed = asyncio.run(executor.run(old_id, "extract", {}))
        retried = asyncio.run(executor.run(uuid4(), "extract", {}))
        assert strict_json(retried.body_json)["status"] == "succeeded"
        assert asyncio.run(executor.run(old_id, "extract", {})) == failed
        assert gateway.calls == 2


@pytest.mark.parametrize("status", ["failed", "unknown"])
def test_sent_failure_counts_known_usage_and_new_operation_can_retry_same_content(
    tmp_path: Path, status: str
) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Replies(
            TextReply(
                status=status,
                error_code="invalid_response" if status == "failed" else "timeout",
                may_have_been_sent=True,
                usage=ModelUsage(input_tokens=7, output_tokens=11, total_tokens=18),
            ),
            succeeded(ModelUsage(input_tokens=7, output_tokens=11, total_tokens=18)),
        )
        executor = TextExecutor(
            store, gateway, uuid4(), GenerationBudget(max_calls=2, max_reserved_output_tokens=140)
        )
        old_id = uuid4()
        old = asyncio.run(executor.run(old_id, "extract", {"input": 1}))
        retried = asyncio.run(executor.run(uuid4(), "extract", {"input": 1}))
        assert strict_json(retried.body_json)["status"] == "succeeded"
        assert retried != old
        assert asyncio.run(executor.run(old_id, "extract", {"input": 1})) == old
        with pytest.raises(GenerationRejected, match="generation_budget_exhausted"):
            asyncio.run(executor.run(uuid4(), "extract", {"input": 2}))
        assert gateway.calls == 2


def test_pending_same_content_cannot_be_resent_under_another_operation(tmp_path: Path) -> None:
    class Interrupted(BaseException):
        pass

    class Crashing(Replies):
        async def generate(self, operation: str, inputs_json: str) -> TextReply:
            self.calls += 1
            raise Interrupted

    scope = uuid4()
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Crashing()
        executor = TextExecutor(store, gateway, scope)
        with pytest.raises(Interrupted):
            asyncio.run(executor.run(uuid4(), "extract", {"input": 1}))
        assert gateway.calls == 1
    with LearningStore(tmp_path) as store:
        recovery = Replies(succeeded())
        executor = TextExecutor(store, recovery, scope)
        with pytest.raises(GenerationRejected, match="generation_in_progress_or_interrupted"):
            asyncio.run(executor.run(uuid4(), "extract", {"input": 1}))
        assert recovery.calls == 0


def test_child_scopes_share_parent_external_allowance_and_report_physical_cost_once(
    tmp_path: Path,
) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Replies(succeeded(ModelUsage(input_tokens=7, output_tokens=11, total_tokens=18)))
        parent = TextExecutor(store, gateway, uuid4(), GenerationBudget(max_calls=2))
        first = parent.child(uuid4(), GenerationBudget(max_calls=2))
        second = parent.child(uuid4(), GenerationBudget(max_calls=2))
        one = asyncio.run(first.run(uuid4(), "extract", {"input": 1}))
        assert asyncio.run(second.run(uuid4(), "extract", {"input": 1})) == one
        asyncio.run(second.run(uuid4(), "extract", {"input": 2}))
        with pytest.raises(GenerationRejected, match="generation_budget_exhausted"):
            asyncio.run(first.run(uuid4(), "extract", {"input": 3}))
        total = parent.scope.usage()
        assert total["external_calls"] == 2 and total["physical_attempts"] == 2
        assert total["known_output_tokens"] == 22 and total["output_tokens"] == 22
        assert total["known_input_tokens"] == 14 and total["cache_hits"] == 1
        assert first.scope.usage()["external_calls"] == 1
        assert second.scope.usage()["external_calls"] == 1


def test_exhausted_sample_subbudget_does_not_exhaust_an_independent_sample(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Replies(succeeded())
        parent = TextExecutor(store, gateway, uuid4(), GenerationBudget(max_calls=3))
        first = parent.child(uuid4(), GenerationBudget(max_calls=1))
        second = parent.child(uuid4(), GenerationBudget(max_calls=1))
        asyncio.run(first.run(uuid4(), "extract", {"input": 1}))
        with pytest.raises(GenerationRejected, match="generation_budget_exhausted"):
            asyncio.run(first.run(uuid4(), "extract", {"input": 2}))
        asyncio.run(second.run(uuid4(), "extract", {"input": 2}))
        assert gateway.calls == 2
        assert parent.scope.usage()["external_calls"] == 2


def test_caption_sibling_observes_cost_without_spending_knowledge_allowance(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        root = GenerationScope(store, uuid4())
        gateway = Replies(succeeded(ModelUsage(input_tokens=7, output_tokens=11, total_tokens=18)))
        caption = TextExecutor(
            store,
            gateway,
            uuid4(),
            GenerationBudget(max_calls=1, max_reserved_output_tokens=128),
            parent=root,
            observe_only=True,
            category="caption",
        )
        knowledge = TextExecutor(
            store, gateway, uuid4(), GenerationBudget(max_calls=1), parent=root
        )
        # The caption transport is a fixture: this exercises resource policy, not image generation.
        for index in range(3):
            asyncio.run(caption.run(uuid4(), "extract", {"caption_fixture": index}))
        asyncio.run(knowledge.run(uuid4(), "extract", {"sample": 1}))
        with pytest.raises(GenerationRejected, match="generation_budget_exhausted"):
            asyncio.run(knowledge.run(uuid4(), "extract", {"sample": 2}))
        assert gateway.calls == 4
        assert caption.scope.usage()["external_calls"] == 3
        assert knowledge.scope.usage()["external_calls"] == 1
        assert root.usage()["external_calls"] == 4
        assert root.usage()["known_output_tokens"] == 44


def test_observation_scope_still_freezes_local_attempt_and_timeout_policy(tmp_path: Path) -> None:
    scope = uuid4()
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Replies(succeeded())
        original = GenerationBudget(max_local_attempts=2, timeout_seconds=10)
        TextExecutor(store, gateway, scope, original, observe_only=True, category="caption")
        for changed in (
            replace(original, max_local_attempts=3),
            replace(original, timeout_seconds=20),
        ):
            with pytest.raises(StoreError, match="binding_conflict"):
                TextExecutor(store, gateway, scope, changed, observe_only=True, category="caption")


def test_explicit_job_ceiling_includes_caption_and_knowledge(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        root = GenerationScope(store, uuid4(), GenerationBudget(max_calls=1))
        gateway = Replies(succeeded())
        caption = TextExecutor(
            store, gateway, uuid4(), parent=root, observe_only=True, category="caption"
        )
        knowledge = TextExecutor(store, gateway, uuid4(), parent=root)
        asyncio.run(caption.run(uuid4(), "extract", {"caption_fixture": 1}))
        with pytest.raises(GenerationRejected, match="generation_budget_exhausted"):
            asyncio.run(knowledge.run(uuid4(), "extract", {"sample": 1}))
        assert gateway.calls == 1 and root.usage()["external_calls"] == 1


def test_changing_model_in_scope_does_not_reset_allowance(tmp_path: Path) -> None:
    scope = uuid4()
    budget = GenerationBudget(max_calls=1)
    with LearningStore(tmp_path, uuid4()) as store:
        first = Replies(succeeded())
        executor = TextExecutor(store, first, scope, budget)
        asyncio.run(executor.run(uuid4(), "extract", {}))
    with LearningStore(tmp_path) as store:
        replacement = Replies(succeeded())
        replacement.identity = "another-budget-fixture/v1"
        executor = TextExecutor(store, replacement, scope, budget)
        with pytest.raises(GenerationRejected, match="generation_budget_exhausted"):
            asyncio.run(executor.run(uuid4(), "extract", {}))
        assert replacement.calls == 0
        assert executor.scope.usage()["external_calls"] == 1


def test_unsent_failures_are_bounded_by_local_attempt_limit(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Replies(TextReply(status="failed", error_code="credential_unavailable"))
        executor = TextExecutor(
            store, gateway, uuid4(), GenerationBudget(max_calls=1, max_local_attempts=2)
        )
        for _ in range(2):
            result = asyncio.run(executor.run(uuid4(), "extract", {}))
            assert strict_json(result.body_json)["status"] == "failed"
        with pytest.raises(GenerationRejected):
            asyncio.run(executor.run(uuid4(), "extract", {}))
        assert gateway.calls == 2
        assert executor.scope.usage()["external_calls"] == 0
        assert executor.scope.usage()["local_attempts"] == 2


def test_budget_deferral_can_resume_after_another_inflight_attempt_settles(tmp_path: Path) -> None:
    async def scenario(store: LearningStore) -> None:
        entered, release = asyncio.Event(), asyncio.Event()

        class Blocking(Replies):
            async def generate(self, operation: str, inputs_json: str) -> TextReply:
                self.calls += 1
                if self.calls == 1:
                    entered.set()
                    await release.wait()
                return succeeded(ModelUsage(input_tokens=7, output_tokens=11, total_tokens=18))

        gateway = Blocking()
        executor = TextExecutor(
            store, gateway, uuid4(), GenerationBudget(max_reserved_output_tokens=140)
        )
        pending_id, deferred_id = uuid4(), uuid4()
        pending = asyncio.create_task(executor.run(pending_id, "extract", {"input": 1}))
        await asyncio.wait_for(entered.wait(), 5)
        try:
            deferred = await executor.try_run(deferred_id, "extract", {"input": 2})
            assert deferred.kind == "generation-rejection"
            body = strict_json(deferred.body_json)
            assert body["status"] == "deferred"
            assert body["error_code"] == "generation_budget_exhausted"
            assert store.attempt(deferred_id) is None
            duplicate = await executor.try_run(uuid4(), "extract", {"input": 1})
            assert strict_json(duplicate.body_json)["status"] == "deferred"
            assert (
                strict_json(duplicate.body_json)["error_code"]
                == "generation_in_progress_or_interrupted"
            )
            assert gateway.calls == 1
        finally:
            release.set()
            await asyncio.wait_for(pending, 5)
        resumed = await executor.try_run(deferred_id, "extract", {"input": 2})
        assert resumed.kind == "generation"
        assert strict_json(resumed.body_json)["status"] == "succeeded"
        assert gateway.calls == 2
        assert executor.scope.usage()["external_calls"] == 2
        assert executor.scope.usage()["output_tokens"] == 22

    with LearningStore(tmp_path, uuid4()) as store:
        asyncio.run(scenario(store))


def test_committed_result_before_finish_is_recovered_without_resend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Interrupted(BaseException):
        pass

    scope, operation = uuid4(), uuid4()
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Replies(succeeded(ModelUsage(input_tokens=7, output_tokens=11, total_tokens=18)))
        executor = TextExecutor(store, gateway, scope)

        def interrupt_finish(*args: object) -> None:
            raise Interrupted

        monkeypatch.setattr(store, "finish", interrupt_finish)
        with pytest.raises(Interrupted):
            asyncio.run(executor.run(operation, "extract", {}))
        attempt = store.attempt(operation)
        assert attempt is not None and attempt.outcome_artifact_id is None
        assert gateway.calls == 1
    with LearningStore(tmp_path) as store:
        recovered_gateway = Replies(succeeded())
        executor = TextExecutor(store, recovered_gateway, scope)
        result = asyncio.run(executor.run(operation, "extract", {}))
        assert strict_json(result.body_json)["status"] == "succeeded"
        assert recovered_gateway.calls == 0
        attempt = store.attempt(operation)
        assert attempt is not None and attempt.outcome_artifact_id == result.artifact_id
        assert executor.scope.usage()["external_calls"] == 1
        assert executor.scope.usage()["output_tokens"] == 11


def test_committed_cache_use_before_binding_recovers_at_local_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Interrupted(BaseException):
        pass

    scope, operation = uuid4(), uuid4()
    budget = GenerationBudget(max_local_attempts=2)
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Replies(succeeded())
        executor = TextExecutor(store, gateway, scope, budget)
        original = asyncio.run(executor.run(uuid4(), "extract", {}))
        bind = store.bind

        def interrupt_cache_binding(key: UUID, artifact_id: str) -> KnowledgeArtifact:
            if key == uuid5(operation, "generation-cache"):
                raise Interrupted
            return bind(key, artifact_id)

        monkeypatch.setattr(store, "bind", interrupt_cache_binding)
        with pytest.raises(Interrupted):
            asyncio.run(executor.run(operation, "extract", {}))
        assert gateway.calls == 1
    with LearningStore(tmp_path) as store:
        gateway = Replies(succeeded())
        executor = TextExecutor(store, gateway, scope, budget)
        assert asyncio.run(executor.run(operation, "extract", {})) == original
        assert gateway.calls == 0
        usage = executor.scope.usage()
        assert usage["external_calls"] == 1 and usage["cache_hits"] == 1
        assert usage["local_attempts"] == 2


def test_same_interrupted_operation_is_not_implicitly_retried(tmp_path: Path) -> None:
    class Interrupted(BaseException):
        pass

    class Crashing(Replies):
        async def generate(self, operation: str, inputs_json: str) -> TextReply:
            self.calls += 1
            raise Interrupted

    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Crashing()
        executor = TextExecutor(store, gateway, uuid4())
        operation = uuid4()
        with pytest.raises(Interrupted):
            asyncio.run(executor.run(operation, "extract", {}))
        with pytest.raises(StoreError, match="generation_in_progress_or_interrupted"):
            asyncio.run(executor.run(operation, "extract", {}))
        assert gateway.calls == 1


def test_step_output_caps_control_wire_request_and_distinguish_cached_content(
    tmp_path: Path,
) -> None:
    requests: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(strict_json(request.content.decode()))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Public guidance."},
                    }
                ],
                "usage": {"prompt_tokens": 7, "completion_tokens": 11, "total_tokens": 18},
            },
        )

    config = ModelConfig(
        base_url="http://127.0.0.1:1/v1",
        model="offline-budget-fixture",
        api_key_env=None,
        allow_loopback_http=True,
        max_output_tokens=128,
    )
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = OpenAITextGateway(
            config,
            step_output_tokens={"extract": 64, "merge": 96},
            transport=httpx.MockTransport(respond),
        )
        scope = uuid4()
        executor = TextExecutor(store, gateway, scope)
        asyncio.run(executor.run(uuid4(), "extract", {}))
        asyncio.run(executor.run(uuid4(), "merge", {}))
        assert [item["max_completion_tokens"] for item in requests] == [64, 96]
        replacement = OpenAITextGateway(
            config,
            step_output_tokens={"extract": 32, "merge": 96},
            transport=httpx.MockTransport(respond),
        )
        changed = TextExecutor(store, replacement, scope)
        asyncio.run(changed.run(uuid4(), "extract", {}))
        assert [item["max_completion_tokens"] for item in requests] == [64, 96, 32]
        assert changed.scope.usage()["external_calls"] == 3


def test_step_can_select_another_model_without_splitting_budget(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        extract = Replies(succeeded())
        merge = Replies(succeeded())
        merge.identity = "merge-budget-fixture/v1"
        executor = TextExecutor(
            store,
            extract,
            uuid4(),
            GenerationBudget(max_calls=2),
            gateways={"merge": merge},
        )
        asyncio.run(executor.run(uuid4(), "extract", {}))
        merged = asyncio.run(executor.run(uuid4(), "merge", {}))
        assert strict_json(merged.body_json)["model"] == merge.identity
        with pytest.raises(GenerationRejected, match="generation_budget_exhausted"):
            asyncio.run(executor.run(uuid4(), "adapt", {}))
        assert extract.calls == 1 and merge.calls == 1
        assert executor.scope.usage()["external_calls"] == 2


def test_legacy_budget_and_cache_aliases_keep_spending_without_rewriting_history(
    tmp_path: Path,
) -> None:
    scope, physical, alias = uuid4(), uuid4(), uuid4()
    budget = GenerationBudget(max_calls=1)
    legacy_budget = to_data(budget)
    legacy_budget.pop("max_local_attempts")
    with LearningStore(tmp_path, uuid4()) as store:
        budget_artifact = store.put(
            make_artifact(
                "generation-budget",
                {
                    "scope_id": str(scope),
                    "budget": legacy_budget,
                    "model": "old-model/v1",
                    "max_output_tokens": 128,
                },
            )
        )
        store.bind(uuid5(scope, "generation-budget"), budget_artifact.artifact_id)
        request = store.put(
            make_artifact(
                "generation-request",
                {
                    "operation": "extract",
                    "inputs_json": "{}",
                    "model": "old-model/v1",
                    "prompt_version": "text-knowledge/v1",
                    "prompt_sha256": digest("old prompt"),
                    "input_bytes": 2,
                    "reserved_output_tokens": 128,
                },
                (budget_artifact.artifact_id,),
            )
        )
        store.reserve(physical, request.artifact_id)
        outcome = store.put(
            make_artifact(
                "generation",
                {
                    "status": "succeeded",
                    "text": "Public old guidance.",
                    "operation": "extract",
                    "model": "old-model/v1",
                    "prompt_version": "text-knowledge/v1",
                    "attempt_id": str(physical),
                    "error_code": None,
                    "usage": to_data(ModelUsage(input_tokens=7, output_tokens=11, total_tokens=18)),
                    "may_have_been_sent": True,
                    "elapsed_ms": 1,
                },
                (request.artifact_id,),
            )
        )
        store.finish(physical, outcome.artifact_id)
        store.reserve(alias, request.artifact_id)
        store.finish(alias, outcome.artifact_id)
    with LearningStore(tmp_path) as store:
        gateway = Replies(succeeded())
        executor = TextExecutor(store, gateway, scope, budget)
        assert store.binding(uuid5(scope, "generation-budget")) == budget_artifact
        usage = executor.scope.usage()
        assert usage["external_calls"] == 1 and usage["physical_attempts"] == 1
        assert usage["cache_hits"] == 1 and usage["output_tokens"] == 11
        with pytest.raises(GenerationRejected, match="generation_budget_exhausted"):
            asyncio.run(executor.run(uuid4(), "extract", {"input": "new"}))
        assert gateway.calls == 0


def test_explicit_budget_extension_resumes_deferred_work_and_preserves_spending_on_reopen(
    tmp_path: Path,
) -> None:
    scope, deferred_id, extension_id = uuid4(), uuid4(), uuid4()
    original = GenerationBudget(max_calls=1)
    enlarged = replace(original, max_calls=2)
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Replies(succeeded())
        executor = TextExecutor(store, gateway, scope, original)
        scope_artifact_id = executor.scope.artifact.artifact_id
        asyncio.run(executor.run(uuid4(), "extract", {"input": 1}))
        deferred = asyncio.run(executor.try_run(deferred_id, "extract", {"input": 2}))
        assert strict_json(deferred.body_json)["status"] == "deferred"
        grant = executor.scope.extend_budget(
            extension_id, enlarged, reason="Explicit fixture grant"
        )
        assert executor.scope.artifact.artifact_id == scope_artifact_id
        assert executor.scope.budget == enlarged
        assert executor.scope.usage()["external_calls"] == 1
        assert (
            executor.scope.extend_budget(extension_id, enlarged, reason="Explicit fixture grant")
            == grant
        )
        completed = asyncio.run(executor.try_run(deferred_id, "extract", {"input": 2}))
        assert strict_json(completed.body_json)["status"] == "succeeded"
        assert gateway.calls == 2
    with LearningStore(tmp_path) as store:
        gateway = Replies(succeeded())
        executor = TextExecutor(store, gateway, scope, original)
        assert executor.scope.artifact.artifact_id == scope_artifact_id
        assert executor.scope.budget == enlarged
        assert executor.scope.usage()["external_calls"] == 2
        assert asyncio.run(executor.try_run(deferred_id, "extract", {"input": 2})) == completed
        denied = asyncio.run(executor.try_run(uuid4(), "extract", {"input": 3}))
        assert strict_json(denied.body_json)["status"] == "deferred"
        assert gateway.calls == 0


def test_budget_extension_is_monotonic_and_operation_identity_is_immutable(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        scope = GenerationScope(store, uuid4(), GenerationBudget(max_calls=2))
        operation = uuid4()
        enlarged = GenerationBudget(max_calls=3)
        grant = scope.extend_budget(operation, enlarged, reason="Explicit fixture grant")
        with pytest.raises((ContractError, StoreError)):
            scope.extend_budget(operation, replace(enlarged, max_calls=4), reason="Changed grant")
        with pytest.raises((ContractError, StoreError)):
            scope.extend_budget(uuid4(), replace(enlarged, max_calls=2), reason="Invalid reduction")
        assert scope.budget == enlarged
        assert scope.extend_budget(operation, enlarged, reason="Explicit fixture grant") == grant


def test_committed_budget_extension_before_binding_is_recovered_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Interrupted(BaseException):
        pass

    scope_id, operation = uuid4(), uuid4()
    initial, enlarged = GenerationBudget(max_calls=1), GenerationBudget(max_calls=2)
    with LearningStore(tmp_path, uuid4()) as store:
        scope = GenerationScope(store, scope_id, initial)
        original_bind = store.bind

        def interrupted_bind(key: UUID, artifact_id: str) -> KnowledgeArtifact:
            if key == uuid5(operation, "budget-extension"):
                raise Interrupted
            return original_bind(key, artifact_id)

        monkeypatch.setattr(store, "bind", interrupted_bind)
        with pytest.raises(Interrupted):
            scope.extend_budget(operation, enlarged, reason="Explicit fixture grant")
        assert len(store.artifacts("generation-budget-extension")) == 1
    with LearningStore(tmp_path) as store:
        scope = GenerationScope(store, scope_id, initial)
        assert scope.budget == enlarged
        extension = scope.extend_budget(operation, enlarged, reason="Explicit fixture grant")
        assert store.binding(uuid5(operation, "budget-extension")) == extension
        assert len(store.artifacts("generation-budget-extension")) == 1


def test_child_budget_extension_cannot_bypass_parent_ceiling(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Replies(succeeded())
        parent = TextExecutor(store, gateway, uuid4(), GenerationBudget(max_calls=1))
        child = parent.child(uuid4(), GenerationBudget(max_calls=1))
        asyncio.run(child.run(uuid4(), "extract", {"input": 1}))
        child.scope.extend_budget(uuid4(), GenerationBudget(max_calls=2), reason="Child grant")
        pending_id = uuid4()
        denied = asyncio.run(child.try_run(pending_id, "extract", {"input": 2}))
        assert strict_json(denied.body_json)["status"] == "deferred"
        assert gateway.calls == 1
        parent.scope.extend_budget(uuid4(), GenerationBudget(max_calls=2), reason="Parent grant")
        resumed = asyncio.run(child.try_run(pending_id, "extract", {"input": 2}))
        assert strict_json(resumed.body_json)["status"] == "succeeded"
        assert gateway.calls == 2
        assert parent.scope.usage()["external_calls"] == child.scope.usage()["external_calls"] == 2


def test_caller_rejected_success_is_not_content_cache_but_original_fact_remains(
    tmp_path: Path,
) -> None:
    scope, original_id, alias_id = uuid4(), uuid4(), uuid4()
    budget = GenerationBudget(max_calls=2)
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Replies(succeeded(ModelUsage(input_tokens=7, output_tokens=11, total_tokens=18)))
        executor = TextExecutor(store, gateway, scope, budget)
        original = asyncio.run(executor.run(original_id, "extract", {}))
        assert asyncio.run(executor.run(alias_id, "extract", {})) == original
        executor.reject_result(original, reason="invalid_sop")
        executor.reject_result(original, reason="invalid_sop")
        assert len(store.artifacts("generation-validation-failure")) == 1
        assert asyncio.run(executor.run(original_id, "extract", {})) == original
        assert gateway.calls == 1
    with LearningStore(tmp_path) as store:
        gateway = Replies(succeeded(ModelUsage(input_tokens=7, output_tokens=11, total_tokens=18)))
        executor = TextExecutor(store, gateway, scope, budget)
        replacement = asyncio.run(executor.run(uuid4(), "extract", {}))
        assert replacement != original
        assert asyncio.run(executor.run(uuid4(), "extract", {})) == replacement
        assert asyncio.run(executor.run(original_id, "extract", {})) == original
        assert asyncio.run(executor.run(alias_id, "extract", {})) == original
        assert gateway.calls == 1
        assert executor.scope.usage()["external_calls"] == 2
        assert executor.scope.usage()["output_tokens"] == 22


def test_explicit_interruption_resolution_keeps_unknown_charge_and_permits_new_attempt(
    tmp_path: Path,
) -> None:
    class Interrupted(BaseException):
        pass

    class Crashing(Replies):
        async def generate(self, operation: str, inputs_json: str) -> TextReply:
            self.calls += 1
            raise Interrupted

    scope, original_id = uuid4(), uuid4()
    budget = GenerationBudget(max_calls=2, max_reserved_output_tokens=256)
    with LearningStore(tmp_path, uuid4()) as store:
        gateway: Replies = Crashing()
        executor = TextExecutor(store, gateway, scope, budget)
        with pytest.raises(Interrupted):
            asyncio.run(executor.run(original_id, "extract", {}))
        assert gateway.calls == 1
    with LearningStore(tmp_path) as store:
        gateway = Replies(succeeded(ModelUsage(input_tokens=7, output_tokens=11, total_tokens=18)))
        executor = TextExecutor(store, gateway, scope, budget)
        blocked = asyncio.run(executor.try_run(uuid4(), "extract", {}))
        assert strict_json(blocked.body_json)["status"] == "deferred"
        resolved = executor.resolve_interrupted(original_id, reason="Explicit interrupted recovery")
        assert strict_json(resolved.body_json)["status"] == "unknown"
        assert strict_json(resolved.body_json)["may_have_been_sent"]
        assert gateway.calls == 0
        usage = executor.scope.usage()
        assert usage["external_calls"] == 1 and usage["output_tokens"] == 128
        assert usage["unknown_usage_attempts"] == 1 and usage["pending_attempts"] == 0
        assert (
            executor.resolve_interrupted(original_id, reason="Explicit interrupted recovery")
            == resolved
        )
        assert asyncio.run(executor.run(original_id, "extract", {})) == resolved
        replacement = asyncio.run(executor.run(uuid4(), "extract", {}))
        assert strict_json(replacement.body_json)["status"] == "succeeded"
        assert gateway.calls == 1
        usage = executor.scope.usage()
        assert usage["external_calls"] == 2 and usage["output_tokens"] == 139
        assert usage["unknown_usage_attempts"] == 1


def test_active_request_cannot_be_resolved_as_interrupted_by_another_executor(
    tmp_path: Path,
) -> None:
    async def scenario(store: LearningStore) -> None:
        entered, release = asyncio.Event(), asyncio.Event()

        class Blocking(Replies):
            async def generate(self, operation: str, inputs_json: str) -> TextReply:
                self.calls += 1
                entered.set()
                await release.wait()
                return succeeded(ModelUsage(input_tokens=7, output_tokens=11, total_tokens=18))

        scope, operation = uuid4(), uuid4()
        gateway = Blocking()
        executor = TextExecutor(store, gateway, scope)
        another_executor = TextExecutor(store, gateway, scope)
        pending = asyncio.create_task(executor.run(operation, "extract", {}))
        await asyncio.wait_for(entered.wait(), 5)
        try:
            with pytest.raises(StoreError, match="generation_still_active"):
                another_executor.resolve_interrupted(operation, reason="Premature recovery")
            attempt = store.attempt(operation)
            assert attempt is not None and attempt.outcome_artifact_id is None
            assert gateway.calls == 1
        finally:
            release.set()
            result = await asyncio.wait_for(pending, 5)
        assert strict_json(result.body_json)["status"] == "succeeded"
        assert gateway.calls == 1

    with LearningStore(tmp_path, uuid4()) as store:
        asyncio.run(scenario(store))


def test_timeout_keeps_explicit_unsent_fact_and_releases_external_allowance(tmp_path: Path) -> None:
    class NotSentOnTimeout(Replies):
        async def generate(self, operation: str, inputs_json: str) -> TextReply:
            self.calls += 1
            if self.calls == 1:
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    return TextReply(
                        status="failed",
                        error_code="credential_unavailable",
                        may_have_been_sent=False,
                    )
                raise AssertionError("unreachable")
            return succeeded(ModelUsage(input_tokens=7, output_tokens=11, total_tokens=18))

    with LearningStore(tmp_path, uuid4()) as store:
        gateway = NotSentOnTimeout()
        executor = TextExecutor(
            store,
            gateway,
            uuid4(),
            GenerationBudget(max_calls=1, max_reserved_output_tokens=128, timeout_seconds=0.01),
        )
        timed_out = asyncio.run(executor.run(uuid4(), "extract", {}))
        body = strict_json(timed_out.body_json)
        assert body["status"] == "unknown" and body["error_code"] == "timeout"
        assert not body["may_have_been_sent"]
        usage = executor.scope.usage()
        assert usage["external_calls"] == 0 and usage["output_tokens"] == 0
        assert usage["local_attempts"] == 1 and usage["not_sent_attempts"] == 1
        retried = asyncio.run(executor.run(uuid4(), "extract", {}))
        assert strict_json(retried.body_json)["status"] == "succeeded"
        assert gateway.calls == 2
        assert executor.scope.usage()["external_calls"] == 1
        assert executor.scope.usage()["local_attempts"] == 2


def test_positive_usage_overrides_contradictory_unsent_flag_for_accounting(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Replies(
            TextReply(
                status="failed",
                error_code="credential_unavailable",
                may_have_been_sent=False,
                usage=ModelUsage(input_tokens=7, output_tokens=11, total_tokens=18),
            )
        )
        executor = TextExecutor(store, gateway, uuid4(), GenerationBudget(max_calls=1))
        result = asyncio.run(executor.run(uuid4(), "extract", {}))
        assert not strict_json(result.body_json)["may_have_been_sent"]
        usage = executor.scope.usage()
        assert usage["external_calls"] == 1 and usage["output_tokens"] == 11
        assert usage["known_input_tokens"] == 7 and usage["known_output_tokens"] == 11
        assert usage["unknown_usage_attempts"] == 1
        assert usage["inconsistent_sent_state_attempts"] == 1
        assert usage["not_sent_attempts"] == 0
        with pytest.raises(GenerationRejected, match="generation_budget_exhausted"):
            asyncio.run(executor.run(uuid4(), "extract", {}))
        assert gateway.calls == 1
