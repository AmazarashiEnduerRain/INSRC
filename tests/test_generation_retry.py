"""Finite logical retries retain every physical reservation and never replay unknown sends."""

import asyncio
from pathlib import Path
from typing import Any
from uuid import uuid4, uuid5

import httpx
import pytest

from insrc.domain.codec import ContractError, require, strict_json
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.accumulation import AccumulationPolicy, accumulate
from insrc.learning.contracts import artifact_body
from insrc.learning.generation import GenerationBudget, OpenAITextGateway, TextExecutor, TextReply
from insrc.learning.generation_retry import attempt_id, authorize_generation_retry
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.store import LearningStore
from tests.test_accumulation import Gateway
from tests.test_learning_generation import completion, config
from tests.test_skill_production import NOW, SOP
from tests.test_skill_sample_production import freeze_runs, run_production, sample

POLICY = LearningRetryPolicy(initial_delay_seconds=0, max_delay_seconds=0)


def gateway(handler: Any) -> OpenAITextGateway:
    return OpenAITextGateway(
        config(), transport=httpx.MockTransport(handler), attempt_telemetry=True
    )


@pytest.mark.parametrize("status", (408, 409, 429, 500, 502, 503, 504))
def test_known_transient_response_retries_with_separate_reservations(
    tmp_path: Path, status: int
) -> None:
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            status if calls == 1 else 200, json={} if calls == 1 else completion()
        )

    with LearningStore(tmp_path, uuid4()) as store:
        executor = TextExecutor(store, gateway(respond), uuid4(), retry_policy=POLICY)
        op = uuid4()
        result = asyncio.run(executor.run(op, "summary", {}))
        assert artifact_body(result)["status"] == "succeeded" and calls == 2
        assert len(store.attempts()) == 2
        bodies = [artifact_body(store.artifact(x.request_artifact_id)) for x in store.attempts()]
        assert [b["attempt_index"] for b in bodies] == [0, 1]
        assert {b["logical_operation_id"] for b in bodies} == {str(op)}
        assert (
            sum(artifact_body(a)["transport_attempts"] for a in store.artifacts("generation")) == 2
        )
        assert executor.scope.usage()["unknown_usage_attempts"] == 1
        assert asyncio.run(executor.run(op, "summary", {})) == result and calls == 2


@pytest.mark.parametrize("status", (400, 401, 403, 404, 422))
def test_permanent_errors_never_retry(tmp_path: Path, status: int) -> None:
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status, json={})

    with LearningStore(tmp_path, uuid4()) as store:
        executor = TextExecutor(store, gateway(respond), uuid4(), retry_policy=POLICY)
        result = asyncio.run(executor.run(uuid4(), "summary", {}))
        assert artifact_body(result)["status"] == "failed" and calls == 1


def test_unknown_send_requires_explicit_decision_under_same_logical_budget(tmp_path: Path) -> None:
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("synthetic", request=request)
        return httpx.Response(200, json=completion())

    with LearningStore(tmp_path, uuid4()) as store:
        executor = TextExecutor(store, gateway(respond), uuid4(), retry_policy=POLICY)
        op = uuid4()
        for _ in range(2):
            outcome = asyncio.run(executor.try_run(op, "summary", {}))
            assert artifact_body(outcome)["status"] == "deferred"
        assert calls == 1 and store.binding(uuid5(op, "logical-result")) is None
        decision = authorize_generation_retry(
            store, op, parent_attempt_id=attempt_id(op, 0), reason="Explicit test decision"
        )
        result = asyncio.run(executor.run(op, "summary", {}))
        assert artifact_body(result)["status"] == "succeeded" and calls == 2
        assert executor.scope.usage()["external_calls"] == 2
        assert executor.scope.usage()["unknown_usage_attempts"] == 1
        assert (
            authorize_generation_retry(
                store, op, parent_attempt_id=attempt_id(op, 0), reason="Explicit test decision"
            )
            == decision
        )


def test_format_retry_preserves_invalid_response_and_stops_after_bound(tmp_path: Path) -> None:
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        value = completion()
        value["choices"][0]["message"]["content"] = "bad-json"
        return httpx.Response(200, json=value)

    def validate(text: str) -> None:
        require(type(strict_json(text)) is dict, "JSON object expected")

    with LearningStore(tmp_path, uuid4()) as store:
        executor = TextExecutor(store, gateway(respond), uuid4(), retry_policy=POLICY)
        op = uuid4()
        result = asyncio.run(
            executor.run(op, "critique", {}, validator=validate, validator_identity="test-json/v1")
        )
        assert calls == 2 and artifact_body(result)["text"] == "bad-json"
        assert len(store.artifacts("generation-validation-failure")) == 2
        terminal = store.binding(uuid5(op, "logical-result"))
        assert terminal is not None and artifact_body(terminal)["stop_reason"] == "format_limit"
        assert (
            asyncio.run(
                executor.run(
                    op, "critique", {}, validator=validate, validator_identity="test-json/v1"
                )
            )
            == result
        )
        assert calls == 2
        with pytest.raises(ContractError):
            asyncio.run(
                executor.run(op, "critique", {}, validator=validate, validator_identity="changed")
            )


def test_unsent_connection_failure_is_retryable_and_retry_after_is_not_shortened(
    tmp_path: Path,
) -> None:
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("synthetic", request=request)
        return httpx.Response(429, json={}, headers={"Retry-After": "60"})

    with LearningStore(tmp_path, uuid4()) as store:
        executor = TextExecutor(store, gateway(respond), uuid4(), retry_policy=POLICY)
        result = asyncio.run(executor.run(uuid4(), "summary", {}))
        assert calls == 2 and artifact_body(result)["http_status"] == 429
        assert executor.scope.usage()["physical_attempts"] == 2
        assert executor.scope.usage()["external_calls"] == 1


def test_budget_limits_remain_cumulative_across_retry_resume(tmp_path: Path) -> None:
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, json={})

    with LearningStore(tmp_path, uuid4()) as store:
        executor = TextExecutor(
            store, gateway(respond), uuid4(), GenerationBudget(max_calls=1), retry_policy=POLICY
        )
        op = uuid4()
        for _ in range(2):
            result = asyncio.run(executor.try_run(op, "summary", {}))
            assert artifact_body(result)["error_code"] == "generation_budget_exhausted"
        assert calls == 1 and executor.scope.usage()["external_calls"] == 1


def test_pending_and_outcome_put_finish_crashes_do_not_resend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=completion())

    with LearningStore(tmp_path, uuid4()) as store:
        executor = TextExecutor(store, gateway(respond), uuid4(), retry_policy=POLICY)
        original = executor._execute

        async def crash(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("crash after reservation")

        monkeypatch.setattr(executor, "_execute", crash)
        op = uuid4()
        with pytest.raises(RuntimeError):
            asyncio.run(executor.run(op, "summary", {}))
        monkeypatch.setattr(executor, "_execute", original)
        assert (
            artifact_body(asyncio.run(executor.try_run(op, "summary", {})))["status"] == "deferred"
        )
        assert calls == 0
        executor.authorize_retry(
            op, parent_attempt_id=attempt_id(op, 0), reason="Explicit unknown reservation decision"
        )
        original_finish = store.finish

        def crash_finish(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("crash after outcome")

        monkeypatch.setattr(store, "finish", crash_finish)
        with pytest.raises(RuntimeError):
            asyncio.run(executor.run(op, "summary", {}))
        monkeypatch.setattr(store, "finish", original_finish)
        assert artifact_body(asyncio.run(executor.run(op, "summary", {})))["status"] == "succeeded"
        assert calls == 1


def test_cancel_persists_unknown_and_propagates_without_retry(tmp_path: Path) -> None:
    async def run() -> None:
        entered = asyncio.Event()

        async def respond(request: httpx.Request) -> httpx.Response:
            entered.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        with LearningStore(tmp_path, uuid4()) as store:
            executor = TextExecutor(store, gateway(respond), uuid4(), retry_policy=POLICY)
            op = uuid4()
            task = asyncio.create_task(executor.run(op, "summary", {}))
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert len(store.attempts()) == 1
            result = await executor.try_run(op, "summary", {})
            assert artifact_body(result)["status"] == "deferred"
            assert len(store.attempts()) == 1

    asyncio.run(run())


@pytest.mark.parametrize("limit", (1, 3))
def test_last_unknown_is_terminal_without_impossible_authorization(
    tmp_path: Path, limit: int
) -> None:
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("synthetic", request=request)

    with LearningStore(tmp_path, uuid4()) as store:
        executor = TextExecutor(
            store,
            gateway(respond),
            uuid4(),
            retry_policy=LearningRetryPolicy(
                max_attempts=limit,
                initial_delay_seconds=0,
                max_delay_seconds=0,
            ),
        )
        op = uuid4()
        for index in range(limit):
            result = asyncio.run(executor.try_run(op, "summary", {}))
            if index + 1 < limit:
                assert artifact_body(result)["status"] == "deferred"
                executor.authorize_retry(
                    op, parent_attempt_id=attempt_id(op, index), reason="Explicit decision"
                )
        assert artifact_body(result)["status"] == "unknown" and calls == limit
        terminal = store.binding(uuid5(op, "logical-result"))
        assert (
            terminal is not None
            and artifact_body(terminal)["stop_reason"] == "attempt_limit_unknown"
        )
        assert asyncio.run(executor.try_run(op, "summary", {})) == result and calls == limit


def test_sop_format_retry_fits_its_child_and_preserves_global_holdback(tmp_path: Path) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("sample", "question", ()),))
    extracts = 0

    def reply(operation: str, inputs: dict[str, Any]) -> TextReply | None:
        nonlocal extracts
        if operation == "extract":
            extracts += 1
            return TextReply(
                status="succeeded",
                text="Malformed SOP" if extracts == 1 else SOP,
                may_have_been_sent=True,
            )
        return None

    producer = Gateway(reply)
    with LearningStore(tmp_path / "learning", uuid4()) as store:
        for trajectory in trajectories:
            store.put(trajectory)
        executor = TextExecutor(
            store, producer, uuid4(), GenerationBudget(max_calls=3), retry_policy=POLICY
        )
        result = run_production(store, executor, uuid4(), (sample("sample", *trajectories),))
        assert artifact_body(result)["status"] == "candidate"
        assert [name for name, _ in producer.calls] == ["extract", "extract", "merge"]
        assert executor.scope.usage()["external_calls"] == 3


def test_accumulation_unknown_does_not_lock_parent_and_resume_keeps_scopes(tmp_path: Path) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("sample", "question", ()),))
    summaries = 0

    def reply(operation: str, inputs: dict[str, Any]) -> TextReply | None:
        nonlocal summaries
        if operation == "summary":
            summaries += 1
            if summaries == 1:
                return TextReply(status="unknown", error_code="timeout", may_have_been_sent=True)
        return None

    producer = Gateway(reply)
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as store,
    ):
        for trajectory in trajectories:
            store.put(trajectory)
        op = uuid4()

        def run() -> Any:
            return asyncio.run(
                accumulate(
                    knowledge,
                    store,
                    op,
                    (sample("sample", *trajectories),),
                    gateway=producer,
                    created_at=NOW,
                    policy=AccumulationPolicy(produce_skill=False),
                    retry_policy=POLICY,
                )
            )

        first = run()
        assert artifact_body(first)["status"] == "deferred"
        assert store.binding(uuid5(op, "result")) is None
        budgets = store.artifacts("generation-budget")
        assert run() == first and summaries == 1
        summary = uuid5(uuid5(op, "sample/sample"), "summary")
        authorize_generation_retry(
            store, summary, parent_attempt_id=attempt_id(summary, 0), reason="Explicit retry"
        )
        result = run()
        assert artifact_body(result)["status"] == "completed" and summaries == 2
        assert store.artifacts("generation-budget") == budgets
        assert [name for name, _ in producer.calls] == ["summary", "summary", "critique"]


def test_unexpected_gateway_failure_is_unknown_not_automatic_retry(tmp_path: Path) -> None:
    calls = 0

    class Broken:
        identity = "fixture-broken/v1"
        max_output_tokens = 128

        async def generate(self, operation: str, inputs_json: str) -> TextReply:
            nonlocal calls
            calls += 1
            raise TypeError("Synthetic gateway failure")

    with LearningStore(tmp_path, uuid4()) as store:
        executor = TextExecutor(store, Broken(), uuid4(), retry_policy=POLICY)
        op = uuid4()
        result = asyncio.run(executor.try_run(op, "summary", {}))
        assert artifact_body(result)["error_code"] == "generation_unknown_requires_decision"
        assert calls == 1
        assert artifact_body(store.artifacts("generation")[0])["error_code"] == "gateway_error"


def test_unbound_retry_decision_keeps_its_original_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Synthetic", request=request)

    with LearningStore(tmp_path, uuid4()) as store:
        executor = TextExecutor(store, gateway(respond), uuid4(), retry_policy=POLICY)
        op = uuid4()
        asyncio.run(executor.try_run(op, "summary", {}))
        original = store.bind

        def crash(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("Synthetic put-bind crash")

        monkeypatch.setattr(store, "bind", crash)
        with pytest.raises(RuntimeError):
            executor.authorize_retry(
                op, parent_attempt_id=attempt_id(op, 0), reason="Original decision"
            )
        monkeypatch.setattr(store, "bind", original)
        with pytest.raises(ContractError, match="decision changed"):
            executor.authorize_retry(
                op, parent_attempt_id=attempt_id(op, 0), reason="Changed decision"
            )
        saved = executor.authorize_retry(
            op, parent_attempt_id=attempt_id(op, 0), reason="Original decision"
        )
        assert artifact_body(saved)["reason"] == "Original decision"


def test_last_pending_reservation_terminates_unknown_without_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=completion())

    with LearningStore(tmp_path, uuid4()) as store:
        executor = TextExecutor(
            store, gateway(respond), uuid4(), retry_policy=LearningRetryPolicy(max_attempts=1)
        )
        original = executor._execute

        async def crash(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("Synthetic crash before durable outcome")

        monkeypatch.setattr(executor, "_execute", crash)
        op = uuid4()
        with pytest.raises(RuntimeError):
            asyncio.run(executor.run(op, "summary", {}))
        monkeypatch.setattr(executor, "_execute", original)
        result = asyncio.run(executor.try_run(op, "summary", {}))
        assert artifact_body(result)["status"] == "unknown" and calls == 0
        assert executor.scope.usage()["unknown_usage_attempts"] == 1
        assert store.binding(uuid5(op, "logical-result")) is not None
        assert asyncio.run(executor.try_run(op, "summary", {})) == result and calls == 0


def test_new_logical_id_or_scope_cannot_replay_unknown_but_later_success_is_reusable(
    tmp_path: Path,
) -> None:
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("Synthetic", request=request)
        return httpx.Response(200, json=completion())

    with LearningStore(tmp_path, uuid4()) as store:
        native = gateway(respond)
        executor = TextExecutor(store, native, uuid4(), retry_policy=POLICY)
        foreign = TextExecutor(store, native, uuid4(), retry_policy=POLICY)
        original = uuid4()
        assert (
            artifact_body(asyncio.run(executor.try_run(original, "summary", {})))["status"]
            == "deferred"
        )
        others = (uuid4(), uuid4())
        for owner, op in zip((executor, foreign), others, strict=True):
            assert (
                artifact_body(asyncio.run(owner.try_run(op, "summary", {})))["status"] == "deferred"
            )
        assert calls == 1 and len(store.attempts()) == 1
        executor.authorize_retry(
            original,
            parent_attempt_id=attempt_id(original, 0),
            reason="Explicit original continuation",
        )
        success = asyncio.run(executor.try_run(original, "summary", {}))
        assert artifact_body(success)["status"] == "succeeded" and calls == 2
        for owner, op in zip((executor, foreign), others, strict=True):
            assert asyncio.run(owner.try_run(op, "summary", {})) == success
        assert calls == 2 and foreign.scope.usage()["external_calls"] == 0


def test_final_unknown_cannot_be_bypassed_with_new_logical_scope(tmp_path: Path) -> None:
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("Synthetic", request=request)

    with LearningStore(tmp_path, uuid4()) as store:
        native = gateway(respond)
        policy = LearningRetryPolicy(max_attempts=1)
        first = TextExecutor(store, native, uuid4(), retry_policy=policy)
        second = TextExecutor(store, native, uuid4(), retry_policy=policy)
        assert (
            artifact_body(asyncio.run(first.try_run(uuid4(), "summary", {})))["status"] == "unknown"
        )
        blocked = artifact_body(asyncio.run(second.try_run(uuid4(), "summary", {})))
        assert (
            blocked["status"] == "failed"
            and blocked["error_code"] == "generation_attempt_limit_unknown"
        )
        assert calls == 1 and second.scope.usage()["physical_attempts"] == 0
