"""Independent v3 actor checks: bounded corrections conserve provenance and cost."""

import asyncio
import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest

from insrc.adapters.http import RetryPolicy
from insrc.adapters.images import ingest_bytes
from insrc.adapters.interaction import LEGACY, TIR_PROFILE, TIR_PROFILE_V2, TIR_PROFILE_V3
from insrc.adapters.openai_compatible import OpenAICompatibleModel
from insrc.adapters.registry import ToolEvidence, ToolOutput, ToolRegistry, ToolSpec
from insrc.demo import demo_context
from insrc.domain.codec import from_json, to_json
from insrc.domain.contracts import ModelRequested, RunConfig, RunContext, StateSnapshot, ToolCall
from insrc.domain.model_io import (
    ClassifiedModelOutcome,
    KnowledgeModelPrepared,
    ModelOutcome,
    ModelStatus,
)
from insrc.durable.backup import audit
from insrc.durable.contracts import (
    AppendCommand,
    CallPolicy,
    DurableEvent,
    EmptyResponseFeedback,
    Fact,
    ProposalFeedback,
    RecoveryKind,
)
from insrc.durable.ports import ModelReply, PreparedCall
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.experiments.usage import experiment_usage
from insrc.learning.runtime import freeze_trajectory, load_reading, start_with_reading
from insrc.learning.store import LearningStore
from tests.test_adapters import model_config, png
from tests.test_durable import Boundary
from tests.test_interaction_profile import function, response
from tests.test_learning_runtime import reading_for


class ObservationBackend:
    """The submitted code is only data; this backend never executes Python."""

    version = "synthetic-observation/v1"

    def __init__(self) -> None:
        self.invocations: list[UUID] = []

    async def invoke(
        self,
        context: RunContext,
        call: ToolCall,
        policy: CallPolicy,
        attempt: UUID,
        commit_event: UUID,
        start_event: UUID,
    ) -> ToolOutput:
        assert call.call_id not in self.invocations
        self.invocations.append(call.call_id)
        return ToolOutput(text="SYNTHETIC_TOOL_OBSERVATION")

    async def reconcile(
        self,
        context: RunContext,
        call: ToolCall,
        policy: CallPolicy,
        attempt: UUID,
        query: UUID,
    ) -> ToolEvidence:
        pytest.fail("Completed tool execution must never be queried or repeated")


def assemble(
    store: RuntimeStore,
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    profile: str = TIR_PROFILE_V3,
    steps: int = 20,
    context: RunContext | None = None,
    backend: ObservationBackend | None = None,
) -> tuple[DurableRollout, OpenAICompatibleModel, ObservationBackend]:
    backend = backend or ObservationBackend()
    spec = ToolSpec(
        name="code_interpreter",
        description="Synthetic observation only; submitted code is never executed.",
        schema_json=json.dumps(
            {
                "type": "object",
                "properties": {"code": {"type": "string", "maxLength": 1000}},
                "required": ["code"],
                "additionalProperties": False,
            }
        ),
        recovery=RecoveryKind.READ_ONLY,
    )
    tools = ToolRegistry(store, ((spec, backend),))
    model = OpenAICompatibleModel(
        store,
        tools,
        model_config(),
        transport=httpx.MockTransport(handler),
        interaction_profile=profile,
    )
    context = context or replace(
        demo_context(),
        run_id=uuid4(),
        model_id=model.config.model,
        model_version=model.version,
        prompt_version=model.prompt_version,
        config=RunConfig(allowed_tools=("code_interpreter",), max_steps=steps, max_tool_calls=1),
    )
    return DurableRollout(context, store, model, tools), model, backend


def correction_events(store: RuntimeStore, run_id: UUID) -> tuple[int, int]:
    events = tuple(store.iter_events(run_id))
    return (
        sum(isinstance(event.fact.payload, EmptyResponseFeedback) for event in events),
        sum(isinstance(event.fact.payload, ProposalFeedback) for event in events),
    )


def outcome_event_id(store: RuntimeStore, run_id: UUID, action_id: UUID) -> UUID:
    return next(
        event.event_id
        for event in store.iter_events(run_id)
        if event.fact.action_id == action_id and isinstance(event.fact.payload, ModelOutcome)
    )


@pytest.mark.parametrize("empty_content", [None, "", " \n\t"])
def test_known_empty_corrects_once_with_full_usage_and_no_hidden_answer(
    tmp_path: Path, empty_content: str | None
) -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        document = response(empty_content) if len(captured) == 1 else response()
        document["choices"][0]["message"]["reasoning_content"] = "PRIVATE_REASONING_SENTINEL"
        return httpx.Response(200, json=document)

    with RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as store:
        runtime, _, backend = assemble(store, handler)
        state = asyncio.run(runtime.run())
        assert state.status == "completed" and state.step == len(captured) == 2
        assert not backend.invocations and correction_events(store, state.context.run_id) == (1, 0)
        first = state.actions[0]
        assert isinstance(first.model_outcome, ClassifiedModelOutcome)
        assert first.model_outcome.status is ModelStatus.EMPTY
        assert first.model_outcome.response_class == "known_empty_stop"
        assert first.proposal is None and first.decision is None and not first.calls
        assert first.feedback_event_id
        outcome_id = outcome_event_id(store, state.context.run_id, first.action_id)
        event = next(
            event
            for event in store.iter_events(state.context.run_id)
            if isinstance(event.fact.payload, EmptyResponseFeedback)
        )
        assert isinstance(event.fact.payload, EmptyResponseFeedback)
        assert event.fact.cause_id == event.fact.payload.outcome_event_id == outcome_id
        assert "PRIVATE_REASONING_SENTINEL" not in to_json(state) + json.dumps(captured)
        assert all(
            action.model_outcome and action.model_outcome.usage.total_tokens == 38
            for action in state.actions
        )
        with LearningStore(tmp_path / "learning", uuid4()) as learning:
            usage = experiment_usage(
                store, learning, run_ids=(state.context.run_id,), learning_artifact_ids=()
            )
        assert usage["totals"]["logical_gateway_calls"] == 2
        assert usage["totals"]["known_http_attempts"] == 2
        assert usage["totals"]["known_total_tokens"] == 76
        assert usage["totals"]["unknown_usage_calls"] == 0
        assert store.state(state.context.run_id, rebuild=True) == state
        assert all(
            from_json(to_json(item), DurableEvent) == item
            for item in store.iter_events(state.context.run_id)
        )
        assert asyncio.run(runtime.run(recover=True)) == state and len(captured) == 2
        audit(store)


def ineligible_document(case: str) -> dict[str, Any]:
    document = response("")
    choice = document["choices"][0]
    message = choice["message"]
    if case in {"length", "content_filter"}:
        choice["finish_reason"] = case
    elif case == "refusal":
        message["refusal"] = "This is a synthetic refusal."
    elif case == "wrong_role":
        message["role"] = "user"
    elif case == "missing_finish":
        choice.pop("finish_reason")
    elif case == "missing_message":
        choice.pop("message")
    elif case == "content_object":
        message["content"] = {"text": ""}
    elif case == "malformed_tool":
        message["tool_calls"] = [{}]
    elif case == "multiple_choices":
        document["choices"].append({**choice, "index": 1})
    elif case == "empty_choices":
        document["choices"] = []
    else:
        raise AssertionError(case)
    return document


@pytest.mark.parametrize(
    "case",
    [
        "length",
        "content_filter",
        "refusal",
        "wrong_role",
        "missing_finish",
        "missing_message",
        "content_object",
        "malformed_tool",
        "multiple_choices",
        "empty_choices",
    ],
)
def test_uncertain_or_refused_empty_envelopes_never_enter_correction(
    tmp_path: Path, case: str
) -> None:
    requests = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(200, json=ineligible_document(case))

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        runtime, _, backend = assemble(store, handler)
        state = asyncio.run(runtime.run())
        assert state.status == "failed" and state.step == requests == 1
        assert not backend.invocations and correction_events(store, state.context.run_id) == (0, 0)
        assert isinstance(state.actions[0].model_outcome, ClassifiedModelOutcome)
        assert state.actions[0].model_outcome.response_class == "not_eligible"
        audit(store)


@pytest.mark.parametrize(
    "steps,documents,expected_status,empty,proposal",
    [
        (1, ["empty", "answer"], "failed", 0, 0),
        (2, ["empty", "answer"], "completed", 1, 0),
        (20, ["empty", "empty", "answer"], "failed", 1, 0),
        (20, ["bad"] * 4 + ["empty", "answer"], "completed", 1, 4),
        (20, ["empty"] + ["bad"] * 5 + ["answer"], "failed", 1, 4),
        (3, ["bad", "empty", "answer"], "completed", 1, 1),
    ],
)
def test_independent_empty_and_proposal_budgets_share_the_original_step_limit(
    tmp_path: Path,
    steps: int,
    documents: list[str],
    expected_status: str,
    empty: int,
    proposal: int,
) -> None:
    requests = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal requests
        kind = documents[requests]
        requests += 1
        document = (
            response("")
            if kind == "empty"
            else response(None, calls=[function("unavailable_python", '{"code":"not executed"}')])
            if kind == "bad"
            else response()
        )
        return httpx.Response(200, json=document)

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        runtime, _, backend = assemble(store, handler, steps=steps)
        state = asyncio.run(runtime.run())
        assert state.status == expected_status
        assert correction_events(store, state.context.run_id) == (empty, proposal)
        assert requests == state.step == empty + proposal + 1
        assert state.step <= steps and not backend.invocations
        assert all(not action.calls for action in state.actions if action.rejection)
        audit(store)


@pytest.mark.parametrize("profile", [LEGACY, TIR_PROFILE, TIR_PROFILE_V2])
def test_legacy_profiles_remain_terminal_on_empty_and_old_failure_cannot_revive(
    tmp_path: Path, profile: str
) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=response(""))

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        runtime, _, _ = assemble(store, handler, profile=profile)
        state = asyncio.run(runtime.run())
        assert state.status == "failed" and calls == 1
        assert not isinstance(state.actions[0].model_outcome, ClassifiedModelOutcome)
        before = tuple(to_json(event) for event in store.iter_events(state.context.run_id))
        assert asyncio.run(runtime.run(recover=True)) == state and calls == 1
        action = state.actions[0]
        outcome_id = outcome_event_id(store, state.context.run_id, action.action_id)
        receipt = store.append(
            AppendCommand(
                target=store.identity,
                command_id=uuid4(),
                run_id=state.context.run_id,
                kind="forged-terminal-revival",
                expected_seq=state.seq,
                facts=(
                    Fact(
                        payload=EmptyResponseFeedback(outcome_event_id=outcome_id),
                        action_id=action.action_id,
                        cause_id=outcome_id,
                    ),
                ),
            )
        )
        assert not receipt.accepted and receipt.error == "invalid_transition"
        assert before == tuple(to_json(event) for event in store.iter_events(state.context.run_id))
        audit(store)


@pytest.mark.parametrize("profile", [TIR_PROFILE, TIR_PROFILE_V2])
def test_older_tir_profiles_keep_two_total_proposal_corrections(
    tmp_path: Path, profile: str
) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=response(None, calls=[function("wrong_name", "{}")]))

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        runtime, _, backend = assemble(store, handler, profile=profile)
        state = asyncio.run(runtime.run())
        assert state.status == "failed" and calls == state.step == 3
        assert correction_events(store, state.context.run_id) == (0, 2)
        assert not backend.invocations


@pytest.mark.parametrize(
    "boundary,next_request_sent,expected_status",
    [
        ("model_outcome_stored", True, "completed"),
        ("empty_response_feedback_stored", True, "completed"),
        ("next_model_prepared", False, "failed"),
    ],
)
def test_closed_store_recovery_of_durable_boundaries_never_resends_unknown(
    tmp_path: Path, boundary: str, next_request_sent: bool, expected_status: str
) -> None:
    requests: list[dict[str, Any]] = []

    def first_handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=response(""))

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        runtime, _, _ = assemble(store, first_handler)
        context = runtime.context

        def fault(label: str) -> None:
            if (
                label == boundary
                or boundary == "next_model_prepared"
                and label == "model_prepared"
                and runtime.state.step == 2
            ):
                raise Boundary(label)

        runtime.fault = fault
        with pytest.raises(Boundary):
            asyncio.run(runtime.run())
        assert len(requests) == 1

    def restart_handler(request: httpx.Request) -> httpx.Response:
        assert next_request_sent, "A prepared request with unknown send state must not be resent"
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=response())

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        runtime, _, backend = assemble(store, restart_handler, context=context)
        state = asyncio.run(runtime.run(recover=True))
        assert state.status == expected_status and len(requests) == 1 + next_request_sent
        assert correction_events(store, state.context.run_id) == (1, 0)
        assert not backend.invocations
        assert (
            state.actions[0].model_outcome
            and state.actions[0].model_outcome.usage.total_tokens == 38
        )
        if not next_request_sent:
            assert state.actions[1].model_outcome
            assert state.actions[1].model_outcome.status is ModelStatus.INTERRUPTED
            assert state.actions[1].model_outcome.usage.total_tokens is None
        assert asyncio.run(runtime.run(recover=True)) == state
        assert len(requests) == 1 + next_request_sent
        audit(store)


def test_prior_tool_and_frozen_reading_survive_empty_correction_and_restart(tmp_path: Path) -> None:
    captured: list[dict[str, Any]] = []
    backend = ObservationBackend()

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        document = (
            response(None, calls=[function("code_interpreter", '{"code":"not executed"}')])
            if len(captured) == 1
            else response("")
            if len(captured) == 2
            else response()
        )
        return httpx.Response(200, json=document)

    root = tmp_path / "runtime"
    with RuntimeStore(root, StoreLimits.fake()) as store:
        runtime, model, _ = assemble(store, handler, backend=backend)
        context = runtime.context
        image = ingest_bytes(store.files, png(), run_id=context.run_id, action_id=None)
        context = replace(context, input=replace(context.input, images=(image,)))
        reading = reading_for(context)
        reference = start_with_reading(context, store, reading)
        runtime = DurableRollout(context, store, model, runtime.tools)

        def fault(label: str) -> None:
            if label == "empty_response_feedback_stored":
                raise Boundary(label)

        runtime.fault = fault
        with pytest.raises(Boundary):
            asyncio.run(runtime.run())
        assert len(backend.invocations) == 1 and len(captured) == 2
    (tmp_path / "evaluation-only.txt").write_text("HELD_OUT_GT_SENTINEL", encoding="utf-8")
    with RuntimeStore(root, StoreLimits.fake()) as store:
        runtime, _, new_backend = assemble(store, handler, context=context)
        state = asyncio.run(runtime.run(recover=True))
        assert state.status == "completed" and state.step == 3 and state.executions == 1
        assert not new_backend.invocations and len(backend.invocations) == 1 and len(captured) == 3
        assert load_reading(store, context, reference).artifact == reading
        assert correction_events(store, context.run_id) == (1, 0)
        assert (
            captured[0]["messages"][:3]
            == captured[1]["messages"][:3]
            == captured[2]["messages"][:3]
        )
        assert "HELD_OUT_GT_SENTINEL" not in json.dumps(captured)
        assert "SYNTHETIC_TOOL_OBSERVATION" in json.dumps(captured[2])
        prepared = [action.model_prepared for action in state.actions]
        assert all(isinstance(item, KnowledgeModelPrepared) for item in prepared)
        assert (
            len(
                {
                    item.injection_sha256
                    for item in prepared
                    if isinstance(item, KnowledgeModelPrepared)
                }
            )
            == 1
        )
        assert all(
            item.reading == reference
            for item in prepared
            if isinstance(item, KnowledgeModelPrepared)
        )
        trajectory = freeze_trajectory(store, context.run_id)
        assert "HELD_OUT_GT_SENTINEL" not in trajectory.body_json
        assert store.state(context.run_id, rebuild=True) == state
        audit(store)


def test_prior_transport_attempt_with_unknown_usage_never_authorizes_another_empty_call(
    tmp_path: Path,
) -> None:
    requests = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return (
            httpx.Response(500, json={"error": "synthetic"})
            if requests == 1
            else httpx.Response(200, json=response(""))
        )

    with RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as store:
        runtime, model, backend = assemble(store, handler)
        # Keep the production attempt cap; remove only stochastic test waiting.
        model.http.retry_policy = RetryPolicy(
            max_attempts=3, initial_delay_seconds=0, max_delay_seconds=0
        )
        state = asyncio.run(runtime.run())
        outcome = state.actions[0].model_outcome
        assert state.status == "failed" and state.step == 1 and requests == 2
        assert isinstance(outcome, ClassifiedModelOutcome)
        assert outcome.status is ModelStatus.EMPTY and outcome.response_class == "not_eligible"
        assert outcome.transport_attempts == 2 and outcome.usage_incomplete
        assert outcome.usage.total_tokens == 38
        assert correction_events(store, state.context.run_id) == (0, 0) and not backend.invocations
        with LearningStore(tmp_path / "learning", uuid4()) as learning:
            usage = experiment_usage(
                store, learning, run_ids=(state.context.run_id,), learning_artifact_ids=()
            )
        assert usage["totals"]["logical_gateway_calls"] == 1
        assert usage["totals"]["known_http_attempts"] == 2
        assert usage["totals"]["known_total_tokens"] == 38
        assert usage["totals"]["unknown_usage_calls"] == 1
        assert usage["totals"]["total_tokens"] is None


class LateEmpty:
    """A gateway that supplies known usage but suppresses an arriving cancellation."""

    def __init__(self, model: OpenAICompatibleModel, mode: str) -> None:
        self.model, self.mode = model, mode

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
        reply = await self.model.complete(context, snapshot, request, prepared)
        assert isinstance(reply.outcome, ClassifiedModelOutcome)
        assert reply.outcome.response_class == "known_empty_stop"
        if self.mode == "cancel":
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
        try:
            await asyncio.sleep(1 if self.mode == "timeout" else 0)
        except asyncio.CancelledError:
            pass
        return reply


@pytest.mark.parametrize("mode", ["timeout", "cancel"])
def test_late_known_empty_is_downgraded_without_losing_usage_or_authorizing_recovery(
    tmp_path: Path,
    mode: str,
) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=response(""))

    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        runtime, model, backend = assemble(store, handler)
        runtime.context = replace(
            runtime.context,
            config=replace(
                runtime.context.config, model_timeout_seconds=0.1 if mode == "timeout" else 5
            ),
        )
        runtime.model = LateEmpty(model, mode)
        if mode == "cancel":
            with pytest.raises(asyncio.CancelledError):
                asyncio.run(runtime.run())
            state = runtime.state
        else:
            state = asyncio.run(runtime.run())
        assert state.status == "failed" and state.step == calls == 1
        outcome = state.actions[0].model_outcome
        assert isinstance(outcome, ClassifiedModelOutcome)
        assert outcome.status is (
            ModelStatus.CANCELLED if mode == "cancel" else ModelStatus.TIMEOUT
        )
        assert outcome.response_class == "not_eligible" and outcome.usage.total_tokens == 38
        assert correction_events(store, state.context.run_id) == (0, 0) and not backend.invocations
        assert asyncio.run(runtime.run(recover=True)) == state and calls == 1
        audit(store)


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_cause",
        "wrong_outcome",
        "wrong_action",
        "repeat",
        "exhausted",
        "no_outcome",
        "not_eligible",
        "next_step_before_feedback",
    ],
)
def test_forged_empty_feedback_and_premature_next_step_are_rejected(
    tmp_path: Path,
    fault: str,
) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        runtime, _, _ = assemble(
            store,
            lambda _: httpx.Response(
                200, json=response("", finish="length") if fault == "not_eligible" else response("")
            ),
        )

        def stop(label: str) -> None:
            boundary = (
                "empty_response_feedback_stored"
                if fault == "repeat"
                else "model_prepared"
                if fault == "no_outcome"
                else "model_outcome_stored"
            )
            if label == boundary and (fault != "exhausted" or runtime.state.step == 2):
                raise Boundary(label)

        runtime.fault = stop
        with pytest.raises(Boundary):
            asyncio.run(runtime.run())
        state = runtime.state
        action = state.actions[-1]
        outcome_id = (
            uuid4()
            if fault == "no_outcome"
            else outcome_event_id(store, state.context.run_id, action.action_id)
        )
        payload = (
            ModelRequested(action_id=uuid4(), proposal_id=uuid4(), step=state.step + 1)
            if fault == "next_step_before_feedback"
            else EmptyResponseFeedback(
                outcome_event_id=uuid4() if fault == "wrong_outcome" else outcome_id
            )
        )
        receipt = store.append(
            AppendCommand(
                target=store.identity,
                command_id=uuid4(),
                run_id=state.context.run_id,
                kind="forged-empty-recovery",
                expected_seq=state.seq,
                facts=(
                    Fact(
                        payload=payload,
                        action_id=(
                            payload.action_id
                            if isinstance(payload, ModelRequested)
                            else uuid4()
                            if fault == "wrong_action"
                            else action.action_id
                        ),
                        cause_id=uuid4() if fault == "wrong_cause" else state.last_event_id,
                    ),
                ),
            )
        )
        assert not receipt.accepted and receipt.error == "invalid_transition"
        assert store.state(state.context.run_id, rebuild=True) == state
        audit(store)


WORKER_RUN = UUID("f5d4a78e-3dd1-47bd-91b7-cdc9163ce6fa")


def crash_worker(root: Path, boundary: str) -> None:
    ledger = root.parent / "model-calls.txt"

    def handler(_: httpx.Request) -> httpx.Response:
        prior = len(ledger.read_text(encoding="utf-8").splitlines()) if ledger.exists() else 0
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write("mock-call\n")
            stream.flush()
            os.fsync(stream.fileno())
        return httpx.Response(200, json=response("" if prior == 0 else "<answer>42</answer>"))

    with RuntimeStore(root, StoreLimits.fake()) as store:
        runtime, model, _ = assemble(store, handler)
        context = replace(runtime.context, run_id=WORKER_RUN)
        runtime = DurableRollout(context, store, model, runtime.tools)

        def stop(label: str) -> None:
            if (
                label == boundary
                or boundary == "next_model_prepared"
                and label == "model_prepared"
                and runtime.state.step == 2
            ):
                os._exit(77)

        runtime.fault = stop
        state = asyncio.run(runtime.run(recover=True))
        print(json.dumps({"status": state.status, "steps": state.step}))


@pytest.mark.parametrize(
    "boundary,expected_calls,status",
    [
        ("model_outcome_stored", 2, "completed"),
        ("empty_response_feedback_stored", 2, "completed"),
        ("next_model_prepared", 1, "failed"),
        ("model_returned", 1, "failed"),
    ],
)
def test_real_process_exit_does_not_lose_receipts_or_resend_unknown(
    tmp_path: Path,
    boundary: str,
    expected_calls: int,
    status: str,
) -> None:
    root = tmp_path / "runtime"
    command = [sys.executable, "-m", "tests.test_actor_empty_recovery", "--crash-worker", str(root)]
    first = subprocess.run(
        [*command, boundary],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert first.returncode == 77 and not first.stderr
    restart = subprocess.run(
        [*command, "none"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert restart.returncode == 0, restart.stderr
    assert json.loads(restart.stdout)["status"] == status
    assert len((tmp_path / "model-calls.txt").read_text().splitlines()) == expected_calls
    with RuntimeStore(root, StoreLimits.fake()) as store:
        state = store.state(WORKER_RUN, rebuild=True)
        assert state.status == status
        assert correction_events(store, WORKER_RUN) == (
            (0 if boundary == "model_returned" else 1),
            0,
        )
        audit(store)


if __name__ == "__main__":
    assert len(sys.argv) == 4 and sys.argv[1] == "--crash-worker"
    crash_worker(Path(sys.argv[2]), sys.argv[3])
