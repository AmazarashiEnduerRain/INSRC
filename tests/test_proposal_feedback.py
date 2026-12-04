"""Correction is a new bounded model step, never authorization or blind execution retry."""

import asyncio
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest

from insrc.adapters.fakes import Reply, ScriptedModel
from insrc.demo import demo_context
from insrc.domain.contracts import ErrorCode, ModelRequested, Role, RunContext
from insrc.durable.backup import audit
from insrc.durable.contracts import AppendCommand, Fact, ProposalFeedback, RecoveryKind
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.proposal_feedback import FEEDBACK_PROFILE, MAX_PROPOSAL_FEEDBACK
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from tests.test_durable import Boundary, stop_at


def context(*, steps: int = 8) -> RunContext:
    original = demo_context()
    return replace(
        original,
        prompt_version=FEEDBACK_PROFILE,
        config=replace(original.config, max_steps=steps),
    )


@pytest.mark.parametrize(
    "invalid",
    [
        Reply(calls=(("google:python_interpreter", '{"code":"print(7)"}'),)),
        Reply(calls=(("sum", '{"a":2,'),)),
        Reply(calls=(("sum", '{"a":"wrong","b":2}'),)),
        Reply(text="<answer>unfinished"),
        Reply(text="ordinary untagged text"),
        Reply(text="<answer>7</answer>", calls=(("sum", '{"a":2,"b":5}'),)),
    ],
)
def test_rejection_feedback_then_new_answer_without_execution(
    tmp_path: Path, invalid: Reply
) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        model = ScriptedModel((invalid, Reply(text="<answer>7</answer>")))
        tools = DurableFakeTools(store)
        runtime = DurableRollout(context(), store, model, tools)
        state = asyncio.run(runtime.run())
        assert state.status == "completed" and state.step == model.calls == 2
        assert not tools.invocations and state.executions == 0
        first = state.actions[0]
        assert first.rejection and first.rejection_event_id and first.feedback_event_id
        assert first.decision is None and not first.calls
        feedback = model.states[1].messages[-1]
        assert feedback.role is Role.USER and "No tool in that proposal ran" in feedback.text
        assert "</answer>" in feedback.text and '["sum"]' in feedback.text
        assert store.state(state.context.run_id, rebuild=True) == state
        audit(store)


def test_rejected_batch_never_partially_executes_and_new_valid_call_does(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        model = ScriptedModel(
            (
                Reply(calls=(("sum", '{"a":1,"b":2}'), ("missing", "{}"))),
                Reply(calls=(("sum", '{"a":2,"b":5}'),)),
                Reply(text="<answer>7</answer>"),
            )
        )
        tools = DurableFakeTools(store)
        state = asyncio.run(DurableRollout(context(), store, model, tools).run())
        assert state.status == "completed" and state.step == 3
        assert len(tools.invocations) == state.executions == 1
        first, second = state.actions[:2]
        assert first.rejection and not first.calls and first.decision is None
        assert second.decision and second.calls[0].result
        assert second.calls[0].call.call_id not in {
            result.call_id for result in first.rejection.call_results
        }
        audit(store)


@pytest.mark.parametrize("steps,expected_calls,feedbacks", [(8, 3, 2), (1, 1, 0), (2, 2, 1)])
def test_correction_and_total_step_limits(
    tmp_path: Path, steps: int, expected_calls: int, feedbacks: int
) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        model = ScriptedModel((Reply(text="no final"),) * 8)
        tools = DurableFakeTools(store)
        state = asyncio.run(DurableRollout(context(steps=steps), store, model, tools).run())
        assert state.status == "failed" and state.result and state.result.error
        assert state.result.error.code is ErrorCode.INVALID_RESPONSE
        assert state.step == model.calls == expected_calls
        assert sum(a.feedback_event_id is not None for a in state.actions) == feedbacks
        assert feedbacks <= MAX_PROPOSAL_FEEDBACK
        assert not tools.invocations
        audit(store)


def test_legacy_profile_and_model_transport_error_stay_terminal(tmp_path: Path) -> None:
    cases: tuple[tuple[RunContext, Reply | Exception], ...] = (
        (demo_context(), Reply(text="untagged")),
        (context(), RuntimeError("unavailable")),
    )
    for index, (run_context, reply) in enumerate(cases):
        with RuntimeStore(tmp_path / str(index), StoreLimits.fake()) as store:
            model = ScriptedModel((reply, Reply(text="<answer>must not be requested</answer>")))
            state = asyncio.run(
                DurableRollout(run_context, store, model, DurableFakeTools(store)).run()
            )
            assert state.status == "failed" and model.calls == 1
            assert not any(a.feedback_event_id for a in state.actions)
            audit(store)


def test_unknown_execution_never_becomes_proposal_feedback(tmp_path: Path) -> None:
    run_context = context()
    run_context = replace(
        run_context, config=replace(run_context.config, tool_timeout_seconds=0.001)
    )
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        model = ScriptedModel(
            (Reply(calls=(("sum", '{"a":2,"b":5}'),)), Reply(text="<answer>7</answer>"))
        )
        tools = DurableFakeTools(store, recovery=RecoveryKind.UNCONFIRMED, delay=0.1)
        runtime = DurableRollout(run_context, store, model, tools)
        state = asyncio.run(runtime.run())
        assert state.blocked and model.calls == len(tools.invocations) == 1
        state = asyncio.run(runtime.run(recover=True))
        assert state.blocked and model.calls == len(tools.invocations) == 1
        assert not any(a.feedback_event_id for a in state.actions)
        action = state.actions[-1]
        receipt = store.append(
            AppendCommand(
                target=store.identity,
                command_id=uuid4(),
                run_id=run_context.run_id,
                kind="forged-execution-feedback",
                expected_seq=state.seq,
                facts=(
                    Fact(
                        payload=ProposalFeedback(proposal_id=action.request.proposal_id),
                        action_id=action.action_id,
                        cause_id=state.last_event_id,
                    ),
                ),
            )
        )
        assert not receipt.accepted and receipt.error == "invalid_transition"
        assert runtime.state == state
        audit(store)


@pytest.mark.parametrize("boundary", ["proposal_rejected", "proposal_feedback_stored"])
def test_resume_rejection_or_feedback_is_exactly_once(tmp_path: Path, boundary: str) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        first_model = ScriptedModel((Reply(text="<answer>open"),))
        runtime = DurableRollout(
            context(), store, first_model, DurableFakeTools(store), fault=stop_at(boundary)
        )
        with pytest.raises(Boundary):
            asyncio.run(runtime.run())
        assert first_model.calls == 1
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        second_model = ScriptedModel((Reply(text="<answer>7</answer>"),))
        tools = DurableFakeTools(store)
        runtime = DurableRollout(context(), store, second_model, tools)
        state = asyncio.run(runtime.run(recover=True))
        assert state.status == "completed" and second_model.calls == 1
        assert sum(a.feedback_event_id is not None for a in state.actions) == 1
        assert sum(m.role is Role.USER for m in state.messages) == 2
        assert asyncio.run(runtime.run()) == state and second_model.calls == 1
        assert not tools.invocations
        audit(store)


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_cause",
        "wrong_proposal",
        "legacy",
        "no_rejection",
        "repeat",
        "exhausted",
        "next_step_before_feedback",
    ],
)
def test_forged_feedback_or_premature_next_step_rejected(tmp_path: Path, fault: str) -> None:
    run_context = demo_context() if fault == "legacy" else context()
    replies = (Reply(text="bad"),) * 3
    boundary = "proposal_stored" if fault == "no_rejection" else "proposal_rejected"
    with RuntimeStore(tmp_path, StoreLimits.fake()) as store:
        runtime = DurableRollout(
            run_context,
            store,
            ScriptedModel(replies),
            DurableFakeTools(store),
            fault=stop_at(boundary),
        )
        with pytest.raises(Boundary):
            asyncio.run(runtime.run())
        if fault == "exhausted":
            for _ in range(2):
                runtime.handle_rejection()
                with pytest.raises(Boundary):
                    asyncio.run(runtime.run())
        if fault == "repeat":
            runtime.handle_rejection()
        state = runtime.state
        action = state.actions[-1]
        payload = (
            ModelRequested(action_id=uuid4(), proposal_id=uuid4(), step=state.step + 1)
            if fault == "next_step_before_feedback"
            else ProposalFeedback(
                proposal_id=uuid4() if fault == "wrong_proposal" else action.request.proposal_id
            )
        )
        receipt = store.append(
            AppendCommand(
                target=store.identity,
                command_id=uuid4(),
                run_id=run_context.run_id,
                kind="forged-feedback",
                expected_seq=state.seq,
                facts=(
                    Fact(
                        payload=payload,
                        action_id=payload.action_id
                        if isinstance(payload, ModelRequested)
                        else action.action_id,
                        cause_id=uuid4() if fault == "wrong_cause" else state.last_event_id,
                    ),
                ),
            )
        )
        assert not receipt.accepted and receipt.error == "invalid_transition"
        assert runtime.state == state
        audit(store)


@pytest.mark.parametrize("boundary", ["proposal_rejected", "proposal_feedback_stored"])
def test_process_death_after_rejection_or_feedback(tmp_path: Path, boundary: str) -> None:
    worker = Path(__file__).with_name("proposal_feedback_worker.py")
    root = tmp_path / "store"
    with subprocess.Popen(
        [sys.executable, "-I", str(worker), str(root), boundary],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
    ) as child:
        assert child.stdout is not None
        with ThreadPoolExecutor(max_workers=1) as reader:
            ready = reader.submit(child.stdout.readline)
            try:
                assert ready.result(timeout=15).strip() == "READY"
                child.kill()
            finally:
                if child.poll() is None:
                    child.kill()
                _, error = child.communicate(timeout=5)
        assert child.returncode != 0 and not error
    with RuntimeStore(root, StoreLimits.fake()) as store:
        model = ScriptedModel((Reply(text="<answer>7</answer>"),))
        state = asyncio.run(
            DurableRollout(context(), store, model, DurableFakeTools(store)).run(recover=True)
        )
        assert state.status == "completed" and state.step == 2 and model.calls == 1
        assert sum(a.feedback_event_id is not None for a in state.actions) == 1
        assert state.executions == 0
        audit(store)
