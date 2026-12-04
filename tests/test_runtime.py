"""Observable runtime behavior, including commit gating and failure attribution."""

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from typing import cast
from uuid import uuid4

import pytest

from insrc.adapters.fakes import DefaultAutoController, FakeToolGateway, Reply, ScriptedModel
from insrc.adapters.memory import MemoryEventSink
from insrc.demo import demo_context, run_demo
from insrc.domain.codec import ContractError, from_json, to_json
from insrc.domain.contracts import (
    ActionCommitted,
    ActionNodeView,
    ActionProposal,
    ErrorCode,
    ModelRequested,
    RolloutEvent,
    RunConfig,
    RunContext,
    RunFinished,
    RunStatus,
    StateSnapshot,
    ToolCompleted,
    ToolStarted,
    ToolStatus,
)
from insrc.domain.projection import replay
from insrc.runtime import RolloutService

ADD = Reply(calls=(("sum", '{"a":20,"b":22}'),))
ANSWER = Reply(text="<answer>42</answer>")


def assemble(
    replies: tuple[Reply | Exception, ...],
    config: RunConfig | None = None,
    *,
    fail_on: int | None = None,
    delay_on: int | None = None,
    model_delay: float = 0.0,
) -> tuple[RolloutService, ScriptedModel, FakeToolGateway]:
    context = replace(demo_context(), config=config or RunConfig())
    events = MemoryEventSink()
    model = ScriptedModel(replies, delay=model_delay)
    tools = FakeToolGateway(events, fail_on_call=fail_on, delay_on_call=delay_on)
    service = RolloutService(
        context,
        model,
        tools,
        events,
        DefaultAutoController(),
        clock=lambda: datetime(2026, 9, 16, tzinfo=UTC),
    )
    return service, model, tools


def test_demo_causal_chain_and_json_roundtrip() -> None:
    result, events = asyncio.run(run_demo())
    assert result.status is RunStatus.COMPLETED
    assert result.final_answer is not None and result.final_answer.text == "42"
    assert (result.steps, result.tool_executions) == (2, 1)
    assert [type(event.payload).__name__ for event in events] == [
        "RunStarted",
        "ModelRequested",
        "ActionProposal",
        "ActionCommitted",
        "ToolStarted",
        "ToolCompleted",
        "Observation",
        "ModelRequested",
        "ActionProposal",
        "ActionCommitted",
        "RunFinished",
    ]
    assert [event.seq for event in events] == list(range(1, 12))
    assert len({event.event_id for event in events}) == len(events)
    restored = tuple(from_json(to_json(event), RolloutEvent) for event in events)
    assert restored == events
    state = replay(restored)
    assert state.result == result
    assert state.snapshot.messages[2].text == "42"
    assert state.actions[0].proposal is not None
    assert (
        state.actions[0].proposal.message.tool_calls[0].call_id
        == state.actions[0].results[0].call_id
    )
    assert state.actions[1].commit_event is not None
    assert state.actions[1].commit_event.event_id == result.final_commit_event_id
    assert from_json(to_json(state.snapshot), StateSnapshot) == state.snapshot
    for node in state.actions:
        assert from_json(to_json(node), ActionNodeView) == node
    assert asyncio.run(run_demo()) == (result, events)


def test_valid_batch_executes_every_call_in_order() -> None:
    batch = Reply(calls=(("sum", '{"a":1,"b":2}'), ("sum", '{"a":3,"b":4}')))
    service, model, tools = assemble((batch, ANSWER))
    asyncio.run(service.run())
    node = service.projection.actions[0]
    assert [output.text for output in node.results] == ["3", "7"]
    assert tools.invocations == [output.call_id for output in node.results]
    assert [message.text for message in model.states[1].messages[-2:]] == ["3", "7"]


@pytest.mark.parametrize(
    "invalid",
    [
        "{",
        "[]",
        '{"a":1}',
        '{"a":true,"b":2}',
        '{"a":1,"a":2,"b":3}',
        '{"a":NaN,"b":2}',
        '{"a":1,"b":2,"extra":0}',
    ],
)
def test_invalid_member_rejects_entire_batch_without_execution(invalid: str) -> None:
    service, _, tools = assemble((Reply(calls=(("sum", '{"a":1,"b":2}'), ("sum", invalid))),))
    result = asyncio.run(service.run())
    assert result.status is RunStatus.FAILED and result.final_answer is None
    assert result.error is not None and result.error.code is ErrorCode.INVALID_ARGUMENTS
    node = service.projection.actions[0]
    assert node.proposal is not None and len(node.proposal.message.tool_calls) == 2
    assert [item.status for item in node.results] == [ToolStatus.SKIPPED, ToolStatus.REJECTED]
    assert not tools.invocations and node.commit_event is None
    assert not any(isinstance(event.payload, ToolStarted) for event in service.history)
    for event in service.history:
        assert from_json(to_json(event), RolloutEvent) == event


def test_disallowed_tool_cannot_be_approved_by_auto_controller() -> None:
    service, _, tools = assemble((ADD,), RunConfig(allowed_tools=()))
    result = asyncio.run(service.run())
    assert result.error is not None and result.error.code is ErrorCode.TOOL_NOT_ALLOWED
    assert not tools.invocations


def test_batch_call_budget_is_checked_before_commit() -> None:
    service, _, tools = assemble((Reply(calls=ADD.calls * 2),), RunConfig(max_tool_calls=1))
    result = asyncio.run(service.run())
    assert result.error is not None and result.error.code is ErrorCode.INVALID_RESPONSE
    assert len(service.projection.actions[0].results) == 2
    assert not tools.invocations


def test_mixed_answer_and_tools_preserved_then_rejected() -> None:
    service, _, tools = assemble((Reply(text="<answer>old</answer>", calls=ADD.calls),))
    result = asyncio.run(service.run())
    assert result.final_answer is None and result.final_commit_event_id is None
    node = service.projection.actions[0]
    assert node.proposal is not None and "old" in node.proposal.message.text
    assert node.rejection is not None and node.commit_event is None
    assert not tools.invocations


def test_runtime_failure_keeps_success_skips_tail_and_allows_new_model_action() -> None:
    service, model, tools = assemble((Reply(calls=ADD.calls * 3), ADD, ANSWER), fail_on=2)
    result = asyncio.run(service.run())
    assert result.status is RunStatus.COMPLETED
    outputs = service.projection.actions[0].results
    assert [item.status for item in outputs] == [
        ToolStatus.SUCCEEDED,
        ToolStatus.FAILED,
        ToolStatus.SKIPPED,
    ]
    assert outputs[0].text == "42" and outputs[1].error is not None
    assert outputs[1].error.code is ErrorCode.TOOL_ERROR
    assert outputs[2].error is not None and outputs[2].error.code is ErrorCode.PREVIOUS_CALL_FAILED
    assert outputs[2].call_id not in tools.invocations
    assert len(tools.invocations) == 3
    assert len(model.states[1].messages[-3:]) == 3
    assert "tool_error" in model.states[1].messages[-2].text
    assert "previous_call_failed" in model.states[1].messages[-1].text


def test_model_error_is_terminal_and_does_not_leak_exception_text() -> None:
    service, _, tools = assemble((RuntimeError("private diagnostic marker"),))
    result = asyncio.run(service.run())
    assert result.error is not None and result.error.code is ErrorCode.MODEL_ERROR
    assert result.final_answer is None and not tools.invocations
    assert "private diagnostic marker" not in "".join(to_json(event) for event in service.history)


@pytest.mark.parametrize(
    "text",
    ["", "ordinary untagged reply", "<answer></answer>", "<answer>old</answer><answer> </answer>"],
)
def test_missing_or_empty_latest_answer_fails_without_old_answer_fallback(text: str) -> None:
    service, _, _ = assemble((Reply(text=text),))
    result = asyncio.run(service.run())
    assert result.error is not None and result.error.code is ErrorCode.INVALID_RESPONSE
    assert result.final_answer is None


def test_last_complete_answer_is_canonical() -> None:
    service, _, _ = assemble(
        (Reply(text="<answer>old</answer><answer> 42\n</answer><answer>unfinished"),)
    )
    result = asyncio.run(service.run())
    assert result.final_answer is not None and result.final_answer.text == "42"
    final = next(event for event in service.history if isinstance(event.payload, ActionCommitted))
    assert (
        isinstance(final.payload, ActionCommitted)
        and final.payload.final_answer == result.final_answer
    )


def test_step_budget_counts_requests_and_does_not_invent_final_answer() -> None:
    service, model, tools = assemble((ADD, ANSWER), RunConfig(max_steps=1))
    result = asyncio.run(service.run())
    assert result.error is not None and result.error.code is ErrorCode.MAX_STEPS
    assert result.final_answer is None and model.calls == 1 and len(tools.invocations) == 1
    assert service.projection.actions[0].observation_event_id is not None


def test_model_timeout_cancels_fake_and_terminates() -> None:
    service, model, tools = assemble(
        (ANSWER,), RunConfig(model_timeout_seconds=0.01), model_delay=0.1
    )
    result = asyncio.run(service.run())
    assert result.error is not None and result.error.code is ErrorCode.TIMEOUT
    assert model.cancelled and not tools.invocations


def test_tool_timeout_records_failure_before_returning_observation() -> None:
    service, _, tools = assemble((ADD, ANSWER), RunConfig(tool_timeout_seconds=0.01), delay_on=1)
    result = asyncio.run(service.run())
    assert result.status is RunStatus.COMPLETED
    output = service.projection.actions[0].results[0]
    assert output.error is not None and output.error.code is ErrorCode.TIMEOUT
    assert tools.cancelled == [output.call_id]
    assert service.projection.actions[0].observation_event_id is not None


def test_repeated_command_and_execution_return_original_receipts() -> None:
    async def scenario() -> None:
        service, _, tools = assemble((ADD,))
        service.start()
        proposal = await service.propose()
        command = service.controller.decide(service.context, service.projection.snapshot, proposal)
        receipt = service.commit(command)
        count = len(service.history)
        assert service.commit(command) == receipt and len(service.history) == count
        with pytest.raises(ContractError, match="Command ID reused"):
            service.commit(replace(command, expected_seq=command.expected_seq + 1))
        observation = await service.execute(receipt)
        count = len(service.history)
        assert await service.execute(receipt) == observation
        assert service.commit(command) == receipt
        assert len(service.history) == count and len(tools.invocations) == 1

    asyncio.run(scenario())


def test_forged_or_cross_run_receipt_and_stale_command_do_not_execute() -> None:
    async def scenario() -> None:
        service, _, tools = assemble((ADD,))
        service.start()
        proposal = await service.propose()
        command = service.controller.decide(service.context, service.projection.snapshot, proposal)
        before = service.history
        with pytest.raises(ContractError):
            service.commit(replace(command, expected_seq=1))
        with pytest.raises(ContractError):
            service.commit(replace(command, run_id=uuid4()))
        fake_receipt = replace(before[-1], payload=ActionCommitted(command=command))
        with pytest.raises(ContractError):
            await service.execute(fake_receipt)
        with pytest.raises(ContractError):
            await tools.execute(service.context, fake_receipt, proposal.message.tool_calls[0])
        assert not tools.invocations and service.history == before

    asyncio.run(scenario())


def test_sink_failure_during_commit_prevents_tool_execution() -> None:
    class RefusingSink(MemoryEventSink):
        def append(self, event: RolloutEvent) -> None:
            if isinstance(event.payload, ActionCommitted):
                raise OSError("Synthetic sink failure")
            super().append(event)

    events = RefusingSink()
    tools = FakeToolGateway(events)
    service = RolloutService(
        demo_context(), ScriptedModel((ADD,)), tools, events, DefaultAutoController()
    )
    with pytest.raises(OSError):
        asyncio.run(service.run())
    assert not tools.invocations
    assert not any(isinstance(event.payload, RunFinished) for event in service.history)


def test_repeat_completed_run_is_read_only_but_changed_context_conflicts() -> None:
    service, model, tools = assemble((ADD, ANSWER))
    result = asyncio.run(service.run())
    count = len(service.history)
    assert asyncio.run(service.run()) == result
    assert len(service.history) == count and model.calls == 2 and len(tools.invocations) == 1
    changed = RolloutService(
        replace(service.context, external_task_id="other"),
        model,
        tools,
        service.events,
        DefaultAutoController(),
    )
    with pytest.raises(ContractError, match="Run ID reused"):
        changed.start()


@pytest.mark.parametrize("bad_kind", ["type", "stale", "foreign"])
def test_gateway_response_contract_errors_are_terminal(bad_kind: str) -> None:
    class BadModel(ScriptedModel):
        async def propose(
            self, context: RunContext, state: StateSnapshot, request: ModelRequested
        ) -> ActionProposal:
            proposal = await super().propose(context, state, request)
            if bad_kind == "type":
                return cast(ActionProposal, {})
            if bad_kind == "stale":
                return replace(proposal, based_on_seq=1)
            return replace(proposal, run_id=uuid4())

    events = MemoryEventSink()
    tools = FakeToolGateway(events)
    service = RolloutService(
        demo_context(), BadModel((ANSWER,)), tools, events, DefaultAutoController()
    )
    result = asyncio.run(service.run())
    assert result.error is not None and result.error.code is ErrorCode.INVALID_RESPONSE
    assert not tools.invocations and service.projection.actions[0].proposal is None


def test_recorded_commit_alone_does_not_allow_bypassing_execution_start() -> None:
    async def scenario() -> None:
        service, _, tools = assemble((ADD,))
        service.start()
        proposal = await service.propose()
        command = service.controller.decide(service.context, service.projection.snapshot, proposal)
        receipt = service.commit(command)
        with pytest.raises(ContractError):
            await tools.execute(service.context, receipt, proposal.message.tool_calls[0])
        assert not tools.invocations

    asyncio.run(scenario())


def test_failed_result_write_does_not_claim_completion_or_retry_execution() -> None:
    class BrokenResultSink(MemoryEventSink):
        def append(self, event: RolloutEvent) -> None:
            if isinstance(event.payload, ToolCompleted):
                raise OSError("Synthetic result write failure")
            super().append(event)

    events = BrokenResultSink()
    tools = FakeToolGateway(events)
    service = RolloutService(
        demo_context(), ScriptedModel((ADD, ANSWER)), tools, events, DefaultAutoController()
    )
    with pytest.raises(OSError):
        asyncio.run(service.run())
    assert len(tools.invocations) == 1 and service.projection.result is None
    assert isinstance(service.history[-1].payload, ToolStarted)
    with pytest.raises(ContractError, match="Unfinished runs"):
        asyncio.run(service.run())
    assert len(tools.invocations) == 1
