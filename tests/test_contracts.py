"""Wire input validation, reference ownership and adversarial event replay."""

import asyncio
from dataclasses import FrozenInstanceError, replace
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4, uuid5

import pytest

from insrc.adapters.fakes import DefaultAutoController, FakeToolGateway, Reply, ScriptedModel
from insrc.adapters.memory import MemoryEventSink
from insrc.demo import demo_context, run_demo
from insrc.domain.codec import ContractError, from_data, from_json, strict_json, to_data, to_json
from insrc.domain.contracts import (
    ArtifactRef,
    Observation,
    RolloutEvent,
    RunConfig,
    RunContext,
    RunFinished,
    ToolCall,
    ToolCompleted,
    ToolResult,
    ToolStatus,
)
from insrc.domain.projection import replay
from insrc.runtime import RolloutService


@pytest.mark.parametrize(
    "mutation",
    [
        "version",
        "unknown",
        "missing",
        "tag",
        "boolean_int",
        "float_nan",
        "bad_id",
        "missing_task_id",
    ],
)
def test_context_wire_rejects_invalid_fields_without_coercion(mutation: str) -> None:
    data = to_data(demo_context())
    if mutation == "version":
        data["schema_version"] = "insrc.runtime/v999"
    elif mutation == "unknown":
        data["hidden_reasoning"] = "not part of this protocol"
    elif mutation == "missing":
        del data["input"]
    elif mutation == "tag":
        data["type"] = "UnregisteredRuntimeType"
    elif mutation == "boolean_int":
        data["config"]["max_steps"] = True
    elif mutation == "float_nan":
        data["config"]["model_timeout_seconds"] = float("nan")
    elif mutation == "bad_id":
        data["run_id"] = "../../outside"
    else:
        data["external_task_id"] = " "
    with pytest.raises(ContractError):
        from_data(data, RunContext)


def test_duplicate_json_keys_and_mutability_are_rejected() -> None:
    with pytest.raises(ContractError):
        from_json('{"type":"RunContext","type":"RunContext"}', RunContext)
    config = RunConfig()
    with pytest.raises(FrozenInstanceError):
        config.max_steps = 100  # type: ignore[misc]
    with pytest.raises(ContractError):
        RunConfig(allowed_tools=["sum"])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "document",
    [
        '{"a": [1e999]}',
        '{"a": -1e999}',
        '{"a": [NaN]}',
        r'{"a": ["\ud800"]}',
        r'{"\udfff": 1}',
    ],
)
def test_json_rejects_invalid_decoded_values_in_tool_arguments(document: str) -> None:
    with pytest.raises(ContractError):
        strict_json(document)


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "duplicate",
        "gap",
        "cross_run",
        "future_cause",
        "wrong_action",
        "without_commit",
        "wrong_result",
        "wrong_observation",
        "final_mismatch",
        "after_terminal",
        "naive_timestamp",
    ],
)
def test_replay_rejects_corrupt_or_forged_sequences(mutation: str) -> None:
    _, original = asyncio.run(run_demo())
    events = list(original)
    if mutation == "missing":
        events = events[1:]
    elif mutation == "duplicate":
        events[2] = replace(events[2], event_id=events[1].event_id)
    elif mutation == "gap":
        events[2] = replace(events[2], seq=100)
    elif mutation == "cross_run":
        events[4] = replace(events[4], run_id=uuid4())
    elif mutation == "future_cause":
        events[4] = replace(events[4], causation_id=events[-1].event_id)
    elif mutation == "wrong_action":
        events[4] = replace(events[4], action_id=uuid4())
    elif mutation == "without_commit":
        del events[3]
        events = [replace(event, seq=index + 1) for index, event in enumerate(events)]
    elif mutation == "wrong_result":
        payload = events[5].payload
        assert isinstance(payload, ToolCompleted)
        events[5] = replace(
            events[5], payload=ToolCompleted(result=replace(payload.result, call_id=uuid4()))
        )
    elif mutation == "wrong_observation":
        events[6] = replace(events[6], payload=Observation(result_event_ids=(events[4].event_id,)))
    elif mutation == "final_mismatch":
        terminal = events[-1].payload
        assert isinstance(terminal, RunFinished) and terminal.result.final_answer is not None
        changed = replace(terminal.result.final_answer, text="fabricated")
        events[-1] = replace(
            events[-1], payload=RunFinished(result=replace(terminal.result, final_answer=changed))
        )
    elif mutation == "after_terminal":
        events.append(
            replace(events[1], seq=12, event_id=uuid4(), causation_id=events[-1].event_id)
        )
    else:
        data = to_data(events[1])
        data["occurred_at"] = datetime(2026, 9, 16).isoformat()
        with pytest.raises(ContractError):
            from_data(data, RolloutEvent)
        return
    with pytest.raises(ContractError):
        replay(tuple(events))


def image_ref(context: RunContext, label: str, action_id: Any = None) -> ArtifactRef:
    # Metadata-only fixture. Byte decoding/hash verification belongs to 2.5/2.6.
    return ArtifactRef(
        artifact_id=uuid5(context.run_id, label),
        run_id=context.run_id,
        action_id=action_id,
        sha256="a" * 64,
        media_type="image/png",
        byte_size=100,
        width=1,
        height=1,
    )


def test_image_metadata_order_roundtrip_and_owned_tool_output() -> None:
    context = demo_context()
    first, second = image_ref(context, "first"), image_ref(context, "second")
    context = replace(context, input=replace(context.input, images=(first, second)))
    assert from_json(to_json(context), RunContext).input.images == (first, second)
    events = MemoryEventSink()

    class ImageTool(FakeToolGateway):
        async def execute(
            self, context: RunContext, receipt: RolloutEvent, call: ToolCall
        ) -> ToolResult:
            output = await super().execute(context, receipt, call)
            return replace(
                output, artifacts=(image_ref(context, "tool-output", receipt.action_id),)
            )

    model = ScriptedModel(
        (Reply(calls=(("sum", '{"a":20,"b":22}'),)), Reply(text="<answer>42</answer>"))
    )
    service = RolloutService(context, model, ImageTool(events), events, DefaultAutoController())
    asyncio.run(service.run())
    assert model.states[0].messages[0].images == (first, second)
    image = model.states[1].messages[-1].images[0]
    assert image.action_id == service.projection.actions[0].action_id
    restored = tuple(from_json(to_json(event), RolloutEvent) for event in service.history)
    assert replay(restored).snapshot.messages[-2].images == (image,)


@pytest.mark.parametrize(
    "mutation", ["duplicate", "other_run", "action_owned", "bad_hash", "dimensions"]
)
def test_invalid_input_image_references_rejected(mutation: str) -> None:
    context = demo_context()
    image = image_ref(context, "first")
    with pytest.raises(ContractError):
        if mutation == "bad_hash":
            replace(image, sha256="broken")
        elif mutation == "dimensions":
            replace(image, width=None)
        else:
            images = (
                (image, image)
                if mutation == "duplicate"
                else (
                    replace(image, run_id=uuid4())
                    if mutation == "other_run"
                    else replace(image, action_id=uuid4()),
                )
            )
            replace(context, input=replace(context.input, images=images))


def test_tool_cannot_attach_artifact_owned_by_another_action() -> None:
    events = MemoryEventSink()
    context = demo_context()

    class BadImageTool(FakeToolGateway):
        async def execute(
            self, context: RunContext, receipt: RolloutEvent, call: ToolCall
        ) -> ToolResult:
            output = await super().execute(context, receipt, call)
            return replace(output, artifacts=(image_ref(context, "foreign", uuid4()),))

    service = RolloutService(
        context,
        ScriptedModel((Reply(calls=(("sum", '{"a":1,"b":2}'),)),)),
        BadImageTool(events),
        events,
        DefaultAutoController(),
    )
    asyncio.run(service.run())
    output = service.projection.actions[0].results[0]
    assert output.status is ToolStatus.FAILED and not output.artifacts
    assert not any(message.images for message in service.projection.snapshot.messages)


def test_numeric_timeout_values_and_invalid_unicode_or_nil_id() -> None:
    data = to_data(demo_context())
    data["config"]["model_timeout_seconds"] = 1
    assert from_data(data, RunContext).config.model_timeout_seconds == 1
    with pytest.raises(ContractError):
        replace(demo_context(), run_id=UUID(int=0))
    with pytest.raises(ContractError):
        replace(demo_context().input, text="\ud800")


def test_snapshot_position_and_duplicate_call_ids_are_invalid() -> None:
    _, events = asyncio.run(run_demo())
    state = replay(events)
    with pytest.raises(ContractError):
        replace(state.snapshot, seq=0)
    proposal = state.actions[0].proposal
    assert proposal is not None
    with pytest.raises(ContractError):
        replace(proposal.message, tool_calls=proposal.message.tool_calls * 2)
