"""Explicit caption deadlines retain legacy identity, observer scope and recovery accounting."""

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4, uuid5

import pytest

from insrc.domain.codec import ContractError, strict_json
from insrc.durable.storage_support import StoreError
from insrc.experiments.application import run_experiment
from insrc.knowledge.contracts import digest
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.accumulation import AccumulationPolicy, accumulate
from insrc.learning.contracts import KnowledgeArtifact, artifact_body
from insrc.learning.generation import GenerationBudget, GenerationScope, TextReply
from insrc.learning.generation_retry import attempt_id, authorize_generation_retry
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.store import LearningStore
from insrc.workflow.config import load_workflow_config
from tests.experiment_helpers import fixture_config, prepared_shard
from tests.test_accumulation import Gateway, policy
from tests.test_accumulation_operations import NOW
from tests.test_adapters import png
from tests.test_skill_sample_production import freeze_runs, sample

FIELD = "caption_observer_timeout_seconds"


def configured(root: Path, value: str | None) -> Path:
    path = fixture_config(root)
    if value is not None:
        path.write_text(
            path.read_text().replace("[workflow]", f"[workflow]\n{FIELD}={value}"), encoding="utf-8"
        )
    return path


def image_trajectory(root: Path, images: int = 1) -> KnowledgeArtifact:
    return freeze_runs(
        root / "runtime",
        (
            (
                "visual",
                "Inspect the visible evidence.",
                tuple(png(20 + i, 20) for i in range(images)),
            ),
        ),
    )[0]


def call(
    knowledge: KnowledgeStore,
    learning: LearningStore,
    operation: UUID,
    trajectory: KnowledgeArtifact,
    gateway: Gateway,
    caption: Gateway,
    chosen: AccumulationPolicy | None = None,
    **kwargs: Any,
) -> KnowledgeArtifact:
    return asyncio.run(
        accumulate(
            knowledge,
            learning,
            operation,
            (sample("visual", trajectory),),
            gateway=gateway,
            caption_gateway=caption,
            created_at=NOW,
            policy=chosen or policy(produce_skill=False),
            **kwargs,
        )
    )


def caption_scope(learning: LearningStore, operation: UUID) -> KnowledgeArtifact:
    scope = learning.binding(uuid5(uuid5(operation, "caption-budget"), "generation-budget"))
    assert scope is not None
    return scope


def test_omitted_workflow_setting_preserves_the_prechange_manifest_identity(tmp_path: Path) -> None:
    config = load_workflow_config(configured(tmp_path, None))
    assert config.caption_observer_timeout_seconds is None
    assert FIELD not in config.manifest()
    # Captured from the existing C5 fixture before the new option was implemented.
    assert (
        digest(config.manifest())
        == "b0ce3caed2e9e3af96a228c60d0b93276e82335f9c1d436e6694c4775d1e3fba"
    )
    assert replace(config, caption_observer_timeout_seconds=None).manifest() == config.manifest()


@pytest.mark.parametrize("value", ["1", "300"])
def test_explicit_workflow_deadline_accepts_the_documented_boundaries(
    tmp_path: Path, value: str
) -> None:
    config = load_workflow_config(configured(tmp_path, value))
    assert config.caption_observer_timeout_seconds == float(value)
    assert config.manifest()[FIELD] == float(value)


@pytest.mark.parametrize(
    "raw,value",
    [
        ("true", True),
        ("0", 0),
        ("-1", -1),
        ("0.5", 0.5),
        ("301", 301),
        ("inf", float("inf")),
        ("nan", float("nan")),
        ('"180"', "180"),
    ],
)
def test_invalid_deadlines_fail_before_accumulation_writes(
    tmp_path: Path, raw: str, value: Any
) -> None:
    with pytest.raises(ContractError):
        load_workflow_config(configured(tmp_path, raw))
    config = load_workflow_config(configured(tmp_path, None))
    with pytest.raises(ContractError):
        replace(config, caption_observer_timeout_seconds=value).manifest()
    gateway = Gateway()
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        before = learning.statistics()
        with pytest.raises(ContractError):
            asyncio.run(
                accumulate(
                    knowledge,
                    learning,
                    uuid4(),
                    (),
                    gateway=gateway,
                    created_at=NOW,
                    caption_observer_timeout_seconds=value,
                )
            )
        assert learning.statistics() == before and gateway.calls == []


def test_explicit_observer_and_hard_caption_budget_are_mutually_exclusive(tmp_path: Path) -> None:
    path = configured(tmp_path, "180")
    path.write_text(
        path.read_text() + "\n[accumulation.caption_budget]\nmax_calls=1\n", encoding="utf-8"
    )
    with pytest.raises(ContractError):
        load_workflow_config(path)
    gateway = Gateway()
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        before = learning.statistics()
        with pytest.raises(ContractError):
            asyncio.run(
                accumulate(
                    knowledge,
                    learning,
                    uuid4(),
                    (),
                    gateway=gateway,
                    created_at=NOW,
                    policy=policy(caption_budget=GenerationBudget(max_calls=1)),
                    caption_observer_timeout_seconds=180.0,
                )
            )
        assert learning.statistics() == before and not gateway.calls


def test_omitted_and_none_accumulation_replay_keep_old_input_output_and_scope(
    tmp_path: Path,
) -> None:
    trajectory = image_trajectory(tmp_path)
    operation, gateway, caption = uuid4(), Gateway(), Gateway()
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        learning.put(trajectory)
        result = call(knowledge, learning, operation, trajectory, gateway, caption)
        (inputs,) = learning.artifacts("accumulation-input")
        scope = caption_scope(learning, operation)
        assert FIELD not in artifact_body(inputs)
        assert artifact_body(scope)["local_policy"] == {
            "max_local_attempts": 512,
            "timeout_seconds": 60,
        }
        assert artifact_body(scope)["budget"] is None
        scope_json, input_json, result_json = scope.body_json, inputs.body_json, result.body_json
        calls = len(caption.calls), len(gateway.calls)
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        repeated = call(
            knowledge,
            learning,
            operation,
            trajectory,
            gateway,
            caption,
            caption_observer_timeout_seconds=None,
        )
        assert repeated == result and repeated.body_json == result_json
        assert caption_scope(learning, operation).body_json == scope_json
        assert learning.artifacts("accumulation-input")[0].body_json == input_json
        assert (len(caption.calls), len(gateway.calls)) == calls
        with pytest.raises((ContractError, StoreError)):
            call(
                knowledge,
                learning,
                operation,
                trajectory,
                gateway,
                caption,
                caption_observer_timeout_seconds=180.0,
            )
        assert caption_scope(learning, operation).body_json == scope_json
        assert (len(caption.calls), len(gateway.calls)) == calls


def test_formal_workflow_passes_180_to_the_observer_scope(tmp_path: Path) -> None:
    path = configured(tmp_path, "180")
    path.write_text(
        path.read_text().replace("[workflow]", "[workflow]\ncaption_timeout_seconds=180"),
        encoding="utf-8",
    )
    # The formal fixture profile allows its fixed text task. Visual execution is
    # exercised separately below; this checks the real workflow-to-scope wiring.
    shard = prepared_shard(tmp_path, "train", ("task",))
    root = tmp_path / "experiment"
    result = asyncio.run(run_experiment(root, path, (shard,)))
    assert result["status"] == "ready"
    with (
        KnowledgeStore(root / "knowledge") as knowledge,
        LearningStore(root / "learning", knowledge.store_id) as learning,
    ):
        (inputs,) = learning.artifacts("accumulation-input")
        assert artifact_body(inputs)[FIELD] == 180.0
        scopes = learning.artifacts("generation-budget")
        (selected,) = [item for item in scopes if artifact_body(item)["category"] == "caption"]
        assert artifact_body(selected)["budget"] is None
        assert artifact_body(selected)["local_policy"] == {
            "max_local_attempts": 512,
            "timeout_seconds": 180.0,
        }
        assert len(selected.parents) == 1
        parent = learning.artifact(selected.parents[0])
        assert (
            artifact_body(parent)["category"] == "job" and artifact_body(parent)["budget"] is None
        )


def test_explicit_timeout_does_not_enable_the_default_twelve_call_caption_cap(
    tmp_path: Path,
) -> None:
    trajectory = image_trajectory(tmp_path, images=13)
    operation, gateway, caption = uuid4(), Gateway(), Gateway()
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        learning.put(trajectory)
        result = call(
            knowledge,
            learning,
            operation,
            trajectory,
            gateway,
            caption,
            caption_observer_timeout_seconds=180.0,
        )
        body = artifact_body(result)
        assert body["status"] == "completed"
        assert len(caption.calls) == 13
        assert body["usage"]["caption"]["external_calls"] == 13
        assert body["usage"]["experience"]["external_calls"] == 2
        assert body["usage"]["job"]["external_calls"] == 15
        scope = caption_scope(learning, operation)
        assert artifact_body(scope)["budget"] is None
        requests = [
            artifact_body(item)
            for item in learning.artifacts("generation-request")
            if artifact_body(item)["operation"] == "caption"
        ]
        assert len(requests) == 13
        assert all(item["scope_ids"] == [scope.artifact_id, scope.parents[0]] for item in requests)


@pytest.mark.parametrize("interruption", ["deadline", "cancel"])
def test_unknown_caption_recovery_keeps_timeout_scope_and_parent_spending(
    tmp_path: Path, interruption: str
) -> None:
    class SlowOnce(Gateway):
        def __init__(self) -> None:
            super().__init__()
            self.entered = asyncio.Event()
            self.cancelled = False

        async def generate(self, operation: str, inputs_json: str) -> TextReply:
            if not self.calls:
                self.calls.append((operation, strict_json(inputs_json)))
                self.entered.set()
                try:
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    self.cancelled = True
                    raise
            return await super().generate(operation, inputs_json)

    trajectory = image_trajectory(tmp_path)
    operation, gateway, caption = uuid4(), Gateway(), SlowOnce()
    total = GenerationBudget(max_calls=2)
    chosen = policy(produce_skill=False, total_budget=total)
    retry = LearningRetryPolicy(initial_delay_seconds=0, max_delay_seconds=0)
    options: dict[str, Any] = {"caption_observer_timeout_seconds": 1.0, "retry_policy": retry}
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        learning.put(trajectory)

        async def first() -> KnowledgeArtifact | None:
            task = asyncio.create_task(
                accumulate(
                    knowledge,
                    learning,
                    operation,
                    (sample("visual", trajectory),),
                    gateway=gateway,
                    caption_gateway=caption,
                    created_at=NOW,
                    policy=chosen,
                    **options,
                )
            )
            await caption.entered.wait()
            if interruption == "cancel":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                return None
            return await task

        initial = asyncio.run(first())
        if initial is not None:
            assert artifact_body(initial)["status"] == "deferred"
        assert caption.cancelled and len(caption.calls) == 1 and gateway.calls == []
        (outcome,) = [
            item
            for item in learning.artifacts("generation")
            if artifact_body(item)["operation"] == "caption"
        ]
        assert artifact_body(outcome)["status"] == "unknown"
        assert artifact_body(outcome)["error_code"] == (
            "cancelled" if interruption == "cancel" else "timeout"
        )
        assert artifact_body(outcome)["may_have_been_sent"] is True
        assert artifact_body(outcome)["text"] == ""
        original_scope = caption_scope(learning, operation)
        root_scope = GenerationScope(learning, uuid5(operation, "budget"), total)
        root_id = root_scope.artifact.artifact_id
        assert root_scope.usage()["unknown_usage_attempts"] == 1
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        for _ in range(2):
            result = call(
                knowledge, learning, operation, trajectory, gateway, caption, chosen, **options
            )
            assert artifact_body(result)["status"] == "deferred"
        assert len(caption.calls) == 1 and not gateway.calls
        logical = uuid5(uuid5(operation, "sample/visual"), "caption/0")
        decision = authorize_generation_retry(
            learning,
            logical,
            parent_attempt_id=attempt_id(logical, 0),
            reason="Explicit synthetic unknown-caption decision",
        )
        assert decision is not None
        resumed = call(
            knowledge, learning, operation, trajectory, gateway, caption, chosen, **options
        )
        assert artifact_body(resumed)["status"] == "deferred"
        assert len(caption.calls) == 2 and not gateway.calls
        assert caption_scope(learning, operation) == original_scope
        root_scope = GenerationScope(learning, uuid5(operation, "budget"), total)
        assert root_scope.artifact.artifact_id == root_id
        assert root_scope.usage()["external_calls"] == 2
        assert root_scope.usage()["unknown_usage_attempts"] == 1
        assert root_scope.usage()["output_tokens"] == 128 + 20
        requests = [
            artifact_body(item)
            for item in learning.artifacts("generation-request")
            if artifact_body(item)["operation"] == "caption"
        ]
        assert len(requests) == 2 and {item["attempt_index"] for item in requests} == {0, 1}
        assert all(item["scope_ids"] == [original_scope.artifact_id, root_id] for item in requests)
        root_scope.extend_budget(
            uuid4(), replace(total, max_calls=4), reason="Explicit synthetic parent grant"
        )
        completed = call(
            knowledge, learning, operation, trajectory, gateway, caption, chosen, **options
        )
        assert artifact_body(completed)["status"] == "completed"
        assert len(caption.calls) == 2 and len(gateway.calls) == 2
        assert root_scope.usage()["external_calls"] == 4
        assert root_scope.usage()["unknown_usage_attempts"] == 1
        assert root_scope.artifact.artifact_id == root_id
