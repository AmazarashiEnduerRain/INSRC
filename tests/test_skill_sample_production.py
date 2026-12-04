"""Sample-level multi-rollout SOPs, partial progress, and hierarchical admission."""

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4, uuid5

import pytest

from insrc.adapters.fakes import SumModel
from insrc.adapters.images import ingest_bytes
from insrc.adapters.openai_compatible import ModelConfig
from insrc.demo import demo_context
from insrc.domain.codec import ContractError, strict_json, to_data
from insrc.domain.model_io import ModelUsage
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreError, StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.learning.contracts import KnowledgeArtifact, make_artifact
from insrc.learning.generation import GenerationBudget, OpenAITextGateway, TextExecutor, TextReply
from insrc.learning.production import SkillPolicy, SkillSample, produce_skill
from insrc.learning.runtime import freeze_trajectory
from insrc.learning.store import LearningStore
from tests.test_adapters import png
from tests.test_skill_production import NOW, SOP, RecordingGateway, publish_result


def freeze_runs(
    root: Path, tasks: tuple[tuple[str, str, tuple[bytes, ...]], ...]
) -> tuple[KnowledgeArtifact, ...]:
    async def create() -> tuple[KnowledgeArtifact, ...]:
        result = []
        with RuntimeStore(root, StoreLimits.fake()) as runtime:
            for task_id, question, images in tasks:
                run_id = uuid4()
                context = replace(
                    demo_context(),
                    run_id=run_id,
                    external_task_id=task_id,
                    input=replace(
                        demo_context().input,
                        message_id=uuid4(),
                        text=question,
                        images=tuple(
                            ingest_bytes(runtime.files, image, run_id=run_id, action_id=None)
                            for image in images
                        ),
                    ),
                )
                await DurableRollout(context, runtime, SumModel(), DurableFakeTools(runtime)).run()
                result.append(freeze_trajectory(runtime, run_id))
        return tuple(result)

    return asyncio.run(create())


def sample(task_id: str, *trajectories: KnowledgeArtifact) -> SkillSample:
    return SkillSample(
        external_task_id=task_id,
        trajectory_ids=tuple(item.artifact_id for item in trajectories),
    )


def run_production(
    store: LearningStore,
    executor: TextExecutor,
    operation: UUID,
    groups: tuple[SkillSample, ...],
) -> KnowledgeArtifact:
    return asyncio.run(
        produce_skill(
            store,
            executor,
            operation,
            samples=groups,
            created_at=NOW,
            policy=SkillPolicy(refine_enabled=False),
        )
    )


def test_sample_and_batch_caps_are_explicit(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="rollout limit"):
        SkillSample(external_task_id="a", trajectory_ids=tuple(f"{i:064x}" for i in range(9)))
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = RecordingGateway()
        executor = TextExecutor(store, gateway, uuid4())
        groups = tuple(
            SkillSample(external_task_id=str(i), trajectory_ids=(f"{i:064x}",)) for i in range(9)
        )
        with pytest.raises(ContractError, match="sample batch limit"):
            run_production(store, executor, uuid4(), groups)
        assert not gateway.calls


def test_same_sample_rollouts_produce_one_sop_then_cross_sample_merge(tmp_path: Path) -> None:
    shared_image = png()
    trajectories = freeze_runs(
        tmp_path / "runtime",
        (("a", "same question", (shared_image,)),) * 2 + (("b", "other question", ()),),
    )
    groups = (sample("a", *trajectories[:2]), sample("b", trajectories[2]))
    gateway = RecordingGateway()
    with LearningStore(tmp_path / "learning", uuid4()) as store:
        for trajectory in trajectories:
            store.put(trajectory)
        executor = TextExecutor(store, gateway, uuid4())
        result = run_production(store, executor, uuid4(), groups)
        assert [operation for operation, _ in gateway.calls] == ["extract", "extract", "merge"]
        assert [len(inputs["trajectories"]) for _, inputs in gateway.calls[:2]] == [2, 1]
        first = gateway.calls[0][1]
        assert first["sample_id"] == "a"
        assert len({item["run_id"] for item in first["trajectories"]}) == 2
        assert len(gateway.calls[-1][1]["sops"]) == 2
        body = strict_json(result.body_json)
        assert body["status"] == "candidate" and body["partial"] is False
        assert [item["status"] for item in body["sample_outcomes"]] == ["succeeded", "succeeded"]
        revision = publish_result(store, result)
        assert len(revision.sop_ids) == 2 and len(revision.trajectory_ids) == 3


@pytest.mark.parametrize("mismatch", ["task-id", "question", "image-order"])
def test_group_rejects_different_task_identity_before_model(tmp_path: Path, mismatch: str) -> None:
    first, second = png(20, 20), png(21, 20)
    tasks = (
        ("a", "question", (first, second)),
        (
            "b" if mismatch == "task-id" else "a",
            "different" if mismatch == "question" else "question",
            (second, first) if mismatch == "image-order" else (first, second),
        ),
    )
    trajectories = freeze_runs(tmp_path / "runtime", tasks)
    gateway = RecordingGateway()
    with LearningStore(tmp_path / "learning", uuid4()) as store:
        for trajectory in trajectories:
            store.put(trajectory)
        executor = TextExecutor(store, gateway, uuid4())
        with pytest.raises(ContractError, match="task (identity|inputs)"):
            run_production(store, executor, uuid4(), (sample("a", *trajectories),))
        assert not gateway.calls


def test_flat_multiple_rollouts_and_duplicate_sample_split_are_rejected(tmp_path: Path) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("a", "question", ()),) * 2)
    gateway = RecordingGateway()
    with LearningStore(tmp_path / "learning", uuid4()) as store:
        for trajectory in trajectories:
            store.put(trajectory)
        executor = TextExecutor(store, gateway, uuid4())
        with pytest.raises(ContractError, match="explicit sample groups"):
            asyncio.run(
                produce_skill(
                    store,
                    executor,
                    uuid4(),
                    tuple(item.artifact_id for item in trajectories),
                    created_at=NOW,
                )
            )
        with pytest.raises(ContractError, match="Duplicate Skill sample identity"):
            run_production(
                store, executor, uuid4(), tuple(sample("a", item) for item in trajectories)
            )
        assert not gateway.calls


@pytest.mark.parametrize("failure", ["failed", "invalid-sop"])
def test_sample_failure_keeps_other_sop_and_marks_partial_sources(
    tmp_path: Path, failure: str
) -> None:
    trajectories = freeze_runs(
        tmp_path / "runtime", (("bad", "bad task", ()), ("good", "good task", ()))
    )

    class PartialGateway(RecordingGateway):
        async def generate(self, operation: str, inputs_json: str) -> TextReply:
            inputs = strict_json(inputs_json)
            self.calls.append((operation, inputs))
            if operation == "extract" and inputs["sample_id"] == "bad":
                if failure == "invalid-sop":
                    return TextReply(status="succeeded", text="Nonempty but not a valid SOP.")
                return TextReply(status="failed", error_code="invalid_response")
            return TextReply(status="succeeded", text=SOP)

    gateway = PartialGateway()
    operation, scope = uuid4(), uuid4()
    groups = (sample("bad", trajectories[0]), sample("good", trajectories[1]))
    with LearningStore(tmp_path / "learning", uuid4()) as store:
        for trajectory in trajectories:
            store.put(trajectory)
        result = run_production(store, TextExecutor(store, gateway, scope), operation, groups)
        body = strict_json(result.body_json)
        assert body["status"] == "candidate" and body["partial"] is True
        assert [item["status"] for item in body["sample_outcomes"]] == ["failed", "succeeded"]
        assert [name for name, _ in gateway.calls] == ["extract", "extract", "merge"]
        revision = publish_result(store, result)
        assert revision.trajectory_ids == (trajectories[1].artifact_id,)
        assert len(revision.sop_ids) == 1
    with LearningStore(tmp_path / "learning") as store:
        recovered = PartialGateway()
        assert (
            run_production(store, TextExecutor(store, recovered, scope), operation, groups)
            == result
        )
        assert not recovered.calls

        retry = RecordingGateway()
        fresh = run_production(store, TextExecutor(store, retry, uuid4()), uuid4(), groups)
        assert [name for name, _ in retry.calls] == ["extract", "merge"]
        assert retry.calls[0][1]["sample_id"] == "bad"
        assert strict_json(fresh.body_json)["partial"] is False
        assert store.published() == revision


@pytest.mark.parametrize("limit", ["calls", "input", "local"])
def test_parent_budget_extension_survives_reopen_without_stale_child_ceilings(
    tmp_path: Path, limit: str
) -> None:
    trajectories = freeze_runs(
        tmp_path / "runtime", (("a", "question a", ()), ("b", "question b", ()))
    )
    groups = (sample("a", trajectories[0]), sample("b", trajectories[1]))
    scope, operation = uuid4(), uuid4()
    initial = {
        "calls": GenerationBudget(max_calls=2),
        "input": GenerationBudget(max_input_bytes=100),
        "local": GenerationBudget(max_local_attempts=1),
    }[limit]
    enlarged = {
        "calls": replace(initial, max_calls=3),
        "input": replace(initial, max_input_bytes=2 * 1024 * 1024),
        "local": replace(initial, max_local_attempts=3),
    }[limit]
    paid = TextReply(
        status="succeeded",
        text=SOP,
        usage=ModelUsage(input_tokens=7, output_tokens=8, total_tokens=15),
        may_have_been_sent=True,
    )
    first_gateway = RecordingGateway({"extract": paid, "merge": paid})
    with LearningStore(tmp_path / "learning", uuid4()) as store:
        for trajectory in trajectories:
            store.put(trajectory)
        executor = TextExecutor(store, first_gateway, scope, initial)
        result = run_production(store, executor, operation, groups)
        assert strict_json(result.body_json)["status"] == "deferred"
        assert store.binding(uuid5(operation, "result")) is None
        assert store.statistics()["revisions"] == 0
        before = executor.scope.usage()
    resumed_gateway = RecordingGateway({"extract": paid, "merge": paid})
    with LearningStore(tmp_path / "learning") as store:
        executor = TextExecutor(store, resumed_gateway, scope, initial)
        assert executor.scope.usage() == before
        executor.scope.extend_budget(uuid4(), enlarged, reason="Explicit production test grant")
        result = run_production(store, executor, operation, groups)
        assert strict_json(result.body_json)["status"] == "candidate"
        assert len(first_gateway.calls) + len(resumed_gateway.calls) == 3
        assert executor.scope.usage()["external_calls"] == 3
        if limit != "input":
            assert [name for name, _ in resumed_gateway.calls] == ["extract", "merge"]
        sample_scopes = [
            strict_json(item.body_json)
            for item in store.artifacts("generation-budget")
            if strict_json(item.body_json).get("category") == "sample-sop"
        ]
        assert len(sample_scopes) == 2
        assert all(item["budget"]["max_calls"] == 1 for item in sample_scopes)


def test_sample_grouping_is_fixed_for_operation_identity(tmp_path: Path) -> None:
    trajectories = freeze_runs(
        tmp_path / "runtime", (("a", "question a", ()), ("b", "question b", ()))
    )
    groups = (sample("a", trajectories[0]), sample("b", trajectories[1]))
    with LearningStore(tmp_path / "learning", uuid4()) as store:
        for trajectory in trajectories:
            store.put(trajectory)
        gateway = RecordingGateway()
        executor = TextExecutor(store, gateway, uuid4())
        operation = uuid4()
        run_production(store, executor, operation, groups)
        before = len(gateway.calls)
        with pytest.raises(StoreError, match="^binding_conflict$"):
            run_production(store, executor, operation, tuple(reversed(groups)))
        assert len(gateway.calls) == before


def test_budget_deferral_preserves_completed_sample_for_resume(tmp_path: Path) -> None:
    trajectories = freeze_runs(
        tmp_path / "runtime", (("a", "question a", ()), ("b", "question b", ()))
    )
    groups = (sample("a", trajectories[0]), sample("b", trajectories[1]))

    async def scenario(store: LearningStore) -> None:
        entered, release = asyncio.Event(), asyncio.Event()
        calls: list[tuple[str, dict[str, Any]]] = []

        class ContendedGateway:
            identity = "contended-production/v1"
            max_output_tokens = 128

            async def generate(self, operation: str, inputs_json: str) -> TextReply:
                calls.append((operation, strict_json(inputs_json)))
                if operation == "rewrite":
                    entered.set()
                    await release.wait()
                    return TextReply(status="failed", error_code="credential_unavailable")
                return TextReply(
                    status="succeeded",
                    text=SOP,
                    usage=ModelUsage(input_tokens=7, output_tokens=8, total_tokens=15),
                    may_have_been_sent=True,
                )

        executor = TextExecutor(store, ContendedGateway(), uuid4(), GenerationBudget(max_calls=3))
        outstanding = asyncio.create_task(executor.run(uuid4(), "rewrite", {"busy": True}))
        await asyncio.wait_for(entered.wait(), 5)
        operation = uuid4()
        kwargs: dict[str, Any] = {
            "samples": groups,
            "created_at": NOW,
            "policy": SkillPolicy(refine_enabled=False),
        }
        first = await produce_skill(store, executor, operation, **kwargs)
        body = strict_json(first.body_json)
        assert body["status"] == "deferred"
        assert [item["status"] for item in body["sample_outcomes"]] == ["succeeded", "deferred"]
        assert store.binding(uuid5(operation, "result")) is None
        assert store.statistics()["revisions"] == 0
        release.set()
        await outstanding
        final = await produce_skill(store, executor, operation, **kwargs)
        assert strict_json(final.body_json)["status"] == "candidate"
        assert [(name, body.get("sample_id")) for name, body in calls] == [
            ("rewrite", None),
            ("extract", "a"),
            ("extract", "b"),
            ("merge", None),
        ]
        assert await produce_skill(store, executor, operation, **kwargs) == final
        assert len(calls) == 4

    with LearningStore(tmp_path / "learning", uuid4()) as store:
        for trajectory in trajectories:
            store.put(trajectory)
        asyncio.run(scenario(store))


def test_reopen_reuses_completed_sop_and_defers_uncertain_sample(tmp_path: Path) -> None:
    trajectories = freeze_runs(
        tmp_path / "runtime", (("a", "question a", ()), ("b", "question b", ()))
    )
    groups = (sample("a", trajectories[0]), sample("b", trajectories[1]))
    operation, scope = uuid4(), uuid4()

    class LostResponse(BaseException):
        pass

    class InterruptedGateway(RecordingGateway):
        async def generate(self, operation: str, inputs_json: str) -> TextReply:
            inputs = strict_json(inputs_json)
            self.calls.append((operation, inputs))
            if inputs.get("sample_id") == "b":
                raise LostResponse
            return TextReply(status="succeeded", text=SOP, may_have_been_sent=True)

    gateway = InterruptedGateway()
    with LearningStore(tmp_path / "learning", uuid4()) as store:
        for trajectory in trajectories:
            store.put(trajectory)
        with pytest.raises(LostResponse):
            run_production(store, TextExecutor(store, gateway, scope), operation, groups)
        assert len(gateway.calls) == 2
        assert store.binding(uuid5(operation, "result")) is None
    with LearningStore(tmp_path / "learning") as store:
        recovered = RecordingGateway()
        result = run_production(store, TextExecutor(store, recovered, scope), operation, groups)
        body = strict_json(result.body_json)
        assert body["status"] == "deferred"
        assert [item["status"] for item in body["sample_outcomes"]] == ["succeeded", "deferred"]
        assert body["sample_outcomes"][1]["failure"] == "generation_in_progress_or_interrupted"
        assert not recovered.calls and store.statistics()["revisions"] == 0


@pytest.mark.parametrize("completed", [True, False])
def test_legacy_input_is_verified_without_reinterpreting_old_grouping(
    tmp_path: Path, completed: bool
) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = RecordingGateway()
        scope, operation = uuid4(), uuid4()
        executor = TextExecutor(store, gateway, scope)
        policy = SkillPolicy(refine_enabled=False)
        request = store.put(
            make_artifact(
                "skill-production-input",
                {
                    "trajectories": [],
                    "policy": to_data(policy),
                    "created_at": NOW.isoformat(),
                    "model": gateway.identity,
                    "scope_id": str(scope),
                },
            )
        )
        store.bind(uuid5(operation, "input"), request.artifact_id)
        result = store.put(
            make_artifact(
                "skill-production",
                {"operation_id": str(operation), "status": "unchanged"},
                (request.artifact_id,),
            )
        )
        if completed:
            store.bind(uuid5(operation, "result"), result.artifact_id)
            assert (
                asyncio.run(
                    produce_skill(store, executor, operation, (), created_at=NOW, policy=policy)
                )
                == result
            )
        else:
            with pytest.raises(StoreError, match="^legacy_production_incomplete$"):
                asyncio.run(
                    produce_skill(store, executor, operation, (), created_at=NOW, policy=policy)
                )
        with pytest.raises(ContractError, match="Legacy production input changed"):
            asyncio.run(produce_skill(store, executor, operation, (), created_at=NOW))
        assert not gateway.calls


def test_real_openai_legacy_identity_restores_only_unchanged_production_config(
    tmp_path: Path,
) -> None:
    gateway = OpenAITextGateway(
        ModelConfig(
            base_url="http://127.0.0.1:1/v1",
            model="legacy-offline-fixture",
            api_key_env=None,
            allow_loopback_http=True,
        )
    )
    operation, scope = uuid4(), uuid4()
    policy = SkillPolicy(refine_enabled=False)
    with LearningStore(tmp_path, uuid4()) as store:
        executor = TextExecutor(store, gateway, scope)
        assert executor.legacy_identity is not None
        assert executor.legacy_identity.startswith("openai-text/v1/")
        assert executor.legacy_identity != gateway.identity
        request = store.put(
            make_artifact(
                "skill-production-input",
                {
                    "trajectories": [],
                    "policy": to_data(policy),
                    "created_at": NOW.isoformat(),
                    "model": executor.legacy_identity,
                    "scope_id": str(scope),
                },
            )
        )
        result = store.put(
            make_artifact(
                "skill-production",
                {"operation_id": str(operation), "status": "unchanged"},
                (request.artifact_id,),
            )
        )
        store.bind(uuid5(operation, "input"), request.artifact_id)
        store.bind(uuid5(operation, "result"), result.artifact_id)
        assert (
            asyncio.run(
                produce_skill(store, executor, operation, (), created_at=NOW, policy=policy)
            )
            == result
        )
        changed = TextExecutor(store, gateway, scope, gateways={"merge": gateway})
        with pytest.raises(ContractError, match="gateway mapping changed"):
            asyncio.run(produce_skill(store, changed, operation, (), created_at=NOW, policy=policy))
