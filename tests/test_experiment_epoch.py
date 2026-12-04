"""Fixed epochs validate actual reading attachments, including pre-runtime caches."""

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4, uuid5

import pytest

from insrc.adapters.application import adapter_limits
from insrc.domain.codec import ContractError, to_data
from insrc.domain.contracts import Message, Role, RunContext
from insrc.durable.storage_support import StoreError
from insrc.durable.store import RuntimeStore
from insrc.experiments.application import run_experiment
from insrc.experiments.epoch import freeze_epoch, validate_epoch, validate_epoch_slot
from insrc.experiments.manifest import BoundShard, ExperimentManifest, build_manifest
from insrc.learning.contracts import artifact_body, make_artifact
from insrc.learning.embeddings import HashEmbedding
from insrc.learning.runtime import format_injection
from insrc.workflow.application import WorkflowSession, build_reading_gateway
from insrc.workflow.config import WorkflowConfig, load_workflow_config
from tests.experiment_helpers import fixture_config, prepared_shard
from tests.test_knowledge_reading import publish_experiences, publish_skill


def prepared(
    tmp_path: Path, *, evaluated: bool = False
) -> tuple[Path, WorkflowConfig, ExperimentManifest, tuple[BoundShard, ...]]:
    config_path = fixture_config(tmp_path)
    evaluation = prepared_shard(
        tmp_path, "evaluation", ("evaluation/0", "evaluation/1"), role="evaluation"
    )
    config = load_workflow_config(config_path)
    root = tmp_path / "state"
    asyncio.run(run_experiment(root, config_path, (evaluation,)))
    if evaluated:
        asyncio.run(run_experiment(root, config_path, (evaluation,), phase="evaluate", resume=True))
    manifest, shards = build_manifest((evaluation,), config)
    return root, config, manifest, shards


def ready(session: WorkflowSession, manifest: ExperimentManifest) -> Any:
    value = session.learning.binding(uuid5(manifest.experiment_id, "ready"))
    assert value is not None
    return value


def test_epoch_binds_components_recipe_and_missing_slots_without_changing_c2_ids(
    tmp_path: Path,
) -> None:
    root, config, manifest, shards = prepared(tmp_path)

    async def run() -> None:
        async with WorkflowSession(root, config, namespaced=True) as session:
            before = session.knowledge.statistics()
            run_id = manifest.rollout_id("evaluation", 0, 0, 0)
            epoch = freeze_epoch(session, manifest, shards, ready(session, manifest))
            assert freeze_epoch(session, manifest, shards, ready(session, manifest)) == epoch
            body = artifact_body(epoch)
            assert body["epoch_id"] == str(uuid5(manifest.experiment_id, "evaluation-epoch/v1"))
            assert body["budget_comparison"] == "not-token-budget-matched"
            assert body["run_adoption_policy"] == "validate-actual-input-and-reading/v1"
            proof = validate_epoch_slot(session, manifest, shards, epoch, 0, 0, 0)
            assert proof["run_id"] == str(run_id) and proof["run_status"] == "missing"
            assert proof["reading_id"] is None
            assert session.knowledge.statistics() == before

    asyncio.run(run())


def test_completed_c2_runs_are_adopted_only_with_their_actual_reading_and_commit(
    tmp_path: Path,
) -> None:
    root, config, manifest, shards = prepared(tmp_path, evaluated=True)

    async def run() -> None:
        async with WorkflowSession(root, config, namespaced=True) as session:
            epoch = freeze_epoch(session, manifest, shards, ready(session, manifest))
            before = session.learning.statistics()
            for index in range(2):
                proof = validate_epoch_slot(session, manifest, shards, epoch, 0, index, 0)
                state = session.runtime.state(UUID(proof["run_id"]))
                assert proof["run_status"] == "completed"
                assert proof["reading_id"] is not None and proof["final_answer_sha256"] is not None
                assert state.result is not None
                assert proof["final_commit_event_id"] == str(state.result.final_commit_event_id)
            assert session.learning.statistics() == before

    asyncio.run(run())


@pytest.mark.parametrize("change", ("experience", "skill"))
def test_epoch_rejects_live_component_drift(tmp_path: Path, change: str) -> None:
    root, config, manifest, shards = prepared(tmp_path)

    async def run() -> None:
        async with WorkflowSession(root, config, namespaced=True) as session:
            epoch = freeze_epoch(session, manifest, shards, ready(session, manifest))
            if change == "experience":
                publish_experiences(session.knowledge, ("Inspect before answering.",))
            else:
                publish_skill(session.learning)
            with pytest.raises(ContractError, match="knowledge changed"):
                validate_epoch(session, manifest, epoch)
            with pytest.raises(ContractError, match="knowledge changed"):
                freeze_epoch(session, manifest, shards, ready(session, manifest))

    asyncio.run(run())


def test_epoch_rejects_unbound_ready_and_other_runtime_identity(tmp_path: Path) -> None:
    root, config, manifest, shards = prepared(tmp_path)

    async def run() -> None:
        async with WorkflowSession(root, config, namespaced=True) as session:
            saved = ready(session, manifest)
            wrong = make_artifact(
                "experiment-ready",
                {**artifact_body(saved), "accepted_partial": True},
                saved.parents,
            )
            with pytest.raises(ContractError, match="bound training-ready"):
                freeze_epoch(session, manifest, shards, wrong)
            epoch = freeze_epoch(session, manifest, shards, saved)
            original = session.runtime
            with RuntimeStore(
                tmp_path / "another-runtime", adapter_limits(tmp_path / "another-runtime")
            ) as another:
                session.runtime = another
                with pytest.raises(ContractError, match="epoch identity changed"):
                    validate_epoch(session, manifest, epoch)
                session.runtime = original

    asyncio.run(run())


def test_epoch_rejects_changed_config_and_shard_contents(tmp_path: Path) -> None:
    root, config, manifest, shards = prepared(tmp_path)

    async def run() -> None:
        async with WorkflowSession(root, config, namespaced=True) as session:
            epoch = freeze_epoch(session, manifest, shards, ready(session, manifest))
            sample = replace(shards[0].spec.samples[0], expected_answer="different reference")
            spec = replace(shards[0].spec, samples=(sample, shards[0].spec.samples[1]))
            with pytest.raises(ContractError, match="shard binding changed"):
                validate_epoch_slot(
                    session, manifest, (replace(shards[0], spec=spec),), epoch, 0, 0, 0
                )
            session.config = replace(config, reading=replace(config.reading, top_k=1))
            with pytest.raises(ContractError, match="configuration changed"):
                validate_epoch(session, manifest, epoch)

    asyncio.run(run())


@pytest.mark.parametrize("change", ("question", "configuration", "images", "composition"))
def test_incomplete_workflow_cache_is_checked_before_runtime_creation(
    tmp_path: Path, change: str
) -> None:
    root, config, manifest, shards = prepared(tmp_path)

    async def run() -> None:
        async with WorkflowSession(root, config, namespaced=True) as session:
            epoch = freeze_epoch(session, manifest, shards, ready(session, manifest))
            operation = manifest.rollout_id("evaluation", 0, 0, 0)
            body: dict[str, Any] = {
                "request": {
                    "schema_version": "insrc.workflow-request/v1",
                    "operation_id": str(operation),
                    "action": "infer",
                    "external_task_id": "evaluation/0",
                    "question": shards[0].spec.samples[0].question,
                    "images": [],
                },
                "configuration": config.manifest(),
                "images_sha256": [],
                "composition": "namespaced/v1",
                "created_at": "2026-12-02T00:00:00+00:00",
            }
            if change == "question":
                body["request"]["question"] = "Another task"
            elif change == "configuration":
                body["configuration"]["profile"] = "different"
            elif change == "images":
                body["images_sha256"] = ["a" * 64]
            else:
                del body["composition"]
            saved = session.learning.put(make_artifact("workflow-input", body))
            session.learning.bind(uuid5(operation, "workflow-input/v1"), saved.artifact_id)
            with pytest.raises(ContractError, match="workflow input changed"):
                validate_epoch_slot(session, manifest, shards, epoch, 0, 0, 0)

    asyncio.run(run())


@pytest.mark.parametrize("change", ("plan", "policy", "model", "generator", "embedding", "scope"))
def test_partial_reading_cache_cannot_reuse_another_snapshot_or_model(
    tmp_path: Path, change: str
) -> None:
    root, config, manifest, shards = prepared(tmp_path)

    async def run() -> None:
        async with WorkflowSession(root, config, namespaced=True) as session:
            epoch = freeze_epoch(session, manifest, shards, ready(session, manifest))
            body = artifact_body(epoch)
            run_id = manifest.rollout_id("evaluation", 0, 0, 0)
            actor = body["actor_identity"]
            from insrc.domain.codec import from_data
            from insrc.domain.contracts import RunConfig

            context = RunContext(
                run_id=run_id,
                external_task_id="evaluation/0",
                input=Message(
                    message_id=uuid5(run_id, "question"),
                    role=Role.USER,
                    text=shards[0].spec.samples[0].question,
                ),
                config=from_data(actor["run"], RunConfig),
                model_id=actor["model_id"],
                model_version="old-implementation" if change == "model" else actor["model_version"],
                prompt_version=actor["prompt_version"],
            )
            reading_op = uuid5(run_id, "reading")
            inp = session.learning.put(
                make_artifact(
                    "reading-input",
                    {
                        "context": to_data(context),
                        "policy": to_data(
                            replace(config.reading, mode="none")
                            if change == "policy"
                            else config.reading
                        ),
                        "generator": "old-generator"
                        if change == "generator"
                        else build_reading_gateway(config, context, session.runtime).identity,
                        "embedding_identity": "old-embedding"
                        if change == "embedding"
                        else HashEmbedding().identity,
                        "embedding_dimensions": HashEmbedding().dimensions,
                        "scope_id": str(
                            uuid5(run_id, "other-budget" if change == "scope" else "reading-budget")
                        ),
                    },
                )
            )
            session.learning.bind(uuid5(reading_op, "input"), inp.artifact_id)
            snapshot = {**body["knowledge"]["experience_snapshot"], "snapshot_id": "b" * 64}
            plan = session.learning.put(
                make_artifact(
                    "reading-plan",
                    {
                        "experience_snapshot": snapshot,
                        "skill_binding": body["knowledge"]["skill_binding"],
                        "capture_semantics": "explicit-components-not-cross-store-atomic",
                    },
                    (inp.artifact_id,),
                )
            )
            session.learning.bind(uuid5(reading_op, "plan"), plan.artifact_id)
            with pytest.raises(
                ContractError,
                match="reading plan knowledge|reading policy|task or actor|generator or embedding",
            ):
                validate_epoch_slot(session, manifest, shards, epoch, 0, 0, 0)

    asyncio.run(run())


def test_epoch_detects_reading_recipe_change_without_config_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, config, manifest, shards = prepared(tmp_path)

    async def run() -> None:
        async with WorkflowSession(root, config, namespaced=True) as session:
            epoch = freeze_epoch(session, manifest, shards, ready(session, manifest))
            monkeypatch.setattr("insrc.workflow.fixtures.digest", lambda value: "b" * 64)
            with pytest.raises(ContractError, match="epoch identity changed"):
                validate_epoch(session, manifest, epoch)
            with pytest.raises(ContractError, match="epoch changed"):
                freeze_epoch(session, manifest, shards, ready(session, manifest))

    asyncio.run(run())


def test_runtime_corruption_is_not_reported_as_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, config, manifest, shards = prepared(tmp_path)

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise StoreError("corrupt_event_log")

    async def run() -> None:
        async with WorkflowSession(root, config, namespaced=True) as session:
            epoch = freeze_epoch(session, manifest, shards, ready(session, manifest))
            monkeypatch.setattr(session.runtime, "state", broken)
            with pytest.raises(StoreError) as error:
                validate_epoch_slot(session, manifest, shards, epoch, 0, 0, 0)
            assert error.value.code == "corrupt_event_log"

    asyncio.run(run())


@pytest.mark.parametrize("kind", ("experience", "skill"))
def test_portable_reading_cannot_claim_foreign_knowledge_membership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    root, config, manifest, shards = prepared(tmp_path, evaluated=True)

    async def run() -> None:
        async with WorkflowSession(root, config, namespaced=True) as session:
            epoch = freeze_epoch(session, manifest, shards, ready(session, manifest))
            run_id = manifest.rollout_id("evaluation", 0, 0, 0)
            reading_key = uuid5(uuid5(run_id, "reading"), "result")
            original_binding = session.learning.binding
            original = original_binding(reading_key)
            assert original is not None
            body = artifact_body(original)
            body["selected"] = [{"kind": kind, "identity": str(uuid4()), "text": "Foreign text"}]
            body["injection_text"] = format_injection(body["selected"])
            substituted = make_artifact("reading", body, original.parents)

            def binding(key: UUID | None = None) -> Any:
                if key == reading_key:
                    return substituted
                return original_binding() if key is None else original_binding(key)

            monkeypatch.setattr(session.learning, "binding", binding)
            with pytest.raises(ContractError, match="outside epoch"):
                validate_epoch_slot(session, manifest, shards, epoch, 0, 0, 0)

    asyncio.run(run())


@pytest.mark.parametrize("mode", ("raw", "adapt"))
def test_training_library_can_be_frozen_and_evaluated_without_component_writes(
    tmp_path: Path, mode: str
) -> None:
    config_path = fixture_config(tmp_path)
    with config_path.open("a", encoding="utf-8") as stream:
        stream.write(f'\n[reading]\nmode="{mode}"\nrewrite=true\n')
    training = prepared_shard(tmp_path, "training", ("training/0",))
    evaluation = prepared_shard(tmp_path, "evaluation", ("evaluation/0",), role="evaluation")
    config = load_workflow_config(config_path)
    root = tmp_path / "state"
    asyncio.run(run_experiment(root, config_path, (training, evaluation)))
    asyncio.run(
        run_experiment(root, config_path, (training, evaluation), phase="evaluate", resume=True)
    )
    manifest, shards = build_manifest((training, evaluation), config)

    async def run() -> None:
        async with WorkflowSession(root, config, namespaced=True) as session:
            epoch = freeze_epoch(session, manifest, shards, ready(session, manifest))
            knowledge = artifact_body(epoch)["knowledge"]
            assert knowledge["experience_snapshot"]["entries"]
            assert knowledge["skill_binding"] is not None
            before = session.knowledge.statistics(), session.learning.statistics()
            proof = validate_epoch_slot(session, manifest, shards, epoch, 1, 0, 0)
            assert proof["run_status"] == "completed"
            selected = artifact_body(session.learning.artifact(proof["reading_id"]))["selected"]
            assert any(
                item["kind"] == ("adapted" if mode == "adapt" else "skill") for item in selected
            )
            assert before == (session.knowledge.statistics(), session.learning.statistics())

    asyncio.run(run())
