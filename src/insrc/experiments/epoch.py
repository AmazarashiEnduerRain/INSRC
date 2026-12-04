"""A fixed evaluation epoch and proofs of each rollout's actual knowledge input."""

from typing import Any
from uuid import UUID, uuid5

from insrc.domain.codec import ContractError, from_data, require, strict_json, to_data, to_json
from insrc.domain.contracts import Message, Role, RunContext
from insrc.domain.hashing import sha256_text
from insrc.durable.storage_support import StoreError
from insrc.evaluation.application import actor_identity
from insrc.experiments.manifest import (
    NAMESPACE,
    TERMINAL_PARTIAL_POLICY,
    BoundShard,
    ExperimentManifest,
)
from insrc.experiments.selection import training_coverage
from insrc.knowledge.contracts import digest
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.embedding_retry import durable_embedding_identity
from insrc.learning.generation import text_executor_identity
from insrc.learning.runtime import load_reading, validate_reading
from insrc.workflow.application import (
    WorkflowSession,
    build_reading_gateway,
    configured_actor,
    configured_embedding,
    reading_embedding_limits,
)
from insrc.workflow.config import validate_request

VERSION = "fixed-knowledge-evaluation/v1"
KIND = "experiment-evaluation-epoch"
ROOT_KEY = uuid5(NAMESPACE, "experiment-store/v1")


def _bundle(session: WorkflowSession) -> dict[str, Any]:
    skill = session.learning.binding()
    return {
        "experience_snapshot": to_data(session.knowledge.capture()),
        "skill_binding": to_data(skill) if skill else None,
    }


def _actor(session: WorkflowSession) -> dict[str, Any]:
    return dict(strict_json(actor_identity(configured_actor(session.config), namespaced=True)))


def _reading_recipe(session: WorkflowSession, manifest: ExperimentManifest) -> str:
    # A deterministic empty-input probe freezes the real gateway's prompt/image
    # recipe identity without resolving images, opening a budget, or making calls.
    actor = _actor(session)
    operation = uuid5(manifest.experiment_id, "evaluation-epoch/v1")
    context = RunContext(
        run_id=operation,
        external_task_id="evaluation-epoch-recipe",
        input=Message(
            message_id=uuid5(operation, "question"), role=Role.USER, text="Recipe identity"
        ),
        config=configured_actor(session.config).run,
        model_id=actor["model_id"],
        model_version=actor["model_version"],
        prompt_version=actor["prompt_version"],
    )
    return build_reading_gateway(session.config, context, session.runtime).identity


def _manifest(session: WorkflowSession, manifest: ExperimentManifest) -> KnowledgeArtifact:
    require(session.namespaced, "Evaluation epoch requires namespaced workflow composition")
    require(
        strict_json(manifest.workflow_config_json) == session.config.manifest(),
        "Evaluation configuration changed",
    )
    saved = session.learning.binding(ROOT_KEY)
    require(
        saved == make_artifact("experiment-manifest", to_data(manifest)),
        "Experiment manifest is not bound",
    )
    if saved is None:
        raise ContractError("Missing experiment manifest")
    return saved


def _ready(
    session: WorkflowSession, manifest: ExperimentManifest, ready: KnowledgeArtifact
) -> dict[str, Any]:
    require(
        ready.kind == "experiment-ready"
        and session.learning.binding(uuid5(manifest.experiment_id, "ready")) == ready,
        "Evaluation requires the bound training-ready receipt",
    )
    body = artifact_body(ready)
    batches = [
        session.learning.binding(manifest.step_id(i, "batch"))
        for i in range(len(manifest.batches()))
    ]
    require(
        all(item is not None for item in batches)
        and body["batch_ids"] == [item.artifact_id for item in batches if item is not None],
        "Evaluation training dependency changed",
    )
    global_partial = False
    if session.config.experiment_skill_build_profile:
        from insrc.learning.global_skill import validate_global_skill_completion

        require(isinstance(body.get("global_skill_id"), str), "Missing final Skill ready identity")
        completion = session.learning.artifact(body["global_skill_id"])
        require(completion.artifact_id in ready.parents, "Missing final Skill ready dependency")
        frozen_manifest = session.learning.binding(ROOT_KEY)
        if frozen_manifest is None:
            raise ContractError("Missing experiment manifest")
        global_partial = validate_global_skill_completion(
            session.learning,
            frozen_manifest.artifact_id,
            tuple(item.artifact_id for item in batches if item is not None),
            completion,
        )
        require(
            body["accepted_partial"]
            == (
                any(artifact_body(item)["accepted_partial"] for item in batches if item is not None)
                or global_partial
            ),
            "Evaluation final Skill coverage changed",
        )
    if manifest.partial_policy == TERMINAL_PARTIAL_POLICY:
        committed = [item for item in batches if item is not None]
        require(
            body["training_coverage"] == training_coverage(session, manifest, committed)
            and body["accepted_partial"]
            == (
                any(artifact_body(item)["accepted_partial"] for item in committed) or global_partial
            ),
            "Evaluation training coverage changed",
        )
    snapshot = session.learning.artifact(body["snapshot_step_id"])
    snapshot_body = artifact_body(snapshot)
    require(
        snapshot.kind == "experiment-step"
        and snapshot_body["status"] == "completed"
        and snapshot_body["action"] == "snapshot"
        and snapshot.artifact_id in ready.parents,
        "Evaluation snapshot receipt changed",
    )
    live = _bundle(session)
    require(
        body["knowledge"] == {key: snapshot_body["result"][key] for key in live},
        "Evaluation ready knowledge changed",
    )
    require(body["knowledge"] == live, "Evaluation knowledge changed")
    return body


def _check_shards(manifest: ExperimentManifest, shards: tuple[BoundShard, ...]) -> None:
    require(len(shards) == len(manifest.shards), "Evaluation shard count changed")
    for frozen, bound in zip(manifest.shards, shards, strict=True):
        require(
            frozen.selection == bound.selection
            and frozen.job_sha256 == sha256_text(to_json(bound.spec)),
            "Evaluation shard binding changed",
        )


def freeze_epoch(
    session: WorkflowSession,
    manifest: ExperimentManifest,
    shards: tuple[BoundShard, ...],
    ready: KnowledgeArtifact,
) -> KnowledgeArtifact:
    """Bind one epoch without changing any C2 rollout or experiment identity."""
    source = _manifest(session, manifest)
    _check_shards(manifest, shards)
    ready_body = _ready(session, manifest, ready)
    require(any(item.role == "evaluation" for item in manifest.shards), "No evaluation samples")
    epoch_id = uuid5(manifest.experiment_id, "evaluation-epoch/v1")
    epoch = make_artifact(
        KIND,
        {
            "version": VERSION,
            "epoch_id": str(epoch_id),
            "experiment_id": str(manifest.experiment_id),
            "manifest_id": source.artifact_id,
            "ready_id": ready.artifact_id,
            "runtime_identity": to_data(session.runtime.identity),
            "learning_store_id": str(session.learning.store_id),
            "knowledge": ready_body["knowledge"],
            "configuration_sha256": digest(session.config.manifest()),
            "actor_identity": _actor(session),
            "reading_policy": to_data(session.config.reading),
            "reading_recipe_identity": _reading_recipe(session, manifest),
            "execution_recipe": manifest.execution_recipe,
            "run_adoption_policy": "validate-actual-input-and-reading/v1",
            "run_id_recipe": "experiment-rollout/evaluation/shard/sample/rollout/attempt-0",
            "knowledge_policy": "fixed-components-no-learning-writes/v1",
            "budget_comparison": "not-token-budget-matched",
            **(
                {
                    "training_coverage": ready_body["training_coverage"],
                    "training_accepted_partial": ready_body["accepted_partial"],
                }
                if manifest.partial_policy == TERMINAL_PARTIAL_POLICY
                else {}
            ),
            "evaluation_shards": [
                {
                    "shard_index": index,
                    "job_sha256": item.job_sha256,
                    "selection_sha256": digest(to_data(item.selection)),
                    "recipe": item.recipe,
                    "sample_count": len(item.selection.sample_ids),
                    "rollouts": item.selection.rollouts,
                }
                for index, item in enumerate(manifest.shards)
                if item.role == "evaluation"
            ],
        },
        (source.artifact_id, ready.artifact_id),
    )
    previous = session.learning.binding(epoch_id)
    require(previous is None or previous == epoch, "Evaluation epoch changed")
    session.learning.put(epoch)
    return session.learning.bind(epoch_id, epoch.artifact_id)


def validate_epoch(
    session: WorkflowSession, manifest: ExperimentManifest, epoch: KnowledgeArtifact
) -> None:
    source = _manifest(session, manifest)
    body = artifact_body(epoch)
    require(
        epoch.kind == KIND
        and body["version"] == VERSION
        and session.learning.binding(uuid5(manifest.experiment_id, "evaluation-epoch/v1")) == epoch
        and body["manifest_id"] == source.artifact_id
        and body["runtime_identity"] == to_data(session.runtime.identity)
        and body["learning_store_id"] == str(session.learning.store_id)
        and body["configuration_sha256"] == digest(session.config.manifest())
        and body["actor_identity"] == _actor(session)
        and body["reading_policy"] == to_data(session.config.reading)
        and body["reading_recipe_identity"] == _reading_recipe(session, manifest),
        "Evaluation epoch identity changed",
    )
    ready = session.learning.artifact(body["ready_id"])
    ready_body = _ready(session, manifest, ready)
    require(
        body["knowledge"] == ready_body["knowledge"],
        "Evaluation epoch knowledge changed",
    )
    if manifest.partial_policy == TERMINAL_PARTIAL_POLICY:
        require(
            body["training_coverage"] == ready_body["training_coverage"]
            and body["training_accepted_partial"] == ready_body["accepted_partial"],
            "Evaluation epoch training coverage changed",
        )


def _context(
    context: RunContext,
    epoch: KnowledgeArtifact,
    run_id: UUID,
    shard: BoundShard,
    sample_index: int,
) -> None:
    sample = shard.spec.samples[sample_index]
    actor = artifact_body(epoch)["actor_identity"]
    require(
        context.run_id == run_id
        and context.external_task_id == sample.external_task_id
        and context.input.message_id == uuid5(run_id, "question")
        and context.input.role is Role.USER
        and context.input.text == sample.question
        and to_data(context.config) == actor["run"]
        and context.model_id == actor["model_id"]
        and context.model_version == actor["model_version"]
        and context.prompt_version == actor["prompt_version"],
        "Evaluation runtime task or actor changed",
    )
    require(
        len(context.input.images) == len(sample.images)
        and all(
            actual.sha256 == expected.sha256
            and actual.run_id == run_id
            and actual.action_id is None
            and actual.artifact_id == uuid5(run_id, f"image/{index}")
            for index, (actual, expected) in enumerate(
                zip(context.input.images, sample.images, strict=True)
            )
        ),
        "Evaluation runtime images changed",
    )


def _reading_membership(body: dict[str, Any], knowledge: dict[str, Any]) -> None:
    entries = knowledge["experience_snapshot"]["entries"]
    members = {item["revision_id"] for item in entries}
    retrieved = {item["revision_id"] for item in body["retrieved"]}
    binding = knowledge["skill_binding"]
    require(retrieved <= members, "Evaluation retrieved knowledge is outside epoch")
    require(
        body["snapshot"]["experience_snapshot"]["retrieved_entries"]
        == [item for item in entries if item["revision_id"] in retrieved],
        "Evaluation retrieved publication references changed",
    )
    for item in (*body["selected"], *body["adaptation_inputs"]):
        if item["kind"] == "experience":
            require(item["identity"] in retrieved, "Evaluation selected experience outside epoch")
        elif item["kind"] == "skill":
            require(
                binding is not None and item["identity"] == binding["revision_id"],
                "Evaluation selected skill outside epoch",
            )


def validate_epoch_slot(
    session: WorkflowSession,
    manifest: ExperimentManifest,
    shards: tuple[BoundShard, ...],
    epoch: KnowledgeArtifact,
    shard_index: int,
    sample_index: int,
    rollout_index: int,
) -> dict[str, Any]:
    """Validate partial caches before dispatch and the actor's exact reading after dispatch.

    Missing means no runtime run has been created. Existing incomplete work still
    has to match the epoch; a different reading plan is never silently adopted.
    """
    validate_epoch(session, manifest, epoch)
    _check_shards(manifest, shards)
    run_id = manifest.rollout_id("evaluation", shard_index, sample_index, rollout_index)
    shard = shards[shard_index]
    sample = shard.spec.samples[sample_index]
    request = validate_request(
        {
            "schema_version": "insrc.workflow-request/v1",
            "operation_id": str(run_id),
            "action": "infer",
            "question": sample.question,
            "external_task_id": sample.external_task_id,
            "images": [image.path for image in sample.images],
        }
    )
    workflow = session.learning.binding(uuid5(run_id, "workflow-input/v1"))
    if workflow is not None:
        saved = artifact_body(workflow)
        require(
            workflow.kind == "workflow-input"
            and {key: value for key, value in saved.items() if key != "created_at"}
            == {
                "request": request,
                "configuration": session.config.manifest(),
                "images_sha256": [image.sha256 for image in sample.images],
                "composition": "namespaced/v1",
            },
            "Evaluation workflow input changed",
        )
    reading_operation = uuid5(run_id, "reading")
    reading_input = session.learning.binding(uuid5(reading_operation, "input"))
    plan = session.learning.binding(uuid5(reading_operation, "plan"))
    reading = session.learning.binding(uuid5(reading_operation, "result"))
    if reading_input is not None:
        body = artifact_body(reading_input)
        require(
            reading_input.kind == "reading-input"
            and body["policy"] == to_data(session.config.reading),
            "Evaluation reading policy changed",
        )
        context = from_data(body["context"], RunContext)
        _context(context, epoch, run_id, shard, sample_index)
        embedding = configured_embedding(session.config)
        require(
            body
            == {
                "context": to_data(context),
                "policy": to_data(session.config.reading),
                "embedding_identity": embedding.identity,
                "embedding_dimensions": embedding.dimensions,
                "generator": text_executor_identity(
                    build_reading_gateway(session.config, context, session.runtime),
                    retry_policy=session.config.learning_retry,
                ),
                "scope_id": str(uuid5(run_id, "reading-budget")),
                **(
                    {"rewrite_contract_profile": session.config.rewrite_contract_profile}
                    if session.config.rewrite_contract_profile
                    else {}
                ),
                **(
                    {
                        "embedding_recovery_identity": durable_embedding_identity(
                            embedding,
                            policy=session.config.learning_retry,
                            **reading_embedding_limits(session.config),
                        )
                    }
                    if session.config.learning_retry
                    else {}
                ),
            },
            "Evaluation reading generator or embedding changed",
        )
    if plan is not None:
        require(
            reading_input is not None and reading_input.artifact_id in plan.parents,
            "Evaluation reading plan source changed",
        )
        body = artifact_body(plan)
        require(
            plan.kind == "reading-plan"
            and {key: body[key] for key in ("experience_snapshot", "skill_binding")}
            == artifact_body(epoch)["knowledge"],
            "Evaluation reading plan knowledge changed",
        )
    if reading is not None:
        if plan is None or reading_input is None:
            raise ContractError("Missing evaluation reading provenance")
        context = from_data(artifact_body(reading_input)["context"], RunContext)
        checked = validate_reading(context, reading)
        snapshot = checked.body["snapshot"]
        knowledge = artifact_body(epoch)["knowledge"]
        require(
            snapshot["plan_artifact_id"] == plan.artifact_id
            and plan.artifact_id in reading.parents
            and snapshot["skill_binding"] == knowledge["skill_binding"]
            and snapshot["experience_snapshot"]["snapshot_id"]
            == knowledge["experience_snapshot"]["snapshot_id"]
            and snapshot["experience_snapshot"]["store_id"]
            == knowledge["experience_snapshot"]["store_id"]
            and snapshot["experience_snapshot"]["entry_count"]
            == len(knowledge["experience_snapshot"]["entries"])
            and checked.body["policy"] == to_data(session.config.reading),
            "Evaluation reading result changed",
        )
        _reading_membership(checked.body, knowledge)
    evidence: dict[str, Any] = {
        "run_id": str(run_id),
        "run_status": "missing",
        "reading_id": reading.artifact_id if reading else None,
        "reading_generator_identity": artifact_body(reading_input)["generator"]
        if reading_input
        else None,
        "reference_source": f"experiment/{manifest.experiment_id}/shard/{shard_index}/sample/{sample_index}",
        "final_commit_event_id": None,
        "final_answer_sha256": None,
    }
    try:
        state = session.runtime.state(run_id, rebuild=True)
    except StoreError as error:
        if error.code == "run_not_found":
            return evidence
        raise
    require(
        workflow is not None and reading is not None and state.reading is not None,
        "Evaluation runtime has no bound reading",
    )
    _context(state.context, epoch, run_id, shard, sample_index)
    if state.reading is None:
        raise ContractError("Missing actual evaluation reading")
    require(
        load_reading(session.runtime, state.context, state.reading).artifact == reading,
        "Actual evaluation reading changed",
    )
    for image in state.context.input.images:
        with session.runtime.files.open_verified(image):
            pass
    evidence["run_status"] = state.status
    if state.result is not None:
        evidence["final_commit_event_id"] = (
            str(state.result.final_commit_event_id) if state.result.final_commit_event_id else None
        )
        if state.result.final_answer is not None:
            evidence["final_answer_sha256"] = sha256_text(state.result.final_answer.text)
    return evidence
