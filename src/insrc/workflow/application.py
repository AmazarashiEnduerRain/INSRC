"""Recoverable command composition; explicit operation identity binds all configuration."""

import asyncio
from contextlib import ExitStack
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any
from uuid import UUID, uuid5

import httpx

from insrc.adapters.application import adapter_limits, build_adapters
from insrc.adapters.config import AdapterConfig, check_credentials
from insrc.adapters.http import credential
from insrc.adapters.images import MAX_IMAGE_BYTES, MAX_INPUT_TOTAL_BYTES, decode, ingest_bytes
from insrc.adapters.interaction import RESILIENT_TIR_PROFILES
from insrc.adapters.openai_compatible import ModelConfig, OpenAICompatibleModel
from insrc.adapters.registry import SUM, SumBackend, ToolRegistry
from insrc.domain.codec import ContractError, require, to_data
from insrc.domain.contracts import Message, Role, RunConfig, RunContext
from insrc.domain.hashing import sha256_bytes
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreError
from insrc.durable.store import RuntimeStore
from insrc.evaluation.judge import JudgeConfig, build_judge
from insrc.knowledge.contracts import digest
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.accumulation import SampleFeedback, accumulate
from insrc.learning.contracts import artifact_body, make_artifact
from insrc.learning.embedding_retry import DurableEmbedding, authorize_embedding_retry
from insrc.learning.embeddings import EmbeddingGateway, HashEmbedding, OpenAICompatibleEmbedding
from insrc.learning.feedback_prompts import DIRECT_FEEDBACK_PROFILES, FEEDBACK_PROFILES
from insrc.learning.generation import (
    MAINTENANCE_PROMPTS,
    OpenAITextGateway,
    TextExecutor,
    TextGateway,
)
from insrc.learning.global_skill import SKILL_BUILD_PROFILE, produce_global_skill
from insrc.learning.maintenance import MaintenanceTrigger, maintain
from insrc.learning.multimodal import (
    InputImageResolver,
    LargeImagePolicy,
    OpenAIMultimodalGateway,
    OpenAIReadingGateway,
    RuntimeImageResolver,
)
from insrc.learning.production import SkillSample, publish_production
from insrc.learning.reading import (
    ReadingPolicyV2,
    ReadingPolicyV3,
    ReadingPolicyV4,
    prepare_reading,
)
from insrc.learning.reading_protocol import (
    READING_IMAGE_RECIPE,
    READING_IMAGE_RECIPE_V3,
    READING_PROMPT_VERSION_V4,
)
from insrc.learning.recovery import learning_recovery_tasks
from insrc.learning.runtime import freeze_trajectory, knowledge_usage, start_with_reading
from insrc.learning.store import LearningStore
from insrc.learning.training_feedback import collect_training_feedback
from insrc.workflow.config import (
    WorkflowConfig,
    contract_options,
    load_request,
    load_workflow_config,
    validate_request,
)
from insrc.workflow.fixtures import QUESTION, FixtureActor, WorkflowFixtureGateway
from insrc.workflow.observations import ObservedActor, ObservedJudge, ObservedText


class WorkflowResumeError(ContractError):
    """Actionable resume failures without exposing configuration or user payloads."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def _resume_guard(resume: bool, unchanged: bool = True) -> None:
    if not resume:
        raise WorkflowResumeError(
            "workflow_resume_required", "Existing workflow operation requires explicit resume"
        )
    if not unchanged:
        raise WorkflowResumeError("workflow_resume_mismatch", "Workflow resume inputs changed")


def _images(request: dict[str, Any], path: Path) -> tuple[bytes, ...]:
    result = []
    total = 0
    for name in request.get("images", []):
        with (path.parent / name).open("rb") as stream:
            data = stream.read(MAX_IMAGE_BYTES + 1)
        total += len(data)
        require(total <= MAX_INPUT_TOTAL_BYTES, "Input image aggregate byte limit")
        image, _, _ = decode(data)
        image.close()
        result.append(data)
    return tuple(result)


def _gateway(
    config: WorkflowConfig, runtime: RuntimeStore, runs: tuple[UUID, ...], *, caption: bool = False
) -> TextGateway:
    if config.profile == "fixture":
        return WorkflowFixtureGateway(
            feedback_profile=config.feedback_profile
            if not caption and config.feedback_profile in DIRECT_FEEDBACK_PROFILES
            else None,
            knowledge_output_profile=config.knowledge_output_profile if not caption else None,
            maintenance_prompt_profile=config.maintenance_prompt_profile if not caption else None,
            maintenance_gate=config.gate
            if config.maintenance_prompt_profile and not caption
            else None,
        )
    model = config.caption if caption else config.generation
    timeout = config.caption_timeout_seconds if caption else config.generation_timeout_seconds
    json_operations = ("critique", *MAINTENANCE_PROMPTS) if config.structured_json else ()
    require(model is not None, "Missing generation configuration")
    if model is None:
        raise StoreError("missing_generation_config")
    if runs:
        return OpenAIMultimodalGateway(
            model,
            RuntimeImageResolver({x: runtime for x in runs}),
            policy=(
                LargeImagePolicy()
                if config.actor and config.actor.interaction_profile in RESILIENT_TIR_PROFILES
                else None
            ),
            step_output_tokens=config.step_output_tokens,
            timeout_seconds=timeout,
            json_operations=json_operations,
            feedback_profile=config.feedback_profile if not caption else None,
            knowledge_output_profile=config.knowledge_output_profile if not caption else None,
            maintenance_prompt_profile=config.maintenance_prompt_profile if not caption else None,
            maintenance_gate=config.gate
            if config.maintenance_prompt_profile and not caption
            else None,
            attempt_telemetry=config.learning_retry is not None,
        )
    return OpenAITextGateway(
        model,
        step_output_tokens=config.step_output_tokens,
        timeout_seconds=timeout,
        json_operations=json_operations,
        feedback_profile=config.feedback_profile if not caption else None,
        knowledge_output_profile=config.knowledge_output_profile if not caption else None,
        maintenance_prompt_profile=config.maintenance_prompt_profile if not caption else None,
        maintenance_gate=config.gate if config.maintenance_prompt_profile and not caption else None,
        attempt_telemetry=config.learning_retry is not None,
    )


def _assessment_may_send(learning: LearningStore, operation_id: UUID) -> bool:
    """Credential preflight is needed only for judge requests with no send ledger.

    The collector still revalidates the frozen input and result. This check does
    not authorize a resend or substitute for its per-run durability checks.
    """
    if learning.binding(uuid5(operation_id, "result")) is not None:
        return False
    source = learning.binding(uuid5(operation_id, "input"))
    if source is None:
        return True
    return any(
        item["request"] is not None
        and learning.binding(uuid5(operation_id, "feedback/" + item["run_id"])) is None
        and learning.binding(uuid5(operation_id, "pending/" + item["run_id"])) is None
        for item in artifact_body(source)["records"]
    )


def configured_actor(config: WorkflowConfig) -> AdapterConfig:
    """The same actor contract for execution and frozen evaluation identities."""
    return config.actor or AdapterConfig(
        ModelConfig(
            base_url="http://127.0.0.1:1/v1",
            model="workflow-fixture-actor",
            api_key_env=None,
            allow_loopback_http=True,
        ),
        RunConfig(allowed_tools=("sum",), model_timeout_seconds=10),
    )


def build_reading_gateway(
    config: WorkflowConfig, context: RunContext, runtime: RuntimeStore
) -> TextGateway:
    """Share actual pixel/prompt composition with evaluation input verification."""
    if isinstance(config.reading, ReadingPolicyV2) and config.generation is not None:
        return OpenAIReadingGateway(
            config.generation,
            InputImageResolver(context, runtime),
            image_recipe=READING_IMAGE_RECIPE_V3
            if isinstance(config.reading, ReadingPolicyV3)
            else READING_IMAGE_RECIPE,
            prompt_version=READING_PROMPT_VERSION_V4
            if isinstance(config.reading, ReadingPolicyV4)
            else None,
            timeout_seconds=config.generation_timeout_seconds,
            step_output_tokens=config.step_output_tokens,
            structured_json=config.structured_json,
            attempt_telemetry=config.learning_retry is not None,
        )
    return _gateway(config, runtime, ())


def configured_embedding(config: WorkflowConfig) -> EmbeddingGateway:
    """Construct the same single-request provider for execution and epoch checks."""
    return (
        OpenAICompatibleEmbedding(config.embedding, audit_version=2 if config.learning_retry else 1)
        if config.embedding
        else HashEmbedding()
    )


def reading_embedding_limits(config: WorkflowConfig) -> dict[str, Any]:
    return {
        "max_calls": config.embedding.max_calls if config.embedding else 128,
        "max_input_bytes": config.embedding.max_total_input_bytes
        if config.embedding
        else 32 * 1024 * 1024,
        "timeout_seconds": config.embedding.timeout_seconds if config.embedding else 60.0,
    }


def _preflight(
    config: WorkflowConfig, request: dict[str, Any], *, training_judge_may_send: bool = True
) -> None:
    if config.profile == "fixture":
        if request["action"] == "infer":
            require(
                request["question"] == QUESTION and not request["images"],
                "Fixture profile accepts only its fixed text arithmetic question",
            )
        return
    # Check only roles the action can invoke; snapshot/publication work offline.
    if request["action"] == "infer":
        require(config.actor is not None, "Missing actor")
        if config.actor:
            check_credentials(config.actor)
    if request["action"] in {"infer", "maintain"}:
        if config.embedding:
            credential(config.embedding.api_key_env)
    if (
        request["action"] in {"infer", "accumulate", "maintain", "build-global-skill"}
        and config.generation
    ):
        credential(config.generation.api_key_env)
    if request["action"] == "accumulate" and config.caption:
        credential(config.caption.api_key_env)
    if request["action"] == "assess-training":
        require(config.training_judge is not None, "Explicit training judge configuration required")
        if training_judge_may_send and config.training_judge and config.training_judge.model:
            credential(config.training_judge.model.api_key_env)


def _prepare_workflow(
    config: WorkflowConfig,
    request: dict[str, Any],
    image_root: Path,
    *,
    resume: bool,
    recover: bool,
) -> tuple[dict[str, Any], tuple[bytes, ...]]:
    action = request["action"]
    if action == "build-global-skill":
        require(
            config.experiment_skill_build_profile == SKILL_BUILD_PROFILE,
            "Global Skill profile required",
        )
    if action == "assess-training":
        require(
            config.profile == "fixture" or config.training_judge is not None,
            "Explicit training judge configuration required",
        )
    if action == "accumulate" and request.get("rollout_feedback_ids"):
        require(
            config.feedback_profile in FEEDBACK_PROFILES,
            "Rollout feedback requires its prompt profile",
        )
    require(not recover or resume and action == "infer", "Recovery requires inference resume")
    image_data = _images(request, image_root / "request.json")
    if config.profile == "fixture" and action == "infer":
        require(request["question"] == QUESTION and not image_data, "Fixture question mismatch")
    identity = {
        "request": request,
        "configuration": config.manifest(),
        "images_sha256": [sha256_bytes(x) for x in image_data],
    }
    return identity, image_data


class WorkflowSession:
    """One store owner for a bounded group of workflow operations on one event loop.

    Inference may run concurrently. Knowledge mutation and snapshot actions require
    an idle session. Admission never creates an unbounded queue; callers may use
    BoundedPool to queue work. Leaving the context cancels and drains active work before close.
    """

    def __init__(
        self,
        root: Path,
        config: WorkflowConfig,
        *,
        max_concurrency: int = 1,
        namespaced: bool = False,
        read_only_knowledge: bool = False,
    ) -> None:
        require(
            type(max_concurrency) is int and 1 <= max_concurrency <= 8,
            "Workflow session concurrency limit",
        )
        require(type(namespaced) is bool, "Workflow tool namespace policy")
        require(type(read_only_knowledge) is bool, "Workflow knowledge write policy")
        self.root, self.config = root, config
        self.max_concurrency = max_concurrency
        self.namespaced = namespaced
        self.read_only_knowledge = read_only_knowledge
        self.knowledge: KnowledgeStore
        self.learning: LearningStore
        self.runtime: RuntimeStore
        self._state = "new"
        self._stack = ExitStack()
        self._loop: asyncio.AbstractEventLoop
        self._active: dict[UUID, asyncio.Task[Any]] = {}
        self._exclusive = False

    async def __aenter__(self) -> "WorkflowSession":
        require(self._state == "new", "Workflow session cannot be reopened")
        self._loop = asyncio.get_running_loop()
        try:
            self.knowledge = self._stack.enter_context(KnowledgeStore(self.root / "knowledge"))
            self.learning = self._stack.enter_context(
                LearningStore(
                    self.root / "learning",
                    self.knowledge.store_id,
                    limits=self.config.learning_store_limits,
                )
            )
            self.runtime = self._stack.enter_context(
                RuntimeStore(
                    self.root / "runtime", adapter_limits(self.root / "runtime"), max_active_runs=8
                )
            )
        except BaseException:
            self._stack.close()
            self._state = "closed"
            raise
        self._state = "open"
        return self

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._check()
        self._state = "closing"
        tasks = tuple(self._active.values())
        for task in tasks:
            task.cancel()
        cancelled = False
        try:
            if tasks:
                completion = asyncio.gather(*tasks, return_exceptions=True)
                while not completion.done():
                    try:
                        await asyncio.shield(completion)
                    except asyncio.CancelledError:
                        cancelled = True
                completion.result()
        finally:
            self._stack.close()
            self._state = "closed"
        if cancelled:
            raise asyncio.CancelledError

    def _check(self) -> None:
        require(self._state == "open", "Workflow session is not open")
        require(asyncio.get_running_loop() is self._loop, "Workflow session event loop changed")

    async def run(
        self, request_path: Path, *, resume: bool = False, recover: bool = False
    ) -> dict[str, Any]:
        return await self.run_request(
            load_request(request_path),
            image_root=request_path.parent,
            resume=resume,
            recover=recover,
        )

    async def run_request(
        self,
        request: dict[str, Any],
        *,
        image_root: Path,
        resume: bool = False,
        recover: bool = False,
        expected_image_sha256: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        self._check()
        request = validate_request(request)
        require(
            not self.read_only_knowledge or request["action"] in {"infer", "snapshot"},
            "Evaluation session forbids knowledge writes and training feedback",
        )
        identity, images = _prepare_workflow(
            self.config, request, image_root, resume=resume, recover=recover
        )
        if expected_image_sha256 is not None:
            require(
                type(expected_image_sha256) is tuple
                and tuple(sha256_bytes(image) for image in images) == expected_image_sha256,
                "Workflow image content changed after preparation",
            )
        if self.namespaced:
            identity["composition"] = "namespaced/v1"
        return await self._execute(request, identity, images, resume=resume, recover=recover)

    async def _execute(
        self,
        request: dict[str, Any],
        identity: dict[str, Any],
        images: tuple[bytes, ...],
        *,
        resume: bool,
        recover: bool,
    ) -> dict[str, Any]:
        self._check()
        op = UUID(request["operation_id"])
        task = asyncio.current_task()
        require(task is not None, "Workflow task required")
        if task is None:
            raise StoreError("workflow_task_required")
        if op in self._active or task in self._active.values():
            raise StoreError("workflow_session_operation_active")
        exclusive = request["action"] != "infer"
        if (
            len(self._active) >= self.max_concurrency
            or self._exclusive
            or exclusive
            and self._active
        ):
            raise StoreError("workflow_session_busy")
        self._active[op] = task
        self._exclusive = exclusive
        try:
            return await _execute_workflow(
                self.config,
                request,
                identity,
                images,
                self.knowledge,
                self.learning,
                self.runtime,
                resume=resume,
                recover=recover,
                namespaced=self.namespaced,
            )
        finally:
            self._active.pop(op)
            if exclusive:
                self._exclusive = False


async def run_workflow(
    root: Path,
    config_path: Path,
    request_path: Path,
    *,
    dry_run: bool = False,
    resume: bool = False,
    recover: bool = False,
) -> dict[str, Any]:
    """Run one explicit action through the same assembly as a persistent session.

    Dry run validates files/config without opening stores. Existing operation IDs
    retain their prior identity and require explicit resume with identical inputs.
    """
    config, request = load_workflow_config(config_path), load_request(request_path)
    identity, images = _prepare_workflow(
        config, request, request_path.parent, resume=resume, recover=recover
    )
    if dry_run:
        return {
            "status": "dry_run",
            "action": request["action"],
            "operation_id": str(UUID(request["operation_id"])),
            "input_sha256": digest(identity),
            "profile": config.profile,
            "configuration": config.manifest(),
            "credentials_checked": False,
            "store_state_checked": False,
            "external_calls": 0,
        }
    async with WorkflowSession(root, config) as session:
        return await session._execute(request, identity, images, resume=resume, recover=recover)


async def _execute_workflow(
    config: WorkflowConfig,
    request: dict[str, Any],
    identity: dict[str, Any],
    image_data: tuple[bytes, ...],
    knowledge: KnowledgeStore,
    learning: LearningStore,
    runtime: RuntimeStore,
    *,
    resume: bool,
    recover: bool,
    namespaced: bool,
) -> dict[str, Any]:
    op = UUID(request["operation_id"])
    action = request["action"]
    manifest_key, result_key = uuid5(op, "workflow-input/v1"), uuid5(op, "workflow-result/v1")
    saved = learning.binding(manifest_key)
    if saved is not None:
        _resume_guard(resume)
        body = artifact_body(saved)
        _resume_guard(
            resume, {k: value for k, value in body.items() if k != "created_at"} == identity
        )
        completed = learning.binding(result_key)
        if completed is not None:
            return {
                **artifact_body(completed),
                "resumed": True,
                "calls_this_process": {
                    "actor": 0,
                    "generation": 0,
                    "caption": 0,
                    "embedding": 0,
                    **({"judge": 0} if action == "assess-training" else {}),
                },
                "external_calls": 0,
                "attempts_this_process": {
                    "actor": [],
                    "generation": [],
                    "caption": [],
                    "embedding": [],
                    **({"judge": []} if action == "assess-training" else {}),
                },
            }
    _preflight(
        config,
        request,
        training_judge_may_send=(
            _assessment_may_send(learning, uuid5(op, "training-assessment"))
            if action == "assess-training"
            else True
        ),
    )
    if saved is None:
        require(not resume, "Cannot resume an unknown workflow operation")
        manifest = make_artifact(
            "workflow-input", {**identity, "created_at": datetime.now(UTC).isoformat()}
        )
        learning.put(manifest)
        learning.bind(manifest_key, manifest.artifact_id)
    else:
        _resume_guard(resume)
        body = artifact_body(saved)
        _resume_guard(
            resume, {k: value for k, value in body.items() if k != "created_at"} == identity
        )
        manifest = saved
    now = datetime.fromisoformat(artifact_body(manifest)["created_at"])
    embedding = configured_embedding(config)
    run_ids = tuple(UUID(x) for x in request.get("run_ids", []))
    gateway = ObservedText(_gateway(config, runtime, run_ids))
    caption_gateway = ObservedText(_gateway(config, runtime, run_ids, caption=True))
    actor_fixture = FixtureActor()
    observed_actor: ObservedActor | None = None
    observed_judge: ObservedJudge | None = None
    status = "completed"
    result: dict[str, Any]
    if action == "infer":
        actor_config = configured_actor(config)
        model_config, run_config = actor_config.model, actor_config.run
        if config.actor is None:
            registry = ToolRegistry(runtime, ((SUM, SumBackend()),), namespaced=namespaced)
            model = OpenAICompatibleModel(
                runtime,
                registry,
                model_config,
                transport=httpx.MockTransport(actor_fixture.reply),
            )
        else:
            model, registry = build_adapters(runtime, actor_config, namespaced=namespaced)
        refs = tuple(
            ingest_bytes(
                runtime.files,
                image,
                run_id=op,
                action_id=None,
                artifact_id=uuid5(op, f"image/{index}"),
            )
            for index, image in enumerate(image_data)
        )
        context = RunContext(
            run_id=op,
            external_task_id=request["external_task_id"],
            input=Message(
                message_id=uuid5(op, "question"),
                role=Role.USER,
                text=request["question"],
                images=refs,
            ),
            config=run_config,
            model_id=model_config.model,
            model_version=model.version,
            prompt_version=model.prompt_version,
        )
        gateway = ObservedText(build_reading_gateway(config, context, runtime))
        reading_embedding: EmbeddingGateway = embedding
        if config.learning_retry is not None:
            reading_embedding = DurableEmbedding(
                learning,
                uuid5(op, "reading-embedding"),
                embedding,
                policy=config.learning_retry,
                **reading_embedding_limits(config),
            )
        try:
            reading = await prepare_reading(
                context,
                knowledge,
                learning,
                reading_embedding,
                operation_id=uuid5(op, "reading"),
                policy=config.reading,
                rewrite_contract_profile=config.rewrite_contract_profile,
                executor=TextExecutor(
                    learning,
                    gateway,
                    uuid5(op, "reading-budget"),
                    budget=config.generation_budget,
                    retry_policy=config.learning_retry,
                ),
            )
        except StoreError as error:
            if error.code not in {"learning_retry_pending", "learning_embedding_deferred"}:
                raise
            status = "deferred"
            result = {"run_id": str(op), "stage": "reading", "error_code": error.code}
        else:
            start_with_reading(context, runtime, reading)
            observed_actor = ObservedActor(model)
            runner = DurableRollout(context, runtime, observed_actor, registry)
            try:
                state = await runner.run(recover=recover)
            finally:
                drained = await runner.drain()
            require(drained, "Runtime cleanup did not finish within its bounded drain")
            status = state.status
            result = {
                "run_id": str(op),
                "status": status,
                "result": to_data(state.result) if state.result else None,
                "answer": state.result.final_answer.text
                if state.result and state.result.final_answer
                else None,
                "reading_id": reading.artifact_id,
                "reading": artifact_body(reading),
                "knowledge_usage": knowledge_usage(runtime, op),
                "event_count": state.seq,
                "model_calls": [
                    to_data(item.model_outcome) for item in state.actions if item.model_outcome
                ],
            }
    elif action == "assess-training":
        observed_judge = ObservedJudge(
            build_judge(config.training_judge or JudgeConfig(kind="exact"))
        )
        artifact = await collect_training_feedback(
            learning,
            runtime,
            uuid5(op, "training-assessment"),
            run_ids,
            references=tuple(
                contract_options(SampleFeedback, item) for item in request["references"]
            ),
            judge=observed_judge,
            partition=request["partition"],
        )
        body = artifact_body(artifact)
        status, result = body["status"], {"artifact_id": artifact.artifact_id, "body": body}
    elif action == "accumulate":
        groups: dict[str, list[str]] = {}
        # Validate every run before writing any trajectory; actual evidence comes only from runtime.
        trajectories = [freeze_trajectory(runtime, run) for run in run_ids]
        for run, trajectory in zip(run_ids, trajectories, strict=True):
            task = runtime.state(run).context.external_task_id
            groups.setdefault(task, []).append(trajectory.artifact_id)
        samples = tuple(
            SkillSample(external_task_id=k, trajectory_ids=tuple(v)) for k, v in groups.items()
        )
        feedback = tuple(contract_options(SampleFeedback, x) for x in request["feedback"])
        require(
            {x.external_task_id for x in feedback} <= set(groups),
            "Foreign accumulation feedback",
        )
        for trajectory in trajectories:
            learning.put(trajectory)
        accumulation_policy = config.accumulation
        if "final_batch" in request and config.experiment_skill_build_profile is None:
            accumulation_policy = replace(
                accumulation_policy,
                skill_policy=replace(
                    accumulation_policy.skill_policy, final_batch=request["final_batch"]
                ),
            )
        artifact = await accumulate(
            knowledge,
            learning,
            uuid5(op, "accumulation"),
            samples,
            gateway=gateway,
            caption_gateway=caption_gateway,
            runtimes={run: runtime for run in run_ids},
            created_at=now,
            feedback=feedback,
            rollout_feedback_ids=tuple(request.get("rollout_feedback_ids", [])),
            output_profile=config.knowledge_output_profile,
            policy=accumulation_policy,
            retry_policy=config.learning_retry,
            caption_observer_timeout_seconds=config.caption_observer_timeout_seconds,
            critique_reference_profile=config.critique_reference_profile,
            skill_build_profile=config.experiment_skill_build_profile,
            caption_cache_profile=config.caption_cache_profile,
        )
        body = artifact_body(artifact)
        status, result = body["status"], {"artifact_id": artifact.artifact_id, "body": body}
    elif action == "build-global-skill":
        artifact = await produce_global_skill(
            learning,
            TextExecutor(
                learning,
                gateway,
                uuid5(op, "global-skill-budget"),
                budget=config.accumulation.skill_budget,
                retry_policy=config.learning_retry,
            ),
            uuid5(op, "global-skill"),
            source_manifest_id=request["source_manifest_id"],
            created_at=now,
            policy=config.accumulation.skill_policy,
            output_profile=config.knowledge_output_profile,
        )
        body = artifact_body(artifact)
        status = (
            "completed"
            if body["status"] in {"candidate", "unchanged"}
            else "deferred"
            if body["status"] == "deferred"
            else "partial"
        )
        result = {"artifact_id": artifact.artifact_id, "body": body}
    elif action == "maintain":
        artifact = await maintain(
            knowledge,
            learning,
            uuid5(op, "maintenance"),
            executor=TextExecutor(
                learning,
                gateway,
                uuid5(op, "maintenance-budget"),
                budget=config.generation_budget,
                retry_policy=config.learning_retry,
            ),
            embedding=embedding,
            candidate_ids=tuple(UUID(x) for x in request["candidate_ids"]),
            created_at=now,
            policy=config.maintenance,
            gate=config.gate,
            prompt_profile=config.maintenance_prompt_profile,
            trigger=MaintenanceTrigger(
                kind=request["trigger"], periodic_due=request["periodic_due"]
            ),
        )
        body = artifact_body(artifact)
        status, result = body["status"], {"artifact_id": artifact.artifact_id, "body": body}
    elif action == "authorize-learning-retry":
        from insrc.learning.generation_retry import authorize_generation_retry

        require(config.learning_retry is not None, "Learning retry policy is not configured")
        if request["kind"] == "generation":
            decision = authorize_generation_retry(
                learning,
                UUID(request["logical_operation_id"]),
                parent_attempt_id=UUID(request["parent_attempt_id"]),
                reason=request["reason"],
            )
        else:
            parent = learning.artifact(request["parent_attempt_id"])
            require(
                parent.kind == "durable-embedding-attempt"
                and artifact_body(parent)["logical_id"] == request["logical_operation_id"],
                "Foreign embedding retry parent",
            )
            decision = authorize_embedding_retry(
                learning,
                request["parent_attempt_id"],
                reason=request["reason"],
                logical_operation_id=UUID(request["logical_operation_id"]),
            )
        result = {"artifact_id": decision.artifact_id, "body": artifact_body(decision)}
    elif action == "publish-skill":
        receipt = publish_production(
            learning,
            learning.artifact(request["result_id"]),
            operation_id=uuid5(op, "publication"),
            created_at=now,
            decision_ref=request["decision_ref"],
            reason=request["reason"],
        )
        result = {"receipt": to_data(receipt)}
    else:
        # This immutable consumer artifact freezes both components explicitly, without
        # pretending the independent stores supply one cross-store transaction.
        snapshot_key = uuid5(op, "snapshot")
        snapshot = learning.binding(snapshot_key)
        if snapshot is None:
            binding = learning.binding()
            snapshot = make_artifact(
                "workflow-snapshot",
                {
                    "experience_snapshot": to_data(knowledge.capture()),
                    "skill_binding": to_data(binding) if binding else None,
                    "capture_semantics": "explicit-components-not-cross-store-atomic",
                },
            )
            learning.put(snapshot)
            learning.bind(snapshot_key, snapshot.artifact_id)
        result = {**artifact_body(snapshot), "artifact_id": snapshot.artifact_id}
    output = {
        "status": status,
        "action": action,
        "operation_id": str(op),
        "result": result,
        "profile": config.profile,
        "input_sha256": digest(identity),
        "semantic_quality_verified": False,
        **(
            {"learning_recovery": learning_recovery_tasks(learning)}
            if config.learning_retry and status != "completed"
            else {}
        ),
        "knowledge_statistics": knowledge.statistics(),
        "learning_statistics": learning.statistics(),
    }
    # Assessments are terminal observations even when a judge is unknown. Replaying
    # one must remain offline; reassessment needs a new explicit operation identity.
    # Other partial/deferred operations retain resumable sub-port ledgers.
    if status == "completed" or action == "assess-training":
        artifact = make_artifact("workflow-result", output, (manifest.artifact_id,))
        learning.put(artifact)
        learning.bind(result_key, artifact.artifact_id)
    embedding_audit = (
        embedding.snapshot()
        if isinstance(embedding, (HashEmbedding, OpenAICompatibleEmbedding))
        else {}
    )
    calls = {
        "actor": len(observed_actor.attempts) if observed_actor else 0,
        "generation": len(gateway.attempts),
        "caption": len(caption_gateway.attempts),
        "embedding": embedding_audit.get("calls", 0),
        **({"judge": len(observed_judge.attempts)} if observed_judge else {}),
    }
    return {
        **output,
        "resumed": saved is not None,
        "calls_this_process": calls,
        "external_calls": 0 if config.profile == "fixture" else None,
        "attempts_this_process": {
            "actor": observed_actor.attempts if observed_actor else [],
            "generation": gateway.attempts,
            "caption": caption_gateway.attempts,
            "embedding": embedding_audit.get("attempts", []),
            **({"judge": observed_judge.attempts} if observed_judge else {}),
        },
    }
