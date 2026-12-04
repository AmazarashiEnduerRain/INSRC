"""Ordered knowledge experiments using the same durable workflow as the CLI."""

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast
from uuid import UUID, uuid5

from insrc.domain.codec import ContractError, json_bytes, require, to_data
from insrc.durable.storage_support import StoreError, safe_path, safe_root
from insrc.evaluation.application import read_judges
from insrc.evaluation.pool import BoundedPool, PoolConfig
from insrc.experiments.manifest import (
    NAMESPACE,
    TERMINAL_PARTIAL_POLICY,
    BoundShard,
    ExperimentManifest,
    build_manifest,
)
from insrc.experiments.selection import eligible_feedback, freeze_selection, training_coverage
from insrc.experiments.usage import experiment_usage
from insrc.experiments.usage_audit import persist_usage_audit
from insrc.files import write_once
from insrc.knowledge.contracts import digest
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.feedback_prompts import FEEDBACK_PROFILES
from insrc.learning.global_skill import (
    freeze_global_skill_sources,
    validate_global_skill_completion,
)
from insrc.workflow.application import WorkflowSession
from insrc.workflow.config import load_workflow_config, validate_request

ROOT_KEY = uuid5(NAMESPACE, "experiment-store/v1")
VERSION = "knowledge-experiment/v1"


def _request(operation: UUID, action: str, **fields: Any) -> dict[str, Any]:
    return validate_request(
        {
            "schema_version": "insrc.workflow-request/v1",
            "operation_id": str(operation),
            "action": action,
            **fields,
        }
    )


def _resample_arguments(
    manifest: ExperimentManifest, index: int | None, attempt: int | None, reason: str | None
) -> tuple[int, int, str]:
    require(type(index) is int and 0 <= index < len(manifest.batches()), "Batch index")
    require(
        type(attempt) is int and 0 <= attempt < manifest.max_batch_attempts - 1,
        "Resample attempt limit",
    )
    require(
        type(reason) is str and 0 < len(reason.strip()) <= 1024,
        "Explicit resample reason required",
    )
    return cast(int, index), cast(int, attempt), cast(str, reason)


def _export_directory(path: Path) -> Path:
    destination = path.absolute()
    safe_root(destination)
    require(
        all(not item.exists() or item.is_dir() for item in (destination, *destination.parents)),
        "Experiment export requires a directory path",
    )
    return destination


class ExperimentRunner:
    """One owner; immutable decisions and explicit acceptance, never nonce retries."""

    def __init__(
        self,
        session: WorkflowSession,
        manifest: ExperimentManifest,
        shards: tuple[BoundShard, ...],
        *,
        resume: bool,
        recover: bool,
    ) -> None:
        self.session, self.manifest, self.shards = session, manifest, shards
        self.learning = session.learning
        self.recover = recover
        self.calls: dict[str, int] = {}
        self.batches = manifest.batches()
        frozen = make_artifact("experiment-manifest", to_data(manifest))
        prior = self.learning.binding(ROOT_KEY)
        if prior is not None:
            require(resume, "Existing experiment requires explicit resume")
            require(prior == frozen, "Experiment manifest changed")
        else:
            orphans = self.learning.artifacts("experiment-manifest")
            require(all(item == frozen for item in orphans), "Unbound experiment manifest changed")
            require(not resume or frozen in orphans, "Cannot resume an unknown experiment")
            # Deliberate preseeded knowledge is allowed, but unrelated workflow histories are not.
            require(not self.learning.artifacts("workflow-input"), "Unrelated workflow history")
            self.learning.put(frozen)
            self.learning.bind(ROOT_KEY, frozen.artifact_id)
        self.frozen = frozen
        initial_key = uuid5(manifest.experiment_id, "initial-knowledge")
        if self.learning.binding(initial_key) is None:
            self._save(
                "experiment-initial-knowledge", self._bundle(), (frozen.artifact_id,), initial_key
            )

    def _bundle(self) -> dict[str, Any]:
        skill = self.learning.binding()
        return {
            "experience_snapshot": to_data(self.session.knowledge.capture()),
            "skill_binding": to_data(skill) if skill else None,
        }

    def _save(
        self,
        kind: str,
        body: dict[str, Any],
        parents: tuple[str, ...] = (),
        key: UUID | None = None,
    ) -> KnowledgeArtifact:
        artifact = self.learning.put(make_artifact(kind, body, tuple(dict.fromkeys(parents))))
        return self.learning.bind(key, artifact.artifact_id) if key else artifact

    def _batch_key(self, index: int) -> UUID:
        return self.manifest.step_id(index, "batch")

    def _attempt(self, index: int) -> KnowledgeArtifact:
        current = self.learning.binding(self.manifest.step_id(index, "attempt"))
        if current is None:
            previous = self.learning.binding(self._batch_key(index - 1)) if index else self.frozen
            if previous is None:
                raise ContractError("Previous batch not committed")
            current = self._save(
                "experiment-batch-attempt",
                {
                    "version": VERSION,
                    "experiment_id": str(self.manifest.experiment_id),
                    "batch_index": index,
                    "attempt": 0,
                    "parent_attempt_id": None,
                    "selection_policy": "initial-ordered-batch/v1",
                    "reason": "Initial manifest selection",
                },
                (self.frozen.artifact_id, previous.artifact_id),
                self.manifest.step_id(index, "attempt"),
            )
        for attempt in range(1, self.manifest.max_batch_attempts):
            following = self.learning.binding(self.manifest.step_id(index, "attempt", attempt))
            if following is None:
                break
            require(
                artifact_body(following)["parent_attempt_id"] == current.artifact_id,
                "Experiment attempt chain changed",
            )
            current = following
        return current

    def _terminal(self, operation: UUID, action: str, status: str) -> bool:
        if status == "completed" or action == "assess-training":
            return True
        if action == "infer":
            try:
                return self.session.runtime.state(operation).status in {"completed", "failed"}
            except StoreError as error:
                if error.code == "run_not_found":
                    return False
                raise
        if action == "build-global-skill":
            return (
                self.learning.binding(uuid5(uuid5(operation, "global-skill"), "result")) is not None
            )
        if action in {"accumulate", "maintain"}:
            name = "accumulation" if action == "accumulate" else "maintenance"
            result_key = "maintenance/result" if action == "maintain" else "result"
            return self.learning.binding(uuid5(uuid5(operation, name), result_key)) is not None
        return False

    async def _step(
        self,
        request: dict[str, Any],
        image_root: Path | None = None,
        expected_images: tuple[str, ...] | None = None,
    ) -> KnowledgeArtifact:
        operation, action = UUID(request["operation_id"]), request["action"]
        key = uuid5(operation, "experiment-terminal/v1")
        cached = self.learning.binding(key)
        if cached is not None:
            require(
                artifact_body(cached)["request_sha256"] == digest(request), "Step request changed"
            )
            return cached
        workflow_input = self.learning.binding(uuid5(operation, "workflow-input/v1"))
        try:
            result = await self.session.run_request(
                request,
                image_root=image_root or self.session.root,
                resume=workflow_input is not None,
                recover=self.recover and workflow_input is not None and action == "infer",
                **(
                    {"expected_image_sha256": expected_images}
                    if expected_images is not None
                    else {}
                ),
            )
        except (ContractError, StoreError, OSError) as error:
            # Keep sanitized failures as observations, not terminal success or retry authority.
            return self._save(
                "experiment-step",
                {
                    "operation_id": str(operation),
                    "action": action,
                    "request_sha256": digest(request),
                    "status": "error",
                    "error_code": error.code
                    if isinstance(error, StoreError)
                    else type(error).__name__,
                    "terminal": False,
                    "result": {},
                },
                (self.frozen.artifact_id,),
            )
        for role, count in result["calls_this_process"].items():
            self.calls[role] = self.calls.get(role, 0) + int(count)
        source = self.learning.binding(uuid5(operation, "workflow-input/v1"))
        completed = self.learning.binding(uuid5(operation, "workflow-result/v1"))
        if source is None:
            raise ContractError("Workflow did not retain its input")
        terminal = self._terminal(operation, action, result["status"])
        return self._save(
            "experiment-step",
            {
                "operation_id": str(operation),
                "action": action,
                "request_sha256": digest(request),
                "workflow_input_id": source.artifact_id,
                "workflow_result_id": completed.artifact_id if completed else None,
                "status": result["status"],
                "terminal": terminal,
                "result": result["result"],
                **(
                    {"learning_recovery": result["learning_recovery"]}
                    if "learning_recovery" in result
                    else {}
                ),
            },
            (
                self.frozen.artifact_id,
                source.artifact_id,
                *((completed.artifact_id,) if completed else ()),
            ),
            key if terminal else None,
        )

    def _acceptable(self, step: KnowledgeArtifact) -> bool:
        body = artifact_body(step)
        return bool(
            body["status"] == "completed"
            or (
                body["status"] == "partial"
                and body["terminal"]
                and self.manifest.partial_policy in {"accept-partial", TERMINAL_PARTIAL_POLICY}
            )
        )

    async def _rollouts(
        self,
        locators: tuple[tuple[int, int], ...],
        attempt: int,
        slot_validator: Callable[[int, int, int], dict[str, Any]] | None = None,
    ) -> tuple[KnowledgeArtifact, ...]:
        # At most 8 samples / 64 rollouts per group, one producer and a bounded queue.
        results: dict[tuple[int, int, int], KnowledgeArtifact] = {}
        tickets = []
        async with BoundedPool(
            PoolConfig(
                workers=self.manifest.workers,
                queue_capacity=self.manifest.queue_capacity,
                foreground_slots=0,
            )
        ) as pool:
            for shard_index, sample_index in locators:
                shard = self.shards[shard_index]
                sample = shard.spec.samples[sample_index]
                for rollout in range(shard.spec.rollouts):
                    locator = (shard_index, sample_index, rollout)
                    operation = self.manifest.rollout_id(shard.selection.purpose, *locator, attempt)
                    request = _request(
                        operation,
                        "infer",
                        question=sample.question,
                        external_task_id=sample.external_task_id,
                        images=[image.path for image in sample.images],
                    )

                    async def work(
                        locator: tuple[int, int, int] = locator,
                        request: dict[str, Any] = request,
                        root: Path = shard.root,
                        hashes: tuple[str, ...] = tuple(image.sha256 for image in sample.images),
                    ) -> None:
                        if slot_validator is not None:
                            slot_validator(*locator)
                        results[locator] = await self._step(request, root, hashes)
                        if slot_validator is not None:
                            slot_validator(*locator)

                    tickets.append(await pool.submit(str(operation), work))
            for ticket in tickets:
                await ticket.wait()
        return tuple(results[key] for key in sorted(results))

    def _coverage(self) -> list[dict[str, Any]]:
        """Execution coverage for the selected attempts; no answer scoring or cost inference."""
        selected: dict[tuple[int, int], int] = {}
        for batch_index, locators in enumerate(self.batches):
            attempt = 0
            for index in range(1, self.manifest.max_batch_attempts):
                if (
                    self.learning.binding(self.manifest.step_id(batch_index, "attempt", index))
                    is None
                ):
                    break
                attempt = index
            selected.update(dict.fromkeys(locators, attempt))
        rows = []
        for shard_index, shard in enumerate(self.shards):
            counts = {"completed": 0, "failed": 0, "unresolved": 0}
            previous = 0
            for sample_index in range(len(shard.spec.samples)):
                attempt = selected.get((shard_index, sample_index), 0)
                for rollout in range(shard.spec.rollouts):
                    for index in range(attempt + 1):
                        operation = self.manifest.rollout_id(
                            shard.selection.purpose, shard_index, sample_index, rollout, index
                        )
                        saved = self.learning.binding(uuid5(operation, "experiment-terminal/v1"))
                        if index < attempt:
                            previous += saved is not None
                        else:
                            status = artifact_body(saved)["status"] if saved else "unresolved"
                            counts[status if status in counts else "unresolved"] += 1
            rows.append(
                {
                    "shard_index": shard_index,
                    "role": shard.selection.purpose,
                    "requested_samples": len(shard.spec.samples),
                    "requested_rollouts": len(shard.spec.samples) * shard.spec.rollouts,
                    "selected_attempt_statuses": counts,
                    "prior_attempt_terminal_rollouts": previous,
                }
            )
        return rows

    def _usage(self) -> dict[str, Any]:
        if self.session.config.experiment_usage_audit_profile is not None:
            return persist_usage_audit(
                self.session.runtime, self.learning, manifest_id=self.frozen.artifact_id
            )
        evidence = self.learning.artifacts_since(self.frozen.artifact_id)
        # Retain every owned attempt/campaign after the manifest, excluding preseed history.
        runs = tuple(
            UUID(artifact_body(item)["request"]["operation_id"])
            for item in evidence
            if item.kind == "workflow-input" and artifact_body(item)["request"]["action"] == "infer"
        )
        return experiment_usage(
            self.session.runtime,
            self.learning,
            run_ids=runs,
            learning_artifact_ids=tuple(item.artifact_id for item in evidence),
            fixture=self.session.config.profile == "fixture",
        )

    def _report(self, phase: str, status: str, **details: Any) -> dict[str, Any]:
        report = self._save(
            "experiment-report",
            {
                "version": VERSION,
                "phase": phase,
                "status": status,
                "experiment_id": str(self.manifest.experiment_id),
                "manifest_id": self.frozen.artifact_id,
                "scoring": "not-performed-C2",
                "shard_coverage": self._coverage(),
                **(
                    {"training_policy": TERMINAL_PARTIAL_POLICY}
                    if self.manifest.partial_policy == TERMINAL_PARTIAL_POLICY
                    else {}
                ),
                **details,
                **(
                    {"usage": self._usage()}
                    if self.session.config.experiment_usage_audit_profile is not None
                    else {}
                ),
            },
            (self.frozen.artifact_id,),
        )
        return {
            **artifact_body(report),
            "report_id": report.artifact_id,
            "calls_this_process": dict(self.calls),
            "external_calls": 0
            if self.session.config.profile == "fixture" or phase == "audit-usage"
            else None,
        }

    def _blocked(
        self, phase: str, stage: str, index: int, attempt: int, steps: list[str], **details: Any
    ) -> dict[str, Any]:
        return self._report(
            phase,
            "blocked",
            blocked_stage=stage,
            batch_index=index,
            attempt=attempt,
            step_ids=steps,
            **details,
            completed_batch_ids=[
                item.artifact_id
                for position in range(len(self.batches))
                if (item := self.learning.binding(self._batch_key(position))) is not None
            ],
        )

    async def train(self) -> dict[str, Any]:
        committed: list[KnowledgeArtifact] = []
        for index, locators in enumerate(self.batches):
            previous = self.learning.binding(self._batch_key(index))
            if previous is not None:
                committed.append(previous)
                continue
            attempt_artifact = self._attempt(index)
            attempt = artifact_body(attempt_artifact)["attempt"]
            rollouts = await self._rollouts(locators, attempt)
            steps = [item.artifact_id for item in rollouts]
            runs = [artifact_body(item)["operation_id"] for item in rollouts]
            selection = None
            eligible_runs = runs
            if self.manifest.partial_policy == TERMINAL_PARTIAL_POLICY:
                if not all(
                    artifact_body(item)["terminal"]
                    and artifact_body(item)["status"] in {"completed", "failed"}
                    for item in rollouts
                ):
                    return self._blocked("train", "rollout", index, attempt, steps)
                selection = freeze_selection(self.session, self.manifest, index, attempt)
                eligible_runs = artifact_body(selection)["eligible_run_ids"]
                if not eligible_runs:
                    return self._blocked(
                        "train",
                        "no-eligible-rollouts",
                        index,
                        attempt,
                        steps,
                        rollout_selection_id=selection.artifact_id,
                    )
            elif not all(artifact_body(item)["status"] == "completed" for item in rollouts):
                return self._blocked("train", "rollout", index, attempt, steps)
            references = [
                {
                    "external_task_id": self.shards[s].spec.samples[n].external_task_id,
                    "role": "training_reference",
                    "text": self.shards[s].spec.samples[n].expected_answer,
                    "source_ref": f"experiment/{self.manifest.experiment_id}/shard/{s}/sample/{n}",
                }
                for s, n in locators
            ]
            assessment = await self._step(
                _request(
                    self.manifest.step_id(index, "assessment", attempt),
                    "assess-training",
                    run_ids=runs,
                    references=references,
                    partition="train",
                )
            )
            steps.append(assessment.artifact_id)
            if not self._acceptable(assessment):
                return self._blocked("train", "assessment", index, attempt, steps)
            partial = artifact_body(assessment)["status"] != "completed" or bool(
                selection and artifact_body(selection)["excluded_run_ids"]
            )
            feedback_ids = (
                eligible_feedback(self.session, selection, assessment)
                if selection is not None
                else artifact_body(assessment)["result"]["body"]["feedback_ids"]
            )
            accumulation = await self._step(
                _request(
                    self.manifest.step_id(index, "accumulation", attempt),
                    "accumulate",
                    run_ids=eligible_runs,
                    rollout_feedback_ids=feedback_ids,
                    final_batch=index == len(self.batches) - 1,
                )
            )
            steps.append(accumulation.artifact_id)
            if not self._acceptable(accumulation):
                return self._blocked("train", "accumulation", index, attempt, steps)
            accumulation_body = artifact_body(accumulation)["result"]["body"]
            skill_id = accumulation_body["skill_result_id"]
            skill_body = artifact_body(self.learning.artifact(skill_id)) if skill_id else None
            skill_partial = bool(
                skill_body and (skill_body["partial"] or skill_body["status"] == "failed")
            )
            if skill_partial and self.manifest.partial_policy == "stop":
                return self._blocked("train", "skill-production", index, attempt, steps)
            partial |= artifact_body(accumulation)["status"] != "completed" or skill_partial
            candidates = list(
                dict.fromkeys(
                    rid
                    for sample in accumulation_body["samples"]
                    for rid in sample["candidate_ids"]
                )
            )
            for offset in range(0, max(1, len(candidates)), 128):
                maintenance = await self._step(
                    _request(
                        self.manifest.step_id(index, f"maintenance-{offset // 128}", attempt),
                        "maintain",
                        candidate_ids=candidates[offset : offset + 128],
                        trigger="batch_end" if offset + 128 >= len(candidates) else "incremental",
                        periodic_due=False,
                    )
                )
                steps.append(maintenance.artifact_id)
                if not self._acceptable(maintenance):
                    return self._blocked("train", "maintenance", index, attempt, steps)
                partial |= artifact_body(maintenance)["status"] != "completed"
            publication_op = self.manifest.step_id(index, "publication", attempt)
            if (
                self.manifest.publication_policy == "no-publish"
                or skill_body is None
                or skill_body["status"] == "unchanged"
            ):
                publication = self._save(
                    "experiment-no-publication",
                    {
                        "policy": self.manifest.publication_policy,
                        "skill_result_id": skill_id,
                        "reason": "manifest-no-publish"
                        if self.manifest.publication_policy == "no-publish"
                        else "skill-disabled"
                        if skill_body is None
                        and not self.session.config.experiment_skill_build_profile
                        else "scheduled-after-all-batches"
                        if skill_body is None
                        else "skill-unchanged",
                    },
                    (self.frozen.artifact_id, accumulation.artifact_id),
                    publication_op,
                )
            else:
                if skill_body["status"] != "candidate":
                    return self._blocked("train", "publication", index, attempt, steps)
                publication = await self._step(
                    _request(
                        publication_op,
                        "publish-skill",
                        result_id=skill_id,
                        decision_ref=f"experiment-manifest/{self.frozen.artifact_id}",
                        reason="Apply the frozen experiment publication policy to this ordered batch.",
                    )
                )
                if not self._acceptable(publication):
                    steps.append(publication.artifact_id)
                    return self._blocked("train", "publication", index, attempt, steps)
            steps.append(publication.artifact_id)
            committed.append(
                self._save(
                    "experiment-batch",
                    {
                        "batch_index": index,
                        "attempt": attempt,
                        "attempt_id": attempt_artifact.artifact_id,
                        "step_ids": steps,
                        "publication_id": publication.artifact_id,
                        "accepted_partial": partial,
                        "final_batch": index == len(self.batches) - 1,
                        **(
                            {"rollout_selection_id": selection.artifact_id}
                            if selection is not None
                            else {}
                        ),
                    },
                    (
                        attempt_artifact.artifact_id,
                        *steps,
                        *((selection.artifact_id,) if selection is not None else ()),
                    ),
                    self._batch_key(index),
                )
            )
        global_completion = None
        if self.session.config.experiment_skill_build_profile:
            try:
                sources = freeze_global_skill_sources(
                    self.learning,
                    experiment_manifest_id=self.frozen.artifact_id,
                    batch_ids=tuple(item.artifact_id for item in committed),
                )
            except ContractError as error:
                return self._blocked(
                    "train",
                    "global-skill-sources",
                    len(self.batches),
                    0,
                    [],
                    source_failure=str(error),
                )
            build_op = uuid5(self.manifest.experiment_id, "global-skill-build")
            build = await self._step(
                _request(build_op, "build-global-skill", source_manifest_id=sources.artifact_id)
            )
            if not self._acceptable(build):
                return self._blocked(
                    "train", "global-skill-build", len(self.batches), 0, [build.artifact_id]
                )
            produced = self.learning.artifact(artifact_body(build)["result"]["artifact_id"])
            production_body = artifact_body(produced)
            global_partial = bool(
                production_body["partial"] or production_body["status"] == "failed"
            )
            if global_partial and self.manifest.partial_policy == "stop":
                return self._blocked(
                    "train", "global-skill-partial", len(self.batches), 0, [build.artifact_id]
                )
            publish_op = uuid5(self.manifest.experiment_id, "global-skill-publication")
            if (
                self.manifest.publication_policy == "no-publish"
                or production_body["status"] == "unchanged"
            ):
                publication = self._save(
                    "experiment-no-publication",
                    {
                        "policy": self.manifest.publication_policy,
                        "skill_result_id": produced.artifact_id,
                        "reason": "manifest-no-publish"
                        if self.manifest.publication_policy == "no-publish"
                        else "skill-unchanged",
                    },
                    (self.frozen.artifact_id, build.artifact_id),
                    publish_op,
                )
            else:
                if production_body["status"] != "candidate":
                    return self._blocked(
                        "train",
                        "global-skill-publication",
                        len(self.batches),
                        0,
                        [build.artifact_id],
                    )
                publication = await self._step(
                    _request(
                        publish_op,
                        "publish-skill",
                        result_id=produced.artifact_id,
                        decision_ref=f"experiment-manifest/{self.frozen.artifact_id}",
                        reason="Publish the single frozen post-training Skill build.",
                    )
                )
                if not self._acceptable(publication):
                    return self._blocked(
                        "train",
                        "global-skill-publication",
                        len(self.batches),
                        0,
                        [build.artifact_id, publication.artifact_id],
                    )
            global_completion = self._save(
                "experiment-global-skill",
                {
                    "source_id": sources.artifact_id,
                    "production_step_id": build.artifact_id,
                    "production_id": produced.artifact_id,
                    "publication_id": publication.artifact_id,
                    "accepted_partial": global_partial,
                },
                (
                    self.frozen.artifact_id,
                    sources.artifact_id,
                    build.artifact_id,
                    publication.artifact_id,
                ),
                uuid5(self.manifest.experiment_id, "global-skill-complete"),
            )
            validate_global_skill_completion(
                self.learning,
                self.frozen.artifact_id,
                tuple(x.artifact_id for x in committed),
                global_completion,
            )
        selected_coverage = (
            {"training_coverage": training_coverage(self.session, self.manifest, committed)}
            if self.manifest.partial_policy == TERMINAL_PARTIAL_POLICY
            else {}
        )
        ready_key = uuid5(self.manifest.experiment_id, "ready")
        ready = self.learning.binding(ready_key)
        if ready is None:
            snapshot = await self._step(
                _request(uuid5(self.manifest.experiment_id, "snapshot"), "snapshot")
            )
            if not self._acceptable(snapshot):
                return self._blocked(
                    "train", "snapshot", len(self.batches), 0, [snapshot.artifact_id]
                )
            ready = self._save(
                "experiment-ready",
                {
                    "batch_ids": [item.artifact_id for item in committed],
                    "accepted_partial": any(
                        artifact_body(item)["accepted_partial"] for item in committed
                    )
                    or bool(
                        global_completion and artifact_body(global_completion)["accepted_partial"]
                    ),
                    **(
                        {"global_skill_id": global_completion.artifact_id}
                        if global_completion
                        else {}
                    ),
                    "snapshot_step_id": snapshot.artifact_id,
                    "knowledge": {
                        key: artifact_body(snapshot)["result"][key] for key in self._bundle()
                    },
                    **selected_coverage,
                },
                (
                    self.frozen.artifact_id,
                    snapshot.artifact_id,
                    *((global_completion.artifact_id,) if global_completion else ()),
                ),
                ready_key,
            )
        if global_completion:
            require(
                artifact_body(ready)["global_skill_id"] == global_completion.artifact_id
                and global_completion.artifact_id in ready.parents
                and artifact_body(ready)["accepted_partial"]
                == (
                    any(artifact_body(item)["accepted_partial"] for item in committed)
                    or artifact_body(global_completion)["accepted_partial"]
                ),
                "Training final Skill dependency changed",
            )
        if selected_coverage:
            require(
                artifact_body(ready)["training_coverage"] == selected_coverage["training_coverage"]
                and artifact_body(ready)["accepted_partial"]
                == (
                    any(artifact_body(item)["accepted_partial"] for item in committed)
                    or bool(
                        global_completion and artifact_body(global_completion)["accepted_partial"]
                    )
                ),
                "Training ready coverage changed",
            )
        return self._report("train", "ready", ready_id=ready.artifact_id, **artifact_body(ready))

    async def evaluate(self) -> dict[str, Any]:
        ready = self.learning.binding(uuid5(self.manifest.experiment_id, "ready"))
        if ready is None:
            return self._blocked("evaluate", "training-not-ready", 0, 0, [])
        require(artifact_body(ready)["knowledge"] == self._bundle(), "Evaluation knowledge changed")
        training_details: dict[str, Any] = {}
        if (
            self.manifest.partial_policy == TERMINAL_PARTIAL_POLICY
            or self.session.config.experiment_skill_build_profile
        ):
            from insrc.experiments.epoch import _ready

            ready_body = _ready(self.session, self.manifest, ready)
            if self.manifest.partial_policy == TERMINAL_PARTIAL_POLICY:
                training_details = {
                    "training_coverage": ready_body["training_coverage"],
                    "training_accepted_partial": ready_body["accepted_partial"],
                }
        groups = []
        for shard_index, shard in enumerate(self.shards):
            if shard.selection.purpose != "evaluation":
                continue
            for offset in range(0, len(shard.spec.samples), 8):
                # Read-only inference under one owner; C3 supplies scoring and epoch protocols.
                require(
                    artifact_body(ready)["knowledge"] == self._bundle(),
                    "Evaluation knowledge changed",
                )
                locators = tuple(
                    (shard_index, n)
                    for n in range(offset, min(offset + 8, len(shard.spec.samples)))
                )
                results = await self._rollouts(locators, 0)
                group = self._save(
                    "experiment-evaluation-group",
                    {
                        "shard_index": shard_index,
                        "sample_offset": offset,
                        "step_ids": [item.artifact_id for item in results],
                        "statuses": [artifact_body(item)["status"] for item in results],
                    },
                    (ready.artifact_id, *(item.artifact_id for item in results)),
                )
                groups.append(group.artifact_id)
                if not all(artifact_body(item)["terminal"] for item in results):
                    return self._report(
                        "evaluate",
                        "blocked",
                        blocked_stage="rollout",
                        ready_id=ready.artifact_id,
                        group_ids=groups,
                        **training_details,
                    )
        require(artifact_body(ready)["knowledge"] == self._bundle(), "Evaluation knowledge changed")
        failed = sum(
            artifact_body(self.learning.artifact(group))["statuses"].count("failed")
            for group in groups
        )
        return self._report(
            "evaluate",
            "completed",
            ready_id=ready.artifact_id,
            group_ids=groups,
            failed_rollouts=failed,
            **training_details,
        )

    def resample(self, batch_index: int, from_attempt: int, reason: str) -> dict[str, Any]:
        _resample_arguments(self.manifest, batch_index, from_attempt, reason)
        previous = self.learning.binding(
            self.manifest.step_id(batch_index, "attempt", from_attempt)
        )
        if previous is None:
            raise ContractError("Unknown parent attempt")
        next_key = self.manifest.step_id(batch_index, "attempt", from_attempt + 1)
        new = make_artifact(
            "experiment-batch-attempt",
            {
                "version": VERSION,
                "experiment_id": str(self.manifest.experiment_id),
                "batch_index": batch_index,
                "attempt": from_attempt + 1,
                "parent_attempt_id": previous.artifact_id,
                "selection_policy": "replace-unlearned-batch/v1",
                "reason": reason,
            },
            (self.frozen.artifact_id, previous.artifact_id),
        )
        cached = self.learning.binding(next_key)
        if cached is not None:
            require(cached == new, "Resample decision changed")
            return self._report(
                "resample", "resampled", attempt_id=cached.artifact_id, **artifact_body(cached)
            )
        require(
            self.learning.binding(self._batch_key(batch_index)) is None,
            "Cannot resample a committed batch",
        )
        require(
            all(self.learning.binding(self._batch_key(n)) is not None for n in range(batch_index)),
            "Earlier batch incomplete",
        )
        require(
            artifact_body(self._attempt(batch_index))["attempt"] == from_attempt,
            "Stale parent attempt",
        )
        assessment_op = self.manifest.step_id(batch_index, "assessment", from_attempt)
        require(
            self.learning.binding(uuid5(assessment_op, "workflow-input/v1")) is None,
            "Cannot resample after assessment or learning started",
        )
        outcomes = []
        for shard_index, sample_index in self.batches[batch_index]:
            for rollout in range(self.shards[shard_index].spec.rollouts):
                operation = self.manifest.rollout_id(
                    "training", shard_index, sample_index, rollout, from_attempt
                )
                step = self.learning.binding(uuid5(operation, "experiment-terminal/v1"))
                if step is None:
                    raise ContractError("Resampling requires all prior rollouts to be terminal")
                outcomes.append(artifact_body(step)["status"])
        require(
            "failed" in outcomes and set(outcomes) <= {"completed", "failed"},
            "Resampling requires a failed, fully settled batch",
        )
        self.learning.put(new)
        self.learning.bind(next_key, new.artifact_id)
        return self._report(
            "resample", "resampled", attempt_id=new.artifact_id, **artifact_body(new)
        )


async def run_experiment(
    root: Path,
    config_path: Path,
    prepared: tuple[Path, ...],
    *,
    phase: str = "train",
    resume: bool = False,
    recover: bool = False,
    dry_run: bool = False,
    output: Path | None = None,
    batch_size: int = 8,
    workers: int = 1,
    queue_capacity: int = 16,
    publication_policy: str = "publish-or-explicit-unchanged",
    partial_policy: str = "stop",
    max_batch_attempts: int = 3,
    batch_index: int | None = None,
    from_attempt: int | None = None,
    reason: str | None = None,
    judge_config_path: Path | None = None,
    scoring_name: str = "primary",
) -> dict[str, Any]:
    from insrc.experiments.scoring import SCORED_PHASES, evaluate_scored, validate_scoring_name

    require(
        phase in {"train", "evaluate", "resample", "audit-usage"} | SCORED_PHASES,
        "Unknown experiment phase",
    )
    require(
        not recover or resume and phase in {"train", "evaluate", "evaluate-scored"},
        "Recovery requires explicit inference resume",
    )
    require(phase == "train" or resume, "Evaluation/resampling require existing experiment resume")
    require(
        phase in SCORED_PHASES or judge_config_path is None and scoring_name == "primary",
        "Scoring configuration on another phase",
    )
    judges = read_judges(judge_config_path) if phase in SCORED_PHASES else ()
    if phase in SCORED_PHASES:
        require(bool(judges), "Explicit evaluation judge configuration required")
        require(
            len({judge.version for judge in judges}) == len(judges), "Duplicate evaluation judge"
        )
        validate_scoring_name(scoring_name)
    require(
        phase == "resample" or all(x is None for x in (batch_index, from_attempt, reason)),
        "Resample fields on another phase",
    )
    if phase == "resample":
        require(
            batch_index is not None and from_attempt is not None and reason is not None,
            "Resample decision required",
        )
    config = load_workflow_config(config_path)
    require(
        phase != "audit-usage" or config.experiment_usage_audit_profile is not None,
        "Usage audit requires a frozen explicit profile",
    )
    manifest, shards = build_manifest(
        prepared,
        config,
        batch_size=batch_size,
        workers=workers,
        queue_capacity=queue_capacity,
        publication_policy=publication_policy,
        partial_policy=partial_policy,
        max_batch_attempts=max_batch_attempts,
    )
    if output is not None:
        _export_directory(output)
    if phase == "resample":
        batch_index, from_attempt, reason = _resample_arguments(
            manifest, batch_index, from_attempt, reason
        )
    if phase == "evaluate" or phase in SCORED_PHASES:
        require(any(item.role == "evaluation" for item in manifest.shards), "No evaluation samples")
    if manifest.batches():
        require(
            config.feedback_profile in FEEDBACK_PROFILES, "Experiments require H1 rollout feedback"
        )
        require(
            config.profile == "fixture" or config.training_judge is not None,
            "Training experiments require an explicit training judge",
        )
    if dry_run:
        return {
            "status": "validated",
            "phase": phase,
            "experiment_id": str(manifest.experiment_id),
            "manifest": to_data(manifest),
            "training_batches": len(manifest.batches()),
            "credentials_checked": False,
            "store_state_checked": False,
            "external_calls": 0,
            **(
                {
                    "scoring_name": scoring_name,
                    "judge_versions": [judge.version for judge in judges],
                    "budget_comparison": "not-token-budget-matched",
                }
                if phase in SCORED_PHASES
                else {}
            ),
        }
    async with WorkflowSession(
        root,
        config,
        max_concurrency=workers,
        namespaced=True,
        read_only_knowledge=phase in SCORED_PHASES or phase == "audit-usage",
    ) as session:
        runner = ExperimentRunner(session, manifest, shards, resume=resume, recover=recover)
        if phase == "train":
            result = await runner.train()
        elif phase == "evaluate":
            result = await runner.evaluate()
        elif phase in SCORED_PHASES:
            result = await evaluate_scored(runner, phase, judges, scoring_name)
        elif phase == "audit-usage":
            result = runner._report(
                "audit-usage", "completed", audit_only=True, experiment_readiness="not_assessed"
            )
        else:
            if batch_index is None or from_attempt is None or reason is None:
                raise ContractError("Resample decision required")
            result = runner.resample(batch_index, from_attempt, reason)
        if output is not None:
            destination = _export_directory(output)
            destination.mkdir(parents=True, exist_ok=True)
            # Immutable report-named files: resuming or another attempt cannot overwrite history.
            write_once(
                safe_path(destination, destination / f"{result['report_id']}.json"),
                json_bytes(artifact_body(session.learning.artifact(result["report_id"]))),
            )
        return result
