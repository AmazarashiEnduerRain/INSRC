"""One explicitly selected post-training Skill build, from retained trajectory evidence."""

from datetime import datetime
from typing import Any
from uuid import UUID, uuid5

from insrc.domain.codec import ContractError, from_data, require, strict_json, to_data
from insrc.knowledge.contracts import digest
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.generation import TextExecutor
from insrc.learning.production import (
    SkillPolicy,
    SkillSample,
    _sample_inputs,
    _trajectory_task,
    produce_skill,
)
from insrc.learning.store import LearningStore

SKILL_BUILD_PROFILE = "after-all-batches/v1"
MAX_GLOBAL_SAMPLES = 128
MAX_GLOBAL_TRAJECTORIES = 128


def stage_skill_sources(
    store: LearningStore,
    request: KnowledgeArtifact,
    operation_id: UUID,
    samples: tuple[SkillSample, ...],
    record_ids: tuple[str, ...],
) -> KnowledgeArtifact:
    require(
        artifact_body(request).get("skill_build_profile") == SKILL_BUILD_PROFILE,
        "Missing post-training Skill policy",
    )
    records = [artifact_body(store.artifact(key)) for key in record_ids]
    require(
        len(samples) == len(records)
        and all(
            record["sample_id"] == sample.external_task_id
            and record["evidence_id"]
            and record["status"] in {"completed", "failed"}
            for sample, record in zip(samples, records, strict=True)
        ),
        "Skill sources require settled sample evidence",
    )
    return make_artifact(
        "skill-build-source",
        {
            "version": SKILL_BUILD_PROFILE,
            "operation_id": str(operation_id),
            "samples": [to_data(sample) for sample in samples],
            "record_ids": list(record_ids),
            "evidence_ids": {row["sample_id"]: row["evidence_id"] for row in records},
        },
        (request.artifact_id, *record_ids),
    )


def _source_artifacts(
    store: LearningStore,
    experiment_manifest_id: str,
    batch_ids: tuple[str, ...],
) -> tuple[list[KnowledgeArtifact], KnowledgeArtifact, tuple[SkillSample, ...], dict[str, str]]:
    # ExperimentManifest imports WorkflowConfig, which exposes this profile constant.
    from insrc.experiments.manifest import NAMESPACE, ExperimentManifest

    frozen = store.artifact(experiment_manifest_id)
    require(frozen.kind == "experiment-manifest", "Expected experiment manifest")
    manifest = from_data(artifact_body(frozen), ExperimentManifest)
    require(
        store.binding(uuid5(NAMESPACE, "experiment-store/v1")) == frozen,
        "Unbound experiment Skill source",
    )
    config = strict_json(manifest.workflow_config_json)
    require(
        config.get("experiment_skill_build_profile") == SKILL_BUILD_PROFILE,
        "Post-training Skill policy is not frozen",
    )
    require(
        type(batch_ids) is tuple and len(batch_ids) == len(manifest.batches()),
        "All training batches are required",
    )
    rows: list[dict[str, Any]] = []
    samples: list[SkillSample] = []
    evidence: dict[str, str] = {}
    for index, key in enumerate(batch_ids):
        batch = store.artifact(key)
        require(
            batch.kind == "experiment-batch"
            and store.binding(manifest.step_id(index, "batch")) == batch,
            "Training batch binding changed",
        )
        body = artifact_body(batch)
        attempt = body["attempt"]
        require(
            body["batch_index"] == index
            and body["attempt_id"] in batch.parents
            and store.binding(manifest.step_id(index, "attempt", attempt))
            == store.artifact(body["attempt_id"]),
            "Training attempt binding changed",
        )
        op = manifest.step_id(index, "accumulation", attempt)
        step = store.binding(uuid5(op, "experiment-terminal/v1"))
        require(
            step is not None
            and step.artifact_id in batch.parents
            and step.artifact_id in body["step_ids"],
            "Missing batch accumulation receipt",
        )
        if step is None:
            raise ContractError("Missing batch accumulation")
        step_body = artifact_body(step)
        require(
            step_body["terminal"]
            and step_body["action"] == "accumulate"
            and step_body["status"] in {"completed", "partial"},
            "Unsettled Skill source batch",
        )
        accumulation = store.artifact(step_body["result"]["artifact_id"])
        accumulated = artifact_body(accumulation)
        accumulation_op = uuid5(op, "accumulation")
        require(
            accumulation.kind == "accumulation"
            and store.binding(uuid5(accumulation_op, "result")) == accumulation
            and accumulated == step_body["result"]["body"],
            "Accumulation source changed",
        )
        request = store.binding(uuid5(accumulation_op, "input"))
        require(request is not None, "Missing accumulation source input")
        if request is None:
            raise ContractError("Missing accumulation source input")
        declared = tuple(from_data(item, SkillSample) for item in artifact_body(request)["samples"])
        workflow_input = store.binding(uuid5(op, "workflow-input/v1"))
        require(
            workflow_input is not None and workflow_input.artifact_id in step.parents,
            "Missing accumulation workflow input",
        )
        if workflow_input is None:
            raise ContractError("Missing accumulation workflow input")
        workflow_request = artifact_body(workflow_input)["request"]
        expected_runs = [
            str(manifest.rollout_id("training", shard_index, sample_index, rollout, attempt))
            for shard_index, sample_index in manifest.batches()[index]
            for rollout in range(manifest.shards[shard_index].selection.rollouts)
        ]
        if manifest.partial_policy == "accept-terminal-partial/v1":
            selection = store.binding(manifest.step_id(index, "rollout-selection", attempt))
            require(
                selection is not None
                and selection.artifact_id == body["rollout_selection_id"]
                and selection.artifact_id in batch.parents,
                "Missing global Skill rollout selection",
            )
            if selection is None:
                raise ContractError("Missing global Skill selection")
            selected = artifact_body(selection)
            require(
                [row["run_id"] for row in selected["records"]] == expected_runs,
                "Global Skill selection slots changed",
            )
            expected_runs = selected["eligible_run_ids"]
        actual_runs = [
            _trajectory_task(store.artifact(key))[2]
            for sample in declared
            for key in sample.trajectory_ids
        ]
        require(
            workflow_request["run_ids"] == expected_runs
            and actual_runs == expected_runs
            and workflow_request["action"] == "accumulate"
            and workflow_request["operation_id"] == str(op)
            and step_body["request_sha256"] == digest(workflow_request)
            and step_body["workflow_input_id"] == workflow_input.artifact_id,
            "Global Skill trajectory selection changed",
        )
        require(
            artifact_body(request).get("rollout_feedback_ids", [])
            == workflow_request.get("rollout_feedback_ids", []),
            "Global Skill feedback selection changed",
        )
        require(
            isinstance(accumulated.get("skill_source_id"), str)
            and bool(accumulated["skill_source_id"]),
            "Batch has no settled staged Skill evidence",
        )
        stage = store.artifact(accumulated["skill_source_id"])
        require(
            stage.artifact_id in accumulation.parents
            and stage
            == stage_skill_sources(
                store, request, accumulation_op, declared, tuple(artifact_body(stage)["record_ids"])
            ),
            "Staged Skill evidence changed",
        )
        source = artifact_body(stage)
        require(
            [artifact_body(store.artifact(key)) for key in source["record_ids"]]
            == accumulated["samples"],
            "Staged sample receipts changed",
        )
        for sample in declared:
            require(sample.external_task_id not in evidence, "Duplicate global Skill sample")
            samples.append(sample)
            evidence[sample.external_task_id] = source["evidence_ids"][sample.external_task_id]
            rows.append(
                {
                    "sample": to_data(sample),
                    "evidence_id": evidence[sample.external_task_id],
                    "source_id": stage.artifact_id,
                    "accumulation_id": accumulation.artifact_id,
                }
            )
    require(0 < len(samples) <= MAX_GLOBAL_SAMPLES, "Global Skill sample capacity exceeded")
    require(
        sum(len(sample.trajectory_ids) for sample in samples) <= MAX_GLOBAL_TRAJECTORIES,
        "Global Skill trajectory capacity exceeded",
    )
    _sample_inputs(store, (), tuple(samples), max_samples=MAX_GLOBAL_SAMPLES)
    pages: list[KnowledgeArtifact] = []
    for offset in range(0, len(rows), 32):
        group = rows[offset : offset + 32]
        parents = tuple(
            dict.fromkeys(
                (
                    experiment_manifest_id,
                    *((pages[-1].artifact_id,) if pages else ()),
                    *(row["source_id"] for row in group),
                )
            )
        )
        pages.append(
            make_artifact(
                "global-skill-source-page",
                {
                    "version": SKILL_BUILD_PROFILE,
                    "offset": offset,
                    "rows": group,
                },
                parents,
            )
        )
    source_manifest = make_artifact(
        "global-skill-sources",
        {
            "version": SKILL_BUILD_PROFILE,
            "experiment_manifest_id": experiment_manifest_id,
            "batch_ids": list(batch_ids),
            "page_ids": [page.artifact_id for page in pages],
            "sample_count": len(samples),
            "trajectory_count": sum(len(s.trajectory_ids) for s in samples),
            "rows_sha256": digest(rows),
        },
        (experiment_manifest_id, pages[-1].artifact_id),
    )
    return pages, source_manifest, tuple(samples), evidence


def freeze_global_skill_sources(
    store: LearningStore,
    *,
    experiment_manifest_id: str,
    batch_ids: tuple[str, ...],
) -> KnowledgeArtifact:
    pages, source, _, _ = _source_artifacts(store, experiment_manifest_id, batch_ids)
    for page in pages:
        store.put(page)
    return store.put(source)


def load_global_skill_sources(
    store: LearningStore,
    source_manifest_id: str,
) -> tuple[tuple[SkillSample, ...], dict[str, str]]:
    source = store.artifact(source_manifest_id)
    require(source.kind == "global-skill-sources", "Expected global Skill sources")
    body = artifact_body(source)
    pages, expected, samples, evidence = _source_artifacts(
        store, body["experiment_manifest_id"], tuple(body["batch_ids"])
    )
    require(
        source == expected and all(store.artifact(p.artifact_id) == p for p in pages),
        "Global Skill source manifest changed",
    )
    return samples, evidence


async def produce_global_skill(
    store: LearningStore,
    executor: TextExecutor,
    operation_id: UUID,
    *,
    source_manifest_id: str,
    created_at: datetime,
    policy: SkillPolicy,
    output_profile: str | None = None,
) -> KnowledgeArtifact:
    samples, evidence = load_global_skill_sources(store, source_manifest_id)
    return await produce_skill(
        store,
        executor,
        operation_id,
        created_at=created_at,
        policy=policy,
        samples=samples,
        evidence_ids=evidence,
        output_profile=output_profile,
        global_source_id=source_manifest_id,
    )


def validate_global_skill_completion(
    store: LearningStore,
    experiment_manifest_id: str,
    batch_ids: tuple[str, ...],
    completion: KnowledgeArtifact,
) -> bool:
    """Recheck the final build/publication dependency before accepting ready or C3."""
    from insrc.experiments.manifest import ExperimentManifest

    manifest = from_data(artifact_body(store.artifact(experiment_manifest_id)), ExperimentManifest)
    require(
        completion.kind == "experiment-global-skill"
        and store.binding(uuid5(manifest.experiment_id, "global-skill-complete")) == completion,
        "Global Skill completion binding changed",
    )
    body = artifact_body(completion)
    require(
        experiment_manifest_id in completion.parents and body["source_id"] in completion.parents,
        "Missing global Skill source dependencies",
    )
    load_global_skill_sources(store, body["source_id"])
    sources = artifact_body(store.artifact(body["source_id"]))
    require(
        sources["experiment_manifest_id"] == experiment_manifest_id
        and sources["batch_ids"] == list(batch_ids),
        "Global Skill batch dependencies changed",
    )
    op = uuid5(manifest.experiment_id, "global-skill-build")
    step = store.binding(uuid5(op, "experiment-terminal/v1"))
    require(
        step is not None
        and step.artifact_id == body["production_step_id"]
        and step.artifact_id in completion.parents,
        "Global Skill build receipt changed",
    )
    if step is None:
        raise ContractError("Missing global Skill build")
    step_body = artifact_body(step)
    source = store.binding(uuid5(op, "workflow-input/v1"))
    require(
        source is not None
        and source.artifact_id in step.parents
        and step.kind == "experiment-step"
        and step_body["terminal"] is True
        and step_body["action"] == "build-global-skill"
        and step_body["operation_id"] == str(op)
        and step_body["status"] in {"completed", "partial"}
        and step_body["workflow_input_id"] == source.artifact_id
        and step_body["request_sha256"] == digest(artifact_body(source)["request"])
        and artifact_body(source)["request"]["operation_id"] == str(op)
        and artifact_body(source)["request"]["action"] == "build-global-skill"
        and artifact_body(source)["request"]["source_manifest_id"] == body["source_id"],
        "Global Skill build request changed",
    )
    produced = store.artifact(body["production_id"])
    production = artifact_body(produced)
    require(
        produced.kind == "skill-production"
        and store.binding(uuid5(uuid5(op, "global-skill"), "result")) == produced
        and production["global_source_id"] == body["source_id"]
        and artifact_body(step)["result"]
        == {"artifact_id": produced.artifact_id, "body": production},
        "Global Skill production changed",
    )
    partial = bool(production["partial"] or production["status"] == "failed")
    require(body["accepted_partial"] == partial, "Global Skill partial coverage changed")
    require(not partial or manifest.partial_policy != "stop", "Global Skill partial is not allowed")
    publication = store.artifact(body["publication_id"])
    pub_op = uuid5(manifest.experiment_id, "global-skill-publication")
    require(
        publication.artifact_id in completion.parents, "Missing global Skill publication parent"
    )
    if publication.kind == "experiment-no-publication":
        pub = artifact_body(publication)
        require(
            store.binding(pub_op) == publication
            and experiment_manifest_id in publication.parents
            and step.artifact_id in publication.parents
            and pub["skill_result_id"] == produced.artifact_id
            and pub["policy"] == manifest.publication_policy
            and (
                manifest.publication_policy == "no-publish" or production["status"] == "unchanged"
            ),
            "Global Skill no-publication policy changed",
        )
    else:
        require(
            publication.kind == "experiment-step"
            and store.binding(uuid5(pub_op, "experiment-terminal/v1")) == publication
            and artifact_body(publication)["terminal"] is True
            and artifact_body(publication)["action"] == "publish-skill"
            and artifact_body(publication)["status"] == "completed"
            and production["status"] == "candidate",
            "Global Skill publication did not complete",
        )
        pub_input = store.binding(uuid5(pub_op, "workflow-input/v1"))
        require(
            pub_input is not None
            and pub_input.artifact_id in publication.parents
            and artifact_body(publication)["workflow_input_id"] == pub_input.artifact_id
            and artifact_body(publication)["request_sha256"]
            == digest(artifact_body(pub_input)["request"])
            and artifact_body(pub_input)["request"]["action"] == "publish-skill"
            and artifact_body(pub_input)["request"]["operation_id"] == str(pub_op)
            and artifact_body(pub_input)["request"]["result_id"] == produced.artifact_id,
            "Global Skill publication target changed",
        )
    return partial
