"""Fixed-knowledge evaluation, explicit scoring campaigns and offline recomputation."""

import re
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid5

from insrc.domain.codec import ContractError, require, to_data
from insrc.domain.hashing import sha256_text
from insrc.evaluation.judge import SYSTEM_PROMPT, JudgeConfig, build_judge
from insrc.experiments.epoch import freeze_epoch, validate_epoch, validate_epoch_slot
from insrc.experiments.judging import judge_evaluation_run
from insrc.experiments.manifest import TERMINAL_PARTIAL_POLICY
from insrc.experiments.metrics import METRIC_VERSION, experiment_metrics
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.workflow.observations import ObservedJudge

if TYPE_CHECKING:
    from insrc.experiments.application import ExperimentRunner

SCORED_PHASES = {"evaluate-scored", "score", "report"}
VERSION = "experiment-scoring/v1"


def validate_scoring_name(name: str) -> None:
    require(
        type(name) is str and re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", name) is not None,
        "Scoring name must be 1-64 lowercase letters, digits, underscores or hyphens",
    )


def _campaign(
    runner: "ExperimentRunner",
    epoch: KnowledgeArtifact,
    judges: tuple[JudgeConfig, ...],
    name: str,
    *,
    existing_only: bool,
) -> KnowledgeArtifact:
    validate_scoring_name(name)
    require(1 <= len(judges) <= 2, "One primary and optional fallback judge required")
    require(len({judge.version for judge in judges}) == len(judges), "Duplicate evaluation judge")
    epoch_id = UUID(artifact_body(epoch)["epoch_id"])
    campaign_id = uuid5(epoch_id, "scoring/" + name)
    campaign = make_artifact(
        "experiment-scoring-campaign",
        {
            "version": VERSION,
            "campaign_id": str(campaign_id),
            "name": name,
            "epoch_id": str(epoch_id),
            "epoch_artifact_id": epoch.artifact_id,
            "judges": [to_data(config) for config in judges],
            "judge_versions": [config.version for config in judges],
            "judge_prompt_sha256": [
                sha256_text(SYSTEM_PROMPT)
                if config.kind == "openai-compatible"
                else sha256_text("exact-text/v1: final_answer == expected_answer")
                for config in judges
            ],
            "metric_version": METRIC_VERSION,
            "pending_policy": "unknown-no-automatic-resend/v1",
        },
        (epoch.artifact_id,),
    )
    previous = runner.learning.binding(campaign_id)
    require(previous is None or previous == campaign, "Scoring campaign changed; use a new name")
    # A crash after put but before bind cannot allow a different policy under the same name.
    orphans = [
        item
        for item in runner.learning.artifacts("experiment-scoring-campaign")
        if artifact_body(item).get("campaign_id") == str(campaign_id)
    ]
    require(all(item == campaign for item in orphans), "Unbound scoring campaign changed")
    if existing_only:
        require(previous is not None, "Offline report requires an existing scoring campaign")
        return campaign
    runner.learning.put(campaign)
    return runner.learning.bind(campaign_id, campaign.artifact_id)


async def evaluate_scored(
    runner: "ExperimentRunner", phase: str, judges: tuple[JudgeConfig, ...], name: str
) -> dict[str, Any]:
    """Never infer during score/report, nor mutate Experience or published Skill."""
    require(phase in SCORED_PHASES, "Unknown scoring phase")
    session, manifest = runner.session, runner.manifest
    require(session.read_only_knowledge, "Evaluation requires a read-only knowledge session")
    ready = runner.learning.binding(uuid5(manifest.experiment_id, "ready"))
    if ready is None:
        raise ContractError("Evaluation requires completed training and publication dependencies")
    epoch = runner.learning.binding(uuid5(manifest.experiment_id, "evaluation-epoch/v1"))
    if phase == "report":
        if epoch is None:
            raise ContractError("Offline report requires an existing evaluation epoch")
    else:
        epoch = freeze_epoch(session, manifest, runner.shards, ready)
    validate_epoch(session, manifest, epoch)
    campaign = _campaign(runner, epoch, judges, name, existing_only=phase == "report")
    campaign_id = UUID(artifact_body(campaign)["campaign_id"])
    gateways = tuple(ObservedJudge(build_judge(config)) for config in judges)

    def validate_slot(shard: int, sample: int, rollout: int) -> dict[str, Any]:
        return validate_epoch_slot(session, manifest, runner.shards, epoch, shard, sample, rollout)

    records: list[dict[str, Any]] = []
    groups: list[str] = []
    for shard_index, shard in enumerate(runner.shards):
        if shard.selection.purpose != "evaluation":
            continue
        for offset in range(0, len(shard.spec.samples), 8):
            validate_epoch(session, manifest, epoch)
            locators = tuple(
                (shard_index, n) for n in range(offset, min(offset + 8, len(shard.spec.samples)))
            )
            if phase == "evaluate-scored":
                await runner._rollouts(locators, 0, slot_validator=validate_slot)
            group_records = []
            for _, sample_index in locators:
                sample = shard.spec.samples[sample_index]
                for rollout_index in range(shard.spec.rollouts):
                    evidence = validate_slot(shard_index, sample_index, rollout_index)
                    run_id = UUID(evidence["run_id"])
                    judgment = await judge_evaluation_run(
                        runner.learning,
                        session.runtime,
                        uuid5(campaign_id, "judgment/" + str(run_id)),
                        run_id,
                        epoch=epoch,
                        campaign=campaign,
                        external_task_id=sample.external_task_id,
                        question=sample.question,
                        expected_answer=sample.expected_answer,
                        reference_source=evidence["reference_source"],
                        judges=gateways,
                        allow_calls=phase != "report",
                    )
                    body = artifact_body(judgment)
                    require(
                        all(
                            body[key] == evidence[key]
                            for key in (
                                "run_id",
                                "run_status",
                                "final_commit_event_id",
                                "final_answer_sha256",
                                "reference_source",
                            )
                        ),
                        "Evaluation judgment contradicts actual run evidence",
                    )
                    row = {
                        "shard_index": shard_index,
                        "sample_index": sample_index,
                        "rollout_index": rollout_index,
                        **{
                            key: evidence[key]
                            for key in (
                                "run_id",
                                "run_status",
                                "reading_id",
                                "final_commit_event_id",
                                "final_answer_sha256",
                                "reference_source",
                            )
                        },
                        "assessment_status": body["assessment_status"],
                        "score": body["score"],
                        "judgment_id": judgment.artifact_id,
                        "judgment_persisted": runner.learning.binding(
                            uuid5(uuid5(campaign_id, "judgment/" + str(run_id)), "result")
                        )
                        == judgment,
                    }
                    records.append(row)
                    group_records.append(row)
            # Bounded groups avoid a single artifact growing with the entire experiment.
            group = runner._save(
                "experiment-scoring-group",
                {
                    "version": VERSION,
                    "epoch_id": artifact_body(epoch)["epoch_id"],
                    "campaign_id": str(campaign_id),
                    "shard_index": shard_index,
                    "sample_offset": offset,
                    "records": group_records,
                },
                (epoch.artifact_id, campaign.artifact_id),
            )
            groups.append(group.artifact_id)
    validate_epoch(session, manifest, epoch)
    metrics = experiment_metrics(manifest, tuple(records))
    usage = runner._usage()
    report = runner._save(
        "experiment-scored-report",
        {
            "version": VERSION,
            "status": "completed" if metrics["scored"] == metrics["requested"] else "partial",
            "experiment_id": str(manifest.experiment_id),
            "manifest_id": runner.frozen.artifact_id,
            "epoch_id": artifact_body(epoch)["epoch_id"],
            "epoch_artifact_id": epoch.artifact_id,
            "campaign_id": str(campaign_id),
            "campaign_artifact_id": campaign.artifact_id,
            "scoring_name": name,
            "group_ids": groups,
            "metrics": metrics,
            "usage": usage,
            "budget_comparison": "not-token-budget-matched",
            "usage_scope": "store-since-experiment-manifest-including-all-attempts-and-campaigns",
            **(
                {
                    "training_coverage": artifact_body(epoch)["training_coverage"],
                    "training_accepted_partial": artifact_body(epoch)["training_accepted_partial"],
                }
                if manifest.partial_policy == TERMINAL_PARTIAL_POLICY
                else {}
            ),
        },
        (epoch.artifact_id, campaign.artifact_id),
    )
    judge_calls = sum(len(gateway.attempts) for gateway in gateways)
    return {
        **artifact_body(report),
        "phase": phase,
        "report_id": report.artifact_id,
        "calls_this_process": {**runner.calls, "evaluation_judge": judge_calls},
        "external_calls": 0
        if not any(runner.calls.values())
        and judge_calls == 0
        or session.config.profile == "fixture"
        and all(config.kind == "exact" for config in judges)
        else None,
    }
