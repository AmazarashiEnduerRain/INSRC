"""Recompute explicitly named scoring denominators from fixed evaluation slots."""

from collections import Counter
from typing import Any, cast

from insrc.domain.codec import require
from insrc.experiments.manifest import ExperimentManifest

METRIC_VERSION = "experiment-coverage/v1"
RUN_STATUSES = {"missing", "pending", "running", "recovery_blocked", "completed", "failed"}
ASSESSMENT_STATUSES = {"scored", "judge_unknown", "missing_reference", "not_requested"}
Locator = tuple[int, int, int]


def _validated_rows(
    manifest: ExperimentManifest, records: tuple[dict[str, Any], ...]
) -> dict[Locator, dict[str, Any]]:
    require(type(records) is tuple, "Immutable scoring records required")
    result: dict[Locator, dict[str, Any]] = {}
    for row in records:
        require(type(row) is dict, "Scoring record object required")
        locator = tuple(row.get(name) for name in ("shard_index", "sample_index", "rollout_index"))
        require(all(type(index) is int for index in locator), "Scoring locator must be integers")
        shard, sample, rollout = cast(Locator, locator)
        expected = manifest.rollout_id("evaluation", shard, sample, rollout)
        require(row.get("run_id") == str(expected), "Scoring run identity mismatch")
        require(locator not in result, "Duplicate scoring slot")
        status, assessment = row.get("run_status"), row.get("assessment_status")
        require(type(status) is str and status in RUN_STATUSES, "Unknown scoring run status")
        require(
            type(assessment) is str and assessment in ASSESSMENT_STATUSES,
            "Unknown assessment status",
        )
        score = row.get("score")
        require(
            (assessment == "scored" and type(score) is int and score in (0, 1))
            or (assessment != "scored" and score is None),
            "Score and assessment status disagree",
        )
        require(
            status == "completed" or assessment == "not_requested", "Uncompleted run was judged"
        )
        result[(shard, sample, rollout)] = dict(row)
    return result


def _summary(rows: list[dict[str, Any] | None]) -> dict[str, Any]:
    status = Counter(row["run_status"] if row else "missing" for row in rows)
    assessment = Counter(row["assessment_status"] for row in rows if row)
    requested = len(rows)
    scored = assessment["scored"]
    correct = sum(row is not None and row.get("score") == 1 for row in rows)
    return {
        "requested": requested,
        "completed": status["completed"],
        "unanswered": requested - status["completed"] - status["missing"],
        "missing": status["missing"],
        "judge_unknown": assessment["judge_unknown"],
        "missing_reference": assessment["missing_reference"],
        "completed_unjudged": sum(
            row is not None
            and row["run_status"] == "completed"
            and row["assessment_status"] == "not_requested"
            for row in rows
        ),
        "scored": scored,
        "correct": correct,
        "incorrect": scored - correct,
        "run_status": {key: status[key] for key in sorted(RUN_STATUSES)},
        "score_coverage": scored / requested if requested else None,
        "scored_accuracy": correct / scored if scored else None,
        "full_request_zero_accuracy": correct / requested if requested else None,
    }


def _prefixes(
    manifest: ExperimentManifest, rows: dict[Locator, dict[str, Any]], shards: tuple[int, ...]
) -> list[dict[str, Any]]:
    results = []
    for k in sorted({k for index in shards for k in manifest.shards[index].selection.ks}):
        samples = [
            (index, sample)
            for index in shards
            if k in manifest.shards[index].selection.ks
            for sample in range(len(manifest.shards[index].selection.sample_ids))
        ]
        complete = complete_passed = complete_score = full_passed = full_score = scored = 0
        for index, sample in samples:
            scores = [rows.get((index, sample, rollout), {}).get("score") for rollout in range(k)]
            known = [value for value in scores if value is not None]
            scored += len(known)
            full_passed += any(value == 1 for value in known)
            full_score += sum(known)
            if len(known) == k:
                complete += 1
                complete_passed += any(value == 1 for value in known)
                complete_score += sum(known)
        count = len(samples)
        results.append(
            {
                "k": k,
                "requested_samples": count,
                "requested_rollouts": count * k,
                "scored_rollouts": scored,
                "score_coverage": scored / (count * k),
                "complete_scored_prefix": {
                    "eligible_samples": complete,
                    "sample_coverage": complete / count,
                    "passed_samples": complete_passed,
                    "pass_at_k": complete_passed / complete if complete else None,
                    "average_at_k": complete_score / (complete * k) if complete else None,
                },
                "full_request_zero_prefix": {
                    "denominator_samples": count,
                    "passed_samples": full_passed,
                    "pass_at_k": full_passed / count,
                    "average_at_k": full_score / (count * k),
                },
            }
        )
    return results


def experiment_metrics(
    manifest: ExperimentManifest, records: tuple[dict[str, Any], ...]
) -> dict[str, Any]:
    """Missing rows remain missing; later rollouts never replace an incomplete prefix."""
    rows = _validated_rows(manifest, records)
    indices = tuple(
        index for index, shard in enumerate(manifest.shards) if shard.role == "evaluation"
    )
    per_shard = []
    all_rows: list[dict[str, Any] | None] = []
    for index in indices:
        selection = manifest.shards[index].selection
        selected = [
            rows.get((index, sample, rollout))
            for sample in range(len(selection.sample_ids))
            for rollout in range(selection.rollouts)
        ]
        all_rows.extend(selected)
        per_shard.append(
            {
                "shard_index": index,
                "requested_samples": len(selection.sample_ids),
                **_summary(selected),
                "prefix_metrics": _prefixes(manifest, rows, (index,)),
            }
        )
    return {
        "metric_version": METRIC_VERSION,
        "assessment_notice": "Scores are fallible judge assessments; unknown is not judged incorrect.",
        "denominator_notice": (
            "full_request_zero assigns zero contribution to every unscored requested slot, including "
            "missing and judge-unknown slots; it does not relabel them incorrect. complete_scored_prefix "
            "uses only fully scored fixed first-k prefixes. These are empirical prefix metrics, not "
            "a combinatorial pass@k estimator. A pooled k includes only shards explicitly requesting k."
        ),
        "requested_samples": sum(
            len(manifest.shards[index].selection.sample_ids) for index in indices
        ),
        **_summary(all_rows),
        "prefix_metrics": _prefixes(manifest, rows, indices),
        "per_shard": per_shard,
    }
