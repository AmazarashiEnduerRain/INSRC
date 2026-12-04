"""Coverage-aware metrics and immutable, read-only evaluation exports."""

import os
import stat
import tempfile
from collections import Counter
from pathlib import Path, PureWindowsPath
from typing import Any

from insrc.domain.codec import (
    ContractError,
    from_data,
    json_bytes,
    require,
    strict_json,
    to_data,
    to_json,
)
from insrc.durable.storage_support import safe_root
from insrc.evaluation.contracts import (
    JobManifest,
    JobState,
    digest,
    evaluation_status,
    read_manifest,
    validate_state,
)

EXPORT_VERSION = "insrc.evaluation-export/v1"
MAX_EXPORT_BYTES = 48 * 1024 * 1024
_json_bytes = json_bytes
ASSESSMENT_NOTICE = (
    "Scores are judge assessments, not objective truth. Exact-text judges are a literal "
    "comparison baseline, not semantic equivalence judgments. Primary and fallback "
    "sources are reported separately; pooled metrics may combine these sources."
)
SENSITIVITY_NOTICE = (
    "This local export contains task questions, expected answers when available, final "
    "answers, judge explanations, and configuration metadata. Review before sharing."
)
READ_ONLY_NOTICE = (
    "Read-only report. Hashes detect accidental inconsistency, not malicious forgery. "
    "Never use this export as execution, completion, recovery, or rescoring authority."
)
RUN_STATUSES = ("pending", "running", "recovery_blocked", "completed", "failed")
EVALUATION_STATUSES = (
    *("run_" + status for status in RUN_STATUSES if status != "completed"),
    "missing_ground_truth",
    "not_configured",
    "scored",
    "judging",
    "judge_interrupted",
    "judge_cancelled",
    "judge_failed",
    "judge_input_invalid",
    "unjudged",
)


def metrics(manifest: JobManifest, state: JobState) -> dict[str, object]:
    """A sample is eligible at k only when its fixed first k rollouts are scored."""
    validate_state(manifest, state)
    statuses = Counter(record.status for record in state.records)
    evaluations = Counter(evaluation_status(manifest, record) for record in state.records)
    scores = [record.score for record in state.records if record.score is not None]
    correct = sum(score == 1 for score in scores)
    sample_count = len(manifest.spec.samples)
    source_counts: list[dict[str, object]] = []
    for index, config in enumerate(manifest.judges):
        selected = [
            outcome
            for record in state.records
            if len(record.attempts) > index
            and (outcome := record.attempts[index].outcome) is not None
            and outcome.status == "scored"
        ]
        source_counts.append(
            {
                "judge_index": index,
                "kind": config.kind,
                "version": manifest.judge_versions[index],
                "fallback": index > 0,
                "scored": len(selected),
                "score_0": sum(outcome is not None and outcome.score == 0 for outcome in selected),
                "score_1": sum(outcome is not None and outcome.score == 1 for outcome in selected),
            }
        )
    prefixes: list[dict[str, object]] = []
    for k in manifest.spec.ks:
        eligible = passed = total_score = 0
        for sample_index in range(sample_count):
            start = sample_index * manifest.spec.rollouts
            prefix_scores = [record.score for record in state.records[start : start + k]]
            if all(score is not None for score in prefix_scores):
                eligible += 1
                passed += any(score == 1 for score in prefix_scores)
                total_score += sum(score for score in prefix_scores if score is not None)
        prefixes.append(
            {
                "k": k,
                "requested_samples": sample_count,
                "eligible_samples": eligible,
                "coverage": eligible / sample_count,
                "passed_samples": passed,
                "scored_rollouts": eligible * k,
                "pass_at_k": passed / eligible if eligible else None,
                "average_at_k": total_score / (eligible * k) if eligible else None,
            }
        )
    return {
        "metric_version": manifest.metric_version,
        "assessment_notice": ASSESSMENT_NOTICE,
        "prefix_definition": (
            "Empirical fixed-prefix metrics, not a combinatorial pass@k estimator. "
            "Only fully scored prefixes are eligible; missing or failed rollouts are "
            "neither zero scores nor replaced by later rollouts."
        ),
        "requested_samples": sample_count,
        "requested_rollouts": len(state.records),
        "rollout_status": {status: statuses[status] for status in RUN_STATUSES},
        "evaluation_status": {status: evaluations[status] for status in EVALUATION_STATUSES},
        "scored_rollouts": len(scores),
        "score_0": len(scores) - correct,
        "score_1": correct,
        "rollout_accuracy": correct / len(scores) if scores else None,
        "score_coverage": len(scores) / len(state.records),
        "score_sources": source_counts,
        "prefix_metrics": prefixes,
    }


def _document(manifest: JobManifest, state: JobState) -> dict[str, object]:
    report_metrics = metrics(manifest, state)
    return {
        "type": "EvaluationExport",
        "schema_version": EXPORT_VERSION,
        "read_only_notice": READ_ONLY_NOTICE,
        "sensitivity_notice": SENSITIVITY_NOTICE,
        "contains_ground_truth": any(
            sample.expected_answer is not None for sample in manifest.spec.samples
        ),
        "manifest": to_data(manifest),
        "state": to_data(state),
        "manifest_sha256": digest(to_json(manifest)),
        "state_sha256": digest(to_json(state)),
        "metrics": report_metrics,
    }


def _read_document(path: Path) -> dict[str, Any]:
    require(
        not any(PureWindowsPath(part).is_reserved() for part in path.parts), "Reserved export path"
    )
    safe_root(path)
    require(stat.S_ISREG(path.stat().st_mode), "Export must be a regular file")
    with path.open("rb") as handle:
        file_stat = os.fstat(handle.fileno())
        require(stat.S_ISREG(file_stat.st_mode), "Export must be a regular file")
        require(file_stat.st_size <= MAX_EXPORT_BYTES, "Export byte limit")
        data = handle.read(MAX_EXPORT_BYTES + 1)
    require(len(data) <= MAX_EXPORT_BYTES, "Export byte limit")
    try:
        document = strict_json(data.decode("utf-8"), max_bytes=MAX_EXPORT_BYTES)
    except UnicodeError:
        raise ContractError("Invalid export encoding") from None
    require(type(document) is dict, "Export must be an object")
    return dict(document)


def _validate_document(document: dict[str, Any]) -> tuple[JobManifest, JobState]:
    require(
        document.get("schema_version") == EXPORT_VERSION
        and document.get("type") == "EvaluationExport",
        "Unsupported export format",
    )
    manifest = read_manifest(document.get("manifest"))
    state = from_data(document.get("state"), JobState)
    require(
        _json_bytes(document) == _json_bytes(_document(manifest, state)),
        "Export fields, hashes, or metrics do not match",
    )
    return manifest, state


def read_export(path: Path) -> tuple[JobManifest, JobState]:
    """Validate a report only; this function never reads or modifies a runtime store."""
    return _validate_document(_read_document(path.absolute()))


def _same_export(path: Path, payload: bytes) -> None:
    document = _read_document(path)
    _validate_document(document)
    require(
        _json_bytes(document) == payload, "Export destination already contains another snapshot"
    )


def _sync_directory(path: Path) -> None:
    if os.name != "nt":
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def write_export(path: Path, manifest: JobManifest, state: JobState) -> Path:
    """Publish one complete snapshot without replacing an existing destination."""
    payload = _json_bytes(_document(manifest, state))
    require(len(payload) <= MAX_EXPORT_BYTES, "Export byte limit")
    path = path.absolute()
    require(
        not any(PureWindowsPath(part).is_reserved() for part in path.parts), "Reserved export path"
    )
    safe_root(path)
    if path.exists():
        _same_export(path, payload)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_root(path)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".evaluation-", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        safe_root(path)
        try:
            # A same-directory hard link publishes atomically and never overwrites a name.
            os.link(temporary, path)
        except FileExistsError:
            _same_export(path, payload)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)
    return path
