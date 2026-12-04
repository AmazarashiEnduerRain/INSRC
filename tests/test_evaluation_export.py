"""Evaluation coverage, immutable publication, and report readback boundaries."""

import json
import os
import stat
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4, uuid5

import pytest

from insrc.adapters.openai_compatible import ModelConfig
from insrc.demo import demo_context
from insrc.domain.codec import ContractError, to_data, to_json
from insrc.domain.contracts import ErrorCode, Failure, FinalAnswer, RolloutResult, RunStatus
from insrc.durable.contracts import StoreIdentity
from insrc.durable.storage_support import StoreError
from insrc.evaluation import export
from insrc.evaluation.contracts import (
    JobManifest,
    JobSpec,
    JobState,
    JudgeAttempt,
    RolloutRecord,
    Sample,
    digest,
    judge_request,
)
from insrc.evaluation.export import metrics, read_export, write_export
from insrc.evaluation.judge import JudgeConfig, JudgeOutcome


def manifest(*, samples: int = 1, rollouts: int = 1, fallback: bool = False) -> JobManifest:
    context = demo_context()
    exact = JudgeConfig(kind="exact")
    judges: tuple[JudgeConfig, ...] = (exact,)
    if fallback:
        judges = (
            JudgeConfig(
                kind="openai-compatible",
                model=ModelConfig(base_url="https://judge.example/v1", model="fixture-judge"),
            ),
            exact,
        )
    return JobManifest(
        spec=JobSpec(
            dataset="synthetic-fixture",
            dataset_version="1",
            split="development",
            provenance="Constructed offline fixture; not an official benchmark result.",
            samples=tuple(
                Sample(
                    external_task_id=f"sample-{i}", question="What is 6 * 7?", expected_answer="42"
                )
                for i in range(samples)
            ),
            rollouts=rollouts,
            ks=tuple(range(1, rollouts + 1)),
        ),
        actor_config_json=json.dumps(
            {
                "kind": "synthetic",
                "run": to_data(context.config),
                "model_id": context.model_id,
                "model_version": context.model_version,
                "prompt_version": context.prompt_version,
                "adapters": {},
            }
        ),
        judges=judges,
        judge_versions=tuple(judge.version for judge in judges),
    )


def state_for(man: JobManifest, outcomes: tuple[int | str, ...]) -> JobState:
    records: list[RolloutRecord] = []
    for index, outcome in enumerate(outcomes):
        sample_index, rollout_index = divmod(index, man.spec.rollouts)
        run_id = man.run_id(sample_index, rollout_index)
        status = (
            outcome
            if outcome in {"pending", "running", "recovery_blocked", "failed"}
            else "completed"
        )
        result: RolloutResult | None = None
        if status == "completed":
            result = RolloutResult(
                run_id=run_id,
                status=RunStatus.COMPLETED,
                steps=1,
                tool_executions=0,
                final_answer=FinalAnswer(text="42" if outcome != 0 else "43"),
                final_commit_event_id=uuid5(run_id, "final-commit"),
            )
        elif status == "failed":
            result = RolloutResult(
                run_id=run_id,
                status=RunStatus.FAILED,
                steps=1,
                tool_executions=0,
                error=Failure(code=ErrorCode.MODEL_ERROR, message="Fixture failure"),
            )
        record = RolloutRecord(
            sample_index=sample_index,
            rollout_index=rollout_index,
            run_id=run_id,
            status=str(status),
            result=result,
        )
        judged: tuple[JudgeOutcome | None, ...] = ()
        if type(outcome) is int:
            judged = (JudgeOutcome(status="scored", score=outcome),)
        elif outcome == "fallback":
            judged = (JudgeOutcome(status="invalid"), JudgeOutcome(status="scored", score=1))
        elif outcome == "judging":
            judged = (None,)
        elif outcome in {"invalid", "cancelled", "interrupted"}:
            judged = (JudgeOutcome(status=str(outcome)),)
        if judged:
            request_hash = digest(to_json(judge_request(man, record)))
            record = replace(
                record,
                attempts=tuple(
                    JudgeAttempt(
                        attempt_id=uuid5(run_id, f"judge/{j}"),
                        judge_index=j,
                        request_sha256=request_hash,
                        outcome=value,
                    )
                    for j, value in enumerate(judged)
                ),
            )
        records.append(record)
    return JobState(
        job_id=man.job_id,
        target=StoreIdentity(store_id=uuid4(), generation=uuid4()),
        revision=7,
        records=tuple(records),
    )


def test_metrics_do_not_convert_unknown_outcomes_into_incorrect_answers() -> None:
    man = manifest(samples=4)
    state = state_for(man, ("pending", "running", "recovery_blocked", "failed"))
    report = metrics(man, state)
    assert report["rollout_status"] == {
        "pending": 1,
        "running": 1,
        "recovery_blocked": 1,
        "completed": 0,
        "failed": 1,
    }
    assert report["requested_rollouts"] == 4
    assert report["scored_rollouts"] == report["score_0"] == report["score_1"] == 0
    assert report["rollout_accuracy"] is None
    assert report["score_coverage"] == 0
    assert report["prefix_metrics"] == [
        {
            "k": 1,
            "requested_samples": 4,
            "eligible_samples": 0,
            "coverage": 0.0,
            "passed_samples": 0,
            "scored_rollouts": 0,
            "pass_at_k": None,
            "average_at_k": None,
        }
    ]


def test_valid_zero_scores_have_a_real_denominator() -> None:
    man = manifest()
    report = metrics(man, state_for(man, (0,)))
    assert report["score_0"] == report["scored_rollouts"] == 1
    assert report["rollout_accuracy"] == 0.0
    prefixes = report["prefix_metrics"]
    assert isinstance(prefixes, list)
    assert prefixes[0]["pass_at_k"] == prefixes[0]["average_at_k"] == 0.0
    assert prefixes[0]["eligible_samples"] == 1


def test_prefixes_do_not_fill_holes_with_later_successes() -> None:
    man = manifest(samples=3, rollouts=4)
    state = state_for(man, (1, 0, 0, 1, 0, "failed", 1, 1, "pending", 1, 1, 1))
    report = metrics(man, state)
    assert report["requested_samples"] == 3
    assert report["requested_rollouts"] == 12
    assert report["scored_rollouts"] == 10
    assert report["score_0"] == 3 and report["score_1"] == 7
    assert report["rollout_accuracy"] == 0.7
    prefixes = report["prefix_metrics"]
    assert isinstance(prefixes, list)
    assert [row["eligible_samples"] for row in prefixes] == [2, 1, 1, 1]
    assert [row["pass_at_k"] for row in prefixes] == [0.5, 1.0, 1.0, 1.0]
    assert [row["average_at_k"] for row in prefixes] == [0.5, 0.5, 1 / 3, 0.5]
    assert [row["coverage"] for row in prefixes] == [2 / 3, 1 / 3, 1 / 3, 1 / 3]


def test_judge_failure_and_in_progress_categories_remain_separate() -> None:
    man = manifest(samples=7)
    report = metrics(
        man, state_for(man, (0, 1, "judging", "invalid", "cancelled", "interrupted", "completed"))
    )
    categories = report["evaluation_status"]
    assert isinstance(categories, dict)
    assert categories["scored"] == 2
    for category in ("judging", "judge_failed", "judge_cancelled", "judge_interrupted", "unjudged"):
        assert categories[category] == 1
    assert sum(categories.values()) == 7
    assert report["rollout_accuracy"] == 0.5


@pytest.mark.parametrize("missing_gt", [False, True])
def test_missing_ground_truth_and_disabled_judge_are_not_scores(missing_gt: bool) -> None:
    man = manifest()
    if missing_gt:
        man = replace(
            man,
            spec=replace(man.spec, samples=(replace(man.spec.samples[0], expected_answer=None),)),
        )
    else:
        man = replace(man, judges=(), judge_versions=())
    report = metrics(man, state_for(man, ("completed",)))
    categories = report["evaluation_status"]
    assert isinstance(categories, dict)
    assert categories["missing_ground_truth" if missing_gt else "not_configured"] == 1
    assert report["scored_rollouts"] == 0


def test_primary_fallback_and_exact_baseline_sources_are_explicit() -> None:
    man = manifest(samples=3, fallback=True)
    report = metrics(man, state_for(man, (0, "fallback", "invalid")))
    sources = report["score_sources"]
    assert isinstance(sources, list)
    assert [(row["kind"], row["fallback"], row["scored"]) for row in sources] == [
        ("openai-compatible", False, 1),
        ("exact", True, 1),
    ]
    assert sources[0]["score_0"] == sources[1]["score_1"] == 1
    assert "not objective truth" in str(report["assessment_notice"])
    assert "literal comparison baseline" in str(report["assessment_notice"])
    assert report["rollout_accuracy"] == 0.5


def test_out_of_order_or_wrong_identity_snapshots_are_rejected() -> None:
    man = manifest(samples=2)
    state = state_for(man, (1, 0))
    with pytest.raises(ContractError):
        metrics(man, replace(state, records=tuple(reversed(state.records))))
    with pytest.raises(ContractError):
        metrics(man, replace(state, job_id=uuid4()))
    with pytest.raises(ContractError):
        metrics(man, replace(state, records=state.records[:1]))


def test_export_round_trip_is_immutable_and_discloses_gt(tmp_path: Path) -> None:
    man = manifest()
    state = state_for(man, (1,))
    path = tmp_path / "requested-directory" / "report.json"
    assert write_export(path, man, state) == path
    before = path.read_bytes()
    assert write_export(path, man, state) == path
    assert path.read_bytes() == before
    assert read_export(path) == (man, state)
    document = json.loads(before)
    assert document["contains_ground_truth"] is True
    assert "expected answers" in document["sensitivity_notice"]
    assert "Never use this export" in document["read_only_notice"]
    assert document["state"]["target"] is not None
    assert document["manifest"]["spec"]["samples"][0]["expected_answer"] == "42"
    assert not list(path.parent.glob(".evaluation-*.tmp"))
    with pytest.raises(ContractError):
        write_export(path, man, replace(state, revision=state.revision + 1))
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "change", ["hash", "metric", "boolean", "extra", "version", "gt", "notice", "state", "manifest"]
)
def test_export_rejects_tampering(tmp_path: Path, change: str) -> None:
    man = manifest()
    state = state_for(man, (1,))
    path = write_export(tmp_path / "report.json", man, state)
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if change == "hash":
        document["state_sha256"] = "0" * 64
    elif change == "metric":
        document["metrics"]["rollout_accuracy"] = 0
    elif change == "boolean":
        document["metrics"]["scored_rollouts"] = True
    elif change == "extra":
        document["additional"] = "unknown"
    elif change == "version":
        document["schema_version"] = "insrc.evaluation-export/v99"
    elif change == "gt":
        document["contains_ground_truth"] = False
    elif change == "notice":
        document["read_only_notice"] = "Restorable"
    elif change == "state":
        document["state"]["records"][0]["result"]["final_answer"]["text"] = "uncommitted"
    else:
        document["manifest"]["spec"]["samples"][0]["question"] = "Changed question"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ContractError):
        read_export(path)


@pytest.mark.parametrize("data", [b"{", b"[]", b"\xff", b'{"type":1,"type":2}'])
def test_partial_invalid_or_duplicate_key_documents_fail(tmp_path: Path, data: bytes) -> None:
    path = tmp_path / "report.json"
    path.write_bytes(data)
    with pytest.raises(ContractError):
        read_export(path)


def test_prepublication_failure_leaves_no_destination_or_temporary_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    man = manifest()
    state = state_for(man, ("pending",))

    def fail_link(source: Path, destination: Path) -> None:
        assert source.read_bytes()
        assert not destination.exists()
        raise OSError("fixture publication failure")

    monkeypatch.setattr(os, "link", fail_link)
    with pytest.raises(OSError, match="fixture publication"):
        write_export(tmp_path / "report.json", man, state)
    assert list(tmp_path.iterdir()) == []


def test_racing_identical_publisher_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    man = manifest()
    state = state_for(man, ("pending",))

    def race_link(source: Path, destination: Path) -> None:
        destination.write_bytes(source.read_bytes())
        raise FileExistsError("fixture race")

    monkeypatch.setattr(os, "link", race_link)
    path = write_export(tmp_path / "report.json", man, state)
    assert read_export(path) == (man, state)
    assert not list(tmp_path.glob(".evaluation-*.tmp"))


def test_export_parsing_and_publication_are_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    man = manifest()
    state = state_for(man, ("pending",))
    path = write_export(tmp_path / "report.json", man, state)
    monkeypatch.setattr(export, "MAX_EXPORT_BYTES", 64)
    with pytest.raises(ContractError, match="byte limit"):
        read_export(path)
    with pytest.raises(ContractError, match="byte limit"):
        write_export(tmp_path / "other.json", man, state)
    assert not (tmp_path / "other.json").exists()


def test_parent_traversal_paths_are_rejected(tmp_path: Path) -> None:
    man = manifest()
    state = state_for(man, ("pending",))
    path = tmp_path / "subdirectory" / ".." / "report.json"
    with pytest.raises(StoreError, match="unsafe_root"):
        write_export(path, man, state)


def test_reparse_point_is_rejected_without_opening_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "reparse.json"
    path.write_bytes(b"original")
    original = Path.lstat

    class ReparseStat:
        st_file_attributes = 0x400
        st_mode = stat.S_IFREG

    def fake_lstat(self: Path) -> Any:
        return ReparseStat() if self == path else original(self)

    monkeypatch.setattr(Path, "lstat", fake_lstat)
    with pytest.raises(StoreError, match="unsafe_root"):
        read_export(path)
    man = manifest()
    with pytest.raises(StoreError, match="unsafe_root"):
        write_export(path, man, state_for(man, ("pending",)))
    assert path.read_bytes() == b"original"


@pytest.mark.skipif(
    os.name == "nt", reason="Windows symlink privilege is not required for this suite"
)
def test_symlink_files_and_parents_are_rejected(tmp_path: Path) -> None:
    man = manifest()
    state = state_for(man, ("pending",))
    target = write_export(tmp_path / "report.json", man, state)
    link = tmp_path / "linked.json"
    link.symlink_to(target)
    with pytest.raises(StoreError, match="unsafe_root"):
        read_export(link)
    directory = tmp_path / "directory"
    directory.mkdir()
    parent_link = tmp_path / "linked-directory"
    parent_link.symlink_to(directory, target_is_directory=True)
    with pytest.raises(StoreError, match="unsafe_root"):
        write_export(parent_link / "report.json", man, state)


@pytest.mark.parametrize("name", ["CON", "NUL.json", "aux/report.json"])
def test_export_rejects_reserved_devices_before_open(
    tmp_path: Path, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("Device path must not be opened")

    monkeypatch.setattr(Path, "open", forbidden)
    man = manifest()
    state = state_for(man, ("pending",))
    with pytest.raises(ContractError, match="Reserved"):
        write_export(tmp_path / name, man, state)
    with pytest.raises(ContractError, match="Reserved"):
        read_export(tmp_path / name)
