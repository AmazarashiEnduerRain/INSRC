"""C4 uses the formal workflow/experiment paths and preserves fixed evaluation evidence."""

import asyncio
import json
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from insrc.durable.storage_support import StoreError
from insrc.experiments.application import run_experiment
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import artifact_body
from insrc.learning.generation import TextReply
from insrc.learning.store import LearningStore
from insrc.workflow.application import WorkflowSession, run_workflow
from insrc.workflow.config import load_workflow_config
from insrc.workflow.fixtures import QUESTION, WorkflowFixtureGateway
from tests.experiment_helpers import fixture_config, prepared_shard


def config_file(tmp_path: Path, *, retry: bool = True, rewrite: bool = False) -> Path:
    path = fixture_config(tmp_path)
    additions = f'\n[reading]\nmode="raw"\ndecompose=true\nrewrite={str(rewrite).lower()}\n'
    if retry:
        additions += "\n[learning_retry]\ninitial_delay_seconds=0\nmax_delay_seconds=0\n"
    path.write_text(path.read_text() + additions, encoding="utf-8")
    return path


def request_file(root: Path, name: str, action: str, operation: UUID, **fields: Any) -> Path:
    path = root / (name + ".json")
    path.write_text(
        json.dumps(
            {
                "schema_version": "insrc.workflow-request/v1",
                "operation_id": str(operation),
                "action": action,
                **fields,
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("retry", [False, True])
def test_formal_train_scored_evaluation_and_report_preserve_epoch_and_usage(
    tmp_path: Path,
    retry: bool,
) -> None:
    config = config_file(tmp_path, retry=retry)
    shards = (
        prepared_shard(tmp_path, "train", ("train/0",)),
        prepared_shard(tmp_path, "eval", ("test/0",), role="evaluation"),
    )
    judge = tmp_path / "judge.toml"
    judge.write_text('[primary]\nkind="exact"\n', encoding="utf-8")
    root = tmp_path / "store"
    trained = asyncio.run(run_experiment(root, config, shards))
    assert trained["status"] == "ready"
    scored = asyncio.run(
        run_experiment(
            root,
            config,
            shards,
            phase="evaluate-scored",
            resume=True,
            judge_config_path=judge,
        )
    )
    assert scored["status"] == "completed"
    assert scored["metrics"]["requested"] == scored["metrics"]["scored"] == 1
    assert scored["metrics"]["correct"] == 1
    assert scored["usage"]["usage_version"] == f"experiment-observed-usage/v{2 if retry else 1}"
    assert scored["usage"]["external_network_calls"] == 0
    assert ("physical_attempts" in scored["usage"]["totals"]) is retry
    for phase in ("report", "evaluate-scored"):
        cached = asyncio.run(
            run_experiment(
                root,
                config,
                shards,
                phase=phase,
                resume=True,
                judge_config_path=judge,
            )
        )
        assert cached["report_id"] == scored["report_id"]
        assert cached["epoch_id"] == scored["epoch_id"]
        assert cached["usage"] == scored["usage"] and not any(cached["calls_this_process"].values())


def test_unknown_reading_defers_actor_until_explicit_same_task_authorization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = config_file(tmp_path)
    operation = uuid4()
    request = request_file(
        tmp_path, "infer", "infer", operation, question=QUESTION, external_task_id="unknown-reading"
    )
    root = tmp_path / "store"
    original = WorkflowFixtureGateway.generate
    calls = 0

    async def interrupted(self: WorkflowFixtureGateway, step: str, inputs_json: str) -> TextReply:
        nonlocal calls
        if step == "decompose":
            calls += 1
            if calls == 1:
                self.calls.append(step)
                return TextReply(status="unknown", error_code="timeout", may_have_been_sent=True)
        return await original(self, step, inputs_json)

    monkeypatch.setattr(WorkflowFixtureGateway, "generate", interrupted)
    first = asyncio.run(run_workflow(root, config, request))
    assert first["status"] == "deferred" and first["result"]["stage"] == "reading"
    assert first["calls_this_process"]["actor"] == 0 and calls == 1
    tasks = first["learning_recovery"]["tasks"]
    assert len(tasks) == 1 and tasks[0]["kind"] == "generation"
    assert tasks[0]["authorization_recorded"] is False
    pending = tasks[0]

    async def inspect() -> str:
        async with WorkflowSession(root, load_workflow_config(config)) as session:
            with pytest.raises(StoreError, match="run_not_found"):
                session.runtime.state(operation)
            attempt = session.learning.attempt(UUID(pending["parent_attempt_id"]))
            assert attempt is not None and attempt.outcome_artifact_id is not None
            outcome = session.learning.artifact(attempt.outcome_artifact_id)
            assert artifact_body(outcome)["status"] == "unknown"
            return outcome.artifact_id

    unknown_id = asyncio.run(inspect())
    unapproved = asyncio.run(run_workflow(root, config, request, resume=True))
    assert unapproved["status"] == "deferred" and calls == 1
    authorization = request_file(
        tmp_path,
        "authorize",
        "authorize-learning-retry",
        uuid4(),
        kind="generation",
        logical_operation_id=pending["logical_operation_id"],
        parent_attempt_id=pending["parent_attempt_id"],
        reason="Explicitly retry the stopped fixture call.",
    )
    approved = asyncio.run(run_workflow(root, config, authorization))
    assert approved["status"] == "completed" and calls == 1
    assert approved["result"]["body"]["parent_attempt_id"] == pending["parent_attempt_id"]
    completed = asyncio.run(run_workflow(root, config, request, resume=True))
    assert completed["status"] == "completed" and completed["result"]["answer"] == "42"
    assert calls == 2 and completed["calls_this_process"]["actor"] == 2
    with (
        KnowledgeStore(root / "knowledge") as knowledge,
        LearningStore(root / "learning", knowledge.store_id) as learning,
    ):
        assert artifact_body(learning.artifact(unknown_id))["status"] == "unknown"
        requests = [
            artifact_body(learning.artifact(attempt.request_artifact_id))
            for attempt in learning.attempts()
        ]
        matching = [
            body
            for body in requests
            if body.get("logical_operation_id") == pending["logical_operation_id"]
        ]
        assert [body["attempt_index"] for body in matching] == [0, 1]
        assert matching[0]["scope_ids"] == matching[1]["scope_ids"]
    again = asyncio.run(run_workflow(root, config, request, resume=True))
    assert again["status"] == "completed" and not any(again["calls_this_process"].values())
    assert calls == 2


@pytest.mark.parametrize("retry, expected", [(False, 1), (True, 2)])
def test_reading_format_retry_is_opt_in_and_keeps_legacy_raw_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retry: bool,
    expected: int,
) -> None:
    config = config_file(tmp_path, retry=retry)
    request = request_file(
        tmp_path, "infer", "infer", uuid4(), question=QUESTION, external_task_id="format-reading"
    )
    original = WorkflowFixtureGateway.generate
    calls = 0

    async def malformed(self: WorkflowFixtureGateway, step: str, inputs_json: str) -> TextReply:
        nonlocal calls
        if step == "decompose":
            calls += 1
            if calls == 1:
                return TextReply(
                    status="succeeded", text="Malformed JSON.", may_have_been_sent=True
                )
        return await original(self, step, inputs_json)

    monkeypatch.setattr(WorkflowFixtureGateway, "generate", malformed)
    result = asyncio.run(run_workflow(tmp_path / "store", config, request))
    assert result["status"] == "completed" and result["result"]["answer"] == "42"
    assert calls == expected
    decisions = result["result"]["reading"]["decisions"]
    decomposition = [row for row in decisions if row["stage"] == "decompose"]
    assert decomposition[0]["status"] == ("succeeded" if retry else "failed_raw_query")


def test_well_formed_foreign_rewrite_source_is_rejected_without_automatic_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = config_file(tmp_path, rewrite=True)
    shards = (
        prepared_shard(tmp_path, "train", ("train/0",)),
        prepared_shard(tmp_path, "eval", ("test/0",), role="evaluation"),
    )
    root = tmp_path / "store"
    assert asyncio.run(run_experiment(root, config, shards))["status"] == "ready"
    original = WorkflowFixtureGateway.generate
    calls = 0

    async def foreign(self: WorkflowFixtureGateway, step: str, inputs_json: str) -> TextReply:
        nonlocal calls
        if step == "rewrite":
            calls += 1
            self.calls.append(step)
            return TextReply(
                status="succeeded", text=json.dumps({str(uuid4()): "Unsupported guidance"})
            )
        return await original(self, step, inputs_json)

    monkeypatch.setattr(WorkflowFixtureGateway, "generate", foreign)
    evaluated = asyncio.run(run_experiment(root, config, shards, phase="evaluate", resume=True))
    assert evaluated["status"] == "completed" and calls == 1
    with (
        KnowledgeStore(root / "knowledge") as knowledge,
        LearningStore(root / "learning", knowledge.store_id) as learning,
    ):
        readings = [artifact_body(item) for item in learning.artifacts("reading")]
        failures = [
            decision
            for reading in readings
            for decision in reading["decisions"]
            if decision["stage"] == "rewrite" and decision["status"] != "succeeded"
        ]
        assert failures


def test_experiment_training_resumes_deferred_reading_after_explicit_decision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = config_file(tmp_path)
    shards = (prepared_shard(tmp_path, "train", ("train/0",)),)
    root = tmp_path / "store"
    original = WorkflowFixtureGateway.generate
    calls = 0

    async def interrupted(self: WorkflowFixtureGateway, step: str, inputs_json: str) -> TextReply:
        nonlocal calls
        if step == "decompose":
            calls += 1
            if calls == 1:
                return TextReply(status="unknown", error_code="timeout", may_have_been_sent=True)
        return await original(self, step, inputs_json)

    monkeypatch.setattr(WorkflowFixtureGateway, "generate", interrupted)
    first = asyncio.run(run_experiment(root, config, shards))
    assert first["status"] == "blocked" and first["blocked_stage"] == "rollout"
    with (
        KnowledgeStore(root / "knowledge") as knowledge,
        LearningStore(root / "learning", knowledge.store_id) as learning,
    ):
        steps = [artifact_body(learning.artifact(key)) for key in first["step_ids"]]
        assert len(steps) == 1 and steps[0]["terminal"] is False
        pending = steps[0]["learning_recovery"]["tasks"][0]
        assert not learning.artifacts("experiment-ready")
    second = asyncio.run(run_experiment(root, config, shards, resume=True))
    assert second["status"] == "blocked" and calls == 1
    authorization = request_file(
        tmp_path,
        "authorize",
        "authorize-learning-retry",
        uuid4(),
        kind=pending["kind"],
        logical_operation_id=pending["logical_operation_id"],
        parent_attempt_id=pending["parent_attempt_id"],
        reason="Explicit continuation of the training fixture.",
    )
    assert asyncio.run(run_workflow(root, config, authorization))["status"] == "completed"
    final = asyncio.run(run_experiment(root, config, shards, resume=True))
    assert final["status"] == "ready" and calls == 2
