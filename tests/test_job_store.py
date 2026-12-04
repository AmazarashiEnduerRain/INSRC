"""Job storage integrity, immutable judgments, and durable cancellation boundaries."""

import asyncio
import shutil
import sqlite3
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4, uuid5

import pytest

from insrc.adapters.fakes import Reply, ScriptedModel
from insrc.demo import demo_context
from insrc.domain.codec import ContractError
from insrc.domain.contracts import (
    ActionProposal,
    FinalAnswer,
    ModelRequested,
    RunContext,
    StateSnapshot,
)
from insrc.durable.contracts import StoreIdentity
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreError, StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.evaluation.judge import JudgeConfig, JudgeOutcome, JudgeRequest
from insrc.evaluation.scheduler import ActorInput, RuntimeFactory, SerialJob
from insrc.evaluation.store import JobStore
from tests.test_evaluation_export import manifest, state_for


def target() -> StoreIdentity:
    return StoreIdentity(store_id=uuid4(), generation=uuid4())


@pytest.mark.parametrize(
    "ddl",
    [
        "CREATE TABLE sqlitex_extra (x INTEGER)",
        "CREATE VIEW sqlitex_extra AS SELECT version FROM job",
        "CREATE TRIGGER sqlitex_trigger AFTER UPDATE ON job BEGIN UPDATE job SET version=999 WHERE singleton=1; END",
        "CREATE TABLE unexpected (x INTEGER)",
    ],
)
def test_unknown_schema_objects_cannot_hide_behind_sqlite_like_names(
    tmp_path: Path, ddl: str
) -> None:
    identity, man = target(), manifest()
    with JobStore(tmp_path, identity, man):
        pass
    with sqlite3.connect(tmp_path / "job.sqlite") as connection:
        connection.execute(ddl)
    with pytest.raises(ContractError, match="schema"):
        JobStore(tmp_path, identity, man)
    with sqlite3.connect(tmp_path / "job.sqlite") as connection:
        assert connection.execute("SELECT version FROM job").fetchone() == (1,)


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE job SET manifest_hash='altered'",
        "UPDATE job SET snapshot_hash='altered'",
        "UPDATE job SET version=999",
        "DELETE FROM job",
    ],
)
def test_job_database_rejects_corruption_and_unsupported_versions(
    tmp_path: Path, statement: str
) -> None:
    identity = target()
    with JobStore(tmp_path, identity, manifest()):
        pass
    with sqlite3.connect(tmp_path / "job.sqlite") as connection:
        connection.execute(statement)
    with pytest.raises(ContractError):
        JobStore(tmp_path, identity)


def test_existing_job_rejects_manifest_and_generation_changes(tmp_path: Path) -> None:
    identity, man = target(), manifest()
    with JobStore(tmp_path, identity, man):
        pass
    changed = replace(man, spec=replace(man.spec, revision="2"))
    with pytest.raises(ContractError, match="changed"):
        JobStore(tmp_path, identity, changed)
    with pytest.raises(ContractError, match="generation"):
        JobStore(tmp_path, replace(identity, generation=uuid4()), man)
    with JobStore(tmp_path, identity, man) as reopened:
        assert reopened.state.revision == 0


def test_incomplete_job_requires_an_explicit_manifest(tmp_path: Path) -> None:
    (tmp_path / "job.sqlite").touch()
    with pytest.raises(ContractError, match="Incomplete"):
        JobStore(tmp_path, target())


def test_snapshot_and_disk_budgets_fail_before_changing_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity, man = target(), manifest()
    with JobStore(tmp_path, identity, man) as job:
        before = job.state
        with monkeypatch.context() as patch:
            patch.setattr("insrc.evaluation.store.MAX_DOCUMENT", 64)
            with pytest.raises(ContractError, match="snapshot byte limit"):
                job.cancel()
        assert job.state == before and not job.poisoned
        with monkeypatch.context() as patch:
            patch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=1))
            with pytest.raises(StoreError, match="job_disk_budget"):
                job.cancel()
        assert job.state == before and not job.poisoned
    with JobStore(tmp_path, identity, man) as reopened:
        assert reopened.state == before
        reopened.cancel()
        assert reopened.state.cancelled


def test_job_refuses_to_replace_canonical_result_or_committed_score(tmp_path: Path) -> None:
    man = manifest()
    completed = state_for(man, (1,))
    with JobStore(tmp_path, completed.target, man) as job:
        record = completed.records[0]
        job.update(0, record)
        revision = job.state.revision
        job.update(0, record)
        assert job.state.revision == revision
        assert record.result is not None
        with pytest.raises(ContractError, match="Canonical result"):
            job.update(
                0,
                replace(record, result=replace(record.result, final_answer=FinalAnswer(text="43"))),
            )
        with pytest.raises(ContractError, match="Cannot erase"):
            job.update(0, replace(record, attempts=()))
        attempt = record.attempts[0]
        with pytest.raises(ContractError, match="Cannot overwrite"):
            job.update(
                0,
                replace(
                    record,
                    attempts=(replace(attempt, outcome=JudgeOutcome(status="scored", score=0)),),
                ),
            )
        assert job.state.records[0] == record


class CountJudge:
    def __init__(
        self, config: JudgeConfig, outcome: JudgeOutcome, callback: Callable[[], None] | None = None
    ) -> None:
        self.config, self.outcome, self.callback = config, outcome, callback
        self.calls = 0

    async def judge(self, request: JudgeRequest) -> JudgeOutcome:
        self.calls += 1
        if self.callback is not None:
            self.callback()
        return self.outcome


class CancelModel(ScriptedModel):
    def __init__(self, callback: Callable[[], None] | None = None) -> None:
        super().__init__((Reply(text="<answer>42</answer>"),))
        self.callback = callback

    async def propose(
        self, context: RunContext, state: StateSnapshot, request: ModelRequested
    ) -> ActionProposal:
        if self.callback is not None:
            self.callback()
        return await super().propose(context, state, request)


def factory(runtime: RuntimeStore, model: ScriptedModel) -> RuntimeFactory:
    template, tools = demo_context(), DurableFakeTools(runtime)

    def create(item: ActorInput, existing: RunContext | None) -> DurableRollout:
        context = existing or replace(
            template,
            run_id=item.run_id,
            external_task_id=item.external_task_id,
            input=replace(
                template.input, message_id=uuid5(item.run_id, "message"), text=item.question
            ),
        )
        return DurableRollout(context, runtime, model, tools)

    return create


def test_durable_cancel_during_actor_defers_primary_until_explicit_resume(tmp_path: Path) -> None:
    async def scenario() -> None:
        man = manifest()
        with RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime:
            with JobStore(tmp_path, runtime.identity, man) as job:
                model = CancelModel(job.cancel)
                judge = CountJudge(man.judges[0], JudgeOutcome(status="scored", score=1))
                service = SerialJob(job, runtime, factory(runtime, model), (judge,))
                await service.run()
                assert job.state.cancelled
                assert job.state.records[0].status == "completed"
                assert judge.calls == 0 and not job.state.records[0].attempts
                await service.run()
                assert judge.calls == 0
                await service.run(resume=True)
                assert model.calls == judge.calls == 1
                assert job.state.records[0].score == 1
                assert not job.state.cancelled

    asyncio.run(scenario())


def test_durable_cancel_during_primary_defers_fallback_until_resume(tmp_path: Path) -> None:
    async def scenario() -> None:
        man = manifest(fallback=True)
        with RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime:
            with JobStore(tmp_path, runtime.identity, man) as job:
                model = CancelModel()
                primary = CountJudge(man.judges[0], JudgeOutcome(status="invalid"), job.cancel)
                fallback = CountJudge(man.judges[1], JudgeOutcome(status="scored", score=1))
                service = SerialJob(job, runtime, factory(runtime, model), (primary, fallback))
                await service.run()
                assert job.state.cancelled and fallback.calls == 0
                assert len(job.state.records[0].attempts) == 1
                assert [record.score for record in job.state.records] == [None]
                await service.run(resume=True)
                assert primary.calls == fallback.calls == model.calls == 1
                assert job.state.records[0].score == 1
                assert not job.state.cancelled

    asyncio.run(scenario())
