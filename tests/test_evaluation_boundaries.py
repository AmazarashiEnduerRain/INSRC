"""Cross-store authority, crash/reopen and cancellation boundaries for serial jobs."""

import asyncio
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from insrc.adapters.openai_compatible import ModelConfig
from insrc.domain.codec import ContractError
from insrc.durable.storage_support import StoreError, StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.evaluation.contracts import ImageInput, evaluation_status
from insrc.evaluation.export import metrics
from insrc.evaluation.judge import JudgeConfig, JudgeOutcome, JudgeRequest, build_judge
from insrc.evaluation.scheduler import SerialJob, reconcile
from insrc.evaluation.store import JobStore
from tests.evaluation_crash_worker import (
    LedgerJudge,
    fixture_cancel_manifest,
    fixture_factory,
    fixture_manifest,
)

WORKER = Path(__file__).with_name("evaluation_crash_worker.py")


@pytest.mark.parametrize("path", ["CON", "NUL.png", "aux/image.png", "images/COM1.jpg", "lpt9"])
def test_input_image_paths_reject_windows_reserved_device_components(path: str) -> None:
    with pytest.raises(ContractError):
        ImageInput(path=path, sha256="0" * 64)


def calls(root: Path) -> Counter[str]:
    path = root / "calls.jsonl"
    return (
        Counter(json.loads(line)["role"] for line in path.read_text().splitlines())
        if path.exists()
        else Counter()
    )


def kill_at(root: Path, boundary: str, mode: str = "normal") -> None:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    with subprocess.Popen(
        [sys.executable, "-I", str(WORKER), str(root), boundary, mode],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=root,
        env=env,
    ) as child:
        assert child.stdout is not None
        with ThreadPoolExecutor(max_workers=1) as reader:
            waiting = reader.submit(child.stdout.readline)
            try:
                assert waiting.result(timeout=15).strip() == "READY"
                child.kill()
            finally:
                if child.poll() is None:
                    child.kill()
                _, error = child.communicate(timeout=5)
        assert child.returncode != 0 and not error


def test_cancel_outcome_and_job_stop_survive_process_kill_in_one_commit(tmp_path: Path) -> None:
    kill_at(tmp_path, "judge_finished", "cancelled")
    manifest = fixture_cancel_manifest()
    before = calls(tmp_path)
    assert before == {"actor": 2, "judge": 1}
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        JobStore(tmp_path, runtime.identity, manifest) as job,
    ):
        first = job.state.records[0]
        assert job.state.cancelled
        assert evaluation_status(manifest, first) == "judge_cancelled"
        assert job.state.records[1].status == "pending"
        service = SerialJob(
            job,
            runtime,
            fixture_factory(runtime, tmp_path / "calls.jsonl"),
            tuple(LedgerJudge(config, tmp_path / "calls.jsonl") for config in manifest.judges),
        )
        asyncio.run(service.run())
        assert job.state.cancelled and calls(tmp_path) == before
        assert job.state.records[0] == first and job.state.records[1].status == "pending"
        asyncio.run(service.run(resume=True))
        completed = job.state
        assert not completed.cancelled and completed.records[0] == first
        assert completed.records[1].score == 1
        assert calls(tmp_path) == {"actor": 4, "judge": 2}
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        JobStore(tmp_path, runtime.identity, manifest) as job,
    ):
        asyncio.run(
            SerialJob(
                job,
                runtime,
                fixture_factory(runtime, tmp_path / "calls.jsonl"),
                tuple(LedgerJudge(config, tmp_path / "calls.jsonl") for config in manifest.judges),
            ).run(resume=True)
        )
        assert job.state == completed and calls(tmp_path) == {"actor": 4, "judge": 2}


@pytest.mark.parametrize(
    "boundary", ["judge_started", "judge_returned", "judge_finished", "rollout_returned"]
)
def test_process_crash_preserves_canonical_result_without_repeating_work(
    tmp_path: Path, boundary: str
) -> None:
    kill_at(tmp_path, boundary)
    before = calls(tmp_path)
    manifest = fixture_manifest()
    for reopen in range(2):
        with (
            RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
            JobStore(tmp_path, runtime.identity, manifest) as job,
        ):
            canonical = runtime.state(manifest.run_id(0, 0), rebuild=True).result
            assert canonical is not None and canonical.final_answer is not None
            assert canonical.final_answer.text == "42"
            service = SerialJob(
                job,
                runtime,
                fixture_factory(runtime, tmp_path / "calls.jsonl"),
                tuple(LedgerJudge(config, tmp_path / "calls.jsonl") for config in manifest.judges),
            )
            asyncio.run(service.run(resume=True))
            record = job.state.records[0]
            assert record.result == canonical and len(record.attempts) == 1
            assert calls(tmp_path)["actor"] == before["actor"] == 2
            assert calls(tmp_path)["judge"] == int(boundary != "judge_started")
            if boundary in {"judge_started", "judge_returned"}:
                assert evaluation_status(manifest, record) == "judge_interrupted"
                assert record.score is None
            else:
                assert record.score == 1
            if reopen == 0:
                first_state, first_metrics = job.state, metrics(manifest, job.state)
            else:
                assert job.state == first_state and metrics(manifest, job.state) == first_metrics


def test_valid_zero_is_terminal_and_never_triggers_fallback(tmp_path: Path) -> None:
    manifest = fixture_manifest()
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        JobStore(tmp_path, runtime.identity, manifest) as job,
    ):
        judges = tuple(
            LedgerJudge(config, tmp_path / "calls.jsonl", score=0) for config in manifest.judges
        )
        service = SerialJob(
            job, runtime, fixture_factory(runtime, tmp_path / "calls.jsonl"), judges
        )
        asyncio.run(service.run())
        asyncio.run(service.run(resume=True))
        assert job.state.records[0].score == 0 and len(job.state.records[0].attempts) == 1
        assert calls(tmp_path)["judge"] == 1


class InjectedFailure(Exception):
    pass


@pytest.mark.parametrize("boundary", ["before_job_commit", "after_job_commit"])
def test_job_commit_failure_poison_requires_reopen_and_preserves_atomicity(
    tmp_path: Path, boundary: str
) -> None:
    def fault(actual: str) -> None:
        if actual == boundary:
            raise InjectedFailure(boundary)

    manifest = fixture_manifest()
    with RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime:
        with JobStore(tmp_path, runtime.identity, manifest, fault=fault) as job:
            with pytest.raises(InjectedFailure):
                job.update(0, replace(job.state.records[0], status="running"))
            with pytest.raises(StoreError, match="job_reopen_required"):
                job.cancel()
        with JobStore(tmp_path, runtime.identity, manifest) as reopened:
            assert reopened.state.records[0].status == (
                "running" if boundary == "after_job_commit" else "pending"
            )
            reconcile(reopened, runtime)


def test_factory_cannot_execute_or_score_against_a_foreign_runtime_store(tmp_path: Path) -> None:
    manifest = fixture_manifest()
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        RuntimeStore(tmp_path / "foreign", StoreLimits.fake()) as foreign,
        JobStore(tmp_path, runtime.identity, manifest) as job,
    ):
        service = SerialJob(
            job,
            runtime,
            fixture_factory(foreign, tmp_path / "calls.jsonl"),
            tuple(LedgerJudge(config, tmp_path / "calls.jsonl") for config in manifest.judges),
        )
        with pytest.raises(ContractError):
            asyncio.run(service.run())
        assert not calls(tmp_path)


def test_same_runtime_cannot_be_rescored_through_another_job_directory(tmp_path: Path) -> None:
    manifest = fixture_manifest()
    with RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime:
        with JobStore(tmp_path, runtime.identity, manifest) as first:
            asyncio.run(
                SerialJob(
                    first,
                    runtime,
                    fixture_factory(runtime, tmp_path / "calls.jsonl"),
                    tuple(
                        LedgerJudge(config, tmp_path / "calls.jsonl") for config in manifest.judges
                    ),
                ).run()
            )
            assert first.state.records[0].score == 1
        before = calls(tmp_path)
        with JobStore(tmp_path / "another-job", runtime.identity, manifest) as duplicate:
            with pytest.raises(ContractError):
                asyncio.run(
                    SerialJob(
                        duplicate,
                        runtime,
                        fixture_factory(runtime, tmp_path / "calls.jsonl"),
                        tuple(
                            LedgerJudge(config, tmp_path / "calls.jsonl")
                            for config in manifest.judges
                        ),
                    ).run()
                )
        assert calls(tmp_path) == before


def test_outer_judge_deadline_is_timeout_not_user_cancellation(tmp_path: Path) -> None:
    primary_config = JudgeConfig(
        kind="openai-compatible",
        timeout_seconds=0.02,
        model=ModelConfig(
            base_url="http://127.0.0.1:1/v1",
            model="judge-fixture",
            api_key_env=None,
            allow_loopback_http=True,
        ),
    )
    manifest = fixture_manifest((primary_config, JudgeConfig(kind="exact")))

    async def slow(_: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1)
        return httpx.Response(200, json={})

    primary = build_judge(primary_config, httpx.MockTransport(slow))
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        JobStore(tmp_path, runtime.identity, manifest) as job,
    ):
        service = SerialJob(
            job,
            runtime,
            fixture_factory(runtime, tmp_path / "calls.jsonl"),
            (primary, LedgerJudge(manifest.judges[1], tmp_path / "calls.jsonl")),
        )
        asyncio.run(service.run())
        assert not job.state.cancelled
        assert job.state.records[0].attempts[0].outcome is not None
        assert job.state.records[0].attempts[0].outcome.status == "timeout"
        assert job.state.records[0].score == 1


def test_same_job_duplicate_start_does_not_interrupt_live_judgment(tmp_path: Path) -> None:
    manifest = fixture_manifest((JudgeConfig(kind="exact"),))

    async def exercise(job: JobStore, runtime: RuntimeStore) -> None:
        entered, release = asyncio.Event(), asyncio.Event()

        class BlockingJudge(LedgerJudge):
            async def judge(self, request: JudgeRequest) -> JudgeOutcome:
                entered.set()
                await release.wait()
                return await super().judge(request)

        first = SerialJob(
            job,
            runtime,
            fixture_factory(runtime, tmp_path / "calls.jsonl"),
            (BlockingJudge(manifest.judges[0], tmp_path / "calls.jsonl"),),
        )
        second = SerialJob(
            job,
            runtime,
            fixture_factory(runtime, tmp_path / "calls.jsonl"),
            (LedgerJudge(manifest.judges[0], tmp_path / "calls.jsonl"),),
        )
        task = asyncio.create_task(first.run())
        await entered.wait()
        try:
            with pytest.raises(StoreError, match="job_active"):
                await second.run()
            assert job.state.records[0].attempts[0].outcome is None
        finally:
            release.set()
            await task

    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        JobStore(tmp_path, runtime.identity, manifest) as job,
    ):
        asyncio.run(exercise(job, runtime))
        assert job.state.records[0].score == 1 and calls(tmp_path)["judge"] == 1


def test_user_cancel_stops_job_and_resume_does_not_rejudge_cancelled_attempt(
    tmp_path: Path,
) -> None:
    primary_config = JudgeConfig(
        kind="openai-compatible",
        timeout_seconds=1.0,
        model=ModelConfig(
            base_url="http://127.0.0.1:1/v1",
            model="judge-fixture",
            api_key_env=None,
            allow_loopback_http=True,
        ),
    )
    manifest = fixture_manifest((primary_config, JudgeConfig(kind="exact")))
    manifest = replace(
        manifest,
        spec=replace(
            manifest.spec,
            samples=(
                manifest.spec.samples[0],
                replace(manifest.spec.samples[0], external_task_id="second"),
            ),
        ),
    )
    requests = 0

    async def exercise(job: JobStore, runtime: RuntimeStore) -> None:
        entered = asyncio.Event()

        async def handler(_: httpx.Request) -> httpx.Response:
            nonlocal requests
            requests += 1
            if requests == 1:
                entered.set()
                await asyncio.Event().wait()
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": '{"score":1,"explanation":"ok"}',
                            },
                        }
                    ]
                },
            )

        primary = build_judge(primary_config, httpx.MockTransport(handler))
        service = SerialJob(
            job,
            runtime,
            fixture_factory(runtime, tmp_path / "calls.jsonl"),
            (primary, LedgerJudge(manifest.judges[1], tmp_path / "calls.jsonl")),
        )
        task = asyncio.create_task(service.run())
        await entered.wait()
        task.cancel()
        await task
        assert job.state.cancelled and requests == 1
        assert evaluation_status(manifest, job.state.records[0]) == "judge_cancelled"
        assert job.state.records[1].status == "pending"
        await service.run()
        assert requests == 1
        await service.run(resume=True)

    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        JobStore(tmp_path, runtime.identity, manifest) as job,
    ):
        asyncio.run(exercise(job, runtime))
        assert not job.state.cancelled and requests == 2
        assert job.state.records[0].score is None and job.state.records[1].score == 1
        assert all(len(record.attempts) == 1 for record in job.state.records)
        assert calls(tmp_path)["judge"] == 0
