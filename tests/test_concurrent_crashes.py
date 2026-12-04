"""Actual process termination with multiple externally entered actor or judge calls."""

import asyncio
import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.evaluation.concurrent import ConcurrentJob
from insrc.evaluation.contracts import evaluation_status
from insrc.evaluation.pool import BoundedPool
from insrc.evaluation.store import JobStore
from tests.concurrent_crash_worker import (
    CountingJudge,
    TwoCalls,
    crash_factory,
    crash_manifest,
)

WORKER = Path(__file__).with_name("concurrent_crash_worker.py")


def calls(root: Path) -> Counter[tuple[str, str]]:
    return Counter(
        (entry["run_id"], entry["role"])
        for line in (root / "calls.jsonl").read_text(encoding="utf-8").splitlines()
        for entry in (json.loads(line),)
    )


def terminate_at_two_live_calls(root: Path, phase: str) -> None:
    process = subprocess.Popen(
        [sys.executable, "-m", "tests.concurrent_crash_worker", str(root), phase],
        cwd=WORKER.parent.parent,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    try:
        assert process.stdout is not None
        with ThreadPoolExecutor(max_workers=1) as executor:
            line = executor.submit(process.stdout.readline)
            try:
                boundary = line.result(timeout=20).strip()
            finally:
                process.kill()
                process.wait(timeout=10)
        _, error = process.communicate(timeout=10)
        assert boundary == "READY", error
        assert process.returncode != 0
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=10)


@pytest.mark.parametrize("phase", ["actor", "judge", "canonical"])
def test_multi_run_crash_recovery_does_not_repeat_uncertain_or_finished_work(
    tmp_path: Path, phase: str
) -> None:
    terminate_at_two_live_calls(tmp_path, phase)
    manifest = crash_manifest()
    before = calls(tmp_path)
    first_ids = [str(manifest.run_id(i, 0)) for i in range(2)]
    assert all(before[(run_id, "actor")] == 1 for run_id in first_ids)
    assert all(before[(run_id, "judge")] == int(phase == "judge") for run_id in first_ids)
    assert not any(run_id == str(manifest.run_id(2, 0)) for run_id, _ in before)

    async def resume() -> None:
        with (
            RuntimeStore(tmp_path / "runtime", StoreLimits.fake(), max_active_runs=2) as runtime,
            JobStore(tmp_path, runtime.identity) as job,
        ):
            assert job.manifest == manifest
            assert job.state.records[2].status == "pending"
            if phase == "canonical":
                assert job.state.records[0].result is None
                assert runtime.state(manifest.run_id(0, 0), rebuild=True).result is not None
            elif phase == "judge":
                assert all(record.attempts[0].outcome is None for record in job.state.records[:2])
            else:
                assert all(record.result is None for record in job.state.records[:2])
            barrier, ledger = TwoCalls(manifest, None), tmp_path / "calls.jsonl"
            async with BoundedPool(manifest.schedule) as pool:
                service = ConcurrentJob(
                    job,
                    runtime,
                    crash_factory(runtime, ledger, barrier),
                    tuple(CountingJudge(config, ledger, barrier) for config in manifest.judges),
                    pool=pool,
                )
                await service.run(resume=True)
                settled_state, settled_calls = job.state, calls(tmp_path)
                assert all(settled_calls[(run_id, "actor")] == 1 for run_id in first_ids)
                assert job.state.records[2].score == 1
                if phase == "judge":
                    assert all(
                        evaluation_status(manifest, record) == "judge_interrupted"
                        and len(record.attempts) == 1
                        for record in job.state.records[:2]
                    )
                    assert all(settled_calls[(run_id, "judge")] == 1 for run_id in first_ids)
                elif phase == "actor":
                    assert all(record.status == "failed" for record in job.state.records[:2])
                    assert all(settled_calls[(run_id, "judge")] == 0 for run_id in first_ids)
                else:
                    assert job.state.records[0].score == 1
                    assert job.state.records[1].status == "failed"
                    assert settled_calls[(first_ids[0], "judge")] == 1
                    assert settled_calls[(first_ids[1], "judge")] == 0
                for record in job.state.records:
                    canonical = runtime.state(record.run_id, rebuild=True)
                    assert canonical.result == record.result
                await service.run(resume=True)
                assert job.state == settled_state
                assert calls(tmp_path) == settled_calls
                assert (
                    sum(count for (_, role), count in settled_calls.items() if role == "actor") == 3
                )

    asyncio.run(resume())
