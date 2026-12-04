"""New knowledge creation is atomic; uncertain actor requests are never replayed."""

import json
import subprocess
import sys
from pathlib import Path
from uuid import UUID

import pytest

from insrc.durable.backup import audit
from insrc.durable.storage_support import StoreError, StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.learning.runtime import load_reading

WORKER = Path(__file__).with_name("learning_runtime_crash_worker.py")
RUN_ID = UUID("4d6a6512-1d98-4926-906c-6ec9f7661aa2")


def run_worker(root: Path, boundary: str, mode: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", str(WORKER), str(root), boundary, mode],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


@pytest.mark.parametrize("boundary", ["artifact_registered", "before_commit", "after_commit"])
def test_real_exit_reading_registration_is_all_or_none(tmp_path: Path, boundary: str) -> None:
    root = tmp_path / "runtime"
    child = run_worker(root, boundary, "bind")
    assert child.returncode == 77 and not child.stderr
    with RuntimeStore(root, StoreLimits.fake()) as store:
        if boundary == "after_commit":
            state = store.state(RUN_ID, rebuild=True)
            assert state.seq == 1 and state.reading is not None
            assert load_reading(store, state.context, state.reading).artifact.kind == "reading"
        else:
            with pytest.raises(StoreError, match="run_not_found"):
                store.state(RUN_ID)
            assert store.connection.execute("SELECT COUNT(*) FROM artifacts").fetchone() == (0,)
    restarted = run_worker(root, "none", "bind")
    assert restarted.returncode == 0 and json.loads(restarted.stdout) == {"seq": 1}
    assert not (tmp_path / "calls.jsonl").exists()
    with RuntimeStore(root, StoreLimits.fake()) as store:
        audit(store)


@pytest.mark.parametrize(
    "boundary,count", [("model_prepared", 0), ("model_returned", 1), ("proposal_stored", 1)]
)
def test_real_exit_conserves_exposure_and_does_not_resend(
    tmp_path: Path, boundary: str, count: int
) -> None:
    root = tmp_path / "runtime"
    child = run_worker(root, boundary, "runtime")
    assert child.returncode == 77 and not child.stderr
    restarted = run_worker(root, "none", "runtime")
    assert restarted.returncode == 0, restarted.stderr
    body = json.loads(restarted.stdout)
    assert body["status"] == ("completed" if boundary == "proposal_stored" else "failed")
    action = body["usage"]["actions"][0]
    assert action["status"] == ("exposed" if boundary == "proposal_stored" else "unknown")
    assert bool(action["exposed_ids"]) == (boundary == "proposal_stored")
    ledger = tmp_path / "calls.jsonl"
    assert (len(ledger.read_text().splitlines()) if ledger.exists() else 0) == count
