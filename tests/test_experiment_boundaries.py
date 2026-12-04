"""Invalid experiment invocations fail before store ownership or model work."""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from insrc.domain.codec import ContractError
from insrc.durable.storage_support import StoreError
from insrc.experiments.application import run_experiment
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import KnowledgeArtifact, artifact_body
from insrc.learning.generation import TextReply
from insrc.learning.store import LearningStore
from insrc.workflow.application import WorkflowSession
from insrc.workflow.fixtures import WorkflowFixtureGateway
from tests.experiment_helpers import fixture_config, prepared_shard


@pytest.mark.parametrize(
    "fields",
    [
        {"batch_index": -1},
        {"batch_index": 1},
        {"batch_index": True},
        {"from_attempt": 2},
        {"from_attempt": False},
        {"reason": " "},
        {"reason": "x" * 1025},
    ],
    ids=(
        "negative-batch",
        "missing-batch",
        "bool-batch",
        "attempt-limit",
        "bool-attempt",
        "blank-reason",
        "long-reason",
    ),
)
def test_resampling_dry_run_validates_decision_shape_without_opening_store(
    tmp_path: Path, fields: dict[str, Any]
) -> None:
    config = fixture_config(tmp_path)
    shard = prepared_shard(tmp_path, "train", ("sample",))
    arguments: dict[str, Any] = {"batch_index": 0, "from_attempt": 0, "reason": "Explicit retry."}
    arguments.update(fields)
    root = tmp_path / "experiment"
    with pytest.raises(ContractError):
        asyncio.run(
            run_experiment(
                root, config, (shard,), phase="resample", resume=True, dry_run=True, **arguments
            )
        )
    assert not root.exists()


@pytest.mark.parametrize("nested", [False, True])
def test_report_output_file_is_rejected_before_opening_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nested: bool
) -> None:
    config = fixture_config(tmp_path)
    shard = prepared_shard(tmp_path, "train", ("sample",))
    file = tmp_path / "not-a-directory"
    file.write_text("Keep existing content.")
    destination = file / "reports" if nested else file
    root = tmp_path / "experiment"

    async def unexpected(self: WorkflowSession) -> WorkflowSession:
        pytest.fail("Invalid output path must fail before opening stores or running models")

    monkeypatch.setattr(WorkflowSession, "__aenter__", unexpected)
    with pytest.raises((ContractError, StoreError, OSError)):
        asyncio.run(run_experiment(root, config, (shard,), output=destination))
    assert not root.exists()
    assert file.read_text() == "Keep existing content."


@pytest.mark.parametrize("kind", ["experiment-batch", "experiment-ready", "snapshot-result"])
@pytest.mark.parametrize("after_bind", [False, True])
def test_final_training_receipt_boundary_recovers_without_repeating_model_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, after_bind: bool
) -> None:
    config = fixture_config(tmp_path)
    shard = prepared_shard(tmp_path, "train", ("sample",))
    root = tmp_path / "experiment"
    original = LearningStore.bind
    interrupted = False

    def interrupt(self: LearningStore, *args: Any, **kwargs: Any) -> KnowledgeArtifact:
        nonlocal interrupted
        candidate = self.artifact(args[1])
        selected = candidate.kind == kind or (
            kind == "snapshot-result"
            and candidate.kind == "workflow-result"
            and artifact_body(candidate)["action"] == "snapshot"
        )
        if selected and not interrupted:
            interrupted = True
            if after_bind:
                original(self, *args, **kwargs)
            raise RuntimeError("Synthetic final receipt binding crash")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(LearningStore, "bind", interrupt)
    with pytest.raises(RuntimeError, match="Synthetic final receipt"):
        asyncio.run(run_experiment(root, config, (shard,)))
    assert interrupted

    def settled_calls() -> tuple[int, int, int]:
        with (
            KnowledgeStore(root / "knowledge") as knowledge,
            LearningStore(root / "learning", knowledge.store_id) as learning,
        ):
            return (
                len(learning.artifacts("generation")),
                len(learning.artifacts("training-feedback")),
                sum(
                    artifact_body(item)["request"]["action"] == "infer"
                    for item in learning.artifacts("workflow-input")
                ),
            )

    before = settled_calls()
    result = asyncio.run(run_experiment(root, config, (shard,), resume=True))
    assert result["status"] == "ready"
    assert not any(result["calls_this_process"].values())
    assert settled_calls() == before
    repeated = asyncio.run(run_experiment(root, config, (shard,), resume=True))
    assert repeated["report_id"] == result["report_id"]


@pytest.mark.parametrize("change_manifest", [False, True])
def test_initial_manifest_put_before_bind_recovery_is_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change_manifest: bool
) -> None:
    config = fixture_config(tmp_path)
    shard = prepared_shard(tmp_path, "train", ("sample",))
    root = tmp_path / "experiment"
    original = LearningStore.bind
    interrupted = False

    def interrupt(self: LearningStore, *args: Any, **kwargs: Any) -> KnowledgeArtifact:
        nonlocal interrupted
        if self.artifact(args[1]).kind == "experiment-manifest" and not interrupted:
            interrupted = True
            raise RuntimeError("Synthetic initial manifest binding crash")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(LearningStore, "bind", interrupt)
    with pytest.raises(RuntimeError, match="Synthetic initial manifest"):
        asyncio.run(run_experiment(root, config, (shard,)))
    assert interrupted
    with (
        KnowledgeStore(root / "knowledge") as knowledge,
        LearningStore(root / "learning", knowledge.store_id) as learning,
    ):
        assert len(learning.artifacts("experiment-manifest")) == 1
        assert not learning.artifacts("workflow-input")
    if change_manifest:
        config.write_text(
            config.read_text().replace("[workflow]", "[workflow]\ngeneration_timeout_seconds=120")
        )
        with pytest.raises(ContractError):
            asyncio.run(run_experiment(root, config, (shard,), resume=True))
    else:
        result = asyncio.run(run_experiment(root, config, (shard,), resume=True))
        assert result["status"] == "ready"
        with (
            KnowledgeStore(root / "knowledge") as knowledge,
            LearningStore(root / "learning", knowledge.store_id) as learning,
        ):
            assert len(learning.artifacts("experiment-manifest")) == 1


def test_large_candidate_batch_refines_only_at_real_batch_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = fixture_config(tmp_path)
    config.write_text(
        config.read_text().replace("[maintenance]", "[maintenance]\nincremental=false")
    )
    shard = prepared_shard(tmp_path, "train", ("sample/0", "sample/1"))
    original = WorkflowFixtureGateway.generate

    async def critique(self: WorkflowFixtureGateway, operation: str, inputs_json: str) -> TextReply:
        if operation == "critique":
            return TextReply(
                status="succeeded",
                text=json.dumps(
                    {
                        "operations": [
                            {"operation": "add", "text": f"Check condition {n} before answering."}
                            for n in range(65)
                        ]
                    }
                ),
            )
        return await original(self, operation, inputs_json)

    monkeypatch.setattr(WorkflowFixtureGateway, "generate", critique)
    root = tmp_path / "experiment"
    result = asyncio.run(run_experiment(root, config, (shard,)))
    assert result["status"] == "ready", result
    with (
        KnowledgeStore(root / "knowledge") as knowledge,
        LearningStore(root / "learning", knowledge.store_id) as learning,
    ):
        requests = [
            artifact_body(item)["request"]
            for item in learning.artifacts("workflow-input")
            if artifact_body(item)["request"]["action"] == "maintain"
        ]
        requests.sort(key=lambda item: -len(item["candidate_ids"]))
        assert [len(item["candidate_ids"]) for item in requests] == [128, 2]
        assert [item["trigger"] for item in requests] == ["incremental", "batch_end"]
        assert len({rid for item in requests for rid in item["candidate_ids"]}) == 130
