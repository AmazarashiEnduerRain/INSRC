"""Acceptance audit is read-only and rejects damaged evidence and injection mismatches."""

import asyncio
import json
import sqlite3
from pathlib import Path

import pytest
from scripts.audit_learning_acceptance import audit, file_hash, main

from insrc.domain.codec import ContractError
from insrc.domain.hashing import sha256_text
from insrc.experiments.application import run_experiment
from insrc.learning.contracts import artifact_body, make_artifact
from insrc.learning.store import LearningStore
from insrc.learning.training_feedback import materialize_rollout_feedback
from tests.experiment_helpers import prepared_shard
from tests.test_learning_retry_workflow import config_file


@pytest.fixture
def store(tmp_path: Path) -> Path:
    config = config_file(tmp_path, rewrite=True)
    shards = (
        prepared_shard(tmp_path, "train", ("train/0", "train/1")),
        prepared_shard(tmp_path, "eval", ("test/0",), role="evaluation"),
    )
    root = tmp_path / "store"
    assert asyncio.run(run_experiment(root, config, shards, batch_size=1))["status"] == "ready"
    assert (
        asyncio.run(
            run_experiment(root, config, shards, batch_size=1, phase="evaluate", resume=True)
        )["status"]
        == "completed"
    )
    return root


def test_audit_covers_feedback_injection_final_batch_and_is_readonly(store: Path) -> None:
    before = {p.relative_to(store): file_hash(p) for p in store.rglob("*") if p.is_file()}
    result = audit(store)
    assert result["semantic_quality_verified"] is False
    assert result["h1"]["feedback_count"] == 2
    assert all(len(ids) == 2 for ids in result["h1"]["coverage_by_operation"].values())
    assert len(result["h4"]["readings"]) == 3
    assert any(item["injection_bytes"] > 0 for item in result["h4"]["prepared_requests"])
    assert [item["final_batch"] for item in result["skill"]["production"]] == [False, True]
    assert result["skill"]["production"][-1]["refine_triggered"] is True
    assert len(result["maintenance"]) == 2
    assert any(row["kind"] == "publish" for row in result["skill"]["mutation_receipts"])
    output = store.parent / "audit.json"
    assert main(["--store", str(store), "--output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8")) == result
    assert main(["--store", str(store), "--output", str(output)]) == 0
    assert main(["--store", str(store), "--output", str(store / "audit.json")]) == 2
    after = {p.relative_to(store): file_hash(p) for p in store.rglob("*") if p.is_file()}
    assert before == after


def test_audit_rejects_learning_hash_damage_without_repair(store: Path) -> None:
    path = store / "learning/learning.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE journal SET body=body || ' ' WHERE sequence=1")
    digest = file_hash(path)
    with pytest.raises(ContractError, match="hash chain"):
        audit(store)
    assert file_hash(path) == digest


def test_audit_rejects_valid_event_digest_with_wrong_injection(store: Path) -> None:
    path = store / "runtime/runtime.sqlite"
    with sqlite3.connect(path) as connection:
        row = connection.execute(
            "SELECT event_id,body FROM events WHERE body LIKE '%KnowledgeModelPrepared%' LIMIT 1"
        ).fetchone()
        assert row is not None
        value = json.loads(row[1])
        value["fact"]["payload"]["injection_sha256"] = "f" * 64
        body = json.dumps(value)
        connection.execute(
            "UPDATE events SET body=?,sha256=? WHERE event_id=?", (body, sha256_text(body), row[0])
        )
    digest = file_hash(path)
    with pytest.raises(ContractError, match="injection differs"):
        audit(store)
    assert file_hash(path) == digest


def test_missing_source_does_not_create_store(tmp_path: Path) -> None:
    missing = tmp_path / "absent"
    assert main(["--store", str(missing)]) == 2
    assert not missing.exists()


@pytest.mark.parametrize("field", ("assessment", "reason", "explanation", "reference_source_ref"))
def test_audit_rejects_changed_feedback_value_with_valid_journal(store: Path, field: str) -> None:
    with LearningStore(store / "learning") as learning:
        feedback = learning.artifacts("training-feedback")[0]
        materialized = materialize_rollout_feedback(learning, [feedback.artifact_id])[0]
        materialized[field] = "Changed model-facing feedback content."
        if field == "assessment":
            assert materialized[field] != artifact_body(feedback)[field]
        learning.put(
            make_artifact(
                "generation-request",
                {
                    "operation": "summary",
                    "attempt_id": "audit-forged-input",
                    "inputs_json": json.dumps({"evidence": {"rollout_feedback": [materialized]}}),
                },
                (feedback.artifact_id,),
            )
        )
    with pytest.raises(ContractError, match="Materialized feedback differs"):
        audit(store)
