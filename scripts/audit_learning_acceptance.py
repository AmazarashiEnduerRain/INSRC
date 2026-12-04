"""Read-only acceptance evidence from a closed workflow store; never judges quality."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import UUID

from insrc.domain.codec import ContractError, from_data, from_json, require, strict_json
from insrc.domain.hashing import sha256_text
from insrc.domain.model_io import KnowledgeModelPrepared
from insrc.durable.contracts import DurableEvent
from insrc.files import write_once
from insrc.knowledge.contracts import canonical
from insrc.learning.contracts import KnowledgeArtifact, artifact_body
from insrc.learning.store import MAX_ENTRY_BYTES, MAX_JOURNAL_BYTES, LearningEntry, LearningStore


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _connect(path: Path) -> sqlite3.Connection:
    require(path.is_file(), "Missing audit database")
    require(not path.is_symlink(), "Audit database must not be a symlink")
    for suffix in ("-journal", "-wal", "-shm"):
        sidecar = Path(str(path) + suffix)
        require(not sidecar.exists() or sidecar.stat().st_size == 0, "Close store before audit")
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.execute("PRAGMA query_only=ON")
    connection.execute("PRAGMA trusted_schema=OFF")
    connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_ENTRY_BYTES + 4096)
    return connection


def _learning(
    path: Path,
) -> tuple[dict[str, KnowledgeArtifact], dict[str, Any], list[dict[str, Any]]]:
    connection = _connect(path)
    artifacts: dict[str, KnowledgeArtifact] = {}
    publications: list[dict[str, Any]] = []
    try:
        connection.execute("BEGIN")
        meta = connection.execute(
            "SELECT store_id,knowledge_store_id,head_sequence,head_hash FROM metadata"
        ).fetchall()
        require(len(meta) == 1, "Invalid learning metadata")
        store_id, knowledge_id, head, expected_hash = meta[0]
        require(0 <= head <= 200000, "Audit entry limit")
        previous = LearningStore._genesis(UUID(store_id), UUID(knowledge_id))
        size = 0
        count = 0
        for sequence, body, parent_hash, entry_hash in connection.execute(
            "SELECT sequence,body,previous_hash,entry_hash FROM journal ORDER BY sequence"
        ):
            count += 1
            size += len(body.encode())
            require(size <= MAX_JOURNAL_BYTES and count <= 200000, "Audit journal byte limit")
            require(
                sequence == count
                and parent_hash == previous
                and entry_hash == LearningStore._entry_hash(sequence, body, previous),
                "Learning journal hash chain mismatch",
            )
            entry = from_data(strict_json(body, MAX_ENTRY_BYTES), LearningEntry)
            require(canonical(entry) == body, "Noncanonical learning journal")
            if entry.artifact is not None:
                artifact = entry.artifact
                require(
                    artifact.artifact_id not in artifacts
                    and all(parent in artifacts for parent in artifact.parents),
                    "Invalid artifact provenance",
                )
                artifacts[artifact.artifact_id] = artifact
            if entry.command is not None and entry.receipt is not None:
                publications.append(
                    {
                        "operation_id": str(entry.command.operation_id),
                        "kind": str(entry.command.kind),
                        "transition_ids": [
                            str(item.transition_id) for item in entry.receipt.transitions
                        ],
                        "created_revision_id": str(entry.receipt.created_revision_id)
                        if entry.receipt.created_revision_id
                        else None,
                    }
                )
            previous = entry_hash
        require(count == head and previous == expected_hash, "Learning journal head mismatch")
        return (
            artifacts,
            {"store_id": store_id, "head_sequence": head, "head_hash": previous},
            publications,
        )
    finally:
        connection.close()


def _feedback_ids(value: Any, feedback: dict[str, dict[str, Any]]) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        if isinstance(value.get("feedback_id"), str):
            identity = value["feedback_id"]
            require(identity in feedback, "Generation has missing feedback reference")
            source = feedback[identity]
            fields = (
                "run_id",
                "external_task_id",
                "trajectory_id",
                "final_commit_event_id",
                "final_answer_sha256",
                "assessment",
                "reason",
                "judge_version",
                "source_ref",
                "semantic_quality_verified",
            )
            require(
                source.get("partition") == "train"
                and set(value) == {"feedback_id", *fields, "explanation", "reference_source_ref"}
                and all(
                    name in value and name in source and value[name] == source[name]
                    for name in fields
                ),
                "Materialized feedback differs from training assessment",
            )
            require(
                "explanation" in value
                and value["explanation"] == source["outcome"]["explanation"]
                and "reference_source_ref" in value
                and value["reference_source_ref"]
                == (source["reference"]["source_ref"] if source["reference"] else None),
                "Materialized feedback differs from training assessment",
            )
            found.add(identity)
        for item in value.values():
            found.update(_feedback_ids(item, feedback))
    elif isinstance(value, list):
        for item in value:
            found.update(_feedback_ids(item, feedback))
    return found


def _runtime(path: Path, readings: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    connection = _connect(path)
    prepared = []
    try:
        connection.execute("BEGIN")
        for index, (body, saved_hash) in enumerate(
            connection.execute("SELECT body,sha256 FROM events ORDER BY run_id,seq")
        ):
            require(index < 200000, "Runtime event audit limit")
            require(sha256_text(body) == saved_hash, "Runtime event digest mismatch")
            event = from_json(body, DurableEvent)
            payload = event.fact.payload
            if not isinstance(payload, KnowledgeModelPrepared):
                continue
            reading = readings.get(str(event.run_id))
            require(reading is not None, "Prepared knowledge has no learning reading")
            if reading is None:
                raise ContractError("Missing reading")
            selected = tuple(item["kind"] + "/" + item["identity"] for item in reading["selected"])
            require(
                payload.selected_ids == selected
                and payload.injection_sha256 == sha256_text(reading["injection_text"])
                and payload.injection_bytes == len(reading["injection_text"].encode()),
                "Prepared knowledge injection differs from reading",
            )
            prepared.append(
                {
                    "run_id": str(event.run_id),
                    "event_id": str(event.event_id),
                    "selected_ids": list(payload.selected_ids),
                    "injection_sha256": payload.injection_sha256,
                    "injection_bytes": payload.injection_bytes,
                    "image_count": len(payload.images),
                    "request_sha256": payload.request_sha256,
                }
            )
    finally:
        connection.close()
    return prepared


def audit(store: Path) -> dict[str, Any]:
    """Validate stored links and report coverage, without modifying the source store."""
    root = store.resolve(strict=True)
    paths = [root / "learning/learning.sqlite"]
    paths.extend(
        path
        for path in (root / "knowledge/knowledge.sqlite", root / "runtime/runtime.sqlite")
        if path.exists()
    )
    before = {str(path.relative_to(root)): file_hash(path) for path in paths}
    artifacts, head, publications = _learning(paths[0])
    bodies = {key: artifact_body(value) for key, value in artifacts.items()}
    feedback = {
        key: bodies[key] for key, value in artifacts.items() if value.kind == "training-feedback"
    }
    generation = []
    readings: dict[str, dict[str, Any]] = {}
    maintenance = []
    skills = []
    for key, artifact in artifacts.items():
        body = bodies[key]
        if artifact.kind == "generation-request":
            inputs = strict_json(body["inputs_json"], MAX_ENTRY_BYTES)
            feedback_ids = _feedback_ids(inputs, feedback)
            generation.append(
                {
                    "artifact_id": key,
                    "operation": body["operation"],
                    "attempt_id": body["attempt_id"],
                    "feedback_ids": sorted(feedback_ids),
                    "image_ref_count": len(inputs.get("image_refs", [])),
                    "image_mode": inputs.get("image_mode"),
                }
            )
        elif artifact.kind == "reading":
            prior = readings.setdefault(body["run_id"], body)
            require(prior == body, "Conflicting reading for same run")
        elif artifact.kind == "maintenance-report":
            fields = (
                "job_id",
                "status",
                "stop_reason",
                "before",
                "after",
                "target_reached",
                "counters",
                "coverage",
                "model_usage",
                "embedding_usage",
                "generation_ids",
                "mutation_ids",
                "history_before",
                "history_after",
            )
            maintenance.append({"artifact_id": key, **{name: body.get(name) for name in fields}})
        elif artifact.kind == "skill-production":
            plan = bodies[artifact.parents[0]]
            request = bodies[plan["input_id"]]
            skills.append(
                {
                    "artifact_id": key,
                    "status": body["status"],
                    "final_batch": request["policy"].get("final_batch", False),
                    "refine_triggered": body["refine_triggered"],
                    "partial": body["partial"],
                    "failure": body["failure"],
                    "sample_outcomes": body["sample_outcomes"],
                }
            )
    prepared = _runtime(root / "runtime/runtime.sqlite", readings)
    after = {str(path.relative_to(root)): file_hash(path) for path in paths}
    require(before == after, "Store changed during audit; close writers and repeat")
    return {
        "schema_version": "insrc.learning-acceptance-audit/v1",
        "source_hashes": before,
        "learning_head": head,
        "artifact_counts": dict(sorted(Counter(a.kind for a in artifacts.values()).items())),
        "h1": {
            "coverage_stage": "persisted_generation_request",
            "coverage_notice": "Request evidence may be unsent, pending or failed; coverage is not a count of successful model consumption.",
            "feedback_count": len(feedback),
            "assessments": dict(Counter(body["assessment"] for body in feedback.values())),
            "generation_evidence": generation,
            "coverage_by_operation": {
                operation: sorted(
                    {
                        fid
                        for row in generation
                        if row["operation"] == operation
                        for fid in row["feedback_ids"]
                    }
                )
                for operation in ("summary", "critique", "extract")
            },
        },
        "h4": {
            "readings": [
                {
                    "run_id": run,
                    "mode": body["mode"],
                    "effective_mode": body["effective_mode"],
                    "selected": [
                        {"kind": item["kind"], "identity": item["identity"]}
                        for item in body["selected"]
                    ],
                    "decisions": body["decisions"],
                    "omitted": body["omitted"],
                }
                for run, body in readings.items()
            ],
            "prepared_requests": prepared,
            "runtime_database_present": (root / "runtime/runtime.sqlite").exists(),
        },
        "skill": {"production": skills, "mutation_receipts": publications},
        "maintenance": maintenance,
        "semantic_quality_verified": False,
        "scope": "Stored learning hash chain and runtime event digests; injection-link and coverage audit. No provider-side observation, no full runtime/knowledge state replay, no semantic quality judgment. Counts include retained earlier evidence, not just latest attempts.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.output is not None:
            require(
                not args.output.resolve().is_relative_to(args.store.resolve()),
                "Audit output must be outside source store",
            )
        result = audit(args.store)
        encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if args.output is None:
            print(encoded, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_once(
                args.output,
                encoded.encode("utf-8"),
                conflict_message="Audit output already differs",
            )
        return 0
    except (OSError, sqlite3.Error, ContractError, ValueError, KeyError, TypeError):
        print(json.dumps({"error": "learning_acceptance_audit_failed"}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
