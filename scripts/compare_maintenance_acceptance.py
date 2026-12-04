"""C5-only historical-prefix maintenance comparison; not a general restore command.

prepare reads a closed source store and creates new databases from exact journal
prefixes. run may call configured model/embedding APIs; prepare never does.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4, uuid5

from insrc.domain.codec import ContractError, from_data, require, to_data
from insrc.durable.storage_support import StoreError
from insrc.experiments.usage import experiment_usage
from insrc.files import write_once
from insrc.knowledge.contracts import (
    ExpectedTransition,
    KnowledgeSnapshot,
    PublicationState,
    SnapshotEntry,
    digest,
)
from insrc.knowledge.repository import SCHEMA as KNOWLEDGE_SCHEMA
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import artifact_body, make_artifact
from insrc.learning.mutation import MutationProposal, apply_mutation
from insrc.learning.store import SCHEMA as LEARNING_SCHEMA
from insrc.learning.store import LearningStore
from insrc.workflow.application import WorkflowSession
from insrc.workflow.config import WorkflowConfig, load_workflow_config
from scripts.audit_learning_acceptance import _connect, _learning, file_hash

BRANCHES = ("add-only", "incremental", "incremental-reduce", "incremental-reduce-refine")
ALL_BRANCHES = (*BRANCHES, "old-old-reduce")


def _write(path: Path, value: dict[str, Any]) -> None:
    text = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_once(path, text.encode("utf-8"), conflict_message="Frozen comparison record differs")


def _paths(root: Path) -> dict[str, Path]:
    return {name: root / name / (name + ".sqlite") for name in ("knowledge", "learning")}


def _hashes(root: Path) -> dict[str, str]:
    return {name: file_hash(path) for name, path in _paths(root).items()}


def _prefix(source: Path, target: Path, head: int, *, learning: bool) -> dict[str, Any]:
    """Create a fresh database, retaining each prefix row and its original hash."""
    require(not target.exists(), "Prefix target already exists")
    connection = _connect(source)
    schema = LEARNING_SCHEMA if learning else KNOWLEDGE_SCHEMA
    try:
        connection.execute("BEGIN")
        objects = connection.execute(
            "SELECT name,sql FROM sqlite_master WHERE name NOT GLOB 'sqlite_*' ORDER BY name"
        ).fetchall()
        require(objects == schema, "Unexpected source database schema")
        metadata = list(connection.execute("SELECT * FROM metadata").fetchone())
        require(0 <= head <= metadata[-2], "Invalid historical prefix")
        rows = connection.execute(
            "SELECT * FROM journal WHERE sequence<=? ORDER BY sequence", (head,)
        ).fetchall()
        require(len(rows) == head, "Incomplete source prefix")
        head_hash = (
            rows[-1][-1]
            if rows
            else (
                LearningStore._genesis(UUID(metadata[2]), UUID(metadata[3]))
                if learning
                else digest({"schema_version": "insrc.knowledge/v1", "store_id": metadata[2]})
            )
        )
        metadata[-2:] = [head, head_hash]
        target.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(target) as destination:
            destination.execute("PRAGMA page_size=4096")
            for _, ddl in schema:
                destination.execute(ddl)
            destination.execute(
                "INSERT INTO metadata VALUES(" + ",".join("?" for _ in metadata) + ")",
                metadata,
            )
            destination.executemany(
                "INSERT INTO journal VALUES("
                + ",".join("?" for _ in range(4 if learning else 5))
                + ")",
                rows,
            )
        return {"head_sequence": head, "head_hash": head_hash}
    finally:
        connection.close()


def _copy_closed(source: Path, destination: Path) -> dict[str, str]:
    require(not destination.exists(), "Comparison branch already exists")
    before = _hashes(source)
    for name, path in _paths(source).items():
        connection = _connect(path)
        connection.close()
        target = _paths(destination)[name]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    require(before == _hashes(source) == _hashes(destination), "Store changed while copying")
    return before


def prepare(
    source: Path,
    destination: Path,
    config_path: Path,
    *,
    maintenance_job_id: str | None = None,
    target_count: int | None = None,
) -> dict[str, Any]:
    source = source.resolve(strict=True)
    destination = destination.resolve()
    require(not destination.is_relative_to(source), "Comparison destination is inside source")
    require(not destination.exists(), "Comparison destination must be new")
    config = load_workflow_config(config_path)
    before = _hashes(source)
    artifacts, _, _ = _learning(_paths(source)["learning"])
    manifests = [item for item in artifacts.values() if item.kind == "maintenance-manifest"]
    if maintenance_job_id is not None:
        manifests = [
            item
            for item in manifests
            if artifact_body(artifacts[item.parents[0]])["job_id"] == maintenance_job_id
        ]
    require(bool(manifests), "Source has no matching maintenance checkpoint")
    manifest = manifests[-1]
    body = artifact_body(manifest)
    request = artifacts[manifest.parents[0]]
    request_body = artifact_body(request)
    snapshot_body = artifact_body(artifacts[body["initial_snapshot_artifact_id"]])
    snapshot = KnowledgeSnapshot(
        store_id=UUID(snapshot_body["store_id"]),
        snapshot_id=snapshot_body["snapshot_id"],
        entries=tuple(
            from_data(entry, SnapshotEntry)
            for page in snapshot_body["pages"]
            for entry in artifact_body(artifacts[page])["entries"]
        ),
    )
    require(len(snapshot.entries) == snapshot_body["entry_count"], "Snapshot page count mismatch")
    connection = _connect(_paths(source)["learning"])
    try:
        learning_head = next(
            sequence - 1
            for sequence, raw in connection.execute(
                "SELECT sequence,body FROM journal ORDER BY sequence"
            )
            if (json.loads(raw).get("artifact") or {}).get("artifact_id") == request.artifact_id
        )
    finally:
        connection.close()
    checkpoint = destination / "checkpoint"
    prefixes = {
        "knowledge": _prefix(
            _paths(source)["knowledge"],
            _paths(checkpoint)["knowledge"],
            body["initial_knowledge_statistics"]["operations"],
            learning=False,
        ),
        "learning": _prefix(
            _paths(source)["learning"],
            _paths(checkpoint)["learning"],
            learning_head,
            learning=True,
        ),
    }
    expected = tuple(from_data(value, ExpectedTransition) for value in body["candidate_expected"])
    require(
        {str(item.revision_id) for item in expected} == set(body["candidate_ids"])
        and set(request_body["candidate_ids"]) <= set(body["candidate_ids"]),
        "Historical candidate closure differs from manifest",
    )
    with KnowledgeStore(checkpoint / "knowledge") as knowledge:
        with LearningStore(checkpoint / "learning", knowledge.store_id) as learning:
            require(knowledge.capture() == snapshot, "Historical snapshot differs after replay")
            require(
                all(
                    knowledge.current(item.revision_id).transition_id == item.transition_id
                    and knowledge.current(item.revision_id).state == PublicationState.CANDIDATE
                    for item in expected
                ),
                "Historical candidate transitions differ after replay",
            )
            candidate_digest = digest(
                [
                    {
                        "revision": to_data(knowledge.revision(item.revision_id)),
                        "transition": to_data(knowledge.current(item.revision_id)),
                    }
                    for item in expected
                ]
            )
            initial_statistics = {
                "knowledge": knowledge.statistics(),
                "learning": learning.statistics(),
            }
    target = target_count if target_count is not None else config.maintenance.target_count
    if target is None:
        target = max(1, len(snapshot.entries))
    policy = replace(config.maintenance, target_count=target)
    branch_hashes = {
        name: _copy_closed(checkpoint, destination / "branches" / name) for name in BRANCHES
    }
    require(before == _hashes(source), "Source changed during checkpoint construction")
    comparison = {
        "schema_version": "insrc.c5-maintenance-comparison/v1",
        "comparison_id": str(uuid4()),
        "created_at": datetime.now(UTC).isoformat(),
        "config_path": str(config_path.resolve()),
        "configuration": config.manifest(),
        "source_database_hashes": before,
        "source_maintenance_job_id": request_body["job_id"],
        "source_manifest_id": manifest.artifact_id,
        "prefixes": prefixes,
        "snapshot": to_data(snapshot),
        "candidate_ids": request_body["candidate_ids"],
        "candidate_closure": body["candidate_ids"],
        "candidate_expected": body["candidate_expected"],
        "candidate_digest": candidate_digest,
        "initial_statistics": initial_statistics,
        "checkpoint_hashes": _hashes(checkpoint),
        "branch_initial_hashes": branch_hashes,
        "maintenance_policy": to_data(policy),
        "meaning": "C5-only exact historical journal prefixes, fully replay-checked. Not a restored experiment or discarded-cost accounting. Original complete experiment retains all actual costs. Add-only uses existing publication gates and may reject changed candidates.",
        "semantic_quality_verified": False,
    }
    _write(destination / "comparison.json", comparison)
    _write(destination / "prepared.json", {"comparison_sha256": digest(comparison)})
    return comparison


def _branch_config(config: WorkflowConfig, frozen: dict[str, Any], branch: str) -> WorkflowConfig:
    from insrc.learning.maintenance import decode_maintenance_policy

    policy = decode_maintenance_policy(frozen["maintenance_policy"])
    return replace(
        config,
        maintenance=replace(
            policy,
            incremental=branch != "old-old-reduce",
            reduce=branch in {"incremental-reduce", "incremental-reduce-refine", "old-old-reduce"},
            refine=branch == "incremental-reduce-refine",
        ),
    )


def _baseline(workspace: Path, frozen: dict[str, Any]) -> dict[str, Any]:
    root = workspace / "branches/add-only"
    hashes = _hashes(root)
    operation = str(uuid5(UUID(frozen["comparison_id"]), "add-only"))
    matches = []
    for path in sorted((workspace / "results/add-only").glob("*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if (
            report.get("schema_version") == "insrc.c5-maintenance-branch/v1"
            and report.get("branch") == "add-only"
            and report.get("operation_id") == operation
            and report.get("database_hashes") == hashes
            and report.get("result", {}).get("status") in {"completed", "partial"}
        ):
            matches.append(report)
    require(bool(matches), "Add-only state has no matching completed or partial report")
    report = matches[-1]
    return {
        "report_sha256": digest(report),
        "status": report["result"]["status"],
        "database_hashes": hashes,
        "active_texts": report["active_texts"],
        "policy": "A terminal partial add-only baseline is retained as incomplete evidence, never relabeled completed.",
    }


async def run_branch(workspace: Path, branch: str, *, resume: bool = False) -> dict[str, Any]:
    require(branch in ALL_BRANCHES, "Unknown comparison branch")
    workspace = workspace.resolve(strict=True)
    frozen = json.loads((workspace / "comparison.json").read_text(encoding="utf-8"))
    pinned = json.loads((workspace / "prepared.json").read_text(encoding="utf-8"))
    require(pinned == {"comparison_sha256": digest(frozen)}, "Comparison manifest changed")
    require(frozen["schema_version"] == "insrc.c5-maintenance-comparison/v1", "Comparison version")
    config = load_workflow_config(Path(frozen["config_path"]))
    require(config.manifest() == frozen["configuration"], "Frozen comparison configuration changed")
    require(_hashes(workspace / "checkpoint") == frozen["checkpoint_hashes"], "Checkpoint changed")
    operation = uuid5(UUID(frozen["comparison_id"]), branch)
    root = workspace / "branches" / branch
    start = workspace / "starts" / (branch + ".json")
    baseline_proof = None
    if branch == "old-old-reduce" and not start.exists():
        baseline_proof = _baseline(workspace, frozen)
        if root.exists():
            require(resume, "Interrupted branch copy requires --resume")
            hashes = _hashes(root)
            require(
                hashes == _hashes(workspace / "branches/add-only"), "Incomplete old-old branch copy"
            )
        else:
            hashes = _copy_closed(workspace / "branches/add-only", root)
        require(
            hashes == baseline_proof["database_hashes"],
            "Copied baseline differs from selected report",
        )
    else:
        hashes = _hashes(root)
    if start.exists():
        require(resume, "Existing comparison branch requires --resume")
    else:
        if branch != "old-old-reduce":
            require(
                hashes == frozen["branch_initial_hashes"][branch], "Branch changed before first run"
            )
    configuration = _branch_config(config, frozen, branch)
    async with WorkflowSession(root, configuration) as session:
        if not start.exists():
            require(_hashes(root) == hashes, "Branch changed before acquiring its store owner")
            _write(
                start,
                {
                    "operation_id": str(operation),
                    "initial_hashes": hashes,
                    "initial_statistics": {
                        "knowledge": session.knowledge.statistics(),
                        "learning": session.learning.statistics(),
                    },
                    "baseline": baseline_proof,
                },
            )
        start_record = json.loads(start.read_text(encoding="utf-8"))
        require(start_record["operation_id"] == str(operation), "Comparison start identity changed")
        boundary = make_artifact(
            "maintenance-comparison-start",
            {"comparison_sha256": digest(frozen), "branch": branch, "operation_id": str(operation)},
        )
        session.learning.put(boundary)
        session.learning.bind(uuid5(operation, "comparison/start"), boundary.artifact_id)
        if branch == "add-only":
            snapshot = from_data(frozen["snapshot"], KnowledgeSnapshot)
            outcomes = []
            for position, rid in enumerate(frozen["candidate_ids"]):
                result = apply_mutation(
                    session.knowledge,
                    session.learning,
                    uuid5(operation, str(position)),
                    MutationProposal(
                        action="publish",
                        parent_ids=(UUID(rid),),
                        reason="C5 add-only publication without model consolidation.",
                    ),
                    snapshot=snapshot,
                    candidate_ids=tuple(UUID(value) for value in frozen["candidate_closure"]),
                    candidate_expected=tuple(
                        from_data(value, ExpectedTransition)
                        for value in frozen["candidate_expected"]
                    ),
                    created_at=datetime.fromisoformat(frozen["created_at"]),
                    gate=configuration.gate,
                    capacity=configuration.maintenance.capacity,
                )
                outcomes.append({"artifact_id": result.artifact_id, **artifact_body(result)})
            result_body = {
                "status": "completed"
                if all(value["status"] == "committed" for value in outcomes)
                else "partial",
                "outcomes": outcomes,
                "model_calls": 0,
                "embedding_calls": 0,
            }
        else:
            workflow_started = (
                session.learning.binding(uuid5(operation, "workflow-input/v1")) is not None
            )
            require(not workflow_started or resume, "Existing workflow requires --resume")
            result_body = await session.run_request(
                {
                    "schema_version": "insrc.workflow-request/v1",
                    "operation_id": str(operation),
                    "action": "maintain",
                    "candidate_ids": [] if branch == "old-old-reduce" else frozen["candidate_ids"],
                    "trigger": "explicit",
                    "periodic_due": False,
                },
                image_root=workspace,
                resume=workflow_started,
            )
        after = {
            "knowledge": session.knowledge.statistics(),
            "learning": session.learning.statistics(),
        }
        usage = experiment_usage(
            session.runtime,
            session.learning,
            run_ids=(),
            learning_artifact_ids=tuple(
                item.artifact_id for item in session.learning.artifacts_since(boundary.artifact_id)
            ),
            fixture=configuration.profile == "fixture",
        )
        usage["scope_name"] = "store-since-maintenance-comparison-start"
        usage["scope_notice"] = (
            "This branch only, including all resumed attempts. Shared historical prefix is excluded; full original training spend remains in the source experiment. Old-old reduce also excludes its copied add-only prefix."
        )
        texts = [
            {
                "revision_id": str(item.revision_id),
                "sha256": digest(item.text),
                "utf8_bytes": len(item.text.encode()),
                "parent_ids": [str(value) for value in item.parent_revision_ids],
            }
            for item in session.knowledge.published()
        ]
        final_hashes = _hashes(root)
    require(_hashes(root) == final_hashes, "Branch changed while sealing its report")
    report = {
        "schema_version": "insrc.c5-maintenance-branch/v1",
        "branch": branch,
        "operation_id": str(operation),
        "result": result_body,
        "before": start_record["initial_statistics"],
        "usage": usage,
        "usage_boundary_artifact_id": boundary.artifact_id,
        "database_hashes": final_hashes,
        "baseline": start_record["baseline"],
        "after": after,
        "active_texts": texts,
        "semantic_quality_verified": False,
        "comparison_limit": "Branches share frozen inputs and quota, but generate incremental proposals independently. Stochastic proposal differences confound attribution to reduce/refine; this is engineering acceptance, not a controlled causal-effect estimate.",
        "quality_note": "Counts, byte reduction and accepted publication gates do not establish semantic quality; inspect conditions, actions, exceptions and the separate retrieval/task regression evidence.",
    }
    _write(workspace / "results" / branch / (digest(report) + ".json"), report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--source", type=Path, required=True)
    prepare_parser.add_argument("--output", type=Path, required=True)
    prepare_parser.add_argument("--config", type=Path, required=True)
    prepare_parser.add_argument("--maintenance-job-id")
    prepare_parser.add_argument("--target-count", type=int)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--workspace", type=Path, required=True)
    run_parser.add_argument("--branch", choices=ALL_BRANCHES, required=True)
    run_parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = (
            prepare(
                args.source,
                args.output,
                args.config,
                maintenance_job_id=args.maintenance_job_id,
                target_count=args.target_count,
            )
            if args.action == "prepare"
            else asyncio.run(run_branch(args.workspace, args.branch, resume=args.resume))
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if args.action == "prepare" or result["result"]["status"] == "completed" else 2
    except (
        OSError,
        sqlite3.Error,
        ContractError,
        StoreError,
        ValueError,
        TypeError,
        KeyError,
        StopIteration,
    ):
        print(json.dumps({"error": "maintenance_comparison_failed"}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
