"""Desensitized real-store copy benchmark, RSS measurement, and synthetic scale probe."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import shutil
import sqlite3
import sys
import tempfile
import time
import tracemalloc
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from insrc.domain.codec import strict_json  # noqa: E402
from insrc.durable.storage_support import StoreLimits  # noqa: E402
from insrc.durable.store import RuntimeStore  # noqa: E402
from insrc.evaluation.pool import BoundedPool, PoolConfig  # noqa: E402
from insrc.experiments.manifest import NAMESPACE as EXPERIMENT_NAMESPACE  # noqa: E402
from insrc.experiments.usage import experiment_usage  # noqa: E402
from insrc.knowledge.contracts import (  # noqa: E402
    ExpectedTransition,
    ExperienceRevision,
    KnowledgeCommand,
    MutationKind,
    Producer,
)
from insrc.knowledge.repository import KnowledgeStore  # noqa: E402
from insrc.learning.budget import GenerationBudget  # noqa: E402
from insrc.learning.contracts import artifact_body  # noqa: E402
from insrc.learning.embeddings import HashEmbedding  # noqa: E402
from insrc.learning.generation import TextExecutor  # noqa: E402
from insrc.learning.maintenance import (  # noqa: E402
    MaintenancePolicyV4,
    MaintenanceTrigger,
    maintain,
)
from insrc.learning.mutation import SemanticMaintenanceGate  # noqa: E402
from insrc.learning.retrieval import Index, Retriever  # noqa: E402
from insrc.learning.store import (  # noqa: E402
    MAX_DATABASE_BYTES,
    MAX_ENTRIES,
    MAX_JOURNAL_BYTES,
    LearningStore,
)
from insrc.process_metrics import process_memory_bytes  # noqa: E402
from insrc.workflow.fixtures import WorkflowFixtureGateway  # noqa: E402
from scripts.audit_learning_acceptance import audit as audit_learning_acceptance  # noqa: E402

_SQLITE_TARGETS = (
    ("runtime", "runtime.sqlite"),
    ("knowledge", "knowledge.sqlite"),
    ("learning", "learning.sqlite"),
)
_BENCH_TIME = datetime(2026, 12, 4, tzinfo=UTC)


@contextmanager
def _temporary_directory(prefix: str) -> Iterator[Path]:
    """Create a temporary directory and clean up with retry on Windows directory locks."""
    path = Path(tempfile.mkdtemp(prefix=prefix))
    try:
        yield path
    finally:
        for attempt in range(5):
            try:
                shutil.rmtree(path)
                break
            except PermissionError:
                if attempt < 4:
                    time.sleep(0.05 * (attempt + 1))
                else:
                    shutil.rmtree(path, ignore_errors=True)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sqlite_hashes(root: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for subdir, filename in _SQLITE_TARGETS:
        path = root / subdir / filename
        result[f"{subdir}/{filename}"] = {
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
    return result


def _copy_store_tree(source_root: Path, temp_root: Path) -> None:
    def _ignore_locks(_directory: str, names: list[str]) -> set[str]:
        return {name for name in names if name == ".owner.lock"}

    for subdir in ("runtime", "knowledge", "learning"):
        src = source_root / subdir
        if src.exists():
            shutil.copytree(src, temp_root / subdir, ignore=_ignore_locks)


def _runtime_limits_and_runs(runtime_db: Path) -> tuple[StoreLimits, list[UUID]]:
    connection = sqlite3.connect(runtime_db.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        limits_row = connection.execute(
            "SELECT limits FROM store_meta WHERE singleton=1"
        ).fetchone()
        run_rows = connection.execute("SELECT run_id FROM runs ORDER BY run_id").fetchall()
    finally:
        connection.close()
    limits = StoreLimits(**json.loads(limits_row[0]))
    run_ids = [UUID(row[0]) for row in run_rows]
    return limits, run_ids


def _measure_caption_duplication(learning: LearningStore, *, has_manifest: bool) -> dict[str, Any]:
    generation_artifacts = learning.artifacts("generation")
    all_generation_tokens = 0
    caption_calls = 0
    caption_status_counts: Counter[str] = Counter()
    caption_input_tokens = 0
    caption_output_tokens = 0
    raw_gateway_hashes: set[str] = set()
    prompt_versions: set[str] = set()

    seen_within_traj: set[tuple[Any, ...]] = set()
    seen_cross: set[tuple[Any, ...]] = set()
    dup_within_traj = 0
    dup_cross_traj = 0
    dup_within_tokens = 0
    dup_cross_tokens = 0
    dup_breakdown: Counter[str] = Counter()

    for artifact in generation_artifacts:
        body = artifact_body(artifact)
        usage = body.get("usage") or {}
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        all_generation_tokens += in_tok + out_tok
        if body.get("operation") != "caption":
            continue

        caption_calls += 1
        status = str(body.get("status", "unknown"))
        caption_status_counts[status] += 1
        caption_input_tokens += in_tok
        caption_output_tokens += out_tok

        request = learning.artifact(artifact.parents[0])
        req_body = artifact_body(request)
        inputs_json = req_body.get("inputs_json")
        if inputs_json is None and "content_id" in req_body:
            inputs_json = artifact_body(learning.artifact(req_body["content_id"]))["inputs_json"]
        if not isinstance(inputs_json, str):
            continue
        parsed_inputs = strict_json(inputs_json)
        question = str(parsed_inputs.get("question", ""))
        refs = parsed_inputs.get("image_refs", [])
        if not isinstance(refs, list) or not refs:
            continue
        trajectory_id = parsed_inputs.get("trajectory_id")
        descriptors = tuple(
            (
                str(ref["sha256"]),
                str(ref["media_type"]),
                int(ref["byte_size"]),
                int(ref["width"]),
                int(ref["height"]),
            )
            for ref in refs
        )
        target_desc = descriptors[0]
        context_descs = descriptors[1:]
        target_origin = "original_input" if refs[0].get("action_id") is None else "tool_generated"

        raw_model = str(req_body.get("model", ""))
        raw_gateway_hashes.add(raw_model)
        prompt_version = str(body.get("prompt_version", ""))
        prompt_versions.add(prompt_version)
        prompt_sha256 = str(req_body.get("prompt_sha256", ""))
        output_limit = int(req_body.get("reserved_output_tokens", 0))
        if has_manifest and raw_model.startswith("openai-accumulation-images/v1/"):
            model_key = "manifest:openai-accumulation-images/v1"
        else:
            model_key = raw_model

        full_key = (
            question,
            target_desc,
            context_descs,
            prompt_version,
            prompt_sha256,
            output_limit,
            model_key,
        )
        traj_key = (
            trajectory_id,
            target_desc,
            context_descs,
            prompt_version,
            prompt_sha256,
            output_limit,
            model_key,
        )
        tok = in_tok + out_tok
        if status == "succeeded":
            if traj_key in seen_within_traj:
                dup_within_traj += 1
                dup_within_tokens += tok
                dup_breakdown[f"within_same_trajectory/{target_origin}"] += 1
            elif full_key in seen_cross:
                dup_cross_traj += 1
                dup_cross_tokens += tok
                dup_breakdown[f"cross_trajectory/{target_origin}"] += 1
            seen_within_traj.add(traj_key)
            seen_cross.add(full_key)

    caption_total_tokens = caption_input_tokens + caption_output_tokens
    dup_calls = dup_within_traj + dup_cross_traj
    saved_tokens = dup_within_tokens + dup_cross_tokens
    return {
        "caption_calls": caption_calls,
        "caption_status_counts": dict(sorted(caption_status_counts.items())),
        "caption_input_tokens": caption_input_tokens,
        "caption_output_tokens": caption_output_tokens,
        "caption_total_tokens": caption_total_tokens,
        "all_learning_generation_tokens": all_generation_tokens,
        "distinct_raw_gateway_identities": len(raw_gateway_hashes),
        "prompt_versions": sorted(prompt_versions),
        "reusable_duplicate_calls": dup_calls,
        "reusable_within_same_trajectory_calls": dup_within_traj,
        "reusable_cross_trajectory_calls": dup_cross_traj,
        "reusable_within_same_trajectory_tokens": dup_within_tokens,
        "reusable_cross_trajectory_tokens": dup_cross_tokens,
        "reusable_saved_caption_tokens": saved_tokens,
        "reusable_call_percent": round(100.0 * dup_calls / caption_calls, 2)
        if caption_calls
        else 0.0,
        "reusable_caption_token_percent": round(100.0 * saved_tokens / caption_total_tokens, 2)
        if caption_total_tokens
        else 0.0,
        "reusable_all_learning_token_percent": round(
            100.0 * saved_tokens / all_generation_tokens, 2
        )
        if all_generation_tokens
        else 0.0,
        "duplicate_breakdown": dict(sorted(dup_breakdown.items())),
    }


def _runtime_blob_stats(root: Path) -> dict[str, int]:
    blobs_dir = root / "runtime" / "blobs"
    if not blobs_dir.exists():
        return {"count": 0, "bytes": 0}
    files = [path for path in blobs_dir.rglob("*") if path.is_file()]
    return {"count": len(files), "bytes": sum(path.stat().st_size for path in files)}


async def _probe_retrieval(
    knowledge: KnowledgeStore, learning: LearningStore, query: str
) -> tuple[float, int]:
    t0 = time.perf_counter()
    snapshot = knowledge.capture()
    revisions = knowledge.published()
    gateway = HashEmbedding()
    index = await Index.build(snapshot, revisions, gateway, learning)
    await Retriever(index).search((query,), top_k=3, total_k=6, min_similarity=-1.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return round(elapsed_ms, 2), len(revisions)


def measure_real_store(label: str, source_root: Path) -> dict[str, Any]:
    """Benchmark a real workflow/experiment store safely on an isolated temporary copy."""
    resolved = source_root.resolve()
    pre_hashes = _sqlite_hashes(resolved)
    own_trace = not tracemalloc.is_tracing()
    if own_trace:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()

    try:
        with _temporary_directory(prefix="insrc-c6-real-") as tmpdir:
            temp_root = tmpdir / "store"
            _copy_store_tree(resolved, temp_root)
            limits, run_ids = _runtime_limits_and_runs(temp_root / "runtime" / "runtime.sqlite")

            t0 = time.perf_counter()
            runtime = RuntimeStore(temp_root / "runtime", limits, read_only=True)
            rt_open_ms = (time.perf_counter() - t0) * 1000.0
            try:
                t1 = time.perf_counter()
                knowledge = KnowledgeStore(temp_root / "knowledge")
                kn_open_ms = (time.perf_counter() - t1) * 1000.0
                try:
                    t2 = time.perf_counter()
                    learning = LearningStore(temp_root / "learning", knowledge.store_id)
                    ln_open_ms = (time.perf_counter() - t2) * 1000.0
                    try:
                        t3 = time.perf_counter()
                        snapshot = knowledge.capture()
                        published = knowledge.published()
                        snap_ms = (time.perf_counter() - t3) * 1000.0

                        t4 = time.perf_counter()
                        for rid in run_ids:
                            runtime.state(rid, rebuild=True)
                        rebuild_ms = (time.perf_counter() - t4) * 1000.0

                        manifest_key = uuid5(EXPERIMENT_NAMESPACE, "experiment-store/v1")
                        manifest_art = learning.binding(manifest_key)
                        if manifest_art is None:
                            manifests = learning.artifacts("experiment-manifest")
                            manifest_art = manifests[-1] if manifests else None
                        manifest_cfg: dict[str, Any] | None = None
                        usage_ms = 0.0
                        usage_version: str | None = None
                        if manifest_art is not None:
                            manifest_cfg = strict_json(
                                artifact_body(manifest_art)["workflow_config_json"]
                            )
                            evidence = learning.artifacts_since(manifest_art.artifact_id)
                            exp_runs = tuple(
                                UUID(artifact_body(item)["request"]["operation_id"])
                                for item in evidence
                                if item.kind == "workflow-input"
                                and artifact_body(item)["request"]["action"] == "infer"
                            )
                            t5 = time.perf_counter()
                            usage_report = experiment_usage(
                                runtime,
                                learning,
                                run_ids=exp_runs,
                                learning_artifact_ids=tuple(item.artifact_id for item in evidence),
                                fixture=manifest_cfg.get("profile") == "fixture",
                                usage_audit_profile=manifest_cfg.get(
                                    "experiment_usage_audit_profile"
                                ),
                            )
                            usage_ms = (time.perf_counter() - t5) * 1000.0
                            usage_version = str(usage_report["usage_version"])

                        caption_dup = _measure_caption_duplication(
                            learning, has_manifest=manifest_art is not None
                        )
                        ln_stats = learning.statistics()
                        kn_stats = knowledge.statistics()
                        published_bytes = sum(len(rev.text.encode("utf-8")) for rev in published)
                        retrieval_ms, _ = asyncio.run(
                            _probe_retrieval(knowledge, learning, "benchmark retrieval probe")
                        )
                    finally:
                        learning.close()
                finally:
                    knowledge.close()
            finally:
                runtime.close()

            t6 = time.perf_counter()
            audit_result = audit_learning_acceptance(temp_root)
            audit_ms = (time.perf_counter() - t6) * 1000.0

            _, traced_peak = tracemalloc.get_traced_memory()
            rss = process_memory_bytes()
            disk_stats = {
                "sqlite": pre_hashes,
                "runtime_blobs": _runtime_blob_stats(resolved),
                "total_disk_bytes": sum(item["bytes"] for item in pre_hashes.values())
                + _runtime_blob_stats(resolved)["bytes"],
            }
    finally:
        if own_trace:
            tracemalloc.stop()

    post_hashes = _sqlite_hashes(resolved)
    if post_hashes != pre_hashes:
        raise RuntimeError(f"Source store modified during benchmark: {label}")

    return {
        "label": label,
        "source_hashes_verified_unchanged": True,
        "source_sqlite": pre_hashes,
        "disk": disk_stats,
        "counts": {
            "runs": len(run_ids),
            "published_experiences": len(published),
            "published_experience_utf8_bytes": published_bytes,
            "knowledge_operations": kn_stats["operations"],
            "knowledge_revisions": kn_stats["revisions"],
            "learning_head_sequence": int(audit_result["learning_head"]["head_sequence"]),
            "learning_artifacts": ln_stats["artifacts"],
            "learning_attempts": ln_stats["attempts"],
            "learning_bindings": ln_stats["bindings"],
            "learning_journal_bytes": ln_stats["journal_bytes"],
            "learning_capacity_percent": ln_stats["capacity_percent"],
            "snapshot_id": snapshot.snapshot_id,
        },
        "timings_ms": {
            "runtime_open": round(rt_open_ms, 2),
            "knowledge_open": round(kn_open_ms, 2),
            "learning_open": round(ln_open_ms, 2),
            "total_store_open": round(rt_open_ms + kn_open_ms + ln_open_ms, 2),
            "knowledge_snapshot_and_published": round(snap_ms, 2),
            "runtime_rebuild_all_runs": round(rebuild_ms, 2),
            "usage_collection": round(usage_ms, 2),
            "full_learning_acceptance_audit": round(audit_ms, 2),
            "offline_hash_retrieval_after_cold_cache": retrieval_ms,
        },
        "usage_version": usage_version,
        "memory_bytes": {
            "process_current_rss_bytes": rss["current_rss_bytes"],
            "process_peak_rss_bytes": rss["peak_rss_bytes"],
            "python_peak_traced_bytes": int(traced_peak),
        },
        "caption_duplication": caption_dup,
    }


def _seed_and_benchmark_size(size: int) -> dict[str, Any]:
    with _temporary_directory(prefix=f"insrc-c6-scale-{size}-") as root:
        t_seed_0 = time.perf_counter()
        knowledge = KnowledgeStore(root / "knowledge")
        learning = LearningStore(root / "learning", knowledge.store_id)
        try:
            for start in range(0, size, 25):
                batch_revs: list[ExperienceRevision] = []
                for idx in range(start, min(start + 25, size)):
                    op = uuid5(NAMESPACE_URL, f"insrc.c6.scale/{size}/seed/{idx}")
                    batch_revs.append(
                        ExperienceRevision(
                            experience_id=uuid5(op, "exp"),
                            revision_id=uuid5(op, "rev"),
                            parent_revision_ids=(),
                            source_event_refs=(uuid5(op, "src"),),
                            import_sources=(),
                            producer=Producer(kind="c6-synthetic-scale", version="1"),
                            text=(
                                f"Synthetic calibration procedure #{idx:04d}: inspect domain axes "
                                "and verify bounds before computing result."
                            ),
                            created_at=_BENCH_TIME,
                        )
                    )
                batch_op = uuid5(NAMESPACE_URL, f"insrc.c6.scale/{size}/create/{start}")
                created = knowledge.execute(
                    KnowledgeCommand(
                        operation_id=batch_op,
                        kind=MutationKind.CREATE,
                        created_at=_BENCH_TIME,
                        decision_ref="c6-synthetic-scale",
                        reason="Seed synthetic scale benchmark entries.",
                        revisions=tuple(batch_revs),
                    )
                )
                by_rev = {item.revision_id: item.transition_id for item in created.transitions}
                for idx_in_batch, rev in enumerate(batch_revs):
                    pub_op = uuid5(
                        NAMESPACE_URL, f"insrc.c6.scale/{size}/publish/{start + idx_in_batch}"
                    )
                    knowledge.execute(
                        KnowledgeCommand(
                            operation_id=pub_op,
                            kind=MutationKind.PUBLISH,
                            expected=(
                                ExpectedTransition(
                                    revision_id=rev.revision_id,
                                    transition_id=by_rev[rev.revision_id],
                                ),
                            ),
                            created_at=_BENCH_TIME,
                            decision_ref="c6-synthetic-scale",
                            reason="Publish synthetic scale benchmark entry.",
                        )
                    )
            cand_op = uuid5(NAMESPACE_URL, f"insrc.c6.scale/{size}/candidate")
            cand_rev = ExperienceRevision(
                experience_id=uuid5(cand_op, "exp"),
                revision_id=uuid5(cand_op, "rev"),
                parent_revision_ids=(),
                source_event_refs=(uuid5(cand_op, "src"),),
                import_sources=(),
                producer=Producer(kind="c6-synthetic-scale", version="1"),
                text="Candidate rule for incremental maintenance scale check.",
                created_at=_BENCH_TIME,
            )
            knowledge.execute(
                KnowledgeCommand(
                    operation_id=cand_op,
                    kind=MutationKind.CREATE,
                    created_at=_BENCH_TIME,
                    decision_ref="c6-synthetic-scale",
                    reason="Create single incremental candidate.",
                    revisions=(cand_rev,),
                )
            )
        finally:
            learning.close()
            knowledge.close()
        seed_ms = (time.perf_counter() - t_seed_0) * 1000.0

        t_reopen_0 = time.perf_counter()
        knowledge = KnowledgeStore(root / "knowledge")
        learning = LearningStore(root / "learning", knowledge.store_id)
        pre_reopen_ms = (time.perf_counter() - t_reopen_0) * 1000.0
        try:
            retrieval_ms, _ = asyncio.run(
                _probe_retrieval(knowledge, learning, "inspect domain axes before compute")
            )
            maint_op = uuid5(NAMESPACE_URL, f"insrc.c6.scale/{size}/maintain")
            scope_id = uuid5(maint_op, "scope")
            executor = TextExecutor(
                learning,
                WorkflowFixtureGateway(),
                scope_id,
                GenerationBudget(
                    max_calls=128,
                    max_reserved_output_tokens=524288,
                    max_local_attempts=256,
                ),
            )
            policy = MaintenancePolicyV4(
                incremental_min_similarity=0.99,
                reduce_min_similarity=0.99,
                refine_cross_group_min_similarity=0.99,
                top_k=10,
                max_rounds=1,
                reduce_max_rounds=1,
                refine_max_rounds=1,
                max_model_calls=128,
                max_model_output_tokens=524288,
                max_embedding_calls=128,
            )
            t_maint_0 = time.perf_counter()
            asyncio.run(
                maintain(
                    knowledge,
                    learning,
                    maint_op,
                    executor=executor,
                    embedding=HashEmbedding(),
                    candidate_ids=(cand_rev.revision_id,),
                    created_at=_BENCH_TIME,
                    policy=policy,
                    gate=SemanticMaintenanceGate(),
                    trigger=MaintenanceTrigger(kind="batch_end"),
                )
            )
            maintain_ms = (time.perf_counter() - t_maint_0) * 1000.0
            ln_stats = learning.statistics()
            kn_stats = knowledge.statistics()
        finally:
            learning.close()
            knowledge.close()

        t_post_0 = time.perf_counter()
        with (
            KnowledgeStore(root / "knowledge") as kn2,
            LearningStore(root / "learning", kn2.store_id) as ln2,
        ):
            post_published = len(kn2.published())
            _ = ln2.statistics()
        post_reopen_ms = (time.perf_counter() - t_post_0) * 1000.0

        kn_db_bytes = (root / "knowledge" / "knowledge.sqlite").stat().st_size
        ln_db_bytes = (root / "learning" / "learning.sqlite").stat().st_size
        rss = process_memory_bytes()
        return {
            "active_seed_entries": size,
            "post_maintain_published_entries": post_published,
            "knowledge_operations": kn_stats["operations"],
            "learning_entries": ln_stats["entries"],
            "learning_journal_bytes": ln_stats["journal_bytes"],
            "learning_capacity_percent": ln_stats["capacity_percent"],
            "sqlite_bytes": {
                "knowledge": kn_db_bytes,
                "learning": ln_db_bytes,
            },
            "timings_ms": {
                "seed": round(seed_ms, 2),
                "reopen_before_maintain": round(pre_reopen_ms, 2),
                "retrieval_build_and_search": retrieval_ms,
                "maintain_batch_end": round(maintain_ms, 2),
                "reopen_after_maintain": round(post_reopen_ms, 2),
            },
            "memory_bytes": rss,
        }


async def _bench_pool(workers: int, task_count: int = 16) -> dict[str, Any]:
    config = PoolConfig(
        workers=workers,
        queue_capacity=max(workers, task_count),
        foreground_slots=1 if workers > 1 else 0,
    )
    t0 = time.perf_counter()
    async with BoundedPool(config) as pool:
        tickets = []
        for idx in range(task_count):

            async def _work() -> None:
                await asyncio.sleep(0.002)

            tickets.append(await pool.submit(f"scale-task-{workers}-{idx}", _work))
        for ticket in tickets:
            await ticket.wait()
        snap = pool.snapshot()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    exec_samples_raw = snap.get("execution_ms")
    exec_samples = (
        sorted(float(x) for x in exec_samples_raw) if isinstance(exec_samples_raw, list) else []
    )
    p50 = exec_samples[math.ceil(0.5 * len(exec_samples)) - 1] if exec_samples else 0.0
    p95 = exec_samples[math.ceil(0.95 * len(exec_samples)) - 1] if exec_samples else 0.0
    return {
        "workers": workers,
        "foreground_slots": config.foreground_slots,
        "tasks_completed": snap["completed"],
        "peak_active": snap["peak_active"],
        "elapsed_ms": round(elapsed_ms, 2),
        "task_execution_p50_ms": round(p50, 3),
        "task_execution_p95_ms": round(p95, 3),
    }


def measure_synthetic_scale(
    sizes: tuple[int, ...] = (10, 50, 100),
    workers_list: tuple[int, ...] = (1, 2, 4),
) -> dict[str, Any]:
    """Benchmark synthetic library scale and BoundedPool worker concurrency in temp dirs."""
    own_trace = not tracemalloc.is_tracing()
    if own_trace:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()
    try:
        library_rows = [_seed_and_benchmark_size(size) for size in sizes]
        pool_rows = [asyncio.run(_bench_pool(workers)) for workers in workers_list]
        _, traced_peak = tracemalloc.get_traced_memory()
    finally:
        if own_trace:
            tracemalloc.stop()
    rss = process_memory_bytes()
    return {
        "library_scale": library_rows,
        "concurrency_pool": pool_rows,
        "process_memory_bytes": rss,
        "python_peak_traced_bytes": int(traced_peak),
        "store_limits_envelope": {
            "learning_max_entries": MAX_ENTRIES,
            "learning_max_journal_bytes": MAX_JOURNAL_BYTES,
            "learning_max_database_bytes": MAX_DATABASE_BYTES,
            "note": (
                "Opening a store validates and replays the complete append-only SQLite journal; "
                "larger limits raise ceiling without replacing compaction or bounded indexing."
            ),
        },
    }


def _parse_real_store(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Expected label=path, got {spec!r}")
    label, raw_path = spec.split("=", 1)
    return label.strip(), Path(raw_path.strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--real-store",
        action="append",
        default=[],
        help="Optional label=path store root to copy and benchmark without modifying source.",
    )
    parser.add_argument(
        "--synthetic-sizes",
        default="10,50,100",
        help="Comma-separated active library sizes for synthetic scale benchmark.",
    )
    parser.add_argument(
        "--workers",
        default="1,2,4",
        help="Comma-separated BoundedPool worker counts.",
    )
    parser.add_argument("--output", type=Path, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    real_reports = []
    for item in args.real_store:
        label, path = _parse_real_store(item)
        real_reports.append(measure_real_store(label, path))

    sizes = tuple(int(part.strip()) for part in args.synthetic_sizes.split(",") if part.strip())
    workers_list = tuple(int(part.strip()) for part in args.workers.split(",") if part.strip())
    synthetic_report = measure_synthetic_scale(sizes=sizes, workers_list=workers_list)

    report: dict[str, Any] = {
        "schema_version": "insrc.c6-scale-benchmark/v1",
        "measured_at": "2026-12-04",
        "external_calls": 0,
        "real_stores": real_reports,
        "synthetic_scale": synthetic_report,
    }
    encoded = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
