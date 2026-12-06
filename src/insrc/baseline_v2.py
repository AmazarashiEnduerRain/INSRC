"""Frozen, repeatable offline v2 baseline (C1-C6 full stack, RSS & auditable caption cache)."""

import asyncio
import io
import json
import math
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from uuid import NAMESPACE_URL, UUID, uuid5

import httpx
from PIL import Image

from insrc.adapters.fakes import Reply, ScriptedModel
from insrc.adapters.images import ingest_bytes
from insrc.adapters.openai_compatible import ModelConfig
from insrc.adapters.registry import (
    ToolEvidence,
    ToolOutput,
    ToolRegistry,
    ToolSpec,
    object_schema,
)
from insrc.demo import demo_context
from insrc.domain.codec import ContractError, json_bytes, require, strict_json, to_data
from insrc.domain.contracts import RunContext, ToolCall
from insrc.domain.hashing import sha256_bytes
from insrc.durable.contracts import CallPolicy, QueryStatus, RecoveryKind
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.experiments.application import run_experiment
from insrc.experiments.manifest import ExperimentSelection, prepare_experiment_source
from insrc.experiments.usage import AUDIT_USAGE_VERSION, experiment_usage
from insrc.experiments.usage_audit import USAGE_AUDIT_PROFILE
from insrc.files import write_once
from insrc.knowledge.contracts import canonical, digest
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.accumulation import AccumulationPolicy, accumulate
from insrc.learning.caption_cache import CAPTION_CACHE_PROFILE
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.experience import CRITIQUE_REFERENCE_PROFILE_V2, OPERATIONS_VERSION_V2
from insrc.learning.feedback_prompts import DIRECT_FEEDBACK_PROFILE_V4
from insrc.learning.generation import TextReply, profile_prompt_text, profile_prompt_version
from insrc.learning.generation_correction import REWRITE_PROFILE_V2
from insrc.learning.maintenance import MaintenancePolicyV4
from insrc.learning.maintenance_demo import NOW, run_maintenance_demo
from insrc.learning.maintenance_prompts import MAINTENANCE_PROFILE_V4, maintenance_binding
from insrc.learning.multimodal import (
    MultimodalPolicy,
    OpenAIMultimodalGateway,
    RuntimeImageResolver,
)
from insrc.learning.mutation import SemanticMaintenanceGate
from insrc.learning.output_protocol import OUTPUT_PROFILE
from insrc.learning.production import SkillPolicy, SkillSample
from insrc.learning.reading import ReadingPolicyV4
from insrc.learning.reading_protocol import READING_PROMPT_VERSION_V4, READING_PROMPTS_V4
from insrc.learning.runtime import freeze_trajectory
from insrc.learning.store import LearningStore
from insrc.process_metrics import process_memory_bytes, process_peak_rss_bytes
from insrc.workflow.config import load_workflow_config

CONTRACT_VERSION = "insrc.baseline-contract/v2"
FIXTURE_VERSION = "insrc.baseline-fixture/v2"
REPORT_VERSION = "insrc.baseline-report/v2"
FIXTURE_CONFIG_PATH = Path(__file__).with_name("baseline_v2_fixture.toml")
FIXTURE_DATA_PATH = Path(__file__).with_name("baseline_v2_fixture.json")
JUDGE_CONFIG_PATH = Path(__file__).with_name("baseline_v2_judge.toml")
CONTRACT_PATH = Path(__file__).with_name("baseline_v2_contract.json")

_PROBE_NS = uuid5(NAMESPACE_URL, "insrc:stage2-closeout:c6-baseline-v2-probe/v1")
_PROBE_CROP = ToolSpec(
    name="crop",
    description="Deterministic offline probe crop tool.",
    schema_json=object_schema({"step": {"type": "integer", "minimum": 1, "maximum": 10}}),
    recovery=RecoveryKind.READ_ONLY,
)


class _ProbeCropBackend:
    version = "baseline-v2-crop/v1"

    def __init__(self, image_bytes: bytes) -> None:
        self.image_bytes = image_bytes

    async def invoke(
        self,
        context: RunContext,
        call: ToolCall,
        policy: CallPolicy,
        attempt: UUID,
        commit_event: UUID,
        start_event: UUID,
    ) -> ToolOutput:
        return ToolOutput(text="cropped region", images=(self.image_bytes,))

    async def reconcile(
        self,
        context: RunContext,
        call: ToolCall,
        policy: CallPolicy,
        attempt: UUID,
        query: UUID,
    ) -> ToolEvidence:
        return ToolEvidence(QueryStatus.UNKNOWN)


class _ProbeTextGateway:
    identity = "baseline-v2-probe-text/v1"
    max_output_tokens = 256

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def generate(self, operation: str, inputs_json: str) -> TextReply:
        await asyncio.sleep(0)
        self.calls.append(operation)
        if operation == "critique":
            text = canonical({"operations": []})
        elif operation in {"extract", "merge", "refine"}:
            text = (
                "# Workflow\nCheck image dimensions before concluding.\n\n"
                "# Checks\nVerify tool evidence matches visual context.\n\n"
                "# Failure cases\nDo not guess unseen object counts."
            )
        else:
            text = "Observed shared image features and deterministic crop steps cleanly."
        return TextReply(status="succeeded", text=text, may_have_been_sent=False)


def _png_bytes(color: str) -> bytes:
    stream = io.BytesIO()
    with Image.new("RGB", (16, 16), color) as image:
        image.save(stream, format="PNG")
    return stream.getvalue()


def _load_fixture() -> dict[str, Any]:
    data = strict_json(FIXTURE_DATA_PATH.read_text(encoding="utf-8"))
    require(
        isinstance(data, dict)
        and data.get("schema_version") == FIXTURE_VERSION
        and data.get("version") == "2"
        and data.get("semantic_quality_verified") is False
        and data.get("external_calls") == 0
        and isinstance(data.get("train_sample_ids"), list)
        and len(data["train_sample_ids"]) == 4
        and isinstance(data.get("eval_sample_ids"), list)
        and len(data["eval_sample_ids"]) == 2
        and data.get("batch_size") == 2
        and data.get("rollouts") == 1,
        "Baseline v2 fixture tampered or unsupported",
    )
    return cast(dict[str, Any], data)


def _prompt_entry(version: str, prompt_text: str) -> dict[str, str]:
    return {"version": version, "sha256": digest(prompt_text)}


def baseline_v2_contract() -> dict[str, Any]:
    """Return the exact code-derived C6 Baseline v2 contract manifest."""
    fixture = _load_fixture()
    config = load_workflow_config(FIXTURE_CONFIG_PATH)
    manifest = config.manifest()
    gate = SemanticMaintenanceGate()
    binding = maintenance_binding(MAINTENANCE_PROFILE_V4, gate)
    require(binding is not None, "Maintenance binding required for baseline v2 contract")

    prompts: dict[str, dict[str, str]] = {}
    for operation in (
        "caption",
        "summary",
        "critique",
        "extract",
        "merge",
        "refine",
        "maintenance_incremental",
        "maintenance_reduce",
        "maintenance_refine",
    ):
        prompts[operation] = _prompt_entry(
            profile_prompt_version(
                operation,
                feedback_profile=DIRECT_FEEDBACK_PROFILE_V4,
                knowledge_output_profile=OUTPUT_PROFILE,
                maintenance_policy=binding,
            ),
            profile_prompt_text(
                operation,
                feedback_profile=DIRECT_FEEDBACK_PROFILE_V4,
                knowledge_output_profile=OUTPUT_PROFILE,
                maintenance_policy=binding,
            ),
        )
    for operation in ("decompose", "rewrite", "adapt"):
        prompts[operation] = _prompt_entry(READING_PROMPT_VERSION_V4, READING_PROMPTS_V4[operation])

    return {
        "schema_version": CONTRACT_VERSION,
        "baseline_version": "v2",
        "effective_config": manifest,
        "schemas": [
            "insrc.adapter-config/v1",
            CONTRACT_VERSION,
            FIXTURE_VERSION,
            REPORT_VERSION,
            "insrc.benchmark-prepared/v1",
            "insrc.benchmark-selection/v1",
            "insrc.embedding-config/v1",
            "insrc.evaluation/v2",
            "insrc.experiment-prepared/v1",
            "insrc.experiment-selection/v1",
            "insrc.experiment-shard/v1",
            "insrc.experiment/v1",
            "insrc.generation-correction-policy/v1",
            "insrc.judge/v2",
            "insrc.knowledge/v1",
            "insrc.learning-images/v2",
            "insrc.learning-retry/v1",
            "insrc.learning/v1",
            "insrc.maintenance-policy/v4",
            "insrc.model-io/v3",
            "insrc.reading-policy/v4",
            "insrc.runtime.projection/v5",
            "insrc.runtime/v2",
            "insrc.scheduler/v1",
            "insrc.semantic-maintenance-gate/v1",
            "insrc.workflow-config/v1",
            "insrc.workflow-request/v1",
        ],
        "prompts": prompts,
        "parsers": {
            "knowledge_output_profile": OUTPUT_PROFILE,
            "operations": OPERATIONS_VERSION_V2,
            "critique_reference_profile": CRITIQUE_REFERENCE_PROFILE_V2,
            "rewrite_contract_profile": REWRITE_PROFILE_V2,
            "reading_json": "parse_reading_json/v1",
            "strict_json": "strict-json-duplicate-key-check/v1",
        },
        "policies": {
            "usage_version": AUDIT_USAGE_VERSION,
            "usage_audit_profile": USAGE_AUDIT_PROFILE,
            "caption_cache_profile": CAPTION_CACHE_PROFILE,
            "feedback_profile": DIRECT_FEEDBACK_PROFILE_V4,
            "maintenance_prompt_profile": MAINTENANCE_PROFILE_V4,
            "execution_recipe": "workflow-session-namespaced/v1",
            "reading": manifest["reading"],
            "maintenance": manifest["maintenance"],
            "gate": manifest["gate"],
            "learning_retry": manifest["learning_retry"],
            "accumulation": manifest["accumulation"],
            "multimodal": to_data(MultimodalPolicy()),
            "reading_contract": to_data(ReadingPolicyV4(mode="raw", decompose=True, rewrite=True)),
            "maintenance_contract": to_data(
                MaintenancePolicyV4(incremental=True, reduce=True, refine=True, target_count=32)
            ),
        },
        "fixtures": {
            "config_sha256": sha256_bytes(FIXTURE_CONFIG_PATH.read_bytes()),
            "fixture_sha256": sha256_bytes(FIXTURE_DATA_PATH.read_bytes()),
            "judge_sha256": sha256_bytes(JUDGE_CONFIG_PATH.read_bytes()),
            "fixture_id_sha256": digest(fixture),
        },
    }


def verify_baseline_v2_contract() -> dict[str, Any]:
    """Fail closed if the packaged frozen Baseline v2 contract or fixtures drifted."""
    try:
        expected = strict_json(CONTRACT_PATH.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        raise ContractError("Missing or unreadable Baseline v2 contract") from None
    actual = baseline_v2_contract()
    require(actual == expected, "Baseline v2 contract drift")
    return actual


def _prepare_shards(root: Path, fixture: dict[str, Any]) -> tuple[Path, Path]:
    prep_root = root / "prepared"
    source_root = prep_root / "sources"
    source_root.mkdir(parents=True, exist_ok=True)
    shard_paths: list[Path] = []
    specs = (
        ("training", "train", tuple(fixture["train_sample_ids"]), "train.json", "train-out"),
        ("evaluation", "test", tuple(fixture["eval_sample_ids"]), "eval.json", "eval-out"),
    )
    for purpose, split, sample_ids, filename, out_name in specs:
        source_file = source_root / filename
        rows = [
            {
                "doc_id": sid,
                "problem": fixture["question"],
                "images": [],
                "solution": fixture["expected_answer"],
            }
            for sid in sample_ids
        ]
        source_bytes = json_bytes(rows)
        write_once(source_file, source_bytes)
        selection = ExperimentSelection(
            dataset="insrc-baseline-v2-fixture",
            dataset_revision="0" * 40,
            source_url="https://example.invalid/insrc/baseline-v2/samples.json",
            source_sha256=sha256_bytes(source_bytes),
            license_notice="Synthetic fixture authored for INSRC Baseline v2 verification.",
            split=split,
            purpose=purpose,
            selection_rule="Explicit ordered Baseline v2 fixture IDs.",
            sample_ids=sample_ids,
            image_hashes=(),
            rollouts=fixture["rollouts"],
        )
        receipt = prepare_experiment_source(
            source_file, source_root, prep_root / out_name, selection
        )
        prepared_paths = cast(list[str], receipt["prepared_paths"])
        shard_paths.append(Path(prepared_paths[0]))
    return shard_paths[0], shard_paths[1]


async def _ensure_probe_rollout_async(
    runtime: RuntimeStore,
    learning: LearningStore,
    *,
    index: int,
    question: str,
    orig_png: bytes,
    tool_png: bytes,
    tool_calls: int,
) -> tuple[RunContext, KnowledgeArtifact]:
    run_id = uuid5(_PROBE_NS, f"rollout/{index}")
    base = demo_context()
    key = uuid5(_PROBE_NS, f"trajectory-binding/{index}")
    saved = learning.binding(key)
    if saved is not None:
        context = replace(base, run_id=run_id, external_task_id="c6-probe-sample")
        return context, saved
    orig_ref = ingest_bytes(
        runtime.files,
        orig_png,
        run_id=run_id,
        action_id=None,
        artifact_id=uuid5(_PROBE_NS, f"rollout/{index}/orig"),
    )
    context = replace(
        base,
        run_id=run_id,
        external_task_id="c6-probe-sample",
        input=replace(
            base.input,
            message_id=uuid5(run_id, "input"),
            text=question,
            images=(orig_ref,),
        ),
        config=replace(base.config, allowed_tools=("crop",)),
    )
    replies: tuple[Reply, ...] = tuple(
        Reply(calls=(("crop", json.dumps({"step": idx + 1})),)) for idx in range(tool_calls)
    ) + (Reply(text="<answer>42</answer>"),)
    tools = ToolRegistry(runtime, ((_PROBE_CROP, _ProbeCropBackend(tool_png)),))
    await DurableRollout(context, runtime, ScriptedModel(replies), tools).run()
    frozen = learning.put(freeze_trajectory(runtime, context.run_id))
    learning.bind(key, frozen.artifact_id)
    return context, frozen


async def _run_caption_cache_probe(probe_root: Path) -> dict[str, Any]:
    orig_png = _png_bytes("red")
    tool_png = _png_bytes("blue")
    question = "Count distinct bounded red and blue regions carefully."
    http_calls_this_invocation = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls_this_invocation
        http_calls_this_invocation += 1
        wire = strict_json(request.content.decode())
        content = wire["messages"][1]["content"]
        image_blocks = [item for item in content if item["type"] == "image_url"]
        label = "PROBE_TOOL_CROP" if len(image_blocks) > 1 else "PROBE_ORIGINAL"
        payload = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": label},
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
        }
        return httpx.Response(200, json=payload)

    with (
        RuntimeStore(probe_root / "runtime", StoreLimits.fake()) as runtime,
        KnowledgeStore(probe_root / "knowledge") as knowledge,
        LearningStore(probe_root / "learning", knowledge.store_id) as learning,
    ):
        ctx1, t1 = await _ensure_probe_rollout_async(
            runtime,
            learning,
            index=1,
            question=question,
            orig_png=orig_png,
            tool_png=tool_png,
            tool_calls=2,
        )
        ctx2, t2 = await _ensure_probe_rollout_async(
            runtime,
            learning,
            index=2,
            question=question,
            orig_png=orig_png,
            tool_png=tool_png,
            tool_calls=1,
        )
        anchor_key = uuid5(_PROBE_NS, "probe-anchor")
        anchor = learning.binding(anchor_key)
        if anchor is None:
            anchor = learning.put(make_artifact("baseline-v2-probe-anchor", {"probe": "v2"}))
            learning.bind(anchor_key, anchor.artifact_id)

        caption_gw = OpenAIMultimodalGateway(
            ModelConfig(
                base_url="http://127.0.0.1:1/v1",
                model="baseline-v2-caption-mock",
                api_key_env=None,
                allow_loopback_http=True,
            ),
            RuntimeImageResolver({ctx1.run_id: runtime, ctx2.run_id: runtime}),
            transport=httpx.MockTransport(respond),
            attempt_telemetry=True,
        )
        text_gw = _ProbeTextGateway()
        op_id = uuid5(_PROBE_NS, "caption-probe-accumulate")
        result = await accumulate(
            knowledge,
            learning,
            op_id,
            (
                SkillSample(
                    external_task_id="c6-probe-sample",
                    trajectory_ids=(t1.artifact_id, t2.artifact_id),
                ),
            ),
            gateway=text_gw,
            caption_gateway=caption_gw,
            created_at=NOW,
            policy=AccumulationPolicy(skill_policy=SkillPolicy(refine_min_words=1000)),
            caption_cache_profile=CAPTION_CACHE_PROFILE,
        )
        body = artifact_body(result)
        require(body["status"] == "completed", "Baseline v2 caption probe failed")
        selected = tuple(
            item.artifact_id
            for item in learning.artifacts_since(anchor.artifact_id)
            if item.kind != "trajectory"
        )
        usage = experiment_usage(
            runtime,
            learning,
            run_ids=(),
            learning_artifact_ids=selected,
            usage_audit_profile=USAGE_AUDIT_PROFILE,
        )
        caption_role = usage["roles"]["caption"]
        cache_rows = [
            row for row in usage["call_rows"] if row["role"] == "caption" and row["cache_hit"]
        ]
        require(
            caption_role["http_attempts"] == 2 and caption_role["cache_hits"] == 3,
            "Baseline v2 caption probe cache counts mismatch",
        )
        return {
            "profile": CAPTION_CACHE_PROFILE,
            "transport_kind": "httpx-mock-transport-in-memory",
            "image_refs_total": 5,
            "http_attempts": caption_role["http_attempts"],
            "cache_hits": caption_role["cache_hits"],
            "known_total_tokens": caption_role["known_total_tokens"],
            "usage_version": usage["usage_version"],
            "usage_missing_reasons": sorted(
                {reason for row in cache_rows for reason in row["usage_missing_reasons"]}
            ),
            "mock_http_calls_this_invocation": http_calls_this_invocation,
            "text_calls_this_invocation": len(text_gw.calls),
        }


def _storage_summary(root: Path) -> dict[str, int]:
    total_bytes = 0
    sqlite_bytes = 0
    blob_bytes = 0
    blob_count = 0
    for item in root.rglob("*"):
        if not item.is_file():
            continue
        size = item.stat().st_size
        total_bytes += size
        if item.suffix in {".sqlite", ".sqlite-wal", ".sqlite-shm"} or item.name.endswith(
            (".sqlite", ".sqlite-wal", ".sqlite-shm")
        ):
            sqlite_bytes += size
        elif "blobs" in item.parts:
            blob_bytes += size
            blob_count += 1
    return {
        "total_bytes": total_bytes,
        "sqlite_bytes": sqlite_bytes,
        "blob_bytes": blob_bytes,
        "blob_count": blob_count,
    }


def _verify_fixture_metrics(metrics: dict[str, Any], fixture: dict[str, Any]) -> None:
    """A completed evaluation is not sufficient for the fixed arithmetic regression."""
    samples = len(fixture["eval_sample_ids"])
    requested = samples * fixture["rollouts"]
    expected = {
        "requested_samples": samples,
        "requested": requested,
        "completed": requested,
        "scored": requested,
        "correct": requested,
        "incorrect": 0,
        "missing": 0,
        "unanswered": 0,
        "judge_unknown": 0,
        "missing_reference": 0,
        "completed_unjudged": 0,
    }
    require(
        all(
            type(metrics.get(key)) is int and metrics[key] == value
            for key, value in expected.items()
        )
        and metrics.get("run_status")
        == {
            "completed": requested,
            "failed": 0,
            "missing": 0,
            "pending": 0,
            "recovery_blocked": 0,
            "running": 0,
        },
        "Baseline v2 synthetic arithmetic or coverage regression",
    )


async def run_baseline_v2(root: Path) -> dict[str, Any]:
    """Run and replay the frozen C6 offline v2 baseline with RSS and usage/v3 accounting."""
    contract = verify_baseline_v2_contract()
    fixture = _load_fixture()
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    own_trace = not tracemalloc.is_tracing()
    if own_trace:
        tracemalloc.start()
    started = time.perf_counter()
    times: dict[str, float] = {}
    try:
        t0 = time.perf_counter()
        prepared = _prepare_shards(root, fixture)
        times["prepare"] = time.perf_counter() - t0

        exp_root = root / "experiment"
        already_initialized = (exp_root / "learning").exists()

        if not already_initialized:
            t0 = time.perf_counter()
            dry = await run_experiment(
                exp_root,
                FIXTURE_CONFIG_PATH,
                prepared,
                phase="train",
                dry_run=True,
                batch_size=fixture["batch_size"],
                workers=1,
            )
            times["dry_run"] = time.perf_counter() - t0
            require(dry["status"] == "validated", "Baseline v2 dry-run failed")

        t0 = time.perf_counter()
        trained = await run_experiment(
            exp_root,
            FIXTURE_CONFIG_PATH,
            prepared,
            phase="train",
            resume=already_initialized,
            batch_size=fixture["batch_size"],
            workers=1,
        )
        times["train"] = time.perf_counter() - t0
        require(trained["status"] == "ready", "Baseline v2 train failed")

        t0 = time.perf_counter()
        scored = await run_experiment(
            exp_root,
            FIXTURE_CONFIG_PATH,
            prepared,
            phase="evaluate-scored",
            resume=True,
            batch_size=fixture["batch_size"],
            workers=1,
            judge_config_path=JUDGE_CONFIG_PATH,
        )
        times["evaluate_scored"] = time.perf_counter() - t0
        require(scored["status"] == "completed", "Baseline v2 evaluate-scored failed")
        _verify_fixture_metrics(scored["metrics"], fixture)

        t0 = time.perf_counter()
        reported = await run_experiment(
            exp_root,
            FIXTURE_CONFIG_PATH,
            prepared,
            phase="report",
            resume=True,
            batch_size=fixture["batch_size"],
            workers=1,
            judge_config_path=JUDGE_CONFIG_PATH,
        )
        times["report"] = time.perf_counter() - t0
        require(reported["status"] == "completed", "Baseline v2 report failed")

        t0 = time.perf_counter()
        audited = await run_experiment(
            exp_root,
            FIXTURE_CONFIG_PATH,
            prepared,
            phase="audit-usage",
            resume=True,
            batch_size=fixture["batch_size"],
            workers=1,
        )
        times["audit_usage"] = time.perf_counter() - t0
        require(
            audited["status"] == "completed"
            and audited["audit_only"] is True
            and audited["usage"] == scored["usage"]
            and audited["usage"] == reported["usage"],
            "Baseline v2 audit-usage mismatch",
        )

        # Idempotent zero-call replay verification.
        t0 = time.perf_counter()
        replay_train = await run_experiment(
            exp_root,
            FIXTURE_CONFIG_PATH,
            prepared,
            phase="train",
            resume=True,
            batch_size=fixture["batch_size"],
            workers=1,
        )
        replay_scored = await run_experiment(
            exp_root,
            FIXTURE_CONFIG_PATH,
            prepared,
            phase="evaluate-scored",
            resume=True,
            batch_size=fixture["batch_size"],
            workers=1,
            judge_config_path=JUDGE_CONFIG_PATH,
        )
        replay_audit = await run_experiment(
            exp_root,
            FIXTURE_CONFIG_PATH,
            prepared,
            phase="audit-usage",
            resume=True,
            batch_size=fixture["batch_size"],
            workers=1,
        )
        times["replay"] = time.perf_counter() - t0
        require(
            not any(replay_train["calls_this_process"].values())
            and not any(replay_scored["calls_this_process"].values())
            and not any(replay_audit["calls_this_process"].values())
            and replay_train["status"] == "ready"
            and replay_scored["report_id"] == scored["report_id"]
            and replay_audit["report_id"] == audited["report_id"]
            and replay_audit["usage"] == audited["usage"],
            "Baseline v2 replay violated zero-call immutability",
        )

        t0 = time.perf_counter()
        four_arms = await run_maintenance_demo(root / "four-arms")
        times["four_arms"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        caption_probe = await _run_caption_cache_probe(root / "caption-cache-probe")
        times["caption_cache_probe"] = time.perf_counter() - t0

        _, traced_peak = tracemalloc.get_traced_memory()
        proc_mem = process_memory_bytes()
        peak_rss = process_peak_rss_bytes()
        ordered = sorted(times.values())
        storage = _storage_summary(root)

        return {
            "status": "completed",
            "schema_version": REPORT_VERSION,
            "baseline_version": "v2",
            "replayed_invocation": already_initialized,
            "contract_sha256": digest(contract),
            "fixture": fixture,
            "fixtures": contract["fixtures"],
            "prompts": contract["prompts"],
            "schemas": contract["schemas"],
            "parsers": contract["parsers"],
            "policies": contract["policies"],
            "experiment": {
                "train_report_id": trained["report_id"],
                "train_post_eval_report_id": replay_train["report_id"],
                "evaluate_report_id": scored["report_id"],
                "audit_report_id": audited["report_id"],
                "metrics": scored["metrics"],
                "train_calls_this_invocation": trained["calls_this_process"],
                "replay_calls_this_invocation": {
                    "train": replay_train["calls_this_process"],
                    "evaluate_scored": replay_scored["calls_this_process"],
                    "audit_usage": replay_audit["calls_this_process"],
                },
            },
            "usage": audited["usage"],
            "caption_cache_probe": caption_probe,
            "maintenance_comparison": four_arms,
            "measurements_this_process": {
                "elapsed_seconds": time.perf_counter() - started,
                "process_working_set_bytes": proc_mem["current_rss_bytes"],
                "process_peak_rss_bytes": peak_rss,
                "memory_scope": "process-peak-working-set-rss",
                "python_peak_traced_bytes": traced_peak,
                "stage_seconds": times,
                "stage_p50_seconds": ordered[math.ceil(0.5 * len(ordered)) - 1],
                "stage_p95_seconds": ordered[math.ceil(0.95 * len(ordered)) - 1],
                "latency_scope": "heterogeneous-local-stages-not-interaction-sla",
                "storage_bytes": storage,
            },
            "external_calls": 0,
            "semantic_quality_verified": False,
        }
    finally:
        if own_trace:
            tracemalloc.stop()
