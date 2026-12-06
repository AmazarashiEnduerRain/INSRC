"""Tests for cross-platform RSS helper and C6 real-store/synthetic scale benchmarks."""

import asyncio
import hashlib
import json
from pathlib import Path
from uuid import uuid4, uuid5

from scripts.benchmark_c6_scale import main as benchmark_main
from scripts.benchmark_c6_scale import measure_real_store, measure_synthetic_scale

from insrc.adapters.http import json_bytes
from insrc.domain.codec import to_data
from insrc.domain.model_io import ModelUsage
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.experiments.cli import main as experiment_cli
from insrc.experiments.manifest import ExperimentSelection
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.budget import GenerationBudget
from insrc.learning.generation import TextExecutor, TextReply
from insrc.learning.store import LearningStore
from insrc.process_metrics import process_memory_bytes, process_peak_rss_bytes
from insrc.workflow.fixtures import QUESTION, WorkflowFixtureGateway


class _CaptionTestGateway(WorkflowFixtureGateway):
    identity = "c6-scale-test-caption/v1"

    async def generate(self, operation: str, inputs_json: str) -> TextReply:
        if operation == "caption":
            return TextReply(
                status="succeeded",
                text="Simulated caption description.",
                usage=ModelUsage(input_tokens=100, output_tokens=25, total_tokens=125),
            )
        return await super().generate(operation, inputs_json)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_process_memory_bytes_returns_positive_rss() -> None:
    metrics = process_memory_bytes()
    assert set(metrics) == {"current_rss_bytes", "peak_rss_bytes"}
    current = metrics["current_rss_bytes"]
    assert metrics["peak_rss_bytes"] > 0
    assert process_peak_rss_bytes() > 0
    if current is not None:
        assert current > 0
        assert metrics["peak_rss_bytes"] >= current
        assert process_peak_rss_bytes() >= current


def test_measure_real_store_preserves_source_and_quantifies_caption_duplication(
    tmp_path: Path,
) -> None:
    src_root = tmp_path / "src"
    src_root.mkdir()
    data_file = src_root / "samples.json"
    data_file.write_bytes(json_bytes([{"doc_id": "s0", "problem": QUESTION, "solution": "42"}]))
    selection = ExperimentSelection(
        dataset="c6-scale-test",
        dataset_revision="a" * 40,
        source_url="https://example.test/c6.json",
        source_sha256=_sha256_file(data_file),
        license_notice="Synthetic fixture for C6 scale test.",
        split="train",
        purpose="training",
        selection_rule="Ordered synthetic sample.",
        sample_ids=("s0",),
        image_hashes=(),
        rollouts=1,
    )
    sel_file = src_root / "selection.json"
    sel_file.write_bytes(json_bytes(to_data(selection)))
    prep_dir = tmp_path / "prep"
    assert (
        experiment_cli(
            [
                "prepare",
                "--source",
                str(data_file),
                "--image-root",
                str(tmp_path),
                "--selection",
                str(sel_file),
                "--output",
                str(prep_dir),
            ]
        )
        == 0
    )
    config_path = Path(__file__).resolve().parents[1] / "configs" / "workflow.c5-v4.fixture.toml"
    store_dir = tmp_path / "store"
    prepared_shard = prep_dir / "shards" / "0000"
    assert (
        experiment_cli(
            [
                "train",
                "--config",
                str(config_path),
                "--store",
                str(store_dir),
                "--prepared",
                str(prepared_shard),
            ]
        )
        == 0
    )

    with (
        KnowledgeStore(store_dir / "knowledge") as knowledge,
        LearningStore(store_dir / "learning", knowledge.store_id) as learning,
    ):
        executor = TextExecutor(
            learning,
            _CaptionTestGateway(),
            uuid4(),
            GenerationBudget(max_calls=16, max_reserved_output_tokens=16384),
        )
        orig_ref = {
            "artifact_id": str(uuid4()),
            "run_id": str(uuid4()),
            "action_id": None,
            "media_type": "image/png",
            "byte_size": 256,
            "sha256": "1" * 64,
            "width": 64,
            "height": 64,
        }
        tool_ref_a = {
            "artifact_id": str(uuid4()),
            "run_id": orig_ref["run_id"],
            "action_id": str(uuid4()),
            "media_type": "image/jpeg",
            "byte_size": 128,
            "sha256": "2" * 64,
            "width": 32,
            "height": 32,
        }
        tool_ref_b = {**tool_ref_a, "artifact_id": str(uuid4()), "action_id": str(uuid4())}
        base_inputs: dict[str, object] = {
            "question": QUESTION,
            "image_refs": [tool_ref_a, orig_ref],
            "trajectory_id": "traj-0",
        }
        within_dup_inputs: dict[str, object] = {
            "question": QUESTION,
            "image_refs": [tool_ref_b, orig_ref],
            "trajectory_id": "traj-0",
        }
        cross_dup_inputs: dict[str, object] = {
            "question": QUESTION,
            "image_refs": [
                {**tool_ref_a, "run_id": str(uuid4())},
                {**orig_ref, "run_id": str(uuid4())},
            ],
            "trajectory_id": "traj-1",
        }

        async def _run_captions() -> None:
            await executor.try_run(uuid5(uuid4(), "cap0"), "caption", base_inputs)
            await executor.try_run(uuid5(uuid4(), "cap1"), "caption", within_dup_inputs)
            await executor.try_run(uuid5(uuid4(), "cap2"), "caption", cross_dup_inputs)

        asyncio.run(_run_captions())

    before_hashes = {
        sub: _sha256_file(store_dir / sub)
        for sub in (
            "runtime/runtime.sqlite",
            "knowledge/knowledge.sqlite",
            "learning/learning.sqlite",
        )
    }
    _ = StoreLimits.fake()
    _ = RuntimeStore

    report = measure_real_store("synthetic", store_dir)
    assert report["source_hashes_verified_unchanged"] is True
    for sub, expected in before_hashes.items():
        assert _sha256_file(store_dir / sub) == expected

    dup = report["caption_duplication"]
    assert dup["caption_calls"] == 3
    assert dup["reusable_within_same_trajectory_calls"] == 1
    assert dup["reusable_cross_trajectory_calls"] == 1
    assert dup["reusable_duplicate_calls"] == 2
    assert dup["reusable_saved_caption_tokens"] == 250
    assert report["memory_bytes"]["process_peak_rss_bytes"] > 0
    assert report["timings_ms"]["full_learning_acceptance_audit"] >= 0.0


def test_measure_synthetic_scale_and_cli_output(tmp_path: Path) -> None:
    report = measure_synthetic_scale(sizes=(5, 10), workers_list=(1, 2))
    assert len(report["library_scale"]) == 2
    assert report["library_scale"][0]["active_seed_entries"] == 5
    assert report["library_scale"][1]["active_seed_entries"] == 10
    assert len(report["concurrency_pool"]) == 2
    assert report["process_memory_bytes"]["peak_rss_bytes"] > 0

    output = tmp_path / "scale.json"
    code = benchmark_main(["--synthetic-sizes", "5", "--workers", "1", "--output", str(output)])
    assert code == 0
    written = json.loads(output.read_text(encoding="utf-8"))
    assert written["schema_version"] == "insrc.c6-scale-benchmark/v1"
    assert written["external_calls"] == 0
    assert written["real_stores"] == []
    assert len(written["synthetic_scale"]["library_scale"]) == 1
