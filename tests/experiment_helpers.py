"""Small frozen benchmark shards for offline experiment integration tests."""

import hashlib
import json
from pathlib import Path

from PIL import Image

from insrc.evaluation.benchmark import BenchmarkSelection, prepare_benchmark
from insrc.evaluation.contracts import ImageInput
from insrc.workflow.fixtures import QUESTION


def fixture_config(root: Path) -> Path:
    path = root / "workflow.toml"
    path.write_text(
        '[workflow]\nprofile="fixture"\nfeedback_profile="rollout/v1"\n'
        'knowledge_output_profile="compatible/v2"\nmaintenance_prompt_profile="policy-aware/v2"\n'
        "[maintenance]\nreduce=false\nrefine=false\n"
        "[accumulation.skill_policy]\nrefine_min_words=10000\n",
        encoding="utf-8",
    )
    return path


def prepared_shard(
    root: Path,
    name: str,
    ids: tuple[str, ...],
    *,
    role: str = "training",
    answer: str = "42",
    images: bool = False,
    rollouts: int = 1,
) -> Path:
    source_root = root / (name + "-source")
    source_root.mkdir()
    pinned: tuple[ImageInput, ...] = ()
    if images:
        with Image.new("RGB", (32, 24), "white") as image:
            image.save(source_root / "input.png")
        pinned = (
            ImageInput(
                path="input.png",
                sha256=hashlib.sha256((source_root / "input.png").read_bytes()).hexdigest(),
            ),
        )
    source = source_root / "samples.json"
    source.write_text(
        json.dumps(
            [
                {
                    "doc_id": sample_id,
                    "problem": QUESTION,
                    "images": ["input.png"] if images else [],
                    "solution": answer,
                }
                for sample_id in ids
            ]
        ),
        encoding="utf-8",
    )
    selection = BenchmarkSelection(
        dataset="offline-fixture",
        dataset_revision="a" * 40,
        source_url="https://example.test/dataset/samples.json",
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        license_notice="Synthetic fixture authored for this test.",
        split="train" if role == "training" else "test",
        purpose=role,
        selection_rule="Explicit ordered synthetic fixture IDs.",
        sample_ids=ids,
        image_hashes=pinned,
        rollouts=rollouts,
    )
    destination = root / name
    prepare_benchmark(source, source_root, destination, selection)
    return destination
