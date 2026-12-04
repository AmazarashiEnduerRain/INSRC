"""Synthetic import fixtures; never presented as genuine benchmark evidence."""

import io
import runpy
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from insrc.domain.codec import ContractError, json_bytes, to_data
from insrc.domain.hashing import sha256_bytes
from insrc.evaluation.benchmark import (
    BenchmarkSelection,
    prepare_benchmark,
    read_selection,
    verify_prepared,
)
from insrc.evaluation.contracts import ImageInput


def fixture(tmp_path: Path) -> tuple[Path, Path, BenchmarkSelection]:
    images = tmp_path / "source-images"
    images.mkdir()
    output = io.BytesIO()
    with Image.new("RGB", (12, 12), "white") as image:
        image.save(output, format="PNG")
    payload = output.getvalue()
    (images / "fixture.png").write_bytes(payload)
    rows = [
        {"doc_id": "unselected", "problem": "unused", "images": [], "solution": "unused"},
        {
            "doc_id": "synthetic-1",
            "problem": "<image>\nWhich color?",
            "images": ["fixture.png"],
            "solution": "PRIVATE_LABEL_WHITE",
            "data_source": "synthetic",
        },
        {"doc_id": "synthetic-2", "problem": "No ground truth", "images": []},
    ]
    source = tmp_path / "source.json"
    source.write_bytes(json_bytes(rows))
    selection = BenchmarkSelection(
        dataset="synthetic-import-test",
        dataset_revision="a" * 40,
        source_url="https://example.test/pinned/data.json",
        source_sha256=sha256_bytes(source.read_bytes()),
        license_notice="Locally authored test.",
        split="test-fixture",
        purpose="smoke",
        selection_rule="Explicit synthetic IDs",
        sample_ids=("synthetic-2", "synthetic-1"),
        image_hashes=(ImageInput(path="fixture.png", sha256=sha256_bytes(payload)),),
        rollouts=2,
        ks=(1, 2),
    )
    return source, images, selection


def test_import_freezes_order_labels_images_and_replays(tmp_path: Path) -> None:
    source, images, selection = fixture(tmp_path)
    destination = tmp_path / "prepared"
    receipt = prepare_benchmark(source, images, destination, selection)
    assert receipt["status"] == "prepared"
    read, spec, _ = verify_prepared(destination)
    assert read == selection and spec.rollouts == 2
    assert tuple(s.external_task_id for s in spec.samples) == selection.sample_ids
    assert spec.samples[0].expected_answer is None
    sample = spec.samples[1]
    assert sample.question == "Which color?"
    assert "PRIVATE_LABEL" not in sample.question
    assert sample.expected_answer == "PRIVATE_LABEL_WHITE"
    assert (destination / sample.images[0].path).read_bytes() == (
        images / "fixture.png"
    ).read_bytes()
    before = {
        p: (p.stat().st_mtime_ns, p.read_bytes()) for p in destination.rglob("*") if p.is_file()
    }
    assert prepare_benchmark(source, images, destination, selection) == receipt
    assert before == {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in before}
    with pytest.raises(ContractError, match="selection changed"):
        prepare_benchmark(source, images, destination, replace(selection, rollouts=3))
    assert before == {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in before}


def test_dry_run_and_failed_validation_publish_nothing(tmp_path: Path) -> None:
    source, images, selection = fixture(tmp_path)
    destination = tmp_path / "not-created"
    assert (
        prepare_benchmark(source, images, destination, selection, dry_run=True)["status"]
        == "validated"
    )
    assert not destination.exists()
    with pytest.raises(ContractError, match="source changed"):
        prepare_benchmark(source, images, destination, replace(selection, source_sha256="0" * 64))
    with pytest.raises(ContractError, match="sample not found"):
        prepare_benchmark(source, images, destination, replace(selection, sample_ids=("missing",)))
    (images / "fixture.png").write_bytes(b"modified")
    with pytest.raises(ContractError, match="Image content changed"):
        prepare_benchmark(source, images, destination, selection)
    assert not destination.exists()


@pytest.mark.parametrize("kind", ["duplicate", "alias", "marker", "multiturn", "ground-truth"])
def test_unsupported_or_ambiguous_source_rejected(tmp_path: Path, kind: str) -> None:
    source, images, selection = fixture(tmp_path)
    row: dict[str, object] = {
        "doc_id": "synthetic-1",
        "problem": "<image>question",
        "images": ["fixture.png"],
        "solution": "A",
    }
    rows = [row]
    if kind == "duplicate":
        rows.append(dict(row))
    elif kind == "alias":
        row["question_id"] = "different"
    elif kind == "marker":
        row["problem"] = "<image><image>question"
    elif kind == "multiturn":
        row["messages"] = [{"role": "user", "content": "hidden second turn"}]
    else:
        row["solution"] = {"rubric": "cannot silently reinterpret"}
    source.write_bytes(json_bytes(rows))
    selection = replace(
        selection, sample_ids=("synthetic-1",), source_sha256=sha256_bytes(source.read_bytes())
    )
    with pytest.raises(ContractError):
        prepare_benchmark(source, images, tmp_path / "prepared", selection)
    assert not (tmp_path / "prepared").exists()


def test_prepared_tampering_and_unrelated_destination_rejected(tmp_path: Path) -> None:
    source, images, selection = fixture(tmp_path)
    destination = tmp_path / "prepared"
    destination.mkdir()
    (destination / "unrelated.txt").write_text("keep")
    with pytest.raises(ContractError, match="not a prepared benchmark"):
        prepare_benchmark(source, images, destination, selection)
    assert not (destination / "selection.json").exists()
    prepared = tmp_path / "actual"
    prepare_benchmark(source, images, prepared, selection)
    _, spec, _ = verify_prepared(prepared)
    image_path = prepared / spec.samples[1].images[0].path
    image_path.write_bytes(b"tampered")
    with pytest.raises(ContractError, match="Image content changed"):
        verify_prepared(prepared)


def test_selection_contract_rejects_unpinned_paths_and_bool_budgets(tmp_path: Path) -> None:
    _, _, selection = fixture(tmp_path)
    with pytest.raises(ContractError):
        replace(selection, rollouts=True)
    with pytest.raises(ContractError):
        replace(selection, dataset_revision="main")
    with pytest.raises(ContractError):
        ImageInput(path="../outside.png", sha256="a" * 64)
    path = tmp_path / "selection.json"
    path.write_bytes(json_bytes(to_data(selection)))
    assert read_selection(path) == selection
    path.write_bytes(
        path.read_bytes().replace(b'"purpose":"smoke"', b'"purpose":"smoke","purpose":"smoke"')
    )
    with pytest.raises(ContractError):
        read_selection(path)


def test_cli_dry_run_never_creates_store_or_calls_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source, images, selection = fixture(tmp_path)
    prepared = tmp_path / "prepared"
    prepare_benchmark(source, images, prepared, selection)
    root = Path(__file__).resolve().parents[1]
    actor = tmp_path / "actor.toml"
    actor.write_text(
        (root / "configs/benchmarks/tir-bench.actor.example.toml")
        .read_text()
        .replace("sandbox_attested = false", "sandbox_attested = true")
    )
    judge = root / "configs/benchmarks/tir-bench.judge.example.toml"
    module = runpy.run_path(str(root / "scripts/benchmark.py"))

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("Dry run must not reach external-call composition")

    monkeypatch.setitem(module["main"].__globals__, "run_batch", forbidden)
    for name in ("INSRC_MODEL_API_KEY", "INSRC_TOOLS_API_KEY", "INSRC_JUDGE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    store = tmp_path / "never-created-store"
    arguments = [
        "run",
        "--prepared",
        str(prepared),
        "--config",
        str(actor),
        "--judge-config",
        str(judge),
        "--store",
        str(store),
        "--dry-run",
    ]
    assert module["main"](arguments) == 0
    assert '"status":"validated"' in capsys.readouterr().out
    assert not store.exists()
    (prepared / "job.json").write_text("{}")
    assert module["main"](arguments) == 2
    assert not store.exists()
