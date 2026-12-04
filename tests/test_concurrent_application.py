"""Explicit pool composition, CLI policy, and independent actor inputs through HTTP."""

import asyncio
import base64
import hashlib
import io
import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from PIL import Image

from insrc.adapters.application import adapter_limits
from insrc.adapters.config import AdapterConfig
from insrc.adapters.openai_compatible import OpenAICompatibleModel
from insrc.adapters.registry import SUM, SumBackend, ToolRegistry
from insrc.cli import main
from insrc.domain.codec import ContractError, to_json
from insrc.durable.store import RuntimeStore
from insrc.evaluation import application
from insrc.evaluation.contracts import ConcurrentManifest, ImageInput, Sample
from insrc.evaluation.export import read_export
from insrc.evaluation.judge import JudgeConfig, JudgeGateway, build_judge
from insrc.evaluation.pool import PoolConfig
from insrc.evaluation.store import JobStore
from tests.test_batch_application import BatchHarness, completion
from tests.test_batch_application import batch as batch


def test_eight_http_actors_keep_messages_images_and_adapters_independent(
    batch: BatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    samples: list[Sample] = []
    colors: dict[str, tuple[int, int, int]] = {}
    for index in range(8):
        question = f"private visual question {index}"
        color = (index * 25, 180 - index * 15, 20 + index * 20)
        colors[question] = color
        stream = io.BytesIO()
        with Image.new("RGB", (40, 30), color) as image:
            image.save(stream, "PNG")
        path = batch.spec_path.parent / f"input-{index}.png"
        path.write_bytes(stream.getvalue())
        samples.append(
            Sample(
                external_task_id=f"visual/{index}",
                question=question,
                expected_answer=f"GT_PRIVATE_{index}",
                images=(
                    ImageInput(
                        path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
                    ),
                ),
            )
        )
    batch.save_spec(replace(batch.spec, samples=tuple(samples), rollouts=1, ks=(1,)))
    batch.actor_path.write_text(
        batch.actor_path.read_text() + "model_timeout_seconds=15.0\n", encoding="utf-8"
    )
    release = asyncio.Event()
    active = peak = 0
    questions: list[str] = []
    models: list[OpenAICompatibleModel] = []
    registries: list[ToolRegistry] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        nonlocal active, peak
        body = json.loads(request.content)
        if body["model"] == "fixture-judge":
            return await batch.handle(request)
        batch.requests.append(("actor", body, request.headers.get("authorization", "")))
        content = body["messages"][-1]["content"]
        assert len(body["messages"]) == 2
        question = content[0]["text"]
        questions.append(question)
        assert "GT_PRIVATE" not in json.dumps(body)
        image_blocks = [block for block in content if block["type"] == "image_url"]
        assert len(image_blocks) == 1
        encoded = image_blocks[0]["image_url"]["url"].split(",", 1)[1]
        with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
            pixel = image.getpixel((0, 0))
            assert isinstance(pixel, tuple)
            assert all(abs(a - b) <= 4 for a, b in zip(pixel, colors[question], strict=True))
        active += 1
        peak = max(peak, active)
        if active == 8:
            release.set()
        try:
            await asyncio.wait_for(release.wait(), timeout=12)
            return httpx.Response(200, json=completion("<answer>actor response</answer>"))
        finally:
            active -= 1

    transport = httpx.MockTransport(handle)

    def adapters(
        store: RuntimeStore, config: AdapterConfig, *, namespaced: bool = False
    ) -> tuple[OpenAICompatibleModel, ToolRegistry]:
        assert namespaced
        registry = ToolRegistry(store, ((SUM, SumBackend()),), namespaced=namespaced)
        model = OpenAICompatibleModel(store, registry, config.model, transport=transport)
        registries.append(registry)
        models.append(model)
        return model, registry

    def judges(config: JudgeConfig) -> JudgeGateway:
        return build_judge(config, transport=transport)

    monkeypatch.setattr(application, "build_adapters", adapters)
    monkeypatch.setattr(application, "build_judge", judges)
    schedule = PoolConfig(workers=8, queue_capacity=16, foreground_slots=0)
    output = batch.root.parent / "concurrent.json"
    first = batch.run(schedule=schedule, output=output)
    assert first["status"] == "completed"
    assert peak == 8
    assert set(questions) == set(colors)
    assert len(models) == len({id(model) for model in models}) == 8
    assert len(registries) == len({id(registry) for registry in registries}) == 8
    assert isinstance(first["scheduler"], dict)
    manifest, state = read_export(output)
    assert isinstance(manifest, ConcurrentManifest)
    assert manifest.schedule == schedule
    assert manifest.schema_version == "insrc.evaluation/v2"
    assert len(state.records) == 8
    with RuntimeStore(batch.root / "runtime", adapter_limits()) as runtime:
        with JobStore(batch.root, runtime.identity) as job:
            assert isinstance(job.manifest, ConcurrentManifest)
            for record in job.state.records:
                context = runtime.state(record.run_id).context
                sample = samples[record.sample_index]
                assert context.input.text == sample.question
                assert context.input.images[0].sha256 == sample.images[0].sha256
                assert context.input.images[0].run_id == record.run_id
                assert "GT_PRIVATE" not in to_json(context)
    before = len(batch.requests)
    second = batch.run(schedule=schedule, resume=True, output=output)
    assert {k: v for k, v in second.items() if k != "scheduler"} == {
        k: v for k, v in first.items() if k != "scheduler"
    }
    assert len(batch.requests) == before == 16
    assert len(models) == 8


@pytest.mark.parametrize(
    "options",
    [
        ["--queue-capacity", "17"],
        ["--foreground-slots", "0"],
        ["--foreground-sample", "sum/42"],
        ["--workers", "0"],
        ["--workers", "-1"],
        ["--workers", "9"],
        ["--workers", "2", "--queue-capacity", "0"],
        ["--workers", "2", "--foreground-slots", "3"],
        ["--workers", "2", "--foreground-sample", "unknown"],
    ],
)
def test_cli_rejects_invalid_or_unbound_pool_options(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], options: list[str]
) -> None:
    assert main(["batch-demo", "--store", str(tmp_path / "job"), *options]) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": "job_input_configuration_or_storage_invalid"
    }


@pytest.mark.parametrize("workers,foreground", [(1, 0), (8, 1)])
def test_cli_explicit_workers_bind_defaults_and_roundtrip_exports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], workers: int, foreground: int
) -> None:
    root, output = tmp_path / "job", tmp_path / "export.json"
    arguments = [
        "batch-demo",
        "--store",
        str(root),
        "--workers",
        str(workers),
        "--export",
        str(output),
    ]
    assert main(arguments) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["fake_tool_invocations_this_process"] == 4
    manifest, _ = read_export(output)
    assert isinstance(manifest, ConcurrentManifest)
    assert manifest.schedule == PoolConfig(
        workers=workers, queue_capacity=16, foreground_slots=foreground
    )
    assert main(arguments) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["fake_tool_invocations_this_process"] == 0
    assert second["job_id"] == first["job_id"]
    assert second["metrics"] == first["metrics"]
    assert main(["job-status", "--store", str(root)]) == 0
    assert json.loads(capsys.readouterr().out)["job_id"] == first["job_id"]


def test_foreground_cli_ids_and_pool_policy_are_bound_to_job_identity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, output = tmp_path / "job", tmp_path / "export.json"
    arguments = [
        "batch-demo",
        "--store",
        str(root),
        "--workers",
        "2",
        "--foreground-sample",
        "sum/42",
    ]
    assert main([*arguments, "--export", str(output)]) == 0
    first = json.loads(capsys.readouterr().out)
    manifest, _ = read_export(output)
    assert isinstance(manifest, ConcurrentManifest)
    assert manifest.foreground_sample_ids == ("sum/42",)
    assert main([*arguments, "--queue-capacity", "17", "--resume"]) == 2
    capsys.readouterr()
    assert main(["batch-demo", "--store", str(root), "--workers", "2"]) == 2
    capsys.readouterr()
    assert application.inspect_job(root)["job_id"] == first["job_id"]


def test_batch_cli_passes_explicit_pool_and_foreground_sample_to_real_adapters(
    batch: BatchHarness, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def adapters(
        store: RuntimeStore, config: AdapterConfig, *, namespaced: bool = False
    ) -> tuple[OpenAICompatibleModel, ToolRegistry]:
        assert namespaced
        registry = ToolRegistry(store, ((SUM, SumBackend()),), namespaced=True)
        return (
            OpenAICompatibleModel(
                store, registry, config.model, transport=httpx.MockTransport(batch.handle)
            ),
            registry,
        )

    monkeypatch.setattr(application, "build_adapters", adapters)
    output = batch.root.parent / "cli-concurrent.json"
    arguments = batch.arguments(
        "--workers",
        "2",
        "--foreground-slots",
        "0",
        "--foreground-sample",
        "first",
        "--export",
        str(output),
    )
    assert main(arguments) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["status"] == "completed"
    assert first["metrics"]["requested_rollouts"] == 6
    assert first["metrics"]["scored_rollouts"] == 4
    assert isinstance(first["scheduler"], dict)
    manifest, _ = read_export(output)
    assert isinstance(manifest, ConcurrentManifest)
    assert manifest.foreground_sample_ids == ("first",)
    assert len(batch.requests) == 10
    assert main([*arguments, "--resume"]) == 0
    repeated = json.loads(capsys.readouterr().out)
    assert repeated["job_id"] == first["job_id"]
    assert repeated["revision"] == first["revision"]
    assert len(batch.requests) == 10


def test_default_serial_manifest_and_summary_stay_compatible(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, output = tmp_path / "job", tmp_path / "export.json"
    assert main(["batch-demo", "--store", str(root), "--export", str(output)]) == 0
    first = json.loads(capsys.readouterr().out)
    assert "scheduler" not in first
    manifest, _ = read_export(output)
    assert not isinstance(manifest, ConcurrentManifest)
    assert manifest.schema_version == "insrc.evaluation/v1"
    assert manifest.scheduler_version == "serial/v1"
    assert main(["batch-demo", "--store", str(root)]) == 0
    assert json.loads(capsys.readouterr().out)["fake_tool_invocations_this_process"] == 0
    with pytest.raises(ContractError, match="configuration/input changed"):
        asyncio.run(application.run_batch_demo(root, schedule=PoolConfig()))
    with pytest.raises(ContractError, match="Foreground requires"):
        asyncio.run(
            application.run_batch_demo(tmp_path / "invalid", foreground_sample_ids=("sum/42",))
        )
