"""Batch composition and CLI boundaries through the actual offline HTTP adapters."""

import asyncio
import hashlib
import io
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Never

import httpx
import pytest
from PIL import Image

from insrc.adapters.application import adapter_limits
from insrc.adapters.config import AdapterConfig, load_config
from insrc.adapters.openai_compatible import OpenAICompatibleModel
from insrc.adapters.registry import SUM, SumBackend, ToolRegistry
from insrc.cli import main
from insrc.domain.codec import ContractError, to_json
from insrc.durable.store import RuntimeStore
from insrc.evaluation import application
from insrc.evaluation.contracts import ImageInput, JobManifest, JobSpec, Sample
from insrc.evaluation.export import read_export
from insrc.evaluation.judge import JudgeConfig, JudgeGateway, build_judge
from insrc.evaluation.scheduler import ActorInput
from insrc.evaluation.store import JobStore


def completion(text: str) -> dict[str, Any]:
    return {
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": text},
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


@dataclass
class BatchHarness:
    root: Path
    spec_path: Path
    actor_path: Path
    judge_path: Path
    spec: JobSpec
    requests: list[tuple[str, dict[str, Any], str]]
    active: int = 0
    max_active: int = 0
    cancel_next_actor: bool = False
    invalidate_next_actor: bool = False

    def save_spec(self, spec: JobSpec) -> None:
        self.spec = spec
        self.spec_path.write_text(to_json(spec), encoding="utf-8")

    async def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        kind = "judge" if body["model"] == "fixture-judge" else "actor"
        self.requests.append((kind, body, request.headers.get("authorization", "")))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(0)
            if kind == "actor" and self.cancel_next_actor:
                self.cancel_next_actor = False
                raise asyncio.CancelledError
            if kind == "actor" and self.invalidate_next_actor:
                self.invalidate_next_actor = False
                return httpx.Response(200, json={"choices": []})
            text = (
                '{"score":1,"explanation":"Offline fixture assessment."}'
                if kind == "judge"
                else "<answer>actor response</answer>"
            )
            return httpx.Response(200, json=completion(text))
        finally:
            self.active -= 1

    def arguments(self, *extra: str) -> list[str]:
        return [
            "batch",
            "--store",
            str(self.root),
            "--manifest",
            str(self.spec_path),
            "--config",
            str(self.actor_path),
            "--judge-config",
            str(self.judge_path),
            *extra,
        ]

    def run(self, **options: Any) -> dict[str, object]:
        return asyncio.run(
            application.run_batch(
                self.root, self.spec_path, self.actor_path, self.judge_path, **options
            )
        )


@pytest.fixture
def batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> BatchHarness:
    actor = tmp_path / "actor.toml"
    actor.write_text(
        '[model]\nbase_url="http://127.0.0.1:1/v1"\nmodel="fixture-actor"\n'
        'api_key_env="INSRC_TEST_BATCH_ACTOR_KEY"\nallow_loopback_http=true\n'  # pragma: allowlist secret - environment name
        '[run]\nallowed_tools=["sum"]\n',
        encoding="utf-8",
    )
    judge = tmp_path / "judge.toml"
    judge.write_text(
        '[primary]\nkind="openai-compatible"\n'
        '[primary.model]\nbase_url="http://127.0.0.1:1/v1"\nmodel="fixture-judge"\n'
        'api_key_env="INSRC_TEST_BATCH_JUDGE_KEY"\nallow_loopback_http=true\n',  # pragma: allowlist secret - environment name
        encoding="utf-8",
    )
    monkeypatch.setenv("INSRC_TEST_BATCH_ACTOR_KEY", "actor-fixture-credential")
    monkeypatch.setenv("INSRC_TEST_BATCH_JUDGE_KEY", "judge-fixture-credential")
    spec = JobSpec(
        dataset="synthetic-app-tests",
        dataset_version="v1",
        split="development",
        provenance="Locally authored fixtures; no benchmark data.",
        samples=(
            Sample(external_task_id="first", question="Question one", expected_answer="GT_ONLY_1"),
            Sample(external_task_id="second", question="Question two", expected_answer="GT_ONLY_2"),
            Sample(external_task_id="third", question="Question three"),
        ),
        rollouts=2,
        ks=(1, 2),
    )
    harness = BatchHarness(tmp_path / "store", tmp_path / "input.json", actor, judge, spec, [])
    harness.save_spec(spec)
    transport = httpx.MockTransport(harness.handle)

    def adapters(
        store: RuntimeStore, config: AdapterConfig
    ) -> tuple[OpenAICompatibleModel, ToolRegistry]:
        registry = ToolRegistry(store, ((SUM, SumBackend()),))
        return (
            OpenAICompatibleModel(store, registry, config.model, transport=transport),
            registry,
        )

    def judges(config: JudgeConfig) -> JudgeGateway:
        return build_judge(config, transport=transport)

    monkeypatch.setattr(application, "build_adapters", adapters)
    monkeypatch.setattr(application, "build_judge", judges)
    return harness


def test_serial_batch_isolation_skip_and_duplicate_start(batch: BatchHarness) -> None:
    first = batch.run()
    assert first["status"] == "completed"
    assert batch.max_active == 1
    assert [kind for kind, _, _ in batch.requests] == ["actor", "judge"] * 4 + ["actor"] * 2
    for kind, body, credential in batch.requests:
        serialized = json.dumps(body)
        if kind == "actor":
            assert "GT_ONLY_" not in serialized
            assert credential == "Bearer actor-fixture-credential"
        else:
            assert "GT_ONLY_" in serialized
            assert credential == "Bearer judge-fixture-credential"
            assert "tools" not in body
    metrics = first["metrics"]
    assert isinstance(metrics, dict)
    assert metrics["requested_rollouts"] == 6
    assert metrics["scored_rollouts"] == 4
    assert metrics["evaluation_status"]["missing_ground_truth"] == 2
    before = len(batch.requests)
    assert batch.run() == first
    assert len(batch.requests) == before


def test_image_original_survives_source_removal_and_completed_resume(batch: BatchHarness) -> None:
    image = batch.spec_path.parent / "image.png"
    stream = io.BytesIO()
    with Image.new("RGB", (24, 18), "blue") as picture:
        picture.save(stream, "PNG")
    image.write_bytes(stream.getvalue())
    sample = replace(
        batch.spec.samples[0],
        images=(
            ImageInput(path="image.png", sha256=hashlib.sha256(image.read_bytes()).hexdigest()),
        ),
    )
    batch.save_spec(replace(batch.spec, samples=(sample,), rollouts=1, ks=(1,)))
    first = batch.run()
    actor_body = batch.requests[0][1]
    assert "data:image/jpeg;base64," in json.dumps(actor_body)
    image.unlink()
    with RuntimeStore(batch.root / "runtime", adapter_limits()) as runtime:
        with JobStore(batch.root, runtime.identity) as job:
            context = runtime.state(job.state.records[0].run_id).context
            assert context.input.images[0].sha256 == sample.images[0].sha256
            runtime.verify_dependencies(context.run_id)
    assert batch.run(resume=True) == first
    assert len(batch.requests) == 2


@pytest.mark.parametrize("change", ["ground_truth", "actor_model", "judge_model", "image_hash"])
def test_job_identity_rejects_input_or_configuration_change(
    batch: BatchHarness, change: str
) -> None:
    first = batch.run()
    before = len(batch.requests)
    if change == "ground_truth":
        sample = replace(batch.spec.samples[0], expected_answer="changed")
        batch.save_spec(replace(batch.spec, samples=(sample, *batch.spec.samples[1:])))
    elif change == "image_hash":
        sample = replace(
            batch.spec.samples[0], images=(ImageInput(path="new.png", sha256="0" * 64),)
        )
        batch.save_spec(replace(batch.spec, samples=(sample, *batch.spec.samples[1:])))
    else:
        path = batch.actor_path if change == "actor_model" else batch.judge_path
        path.write_text(path.read_text().replace("fixture-", "changed-"), encoding="utf-8")
    with pytest.raises(ContractError, match="Job configuration/input changed"):
        batch.run(resume=True)
    assert len(batch.requests) == before
    assert application.inspect_job(batch.root) == first


def test_status_export_and_duplicate_complete_work_without_credentials(
    batch: BatchHarness, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    first = batch.run()
    monkeypatch.delenv("INSRC_TEST_BATCH_ACTOR_KEY")
    monkeypatch.delenv("INSRC_TEST_BATCH_JUDGE_KEY")
    assert main(["job-status", "--store", str(batch.root)]) == 0
    assert json.loads(capsys.readouterr().out) == first
    output = batch.root.parent / "report.json"
    assert main(["job-export", "--store", str(batch.root), "--output", str(output)]) == 0
    assert json.loads(capsys.readouterr().out) == first
    manifest, state = read_export(output)
    assert str(manifest.job_id) == first["job_id"]
    assert state.records[0].result is not None
    assert state.records[0].result.final_commit_event_id is not None
    assert batch.run() == first
    assert len(batch.requests) == 10


def test_actor_cancellation_requires_explicit_resume_and_does_not_repeat_failed_work(
    batch: BatchHarness, capsys: pytest.CaptureFixture[str]
) -> None:
    batch.cancel_next_actor = True
    with pytest.raises(asyncio.CancelledError):
        batch.run()
    assert len(batch.requests) == 1
    assert main(batch.arguments()) == 130
    cancelled = json.loads(capsys.readouterr().out)
    assert cancelled["status"] == "cancelled"
    assert len(batch.requests) == 1
    assert main(batch.arguments("--resume")) == 2
    resumed = json.loads(capsys.readouterr().out)
    assert resumed["status"] == "partial_failure"
    assert resumed["metrics"]["rollout_status"]["failed"] == 1
    assert resumed["metrics"]["rollout_status"]["completed"] == 5
    assert len([r for r in batch.requests if r[0] == "actor"]) == 6
    assert len([r for r in batch.requests if r[0] == "judge"]) == 3
    before = len(batch.requests)
    assert main(batch.arguments("--resume")) == 2
    capsys.readouterr()
    assert len(batch.requests) == before


def test_malformed_actor_response_continues_batch_without_scoring_failed_rollout(
    batch: BatchHarness,
) -> None:
    batch.invalidate_next_actor = True
    output = batch.root.parent / "partial-report.json"
    first = batch.run(output=output)
    assert first["status"] == "partial_failure"
    assert [kind for kind, _, _ in batch.requests] == ["actor"] + ["actor", "judge"] * 3 + [
        "actor",
        "actor",
    ]
    counts = first["metrics"]
    assert isinstance(counts, dict)
    assert counts["rollout_status"]["failed"] == 1
    assert counts["rollout_status"]["completed"] == 5
    assert counts["evaluation_status"]["run_failed"] == 1
    assert counts["scored_rollouts"] == 3
    assert counts["score_0"] == 0
    assert counts["score_1"] == 3
    assert counts["rollout_accuracy"] == 1.0
    assert counts["score_coverage"] == 0.5
    _, state = read_export(output)
    failed = state.records[0]
    assert failed.status == "failed"
    assert failed.result is not None and failed.result.final_answer is None
    assert not failed.attempts
    assert failed.score is None
    before = len(batch.requests)
    assert batch.run(output=output) == first
    assert len(batch.requests) == before


def test_cancelled_job_without_resume_does_not_require_unstarted_source_images(
    batch: BatchHarness, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = batch.spec_path.parent / "pending.png"
    stream = io.BytesIO()
    with Image.new("RGB", (16, 16), "white") as picture:
        picture.save(stream, "PNG")
    source.write_bytes(stream.getvalue())
    pending = replace(
        batch.spec.samples[1],
        images=(
            ImageInput(path="pending.png", sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
        ),
    )
    batch.save_spec(replace(batch.spec, samples=(batch.spec.samples[0], pending)))
    batch.cancel_next_actor = True
    with pytest.raises(asyncio.CancelledError):
        batch.run()
    source.unlink()
    monkeypatch.delenv("INSRC_TEST_BATCH_ACTOR_KEY")
    monkeypatch.delenv("INSRC_TEST_BATCH_JUDGE_KEY")
    assert main(batch.arguments()) == 130
    assert json.loads(capsys.readouterr().out)["status"] == "cancelled"
    assert len(batch.requests) == 1


@pytest.mark.parametrize("path", ["../outside.png", "/absolute.png", "C:/image.png", "a\\b.png"])
def test_manifest_image_paths_are_relative_and_contained(path: str) -> None:
    with pytest.raises(ContractError, match="relative"):
        ImageInput(path=path, sha256="0" * 64)


def test_image_hash_mismatch_prevents_every_external_request(batch: BatchHarness) -> None:
    image = batch.spec_path.parent / "image.png"
    image.write_bytes(b"changed-or-invalid-image")
    sample = replace(batch.spec.samples[0], images=(ImageInput(path="image.png", sha256="0" * 64),))
    batch.save_spec(replace(batch.spec, samples=(*batch.spec.samples[1:], sample)))
    with pytest.raises(ContractError, match="Image content changed"):
        batch.run()
    assert not batch.requests


@pytest.mark.parametrize("content", [b"", b"[", b"{}", b"\xff"])
def test_cli_invalid_manifest_has_structured_error(
    batch: BatchHarness, content: bytes, capsys: pytest.CaptureFixture[str]
) -> None:
    batch.spec_path.write_bytes(content)
    assert main(batch.arguments()) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": "job_input_configuration_or_storage_invalid"
    }
    assert not batch.requests


@pytest.mark.parametrize("content", [b"", b"[primary", b"primary=3", b"\xff"])
def test_cli_invalid_judge_configuration_has_structured_error(
    batch: BatchHarness, content: bytes, capsys: pytest.CaptureFixture[str]
) -> None:
    batch.judge_path.write_bytes(content)
    assert main(batch.arguments()) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": "job_input_configuration_or_storage_invalid"
    }
    assert not batch.requests


def test_default_judge_credentials_do_not_inherit_actor_configuration(tmp_path: Path) -> None:
    judge = tmp_path / "judge.toml"
    judge.write_text(
        '[primary]\nkind="openai-compatible"\n[primary.model]\n'
        'base_url="https://example.invalid/v1"\nmodel="separate-judge"\n',
        encoding="utf-8",
    )
    config = application.read_judges(judge)[0]
    assert config.model is not None
    assert (
        config.model.api_key_env == "INSRC_JUDGE_API_KEY"  # pragma: allowlist secret
    )
    assert application.read_judges(None) == ()


@pytest.mark.parametrize("entry", ["manifest", "actor", "judge", "image"])
@pytest.mark.parametrize("invalid", ["reserved", "directory"])
def test_input_readers_reject_devices_or_directories_before_open(
    batch: BatchHarness, monkeypatch: pytest.MonkeyPatch, entry: str, invalid: str
) -> None:
    path = batch.spec_path.parent / ("NUL.txt" if invalid == "reserved" else "directory")
    if invalid == "directory":
        path.mkdir()

    def forbidden_open(*args: object, **kwargs: object) -> Never:
        raise AssertionError("The invalid input must be rejected before opening it")

    monkeypatch.setattr(Path, "open", forbidden_open)
    with pytest.raises(ContractError):
        if entry == "manifest":
            application.read_spec(path)
        elif entry == "judge":
            application.read_judges(path)
        elif entry == "image":
            application.image_bytes(path.parent, ImageInput(path=path.name, sha256="0" * 64))
        else:
            asyncio.run(application.run_batch(batch.root, batch.spec_path, path, batch.judge_path))
    assert not batch.requests


def test_missing_actor_key_does_not_create_permanently_failed_rollouts(
    batch: BatchHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("INSRC_TEST_BATCH_ACTOR_KEY")
    with pytest.raises(ContractError):
        batch.run()
    assert not batch.requests
    state = application.inspect_job(batch.root)
    assert state["status"] == "incomplete"
    counts = state["metrics"]
    assert isinstance(counts, dict)
    assert counts["rollout_status"]["pending"] == 6
    assert counts["rollout_status"]["failed"] == 0
    monkeypatch.setenv("INSRC_TEST_BATCH_ACTOR_KEY", "actor-fixture-credential")
    assert batch.run()["status"] == "completed"


def test_cli_demo_second_start_does_no_tool_work_and_export_roundtrips(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, output = tmp_path / "demo", tmp_path / "result.json"
    arguments = ["batch-demo", "--store", str(root), "--export", str(output)]
    assert main(arguments) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["fake_tool_invocations_this_process"] == 4
    manifest, state = read_export(output)
    assert str(manifest.job_id) == first["job_id"]
    assert len(state.records) == 4
    assert main(arguments) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["fake_tool_invocations_this_process"] == 0
    assert first["job_id"] == second["job_id"]
    assert first["revision"] == second["revision"]
    assert first["metrics"] == second["metrics"]


def test_runtime_ahead_of_job_snapshot_resumes_without_removed_image_source(
    batch: BatchHarness,
) -> None:
    """Crash after RunStarted must use the canonical input, not re-read the source."""
    image = batch.spec_path.parent / "source.png"
    stream = io.BytesIO()
    with Image.new("RGB", (16, 16), "green") as picture:
        picture.save(stream, "PNG")
    image.write_bytes(stream.getvalue())
    sample = replace(
        batch.spec.samples[0],
        images=(
            ImageInput(path="source.png", sha256=hashlib.sha256(image.read_bytes()).hexdigest()),
        ),
    )
    batch.save_spec(replace(batch.spec, samples=(sample,), rollouts=1, ks=(1,)))
    config = load_config(batch.actor_path)
    judges = application.read_judges(batch.judge_path)
    manifest = JobManifest(
        spec=batch.spec,
        actor_config_json=application.actor_identity(config),
        judges=judges,
        judge_versions=tuple(j.version for j in judges),
    )
    with RuntimeStore(batch.root / "runtime", adapter_limits()) as runtime:
        with JobStore(batch.root, runtime.identity, manifest) as job:
            record = job.state.records[0]
            actor_input = ActorInput(
                record.run_id, sample.external_task_id, sample.question, sample.images
            )
            service = application.real_factory(runtime, config, image.parent)(actor_input, None)
            service.start()
            assert job.state.records[0].status == "pending"
    image.unlink()
    assert batch.run()["status"] == "completed"
    assert [kind for kind, _, _ in batch.requests] == ["actor", "judge"]
