"""Local batch composition, explicit input manifests, and read-only result exports."""

import os
import stat
import tomllib
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from uuid import uuid5

from insrc.adapters.application import adapter_limits, build_adapters
from insrc.adapters.config import AdapterConfig, check_credentials, load_config
from insrc.adapters.fakes import SumModel
from insrc.adapters.http import json_bytes
from insrc.adapters.images import MAX_IMAGE_BYTES, decode, ingest_bytes
from insrc.adapters.interaction import model_version, prompt_version
from insrc.adapters.openai_compatible import ModelConfig
from insrc.demo import demo_context
from insrc.domain.codec import ContractError, from_data, require, strict_json, to_data
from insrc.domain.contracts import Message, Role, RunContext
from insrc.domain.hashing import sha256_bytes
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreError, safe_path, safe_root
from insrc.durable.store import RuntimeStore
from insrc.evaluation.concurrent import ConcurrentJob
from insrc.evaluation.contracts import (
    ConcurrentManifest,
    ImageInput,
    JobManifest,
    JobSpec,
    Sample,
    evaluation_status,
)
from insrc.evaluation.export import metrics, write_export
from insrc.evaluation.judge import (
    DEFAULT_JUDGE_API_KEY_ENV,
    JudgeConfig,
    JudgeGateway,
    RetryingJudgeConfig,
    build_judge,
)
from insrc.evaluation.pool import BoundedPool, PoolConfig
from insrc.evaluation.scheduler import ActorInput, RuntimeFactory, SerialJob, reconcile
from insrc.evaluation.store import JobStore


def read_spec(path: Path) -> JobSpec:
    data = read_local(path, 8 * 1024 * 1024)
    try:
        return from_data(strict_json(data.decode("utf-8"), 8 * 1024 * 1024), JobSpec)
    except UnicodeError:
        raise ContractError("Invalid job manifest encoding") from None


def read_local(path: Path, limit: int) -> bytes:
    path = path.absolute()
    require(
        not any(PureWindowsPath(part).is_reserved() for part in path.parts), "Reserved input path"
    )
    safe_root(path)
    require(stat.S_ISREG(path.stat().st_mode), "Input must be a regular file")
    with path.open("rb") as stream:
        require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "Input must be a regular file")
        data = stream.read(limit + 1)
    require(len(data) <= limit, "Input byte limit")
    return data


def read_judges(path: Path | None) -> tuple[JudgeConfig, ...]:
    if path is None:
        return ()
    try:
        content = read_local(path, 65536)
        document = tomllib.loads(content.decode("utf-8"))
        require({"primary"} <= document.keys() <= {"primary", "fallback"}, "Judge sections")
        result: list[JudgeConfig] = []
        for key in ("primary", "fallback"):
            if key not in document:
                continue
            options = dict(document[key])
            if "model" in options:
                model = dict(options.pop("model"))
                model.setdefault("api_key_env", DEFAULT_JUDGE_API_KEY_ENV)
                options["model"] = ModelConfig(**model)
            retry = options.pop("retry_transient", False)
            require(type(retry) is bool, "Judge retry setting must be boolean")
            result.append(RetryingJudgeConfig(**options) if retry else JudgeConfig(**options))
        return tuple(result)
    except (OSError, ValueError, TypeError, KeyError):
        raise ContractError("Invalid judge configuration") from None


def image_bytes(root: Path, image: ImageInput) -> bytes:
    safe_root(root)
    path = safe_path(root, root / image.path)
    data = read_local(path, MAX_IMAGE_BYTES)
    require(sha256_bytes(data) == image.sha256, "Image content changed")
    decoded, _, _ = decode(data)
    decoded.close()
    return data


def actor_identity(config: AdapterConfig, *, namespaced: bool = False) -> str:
    # Bind adapter recipe versions, including tool registry/service implementations.
    from insrc.durable.contracts import fingerprint

    require(type(namespaced) is bool, "Invalid tool namespace policy")
    return json_bytes(
        {
            "kind": "openai-compatible",
            "run": to_data(config.run),
            "model_id": config.model.model,
            "model_version": model_version(
                "openai-compatible/v1/" + fingerprint(config.model), config.interaction_profile
            ),
            "prompt_version": prompt_version(config.interaction_profile),
            "adapters": {
                "model": to_data(config.model),
                "tools": to_data(config.tools) if config.tools else None,
                "registry_version": "tool-registry/v2" if namespaced else "tool-registry/v1",
                "service_version": "insrc.tools/v2" if namespaced else "insrc.tools/v1",
            },
        }
    ).decode()


def real_factory(
    store: RuntimeStore, config: AdapterConfig, source: Path, *, namespaced: bool = False
) -> RuntimeFactory:
    require(type(namespaced) is bool, "Invalid tool namespace policy")

    def create(item: ActorInput, existing: RunContext | None) -> DurableRollout:
        model, registry = (
            build_adapters(store, config, namespaced=True)
            if namespaced
            else build_adapters(store, config)
        )
        if existing is None:
            refs = tuple(
                ingest_bytes(
                    store.files,
                    image_bytes(source, image),
                    run_id=item.run_id,
                    action_id=None,
                    artifact_id=uuid5(item.run_id, f"input-image/{index}"),
                )
                for index, image in enumerate(item.images)
            )
            existing = RunContext(
                run_id=item.run_id,
                external_task_id=item.external_task_id,
                input=Message(
                    message_id=uuid5(item.run_id, "input-message"),
                    role=Role.USER,
                    text=item.question,
                    images=refs,
                ),
                config=config.run,
                model_id=config.model.model,
                model_version=model.version,
                prompt_version=model.prompt_version,
            )
        return DurableRollout(existing, store, model, registry)

    return create


def make_manifest(
    spec: JobSpec,
    actor_config_json: str,
    judges: tuple[JudgeConfig, ...],
    schedule: PoolConfig | None,
    foreground_sample_ids: tuple[str, ...],
) -> JobManifest:
    require(schedule is not None or not foreground_sample_ids, "Foreground requires a pool")
    if schedule is None:
        return JobManifest(
            spec=spec,
            actor_config_json=actor_config_json,
            judges=judges,
            judge_versions=tuple(j.version for j in judges),
        )
    return ConcurrentManifest(
        spec=spec,
        actor_config_json=actor_config_json,
        judges=judges,
        judge_versions=tuple(j.version for j in judges),
        schedule=schedule,
        foreground_sample_ids=foreground_sample_ids,
    )


async def run_scheduler(
    job: JobStore,
    runtime: RuntimeStore,
    factory: RuntimeFactory,
    judges: tuple[JudgeGateway, ...],
    schedule: PoolConfig | None,
    *,
    resume: bool,
    recover: bool = False,
) -> dict[str, object] | None:
    if schedule is None:
        await SerialJob(job, runtime, factory, judges).run(resume=resume, recover=recover)
        return None
    async with BoundedPool(schedule) as pool:
        await ConcurrentJob(job, runtime, factory, judges, pool=pool).run(
            resume=resume, recover=recover
        )
    return pool.snapshot()


def summary(job: JobStore) -> dict[str, object]:
    values = metrics(job.manifest, job.state)
    records = job.state.records
    status = (
        "cancelled"
        if job.state.cancelled
        else (
            "incomplete"
            if any(
                r.result is None or evaluation_status(job.manifest, r) in {"unjudged", "judging"}
                for r in records
            )
            else "partial_failure"
            if any(
                r.status == "failed" or evaluation_status(job.manifest, r).startswith("judge_")
                for r in records
            )
            else "completed"
        )
    )
    return {
        "job_id": str(job.manifest.job_id),
        "revision": job.state.revision,
        "status": status,
        "metrics": values,
    }


async def run_batch(
    root: Path,
    spec_path: Path,
    config_path: Path,
    judge_path: Path | None = None,
    *,
    resume: bool = False,
    recover: bool = False,
    output: Path | None = None,
    schedule: PoolConfig | None = None,
    foreground_sample_ids: tuple[str, ...] = (),
) -> dict[str, object]:
    read_local(config_path, 65536)
    spec, config, judges = read_spec(spec_path), load_config(config_path), read_judges(judge_path)
    manifest = make_manifest(
        spec,
        actor_identity(config, namespaced=schedule is not None),
        judges,
        schedule,
        foreground_sample_ids,
    )
    source = spec_path.absolute().parent
    with RuntimeStore(
        root / "runtime",
        adapter_limits(root / "runtime"),
        max_active_runs=schedule.workers if schedule else 1,
    ) as runtime:
        with JobStore(root, runtime.identity, manifest) as job:
            reconcile(job, runtime)
            if (not job.state.cancelled or resume) and any(
                r.result is None and (r.status != "recovery_blocked" or recover)
                for r in job.state.records
            ):
                check_credentials(config)
            # Validate all not-yet-started image inputs before the first external request.
            if not job.state.cancelled or resume:
                for i, sample in enumerate(spec.samples):
                    needs_source = False
                    for record in job.state.records:
                        if record.sample_index != i or record.result is not None:
                            continue
                        try:
                            runtime.state(record.run_id)
                        except StoreError as error:
                            if error.code != "run_not_found":
                                raise
                            needs_source = True
                    if needs_source:
                        for image in sample.images:
                            image_bytes(source, image)
            scheduler = await run_scheduler(
                job,
                runtime,
                real_factory(runtime, config, source, namespaced=schedule is not None),
                tuple(build_judge(j) for j in judges),
                schedule,
                resume=resume,
                recover=recover,
            )
            reconcile(job, runtime)
            if output is not None:
                write_export(output, job.manifest, job.state)
            return {**summary(job), **({"scheduler": scheduler} if scheduler is not None else {})}


def inspect_job(root: Path, output: Path | None = None) -> dict[str, object]:
    require(
        (root / "job.sqlite").is_file() and (root / "runtime/runtime.sqlite").is_file(),
        "Job not found",
    )
    with RuntimeStore(root / "runtime", adapter_limits(root / "runtime")) as runtime:
        with JobStore(root, runtime.identity) as job:
            reconcile(job, runtime)
            if output is not None:
                write_export(output, job.manifest, job.state)
            return summary(job)


async def run_batch_demo(
    root: Path,
    *,
    resume: bool = False,
    output: Path | None = None,
    schedule: PoolConfig | None = None,
    foreground_sample_ids: tuple[str, ...] = (),
) -> dict[str, object]:
    context = demo_context()
    judge = JudgeConfig(kind="exact")
    spec = JobSpec(
        dataset="insrc-synthetic",
        dataset_version="v1",
        split="development",
        provenance="Locally authored sum fixture; no benchmark or held-out data.",
        samples=(
            Sample(external_task_id="sum/42", question=context.input.text, expected_answer="42"),
            Sample(external_task_id="sum/no-ground-truth", question=context.input.text),
        ),
        rollouts=2,
        ks=(1, 2),
    )
    manifest = make_manifest(
        spec,
        json_bytes(
            {
                "kind": "synthetic",
                "run": to_data(context.config),
                "model_id": context.model_id,
                "model_version": context.model_version,
                "prompt_version": context.prompt_version,
                "adapters": {},
            }
        ).decode(),
        (judge,),
        schedule,
        foreground_sample_ids,
    )
    with RuntimeStore(
        root / "runtime",
        adapter_limits(root / "runtime"),
        max_active_runs=schedule.workers if schedule else 1,
    ) as runtime:
        with JobStore(root, runtime.identity, manifest) as job:
            backends: list[DurableFakeTools] = []

            def create(item: ActorInput, existing: RunContext | None) -> DurableRollout:
                tools = DurableFakeTools(runtime)
                backends.append(tools)
                ctx = existing or replace(
                    context,
                    run_id=item.run_id,
                    external_task_id=item.external_task_id,
                    input=replace(
                        context.input,
                        message_id=uuid5(item.run_id, "input-message"),
                        text=item.question,
                    ),
                )
                return DurableRollout(ctx, runtime, SumModel(), tools)

            scheduler = await run_scheduler(
                job, runtime, create, (build_judge(judge),), schedule, resume=resume
            )
            reconcile(job, runtime)
            if output is not None:
                write_export(output, job.manifest, job.state)
            return {
                **summary(job),
                "fake_tool_invocations_this_process": sum(len(t.invocations) for t in backends),
                **({"scheduler": scheduler} if scheduler is not None else {}),
            }
