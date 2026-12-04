"""Composition root for local text/image runs; no implicit service or credential discovery."""

import json
import sqlite3
from dataclasses import asdict, replace
from pathlib import Path
from uuid import UUID, uuid4

from insrc.adapters.config import AdapterConfig, check_credentials, load_config
from insrc.adapters.images import MAX_INPUT_IMAGES, ingest_path
from insrc.adapters.openai_compatible import OpenAICompatibleModel
from insrc.adapters.registry import SUM, SumBackend, ToolBackend, ToolRegistry, ToolSpec
from insrc.adapters.tool_service import ToolService, service_specs
from insrc.domain.codec import require, to_data
from insrc.domain.contracts import Message, Role, RunContext
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreError, StoreLimits, safe_path, safe_root
from insrc.durable.store import RuntimeStore


def adapter_limits(root: Path | None = None) -> StoreLimits:
    limits = StoreLimits(
        max_artifact_bytes=16 * 1024 * 1024,
        max_staging_bytes=64 * 1024 * 1024,
        max_store_bytes=1024 * 1024 * 1024,
        min_free_bytes=256 * 1024 * 1024,
    )
    # Existing stores freeze resource limits. Recognize the former public preset
    # without migrating metadata or trusting arbitrary limits read from disk.
    if root is not None:
        safe_root(root.absolute())
        database = safe_path(root.absolute(), root.absolute() / "runtime.sqlite")
        if database.is_file():
            try:
                with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
                    row = db.execute(
                        "SELECT substr(limits,1,4097) FROM store_meta WHERE singleton=1"
                    ).fetchone()
            except sqlite3.Error:
                raise StoreError("store_integrity") from None
            former = replace(limits, max_artifact_bytes=8 * 1024 * 1024)
            if row and row[0] == json.dumps(asdict(former), sort_keys=True):
                return former
    return limits


def build_adapters(
    store: RuntimeStore, config: AdapterConfig, *, namespaced: bool = False
) -> tuple[OpenAICompatibleModel, ToolRegistry]:
    """Compose the same explicitly configured actor for local and batch runs."""
    entries: list[tuple[ToolSpec, ToolBackend]] = []
    if "sum" in config.run.allowed_tools:
        entries.append((SUM, SumBackend()))
    if config.tools is not None:
        backend = ToolService(store, config.tools, namespaced=namespaced)
        entries.extend(
            (spec, backend)
            for spec in service_specs(
                tuple(name for name in config.run.allowed_tools if name != "sum"), config.tools
            )
        )
    registry = ToolRegistry(store, tuple(entries), namespaced=namespaced)
    return OpenAICompatibleModel(
        store, registry, config.model, interaction_profile=config.interaction_profile
    ), registry


async def run_local(
    store_path: Path,
    config_path: Path,
    *,
    question: str | None,
    images: tuple[Path, ...] = (),
    resume: UUID | None = None,
    recover: bool = False,
) -> dict[str, object]:
    config = load_config(config_path)
    check_credentials(config)
    require(len(images) <= MAX_INPUT_IMAGES, "Input image count limit")
    require(
        (resume is not None and question is None and not images)
        or (resume is None and question is not None and 0 < len(question.encode()) <= 65536),
        "Choose a new question or an existing run to resume",
    )
    with RuntimeStore(store_path, adapter_limits(store_path)) as store:
        model, registry = build_adapters(store, config)
        if resume is None:
            run_id = uuid4()
            refs = tuple(ingest_path(store.files, path, run_id=run_id) for path in images)
            context = RunContext(
                run_id=run_id,
                external_task_id="local/" + str(run_id),
                input=Message(message_id=uuid4(), role=Role.USER, text=question or "", images=refs),
                config=config.run,
                model_id=config.model.model,
                model_version=model.version,
                prompt_version=model.prompt_version,
            )
        else:
            context = store.state(resume).context
            require(
                context.config == config.run
                and context.model_id == config.model.model
                and context.model_version == model.version
                and context.prompt_version == model.prompt_version,
                "Resume configuration changed",
            )
        runtime = DurableRollout(context, store, model, registry)
        state = await runtime.run(recover=recover)
        await runtime.drain()
        return {
            "run_id": str(context.run_id),
            "status": state.status,
            "result": to_data(state.result) if state.result else None,
            "model_calls": [to_data(a.model_outcome) for a in state.actions if a.model_outcome],
        }
