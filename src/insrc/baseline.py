"""Frozen offline engineering baseline through the public workflow assembly.

The repeated arithmetic task is an integration probe, not a held-out benchmark.
No synthetic before/after answer change is presented as a model improvement.
"""

import math
import time
import tracemalloc
from dataclasses import fields
from importlib.resources import files
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from insrc.domain.codec import Contract, require, strict_json
from insrc.domain.contracts import RunContext
from insrc.domain.hashing import sha256_text
from insrc.domain.model_io import KnowledgeModelPrepared, RunStartedKnowledge
from insrc.files import write_once
from insrc.knowledge.contracts import ExperienceRevision, KnowledgeSnapshot, canonical, digest
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import KnowledgeArtifact
from insrc.learning.generation import (
    ACCUMULATION_PROMPTS,
    MAINTENANCE_PROMPTS,
    PROMPTS,
    operation_version,
)
from insrc.learning.maintenance_demo import run_maintenance_demo
from insrc.learning.skills import SkillRevision
from insrc.learning.store import LearningStore


def baseline_contract(config: dict[str, Any]) -> dict[str, Any]:
    """Effective defaults and principal wire schemas are versioned with the fixture."""
    classes: tuple[type[Contract], ...] = (
        RunContext,
        RunStartedKnowledge,
        KnowledgeModelPrepared,
        ExperienceRevision,
        KnowledgeSnapshot,
        KnowledgeArtifact,
        SkillRevision,
    )
    return {
        "effective_config": config,
        "schemas": {
            cls.__name__: {
                "version": cls.schema_version,
                "fields": {field.name: str(field.type) for field in fields(cls)},
            }
            for cls in classes
        },
        "prompts": {
            name: {"version": operation_version(name), "digest": digest(text)}
            for name, text in {**PROMPTS, **ACCUMULATION_PROMPTS, **MAINTENANCE_PROMPTS}.items()
        },
    }


def _write_once(path: Path, content: str) -> None:
    """Reusing a baseline directory never silently changes frozen inputs."""
    write_once(
        path,
        content.encode("utf-8"),
        conflict_message="Baseline input changed",
        temporary_prefix=".baseline-",
    )


def _answer(result: dict[str, Any]) -> str | None:
    value = result.get("result")
    if not isinstance(value, dict):
        return None
    # Canonical runtime result is retained verbatim in the step report.
    final = value.get("final_answer")
    if not isinstance(final, dict):
        return None
    text = final.get("text")
    return text if isinstance(text, str) else None


def _view(step: dict[str, Any], expected: str) -> dict[str, Any]:
    result = step["result"]
    reading = result["reading"]
    usage = result["knowledge_usage"]
    selected = reading["selected"]
    answer = _answer(result)
    return {
        "answer": answer,
        "correct": answer == expected,
        "retrieved": reading["retrieved"],
        "selected_experience_ids": [x["identity"] for x in selected if x["kind"] == "experience"],
        "selected_skill_ids": [x["identity"] for x in selected if x["kind"] == "skill"],
        "exposed_ids": sorted({x for action in usage["actions"] for x in action["exposed_ids"]}),
        "event_count": result["event_count"],
        "reading_id": result["reading_id"],
        "snapshot": reading["snapshot"],
        "knowledge_statistics": step["knowledge_statistics"],
        "learning_statistics": step["learning_statistics"],
    }


async def run_baseline(root: Path) -> dict[str, Any]:
    """Run/replay the same immutable operation sequence with no external calls."""
    from insrc.workflow.application import run_workflow
    from insrc.workflow.config import load_workflow_config

    fixture_text = files("insrc").joinpath("baseline_fixture.json").read_text(encoding="utf-8")
    config_text = files("insrc").joinpath("baseline_fixture.toml").read_text(encoding="utf-8")
    fixture = strict_json(fixture_text)
    root.mkdir(parents=True, exist_ok=True)
    inputs = root / "inputs"
    inputs.mkdir(exist_ok=True)
    config_path = inputs / "baseline.toml"
    _write_once(config_path, config_text)
    _write_once(inputs / "fixture.json", fixture_text)
    frozen = strict_json(
        files("insrc").joinpath("baseline_contract.json").read_text(encoding="utf-8")
    )
    require(
        baseline_contract(load_workflow_config(config_path).manifest()) == frozen,
        "Frozen baseline contract changed; create a new baseline version",
    )
    steps: dict[str, Any] = {}
    times: dict[str, float] = {}
    started = time.perf_counter()
    own_trace = not tracemalloc.is_tracing()
    if own_trace:
        tracemalloc.start()

    async def step(name: str, action: str, **fields: object) -> dict[str, Any]:
        operation_id = uuid5(NAMESPACE_URL, "insrc.text-baseline/v1/" + name)
        request = {
            "schema_version": "insrc.workflow-request/v1",
            "operation_id": str(operation_id),
            "action": action,
            **fields,
        }
        path = inputs / f"{name}.json"
        _write_once(path, canonical(request))
        workflow_root = root / "workflow"
        resume = False
        if (workflow_root / "knowledge").exists() and (workflow_root / "learning").exists():
            with (
                KnowledgeStore(workflow_root / "knowledge") as knowledge,
                LearningStore(workflow_root / "learning", knowledge.store_id) as learning,
            ):
                resume = learning.binding(uuid5(operation_id, "workflow-input/v1")) is not None
        began = time.perf_counter()
        output = await run_workflow(workflow_root, config_path, path, resume=resume)
        times[name] = time.perf_counter() - began
        steps[name] = output
        require(output["status"] == "completed", "Baseline workflow did not complete")
        return output["result"]  # type: ignore[no-any-return]

    try:
        await step("initial-snapshot", "snapshot")
        await step("before", "infer", question=fixture["question"], external_task_id="before-probe")
        runs = []
        for index in range(fixture["rollouts_per_sample"]):
            result = await step(
                f"train-{index}",
                "infer",
                question=fixture["question"],
                external_task_id=fixture["task_id"],
            )
            runs.append(result["run_id"])
        accumulated = await step("accumulate", "accumulate", run_ids=runs)
        body = accumulated["body"]
        candidates = [item for sample in body["samples"] for item in sample["candidate_ids"]]
        require(bool(candidates) and body["skill_result_id"] is not None, "No baseline candidates")
        await step("maintain", "maintain", candidate_ids=candidates, trigger="batch_end")
        await step(
            "publish-skill",
            "publish-skill",
            result_id=body["skill_result_id"],
            decision_ref="insrc.text-baseline/v1",
            reason="Approved synthetic regression fixture; no semantic quality claim.",
        )
        await step("published-snapshot", "snapshot")
        await step("after", "infer", question=fixture["question"], external_task_id="after-probe")
        await step("old-only-maintain", "maintain", candidate_ids=[], trigger="explicit")
        await step("final-snapshot", "snapshot")
        began = time.perf_counter()
        four_arms = await run_maintenance_demo(root / "four-arms")
        times["four-arms"] = time.perf_counter() - began
        before = _view(steps["before"], fixture["expected_answer"])
        after = _view(steps["after"], fixture["expected_answer"])
        require(before["correct"] and after["correct"], "Synthetic arithmetic regression")
        require(
            not before["selected_experience_ids"] and not before["selected_skill_ids"],
            "Dirty baseline",
        )
        require(
            bool(after["selected_experience_ids"]) and bool(after["selected_skill_ids"]),
            "Missing published knowledge",
        )
        require(
            all("experience/" + x in after["exposed_ids"] for x in after["selected_experience_ids"])
            and all("skill/" + x in after["exposed_ids"] for x in after["selected_skill_ids"]),
            "Published knowledge not exposed to actor",
        )
        _, peak = tracemalloc.get_traced_memory()
        blobs = tuple((root / "workflow" / "runtime" / "blobs").glob("*/*"))
        ordered = sorted(times.values())
        return {
            "status": "completed",
            "schema_version": "insrc.baseline-report/v1",
            "fixture": fixture,
            "fixture_sha256": digest(fixture),
            "config_sha256": sha256_text(config_text),
            "contract_sha256": digest(frozen),
            "steps": steps,
            "comparison": {
                "before": before,
                "after": after,
                "task_metric_kind": fixture["task_metric_kind"],
                "semantic_quality_verified": False,
                "task_accuracy_change": int(after["correct"]) - int(before["correct"]),
            },
            "maintenance_comparison": four_arms,
            "measurements_this_process": {
                "elapsed_seconds": time.perf_counter() - started,
                "python_peak_traced_bytes": peak,
                "memory_scope": "baseline-python-allocations-not-rss"
                if own_trace
                else "shared-tracemalloc-session-not-rss",
                "stage_seconds": times,
                "stage_p50_seconds": ordered[math.ceil(0.5 * len(ordered)) - 1],
                "stage_p95_seconds": ordered[math.ceil(0.95 * len(ordered)) - 1],
                "latency_scope": "heterogeneous-local-stages-not-interaction-sla",
                "workflow_calls": {
                    name: sum(step["calls_this_process"][name] for step in steps.values())
                    for name in ("actor", "generation", "embedding")
                },
                "runtime_artifact_blobs": len(blobs),
                "runtime_artifact_bytes": sum(path.stat().st_size for path in blobs),
                "event_count": sum(
                    steps[name]["result"]["event_count"]
                    for name in ("before", "train-0", "train-1", "after")
                ),
            },
            "external_calls": 0,
            "semantic_quality_verified": False,
        }
    finally:
        if own_trace:
            tracemalloc.stop()
