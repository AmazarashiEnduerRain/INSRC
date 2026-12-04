"""Cached caption reuse and storage capacity must not force fresh operations."""

import asyncio
import sqlite3
from dataclasses import replace
from pathlib import Path
from uuid import uuid4, uuid5

import pytest

from insrc.domain.codec import ContractError, to_data
from insrc.durable.storage_support import StoreError
from insrc.learning.contracts import artifact_body, make_artifact
from insrc.learning.generation import GenerationBudget, GenerationRejected, TextExecutor
from insrc.learning.store import LearningStore, LearningStoreLimits
from insrc.workflow.config import load_workflow_config
from tests.test_learning_budget import Replies, succeeded


def test_cache_reuse_does_not_consume_new_physical_attempt_allowance(tmp_path: Path) -> None:
    scope = uuid4()
    policy = GenerationBudget(max_calls=2, max_local_attempts=2)
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Replies(succeeded())
        executor = TextExecutor(store, gateway, scope, policy, category="caption")
        first = asyncio.run(executor.run(uuid4(), "extract", {"same": 1}))
        for _ in range(70):
            assert asyncio.run(executor.run(uuid4(), "extract", {"same": 1})) == first
        report = executor.scope.usage()
        assert report["local_attempts"] == 71
        assert report["physical_attempts"] == report["external_calls"] == 1
        assert report["cache_hits"] == 70 and report["remaining_cache_uses"] == 4096 - 70
        assert gateway.calls == 1
    with LearningStore(tmp_path) as store:
        gateway = Replies(succeeded())
        executor = TextExecutor(store, gateway, scope, policy, category="caption")
        asyncio.run(executor.run(uuid4(), "extract", {"new": 2}))
        assert gateway.calls == 1 and executor.scope.usage()["physical_attempts"] == 2
        with pytest.raises(GenerationRejected, match="generation_local_attempts_exhausted"):
            asyncio.run(executor.run(uuid4(), "extract", {"new": 3}))


def test_cache_ceiling_is_independent_and_persisted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("insrc.learning.budget.MAX_CACHE_USES", 2)
    scope, cached_op = uuid4(), uuid4()
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Replies(succeeded())
        executor = TextExecutor(store, gateway, scope)
        result = asyncio.run(executor.run(uuid4(), "extract", {}))
        assert asyncio.run(executor.run(cached_op, "extract", {})) == result
        assert asyncio.run(executor.run(uuid4(), "extract", {})) == result
        with pytest.raises(GenerationRejected, match="generation_cache_uses_exhausted"):
            asyncio.run(executor.run(uuid4(), "extract", {}))
        assert asyncio.run(executor.run(cached_op, "extract", {})) == result
        asyncio.run(executor.run(uuid4(), "extract", {"new": True}))
        assert gateway.calls == 2
    with LearningStore(tmp_path) as store:
        executor = TextExecutor(store, Replies(succeeded()), scope)
        assert executor.scope.usage()["remaining_cache_uses"] == 0
        assert asyncio.run(executor.run(cached_op, "extract", {})) == result


def test_existing_v2_scope_keeps_original_local_policy(tmp_path: Path) -> None:
    scope = uuid4()
    policy = GenerationBudget(max_local_attempts=2)
    with LearningStore(tmp_path, uuid4()) as store:
        original = store.put(
            make_artifact(
                "generation-budget",
                {
                    "version": 2,
                    "scope_id": str(scope),
                    "budget": to_data(policy),
                    "category": "knowledge",
                    "local_policy": None,
                },
            )
        )
        store.bind(uuid5(scope, "generation-budget"), original.artifact_id)
        executor = TextExecutor(store, Replies(succeeded()), scope, policy)
        assert executor.scope.artifact == original
        asyncio.run(executor.run(uuid4(), "extract", {}))
        asyncio.run(executor.run(uuid4(), "extract", {}))
    with LearningStore(tmp_path) as store:
        executor = TextExecutor(store, Replies(succeeded()), scope, policy)
        assert executor.scope.artifact == original
        assert artifact_body(executor.scope.artifact)["version"] == 2
        with pytest.raises(GenerationRejected, match="generation_local_attempts_exhausted"):
            asyncio.run(executor.run(uuid4(), "extract", {"new": 1}))


def test_parent_physical_limit_remains_binding_despite_child_cache(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = Replies(succeeded())
        parent = TextExecutor(store, gateway, uuid4(), GenerationBudget(max_local_attempts=1))
        child = parent.child(uuid4())
        result = asyncio.run(child.run(uuid4(), "extract", {}))
        for _ in range(3):
            assert asyncio.run(child.run(uuid4(), "extract", {})) == result
        with pytest.raises(GenerationRejected, match="generation_local_attempts_exhausted"):
            asyncio.run(child.run(uuid4(), "extract", {"new": 1}))
        assert gateway.calls == 1


def journal(root: Path) -> list[tuple[object, ...]]:
    with sqlite3.connect((root / "learning.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        return db.execute("SELECT * FROM journal ORDER BY sequence").fetchall()


def test_capacity_extension_preserves_journal_and_explicit_usage(tmp_path: Path) -> None:
    limits = LearningStoreLimits(max_entries=2)
    with LearningStore(tmp_path, uuid4(), limits=limits) as store:
        store.put(make_artifact("fixture", {"n": 1}))
        store.put(make_artifact("fixture", {"n": 2}))
        report = store.statistics()
        assert report["remaining_entries"] == 0 and report["capacity_percent"] == 100
        with pytest.raises(StoreError, match="capacity_exceeded"):
            store.put(make_artifact("fixture", {"n": 3}))
    original = journal(tmp_path)
    with pytest.raises(StoreError, match="capacity_exceeded"):
        LearningStore(tmp_path, limits=replace(limits, max_entries=1))
    assert journal(tmp_path) == original
    with LearningStore(tmp_path, limits=replace(limits, max_entries=3)) as store:
        store.put(make_artifact("fixture", {"n": 3}))
        assert store.statistics()["entries"] == 3
    assert journal(tmp_path)[:2] == original


def test_deployment_capacity_does_not_change_workflow_semantics(tmp_path: Path) -> None:
    path = tmp_path / "workflow.toml"
    path.write_text('[workflow]\nprofile="fixture"\n', encoding="utf-8")
    original = load_workflow_config(path)
    path.write_text(
        '[workflow]\nprofile="fixture"\n[learning_store]\nmax_entries=300000\n', encoding="utf-8"
    )
    enlarged = load_workflow_config(path)
    assert enlarged.learning_store_limits.max_entries == 300000
    assert enlarged.manifest() == original.manifest()


@pytest.mark.parametrize(
    "setting",
    [
        "max_entries=true",
        "max_entries=0",
        "max_entries=2000001",
        "max_journal_bytes=0",
        "max_database_bytes=65537",
        "min_free_bytes=0",
        "unknown=1",
    ],
)
def test_capacity_configuration_is_bounded(tmp_path: Path, setting: str) -> None:
    path = tmp_path / "workflow.toml"
    path.write_text(
        '[workflow]\nprofile="fixture"\n[learning_store]\n' + setting + "\n", encoding="utf-8"
    )
    with pytest.raises(ContractError, match="Invalid workflow configuration"):
        load_workflow_config(path)
