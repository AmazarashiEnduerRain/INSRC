"""Versioned phase limits constrain real maintenance work without granting resources."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from scripts.compare_maintenance_acceptance import _branch_config

import insrc.learning.maintenance as module
from insrc.domain.codec import ContractError, to_data
from insrc.durable.storage_support import StoreError
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import KnowledgeArtifact
from insrc.learning.maintenance import (
    MaintenancePolicy,
    MaintenancePolicyV2,
    decode_maintenance_policy,
)
from insrc.learning.store import LearningStore
from insrc.workflow.config import load_workflow_config
from tests.experiment_helpers import fixture_config
from tests.test_maintenance import Embedding, Gateway, body, execute, seed


@pytest.fixture
def stores(tmp_path: Path) -> Iterator[tuple[KnowledgeStore, LearningStore]]:
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        with LearningStore(tmp_path / "learning", knowledge.store_id) as learning:
            yield knowledge, learning


def changing_refine(data: dict[str, Any]) -> dict[str, Any]:
    if data["phase"] != "refine":
        return Gateway.default(data)
    item = data["items"][0]
    return {
        "action": "refine",
        "parent_ids": [item["revision_id"]],
        "text": "\n".join(reversed(item["text"].splitlines())),
        "reason": "Reorder two complete independent lines in this legacy-gate fixture.",
    }


def test_legacy_wire_is_unchanged_and_v2_is_explicit() -> None:
    old = MaintenancePolicy()
    expected = {
        "type": "MaintenancePolicy",
        "schema_version": "insrc.learning/v1",
        "incremental": True,
        "reduce": True,
        "refine": True,
        "target_count": None,
        "target_bytes": None,
        "capacity": None,
        "top_k": 3,
        "min_similarity": 0.5,
        "group_size": 8,
        "small_library_size": 16,
        "cross_group_top_k": 2,
        "max_rounds": 3,
        "max_pairs": 128,
        "max_comparisons": 65536,
        "max_groups": 32,
        "max_units": 256,
        "max_index_entries": 1024,
        "max_index_bytes": 4194304,
        "max_input_bytes": 262144,
        "max_model_calls": 32,
        "max_model_input_bytes": 2097152,
        "max_model_output_tokens": 65536,
        "max_embedding_calls": 64,
        "max_embedding_input_bytes": 4194304,
        "embedding_timeout_seconds": 30,
        "max_seconds": 300,
    }
    assert to_data(old) == expected
    assert decode_maintenance_policy(expected) == old
    new = MaintenancePolicyV2()
    assert to_data(new) == {
        **expected,
        "type": "MaintenancePolicyV2",
        "schema_version": "insrc.maintenance-policy/v2",
        "reduce_max_rounds": None,
        "refine_max_rounds": None,
    }
    assert decode_maintenance_policy(to_data(new)) == new


@pytest.mark.parametrize("field", ["reduce_max_rounds", "refine_max_rounds"])
@pytest.mark.parametrize("value", [0, 17, True, 1.5, "2"])
def test_new_limits_reject_invalid_values(field: str, value: Any) -> None:
    with pytest.raises(ContractError):
        MaintenancePolicyV2(**{field: value})


@pytest.mark.parametrize(
    "update",
    [
        {"schema_version": "insrc.learning/v1"},
        {"type": "MaintenancePolicy"},
        {"type": []},
        {"unexpected": 1},
    ],
)
def test_decoder_rejects_schema_type_and_field_mismatch(update: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        decode_maintenance_policy({**to_data(MaintenancePolicyV2()), **update})


@pytest.mark.parametrize(
    "policy,expected_rounds",
    [
        (MaintenancePolicy(incremental=False, reduce=False), 3),
        (MaintenancePolicyV2(incremental=False, reduce=False), 3),
        (
            MaintenancePolicyV2(
                incremental=False, reduce=False, max_rounds=2, reduce_max_rounds=16
            ),
            2,
        ),
        (MaintenancePolicyV2(incremental=False, reduce=False, refine_max_rounds=1), 1),
        (MaintenancePolicyV2(incremental=False, reduce=False, refine_max_rounds=4), 4),
    ],
)
def test_real_refine_rounds_use_override_or_inherit(
    stores: tuple[KnowledgeStore, LearningStore], policy: MaintenancePolicy, expected_rounds: int
) -> None:
    knowledge, learning = stores
    seed(knowledge, ("Inspect the legend.\nCount every region.",), 1)
    gateway = Gateway(changing_refine)
    report = body(execute(stores, gateway=gateway, policy=policy))
    assert len(gateway.calls) == expected_rounds
    assert report["counters"]["refined"] == expected_rounds
    assert report["coverage"]["path_stops"]["refine"] == "round_limit"
    assert report["coverage"]["path_stops"]["reduce"] == "disabled"
    assert [body(x)["round"] for x in learning.artifacts("maintenance-refine-plan")] == list(
        range(expected_rounds)
    )
    assert body(learning.artifacts("maintenance-input")[0])["policy"] == to_data(policy)


@pytest.mark.parametrize("reduce_limit,expected_count", [(1, 2), (2, 1)])
def test_reduce_rounds_are_independent_of_refine(
    stores: tuple[KnowledgeStore, LearningStore], reduce_limit: int, expected_count: int
) -> None:
    knowledge, learning = stores
    seed(knowledge, ("Inspect legend.\nCount regions.",) * 4, 4)
    gateway = Gateway(changing_refine)
    policy = MaintenancePolicyV2(
        incremental=False,
        target_count=0,
        max_rounds=1,
        reduce_max_rounds=reduce_limit,
        refine_max_rounds=2,
    )
    report = body(execute(stores, gateway=gateway, policy=policy))
    assert report["after"]["count"] == expected_count
    assert report["counters"]["merged"] == 4 - expected_count
    assert report["counters"]["refined"] == 2
    assert [body(x)["round"] for x in learning.artifacts("maintenance-round")] == list(
        range(reduce_limit)
    )
    assert report["coverage"]["path_stops"] == {
        "incremental": "disabled",
        "reduce": "round_limit",
        "refine": "round_limit",
    }
    assert not report["target_reached"] and report["status"] == "partial"


def test_more_rounds_do_not_reset_shared_budget_on_reopen(tmp_path: Path) -> None:
    operation = uuid4()
    policy = MaintenancePolicyV2(
        incremental=False,
        target_count=1,
        reduce_max_rounds=1,
        refine_max_rounds=16,
        max_model_calls=2,
    )
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        with LearningStore(tmp_path / "learning", knowledge.store_id) as learning:
            seed(knowledge, ("Inspect legend.\nCount regions.",) * 2, 2)
            gateway = Gateway(changing_refine)
            first = body(
                execute((knowledge, learning), operation=operation, gateway=gateway, policy=policy)
            )
            assert [x["phase"] for x in gateway.calls] == ["reduce", "refine"]
            assert first["status"] == "deferred"
            assert first["model_usage"]["physical_attempts"] == 2
            manifest = learning.artifacts("maintenance-manifest")[0]
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        with LearningStore(tmp_path / "learning", knowledge.store_id) as learning:
            gateway = Gateway(changing_refine)
            again = body(
                execute((knowledge, learning), operation=operation, gateway=gateway, policy=policy)
            )
            assert not gateway.calls
            assert again["status"] == "deferred"
            assert again["stop_reason"] == first["stop_reason"]
            assert again["model_usage"]["physical_attempts"] == 2
            assert again["counters"]["merged"] == 1 and again["counters"]["refined"] == 1
            assert learning.artifacts("maintenance-manifest") == (manifest,)


def test_crash_reopen_preserves_deadline_and_completed_work(
    stores: tuple[KnowledgeStore, LearningStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    knowledge, learning = stores
    seed(knowledge, ("Inspect legend.\nCount regions.",), 1)
    policy = MaintenancePolicyV2(incremental=False, reduce=False, refine_max_rounds=1)
    operation, gateway = uuid4(), Gateway(changing_refine)
    original = module._Job.report

    def crash(self: module._Job, stop: str | None) -> KnowledgeArtifact:
        raise RuntimeError("After fixed round before report")

    monkeypatch.setattr(module._Job, "report", crash)
    with pytest.raises(RuntimeError, match="fixed round"):
        execute(stores, operation=operation, policy=policy, gateway=gateway)
    manifest = learning.artifacts("maintenance-manifest")[0]
    assert len(gateway.calls) == 1
    assert body(manifest)["deadline_epoch"] - body(manifest)["started_epoch"] == policy.max_seconds
    monkeypatch.setattr(module._Job, "report", original)
    monkeypatch.setattr(
        "insrc.learning.maintenance.time.time", lambda: body(manifest)["deadline_epoch"] + 1
    )
    restored = Gateway(changing_refine)
    report = body(execute(stores, operation=operation, policy=policy, gateway=restored))
    assert not restored.calls and report["stop_reason"] == "maintenance_time_exhausted"
    assert report["counters"]["refined"] == 1
    assert report["model_usage"]["physical_attempts"] == 1
    assert learning.artifacts("maintenance-manifest") == (manifest,)


@pytest.mark.parametrize("explicit", [False, True])
def test_frozen_identity_rejects_version_or_round_changes(
    stores: tuple[KnowledgeStore, LearningStore], explicit: bool
) -> None:
    knowledge, _ = stores
    seed(knowledge, ("Inspect legend.\nCount regions.",), 1)
    policy: MaintenancePolicy = (
        MaintenancePolicyV2(incremental=False, reduce=False, refine_max_rounds=1)
        if explicit
        else MaintenancePolicy(incremental=False, reduce=False, max_rounds=1)
    )
    operation, gateway = uuid4(), Gateway(changing_refine)
    first = execute(stores, operation=operation, policy=policy, gateway=gateway)
    assert execute(stores, operation=operation, policy=policy, gateway=gateway) == first
    changed = (
        replace(policy, refine_max_rounds=2)
        if isinstance(policy, MaintenancePolicyV2)
        else MaintenancePolicyV2(incremental=False, reduce=False, max_rounds=1)
    )
    with pytest.raises(StoreError, match="binding_conflict"):
        execute(stores, operation=operation, policy=changed, gateway=gateway)
    assert len(gateway.calls) == 1


def test_disabled_paths_do_not_consume_phase_allowance(
    stores: tuple[KnowledgeStore, LearningStore],
) -> None:
    seed(stores[0], ("Retain rare conditions.",), 1)
    gateway, embedding = Gateway(), Embedding()
    report = body(
        execute(
            stores,
            gateway=gateway,
            embedding=embedding,
            policy=MaintenancePolicyV2(
                incremental=False,
                reduce=False,
                refine=False,
                reduce_max_rounds=16,
                refine_max_rounds=16,
            ),
        )
    )
    assert not gateway.calls and embedding.calls == 0
    assert report["status"] == "completed"


def test_workflow_and_all_comparison_branches_keep_explicit_limits(tmp_path: Path) -> None:
    path = fixture_config(tmp_path)
    legacy = load_workflow_config(path)
    assert type(legacy.maintenance) is MaintenancePolicy
    path.write_text(
        path.read_text().replace(
            "[maintenance]", "[maintenance]\nrefine_max_rounds=1\nmax_rounds=5\nmax_model_calls=7\n"
        ),
        encoding="utf-8",
    )
    config = load_workflow_config(path)
    assert type(config.maintenance) is MaintenancePolicyV2
    assert config.maintenance.effective_reduce_max_rounds() == 5
    assert config.maintenance.effective_refine_max_rounds() == 1
    frozen = {"maintenance_policy": to_data(config.maintenance)}
    for branch in (
        "add-only",
        "incremental",
        "incremental-reduce",
        "incremental-reduce-refine",
        "old-old-reduce",
    ):
        actual = _branch_config(config, frozen, branch).maintenance
        assert type(actual) is MaintenancePolicyV2
        for key, value in to_data(config.maintenance).items():
            if key not in {"incremental", "reduce", "refine"}:
                assert to_data(actual)[key] == value
    assert (
        type(
            _branch_config(
                legacy, {"maintenance_policy": to_data(legacy.maintenance)}, "incremental"
            ).maintenance
        )
        is MaintenancePolicy
    )


@pytest.mark.parametrize("value", ["true", "0", "17", "1.5", '"2"'])
def test_workflow_rejects_invalid_phase_limits(tmp_path: Path, value: str) -> None:
    path = fixture_config(tmp_path)
    path.write_text(
        path.read_text().replace("[maintenance]", f"[maintenance]\nreduce_max_rounds={value}\n"),
        encoding="utf-8",
    )
    with pytest.raises(ContractError):
        load_workflow_config(path)
