"""Persisted pre-lineage jobs and current lineage jobs keep their paid request identities."""

import asyncio
import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4, uuid5

import pytest

from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import PublicationState
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import artifact_body
from insrc.learning.generation import GenerationBudget, TextExecutor
from insrc.learning.maintenance import (
    INCREMENTAL_PROFILE,
    MaintenancePolicy,
    MaintenancePolicyV2,
    MaintenancePolicyV3,
    MaintenancePolicyV4,
    maintain,
)
from insrc.learning.store import LearningStore
from tests.test_maintenance_modify_lifecycle import (
    NOW,
    _create_modify_candidate,
    _run_maintain,
    _seed_published,
)
from tests.test_semantic_maintenance import Embedding, Gateway

POLICIES = {
    "v1": MaintenancePolicy,
    "v2": MaintenancePolicyV2,
    "v3": MaintenancePolicyV3,
    "v3-lineage": MaintenancePolicyV3,
    "v4": MaintenancePolicyV4,
}


def _restore_fixture(root: Path, version: str, checkpoint: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (Path(__file__).parent / "fixtures/maintenance-upgrade" / (version + ".json")).read_text(
            encoding="utf-8"
        )
    )
    for name, filename in (("k", "knowledge.sqlite"), ("l", "learning.sqlite")):
        path = root / name / filename
        path.parent.mkdir(parents=True)
        with sqlite3.connect(path) as conn:
            conn.executescript(data["databases"][name])
    if checkpoint != "generated":
        # Take an authentic earlier journal prefix; no entry bodies or hashes change.
        kind = (
            "maintenance-manifest" if checkpoint == "before_manifest" else "maintenance-unit-input"
        )
        with sqlite3.connect(root / "l/learning.sqlite") as conn:
            rows = conn.execute("SELECT sequence,body FROM journal ORDER BY sequence").fetchall()
            cut = next(
                seq
                for seq, body in rows
                if (
                    json.loads(body).get("binding_key")
                    == str(uuid5(UUID(data["operation"]), "maintenance/input"))
                    if checkpoint == "before_binding"
                    else (json.loads(body).get("artifact") or {}).get("kind") == kind
                )
            )
            last = conn.execute(
                "SELECT sequence,entry_hash FROM journal WHERE sequence=?", (cut - 1,)
            ).fetchone()
            conn.execute("DELETE FROM journal WHERE sequence>=?", (cut,))
            conn.execute("UPDATE metadata SET head_sequence=?,head_hash=?", last)
    return data


@pytest.mark.parametrize("version", POLICIES)
@pytest.mark.parametrize(
    "checkpoint", ("before_binding", "before_manifest", "before_unit", "generated")
)
def test_unversioned_jobs_resume_original_route_and_paid_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, checkpoint: str
) -> None:
    data = _restore_fixture(tmp_path, version, checkpoint)
    monkeypatch.setattr(time, "time", lambda: data["clock_epoch"] + 1)
    op, scope, candidate = (UUID(data[key]) for key in ("operation", "scope", "candidate"))
    gateway = Gateway(
        lambda _: {
            "action": "keep",
            "parent_ids": [str(candidate)],
            "reason": "Preserve identical source lines.",
        }
    )
    for reopened in (False, True):
        with (
            KnowledgeStore(tmp_path / "k") as knowledge,
            LearningStore(tmp_path / "l", knowledge.store_id) as learning,
        ):
            request = learning.artifacts("maintenance-input")[0]
            assert "incremental_profile" not in artifact_body(request)
            generated_ids = [item.artifact_id for item in learning.artifacts("generation")]
            report = asyncio.run(
                maintain(
                    knowledge,
                    learning,
                    op,
                    executor=TextExecutor(
                        learning,
                        gateway,
                        scope,
                        GenerationBudget(max_calls=16, max_reserved_output_tokens=16384),
                    ),
                    embedding=Embedding(),
                    candidate_ids=(candidate,),
                    created_at=datetime.fromisoformat(data["created_at"]),
                    policy=POLICIES[version](reduce=False, refine=False, max_model_calls=1),
                )
            )
            assert artifact_body(report)["status"] == "completed"
            assert knowledge.current(candidate).state == PublicationState.PUBLISHED
            assert learning.binding(uuid5(op, "maintenance/input")) == request
            assert len(learning.attempts()) == 1
            assert gateway.calls == (0 if checkpoint == "generated" else 1)
            if checkpoint == "generated" or reopened:
                assert [a.artifact_id for a in learning.artifacts("generation")] == generated_ids
            kind = artifact_body(learning.artifacts("maintenance-unit-input")[0])["inputs"][
                "group_kind"
            ]
            lineage = version == "v4" or (
                version == "v3-lineage" and checkpoint in {"before_unit", "generated"}
            )
            assert kind == ("modify_parent" if lineage else "candidate")


@pytest.mark.parametrize("policy_type", (MaintenancePolicyV3, MaintenancePolicyV4))
def test_new_linear_candidate_chain_stops_at_current_published_frontier(
    tmp_path: Path, policy_type: type[MaintenancePolicy]
) -> None:
    with (
        KnowledgeStore(tmp_path / "k") as knowledge,
        LearningStore(tmp_path / "l", knowledge.store_id) as learning,
    ):
        (parent,) = _seed_published(knowledge, ("Verify the gauge units.",))
        child = _create_modify_candidate(knowledge, parent, "Verify the gauge units and ticks.")
        grandchild = _create_modify_candidate(
            knowledge, child, "Verify the gauge units, ticks, and legibility.", tag="grandchild"
        )
        seen: list[dict[str, Any]] = []

        def reply(data: dict[str, Any]) -> dict[str, Any]:
            seen.append(data)
            return {
                "action": "keep",
                "parent_ids": [data["candidate_id"]],
                "reason": "Retain rule.",
            }

        # _run_maintain defaults to semantic-maintenance/v1, so changed prose is reviewed.
        report = _run_maintain(
            (knowledge, learning),
            (child, grandchild),
            gateway=Gateway(reply),
            policy=policy_type(reduce=False, refine=False),  # type: ignore[arg-type]
        )
        assert artifact_body(report)["status"] == "completed"
        assert artifact_body(report)["counters"]["rejected"] == 0
        assert knowledge.published() == (grandchild,)
        assert [item["revision_id"] for item in seen[1]["items"]] == [
            str(grandchild.revision_id),
            str(child.revision_id),
        ]
        assert (
            artifact_body(learning.artifacts("maintenance-input")[0])["incremental_profile"]
            == INCREMENTAL_PROFILE
        )


@pytest.mark.parametrize("crash_kind", ("maintenance-manifest", "text-mutation-input"))
def test_new_profile_survives_crash_before_manifest_or_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, crash_kind: str
) -> None:
    op, scope = uuid4(), uuid4()
    gateway = Gateway(
        lambda data: {
            "action": "keep",
            "parent_ids": [data["candidate_id"]],
            "reason": "Retain rule.",
        }
    )
    with (
        KnowledgeStore(tmp_path / "k") as knowledge,
        LearningStore(tmp_path / "l", knowledge.store_id) as learning,
    ):
        (parent,) = _seed_published(knowledge, ("Verify gauge units.",))
        child = _create_modify_candidate(knowledge, parent, parent.text)
        original = learning.put

        def crash(artifact: Any) -> Any:
            if artifact.kind == crash_kind:
                raise RuntimeError("Simulated maintenance crash")
            return original(artifact)

        monkeypatch.setattr(learning, "put", crash)
        with pytest.raises(RuntimeError, match="Simulated maintenance crash"):
            _run_maintain(
                (knowledge, learning), (child,), gateway=gateway, operation=op, scope=scope
            )
        request = learning.binding(uuid5(op, "maintenance/input"))
        assert request is not None
        assert artifact_body(request)["incremental_profile"] == INCREMENTAL_PROFILE
        monkeypatch.undo()
    with (
        KnowledgeStore(tmp_path / "k") as knowledge,
        LearningStore(tmp_path / "l", knowledge.store_id) as learning,
    ):
        report = _run_maintain(
            (knowledge, learning), (child,), gateway=gateway, operation=op, scope=scope
        )
        assert artifact_body(report)["status"] == "completed"
        assert learning.binding(uuid5(op, "maintenance/input")) == request
        assert gateway.calls == 1
        assert knowledge.published() == (child,)
        assert datetime.fromisoformat(artifact_body(request)["created_at"]) == NOW


def test_unbound_legacy_input_cannot_change_policy_before_rebinding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _restore_fixture(tmp_path, "v3", "before_binding")
    monkeypatch.setattr(time, "time", lambda: data["clock_epoch"] + 1)
    with (
        KnowledgeStore(tmp_path / "k") as knowledge,
        LearningStore(tmp_path / "l", knowledge.store_id) as learning,
    ):
        executor = TextExecutor(
            learning,
            Gateway(),
            UUID(data["scope"]),
            GenerationBudget(max_calls=16, max_reserved_output_tokens=16384),
        )
        before = learning.statistics()
        with pytest.raises(StoreError, match="binding_conflict"):
            asyncio.run(
                maintain(
                    knowledge,
                    learning,
                    UUID(data["operation"]),
                    executor=executor,
                    embedding=Embedding(),
                    candidate_ids=(UUID(data["candidate"]),),
                    created_at=datetime.fromisoformat(data["created_at"]),
                    policy=MaintenancePolicyV3(reduce=False, refine=False, max_model_calls=2),
                )
            )
        assert learning.statistics() == before
