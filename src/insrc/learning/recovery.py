"""Bounded public recovery references, without task text or provider credentials."""

from typing import Any
from uuid import UUID, uuid5

from insrc.learning.contracts import artifact_body
from insrc.learning.store import LearningStore


def learning_recovery_tasks(store: LearningStore) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    generations: dict[str, list[Any]] = {}
    for attempt in store.attempts():
        request = artifact_body(store.artifact(attempt.request_artifact_id))
        if "logical_operation_id" in request:
            generations.setdefault(request["logical_operation_id"], []).append((request, attempt))
    for source in store.artifacts("generation-logical-input"):
        body = artifact_body(source)
        logical = UUID(body["operation_id"])
        if store.binding(uuid5(logical, "logical-result")) is not None:
            continue
        attempts = generations.get(str(logical), [])
        if not attempts:
            continue
        request, attempt = max(attempts, key=lambda pair: pair[0]["attempt_index"])
        if request["attempt_index"] + 1 >= body["policy"]["max_attempts"]:
            continue
        outcome = (
            store.artifact(attempt.outcome_artifact_id)
            if attempt.outcome_artifact_id
            else store.find("generation", attempt.request_artifact_id)
        )
        if outcome is None or artifact_body(outcome)["status"] == "unknown":
            rows.append(
                {
                    "kind": "generation",
                    "logical_operation_id": str(logical),
                    "parent_attempt_id": str(attempt.operation_id),
                    "authorization_recorded": store.binding(
                        uuid5(attempt.operation_id, "retry-decision")
                    )
                    is not None,
                }
            )
    embedding: dict[str, list[Any]] = {}
    for item in store.artifacts("durable-embedding-attempt"):
        embedding.setdefault(artifact_body(item)["logical_id"], []).append(item)
    for logical_id, attempts in embedding.items():
        parent = max(attempts, key=lambda item: artifact_body(item)["attempt_index"])
        logical_artifact = store.artifact(parent.parents[0])
        scope = artifact_body(store.artifact(logical_artifact.parents[0]))
        if artifact_body(parent)["attempt_index"] + 1 >= scope["policy"]["max_attempts"]:
            continue
        outcome = store.find("durable-embedding-outcome", parent.artifact_id)
        if outcome is None or artifact_body(outcome)["status"] == "unknown":
            rows.append(
                {
                    "kind": "embedding",
                    "logical_operation_id": logical_id,
                    "parent_attempt_id": parent.artifact_id,
                    "authorization_recorded": store.find(
                        "durable-embedding-retry-decision", parent.artifact_id
                    )
                    is not None,
                }
            )
    rows.sort(key=lambda item: (item["kind"], item["logical_operation_id"]))
    return {
        "tasks": rows[:64],
        "total": len(rows),
        "truncated": len(rows) > 64,
        "scope": "owned-learning-store",
        "unknown_cost_retained": True,
    }
