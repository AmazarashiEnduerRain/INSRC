"""Repeatable offline example of import, refine, snapshot and publication rollback."""

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid5

from insrc.domain.codec import require
from insrc.knowledge.contracts import (
    ExpectedTransition,
    KnowledgeCommand,
    MutationKind,
    Producer,
)
from insrc.knowledge.legacy import build_import_command, export_from_store
from insrc.knowledge.repository import KnowledgeStore


def run_knowledge_demo(root: Path) -> dict[str, object]:
    with KnowledgeStore(root) as store:
        now = datetime(2026, 1, 1, tzinfo=UTC)
        imported = build_import_command(
            '{"experiences":{"E7":"  Check image evidence.\\n","E2":"保留符号与空白。"}}',
            operation_id=uuid5(store.store_id, "demo/import"),
            created_at=now,
            decision_ref="synthetic-demo/v1",
            reason="Import synthetic text as candidates",
        )
        created = store.execute(imported)
        publications = []
        for transition in created.transitions:
            publications.append(
                store.execute(
                    KnowledgeCommand(
                        operation_id=uuid5(
                            store.store_id, f"demo/publish/{transition.revision_id}"
                        ),
                        kind=MutationKind.PUBLISH,
                        created_at=now,
                        decision_ref="synthetic-demo/v1",
                        reason="Explicit synthetic publication decision",
                        expected=(
                            ExpectedTransition(
                                revision_id=transition.revision_id,
                                transition_id=transition.transition_id,
                            ),
                        ),
                    )
                )
            )
        before = store.execute(
            KnowledgeCommand(
                operation_id=uuid5(store.store_id, "demo/before"),
                kind=MutationKind.FREEZE,
                created_at=now,
                decision_ref="synthetic-demo/v1",
                reason="Freeze original publication decisions",
            )
        )
        require(before.snapshot is not None, "Demo snapshot missing")
        if before.snapshot is None:
            raise RuntimeError("Demo snapshot missing")
        parent = store.revision(publications[0].transitions[0].revision_id)
        refined = replace(
            parent,
            revision_id=uuid5(store.store_id, "demo/refined"),
            parent_revision_ids=(parent.revision_id,),
            text="Check image evidence and record the visible supporting detail.",
            producer=Producer(kind="synthetic-refine", version="v1"),
        )
        child = store.execute(
            KnowledgeCommand(
                operation_id=uuid5(store.store_id, "demo/create-child"),
                kind=MutationKind.CREATE,
                created_at=now,
                decision_ref="synthetic-demo/v1",
                reason="Create an immutable refinement",
                revisions=(refined,),
            )
        )
        publication = store.execute(
            KnowledgeCommand(
                operation_id=uuid5(store.store_id, "demo/publish-child"),
                kind=MutationKind.PUBLISH,
                created_at=now,
                decision_ref="synthetic-demo/v1",
                reason="Atomically replace the parent publication",
                expected=(
                    ExpectedTransition(
                        revision_id=parent.revision_id,
                        transition_id=publications[0].transitions[0].transition_id,
                    ),
                    ExpectedTransition(
                        revision_id=refined.revision_id,
                        transition_id=child.transitions[0].transition_id,
                    ),
                ),
            )
        )
        after = store.execute(
            KnowledgeCommand(
                operation_id=uuid5(store.store_id, "demo/after"),
                kind=MutationKind.FREEZE,
                created_at=now,
                decision_ref="synthetic-demo/v1",
                reason="Freeze refined publication",
            )
        )
        store.execute(
            KnowledgeCommand(
                operation_id=uuid5(store.store_id, "demo/rollback"),
                kind=MutationKind.ROLLBACK,
                created_at=now,
                decision_ref="synthetic-demo/v1",
                reason="Restore parent qualification with appended transitions",
                rollback_operation_id=publication.operation_id,
                expected=tuple(
                    ExpectedTransition(revision_id=t.revision_id, transition_id=t.transition_id)
                    for t in publication.transitions
                ),
            )
        )
        restored = store.execute(
            KnowledgeCommand(
                operation_id=uuid5(store.store_id, "demo/restored"),
                kind=MutationKind.FREEZE,
                created_at=now,
                decision_ref="synthetic-demo/v1",
                reason="Freeze restored publication decisions",
            )
        )
        bundle = export_from_store(store, before.snapshot.snapshot_id)
        return {
            "store_id": str(store.store_id),
            "before_snapshot": before.snapshot.snapshot_id,
            "refined_snapshot": after.snapshot.snapshot_id if after.snapshot else None,
            "restored_snapshot": restored.snapshot.snapshot_id if restored.snapshot else None,
            "historical_experiences_json": bundle.experiences_json,
            "historical_manifest_json": bundle.manifest_json,
            "statistics": store.statistics(),
            "external_calls": 0,
        }
