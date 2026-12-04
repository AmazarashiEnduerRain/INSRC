"""Four isolated, identically seeded maintenance arms; no external model calls."""

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from insrc.domain.codec import strict_json, to_data
from insrc.domain.model_io import ModelUsage
from insrc.knowledge.contracts import (
    ExpectedTransition,
    ExperienceRevision,
    KnowledgeCommand,
    MutationKind,
    Producer,
    canonical,
    digest,
)
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import artifact_body, make_artifact
from insrc.learning.embeddings import HashEmbedding
from insrc.learning.generation import GenerationBudget, TextExecutor, TextReply
from insrc.learning.maintenance import MaintenancePolicy, MaintenanceTrigger, maintain
from insrc.learning.mutation import TextGatePolicy
from insrc.learning.store import LearningStore

NOW = datetime(2026, 11, 24, tzinfo=UTC)
TEXTS = (
    "When counting objects, inspect every region.\nDo not count reflections.",
    "When counting objects, inspect every region.\nDo not count reflections.",
    "When labels are blurry, enlarge the label.\nIf still unreadable, report uncertainty.",
    "When matching colors, inspect the legend.\nWhen matching colors, inspect the legend.",
    "For rotated charts, read axis orientation before values.",
)
PROBES = (
    "inspect every region",
    "Do not count reflections",
    "report uncertainty",
    "inspect the legend",
    "read axis orientation",
)


def _id(name: str) -> UUID:
    return uuid5(NAMESPACE_URL, "insrc-maintenance-fixture/v1/" + name)


def _seed(knowledge: KnowledgeStore, learning: LearningStore) -> tuple[ExperienceRevision, ...]:
    revisions = tuple(
        ExperienceRevision(
            experience_id=_id(f"experience/{i}"),
            revision_id=_id(f"revision/{i}"),
            parent_revision_ids=(),
            source_event_refs=(_id(f"source/{i}"),),
            import_sources=(),
            producer=Producer(kind="synthetic-maintenance-fixture", version="1"),
            text=text,
            created_at=NOW,
        )
        for i, text in enumerate(TEXTS)
    )
    created = knowledge.execute(
        KnowledgeCommand(
            operation_id=_id("seed"),
            kind=MutationKind.CREATE,
            revisions=revisions,
            created_at=NOW,
            decision_ref="synthetic-fixture/v1",
            reason="Identical four-arm input.",
        )
    )
    transitions = {item.revision_id: item for item in created.transitions}
    for item in revisions[:4]:
        transition = transitions[item.revision_id]
        knowledge.execute(
            KnowledgeCommand(
                operation_id=_id("publish/" + str(item.revision_id)),
                kind=MutationKind.PUBLISH,
                expected=(
                    ExpectedTransition(
                        revision_id=item.revision_id, transition_id=transition.transition_id
                    ),
                ),
                created_at=NOW,
                decision_ref="synthetic-fixture/v1",
                reason="Explicit fixture baseline.",
            )
        )
    baseline = knowledge.execute(
        KnowledgeCommand(
            operation_id=_id("baseline"),
            kind=MutationKind.FREEZE,
            created_at=NOW,
            decision_ref="synthetic-fixture/v1",
            reason="Freeze common fixture.",
        )
    )
    if baseline.snapshot is None:
        raise RuntimeError("Missing fixture snapshot")
    if learning.binding(_id("baseline-statistics")) is None:
        learning.bind(
            _id("baseline-statistics"),
            learning.put(
                make_artifact(
                    "maintenance-demo-baseline",
                    {
                        "snapshot": to_data(baseline.snapshot),
                        "statistics": knowledge.statistics(),
                        "fixture_sha256": digest([to_data(x) for x in revisions]),
                    },
                )
            ).artifact_id,
        )
    return revisions


def _coverage(knowledge: KnowledgeStore) -> dict[str, object]:
    texts = [item.text for item in knowledge.published()]
    return {
        "kind": "synthetic-substring-coverage-not-vqa-score",
        "passed": sum(any(probe in text for text in texts) for probe in PROBES),
        "total": len(PROBES),
        "probes": list(PROBES),
    }


class _FixtureGateway:
    identity = "maintenance-four-arm-fixture/v1"
    max_output_tokens = 1024

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def generate(self, operation: str, inputs_json: str) -> TextReply:
        await asyncio.sleep(0)
        self.calls.append(operation)
        data = strict_json(inputs_json)
        items = data["items"]
        proposal: dict[str, Any] = {
            "action": "keep",
            "parent_ids": [items[0]["revision_id"]],
            "reason": "No justified change in this synthetic group.",
        }
        if data["phase"] == "incremental":
            proposal["parent_ids"] = [data["candidate_id"]]
        elif data["phase"] == "reduce":
            if len(items) == 2 and items[0]["text"] == items[1]["text"]:
                proposal.update(
                    action="merge",
                    parent_ids=[x["revision_id"] for x in items],
                    text=items[0]["text"],
                    reason="Exact duplicate conditions and actions.",
                )
        elif data["phase"] == "refine":
            for item in items:
                lines = item["text"].splitlines()
                unique = list(dict.fromkeys(lines))
                if len(unique) < len(lines):
                    proposal.update(
                        action="refine",
                        parent_ids=[item["revision_id"]],
                        text="\n".join(unique),
                        reason="Remove an identical repeated line.",
                    )
                    break
        return TextReply(
            status="succeeded",
            text=canonical(proposal),
            may_have_been_sent=True,
            usage=ModelUsage(input_tokens=20, output_tokens=20, total_tokens=40),
        )


async def run_maintenance_demo(root: Path) -> dict[str, Any]:
    arms: dict[str, Any] = {}
    for name, flags in (
        ("none", (False, False, False)),
        ("incremental", (True, False, False)),
        ("incremental_reduce", (True, True, False)),
        ("incremental_reduce_refine", (True, True, True)),
    ):
        with (
            KnowledgeStore(root / name / "knowledge") as knowledge,
            LearningStore(root / name / "learning", knowledge.store_id) as learning,
        ):
            revisions = _seed(knowledge, learning)
            gateway = _FixtureGateway()
            embedding = HashEmbedding()
            budget = GenerationBudget(max_calls=32, max_reserved_output_tokens=65536)
            policy = MaintenancePolicy(
                incremental=flags[0],
                reduce=flags[1],
                refine=flags[2],
                target_count=4,
                min_similarity=0.99,
                max_model_calls=32,
            )
            executor = TextExecutor(learning, gateway, _id("budget"), budget)
            result = await maintain(
                knowledge,
                learning,
                _id("job"),
                executor=executor,
                embedding=embedding,
                candidate_ids=(revisions[-1].revision_id,),
                created_at=NOW,
                policy=policy,
                gate=TextGatePolicy(),
                trigger=MaintenanceTrigger(kind="explicit"),
            )
            baseline = learning.binding(_id("baseline-statistics"))
            if baseline is None:
                raise RuntimeError("Missing fixture baseline")
            arms[name] = {
                "report_id": result.artifact_id,
                "report": artifact_body(result),
                "baseline": artifact_body(baseline),
                "snapshot": to_data(knowledge.capture()),
                "published": [to_data(item) for item in knowledge.published()],
                "coverage": _coverage(knowledge),
                "generation_calls_this_process": gateway.calls,
                "embedding_calls_this_process": embedding.calls,
                "knowledge_statistics": knowledge.statistics(),
                "learning_statistics": learning.statistics(),
                "budget": to_data(budget),
                "policy": to_data(policy),
            }
    return {
        "arms": arms,
        "external_calls": 0,
        "semantic_quality_verified": False,
        "comparison_kind": "synthetic-common-input-isolated-arms/v1",
    }
