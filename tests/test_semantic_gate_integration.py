"""New publication policy reaches configuration, actual wire prompts and maintenance."""

import asyncio
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest

from insrc.domain.codec import ContractError, strict_json, to_data
from insrc.domain.hashing import sha256_text
from insrc.knowledge.contracts import PublicationState, canonical
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import artifact_body
from insrc.learning.generation import OpenAITextGateway, TextExecutor
from insrc.learning.maintenance import MaintenancePolicy, maintain
from insrc.learning.maintenance_prompts import (
    MAINTENANCE_PROFILE,
    SEMANTIC_PUBLICATION_PROFILE,
    SEMANTIC_PUBLICATION_PROMPT_VERSION,
)
from insrc.learning.mutation import ConservativeSemanticGate, TextGatePolicy
from insrc.learning.semantic_gate import SOURCE_BLOCK_HEADER, canonical_source_text, source_block
from insrc.learning.store import LearningStore
from insrc.workflow.config import load_workflow_config
from tests.test_learning_generation import completion, config
from tests.test_semantic_maintenance import NOW, REWRITE, Embedding, seed


def test_explicit_configuration_freezes_new_gate_and_zero_review_model_budget(
    tmp_path: Path,
) -> None:
    path = tmp_path / "workflow.toml"
    path.write_text(
        '[workflow]\nprofile="fixture"\nmaintenance_prompt_profile="semantic-gate/v1"\n'
        '[gate]\nmode="semantic-gate/v1"\nmax_checks=12\nmax_input_bytes=16384\n',
        encoding="utf-8",
    )
    loaded = load_workflow_config(path)
    assert isinstance(loaded.gate, ConservativeSemanticGate)
    assert loaded.gate.max_checks == 12
    assert loaded.gate.max_model_calls == loaded.gate.max_model_tokens == 0
    assert loaded.manifest()["gate"] == to_data(loaded.gate)
    assert loaded.manifest()["maintenance_prompt_profile"] == SEMANTIC_PUBLICATION_PROFILE
    path.write_text('[workflow]\nprofile="fixture"\n', encoding="utf-8")
    legacy = load_workflow_config(path)
    assert type(legacy.gate) is TextGatePolicy
    assert "maintenance_prompt_profile" not in legacy.manifest()
    assert "max_checks" not in legacy.manifest()["gate"]


@pytest.mark.parametrize(
    "text",
    (
        '[workflow]\nprofile="fixture"\n[gate]\nmode="semantic-gate/v1"\n',
        '[workflow]\nprofile="fixture"\nmaintenance_prompt_profile="policy-aware/v2"\n'
        '[gate]\nmode="semantic-gate/v1"\n',
        '[workflow]\nprofile="fixture"\nmaintenance_prompt_profile="semantic-gate/v1"\n',
        '[workflow]\nprofile="fixture"\nmaintenance_prompt_profile="semantic-gate/v1"\n'
        '[gate]\nmode="semantic-gate/v1"\nmax_model_calls=1\n',
    ),
)
def test_configuration_cannot_pair_new_gate_with_old_prompt_or_spend_review_tokens(
    tmp_path: Path, text: str
) -> None:
    path = tmp_path / "bad.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ContractError):
        load_workflow_config(path)


@pytest.mark.parametrize("safe", (False, True))
def test_wire_to_publication_and_closed_reopen(tmp_path: Path, safe: bool) -> None:
    requests: list[dict[str, Any]] = []
    gate = ConservativeSemanticGate()
    job_id, scope_id = uuid4(), uuid4()
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        old, candidate = seed(knowledge)
        before = knowledge.capture()

        def reply(request: httpx.Request) -> httpx.Response:
            body = strict_json(request.content.decode())
            requests.append(body)
            inputs = strict_json(body["messages"][1]["content"])
            revisions = tuple(knowledge.revision(UUID(x["revision_id"])) for x in inputs["items"])
            response = completion()
            response["choices"][0]["message"]["content"] = canonical(
                {
                    "action": "merge",
                    "parent_ids": [str(x.revision_id) for x in revisions],
                    "text": canonical_source_text(revisions) if safe else REWRITE,
                    "reason": "Fixture proposes consolidation.",
                }
            )
            return httpx.Response(200, json=response)

        gateway = OpenAITextGateway(
            config(),
            maintenance_prompt_profile=SEMANTIC_PUBLICATION_PROFILE,
            maintenance_gate=gate,
            transport=httpx.MockTransport(reply),
        )
        executor = TextExecutor(learning, gateway, scope_id)
        policy = MaintenancePolicy(reduce=False, refine=False)

        async def execute(k: KnowledgeStore, store: LearningStore, run: TextExecutor) -> Any:
            return await maintain(
                k,
                store,
                job_id,
                executor=run,
                embedding=Embedding(),
                candidate_ids=(candidate.revision_id,),
                created_at=NOW,
                gate=gate,
                policy=policy,
                prompt_profile=SEMANTIC_PUBLICATION_PROFILE,
            )

        report = asyncio.run(execute(knowledge, learning, executor))
        assert len(requests) == 1
        system_prompt = requests[0]["messages"][0]["content"]
        assert "denominator, units" in system_prompt
        assert "No paraphrasing" in system_prompt
        assert "No model semantic reviewer is enabled" in system_prompt
        assert (
            gateway.prompt_version("maintenance_incremental") == SEMANTIC_PUBLICATION_PROMPT_VERSION
        )
        inputs = strict_json(requests[0]["messages"][1]["content"])
        assert inputs["maintenance_policy"] == gateway.maintenance_binding()
        assert inputs["source_block_header"] == SOURCE_BLOCK_HEADER
        for row in inputs["items"]:
            assert row["text_utf8_sha256"] == sha256_text(row["text"])
            assert row["source_block"] == source_block(row["text"])
        manifest = learning.artifacts("maintenance-manifest")[0]
        frozen = artifact_body(manifest)
        assert frozen["semantic_review_budget"]["policy"] == to_data(gate)
        assert frozen["semantic_review_budget"]["deadline_epoch"] == frozen["deadline_epoch"]
        assert frozen["semantic_review_budget"]["max_model_calls"] == 0
        assert frozen["semantic_review_budget"]["max_model_tokens"] == 0
        mutation = artifact_body(learning.artifacts("text-mutation")[0])
        assert mutation["status"] == ("committed" if safe else "deferred")
        if safe:
            assert knowledge.current(old.revision_id).state == PublicationState.SUPERSEDED
            assert len(knowledge.capture().entries) == 1
            assert knowledge.revision(
                knowledge.capture().entries[0].revision_id
            ).text == canonical_source_text((old, candidate))
        else:
            assert knowledge.capture() == before
            assert knowledge.current(candidate.revision_id).state == PublicationState.CANDIDATE
        report_id = report.artifact_id
        stats = knowledge.statistics()
    with (
        KnowledgeStore(tmp_path / "knowledge") as reopened,
        LearningStore(tmp_path / "learning", reopened.store_id) as reopened_learning,
    ):
        resumed = asyncio.run(
            execute(reopened, reopened_learning, TextExecutor(reopened_learning, gateway, scope_id))
        )
        assert resumed.artifact_id == report_id
        assert len(requests) == 1
        assert reopened.statistics() == stats


def test_new_gate_cannot_silently_reuse_legacy_gateway_identity() -> None:
    gate = ConservativeSemanticGate()
    with pytest.raises(ContractError):
        OpenAITextGateway(
            config(), maintenance_prompt_profile=MAINTENANCE_PROFILE, maintenance_gate=gate
        )
    current = OpenAITextGateway(
        config(), maintenance_prompt_profile=SEMANTIC_PUBLICATION_PROFILE, maintenance_gate=gate
    )
    old = OpenAITextGateway(
        config(), maintenance_prompt_profile=MAINTENANCE_PROFILE, maintenance_gate=TextGatePolicy()
    )
    assert current.identity != old.identity
    assert current.legacy_identity is None
