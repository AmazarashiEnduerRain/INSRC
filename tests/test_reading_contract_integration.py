"""Rewrite correction preserves bounded reading selection and original fallback."""

import asyncio
from pathlib import Path
from uuid import uuid4

import pytest

from insrc.domain.codec import ContractError, strict_json
from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import canonical
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import KnowledgeArtifact, artifact_body
from insrc.learning.generation import GenerationBudget, TextExecutor, TextReply
from insrc.learning.generation_correction import REWRITE_PROFILE
from insrc.learning.reading import ReadingPolicyV2, prepare_reading
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.runtime import validate_reading
from insrc.learning.store import LearningStore
from insrc.workflow.config import load_workflow_config
from tests.test_knowledge_reading import ScriptedText, publish_experiences, task
from tests.test_learning_retrieval import FixtureVectors


@pytest.mark.parametrize(
    "enabled,second,format_limit,call_limit,expected_calls,success",
    (
        (True, "valid", 1, 8, 2, True),
        (True, "invalid", 1, 8, 2, False),
        (True, "valid", 0, 8, 1, False),
        (True, "valid", 1, 1, 1, False),
        (False, "valid", 1, 8, 1, False),
        (True, "empty", 1, 8, 2, True),
    ),
)
def test_reading_correction_raw_fallback_budget_and_reopen(
    tmp_path: Path,
    enabled: bool,
    second: str,
    format_limit: int,
    call_limit: int,
    expected_calls: int,
    success: bool,
) -> None:
    context, operation, scope = task(), uuid4(), uuid4()
    profile = REWRITE_PROFILE if enabled else None
    retry = LearningRetryPolicy(
        max_format_retries=format_limit, initial_delay_seconds=0, max_delay_seconds=0
    )
    budget = GenerationBudget(max_calls=call_limit, max_reserved_output_tokens=1024)
    policy = ReadingPolicyV2(mode="experience", rewrite=True, top_k=1, total_k=1)

    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        ids = publish_experiences(knowledge, ("first raw", "second unselected raw"))
        vectors = FixtureVectors({"first raw": (1, 0), "second unselected raw": (0, 1)})
        # The foreign key exists in the snapshot but was not supplied to rewrite.
        bad = canonical({str(ids[1]): "foreign rewrite"})
        good = canonical({} if second == "empty" else {str(ids[0]): "rewritten"})

        class Replies(ScriptedText):
            async def generate(self, operation: str, inputs_json: str) -> TextReply:
                self.calls.append((operation, strict_json(inputs_json)))
                return TextReply(
                    status="succeeded",
                    text=good if len(self.calls) > 1 and second != "invalid" else bad,
                    may_have_been_sent=True,
                )

        gateway = Replies()

        async def execute(knowledge: KnowledgeStore, learning: LearningStore) -> KnowledgeArtifact:
            return await prepare_reading(
                context,
                knowledge,
                learning,
                vectors,
                operation_id=operation,
                policy=policy,
                executor=TextExecutor(learning, gateway, scope, budget, retry_policy=retry),
                rewrite_contract_profile=profile,
            )

        before = knowledge.statistics()
        result = asyncio.run(execute(knowledge, learning))
        body = artifact_body(result)
        assert len(gateway.calls) == expected_calls
        assert body["decisions"][-1]["status"] == (
            "succeeded" if success else "failed_raw_experience"
        )
        assert [x["text"] for x in body["selected"]] == (
            [] if success and second == "empty" else ["rewritten" if success else "first raw"]
        )
        assert validate_reading(context, result).injection_text == body["injection_text"]
        assert knowledge.statistics() == before
        assert bad in [artifact_body(x)["text"] for x in learning.artifacts("generation")]
        request = artifact_body(learning.artifacts("reading-input")[0])
        assert ("rewrite_contract_profile" in request) is enabled
        if enabled:
            fixed = gateway.calls[0][1]["generation_correction_context"]
            assert fixed["context"]["allowed_experience_revision_ids"] == [str(ids[0])]
            assert learning.artifacts("generation-validation-feedback")
            if expected_calls == 2:
                assert gateway.calls[1][1]["generation_correction_context"] == fixed
                assert "validation_feedback" in gateway.calls[1][1]
        else:
            assert not learning.artifacts("generation-validation-feedback")
        stats = learning.statistics()
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        assert asyncio.run(execute(knowledge, learning)) == result
        assert learning.statistics() == stats
        assert len(gateway.calls) == expected_calls
        if not enabled:
            profile = REWRITE_PROFILE
            with pytest.raises(StoreError, match="binding_conflict"):
                asyncio.run(execute(knowledge, learning))


def test_rewrite_profile_configuration_and_omitted_identity(tmp_path: Path) -> None:
    path = tmp_path / "workflow.toml"
    base = '[workflow]\nprofile="fixture"\n'
    path.write_text(base, encoding="utf-8")
    old = load_workflow_config(path)
    assert old.rewrite_contract_profile is None
    assert "rewrite_contract_profile" not in old.manifest()
    explicit = base + 'rewrite_contract_profile="rewrite-contract/v1"\n'
    path.write_text(explicit + "[learning_retry]\n", encoding="utf-8")
    current = load_workflow_config(path)
    assert current.manifest()["rewrite_contract_profile"] == REWRITE_PROFILE
    assert current.manifest() != old.manifest()
    for content in (
        explicit,
        explicit.replace("rewrite-contract/v1", "unknown") + "[learning_retry]\n",
    ):
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ContractError):
            load_workflow_config(path)


def test_formal_workflow_assembles_rewrite_correction(tmp_path: Path) -> None:
    from insrc.workflow.application import WorkflowSession
    from insrc.workflow.fixtures import QUESTION

    path = tmp_path / "workflow.toml"
    path.write_text(
        '[workflow]\nprofile="fixture"\nrewrite_contract_profile="rewrite-contract/v1"\n'
        '[reading]\nprofile="multimodal/v2"\nmode="experience"\nrewrite=true\n'
        "[learning_retry]\ninitial_delay_seconds=0\nmax_delay_seconds=0\n",
        encoding="utf-8",
    )

    async def execute() -> None:
        async with WorkflowSession(tmp_path / "run", load_workflow_config(path)) as session:
            publish_experiences(session.knowledge, ("Check the image evidence.",))
            await session.run_request(
                {
                    "schema_version": "insrc.workflow-request/v1",
                    "operation_id": str(uuid4()),
                    "action": "infer",
                    "question": QUESTION,
                    "external_task_id": "formal-rewrite-assembly",
                },
                image_root=tmp_path,
            )
            inputs = session.learning.artifacts("reading-input")
            assert len(inputs) == 1
            assert artifact_body(inputs[0])["rewrite_contract_profile"] == REWRITE_PROFILE
            assert len(session.learning.artifacts("reading")) == 1

    asyncio.run(execute())
