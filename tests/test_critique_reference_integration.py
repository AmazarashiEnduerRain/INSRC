"""Snapshot-bound critique validation reaches accumulation and workflow configuration."""

import asyncio
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from insrc.domain.codec import ContractError, strict_json
from insrc.knowledge.contracts import canonical
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.accumulation import AccumulationPolicy, accumulate
from insrc.learning.contracts import artifact_body
from insrc.learning.experience import CRITIQUE_REFERENCE_PROFILE
from insrc.learning.generation import GenerationBudget, TextReply
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.store import LearningStore
from insrc.workflow.config import load_workflow_config
from tests.test_accumulation import Gateway
from tests.test_accumulation_operations import NOW
from tests.test_skill_sample_production import freeze_runs, sample


@pytest.mark.parametrize(
    "enabled,corrected,format_limit,call_limit,expected_calls,expected_candidates",
    (
        (True, True, 1, 16, 2, 1),
        (True, False, 1, 16, 2, 0),
        (True, True, 0, 16, 1, 0),
        (True, True, 1, 2, 1, 0),
        (False, True, 1, 16, 1, 0),
    ),
)
def test_atomic_sample_production_and_reopen(
    tmp_path: Path,
    enabled: bool,
    corrected: bool,
    format_limit: int,
    call_limit: int,
    expected_calls: int,
    expected_candidates: int,
) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("reference-sample", "Inspect text.", ()),))
    samples = (sample("reference-sample", *trajectories),)
    foreign = str(uuid4())
    bad = canonical(
        {
            "operations": [
                {"operation": "add", "text": "Check labels before measuring."},
                {"operation": "keep", "modified_from": foreign},
            ]
        }
    )
    good = canonical(
        {"operations": [{"operation": "add", "text": "Check labels before measuring."}]}
    )
    critique_inputs: list[dict[str, Any]] = []

    def reply(operation: str, inputs: dict[str, Any]) -> TextReply | None:
        if operation != "critique":
            return None
        critique_inputs.append(inputs)
        return TextReply(
            status="succeeded",
            text=good if corrected and len(critique_inputs) > 1 else bad,
            may_have_been_sent=True,
        )

    gateway = Gateway(reply)
    operation_id = uuid4()
    profile = CRITIQUE_REFERENCE_PROFILE if enabled else None
    retry = LearningRetryPolicy(
        max_format_retries=format_limit, initial_delay_seconds=0, max_delay_seconds=0
    )
    policy = AccumulationPolicy(
        produce_skill=False,
        experience_budget=GenerationBudget(max_calls=call_limit, max_reserved_output_tokens=4096),
    )

    async def execute(knowledge: KnowledgeStore, learning: LearningStore) -> Any:
        return await accumulate(
            knowledge,
            learning,
            operation_id,
            samples,
            gateway=gateway,
            created_at=NOW,
            policy=policy,
            retry_policy=retry,
            critique_reference_profile=profile,
        )

    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        for trajectory in trajectories:
            learning.put(trajectory)
        result = asyncio.run(execute(knowledge, learning))
        record = artifact_body(result)["samples"][0]
        assert len(record["candidate_ids"]) == expected_candidates
        assert len(critique_inputs) == expected_calls
        assert not knowledge.published()
        if expected_candidates:
            assert record["status"] == "completed"
            candidate = knowledge.revision(UUID(record["candidate_ids"][0]))
            assert candidate.text == "Check labels before measuring."
            assert candidate.parent_revision_ids == ()
            assert len(learning.artifacts("experience-operations")) == 1
        else:
            assert record["status"] in {"failed", "deferred"}
            assert not learning.artifacts("experience-operations")
            assert knowledge.statistics()["revisions"] == 0
        requests = learning.artifacts("accumulation-input")
        assert ("critique_reference_profile" in artifact_body(requests[0])) is enabled
        feedback = learning.artifacts("generation-validation-feedback")
        if enabled:
            context = critique_inputs[0]["generation_correction_context"]
            assert context["profile"] == CRITIQUE_REFERENCE_PROFILE
            assert context["context"]["allowed_experience_revision_ids"] == []
            assert feedback
            if expected_calls == 2:
                assert "validation_feedback" in critique_inputs[1]
                assert critique_inputs[1]["generation_correction_context"] == context
        else:
            assert not feedback
            assert "generation_correction_context" not in critique_inputs[0]
        generation_texts = [
            artifact_body(item)["text"] for item in learning.artifacts("generation")
        ]
        assert bad in generation_texts
        stats = knowledge.statistics(), learning.statistics()
        calls = len(gateway.calls)
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        assert asyncio.run(execute(knowledge, learning)) == result
        assert (knowledge.statistics(), learning.statistics()) == stats
        assert len(gateway.calls) == calls


def test_config_opt_in_is_frozen_and_omission_keeps_old_identity(tmp_path: Path) -> None:
    path = tmp_path / "workflow.toml"
    path.write_text('[workflow]\nprofile="fixture"\n', encoding="utf-8")
    old = load_workflow_config(path)
    assert old.critique_reference_profile is None
    assert "critique_reference_profile" not in old.manifest()
    path.write_text(
        '[workflow]\nprofile="fixture"\ncritique_reference_profile="experience-reference/v1"\n'
        "[learning_retry]\nmax_format_retries=1\n",
        encoding="utf-8",
    )
    current = load_workflow_config(path)
    assert current.manifest()["critique_reference_profile"] == CRITIQUE_REFERENCE_PROFILE
    assert current.learning_retry is not None and current.learning_retry.max_format_retries == 1
    assert current.manifest() != old.manifest()
    for content in (
        '[workflow]\nprofile="fixture"\ncritique_reference_profile="experience-reference/v1"\n',
        '[workflow]\nprofile="fixture"\ncritique_reference_profile="unknown"\n[learning_retry]\n',
    ):
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ContractError):
            load_workflow_config(path)


def test_formal_workflow_passes_reference_policy_to_accumulation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from insrc.experiments.application import run_experiment
    from insrc.workflow.fixtures import WorkflowFixtureGateway
    from tests.experiment_helpers import fixture_config, prepared_shard

    path = fixture_config(tmp_path)
    original_config = path.read_text(encoding="utf-8")
    assert "[workflow]" in original_config
    path.write_text(
        original_config.replace(
            "[workflow]",
            '[workflow]\ncritique_reference_profile="experience-reference/v1"',
            1,
        )
        + "\n[learning_retry]\ninitial_delay_seconds=0\nmax_delay_seconds=0\n",
        encoding="utf-8",
    )
    original = WorkflowFixtureGateway.generate
    observed: list[dict[str, Any]] = []

    async def inspect(self: WorkflowFixtureGateway, operation: str, inputs_json: str) -> TextReply:
        if operation == "critique":
            observed.append(strict_json(inputs_json))
        return await original(self, operation, inputs_json)

    monkeypatch.setattr(WorkflowFixtureGateway, "generate", inspect)
    shards = (prepared_shard(tmp_path, "train", ("train/reference",)),)
    result = asyncio.run(run_experiment(tmp_path / "experiment", path, shards))
    assert result["status"] == "ready"
    assert len(observed) == 1
    assert observed[0]["generation_correction_context"]["profile"] == CRITIQUE_REFERENCE_PROFILE
