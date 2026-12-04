"""The public Skill evidence entry point enforces the same feedback boundary."""

import asyncio
from pathlib import Path
from uuid import uuid4

import pytest

from insrc.domain.codec import ContractError, strict_json, to_data
from insrc.learning.accumulation import SampleFeedback
from insrc.learning.contracts import KnowledgeArtifact, make_artifact
from insrc.learning.generation import TextExecutor
from insrc.learning.production import SkillPolicy, _sample_inputs, produce_skill
from insrc.learning.store import LearningStore
from tests.test_accumulation import Gateway
from tests.test_accumulation_operations import NOW
from tests.test_adapters import png
from tests.test_skill_sample_production import freeze_runs, sample


@pytest.fixture
def trajectory(tmp_path: Path) -> KnowledgeArtifact:
    return freeze_runs(tmp_path / "runtime", (("a", "question", (png(),)),))[0]


@pytest.mark.parametrize("invalid", ["role", "sample", "extension", "not-list", "duplicate"])
def test_direct_skill_evidence_rejects_invalid_feedback_before_generation(
    tmp_path: Path,
    trajectory: KnowledgeArtifact,
    invalid: str,
) -> None:
    groups = (sample("a", trajectory),)
    with LearningStore(tmp_path / "learning", uuid4()) as store:
        store.put(trajectory)
        valid = to_data(
            SampleFeedback(
                external_task_id="a",
                role="user_feedback",
                text="Explicit observation",
                source_ref="user/1",
            )
        )
        feedback: object = [valid]
        if invalid == "role":
            valid["role"] = "held_out_test"
        elif invalid == "sample":
            valid["external_task_id"] = "other-sample"
        elif invalid == "extension":
            valid["ground_truth"] = "undeclared evaluation field"
        elif invalid == "not-list":
            feedback = valid
        else:
            feedback = [valid, valid]
        evidence = store.put(
            make_artifact(
                "accumulation-evidence",
                {
                    "sample": to_data(groups[0]),
                    "task_identity": _sample_inputs(store, (), groups)[0].task_identity,
                    "captions": [],
                    "feedback": feedback,
                },
                parents=(trajectory.artifact_id,),
            )
        )
        gateway = Gateway()
        executor = TextExecutor(store, gateway, uuid4())
        with pytest.raises(ContractError):
            asyncio.run(
                produce_skill(
                    store,
                    executor,
                    uuid4(),
                    samples=groups,
                    created_at=NOW,
                    evidence_ids={"a": evidence.artifact_id},
                    policy=SkillPolicy(refine_enabled=False),
                )
            )
        assert gateway.calls == [] and store.attempts() == ()


@pytest.mark.parametrize("malformed", ["kind", "missing-fields"])
def test_direct_skill_evidence_rejects_fake_caption_result_before_generation(
    tmp_path: Path,
    trajectory: KnowledgeArtifact,
    malformed: str,
) -> None:
    groups = (sample("a", trajectory),)
    image = next(
        ref
        for ref in strict_json(trajectory.body_json)["artifact_refs"]
        if ref["media_type"].startswith("image/")
    )
    with LearningStore(tmp_path / "learning", uuid4()) as store:
        store.put(trajectory)
        output = store.put(
            make_artifact(
                "other-output" if malformed == "kind" else "generation-rejection",
                {"operation": "caption", "status": "failed", "text": ""}
                if malformed == "kind"
                else {},
            )
        )
        evidence = store.put(
            make_artifact(
                "accumulation-evidence",
                {
                    "sample": to_data(groups[0]),
                    "task_identity": _sample_inputs(store, (), groups)[0].task_identity,
                    "captions": [
                        {"ref": image, "output_id": output.artifact_id, "status": "failed"}
                    ],
                    "feedback": [],
                },
                parents=(trajectory.artifact_id, output.artifact_id),
            )
        )
        gateway = Gateway()
        executor = TextExecutor(store, gateway, uuid4())
        with pytest.raises(ContractError):
            asyncio.run(
                produce_skill(
                    store,
                    executor,
                    uuid4(),
                    samples=groups,
                    created_at=NOW,
                    evidence_ids={"a": evidence.artifact_id},
                    policy=SkillPolicy(refine_enabled=False),
                )
            )
        assert gateway.calls == [] and store.attempts() == ()


def test_direct_skill_evidence_preserves_authorized_feedback(
    tmp_path: Path,
    trajectory: KnowledgeArtifact,
) -> None:
    groups = (sample("a", trajectory),)
    with LearningStore(tmp_path / "learning", uuid4()) as store:
        store.put(trajectory)
        feedback = [
            to_data(
                SampleFeedback(
                    external_task_id="a",
                    role="training_reference",
                    text="Explicit training evidence",
                    source_ref="training/1",
                )
            )
        ]
        evidence = store.put(
            make_artifact(
                "accumulation-evidence",
                {
                    "sample": to_data(groups[0]),
                    "task_identity": _sample_inputs(store, (), groups)[0].task_identity,
                    "captions": [],
                    "feedback": feedback,
                },
                parents=(trajectory.artifact_id,),
            )
        )
        gateway = Gateway()
        result = asyncio.run(
            produce_skill(
                store,
                TextExecutor(store, gateway, uuid4()),
                uuid4(),
                samples=groups,
                created_at=NOW,
                evidence_ids={"a": evidence.artifact_id},
                policy=SkillPolicy(refine_enabled=False),
            )
        )
        assert strict_json(result.body_json)["status"] == "candidate"
        assert gateway.calls[0][1]["evidence"]["feedback"] == feedback
        assert store.published() is None
