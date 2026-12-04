"""Opt-in output compatibility keeps raw text, provenance and legacy identities intact."""

import asyncio
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4, uuid5

import pytest

from insrc.domain.codec import ContractError, to_data
from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import canonical
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.accumulation import AccumulationPolicy, accumulate
from insrc.learning.contracts import artifact_body, make_artifact
from insrc.learning.experience import (
    OPERATIONS_VERSION,
    OPERATIONS_VERSION_V2,
    normalize_operations,
)
from insrc.learning.generation import TextExecutor, TextReply
from insrc.learning.output_protocol import OUTPUT_PROFILE
from insrc.learning.production import SkillPolicy, produce_skill, valid_sop
from insrc.learning.store import LearningStore
from tests.test_accumulation import Gateway
from tests.test_accumulation_operations import empty_snapshot, persist
from tests.test_knowledge_lifecycle import create, publish, revision
from tests.test_skill_production import NOW, SOP, RecordingGateway, publish_result
from tests.test_skill_sample_production import freeze_runs, sample

CASE_SOP = (
    SOP.replace("# Workflow", "# WORKFLOW")
    .replace("# Checks", "# checks")
    .replace("# Failure cases", "# Failure Cases")
)


def test_default_experience_artifact_keeps_legacy_bytes_and_extension_meaning() -> None:
    snapshot = empty_snapshot(UUID("944534fa-6081-438b-a774-f2ac753cda19"))
    raw = {"operations": [{"operation": "add", "op": "legacy metadata", "text": "  文本\n"}]}
    actual = normalize_operations(canonical(raw), snapshot=snapshot)
    expected = make_artifact(
        "experience-operations",
        {
            "version": OPERATIONS_VERSION,
            "raw": raw,
            "snapshot": to_data(snapshot),
            "operations": [{"operation": "add", "text": "  文本\n", "modified_from": None}],
        },
    )
    assert actual == expected
    # Golden identity also checked against the pre-C1 HEAD implementation.
    assert actual.artifact_id == "032c9c4dd246e352079d7b0f4dde6f0a56e6e356e866379a00beb576fb17e607"
    assert normalize_operations(canonical(raw), snapshot=snapshot, output_profile=None) == actual
    with pytest.raises(ContractError, match="Conflicting operation aliases"):
        normalize_operations(canonical(raw), snapshot=snapshot, output_profile=OUTPUT_PROFILE)


@pytest.mark.parametrize("aliases", [("op",), ("option", "op"), ("operation", "option", "op")])
def test_compatible_aliases_preserve_all_raw_fields(aliases: tuple[str, ...]) -> None:
    raw = {
        "operations": [{**dict.fromkeys(aliases, "add"), "experience": " 原文 ", "extra": [1, 2]}],
        "metadata": {"source": "untrusted model claim"},
    }
    artifact = normalize_operations(
        canonical(raw), snapshot=empty_snapshot(), output_profile=OUTPUT_PROFILE
    )
    body = artifact_body(artifact)
    assert body["version"] == OPERATIONS_VERSION_V2 and body["raw"] == raw
    assert body["operations"] == [{"operation": "add", "text": " 原文 ", "modified_from": None}]


@pytest.mark.parametrize(
    "proposal",
    [
        '{"operations":[{"op":"add","operation":"keep","text":"x"}]}',
        '{"operations":[{"op":"add","option":"modify","text":"x"}]}',
        '{"operations":[{"operation":"add","option":"keep","text":"x"}]}',
        '{"operations":[{"op":"add","path":"/experience/0","value":"x","text":"x"}]}',
        '[{"operation":"add","path":"ignored","text":"x"}]',
        '[{"option":"add","value":null,"text":"x"}]',
        '```json\n{"operations":[]}\n```',
        '{"operations":[],"operations":[]}',
        '[{"op":"add","text":"a","text":"b"}]',
        '[{"op":"delete","text":"x"}]',
        '[{"op":"add","text":"a","experience":"b"}]',
        '[{"op":"add","text":"x","symbol":{}}]',
    ],
)
def test_compatibility_does_not_repair_ambiguous_or_invalid_json(proposal: str) -> None:
    with pytest.raises(ContractError):
        normalize_operations(proposal, snapshot=empty_snapshot(), output_profile=OUTPUT_PROFILE)


def test_compatible_references_are_snapshot_bound_and_unique(tmp_path: Path) -> None:
    with KnowledgeStore(tmp_path) as knowledge:
        old = revision("original")
        create(knowledge, old)
        publish(knowledge, old)
        snapshot = knowledge.capture()
        keep = {"op": "keep", "modified_from": str(old.revision_id)}
        normalize_operations(canonical([keep]), snapshot=snapshot, output_profile=OUTPUT_PROFILE)
        for values in ([keep, keep], [{**keep, "modified_from": str(uuid4())}]):
            with pytest.raises(ContractError):
                normalize_operations(
                    canonical(values), snapshot=snapshot, output_profile=OUTPUT_PROFILE
                )


@pytest.mark.parametrize("profile", [None, OUTPUT_PROFILE])
def test_operations_restore_dispatches_version_and_reopens_without_rewriting(
    tmp_path: Path, profile: str | None
) -> None:
    operation_id = uuid4()
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        raw = [{"op": "add", "text": "original"}]
        if profile is None:
            raw[0].update(operation="add", op="legacy metadata")
        artifact = normalize_operations(
            canonical(raw), snapshot=knowledge.capture(), output_profile=profile
        )
        candidate_ids = persist(knowledge, learning, artifact, operation_id)
        before = knowledge.statistics()
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        assert persist(knowledge, learning, artifact, operation_id) == candidate_ids
        assert knowledge.statistics() == before
        assert learning.artifact(artifact.artifact_id) == artifact
        changed = artifact_body(artifact)
        changed["version"] = "text-experience-operations/v999"
        forged = make_artifact("experience-operations", changed)
        with pytest.raises(ContractError, match="Unknown Experience operations version"):
            persist(knowledge, learning, forged, uuid4())
        if profile:
            changed["version"] = OPERATIONS_VERSION
            forged = make_artifact("experience-operations", changed)
            with pytest.raises(ContractError, match="Missing Experience operation"):
                persist(knowledge, learning, forged, uuid4())


def test_sop_casefold_is_opt_in_without_changing_body_or_fragments() -> None:
    assert valid_sop(SOP) and valid_sop(SOP, output_profile=OUTPUT_PROFILE)
    assert not valid_sop(CASE_SOP)
    assert valid_sop(CASE_SOP, ("KEEP_CONDITION",), output_profile=OUTPUT_PROFILE)
    assert not valid_sop(CASE_SOP, ("keep_condition",), output_profile=OUTPUT_PROFILE)


@pytest.mark.parametrize(
    "text",
    [
        "# WORKFLOW\n# CHECKS\ncheck\n# FAILURE CASES\nstop",
        "## Workflow\nwork\n# checks\ncheck\n# failure cases\nstop",
        "```markdown\n" + CASE_SOP + "\n```",
        "# WORKFLOW\nwork\n```\n# checks\ncheck\n# failure cases\nstop\n```",
        CASE_SOP + "\n```unclosed",
        CASE_SOP + "汉" * 10923,
    ],
    ids=["empty-section", "nested-heading", "all-fenced", "fenced-headings", "open-fence", "bytes"],
)
def test_sop_compatibility_keeps_heading_fence_body_and_byte_constraints(text: str) -> None:
    assert not valid_sop(text, output_profile=OUTPUT_PROFILE)


@pytest.mark.parametrize("profile", [None, OUTPUT_PROFILE])
def test_direct_skill_production_publication_and_resume_share_profile(
    tmp_path: Path, profile: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("task", "question", ()),))
    operation, scope = uuid4(), uuid4()
    text = CASE_SOP if profile else SOP
    gateway = RecordingGateway(
        {step: TextReply(status="succeeded", text=text) for step in ("extract", "merge", "refine")}
    )
    policy = SkillPolicy(force_refine=True, required_fragments=("KEEP_CONDITION", "KEEP_EXCEPTION"))
    with LearningStore(tmp_path / "learning", uuid4()) as store:
        store.put(trajectories[0])
        result = asyncio.run(
            produce_skill(
                store,
                TextExecutor(store, gateway, scope),
                operation,
                (trajectories[0].artifact_id,),
                created_at=NOW,
                policy=policy,
                output_profile=profile,
            )
        )
        assert [step for step, _ in gateway.calls] == ["extract", "merge", "refine"]
        assert artifact_body(result)["status"] == "candidate"
        production_input = store.binding(uuid5(operation, "input"))
        assert production_input is not None
        validation = store.artifact(artifact_body(result)["validation_id"])
        for artifact in (production_input, validation):
            body = artifact_body(artifact)
            assert body.get("output_profile") == profile
            assert ("output_profile" in body) == bool(profile)
        mismatched_body = artifact_body(production_input)
        if profile:
            del mismatched_body["output_profile"]
        else:
            mismatched_body["output_profile"] = OUTPUT_PROFILE
        mismatched_input = make_artifact(
            production_input.kind, mismatched_body, production_input.parents
        )
        real_binding = store.binding
        with monkeypatch.context() as patch:
            patch.setattr(
                store,
                "binding",
                lambda key=None: (
                    mismatched_input if key == uuid5(operation, "input") else real_binding(key)
                ),
            )
            with pytest.raises(ContractError, match="Skill validation output profile changed"):
                publish_result(store, result)
        published = publish_result(store, result)
        assert store.text(published.revision_id) == text
    resumed = RecordingGateway()
    with LearningStore(tmp_path / "learning") as store:
        assert (
            asyncio.run(
                produce_skill(
                    store,
                    TextExecutor(store, resumed, scope),
                    operation,
                    (trajectories[0].artifact_id,),
                    created_at=NOW,
                    policy=policy,
                    output_profile=profile,
                )
            )
            == result
        )
        with pytest.raises(StoreError, match="binding_conflict"):
            asyncio.run(
                produce_skill(
                    store,
                    TextExecutor(store, resumed, scope),
                    operation,
                    (trajectories[0].artifact_id,),
                    created_at=NOW,
                    policy=policy,
                    output_profile=None if profile else OUTPUT_PROFILE,
                )
            )
        assert not resumed.calls


@pytest.mark.parametrize("completed", [False, True])
def test_old_unversioned_production_cannot_be_reinterpreted_with_new_profile(
    tmp_path: Path, completed: bool
) -> None:
    operation, scope = uuid4(), uuid4()
    policy, gateway = SkillPolicy(refine_enabled=False), RecordingGateway()
    with LearningStore(tmp_path, uuid4()) as store:
        request = store.put(
            make_artifact(
                "skill-production-input",
                {
                    "trajectories": [],
                    "policy": to_data(policy),
                    "created_at": NOW.isoformat(),
                    "model": gateway.identity,
                    "scope_id": str(scope),
                },
            )
        )
        store.bind(uuid5(operation, "input"), request.artifact_id)
        if completed:
            result = store.put(
                make_artifact(
                    "skill-production",
                    {"operation_id": str(operation), "status": "unchanged"},
                    (request.artifact_id,),
                )
            )
            store.bind(uuid5(operation, "result"), result.artifact_id)
        executor = TextExecutor(store, gateway, scope)
        before = store.statistics()
        with pytest.raises(ContractError, match="Legacy production output profile changed"):
            asyncio.run(
                produce_skill(
                    store,
                    executor,
                    operation,
                    created_at=NOW,
                    policy=policy,
                    output_profile=OUTPUT_PROFILE,
                )
            )
        assert store.statistics() == before and not gateway.calls


def test_accumulation_profile_reaches_experience_and_skill_and_binds_resume(tmp_path: Path) -> None:
    trajectories = freeze_runs(tmp_path / "runtime", (("task", "question", ()),))
    groups, operation = (sample("task", *trajectories),), uuid4()

    def reply(step: str, inputs: dict[str, Any]) -> TextReply | None:
        if step == "critique":
            return TextReply(status="succeeded", text='[{"op":"add","text":"Keep evidence"}]')
        if step in {"extract", "merge", "refine"}:
            return TextReply(status="succeeded", text=CASE_SOP)
        return None

    gateway = Gateway(reply)
    policy = AccumulationPolicy(skill_policy=SkillPolicy(refine_enabled=False))
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        learning.put(trajectories[0])
        result = asyncio.run(
            accumulate(
                knowledge,
                learning,
                operation,
                groups,
                gateway=gateway,
                created_at=NOW,
                policy=policy,
                output_profile=OUTPUT_PROFILE,
            )
        )
        body = artifact_body(result)
        assert body["status"] == "completed"
        operations = learning.artifact(body["samples"][0]["operations_id"])
        assert artifact_body(operations)["version"] == OPERATIONS_VERSION_V2
        skill = learning.artifact(body["skill_result_id"])
        published = publish_result(learning, skill)
        assert learning.text(published.revision_id) == CASE_SOP
        count = len(gateway.calls)
        assert (
            asyncio.run(
                accumulate(
                    knowledge,
                    learning,
                    operation,
                    groups,
                    gateway=gateway,
                    created_at=NOW,
                    policy=policy,
                    output_profile=OUTPUT_PROFILE,
                )
            )
            == result
        )
        with pytest.raises(StoreError, match="binding_conflict"):
            asyncio.run(
                accumulate(
                    knowledge,
                    learning,
                    operation,
                    groups,
                    gateway=gateway,
                    created_at=NOW,
                    policy=policy,
                )
            )
        assert len(gateway.calls) == count
        legacy = asyncio.run(
            accumulate(
                knowledge,
                learning,
                uuid4(),
                groups,
                gateway=gateway,
                created_at=NOW,
                policy=policy,
            )
        )
        assert artifact_body(legacy)["status"] == "partial"


def test_unknown_profile_fails_before_any_generation_or_store_write(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="Unknown knowledge output profile"):
        normalize_operations("[]", snapshot=empty_snapshot(), output_profile="future/v3")
    with pytest.raises(ContractError, match="Unknown knowledge output profile"):
        valid_sop(SOP, output_profile="future/v3")
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        gateway = RecordingGateway()
        executor = TextExecutor(learning, gateway, uuid4())
        before = learning.statistics()
        with pytest.raises(ContractError, match="Unknown knowledge output profile"):
            asyncio.run(
                produce_skill(
                    learning, executor, uuid4(), created_at=NOW, output_profile="future/v3"
                )
            )
        with pytest.raises(ContractError, match="Unknown knowledge output profile"):
            asyncio.run(
                accumulate(
                    knowledge,
                    learning,
                    uuid4(),
                    (),
                    gateway=gateway,
                    created_at=NOW,
                    output_profile="future/v3",
                )
            )
        assert learning.statistics() == before
        assert not gateway.calls
