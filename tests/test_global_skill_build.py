"""Explicit post-training Skill assembly preserves provenance and old batching."""

import asyncio
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from insrc.domain.codec import ContractError
from insrc.experiments.application import run_experiment
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.generation import TextReply
from insrc.learning.global_skill import (
    SKILL_BUILD_PROFILE,
    freeze_global_skill_sources,
    load_global_skill_sources,
)
from insrc.learning.store import LearningStore
from insrc.workflow.fixtures import WorkflowFixtureGateway
from tests.experiment_helpers import fixture_config, prepared_shard
from tests.test_experiment_partial_rollouts import install_answers


def config(root: Path, *, global_build: bool = True, budget: int = 64) -> Path:
    path = fixture_config(root)
    text = path.read_text(encoding="utf-8")
    if global_build:
        text = text.replace(
            "[workflow]", f'[workflow]\nexperiment_skill_build_profile="{SKILL_BUILD_PROFILE}"'
        )
    text += f"\n[accumulation.skill_budget]\nmax_calls={budget}\nmax_reserved_output_tokens=65536\n"
    path.write_text(text, encoding="utf-8")
    return path


def test_global_build_waits_for_all_batches_and_matches_fixture_text(tmp_path: Path) -> None:
    texts = []
    for mode in (False, True):
        work = tmp_path / str(mode)
        work.mkdir()
        path = config(work, global_build=mode)
        train = prepared_shard(work, "train", ("one", "two", "three"))
        root = work / "store"
        result = asyncio.run(run_experiment(root, path, (train,), batch_size=1))
        assert result["status"] == "ready", result
        with KnowledgeStore(root / "knowledge") as knowledge:
            with LearningStore(root / "learning", knowledge.store_id) as learning:
                requests = [
                    artifact_body(item) for item in learning.artifacts("generation-request")
                ]
                counts = Counter(item["operation"] for item in requests)
                assert counts["extract"] == 3
                assert counts["merge"] == (1 if mode else 3)
                assert counts["refine"] == (0 if mode else 1)
                published = learning.published()
                assert published is not None
                texts.append(learning.text(published.revision_id))
                if mode:
                    assert len(learning.artifacts("skill-production")) == 1
                    assert len(learning.artifacts("skill-build-source")) == 3
                    completion = learning.artifact(result["global_skill_id"])
                    source_id = artifact_body(completion)["source_id"]
                    samples, evidence = load_global_skill_sources(learning, source_id)
                    assert [sample.external_task_id for sample in samples] == [
                        "one",
                        "two",
                        "three",
                    ]
                    assert set(evidence) == {"one", "two", "three"}
                    assert len(published.trajectory_ids) == len(published.sop_ids) == 3
                    chronology = list(learning.artifacts())
                    first_extract = next(
                        i
                        for i, item in enumerate(chronology)
                        if item.kind == "generation-request"
                        and artifact_body(item)["operation"] == "extract"
                    )
                    assert all(
                        i < first_extract
                        for i, item in enumerate(chronology)
                        if item.kind == "experiment-batch"
                    )
        again = asyncio.run(run_experiment(root, path, (train,), batch_size=1, resume=True))
        assert again["report_id"] == result["report_id"] and not any(
            again["calls_this_process"].values()
        )
    assert texts[0] == texts[1]  # Literal fixture only: not an assertion of real-model equivalence.


def test_more_than_sixteen_samples_are_all_used_and_c3_binds_final_skill(tmp_path: Path) -> None:
    path = config(tmp_path)
    train = prepared_shard(tmp_path, "train", tuple(f"sample-{n}" for n in range(17)))
    evaluation = prepared_shard(tmp_path, "eval", ("test",), role="evaluation")
    root = tmp_path / "store"
    result = asyncio.run(run_experiment(root, path, (train, evaluation), batch_size=8))
    assert result["status"] == "ready", result
    with KnowledgeStore(root / "knowledge") as knowledge:
        with LearningStore(root / "learning", knowledge.store_id) as learning:
            sources = learning.artifacts("global-skill-sources")
            assert len(sources) == 1 and artifact_body(sources[0])["sample_count"] == 17
            skill = learning.published()
            assert skill is not None and len(skill.trajectory_ids) == len(skill.sop_ids) == 17
            assert len(learning.artifacts("skill-production")) == 1
    judge = tmp_path / "judge.toml"
    judge.write_text('[primary]\nkind="exact"\n', encoding="utf-8")
    evaluated = asyncio.run(
        run_experiment(
            root,
            path,
            (train, evaluation),
            batch_size=8,
            phase="evaluate-scored",
            resume=True,
            judge_config_path=judge,
        )
    )
    assert evaluated["status"] == "completed", evaluated
    unscored = asyncio.run(
        run_experiment(root, path, (train, evaluation), batch_size=8, phase="evaluate", resume=True)
    )
    assert unscored["status"] == "completed", unscored


@pytest.mark.parametrize("words,refine", [(1000, 0), (1001, 1)])
def test_global_refine_uses_strict_size_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, words: int, refine: int
) -> None:
    path = config(tmp_path)
    path.write_text(
        path.read_text().replace("refine_min_words=10000", "refine_min_words=1000"),
        encoding="utf-8",
    )
    train = prepared_shard(tmp_path, "train", ("sample",))
    original = WorkflowFixtureGateway.generate
    calls = []
    base = "# Workflow\nInspect.\n# Checks\nVerify.\n# Failure cases\nAbstain."
    text = base + " " + " ".join("word" for _ in range(words - len(base.split())))
    assert len(text.split()) == words

    async def generate(self: WorkflowFixtureGateway, operation: str, inputs_json: str) -> TextReply:
        calls.append(operation)
        if operation == "merge":
            return TextReply(status="succeeded", text=text)
        return await original(self, operation, inputs_json)

    monkeypatch.setattr(WorkflowFixtureGateway, "generate", generate)
    result = asyncio.run(run_experiment(tmp_path / "store", path, (train,)))
    assert result["status"] == "ready", result
    assert calls.count("refine") == refine


def test_global_source_capacity_blocks_before_any_extract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Exercise the actual full orchestration refusal cheaply at a lower ceiling.
    # The separate 128-output test checks the real provenance parent boundary.
    import insrc.learning.global_skill as module

    monkeypatch.setattr(module, "MAX_GLOBAL_TRAJECTORIES", 1)
    path = config(tmp_path)
    train = prepared_shard(tmp_path, "train", ("one", "two"))
    root = tmp_path / "store"
    result = asyncio.run(run_experiment(root, path, (train,), batch_size=1))
    assert result["status"] == "blocked" and result["blocked_stage"] == "global-skill-sources"
    assert "trajectory capacity" in result["source_failure"]
    with KnowledgeStore(root / "knowledge") as knowledge:
        with LearningStore(root / "learning", knowledge.store_id) as learning:
            assert len(learning.artifacts("experiment-batch")) == 2
            assert not learning.artifacts("skill-production-input") and learning.published() is None


def test_source_manifest_rejects_missing_reordered_batches(tmp_path: Path) -> None:
    path = config(tmp_path)
    train = prepared_shard(tmp_path, "train", ("one", "two"))
    root = tmp_path / "store"
    result = asyncio.run(run_experiment(root, path, (train,), batch_size=1))
    assert result["status"] == "ready"
    with KnowledgeStore(root / "knowledge") as knowledge:
        with LearningStore(root / "learning", knowledge.store_id) as learning:
            frozen = learning.artifacts("experiment-manifest")[0]
            batches = tuple(item.artifact_id for item in learning.artifacts("experiment-batch"))
            for altered in (batches[:1], tuple(reversed(batches))):
                with pytest.raises(ContractError):
                    freeze_global_skill_sources(
                        learning, experiment_manifest_id=frozen.artifact_id, batch_ids=altered
                    )


def test_fixed_final_budget_does_not_reset_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = config(tmp_path, budget=2)
    train = prepared_shard(tmp_path, "train", ("one", "two", "three"))
    root = tmp_path / "store"
    original = WorkflowFixtureGateway.generate
    calls = []

    async def generate(self: WorkflowFixtureGateway, operation: str, inputs_json: str) -> TextReply:
        reply = await original(self, operation, inputs_json)
        if operation in {"extract", "merge"}:
            calls.append(operation)
            return replace(reply, may_have_been_sent=True)
        return reply

    monkeypatch.setattr(WorkflowFixtureGateway, "generate", generate)
    first = asyncio.run(run_experiment(root, path, (train,), batch_size=1))
    assert first["status"] == "blocked" and first["blocked_stage"] == "global-skill-build"
    count = len(calls)
    assert count == 1  # One slot is reserved for the final merge; it is not silently granted.
    again = asyncio.run(run_experiment(root, path, (train,), batch_size=1, resume=True))
    assert again["status"] == "blocked" and len(calls) == count


@pytest.mark.parametrize(
    "kind", ["global-skill-output-page", "skill-production", "experiment-global-skill"]
)
def test_crash_after_durable_final_work_reuses_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    path = config(tmp_path)
    train = prepared_shard(tmp_path, "train", ("one", "two"))
    root = tmp_path / "store"
    original = LearningStore.put
    crashed = False

    def put(self: LearningStore, item: KnowledgeArtifact) -> KnowledgeArtifact:
        nonlocal crashed
        result = original(self, item)
        if item.kind == kind and not crashed:
            crashed = True
            raise RuntimeError("Synthetic durable window")
        return result

    monkeypatch.setattr(LearningStore, "put", put)
    with pytest.raises(RuntimeError, match="durable window"):
        asyncio.run(run_experiment(root, path, (train,), batch_size=1))
    monkeypatch.setattr(LearningStore, "put", original)
    final = asyncio.run(run_experiment(root, path, (train,), batch_size=1, resume=True))
    assert final["status"] == "ready", final
    with KnowledgeStore(root / "knowledge") as knowledge:
        with LearningStore(root / "learning", knowledge.store_id) as learning:
            requests = Counter(
                artifact_body(item)["operation"]
                for item in learning.artifacts("generation-request")
            )
            assert requests["extract"] == 2 and requests["merge"] == 1
            assert len(learning.artifacts("experiment-global-skill")) == 1


def test_partial_selection_keeps_wrong_answers_and_excludes_execution_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = config(tmp_path)
    train = prepared_shard(tmp_path, "train", ("correct", "wrong", "failed"))
    install_answers(monkeypatch, ("42", "incorrect", None))
    root = tmp_path / "store"
    result = asyncio.run(
        run_experiment(
            root, path, (train,), batch_size=3, partial_policy="accept-terminal-partial/v1"
        )
    )
    assert result["status"] == "ready" and result["accepted_partial"], result
    with KnowledgeStore(root / "knowledge") as knowledge:
        with LearningStore(root / "learning", knowledge.store_id) as learning:
            samples, _ = load_global_skill_sources(
                learning, learning.artifacts("global-skill-sources")[0].artifact_id
            )
            assert [item.external_task_id for item in samples] == ["correct", "wrong"]
            published = learning.published()
            assert published is not None and len(published.trajectory_ids) == 2


def test_global_unknown_stays_deferred_and_resume_does_not_resend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = config(tmp_path)
    path.write_text(
        path.read_text() + "\n[learning_retry]\ninitial_delay_seconds=0\nmax_delay_seconds=0\n",
        encoding="utf-8",
    )
    train = prepared_shard(tmp_path, "train", ("one",))
    original = WorkflowFixtureGateway.generate
    calls = []

    async def generate(self: WorkflowFixtureGateway, operation: str, inputs_json: str) -> TextReply:
        if operation == "extract":
            calls.append(operation)
            return TextReply(
                status="unknown", error_code="transport_error", may_have_been_sent=True
            )
        return await original(self, operation, inputs_json)

    monkeypatch.setattr(WorkflowFixtureGateway, "generate", generate)
    root = tmp_path / "store"
    for resume in (False, True):
        result = asyncio.run(run_experiment(root, path, (train,), resume=resume))
        assert result["status"] == "blocked" and result["blocked_stage"] == "global-skill-build"
        assert calls == ["extract"]
    with KnowledgeStore(root / "knowledge") as knowledge:
        with LearningStore(root / "learning", knowledge.store_id) as learning:
            assert not learning.artifacts("experiment-ready") and learning.published() is None
            assert len(learning.artifacts("experiment-batch")) == 1


def test_full_128_output_provenance_is_paged_without_truncation(tmp_path: Path) -> None:
    from uuid import uuid4

    from insrc.learning.production import _output_bundle

    with LearningStore(tmp_path / "learning", uuid4()) as store:
        plan = store.put(make_artifact("skill-production-plan", {}))
        outputs = [store.put(make_artifact("generation", {"number": n})) for n in range(128)]
        tail = _output_bundle(store, outputs, plan.artifact_id)
        pages = store.artifacts("global-skill-output-page")
        assert len(pages) == 2 and pages[-1] == tail
        assert [key for page in pages for key in artifact_body(page)["output_ids"]] == [
            item.artifact_id for item in outputs
        ]
        assert all(len(page.parents) <= 128 for page in pages)
        assert pages[0].artifact_id in pages[1].parents


def test_global_merge_input_limit_does_not_truncate_sops_or_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = config(tmp_path)
    train = prepared_shard(tmp_path, "train", tuple(f"sample-{n}" for n in range(9)))
    original = WorkflowFixtureGateway.generate
    calls = []
    long_sop = "# Workflow\nInspect.\n# Checks\nVerify.\n# Failure cases\n" + "word " * 6000

    async def generate(self: WorkflowFixtureGateway, operation: str, inputs_json: str) -> TextReply:
        if operation in {"extract", "merge"}:
            calls.append(operation)
        if operation == "extract":
            return TextReply(status="succeeded", text=long_sop)
        return await original(self, operation, inputs_json)

    monkeypatch.setattr(WorkflowFixtureGateway, "generate", generate)
    root = tmp_path / "store"
    result = asyncio.run(run_experiment(root, path, (train,)))
    assert result["status"] == "blocked", result
    assert calls == ["extract"] * 9  # Oversized merge is refused before its gateway call.
    with KnowledgeStore(root / "knowledge") as knowledge:
        with LearningStore(root / "learning", knowledge.store_id) as learning:
            assert learning.published() is None
            production = artifact_body(learning.artifacts("skill-production")[0])
            assert len(production["sample_outcomes"]) == 9 and production["status"] == "failed"


@pytest.mark.parametrize("failed_extract", [False, True])
def test_no_publish_retains_final_candidate_and_explicit_partial_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_extract: bool
) -> None:
    path = config(tmp_path)
    train = prepared_shard(tmp_path, "train", ("one", "two"))
    original = WorkflowFixtureGateway.generate
    extracts = 0

    async def generate(self: WorkflowFixtureGateway, operation: str, inputs_json: str) -> TextReply:
        nonlocal extracts
        if operation == "extract":
            extracts += 1
            if failed_extract and extracts == 1:
                return TextReply(status="failed", error_code="synthetic_known_failure")
        return await original(self, operation, inputs_json)

    monkeypatch.setattr(WorkflowFixtureGateway, "generate", generate)
    root = tmp_path / "store"
    result = asyncio.run(
        run_experiment(
            root,
            path,
            (train,),
            batch_size=1,
            publication_policy="no-publish",
            partial_policy="accept-partial",
        )
    )
    assert result["status"] == "ready" and result["accepted_partial"] is failed_extract
    with KnowledgeStore(root / "knowledge") as knowledge:
        with LearningStore(root / "learning", knowledge.store_id) as learning:
            assert learning.published() is None
            production = artifact_body(learning.artifacts("skill-production")[0])
            assert production["status"] == "candidate" and len(production["sample_outcomes"]) == 2
            assert production["partial"] is failed_extract
            completion = artifact_body(learning.artifact(result["global_skill_id"]))
            publication = learning.artifact(completion["publication_id"])
            assert publication.kind == "experiment-no-publication"
            assert artifact_body(publication)["reason"] == "manifest-no-publish"
    resumed = asyncio.run(
        run_experiment(
            root,
            path,
            (train,),
            batch_size=1,
            publication_policy="no-publish",
            partial_policy="accept-partial",
            resume=True,
        )
    )
    assert resumed["report_id"] == result["report_id"] and extracts == 2


def test_zero_eligible_batch_blocks_before_global_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = config(tmp_path)
    train = prepared_shard(tmp_path, "train", ("failed",))
    install_answers(monkeypatch, (None,))
    root = tmp_path / "store"
    result = asyncio.run(
        run_experiment(root, path, (train,), partial_policy="accept-terminal-partial/v1")
    )
    assert result["status"] == "blocked" and result["blocked_stage"] == "no-eligible-rollouts"
    with KnowledgeStore(root / "knowledge") as knowledge:
        with LearningStore(root / "learning", knowledge.store_id) as learning:
            assert not learning.artifacts("global-skill-sources")
            assert not learning.artifacts("skill-production")
            assert not learning.artifacts("experiment-ready")


def test_public_combined_profiles_train_resume_and_scored_evaluation(tmp_path: Path) -> None:
    path = Path(__file__).resolve().parents[1] / "configs/workflow.c5-v2.fixture.toml"
    train = prepared_shard(tmp_path, "train", ("one", "two"))
    evaluation = prepared_shard(tmp_path, "eval", ("test",), role="evaluation")
    root = tmp_path / "store"
    trained = asyncio.run(run_experiment(root, path, (train, evaluation)))
    assert trained["status"] == "ready", trained
    resumed = asyncio.run(run_experiment(root, path, (train, evaluation), resume=True))
    assert resumed["ready_id"] == trained["ready_id"]
    assert not any(resumed["calls_this_process"].values())
    judge = tmp_path / "judge.toml"
    judge.write_text('[primary]\nkind="exact"\n', encoding="utf-8")
    evaluated = asyncio.run(
        run_experiment(
            root,
            path,
            (train, evaluation),
            phase="evaluate-scored",
            resume=True,
            judge_config_path=judge,
        )
    )
    assert evaluated["status"] == "completed", evaluated
    cached = asyncio.run(
        run_experiment(
            root,
            path,
            (train, evaluation),
            phase="evaluate-scored",
            resume=True,
            judge_config_path=judge,
        )
    )
    assert cached["report_id"] == evaluated["report_id"]
    assert not any(cached["calls_this_process"].values())
