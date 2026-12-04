"""C5 v4 templates, full fixture lifecycle, C3 audit compliance and multi-batch Defect 1+2 closure."""

import asyncio
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4, uuid5

import httpx
import pytest
from scripts.audit_learning_acceptance import audit as audit_learning_acceptance

from insrc.domain.codec import ContractError, json_bytes, strict_json, to_data
from insrc.domain.hashing import sha256_bytes
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.evaluation.judge import ExactJudge
from insrc.experiments.cli import main as experiment_cli
from insrc.experiments.manifest import ExperimentSelection
from insrc.knowledge.contracts import (
    ExpectedTransition,
    ExperienceRevision,
    KnowledgeCommand,
    MutationKind,
    Producer,
    PublicationState,
    canonical,
)
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import artifact_body
from insrc.learning.experience import CRITIQUE_REFERENCE_PROFILE_V2
from insrc.learning.feedback_prompts import (
    DIRECT_FEEDBACK_PROFILE,
    DIRECT_FEEDBACK_PROFILE_V3,
    DIRECT_FEEDBACK_PROFILE_V4,
    DIRECT_FEEDBACK_PROMPT_VERSION_V4,
)
from insrc.learning.generation import OpenAITextGateway, TextExecutor
from insrc.learning.generation_correction import REWRITE_PROFILE_V2
from insrc.learning.maintenance import MaintenancePolicyV3, MaintenancePolicyV4, maintain
from insrc.learning.maintenance_prompts import (
    MAINTENANCE_POLICY_PROMPT_VERSION_V4,
    MAINTENANCE_PROFILE_V3,
    MAINTENANCE_PROFILE_V4,
    POLICY_MAINTENANCE_PROMPTS_V4,
    SEMANTIC_PUBLICATION_PROFILE,
)
from insrc.learning.multimodal import InputImageResolver, OpenAIReadingGateway
from insrc.learning.mutation import ConservativeSemanticGate, SemanticMaintenanceGate
from insrc.learning.reading import ReadingPolicyV3, ReadingPolicyV4, prepare_reading
from insrc.learning.reading_protocol import (
    READING_IMAGE_RECIPE_V3,
    READING_PROMPT_VERSION_V4,
    READING_PROMPTS_V4,
)
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.store import LearningStore
from insrc.workflow.config import load_workflow_config
from insrc.workflow.fixtures import QUESTION, FixtureActor, WorkflowFixtureGateway
from tests.test_learning_generation import completion
from tests.test_learning_generation import config as text_config
from tests.test_learning_multimodal import config as multimodal_config
from tests.test_reading_image_alignment import context_with_image

NOW = datetime(2026, 12, 3, tzinfo=UTC)


def _forbidden(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("Resume/audit phase must not invoke actor, gateway or judge")


def _write_prepare_source(
    root: Path,
    sample_ids: tuple[str, ...],
    *,
    split: str,
    purpose: str,
    answer: str | None = "42",
) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    source = root / "samples.json"
    source.write_bytes(
        json_bytes(
            [
                {"doc_id": sample_id, "problem": QUESTION, "solution": answer}
                for sample_id in sample_ids
            ]
        )
    )
    selection = ExperimentSelection(
        dataset="c5-v4-fixture-dataset",
        dataset_revision="c" * 40,
        source_url="https://example.test/c5-v4/samples.json",
        source_sha256=sha256_bytes(source.read_bytes()),
        license_notice="Synthetic fixture authored for C5 v4 verification.",
        split=split,
        purpose=purpose,
        selection_rule="Ordered synthetic fixture IDs.",
        sample_ids=sample_ids,
        image_hashes=(),
        rollouts=1,
    )
    selection_path = root / "selection.json"
    selection_path.write_bytes(json_bytes(to_data(selection)))
    return source, selection_path


class _MultiAxisEmbedding:
    identity = "fixture/c5-v4-multi-axis/v1"
    dimensions = 4

    def __init__(self, vectors: dict[str, tuple[float, float, float, float]]) -> None:
        self.vectors = vectors

    async def embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        return tuple(self.vectors[text] for text in texts)


def _seed_published(knowledge: KnowledgeStore, text: str, *, tag: str) -> ExperienceRevision:
    op = uuid5(knowledge.store_id, "seed/" + tag)
    rev = ExperienceRevision(
        experience_id=uuid5(op, "experience"),
        revision_id=uuid5(op, "revision"),
        parent_revision_ids=(),
        source_event_refs=(uuid5(op, "source"),),
        import_sources=(),
        producer=Producer(kind="c5-v4-test", version="1"),
        text=text,
        created_at=NOW,
    )
    created = knowledge.execute(
        KnowledgeCommand(
            operation_id=op,
            kind=MutationKind.CREATE,
            created_at=NOW,
            decision_ref="fixture",
            reason="Seed published item.",
            revisions=(rev,),
        )
    )
    knowledge.execute(
        KnowledgeCommand(
            operation_id=uuid5(op, "publish"),
            kind=MutationKind.PUBLISH,
            expected=(
                ExpectedTransition(
                    revision_id=rev.revision_id, transition_id=created.transitions[0].transition_id
                ),
            ),
            created_at=NOW,
            decision_ref="fixture",
            reason="Publish seed item.",
        )
    )
    return rev


def _create_candidate(
    knowledge: KnowledgeStore,
    text: str,
    *,
    tag: str,
    parent: ExperienceRevision | None = None,
) -> ExperienceRevision:
    op = uuid5(knowledge.store_id, "cand/" + tag)
    rev = ExperienceRevision(
        experience_id=parent.experience_id if parent else uuid5(op, "experience"),
        revision_id=uuid5(op, "revision"),
        parent_revision_ids=(parent.revision_id,) if parent else (),
        source_event_refs=(*(parent.source_event_refs if parent else ()), uuid5(op, "source")),
        import_sources=parent.import_sources if parent else (),
        producer=Producer(kind="c5-v4-test", version="1"),
        text=text,
        created_at=NOW,
    )
    knowledge.execute(
        KnowledgeCommand(
            operation_id=op,
            kind=MutationKind.CREATE,
            created_at=NOW,
            decision_ref="fixture",
            reason="Create candidate item.",
            revisions=(rev,),
        )
    )
    return rev


def test_c5_v4_templates_and_legacy_v2_v3_templates_load_cleanly(tmp_path: Path) -> None:
    configs = Path(__file__).resolve().parents[1] / "configs"

    # 1. C5 v4 fixture template.
    v4_fixture = load_workflow_config(configs / "workflow.c5-v4.fixture.toml")
    assert v4_fixture.profile == "fixture"
    assert v4_fixture.structured_json is False
    assert v4_fixture.feedback_profile == DIRECT_FEEDBACK_PROFILE_V4
    assert v4_fixture.maintenance_prompt_profile == MAINTENANCE_PROFILE_V4
    assert v4_fixture.critique_reference_profile == CRITIQUE_REFERENCE_PROFILE_V2
    assert v4_fixture.rewrite_contract_profile == REWRITE_PROFILE_V2
    assert v4_fixture.experiment_usage_audit_profile == "explicit-usage-reasons/v1"
    assert v4_fixture.experiment_skill_build_profile is None
    assert "experiment_skill_build_profile" not in v4_fixture.manifest()
    assert type(v4_fixture.reading) is ReadingPolicyV4
    assert v4_fixture.reading.min_similarity == 0.0
    assert type(v4_fixture.maintenance) is MaintenancePolicyV4
    assert isinstance(v4_fixture.gate, SemanticMaintenanceGate)

    # 2. C5 v4 OpenAI example template loads offline with no credentials or network.
    example_dir = tmp_path / "v4-example"
    example_dir.mkdir()
    for src_name, dst_name in (
        ("workflow.c5-v4.example.toml", "workflow.toml"),
        ("adapter.example.toml", "actor.toml"),
        ("training-judge.example.toml", "training-judge.toml"),
    ):
        (example_dir / dst_name).write_bytes((configs / src_name).read_bytes())
    v4_example = load_workflow_config(example_dir / "workflow.toml")
    assert v4_example.profile == "openai"
    assert v4_example.structured_json is True
    assert v4_example.feedback_profile == DIRECT_FEEDBACK_PROFILE_V4
    assert v4_example.maintenance_prompt_profile == MAINTENANCE_PROFILE_V4
    assert v4_example.critique_reference_profile == CRITIQUE_REFERENCE_PROFILE_V2
    assert v4_example.rewrite_contract_profile == REWRITE_PROFILE_V2
    assert v4_example.experiment_skill_build_profile is None
    assert type(v4_example.reading) is ReadingPolicyV4
    assert v4_example.reading.min_similarity == 0.35
    assert type(v4_example.maintenance) is MaintenancePolicyV4
    assert isinstance(v4_example.gate, SemanticMaintenanceGate)
    assert v4_example.training_judge is not None

    # 3. C5 v2 and v3 templates continue loading with frozen identities distinct from v4.
    v3_fixture = load_workflow_config(configs / "workflow.c5-v3.fixture.toml")
    v2_fixture = load_workflow_config(configs / "workflow.c5-v2.fixture.toml")
    assert type(v3_fixture.reading) is ReadingPolicyV3
    assert v3_fixture.feedback_profile == DIRECT_FEEDBACK_PROFILE_V3
    assert v3_fixture.maintenance_prompt_profile == MAINTENANCE_PROFILE_V3
    assert type(v2_fixture.maintenance) is MaintenancePolicyV3
    assert isinstance(v2_fixture.gate, ConservativeSemanticGate)
    assert v2_fixture.feedback_profile == DIRECT_FEEDBACK_PROFILE
    assert v2_fixture.maintenance_prompt_profile == SEMANTIC_PUBLICATION_PROFILE

    v3_dir = tmp_path / "v3-example"
    v3_dir.mkdir()
    for src_name, dst_name in (
        ("workflow.c5-v3.example.toml", "workflow.toml"),
        ("adapter.example.toml", "actor.toml"),
        ("training-judge.example.toml", "training-judge.toml"),
    ):
        (v3_dir / dst_name).write_bytes((configs / src_name).read_bytes())
    v3_example = load_workflow_config(v3_dir / "workflow.toml")

    v2_dir = tmp_path / "v2-example"
    v2_dir.mkdir()
    for src_name, dst_name in (
        ("workflow.c5-v2.example.toml", "workflow.toml"),
        ("adapter.example.toml", "actor.toml"),
        ("training-judge.example.toml", "training-judge.toml"),
    ):
        (v2_dir / dst_name).write_bytes((configs / src_name).read_bytes())
    v2_example = load_workflow_config(v2_dir / "workflow.toml")

    assert v4_fixture.manifest() != v3_fixture.manifest()
    assert v4_fixture.manifest() != v2_fixture.manifest()
    assert v3_fixture.manifest() != v2_fixture.manifest()
    assert v4_example.manifest() != v3_example.manifest()
    assert v4_example.manifest() != v2_example.manifest()

    # 4. Illegal pairings fail closed even via TOML.
    raw_v4 = (configs / "workflow.c5-v4.fixture.toml").read_text(encoding="utf-8")
    bad_gate = tmp_path / "bad-gate.toml"
    bad_gate.write_text(
        raw_v4.replace('mode = "semantic-maintenance/v1"', 'mode = "semantic-gate/v1"'),
        encoding="utf-8",
    )
    with pytest.raises(ContractError):
        load_workflow_config(bad_gate)

    bad_retry = tmp_path / "bad-retry.toml"
    bad_retry.write_text(
        raw_v4.replace(
            "[learning_retry]\nmax_attempts = 3\nmax_format_retries = 1\n",
            "",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError):
        load_workflow_config(bad_retry)


def test_c5_v4_fixture_full_lifecycle_resume_zero_calls_and_c3_audit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "workflow.c5-v4.fixture.toml"

    def run_cli(argv: list[str]) -> dict[str, Any]:
        code = experiment_cli(argv)
        out = capsys.readouterr().out
        assert code == 0, out
        loaded: dict[str, Any] = json.loads(out)
        return loaded

    train_src, train_sel = _write_prepare_source(
        tmp_path / "src-train", ("train-0",), split="train", purpose="training", answer="42"
    )
    eval_src, eval_sel = _write_prepare_source(
        tmp_path / "src-eval", ("eval-0",), split="test", purpose="evaluation", answer="42"
    )
    prep_train = run_cli(
        [
            "prepare",
            "--source",
            str(train_src),
            "--image-root",
            str(tmp_path),
            "--selection",
            str(train_sel),
            "--output",
            str(tmp_path / "prepared-train"),
        ]
    )
    prep_eval = run_cli(
        [
            "prepare",
            "--source",
            str(eval_src),
            "--image-root",
            str(tmp_path),
            "--selection",
            str(eval_sel),
            "--output",
            str(tmp_path / "prepared-eval"),
        ]
    )

    store_dir = tmp_path / "store"
    shared_args = [
        "--config",
        str(config_path),
        "--store",
        str(store_dir),
        "--prepared",
        str(prep_train["prepared_paths"][0]),
        "--prepared",
        str(prep_eval["prepared_paths"][0]),
    ]

    trained = run_cli(["train", *shared_args])
    assert trained["status"] == "ready"
    assert trained["usage"]["usage_version"] == "experiment-observed-usage/v3"

    with (
        KnowledgeStore(store_dir / "knowledge") as knowledge,
        LearningStore(store_dir / "learning", knowledge.store_id) as learning,
    ):
        manifests = learning.artifacts("experiment-manifest")
        assert len(manifests) == 1
        manifest_cfg = json.loads(artifact_body(manifests[0])["workflow_config_json"])
        assert manifest_cfg["feedback_profile"] == DIRECT_FEEDBACK_PROFILE_V4
        assert manifest_cfg["maintenance_prompt_profile"] == MAINTENANCE_PROFILE_V4
        assert manifest_cfg["critique_reference_profile"] == CRITIQUE_REFERENCE_PROFILE_V2
        assert manifest_cfg["rewrite_contract_profile"] == REWRITE_PROFILE_V2
        assert manifest_cfg["reading"]["schema_version"] == "insrc.reading-policy/v4"
        assert manifest_cfg["maintenance"]["schema_version"] == "insrc.maintenance-policy/v4"
        assert manifest_cfg["gate"]["type"] == "SemanticMaintenanceGate"
        assert "experiment_skill_build_profile" not in manifest_cfg

        reports = learning.artifacts("maintenance-report")
        assert len(reports) == 1
        m_report = artifact_body(reports[0])
        assert m_report["status"] == "completed"
        assert m_report["model_usage"]["physical_attempts"] == 0
        assert m_report["generation_ids"] == []
        assert m_report["counters"]["published"] == 1
        assert m_report["coverage"]["path_stops"]["refine"] == "below_min_entries"

        versions = {
            artifact_body(item)["operation"]: artifact_body(item)["prompt_version"]
            for item in learning.artifacts("generation-content")
        }
        assert versions["summary"] == DIRECT_FEEDBACK_PROMPT_VERSION_V4
        assert versions["critique"].startswith(DIRECT_FEEDBACK_PROMPT_VERSION_V4 + "+")
        assert versions["extract"].startswith(DIRECT_FEEDBACK_PROMPT_VERSION_V4 + "+")

    judge_path = tmp_path / "judge.toml"
    judge_path.write_text('[primary]\nkind="exact"\n', encoding="utf-8")
    monkeypatch.setattr(FixtureActor, "reply", _forbidden)
    monkeypatch.setattr(WorkflowFixtureGateway, "generate", _forbidden)
    monkeypatch.setattr(ExactJudge, "judge", _forbidden)

    trained_resume = run_cli(["train", *shared_args, "--resume"])
    assert trained_resume["report_id"] == trained["report_id"]
    assert trained_resume["external_calls"] == 0
    assert trained_resume["calls_this_process"] == {}

    monkeypatch.undo()
    scored = run_cli(
        [
            "evaluate-scored",
            *shared_args,
            "--resume",
            "--judge-config",
            str(judge_path),
        ]
    )
    assert scored["status"] == "completed"
    assert scored["metrics"]["correct"] == 1
    assert scored["usage"]["usage_version"] == "experiment-observed-usage/v3"

    monkeypatch.setattr(FixtureActor, "reply", _forbidden)
    monkeypatch.setattr(WorkflowFixtureGateway, "generate", _forbidden)
    monkeypatch.setattr(ExactJudge, "judge", _forbidden)

    scored_resume = run_cli(
        [
            "evaluate-scored",
            *shared_args,
            "--resume",
            "--judge-config",
            str(judge_path),
        ]
    )
    assert scored_resume["report_id"] == scored["report_id"]
    assert scored_resume["external_calls"] == 0
    assert not any(scored_resume["calls_this_process"].values())

    audited = run_cli(["audit-usage", *shared_args, "--resume"])
    assert audited["status"] == "completed"
    assert audited["audit_only"] is True
    assert audited["external_calls"] == 0
    assert audited["usage"]["usage_version"] == "experiment-observed-usage/v3"
    assert audited["usage"] == scored["usage"]

    c3_audit = audit_learning_acceptance(store_dir)
    assert c3_audit["semantic_quality_verified"] is False
    assert c3_audit["h1"]["feedback_count"] == 1
    assert len(c3_audit["maintenance"]) == 1
    assert c3_audit["maintenance"][0]["model_usage"]["physical_attempts"] == 0


def test_c5_v4_mock_transport_multi_batch_reproduction_closes_defects_1_and_2(
    tmp_path: Path,
) -> None:
    p_puzzle_text = "Visual puzzle grid check: trace closed loops carefully before counting tiles."
    p_gauge_text = "Analog gauge check: read major and minor tick marks cleanly before computing."
    c1_text = (
        "Visual puzzle grid check: trace closed loops along every border before counting tiles."
    )
    c2_text = "Visual puzzle grid check: verify loop closure twice before counting tiles."
    merged_puzzle_text = (
        "Visual puzzle grid check: trace closed loops along connected borders before counting."
    )
    c_hijack_text = (
        "Visual puzzle grid check: verify top-row symmetry and tile parity before counting."
    )
    c_count_text = (
        "When counting dark pillars in shadows, crop the region and verify illumination contrast."
    )

    puzzle_vec = (0.42, math.sqrt(1.0 - 0.42**2), 0.0, 0.0)
    gauge_vec = (0.20, 0.0, math.sqrt(1.0 - 0.20**2), 0.0)
    count_vec = (0.0, 0.0, 0.0, 1.0)

    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        # Part 1 (Reading / Defect 2a): min_similarity=0.35 filters 0.20 before rewrite, and v4 rewrite returns {}.
        p_puzzle = _seed_published(knowledge, p_puzzle_text, tag="puzzle")
        p_gauge = _seed_published(knowledge, p_gauge_text, tag="gauge")
        context, _ = context_with_image(runtime)
        embedding = _MultiAxisEmbedding(
            {
                context.input.text: (1.0, 0.0, 0.0, 0.0),
                p_gauge_text: gauge_vec,
                p_puzzle_text: puzzle_vec,
                c1_text: puzzle_vec,
                c2_text: puzzle_vec,
                merged_puzzle_text: puzzle_vec,
                # Give c_hijack cosine 1.0 to p_puzzle to prove modify skips neighbor search completely.
                c_hijack_text: puzzle_vec,
                c_count_text: count_vec,
            }
        )
        rewrite_requests: list[dict[str, Any]] = []

        def rewrite_reply(request: httpx.Request) -> httpx.Response:
            wire = strict_json(request.content.decode())
            rewrite_requests.append(wire)
            payload = completion()
            payload["choices"][0]["message"]["content"] = "{}"
            return httpx.Response(200, json=payload)

        reading_gateway = OpenAIReadingGateway(
            multimodal_config(),
            InputImageResolver(context, runtime),
            image_recipe=READING_IMAGE_RECIPE_V3,
            prompt_version=READING_PROMPT_VERSION_V4,
            transport=httpx.MockTransport(rewrite_reply),
            attempt_telemetry=True,
        )
        reading_executor = TextExecutor(
            learning,
            reading_gateway,
            uuid4(),
            retry_policy=LearningRetryPolicy(
                max_format_retries=1, initial_delay_seconds=0, max_delay_seconds=0
            ),
        )
        reading_op = uuid4()
        reading_policy = ReadingPolicyV4(
            mode="raw", decompose=False, rewrite=True, min_similarity=0.35
        )
        reading = asyncio.run(
            prepare_reading(
                context,
                knowledge,
                learning,
                embedding,
                operation_id=reading_op,
                policy=reading_policy,
                executor=reading_executor,
                rewrite_contract_profile=REWRITE_PROFILE_V2,
            )
        )
        reading_body = artifact_body(reading)
        assert [row["revision_id"] for row in reading_body["retrieved"]] == [
            str(p_puzzle.revision_id)
        ]
        assert len(rewrite_requests) == 1
        assert READING_PROMPTS_V4["rewrite"] in rewrite_requests[0]["messages"][0]["content"]
        wire_payload = strict_json(rewrite_requests[0]["messages"][1]["content"][0]["text"])
        assert list(wire_payload["experiences"]) == [str(p_puzzle.revision_id)]
        assert wire_payload["generation_correction_context"]["profile"] == REWRITE_PROFILE_V2
        assert reading_body["selected"] == []
        assert reading_body["omitted"] == [
            {
                "kind": "experience",
                "identity": str(p_puzzle.revision_id),
                "reason": "rewrite_removed",
            }
        ]
        assert (
            asyncio.run(
                prepare_reading(
                    context,
                    knowledge,
                    learning,
                    embedding,
                    operation_id=reading_op,
                    policy=reading_policy,
                    executor=reading_executor,
                    rewrite_contract_profile=REWRITE_PROFILE_V2,
                )
            )
            == reading
        )
        assert len(rewrite_requests) == 1

        # Part 2 (Batch 1 Maintenance / Defect 1a+1b+1c):
        # C1 valid modify(P_puzzle), C2 competing stale modify(P_puzzle),
        # C_hijack off-domain modify(P_gauge), and C_count orthogonal add.
        c1 = _create_candidate(knowledge, c1_text, tag="c1", parent=p_puzzle)
        c2 = _create_candidate(knowledge, c2_text, tag="c2", parent=p_puzzle)
        c_hijack = _create_candidate(knowledge, c_hijack_text, tag="c-hijack", parent=p_gauge)
        c_count = _create_candidate(knowledge, c_count_text, tag="c-count")

        maint_requests: list[tuple[dict[str, Any], dict[str, Any]]] = []

        def maint_reply(request: httpx.Request) -> httpx.Response:
            body = strict_json(request.content.decode())
            inputs = strict_json(body["messages"][1]["content"])
            maint_requests.append((body, inputs))
            assert inputs["group_kind"] == "modify_parent"
            if inputs["candidate_id"] == str(c1.revision_id):
                reply_json = canonical(
                    {
                        "action": "merge",
                        "parent_ids": [str(c1.revision_id), str(p_puzzle.revision_id)],
                        "text": merged_puzzle_text,
                        "reason": "In-domain refinement consolidating loop border check.",
                    }
                )
            elif inputs["candidate_id"] == str(c_hijack.revision_id):
                reply_json = canonical(
                    {
                        "action": "reject",
                        "parent_ids": [str(c_hijack.revision_id)],
                        "reason": "Cross-domain hijack onto analog gauge parent; preserve parent.",
                    }
                )
            else:
                raise AssertionError(f"Unexpected LLM call for {inputs['candidate_id']}")
            payload = completion()
            payload["choices"][0]["message"]["content"] = reply_json
            return httpx.Response(200, json=payload)

        gate = SemanticMaintenanceGate()
        maint_gateway = OpenAITextGateway(
            text_config(),
            maintenance_prompt_profile=MAINTENANCE_PROFILE_V4,
            maintenance_gate=gate,
            transport=httpx.MockTransport(maint_reply),
        )
        maint_executor = TextExecutor(learning, maint_gateway, uuid4())
        maint_op = uuid4()
        maint_policy = MaintenancePolicyV4(refine=False)
        report_art = asyncio.run(
            maintain(
                knowledge,
                learning,
                maint_op,
                executor=maint_executor,
                embedding=embedding,
                candidate_ids=(
                    c1.revision_id,
                    c2.revision_id,
                    c_hijack.revision_id,
                    c_count.revision_id,
                ),
                created_at=NOW,
                policy=maint_policy,
                gate=gate,
                prompt_profile=MAINTENANCE_PROFILE_V4,
            )
        )
        report = artifact_body(report_art)
        assert report["status"] == "completed"
        assert report["coverage"]["unprocessed_candidate_ids"] == []
        assert report["model_usage"]["physical_attempts"] == 2
        assert report["counters"] == {
            "merged": 1,
            "refined": 0,
            "retired": 0,
            "published": 1,
            "rejected": 2,
            "kept": 0,
            "deferred": 0,
            "stale": 0,
        }
        assert len(maint_requests) == 2
        # Verify v4 prompt system text & strict lineage-only item pairing.
        for body, inputs in maint_requests:
            assert (
                POLICY_MAINTENANCE_PROMPTS_V4["maintenance_incremental"]
                in (body["messages"][0]["content"])
            )
            assert [item["revision_id"] for item in inputs["items"]] in (
                [str(c1.revision_id), str(p_puzzle.revision_id)],
                [str(c_hijack.revision_id), str(p_gauge.revision_id)],
            )
        assert all(
            artifact_body(item)["prompt_version"] == MAINTENANCE_POLICY_PROMPT_VERSION_V4
            for item in learning.artifacts("generation-content")
            if artifact_body(item)["operation"] == "maintenance_incremental"
        )
        # Verify final live library states: P_puzzle' (same experience_id as p_puzzle), p_gauge intact, c_count published.
        published_by_id = {rev.revision_id: rev for rev in knowledge.published()}
        assert p_gauge.revision_id in published_by_id
        assert c_count.revision_id in published_by_id
        new_puzzle = [
            rev
            for rev in published_by_id.values()
            if rev.revision_id not in {p_gauge.revision_id, c_count.revision_id}
        ]
        assert len(new_puzzle) == 1
        assert new_puzzle[0].experience_id == p_puzzle.experience_id
        assert new_puzzle[0].parent_revision_ids == (c1.revision_id,)
        assert new_puzzle[0].text == merged_puzzle_text
        assert knowledge.current(p_puzzle.revision_id).state == PublicationState.SUPERSEDED
        assert knowledge.current(c1.revision_id).state == PublicationState.SUPERSEDED
        assert knowledge.current(c2.revision_id).state == PublicationState.REJECTED
        assert knowledge.current(c_hijack.revision_id).state == PublicationState.REJECTED
        assert knowledge.current(p_gauge.revision_id).state == PublicationState.PUBLISHED
        assert knowledge.current(c_count.revision_id).state == PublicationState.PUBLISHED
        # Verify C2 deterministic direct_reject recorded with zero LLM call.
        c2_unit = next(
            artifact_body(u)
            for u in learning.artifacts("maintenance-unit")
            if artifact_body(u)["candidate_id"] == str(c2.revision_id)
        )
        assert c2_unit["generation_id"] is None
        assert c2_unit["proposal"]["reason"] == "modify_parent_already_superseded"

        # Zero-call reopen.
        reopen = asyncio.run(
            maintain(
                knowledge,
                learning,
                maint_op,
                executor=maint_executor,
                embedding=embedding,
                candidate_ids=(
                    c1.revision_id,
                    c2.revision_id,
                    c_hijack.revision_id,
                    c_count.revision_id,
                ),
                created_at=NOW,
                policy=maint_policy,
                gate=gate,
                prompt_profile=MAINTENANCE_PROFILE_V4,
            )
        )
        assert reopen == report_art
        assert len(maint_requests) == 2
