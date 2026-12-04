"""C5 v3 templates, full fixture lifecycle, C3 audit compliance and MockTransport compression."""

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from scripts.audit_learning_acceptance import audit as audit_learning_acceptance

from insrc.domain.codec import ContractError, json_bytes, strict_json, to_data
from insrc.evaluation.judge import ExactJudge
from insrc.experiments.cli import main as experiment_cli
from insrc.experiments.manifest import ExperimentSelection
from insrc.knowledge.contracts import PublicationState, canonical
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import artifact_body
from insrc.learning.feedback_prompts import (
    DIRECT_FEEDBACK_PROFILE,
    DIRECT_FEEDBACK_PROFILE_V3,
    DIRECT_FEEDBACK_PROMPT_VERSION_V3,
)
from insrc.learning.generation import OpenAITextGateway, TextExecutor
from insrc.learning.maintenance import (
    MaintenancePolicyV3,
    MaintenancePolicyV4,
    maintain,
)
from insrc.learning.maintenance_prompts import (
    MAINTENANCE_POLICY_PROMPT_VERSION_V3,
    MAINTENANCE_PROFILE_V3,
    SEMANTIC_PUBLICATION_PROFILE,
)
from insrc.learning.mutation import ConservativeSemanticGate, SemanticMaintenanceGate
from insrc.learning.reading import ReadingPolicyV3
from insrc.learning.store import LearningStore
from insrc.workflow.config import load_workflow_config
from insrc.workflow.fixtures import QUESTION, FixtureActor, WorkflowFixtureGateway
from tests.test_learning_generation import completion, config
from tests.test_semantic_maintenance import Embedding, seed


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
    from insrc.domain.hashing import sha256_bytes

    selection = ExperimentSelection(
        dataset="c5-v3-fixture-dataset",
        dataset_revision="b" * 40,
        source_url="https://example.test/c5-v3/samples.json",
        source_sha256=sha256_bytes(source.read_bytes()),
        license_notice="Synthetic fixture authored for C5 v3 verification.",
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


def test_c5_v3_templates_and_v2_templates_load_cleanly(tmp_path: Path) -> None:
    configs = Path(__file__).resolve().parents[1] / "configs"

    # 1. C5 v3 fixture template.
    v3_fixture = load_workflow_config(configs / "workflow.c5-v3.fixture.toml")
    assert v3_fixture.profile == "fixture"
    assert v3_fixture.feedback_profile == DIRECT_FEEDBACK_PROFILE_V3
    assert v3_fixture.maintenance_prompt_profile == MAINTENANCE_PROFILE_V3
    assert v3_fixture.experiment_skill_build_profile is None
    assert "experiment_skill_build_profile" not in v3_fixture.manifest()
    assert isinstance(v3_fixture.reading, ReadingPolicyV3)
    assert type(v3_fixture.maintenance) is MaintenancePolicyV4
    assert isinstance(v3_fixture.gate, SemanticMaintenanceGate)
    assert v3_fixture.maintenance.effective_incremental_min_similarity() == 0.70
    assert v3_fixture.maintenance.effective_reduce_min_similarity() == 0.60
    assert v3_fixture.maintenance.effective_refine_cross_group_min_similarity() == 0.60
    assert v3_fixture.maintenance.effective_incremental_publish_without_neighbors() is True
    assert v3_fixture.maintenance.effective_refine_min_entries() == 10

    # 2. C5 v3 OpenAI example template loads offline with no credentials or network.
    example_dir = tmp_path / "example"
    example_dir.mkdir()
    for src_name, dst_name in (
        ("workflow.c5-v3.example.toml", "workflow.toml"),
        ("adapter.example.toml", "actor.toml"),
        ("training-judge.example.toml", "training-judge.toml"),
    ):
        (example_dir / dst_name).write_bytes((configs / src_name).read_bytes())
    v3_example = load_workflow_config(example_dir / "workflow.toml")
    assert v3_example.profile == "openai"
    assert v3_example.structured_json is True
    assert v3_example.feedback_profile == DIRECT_FEEDBACK_PROFILE_V3
    assert v3_example.maintenance_prompt_profile == MAINTENANCE_PROFILE_V3
    assert v3_example.experiment_skill_build_profile is None
    assert type(v3_example.maintenance) is MaintenancePolicyV4
    assert isinstance(v3_example.gate, SemanticMaintenanceGate)
    assert isinstance(v3_example.reading, ReadingPolicyV3)
    assert v3_example.training_judge is not None

    # 3. C5 v2 templates continue loading with their original frozen contracts.
    v2_fixture = load_workflow_config(configs / "workflow.c5-v2.fixture.toml")
    assert type(v2_fixture.maintenance) is MaintenancePolicyV3
    assert isinstance(v2_fixture.gate, ConservativeSemanticGate)
    assert v2_fixture.feedback_profile == DIRECT_FEEDBACK_PROFILE
    assert v2_fixture.maintenance_prompt_profile == SEMANTIC_PUBLICATION_PROFILE
    assert v2_fixture.experiment_skill_build_profile == "after-all-batches/v1"

    v2_dir = tmp_path / "v2-example"
    v2_dir.mkdir()
    for src_name, dst_name in (
        ("workflow.c5-v2.example.toml", "workflow.toml"),
        ("adapter.example.toml", "actor.toml"),
        ("training-judge.example.toml", "training-judge.toml"),
    ):
        (v2_dir / dst_name).write_bytes((configs / src_name).read_bytes())
    v2_example = load_workflow_config(v2_dir / "workflow.toml")
    assert type(v2_example.maintenance) is MaintenancePolicyV3
    assert isinstance(v2_example.gate, ConservativeSemanticGate)
    assert v3_fixture.manifest() != v2_fixture.manifest()
    assert v3_example.manifest() != v2_example.manifest()

    # Reject pairing policy-aware/v3 with semantic-gate/v1 even in TOML.
    bad = tmp_path / "bad.toml"
    bad.write_text(
        (configs / "workflow.c5-v3.fixture.toml")
        .read_text(encoding="utf-8")
        .replace('mode = "semantic-maintenance/v1"', 'mode = "semantic-gate/v1"'),
        encoding="utf-8",
    )
    with pytest.raises(ContractError):
        load_workflow_config(bad)


def test_c5_v3_fixture_full_lifecycle_resume_zero_calls_and_c3_audit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "workflow.c5-v3.fixture.toml"

    def run_cli(argv: list[str]) -> dict[str, Any]:
        code = experiment_cli(argv)
        out = capsys.readouterr().out
        assert code == 0, out
        loaded: dict[str, Any] = json.loads(out)
        return loaded

    # 1. prepare (train + eval shards)
    train_src, train_sel = _write_prepare_source(
        tmp_path / "src-train", ("train-0",), split="train", purpose="training", answer="42"
    )
    eval_src, eval_sel = _write_prepare_source(
        tmp_path / "src-eval", ("eval-0",), split="test", purpose="evaluation", answer="42"
    )
    train_prep_dir = tmp_path / "prepared-train"
    eval_prep_dir = tmp_path / "prepared-eval"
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
            str(train_prep_dir),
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
            str(eval_prep_dir),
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

    # 2. train
    trained = run_cli(["train", *shared_args])
    assert trained["status"] == "ready"
    assert trained["usage"]["usage_version"] == "experiment-observed-usage/v3"

    # Verify V4 no-neighbor zero-LLM direct publish + below_min_entries refine skip + C3 manifest.
    with (
        KnowledgeStore(store_dir / "knowledge") as knowledge,
        LearningStore(store_dir / "learning", knowledge.store_id) as learning,
    ):
        manifests = learning.artifacts("experiment-manifest")
        assert len(manifests) == 1
        manifest_cfg = json.loads(artifact_body(manifests[0])["workflow_config_json"])
        assert manifest_cfg["feedback_profile"] == DIRECT_FEEDBACK_PROFILE_V3
        assert manifest_cfg["maintenance_prompt_profile"] == MAINTENANCE_PROFILE_V3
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
        assert versions["summary"] == DIRECT_FEEDBACK_PROMPT_VERSION_V3
        assert versions["critique"].startswith(DIRECT_FEEDBACK_PROMPT_VERSION_V3 + "+")
        assert versions["extract"].startswith(DIRECT_FEEDBACK_PROMPT_VERSION_V3 + "+")

    # 3. train --resume makes 0 new calls.
    judge_path = tmp_path / "judge.toml"
    judge_path.write_text('[primary]\nkind="exact"\n', encoding="utf-8")
    monkeypatch.setattr(FixtureActor, "reply", _forbidden)
    monkeypatch.setattr(WorkflowFixtureGateway, "generate", _forbidden)
    monkeypatch.setattr(ExactJudge, "judge", _forbidden)

    trained_resume = run_cli(["train", *shared_args, "--resume"])
    assert trained_resume["report_id"] == trained["report_id"]
    assert trained_resume["external_calls"] == 0
    assert trained_resume["calls_this_process"] == {}

    # 4. evaluate-scored (restore actor/judge for real fixture scoring).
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

    # 5. evaluate-scored --resume & audit-usage make 0 new calls.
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

    # 6. C3 read-only learning acceptance audit succeeds across the closed v3 store.
    c3_audit = audit_learning_acceptance(store_dir)
    assert c3_audit["semantic_quality_verified"] is False
    assert c3_audit["h1"]["feedback_count"] == 1
    assert len(c3_audit["maintenance"]) == 1
    assert c3_audit["maintenance"][0]["model_usage"]["physical_attempts"] == 0


def test_c5_v3_mock_transport_semantic_compression_preserves_fidelity_and_lineage(
    tmp_path: Path,
) -> None:
    compressed = (
        "When measuring multi-panel bars, scan the full image width and verify scale "
        "endpoints before answering."
    )
    with (
        KnowledgeStore(tmp_path / "k") as knowledge,
        LearningStore(tmp_path / "l", knowledge.store_id) as learning,
    ):
        existing, incoming = seed(
            knowledge,
            (
                "When measuring bars across multiple chart panels, scan the full image width "
                "rather than cropping tightly, and verify both scale endpoints first.",
                "If bar labels span adjacent panels, read the full image width and double-check "
                "scale endpoints prior to computing the final count.",
            ),
        )
        assert len(compressed) < len(existing.text) and len(compressed) < len(incoming.text)
        requests: list[dict[str, Any]] = []

        def reply(request: httpx.Request) -> httpx.Response:
            body = strict_json(request.content.decode())
            requests.append(body)
            inputs = strict_json(body["messages"][1]["content"])
            payload = completion()
            payload["choices"][0]["message"]["content"] = canonical(
                {
                    "action": "merge",
                    "parent_ids": [item["revision_id"] for item in inputs["items"]],
                    "text": compressed,
                    "reason": "Consolidate compatible full image width panel measurement rules.",
                }
            )
            return httpx.Response(200, json=payload)

        gate = SemanticMaintenanceGate()
        gateway = OpenAITextGateway(
            config(),
            maintenance_prompt_profile=MAINTENANCE_PROFILE_V3,
            maintenance_gate=gate,
            transport=httpx.MockTransport(reply),
        )
        executor = TextExecutor(learning, gateway, uuid4())
        report = artifact_body(
            asyncio.run(
                maintain(
                    knowledge,
                    learning,
                    uuid4(),
                    executor=executor,
                    embedding=Embedding(),
                    candidate_ids=(incoming.revision_id,),
                    created_at=datetime(2026, 12, 3, tzinfo=UTC),
                    policy=MaintenancePolicyV4(refine=False),
                    gate=gate,
                    prompt_profile=MAINTENANCE_PROFILE_V3,
                )
            )
        )
        assert report["status"] == "completed"
        assert report["counters"]["merged"] == 1
        assert len(requests) == 1
        assert "remediation and verification steps" in requests[0]["messages"][0]["content"]
        assert (
            artifact_body(learning.artifacts("generation-content")[0])["prompt_version"]
            == MAINTENANCE_POLICY_PROMPT_VERSION_V3
        )
        published = knowledge.published()
        assert len(published) == 1
        assert published[0].text == compressed
        assert "full image width" in published[0].text
        assert "verify scale endpoints" in published[0].text
        assert knowledge.current(existing.revision_id).state == PublicationState.SUPERSEDED
        assert knowledge.current(incoming.revision_id).state == PublicationState.SUPERSEDED
        assert set(published[0].parent_revision_ids) == {
            existing.revision_id,
            incoming.revision_id,
        }
