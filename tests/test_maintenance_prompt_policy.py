"""Versioned prompts share the actual mutation gate and preserve legacy replay."""

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest

from insrc.domain.codec import ContractError, strict_json, to_data
from insrc.durable.storage_support import StoreError, StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.knowledge.contracts import PublicationState, canonical, digest, revision_digest
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import artifact_body
from insrc.learning.feedback_prompts import (
    FEEDBACK_PROFILE,
    FEEDBACK_PROMPT_ADDITIONS,
    FEEDBACK_PROMPT_VERSION,
)
from insrc.learning.generation import (
    MAINTENANCE_PROMPTS,
    PROMPT_VERSION,
    PROMPTS,
    OpenAITextGateway,
    TextExecutor,
    operation_prompt,
    operation_version,
    profile_prompt_text,
    profile_prompt_version,
)
from insrc.learning.maintenance import MaintenancePolicy, MaintenancePolicyV4, maintain
from insrc.learning.maintenance_prompts import (
    MAINTENANCE_POLICY_PROMPT_VERSION,
    MAINTENANCE_POLICY_PROMPT_VERSION_V3,
    MAINTENANCE_POLICY_PROMPT_VERSION_V4,
    MAINTENANCE_PROFILE,
    MAINTENANCE_PROFILE_V3,
    MAINTENANCE_PROFILE_V4,
    POLICY_MAINTENANCE_PROMPTS,
    POLICY_MAINTENANCE_PROMPTS_V3,
    POLICY_MAINTENANCE_PROMPTS_V4,
    SEMANTIC_PUBLICATION_PROFILE,
    SEMANTIC_PUBLICATION_PROMPT_VERSION,
    maintenance_binding,
)
from insrc.learning.multimodal import OpenAIMultimodalGateway, RuntimeImageResolver
from insrc.learning.mutation import (
    ConservativeSemanticGate,
    RetirementAuthorization,
    SemanticMaintenanceGate,
    TextGatePolicy,
    TextRegressionCase,
)
from insrc.learning.output_prompts import OUTPUT_PROMPT_ADDITIONS, OUTPUT_PROMPT_VERSION
from insrc.learning.output_protocol import OUTPUT_PROFILE
from insrc.learning.production import valid_sop
from insrc.learning.store import LearningStore
from insrc.workflow.config import load_workflow_config
from tests.test_learning_generation import completion, config
from tests.test_learning_multimodal import png, register
from tests.test_semantic_maintenance import NOW, REWRITE, Embedding, seed


def gateway_for(gate: TextGatePolicy, **kwargs: Any) -> OpenAITextGateway:
    return OpenAITextGateway(
        config(),
        maintenance_prompt_profile=MAINTENANCE_PROFILE,
        maintenance_gate=gate,
        **kwargs,
    )


def test_default_identity_and_all_prompt_bytes_stay_unchanged() -> None:
    gateway = OpenAITextGateway(config())
    assert gateway.identity == "openai-text/v1/" + digest(
        {
            "config": to_data(config()),
            "timeout": 30,
            "prompts": PROMPTS,
            "version": PROMPT_VERSION,
            "step_output_tokens": {},
        }
    )
    assert gateway.legacy_identity is not None
    assert gateway.maintenance_binding() is None
    for operation in (*PROMPTS, "summary", "critique", *MAINTENANCE_PROMPTS):
        assert gateway.prompt_text(operation) == operation_prompt(operation)
        assert gateway.prompt_version(operation) == operation_version(operation)
        assert profile_prompt_text(operation) == operation_prompt(operation)
        assert profile_prompt_version(operation) == operation_version(operation)


@pytest.mark.parametrize("operation", tuple(MAINTENANCE_PROMPTS))
def test_prompt_distinguishes_literal_regression_and_semantic_gate(operation: str) -> None:
    literal = gateway_for(TextGatePolicy())
    regression = gateway_for(TextGatePolicy(preserve_source_lines=False))
    semantic = gateway_for(SemanticMaintenanceGate())
    assert len({literal.identity, regression.identity, semantic.identity}) == 3
    for gateway in (literal, regression, semantic):
        assert gateway.legacy_identity is None
        assert gateway.prompt_version(operation) == MAINTENANCE_POLICY_PROMPT_VERSION
        text = gateway.prompt_text(operation)
        assert "required_fragments" in text and "forbidden_fragments" in text
        assert "not verified semantic correctness" in text
        assert "does not itself authorize retirement" in text
    assert "do not paraphrase or add lines" in literal.prompt_text(operation)
    assert "Each selected source requires" in regression.prompt_text(operation)
    assert "may paraphrase" in semantic.prompt_text(operation)
    assert "do not paraphrase or add lines" not in semantic.prompt_text(operation)


def test_profile_requires_gate_and_rejects_unknown_profiles() -> None:
    for kwargs in (
        {"maintenance_prompt_profile": MAINTENANCE_PROFILE},
        {"maintenance_gate": TextGatePolicy()},
        {"maintenance_prompt_profile": "wrong", "maintenance_gate": TextGatePolicy()},
        {"knowledge_output_profile": "wrong"},
    ):
        with pytest.raises(ContractError):
            OpenAITextGateway(config(), **kwargs)


def test_policy_wire_cannot_omit_change_or_mutate_bound_gate() -> None:
    gateway = gateway_for(SemanticMaintenanceGate(required_fragments=("abstain",)))
    binding = gateway.maintenance_binding()
    assert binding is not None
    gateway.build_body("maintenance_refine", canonical({"maintenance_policy": binding}))
    binding["gate"] = to_data(TextGatePolicy())
    assert gateway.maintenance_binding() != binding
    for inputs in ({}, {"maintenance_policy": binding}):
        with pytest.raises(ContractError, match="wire policy"):
            gateway.build_body("maintenance_refine", canonical(inputs))


def test_output_prompts_compose_with_training_feedback_without_changing_other_steps() -> None:
    old = OpenAITextGateway(config(), feedback_profile=FEEDBACK_PROFILE)
    gateway = OpenAITextGateway(
        config(), feedback_profile=FEEDBACK_PROFILE, knowledge_output_profile=OUTPUT_PROFILE
    )
    assert gateway.identity != old.identity and gateway.legacy_identity is None
    for operation in OUTPUT_PROMPT_ADDITIONS:
        assert gateway.prompt_text(operation) == (
            operation_prompt(operation)
            + FEEDBACK_PROMPT_ADDITIONS.get(operation, "")
            + OUTPUT_PROMPT_ADDITIONS[operation]
        )
        assert (
            gateway.prompt_version(operation)
            == (
                FEEDBACK_PROMPT_VERSION
                if operation in FEEDBACK_PROMPT_ADDITIONS
                else operation_version(operation)
            )
            + "+"
            + OUTPUT_PROMPT_VERSION
        )
    for operation in ("summary", "decompose", "adapt", *MAINTENANCE_PROMPTS):
        assert gateway.prompt_text(operation) == old.prompt_text(operation)
        assert gateway.prompt_version(operation) == old.prompt_version(operation)
    assert '"operation":"add"' in gateway.prompt_text("critique")
    assert "# Workflow, # Checks, # Failure cases" in gateway.prompt_text("extract")
    assert "which may include code examples" in gateway.prompt_text("extract")
    assert valid_sop(
        "# Workflow\n```python\ninspect_image()\n```\n"
        "# Checks\nCheck visible evidence.\n# Failure cases\nAbstain if unreadable.",
        output_profile=OUTPUT_PROFILE,
    )


def test_multimodal_forwards_output_and_maintenance_profiles(tmp_path: Path) -> None:
    with RuntimeStore(tmp_path, StoreLimits.fake()) as runtime:
        refs = register(runtime, (png(),))
        gate = SemanticMaintenanceGate()
        gateway = OpenAIMultimodalGateway(
            config(),
            RuntimeImageResolver({refs[0].run_id: runtime}),
            knowledge_output_profile=OUTPUT_PROFILE,
            maintenance_prompt_profile=MAINTENANCE_PROFILE,
            maintenance_gate=gate,
        )
        body = gateway.build_body("critique", canonical({"image_refs": [to_data(refs[0])]}))
        assert '"operation":"add"' in body["messages"][0]["content"]  # type: ignore[index]
        with pytest.raises(ContractError, match="wire policy"):
            gateway.build_body("maintenance_refine", "{}")
        gateway.build_body(
            "maintenance_refine", canonical({"maintenance_policy": gateway.maintenance_binding()})
        )


@pytest.mark.parametrize("semantic", (False, True))
def test_actual_maintenance_wire_policy_evidence_gate_and_replay(
    tmp_path: Path, semantic: bool
) -> None:
    requests: list[dict[str, Any]] = []

    def reply(request: httpx.Request) -> httpx.Response:
        body = strict_json(request.content.decode())
        requests.append(body)
        inputs = strict_json(body["messages"][1]["content"])
        response = completion()
        response["choices"][0]["message"]["content"] = canonical(
            {
                "action": "merge",
                "parent_ids": [item["revision_id"] for item in inputs["items"]],
                "text": REWRITE,
                "reason": "Combine compatible visual inspection steps.",
            }
        )
        return httpx.Response(200, json=response)

    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        old, incoming = seed(knowledge)
        gate_cls = SemanticMaintenanceGate if semantic else TextGatePolicy
        gate = gate_cls(
            required_fragments=("abstain",),
            regression_cases=(
                TextRegressionCase(
                    case_id="visible-evidence",
                    source_revision_id=old.revision_id,
                    source_sha256=revision_digest(old),
                    conditions=("blurry",),
                    actions=("zoom",),
                    exceptions=("unreadable",),
                    forbidden_fragments=("always guess",),
                ),
            ),
            retire_authorizations=(
                RetirementAuthorization(
                    revision_id=old.revision_id,
                    revision_sha256=revision_digest(old),
                    evidence_ref="fixture:explicit-review",
                    basis="Retirement only if this source is selected explicitly.",
                ),
            ),
        )
        gateway = gateway_for(gate, transport=httpx.MockTransport(reply))
        executor = TextExecutor(learning, gateway, uuid4())
        operation_id = uuid4()

        async def execute() -> object:
            return await maintain(
                knowledge,
                learning,
                operation_id,
                executor=executor,
                embedding=Embedding(),
                candidate_ids=(incoming.revision_id,),
                created_at=NOW,
                policy=MaintenancePolicy(reduce=False, refine=False),
                gate=gate,
                prompt_profile=MAINTENANCE_PROFILE,
            )

        report = asyncio.run(execute())
        assert asyncio.run(execute()) == report
        assert len(requests) == 1
        policy = maintenance_binding(MAINTENANCE_PROFILE, gate)
        assert strict_json(requests[0]["messages"][1]["content"])["maintenance_policy"] == policy
        job = artifact_body(learning.artifacts("maintenance-input")[0])
        assert job["maintenance_prompt_policy"] == policy
        assert job["gate"] == policy["gate"]  # type: ignore[index]
        assert job["prompt_version"] == MAINTENANCE_POLICY_PROMPT_VERSION
        assert job["prompt_sha256"] == digest(
            {name: gateway.prompt_text(name) for name in MAINTENANCE_PROMPTS}
        )
        content = artifact_body(learning.artifacts("generation-content")[0])
        assert content["prompt_version"] == MAINTENANCE_POLICY_PROMPT_VERSION
        assert content["prompt_sha256"] == digest(gateway.prompt_text("maintenance_incremental"))
        assert requests[0]["messages"][0]["content"].startswith(
            gateway.prompt_text("maintenance_incremental")
        )
        if semantic:
            assert knowledge.published()[0].text == REWRITE
            assert (
                artifact_body(learning.artifacts("maintenance-report")[0])[
                    "semantic_quality_verified"
                ]
                is False
            )
        else:
            assert knowledge.published() == (old,)
            assert (
                artifact_body(learning.artifacts("maintenance-unit")[0])["reason"]
                == "source_lines_changed"
            )
        changed_gate = replace(gate, required_fragments=("different",))
        changed_executor = TextExecutor(learning, gateway_for(changed_gate), executor.scope_id)
        with pytest.raises(StoreError, match="binding_conflict"):
            asyncio.run(
                maintain(
                    knowledge,
                    learning,
                    operation_id,
                    executor=changed_executor,
                    embedding=Embedding(),
                    candidate_ids=(incoming.revision_id,),
                    created_at=NOW,
                    policy=MaintenancePolicy(reduce=False, refine=False),
                    gate=changed_gate,
                    prompt_profile=MAINTENANCE_PROFILE,
                )
            )
        assert len(requests) == 1


@pytest.mark.parametrize("mismatch", ("gate", "missing-profile", "legacy-gateway", "override"))
def test_library_api_rejects_profile_mismatch_before_generation(
    tmp_path: Path, mismatch: str
) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        _, incoming = seed(knowledge)
        gate = SemanticMaintenanceGate()
        gateway = gateway_for(gate)
        executor = TextExecutor(
            learning,
            OpenAITextGateway(config()) if mismatch == "legacy-gateway" else gateway,
            uuid4(),
            gateways={"maintenance_reduce": OpenAITextGateway(config())}
            if mismatch == "override"
            else None,
        )
        with pytest.raises(ContractError, match="policy binding mismatch"):
            asyncio.run(
                maintain(
                    knowledge,
                    learning,
                    uuid4(),
                    executor=executor,
                    embedding=Embedding(),
                    candidate_ids=(incoming.revision_id,),
                    created_at=NOW,
                    gate=replace(gate, required_fragments=("different",))
                    if mismatch == "gate"
                    else gate,
                    prompt_profile=None if mismatch == "missing-profile" else MAINTENANCE_PROFILE,
                )
            )
        assert not learning.artifacts("generation-request")
        assert not learning.artifacts("maintenance-input")


def test_legacy_v2_and_semantic_gate_prompts_and_identities_stay_unchanged() -> None:
    semantic = OpenAITextGateway(
        config(),
        maintenance_prompt_profile=MAINTENANCE_PROFILE,
        maintenance_gate=SemanticMaintenanceGate(),
    )
    conservative = OpenAITextGateway(
        config(),
        maintenance_prompt_profile=SEMANTIC_PUBLICATION_PROFILE,
        maintenance_gate=ConservativeSemanticGate(),
    )
    assert semantic.prompt_version("maintenance_incremental") == MAINTENANCE_POLICY_PROMPT_VERSION
    assert (
        conservative.prompt_version("maintenance_incremental")
        == SEMANTIC_PUBLICATION_PROMPT_VERSION
    )
    for operation in MAINTENANCE_PROMPTS:
        assert semantic.prompt_text(operation).startswith(POLICY_MAINTENANCE_PROMPTS[operation])
        assert "not turn a hypothesis into a fact" in semantic.prompt_text(operation)
        assert "original complete source block" in conservative.prompt_text(operation)


@pytest.mark.parametrize("operation", tuple(MAINTENANCE_PROMPTS))
def test_v3_prompt_identities_redlines_and_conservative_rejection(
    tmp_path: Path, operation: str
) -> None:
    v2 = OpenAITextGateway(
        config(),
        maintenance_prompt_profile=MAINTENANCE_PROFILE,
        maintenance_gate=SemanticMaintenanceGate(),
    )
    v3 = OpenAITextGateway(
        config(),
        maintenance_prompt_profile=MAINTENANCE_PROFILE_V3,
        maintenance_gate=SemanticMaintenanceGate(),
    )
    conservative = OpenAITextGateway(
        config(),
        maintenance_prompt_profile=SEMANTIC_PUBLICATION_PROFILE,
        maintenance_gate=ConservativeSemanticGate(),
    )
    assert len({v2.identity, v3.identity, conservative.identity}) == 3
    assert v3.legacy_identity is None
    assert v3.prompt_version(operation) == MAINTENANCE_POLICY_PROMPT_VERSION_V3
    text = v3.prompt_text(operation)
    assert text.startswith(POLICY_MAINTENANCE_PROMPTS_V3[operation])
    assert "remediation and verification steps" in text
    assert 'denominator into "image or ROI"' in text
    assert "task boundaries explicit" in text
    assert "trigger-condition-first guidance" in text
    assert "without requiring exact source-line equality" in text
    assert "complete-source-block-preservation" not in text
    if operation == "maintenance_refine":
        assert "clear redundancy, substantial overlap or a concrete clarity improvement" in text
        assert "Never collapse unrelated task experiences" in text

    binding = v3.maintenance_binding()
    assert binding == maintenance_binding(MAINTENANCE_PROFILE_V3, SemanticMaintenanceGate())
    v3.build_body(operation, canonical({"maintenance_policy": binding}))
    with pytest.raises(ContractError, match="wire policy"):
        v3.build_body(operation, "{}")

    with pytest.raises(ContractError, match="Conservative semantic gate"):
        OpenAITextGateway(
            config(),
            maintenance_prompt_profile=MAINTENANCE_PROFILE_V3,
            maintenance_gate=ConservativeSemanticGate(),
        )

    cfg_path = tmp_path / "workflow.toml"
    cfg_path.write_text(
        '[workflow]\nprofile="fixture"\nmaintenance_prompt_profile="policy-aware/v3"\n'
        '[gate]\nmode="semantic-maintenance/v1"\n',
        encoding="utf-8",
    )
    loaded = load_workflow_config(cfg_path)
    assert loaded.maintenance_prompt_profile == MAINTENANCE_PROFILE_V3
    assert isinstance(loaded.gate, SemanticMaintenanceGate)

    cfg_path.write_text(
        '[workflow]\nprofile="fixture"\nmaintenance_prompt_profile="policy-aware/v3"\n'
        '[gate]\nmode="semantic-gate/v1"\n',
        encoding="utf-8",
    )
    with pytest.raises(ContractError):
        load_workflow_config(cfg_path)


def test_v3_end_to_end_semantic_compression_and_unauthorized_retire_block(
    tmp_path: Path,
) -> None:
    compressed = (
        "When the target spans multiple panels, scan the full image width and verify "
        "both axis endpoints before answering."
    )
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        old, candidate = seed(
            knowledge,
            (
                "When the target spans multiple panels, always inspect the full image width "
                "instead of cropping strictly to the legend region, and confirm scale ticks.",
                "If a measurement spans multiple panels across the chart, verify both axis "
                "endpoints across the full image width before giving the final numeric answer.",
            ),
        )
        assert len(compressed) < len(old.text) and len(compressed) < len(candidate.text)
        gate = SemanticMaintenanceGate()
        requests: list[dict[str, Any]] = []

        def reply(request: httpx.Request) -> httpx.Response:
            body = strict_json(request.content.decode())
            requests.append(body)
            inputs = strict_json(body["messages"][1]["content"])
            resp = completion()
            resp["choices"][0]["message"]["content"] = canonical(
                {
                    "action": "merge",
                    "parent_ids": [item["revision_id"] for item in inputs["items"]],
                    "text": compressed,
                    "reason": "Compress overlapping full-image-width panel checks.",
                }
            )
            return httpx.Response(200, json=resp)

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
                    candidate_ids=(candidate.revision_id,),
                    created_at=NOW,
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
        assert len(published) == 1 and published[0].text == compressed
        assert knowledge.current(old.revision_id).state == PublicationState.SUPERSEDED
        assert knowledge.current(candidate.revision_id).state == PublicationState.SUPERSEDED
        assert set(published[0].parent_revision_ids) == {old.revision_id, candidate.revision_id}

        # Unauthorized retire under policy-aware/v3 + SemanticMaintenanceGate stays blocked.
        published_extra, _ = seed(
            knowledge,
            ("Rare calibration check: verify dual-axis units.", "Unused helper candidate."),
        )
        assert knowledge.current(published_extra.revision_id).state == PublicationState.PUBLISHED
        retire_requests: list[dict[str, Any]] = []

        def retire_reply(request: httpx.Request) -> httpx.Response:
            body = strict_json(request.content.decode())
            retire_requests.append(body)
            inputs = strict_json(body["messages"][1]["content"])
            resp = completion()
            resp["choices"][0]["message"]["content"] = canonical(
                {
                    "action": "retire",
                    "parent_ids": [inputs["items"][0]["revision_id"]],
                    "reason": "Try deleting without authorization.",
                }
            )
            return httpx.Response(200, json=resp)

        retire_gateway = OpenAITextGateway(
            config(),
            maintenance_prompt_profile=MAINTENANCE_PROFILE_V3,
            maintenance_gate=gate,
            transport=httpx.MockTransport(retire_reply),
        )
        retire_report = artifact_body(
            asyncio.run(
                maintain(
                    knowledge,
                    learning,
                    uuid4(),
                    executor=TextExecutor(learning, retire_gateway, uuid4()),
                    embedding=Embedding(),
                    created_at=NOW,
                    policy=MaintenancePolicyV4(
                        incremental=False,
                        refine=False,
                        target_count=1,
                    ),
                    gate=gate,
                    prompt_profile=MAINTENANCE_PROFILE_V3,
                )
            )
        )
        assert len(retire_requests) == 1
        assert retire_report["counters"]["retired"] == 0
        assert not retire_report["target_reached"]
        assert len(knowledge.published()) == 2


@pytest.mark.parametrize("operation", tuple(MAINTENANCE_PROMPTS))
def test_v4_prompt_identities_modify_parent_rules_and_conservative_rejection(
    tmp_path: Path, operation: str
) -> None:
    v2 = OpenAITextGateway(
        config(),
        maintenance_prompt_profile=MAINTENANCE_PROFILE,
        maintenance_gate=SemanticMaintenanceGate(),
    )
    v3 = OpenAITextGateway(
        config(),
        maintenance_prompt_profile=MAINTENANCE_PROFILE_V3,
        maintenance_gate=SemanticMaintenanceGate(),
    )
    v4 = OpenAITextGateway(
        config(),
        maintenance_prompt_profile=MAINTENANCE_PROFILE_V4,
        maintenance_gate=SemanticMaintenanceGate(),
    )
    conservative = OpenAITextGateway(
        config(),
        maintenance_prompt_profile=SEMANTIC_PUBLICATION_PROFILE,
        maintenance_gate=ConservativeSemanticGate(),
    )
    assert len({v2.identity, v3.identity, v4.identity, conservative.identity}) == 4
    assert v4.legacy_identity is None
    assert v4.prompt_version(operation) == MAINTENANCE_POLICY_PROMPT_VERSION_V4
    text = v4.prompt_text(operation)
    assert text.startswith(POLICY_MAINTENANCE_PROMPTS_V4[operation])
    assert "remediation and verification steps" in text
    assert "without requiring exact source-line equality" in text
    if operation == "maintenance_incremental":
        assert "modify_parent" in text
        assert "unrelated task domain" in text
        assert v4.prompt_text(operation) != v3.prompt_text(operation)
    else:
        assert text == v3.prompt_text(operation)

    binding = v4.maintenance_binding()
    assert binding == maintenance_binding(MAINTENANCE_PROFILE_V4, SemanticMaintenanceGate())
    v4.build_body(operation, canonical({"maintenance_policy": binding}))
    with pytest.raises(ContractError, match="Conservative semantic gate"):
        OpenAITextGateway(
            config(),
            maintenance_prompt_profile=MAINTENANCE_PROFILE_V4,
            maintenance_gate=ConservativeSemanticGate(),
        )

    cfg_path = tmp_path / "workflow.toml"
    cfg_path.write_text(
        '[workflow]\nprofile="fixture"\nmaintenance_prompt_profile="policy-aware/v4"\n'
        '[gate]\nmode="semantic-maintenance/v1"\n',
        encoding="utf-8",
    )
    loaded = load_workflow_config(cfg_path)
    assert loaded.maintenance_prompt_profile == MAINTENANCE_PROFILE_V4
    assert isinstance(loaded.gate, SemanticMaintenanceGate)

    cfg_path.write_text(
        '[workflow]\nprofile="fixture"\nmaintenance_prompt_profile="policy-aware/v4"\n'
        '[gate]\nmode="semantic-gate/v1"\n',
        encoding="utf-8",
    )
    with pytest.raises(ContractError):
        load_workflow_config(cfg_path)


def test_v4_end_to_end_modify_parent_synthesis_and_hijack_reject(tmp_path: Path) -> None:
    from tests.test_maintenance_modify_lifecycle import _create_modify_candidate

    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        puzzle_p, _ = seed(
            knowledge,
            ("When visual puzzle options mismatch, verify model against source image.", "Unused"),
        )
        gauge_p, _ = seed(
            knowledge,
            ("When reading an analog pressure gauge, count subdivisions carefully.", "Unused"),
        )
        valid_modify = _create_modify_candidate(
            knowledge,
            puzzle_p,
            "Re-verify model against source image; if verified, trust conclusion.",
            tag="valid-modify",
            created_at=NOW,
        )
        hijack_modify = _create_modify_candidate(
            knowledge,
            gauge_p,
            "When counting dark pillars in shadows, brighten image carefully.",
            tag="hijack-modify",
            created_at=NOW,
        )
        gate = SemanticMaintenanceGate()
        requests: list[dict[str, Any]] = []

        def reply(request: httpx.Request) -> httpx.Response:
            body = strict_json(request.content.decode())
            requests.append(body)
            inputs = strict_json(body["messages"][1]["content"])
            assert inputs["group_kind"] == "modify_parent"
            cand = inputs["candidate_id"]
            if cand == str(valid_modify.revision_id):
                proposal = {
                    "action": "merge",
                    "parent_ids": [cand, str(puzzle_p.revision_id)],
                    "text": "When visual puzzle options mismatch, verify digital model against source image and trust verified conclusion.",
                    "reason": "Preserve parent verification and incorporate candidate rule.",
                }
            else:
                proposal = {
                    "action": "reject",
                    "parent_ids": [cand],
                    "reason": "Hijack replaces analog gauge domain with dark pillar counting.",
                }
            resp = completion()
            resp["choices"][0]["message"]["content"] = canonical(proposal)
            return httpx.Response(200, json=resp)

        gateway = OpenAITextGateway(
            config(),
            maintenance_prompt_profile=MAINTENANCE_PROFILE_V4,
            maintenance_gate=gate,
            transport=httpx.MockTransport(reply),
        )
        report = artifact_body(
            asyncio.run(
                maintain(
                    knowledge,
                    learning,
                    uuid4(),
                    executor=TextExecutor(learning, gateway, uuid4()),
                    embedding=Embedding(),
                    candidate_ids=(valid_modify.revision_id, hijack_modify.revision_id),
                    created_at=NOW,
                    policy=MaintenancePolicyV4(refine=False),
                    gate=gate,
                    prompt_profile=MAINTENANCE_PROFILE_V4,
                )
            )
        )
        assert report["status"] == "completed"
        assert report["counters"]["merged"] == 1
        assert report["counters"]["rejected"] == 1
        assert len(requests) == 2
        assert all("modify_parent" in req["messages"][0]["content"] for req in requests)
        assert {
            artifact_body(item)["prompt_version"]
            for item in learning.artifacts("generation-content")
        } == {MAINTENANCE_POLICY_PROMPT_VERSION_V4}
        published = knowledge.published()
        assert len(published) == 2
        assert {x.experience_id for x in published} == {
            puzzle_p.experience_id,
            gauge_p.experience_id,
        }
        assert gauge_p in published
        assert knowledge.current(hijack_modify.revision_id).state == PublicationState.REJECTED
