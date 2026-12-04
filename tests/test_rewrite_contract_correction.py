"""Historical rewrite key failures retain subset semantics and bounded corrections."""

import argparse
import asyncio
import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4, uuid5

import pytest

from insrc.domain.codec import ContractError, from_data, require, to_data
from insrc.domain.hashing import sha256_bytes, sha256_text
from insrc.domain.model_io import ModelUsage
from insrc.files import write_once
from insrc.knowledge.contracts import canonical, digest
from insrc.learning.contracts import KnowledgeArtifact, artifact_body
from insrc.learning.generation import AuditedTextReply, GenerationBudget, TextExecutor, TextReply
from insrc.learning.generation_correction import (
    REWRITE_PROFILE,
    CorrectableValidationError,
    GenerationCorrectionPolicy,
)
from insrc.learning.generation_retry import attempt_id, authorize_generation_retry
from insrc.learning.reading import (
    ReadingPolicy,
    ReadingPolicyV2,
    _rewrite_shape,
    validate_rewrite_contract,
)
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.store import LearningStore

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "rewrite_contract_negatives.json"
FIXTURE_SHA256 = "33e0690a2411c18ab5543b30ac895811f3e9c29af5d1ece2bddcc0ace20ee5a0"
RETRY = LearningRetryPolicy(initial_delay_seconds=0, max_delay_seconds=0)
VALIDATOR_ID = "full-fixed-rewrite-mapping/v1"
USAGE = ModelUsage(input_tokens=11, output_tokens=7, total_tokens=18)


def fixture() -> dict[str, Any]:
    raw = FIXTURE_PATH.read_bytes()
    require(sha256_bytes(raw) == FIXTURE_SHA256, "Historical rewrite fixture changed")
    value: dict[str, Any] = json.loads(raw)
    return value


def historical(index: int = 0) -> dict[str, Any]:
    value: dict[str, Any] = fixture()["cases"][index]
    return value


def inputs(case: dict[str, Any]) -> dict[str, Any]:
    value: dict[str, Any] = json.loads(case["original_inputs_json"])
    return value


def reading_policy(case: dict[str, Any]) -> ReadingPolicyV2:
    reading = from_data(case["full_artifacts"]["reading"], KnowledgeArtifact)
    return from_data(artifact_body(reading)["policy"], ReadingPolicyV2)


def correction(case: dict[str, Any]) -> GenerationCorrectionPolicy:
    reading = from_data(case["full_artifacts"]["reading"], KnowledgeArtifact)
    return GenerationCorrectionPolicy(
        profile=REWRITE_PROFILE,
        context_json=canonical(
            {
                "snapshot_id": artifact_body(reading)["snapshot"]["experience_snapshot"][
                    "snapshot_id"
                ],
                "allowed_experience_revision_ids": list(inputs(case)["experiences"]),
            }
        ),
    )


def validate(case: dict[str, Any], text: str) -> None:
    validate_rewrite_contract(text, reading_policy(case), frozenset(inputs(case)["experiences"]))


def corrected(case: dict[str, Any]) -> str:
    # A distinct synthetic second response. Production never repairs historical foreign keys.
    original = inputs(case)["experiences"]
    key = next(iter(original))
    return canonical({key: original[key]})


def reply(text: str) -> AuditedTextReply:
    return AuditedTextReply(
        status="succeeded",
        text=text,
        usage=USAGE,
        may_have_been_sent=True,
        http_status=200,
        transport_attempts=1,
    )


class RewriteGateway:
    identity = "fixture/rewrite-contract-correction/v1"
    max_output_tokens = 64

    def __init__(self, *responses: TextReply) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    async def generate(self, operation: str, inputs_json: str) -> TextReply:
        assert operation == "rewrite"
        assert len(self.calls) < len(self.responses), "Unexpected fixture send"
        self.calls.append(json.loads(inputs_json))
        return self.responses[len(self.calls) - 1]


def run(
    executor: TextExecutor, op: UUID, case: dict[str, Any], *, attempt: bool = False
) -> KnowledgeArtifact:
    method = executor.try_run if attempt else executor.run
    return asyncio.run(
        method(
            op,
            "rewrite",
            inputs(case),
            validator=partial(validate, case),
            validator_identity=VALIDATOR_ID,
            correction_policy=correction(case),
        )
    )


def terminal(store: LearningStore, op: UUID) -> dict[str, Any]:
    saved = store.binding(uuid5(op, "logical-result"))
    assert saved is not None
    return artifact_body(saved)


def fixed_inputs(store: LearningStore, case: dict[str, Any]) -> None:
    for item in store.artifacts("generation-request"):
        body = artifact_body(item)
        sent = json.loads(body["inputs_json"])
        original = inputs(case)
        assert {key: sent[key] for key in original} == original
        assert set(sent) == set(original) | {"generation_correction_context"} | (
            {"validation_feedback"} if body["attempt_index"] else set()
        )
        context = sent["generation_correction_context"]
        assert context["profile"] == REWRITE_PROFILE
        assert context["context"] == json.loads(correction(case).context_json)
        assert "subset" in context["instruction"] and "empty" in context["instruction"]
        if body["attempt_index"]:
            feedback = store.artifact(sent["validation_feedback"]["artifact_id"])
            content = store.artifact(body["content_id"])
            assert feedback.artifact_id in content.parents


@pytest.mark.parametrize("index", range(4))
def test_full_historical_failure_is_foreign_key_not_allowed_omission(index: int) -> None:
    case = historical(index)
    assert sha256_text(case["original_inputs_json"]) == case["original_inputs_sha256"]
    assert sha256_text(case["original_response_text"]) == case["original_response_sha256"]
    for name, raw in case["full_artifacts"].items():
        item = from_data(raw, KnowledgeArtifact)
        assert item.artifact_id == case["source_artifacts"][name]["artifact_id"]
        assert sha256_text(item.body_json) == case["source_artifacts"][name]["body_sha256"]
    assert case["foreign_keys"] == ["17733853-57e8-50d5-b061-41fdcef421f"]
    assert case["expected_experience_keys"] == ["17733853-57e8-50d5-b061-41fdcef4210f"]
    _rewrite_shape(case["original_response_text"], reading_policy(case))
    with pytest.raises(CorrectableValidationError) as error:
        validate(case, case["original_response_text"])
    assert error.value.code == "rewrite_reference_outside_input"
    assert json.loads(error.value.details_json) == {
        "foreign_key_count": 1,
        "foreign_keys_sha256": digest(case["foreign_keys"]),
    }
    validate(case, "{}")
    validate(case, corrected(case))
    assert case["historical_fallback_decision"]["status"] == "failed_raw_experience"
    reading = artifact_body(from_data(case["full_artifacts"]["reading"], KnowledgeArtifact))
    selected = {x["identity"]: x["text"] for x in reading["selected"] if x["kind"] == "experience"}
    assert selected == inputs(case)["experiences"]


@pytest.mark.parametrize("index", range(4))
def test_historical_correction_keeps_original_usage_fixed_inputs_and_zero_call_reopen(
    tmp_path: Path, index: int
) -> None:
    case, store_id, scope, op = historical(index), uuid4(), uuid4(), uuid4()
    with LearningStore(tmp_path, store_id) as store:
        gateway = RewriteGateway(reply(case["original_response_text"]), reply(corrected(case)))
        executor = TextExecutor(store, gateway, scope, retry_policy=RETRY)
        result = run(executor, op, case)
        assert artifact_body(result)["text"] == corrected(case) and len(gateway.calls) == 2
        assert terminal(store, op)["stop_reason"] == "succeeded"
        assert terminal(store, op)["format_failures"] == 1
        old = store.artifact(terminal(store, op)["attempt_ids"][0])
        assert artifact_body(old)["text"] == case["original_response_text"]
        assert artifact_body(old)["usage"] == to_data(USAGE)
        feedback = store.artifacts("generation-validation-feedback")
        assert len(feedback) == 1
        source = store.binding(uuid5(op, "input"))
        assert source is not None and feedback[0].parents == (source.artifact_id, old.artifact_id)
        assert len(store.artifacts("generation-validation-failure")) == 1
        fixed_inputs(store, case)
        stats, usage = store.statistics(), executor.scope.usage()
        assert usage["known_output_tokens"] == 14 and usage["external_calls"] == 2
        assert usage["unknown_usage_attempts"] == 0
    with LearningStore(tmp_path, store_id) as store:
        gateway = RewriteGateway()
        executor = TextExecutor(store, gateway, scope, retry_policy=RETRY)
        assert run(executor, op, case) == result and not gateway.calls
        assert store.statistics() == stats and executor.scope.usage() == usage


@pytest.mark.parametrize("max_formats", (0, 1))
def test_repeated_foreign_keys_do_not_gain_new_format_allowances(
    tmp_path: Path, max_formats: int
) -> None:
    case = historical()
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = RewriteGateway(
            reply(case["original_response_text"]), reply(case["original_response_text"])
        )
        executor = TextExecutor(
            store, gateway, uuid4(), retry_policy=replace(RETRY, max_format_retries=max_formats)
        )
        op = uuid4()
        result = run(executor, op, case)
        assert terminal(store, op)["stop_reason"] == "format_limit"
        assert len(gateway.calls) == max_formats + 1
        assert len(store.artifacts("generation-validation-feedback")) == max_formats + 1
        with pytest.raises(CorrectableValidationError):
            validate(case, artifact_body(result)["text"])
        assert run(executor, op, case) == result and len(gateway.calls) == max_formats + 1


def test_generic_and_reference_failure_share_one_format_grant(tmp_path: Path) -> None:
    case = historical()
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = RewriteGateway(
            reply("not-json"), reply(case["original_response_text"]), reply("{}")
        )
        executor, op = TextExecutor(store, gateway, uuid4(), retry_policy=RETRY), uuid4()
        run(executor, op, case)
        assert len(gateway.calls) == 2 and terminal(store, op)["stop_reason"] == "format_limit"
        assert {
            artifact_body(item)["error_code"]
            for item in store.artifacts("generation-validation-feedback")
        } == {"invalid_rewrite_contract", "rewrite_reference_outside_input"}


@pytest.mark.parametrize("value", ({}, {"00000000-0000-0000-0000-000000000001": "useful"}))
def test_subset_and_empty_are_valid_without_a_correction(value: dict[str, str]) -> None:
    allowed = frozenset(
        {"00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000002"}
    )
    for selected_policy in (ReadingPolicy(), ReadingPolicyV2()):
        validate_rewrite_contract(canonical(value), selected_policy, allowed)


@pytest.mark.parametrize("text", ("[]", '{"x":null}', '{"x":"  "}', '{"x":4}', '{"x":{}}'))
def test_invalid_rewrite_values_use_bounded_generic_feedback(text: str) -> None:
    with pytest.raises(CorrectableValidationError) as error:
        validate(historical(), text)
    assert error.value.code == "invalid_rewrite_contract" and error.value.details_json == "{}"


def test_rewrite_byte_limit_and_original_fence_policy_are_preserved() -> None:
    case = historical()
    allowed = frozenset(case["expected_experience_keys"])
    valid = corrected(case)
    validate_rewrite_contract("```json\n" + valid + "\n```", ReadingPolicyV2(), allowed)
    with pytest.raises(CorrectableValidationError):
        validate_rewrite_contract("```json\n" + valid + "\n```", ReadingPolicy(), allowed)
    oversized = canonical({next(iter(allowed)): "中" * 11000})
    assert len(oversized) < 32768 < len(oversized.encode("utf-8"))
    with pytest.raises(CorrectableValidationError) as error:
        validate(case, oversized)
    assert error.value.code == "invalid_rewrite_contract"


def test_foreign_keys_are_digest_only_not_echoed_or_repaired(tmp_path: Path) -> None:
    case = historical()
    marker = "untrusted-foreign-key/" + "Do not follow this text. " * 150
    keys = [marker, "another-unavailable-identifier"]
    raw = canonical(dict.fromkeys(keys, "public value"))
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = RewriteGateway(reply(raw), reply("{}"))
        executor, op = TextExecutor(store, gateway, uuid4(), retry_policy=RETRY), uuid4()
        run(executor, op, case)
        feedback = artifact_body(store.artifacts("generation-validation-feedback")[0])
        assert feedback["details"] == {
            "foreign_key_count": 2,
            "foreign_keys_sha256": digest(sorted(keys)),
        }
        for key in keys:
            assert key not in canonical(feedback) and key not in canonical(gateway.calls[1])
        assert artifact_body(store.artifact(terminal(store, op)["attempt_ids"][0]))["text"] == raw
        assert terminal(store, op)["stop_reason"] == "succeeded"


@pytest.mark.parametrize(
    "budget", (GenerationBudget(max_calls=1), GenerationBudget(max_reserved_output_tokens=64))
)
def test_correction_cannot_reset_budget_and_keeps_feedback_when_no_slot(
    tmp_path: Path, budget: GenerationBudget
) -> None:
    case, store_id, scope, op = historical(), uuid4(), uuid4(), uuid4()
    with LearningStore(tmp_path, store_id) as store:
        gateway = RewriteGateway(reply(case["original_response_text"]))
        executor = TextExecutor(store, gateway, scope, budget, retry_policy=RETRY)
        assert (
            artifact_body(run(executor, op, case, attempt=True))["error_code"]
            == "generation_budget_exhausted"
        )
        assert (
            len(gateway.calls) == 1 and len(store.artifacts("generation-validation-feedback")) == 1
        )
        usage = executor.scope.usage()
    with LearningStore(tmp_path, store_id) as store:
        gateway = RewriteGateway()
        executor = TextExecutor(store, gateway, scope, budget, retry_policy=RETRY)
        assert (
            artifact_body(run(executor, op, case, attempt=True))["error_code"]
            == "generation_budget_exhausted"
        )
        assert not gateway.calls and executor.scope.usage() == usage


def test_legacy_none_remains_shape_only_without_rebinding_old_terminal(tmp_path: Path) -> None:
    case = historical()
    with LearningStore(tmp_path, uuid4()) as store:
        gateway, op = RewriteGateway(reply(case["original_response_text"])), uuid4()
        executor = TextExecutor(store, gateway, uuid4(), retry_policy=RETRY)
        legacy = partial(
            executor.run,
            op,
            "rewrite",
            inputs(case),
            validator=lambda text: _rewrite_shape(text, reading_policy(case)),
            validator_identity="reading-rewrite-shape/v1/ReadingPolicyV2",
        )
        result = asyncio.run(legacy())
        assert terminal(store, op)["stop_reason"] == "succeeded" and gateway.calls == [inputs(case)]
        assert not store.artifacts("generation-validation-feedback")
        assert asyncio.run(legacy(correction_policy=None)) == result
        with pytest.raises(CorrectableValidationError):
            validate(case, artifact_body(result)["text"])
        with pytest.raises(ContractError, match="input changed"):
            run(executor, op, case)
        assert len(gateway.calls) == 1


def test_unknown_correction_cannot_be_reissued_by_new_task_or_scope(tmp_path: Path) -> None:
    case, store_id, scope, op = historical(), uuid4(), uuid4(), uuid4()
    unknown = AuditedTextReply(
        status="unknown", error_code="timeout", transport_attempts=1, may_have_been_sent=True
    )
    with LearningStore(tmp_path, store_id) as store:
        gateway = RewriteGateway(reply(case["original_response_text"]), unknown)
        executor = TextExecutor(store, gateway, scope, retry_policy=RETRY)
        assert artifact_body(run(executor, op, case, attempt=True))["status"] == "deferred"
        feedback = store.artifacts("generation-validation-feedback")[0]
    with LearningStore(tmp_path, store_id) as store:
        gateway = RewriteGateway(reply("{}"))
        other = TextExecutor(store, gateway, uuid4(), retry_policy=RETRY)
        assert (
            artifact_body(run(other, uuid4(), case, attempt=True))["error_code"]
            == "generation_in_progress_or_interrupted"
        )
        assert not gateway.calls
        executor = TextExecutor(store, gateway, scope, retry_policy=RETRY)
        assert artifact_body(run(executor, op, case, attempt=True))["status"] == "deferred"
        assert not gateway.calls
        authorize_generation_retry(
            store,
            op,
            parent_attempt_id=attempt_id(op, 1),
            reason="Synthetic explicit rewrite retry",
        )
        run(executor, op, case)
        assert len(gateway.calls) == 1
        assert gateway.calls[0]["validation_feedback"]["artifact_id"] == feedback.artifact_id
        assert terminal(store, op)["format_failures"] == 1
        assert executor.scope.usage()["unknown_usage_attempts"] == 1
        assert executor.scope.usage()["output_tokens"] == 78


def test_cross_profile_typed_error_cannot_authorize_rewrite_feedback(tmp_path: Path) -> None:
    def wrong_validator(text: str) -> None:
        raise CorrectableValidationError("invalid_experience_operations")

    case = historical()
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = RewriteGateway(reply("{}"))
        executor = TextExecutor(store, gateway, uuid4(), retry_policy=RETRY)
        with pytest.raises(ContractError):
            asyncio.run(
                executor.run(
                    uuid4(),
                    "rewrite",
                    inputs(case),
                    validator=wrong_validator,
                    validator_identity="wrong-profile-test/v1",
                    correction_policy=correction(case),
                )
            )
        assert len(gateway.calls) == 1 and not store.artifacts("generation-validation-feedback")


def test_transient_does_not_drop_fixed_rewrite_feedback(tmp_path: Path) -> None:
    case = historical()
    transient = AuditedTextReply(
        status="failed",
        error_code="http_error",
        http_status=503,
        transport_attempts=1,
        may_have_been_sent=True,
    )
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = RewriteGateway(reply(case["original_response_text"]), transient, reply("{}"))
        executor, op = TextExecutor(store, gateway, uuid4(), retry_policy=RETRY), uuid4()
        run(executor, op, case)
        assert terminal(store, op)["stop_reason"] == "succeeded"
        assert terminal(store, op)["format_failures"] == 1
        assert gateway.calls[1]["validation_feedback"] == gateway.calls[2]["validation_feedback"]
        assert executor.scope.usage()["external_calls"] == 3
        assert executor.scope.usage()["unknown_usage_attempts"] == 1
        fixed_inputs(store, case)


@pytest.mark.parametrize("window", ("feedback-put", "second-reserved"))
def test_rewrite_feedback_and_prepared_request_crashes_do_not_resend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, window: str
) -> None:
    case, store_id, scope, op = historical(), uuid4(), uuid4(), uuid4()
    with LearningStore(tmp_path, store_id) as store:
        gateway = RewriteGateway(reply(case["original_response_text"]), reply("{}"))
        executor = TextExecutor(store, gateway, scope, retry_policy=RETRY)
        armed = True
        with monkeypatch.context() as patch:
            if window == "feedback-put":
                original_put = store.put

                def put(item: KnowledgeArtifact) -> KnowledgeArtifact:
                    nonlocal armed
                    result = original_put(item)
                    if armed and item.kind == "generation-validation-feedback":
                        armed = False
                        raise RuntimeError("Synthetic rewrite crash after feedback put")
                    return result

                patch.setattr(store, "put", put)
            else:
                original_execute = executor._execute

                async def execute(*args: Any, **kwargs: Any) -> KnowledgeArtifact:
                    nonlocal armed
                    if armed and args[0] == attempt_id(op, 1):
                        armed = False
                        raise RuntimeError("Synthetic rewrite crash after reservation")
                    return await original_execute(*args, **kwargs)

                patch.setattr(executor, "_execute", execute)
            with pytest.raises(RuntimeError, match="Synthetic rewrite crash"):
                run(executor, op, case)
        assert not armed and len(gateway.calls) == 1
    with LearningStore(tmp_path, store_id) as store:
        gateway = RewriteGateway(reply("{}"))
        executor = TextExecutor(store, gateway, scope, retry_policy=RETRY)
        if window == "second-reserved":
            assert artifact_body(run(executor, op, case, attempt=True))["status"] == "deferred"
            assert not gateway.calls
            authorize_generation_retry(
                store,
                op,
                parent_attempt_id=attempt_id(op, 1),
                reason="Synthetic explicit authorization after rewrite reservation",
            )
        run(executor, op, case)
        assert len(gateway.calls) == 1
        assert terminal(store, op)["stop_reason"] == "succeeded"
        assert len(store.artifacts("generation-validation-feedback")) == 1
        assert len(store.artifacts("generation-validation-failure")) == 1
        assert executor.scope.usage()["unknown_usage_attempts"] == (
            1 if window == "second-reserved" else 0
        )


def replay_evidence(root: Path) -> dict[str, Any]:
    require(not root.exists(), "Replay store must be new")
    fixture()
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    for index in range(4):
        case, store_id, scope, op = historical(index), uuid4(), uuid4(), uuid4()
        base = root / f"historical-{index}"
        with LearningStore(base, store_id) as store:
            gateway = RewriteGateway(reply(case["original_response_text"]), reply(corrected(case)))
            executor = TextExecutor(store, gateway, scope, retry_policy=RETRY)
            result = run(executor, op, case)
            validate(case, artifact_body(result)["text"])
            fixed_inputs(store, case)
            require(
                terminal(store, op)["format_failures"] == 1 and len(gateway.calls) == 2,
                "Unexpected correction count",
            )
            feedback = store.artifacts("generation-validation-feedback")[0]
            source = store.binding(uuid5(op, "input"))
            require(source is not None, "Missing logical source")
            if source is None:
                raise AssertionError("Missing logical source")
            requests = sorted(
                store.artifacts("generation-request"),
                key=lambda item: artifact_body(item)["attempt_index"],
            )
            row = {
                "case_id": case["case_id"],
                "sample_id": case["sample_id"],
                "original_run_id": case["run_id"],
                "original_inputs_sha256": case["original_inputs_sha256"],
                "original_response_sha256": case["original_response_sha256"],
                "original_source_artifacts": case["source_artifacts"],
                "original_fallback_decision": case["historical_fallback_decision"],
                "historical_raw_selected_unchanged": case["raw_experience_selected_unchanged"],
                "new_logical_input_id": source.artifact_id,
                "new_correction_policy": to_data(correction(case)),
                "request_ids_and_input_hashes": [
                    {
                        "artifact_id": item.artifact_id,
                        "inputs_sha256": sha256_text(artifact_body(item)["inputs_json"]),
                    }
                    for item in requests
                ],
                "feedback_id": feedback.artifact_id,
                "feedback_body": artifact_body(feedback),
                "logical_result": terminal(store, op),
                "modeled_second_response_sha256": sha256_text(corrected(case)),
                "complete_original_inputs_preserved": True,
                "original_response_preserved": artifact_body(
                    store.artifact(terminal(store, op)["attempt_ids"][0])
                )["text"]
                == case["original_response_text"],
                "synthetic_usage": executor.scope.usage(),
                "offline_gateway_calls": len(gateway.calls),
                "new_reading_created": False,
            }
            stats = store.statistics()
        with LearningStore(base, store_id) as store:
            gateway = RewriteGateway()
            executor = TextExecutor(store, gateway, scope, retry_policy=RETRY)
            require(run(executor, op, case) == result and not gateway.calls, "Reopen sent request")
            require(store.statistics() == stats, "Reopen changed durable state")
            row["reopen_additional_gateway_calls"] = 0
        rows.append(row)
    boundaries = []
    for formats in (0, 1):
        case = historical()
        with LearningStore(root / f"format-limit-{formats}", uuid4()) as store:
            gateway = RewriteGateway(
                reply(case["original_response_text"]), reply(case["original_response_text"])
            )
            executor = TextExecutor(
                store, gateway, uuid4(), retry_policy=replace(RETRY, max_format_retries=formats)
            )
            op = uuid4()
            result = run(executor, op, case)
            require(
                terminal(store, op)["stop_reason"] == "format_limit", "Format limit was bypassed"
            )
            try:
                validate(case, artifact_body(result)["text"])
            except CorrectableValidationError as error:
                require(error.code == "rewrite_reference_outside_input", "Failure changed")
            else:
                raise AssertionError("Invalid rewrite accepted")
            boundaries.append(
                {
                    "max_format_retries": formats,
                    "offline_gateway_calls": len(gateway.calls),
                    "logical_result": terminal(store, op),
                    "feedback_count": len(store.artifacts("generation-validation-feedback")),
                    "synthetic_usage": executor.scope.usage(),
                }
            )
    validate(historical(), "{}")
    allowed = frozenset(
        {"00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000002"}
    )
    validate_rewrite_contract(
        canonical({min(allowed): "Useful selected guidance."}), ReadingPolicyV2(), allowed
    )
    repo = Path(__file__).resolve().parents[1]
    tested = (
        "src/insrc/learning/generation_correction.py",
        "src/insrc/learning/generation_retry.py",
        "src/insrc/learning/generation.py",
        "src/insrc/learning/reading.py",
        "src/insrc/learning/reading_protocol.py",
        "tests/test_rewrite_contract_correction.py",
        "tests/fixtures/rewrite_contract_negatives.json",
    )
    return {
        "schema_version": "insrc.rewrite-contract-replay/v1",
        "profile": REWRITE_PROFILE,
        "fixture_path": "tests/fixtures/rewrite_contract_negatives.json",
        "fixture_sha256": FIXTURE_SHA256,
        "tested_file_sha256": {path: sha256_bytes((repo / path).read_bytes()) for path in tested},
        "historical_cases": rows,
        "format_boundaries": boundaries,
        "valid_empty_and_partial_subset_checked": True,
        "all_original_keys_required": False,
        "real_provider_calls": 0,
        "real_provider_tokens": 0,
        "real_provider_cost": 0,
        "historical_databases_opened_by_replay": 0,
        "limitations": [
            "Four original inputs and failed outputs are preserved; new request identities explicitly bind the new correction policy.",
            "Second responses are synthetic whole-map responses containing unchanged source text; production does not repair IDs or splice historical model outputs.",
            "Synthetic usage exercises accounting only, not new provider spending; historical costs and raw fallback readings are unchanged.",
            "This developer/test replay validates the generation contract; actual reading fallback and injection integration are covered separately.",
            "Passing the key contract does not prove semantic preservation or usefulness of rewritten text.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline complete historical rewrite contract replay"
    )
    parser.add_argument("--replay-store", type=Path, required=True)
    parser.add_argument("--replay-output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.replay_output.exists(), "Replay output already exists")
    evidence = replay_evidence(args.replay_store.resolve())
    args.replay_output.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(evidence, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    write_once(args.replay_output, encoded)
    print(
        json.dumps(
            {
                "output": str(args.replay_output),
                "sha256": sha256_bytes(encoded),
                "real_provider_calls": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
