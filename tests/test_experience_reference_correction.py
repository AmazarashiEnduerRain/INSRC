"""Full historical namespace failure, bounded corrections and durable fault recovery.

The optional CLI replays fixtures into fresh stores. It never opens historical
databases or instantiates a network gateway.
"""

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
from insrc.knowledge.contracts import KnowledgeSnapshot, canonical, digest
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.experience import (
    ExperienceReferenceError,
    normalize_operations,
    validate_experience_references,
)
from insrc.learning.generation import AuditedTextReply, GenerationBudget, TextExecutor, TextReply
from insrc.learning.generation_correction import (
    PROFILE,
    CorrectableValidationError,
    GenerationCorrectionPolicy,
)
from insrc.learning.generation_retry import attempt_id, authorize_generation_retry
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.store import LearningStore

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "experience_reference_negative.json"
FIXTURE_SHA256 = "1ef9db353857d7e1c4864dcbf28442401fe920893adaf4c2698fbc26138a595c"
RETRY = LearningRetryPolicy(initial_delay_seconds=0, max_delay_seconds=0)
VALIDATOR_ID = "full-fixed-experience-snapshot/v1"
USAGE = ModelUsage(input_tokens=11, output_tokens=7, total_tokens=18)


def historical() -> dict[str, Any]:
    data = FIXTURE_PATH.read_bytes()
    require(sha256_bytes(data) == FIXTURE_SHA256, "Historical reference fixture changed")
    value: dict[str, Any] = json.loads(data)
    return value


def snapshot() -> KnowledgeSnapshot:
    return from_data(historical()["original_snapshot"], KnowledgeSnapshot)


def inputs() -> dict[str, Any]:
    value: dict[str, Any] = json.loads(historical()["original_inputs_json"])
    return value


def policy() -> GenerationCorrectionPolicy:
    item = historical()
    return GenerationCorrectionPolicy(
        profile=PROFILE,
        context_json=canonical(
            {
                "snapshot_id": item["original_snapshot"]["snapshot_id"],
                "allowed_experience_revision_ids": [],
                "exposed_skill_revision_ids": [item["exposed_skill_revision"]["revision_id"]],
            }
        ),
    )


def validate(text: str) -> None:
    validate_experience_references(
        text, snapshot=snapshot(), output_profile=historical()["output_profile"]
    )


def corrected() -> str:
    # A separately modeled second response, never a post-hoc transformation by production code.
    add = json.loads(historical()["original_response_text"])["operations"][0]
    return canonical({"operations": [add]})


def reply(text: str) -> AuditedTextReply:
    return AuditedTextReply(
        status="succeeded",
        text=text,
        usage=USAGE,
        may_have_been_sent=True,
        http_status=200,
        transport_attempts=1,
    )


class SequenceGateway:
    identity = "fixture/experience-reference-correction/v1"
    max_output_tokens = 64

    def __init__(self, *responses: TextReply) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def generate(self, operation: str, inputs_json: str) -> TextReply:
        assert operation == "critique"
        assert len(self.calls) < len(self.responses), "Unexpected additional fixture send"
        self.calls.append(json.loads(inputs_json))
        return self.responses[len(self.calls) - 1]


def run(executor: TextExecutor, op: UUID, **kwargs: Any) -> KnowledgeArtifact:
    return asyncio.run(
        executor.run(
            op,
            "critique",
            inputs(),
            validator=validate,
            validator_identity=VALIDATOR_ID,
            correction_policy=policy(),
            **kwargs,
        )
    )


def try_run(executor: TextExecutor, op: UUID) -> KnowledgeArtifact:
    return asyncio.run(
        executor.try_run(
            op,
            "critique",
            inputs(),
            validator=validate,
            validator_identity=VALIDATOR_ID,
            correction_policy=policy(),
        )
    )


def terminal(store: LearningStore, op: UUID) -> dict[str, Any]:
    result = store.binding(uuid5(op, "logical-result"))
    assert result is not None
    return artifact_body(result)


def requests(store: LearningStore) -> list[KnowledgeArtifact]:
    return sorted(
        store.artifacts("generation-request"), key=lambda a: artifact_body(a)["attempt_index"]
    )


def assert_fixed_inputs(store: LearningStore, *, corrected_attempts: int) -> None:
    reqs = requests(store)
    assert len(reqs) == 1 + corrected_attempts
    original = inputs()
    for index, request in enumerate(reqs):
        data = json.loads(artifact_body(request)["inputs_json"])
        added = {"generation_correction_context"} | ({"validation_feedback"} if index else set())
        assert set(data) == set(original) | added
        assert {key: data[key] for key in original} == original
        assert data["generation_correction_context"]["context"] == json.loads(policy().context_json)
        assert data["experiences"] == []
        if index:
            feedback_id = data["validation_feedback"]["artifact_id"]
            content = store.artifact(artifact_body(request)["content_id"])
            assert feedback_id in content.parents


def test_full_historical_fixture_preserves_exact_failed_array_and_namespace() -> None:
    item = historical()
    assert sha256_text(item["original_inputs_json"]) == item["original_inputs_sha256"]
    assert sha256_text(item["original_response_text"]) == item["original_response_sha256"]
    for key in (
        "generation",
        "request",
        "content",
        "logical_result",
        "validation_failure",
        "sample_failure",
    ):
        artifact = from_data(item[key + "_artifact"], KnowledgeArtifact)
        assert sha256_text(artifact.body_json) == item["source_artifacts"][key]["body_sha256"]
        assert artifact.artifact_id == item["source_artifacts"][key]["artifact_id"]
    raw = item["original_response_text"]
    skill = item["exposed_skill_revision"]["revision_id"]
    assert snapshot().entries == () and item["confirmed_historical_candidate_ids"] == []
    with pytest.raises(ExperienceReferenceError, match="absent from fixed snapshot") as old:
        normalize_operations(raw, snapshot=snapshot(), output_profile=item["output_profile"])
    assert old.value.reference == UUID(skill)
    with pytest.raises(CorrectableValidationError) as new:
        validate(raw)
    assert new.value.code == "experience_reference_outside_snapshot"
    assert json.loads(new.value.details_json) == {"invalid_reference": skill}
    validate(corrected())
    validate('{"operations":[]}')


def test_new_reference_profile_does_not_expand_existing_critique_byte_limit() -> None:
    text = canonical({"operations": [{"operation": "add", "text": "x" * 1000}] * 33})
    assert 32768 < len(text.encode("utf-8")) < 256 * 1024
    # The lower-level normalizer supports larger imports; critique must keep its old cap.
    assert len(artifact_body(normalize_operations(text, snapshot=snapshot()))["operations"]) == 33
    with pytest.raises(CorrectableValidationError) as error:
        validate(text)
    assert error.value.code == "invalid_experience_operations"
    assert error.value.details_json == "{}"


def test_one_bounded_correction_retains_original_receipt_and_reopens_without_calls(
    tmp_path: Path,
) -> None:
    store_id, scope, op = snapshot().store_id, uuid4(), uuid4()
    with LearningStore(tmp_path, store_id) as store:
        gateway = SequenceGateway(reply(historical()["original_response_text"]), reply(corrected()))
        executor = TextExecutor(store, gateway, scope, retry_policy=RETRY)
        result = run(executor, op)
        assert artifact_body(result)["text"] == corrected()
        assert terminal(store, op)["stop_reason"] == "succeeded"
        assert terminal(store, op)["format_failures"] == 1
        assert len(gateway.calls) == 2
        assert_fixed_inputs(store, corrected_attempts=1)
        rejected = store.artifact(terminal(store, op)["attempt_ids"][0])
        assert artifact_body(rejected)["text"] == historical()["original_response_text"]
        assert artifact_body(rejected)["usage"] == to_data(USAGE)
        feedback = store.artifacts("generation-validation-feedback")
        assert len(feedback) == 1
        source = store.binding(uuid5(op, "input"))
        assert source is not None
        assert feedback[0].parents == (source.artifact_id, rejected.artifact_id)
        body = artifact_body(feedback[0])
        assert body["details"]["reference_namespace"] == "skill"
        assert body["allowed_experience_revision_ids"] == []
        assert body["context_sha256"] == digest(json.loads(policy().context_json))
        assert len(store.artifacts("generation-validation-failure")) == 1
        assert not store.artifacts("experience-operations")
        usage, stats = executor.scope.usage(), store.statistics()
        assert usage["external_calls"] == 2 and usage["known_input_tokens"] == 22
        assert usage["known_output_tokens"] == 14 and usage["unknown_usage_attempts"] == 0
    with LearningStore(tmp_path, store_id) as store:
        gateway = SequenceGateway()
        executor = TextExecutor(store, gateway, scope, retry_policy=RETRY)
        assert run(executor, op) == result
        assert not gateway.calls and executor.scope.usage() == usage
        assert store.statistics() == stats


@pytest.mark.parametrize("max_formats", (0, 1))
def test_invalid_array_exhausts_shared_allowance_without_partial_acceptance(
    tmp_path: Path, max_formats: int
) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        raw = historical()["original_response_text"]
        gateway = SequenceGateway(reply(raw), reply(raw))
        executor = TextExecutor(
            store, gateway, uuid4(), retry_policy=replace(RETRY, max_format_retries=max_formats)
        )
        op = uuid4()
        result = run(executor, op)
        assert (
            artifact_body(result)["status"] == "succeeded"
        )  # Provider receipt, not validation success.
        assert terminal(store, op)["stop_reason"] == "format_limit"
        assert terminal(store, op)["format_failures"] == max_formats + 1
        assert len(gateway.calls) == max_formats + 1
        assert len(store.artifacts("generation-validation-feedback")) == max_formats + 1
        assert not store.artifacts("experience-operations")
        with pytest.raises(ExperienceReferenceError):
            normalize_operations(artifact_body(result)["text"], snapshot=snapshot())
        assert run(executor, op) == result and len(gateway.calls) == max_formats + 1


def test_structure_then_namespace_error_share_one_format_retry(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = SequenceGateway(
            reply("not JSON"), reply(historical()["original_response_text"]), reply(corrected())
        )
        executor = TextExecutor(store, gateway, uuid4(), retry_policy=RETRY)
        op = uuid4()
        run(executor, op)
        assert len(gateway.calls) == 2 and terminal(store, op)["stop_reason"] == "format_limit"
        feedback = [
            artifact_body(item) for item in store.artifacts("generation-validation-feedback")
        ]
        assert {item["error_code"] for item in feedback} == {
            "invalid_experience_operations",
            "experience_reference_outside_snapshot",
        }
        generic = next(
            item for item in feedback if item["error_code"] == "invalid_experience_operations"
        )
        assert generic["details"] == {} and "not JSON" not in canonical(generic)


def test_external_input_mutation_during_send_cannot_change_correction_task(tmp_path: Path) -> None:
    original = inputs()
    frozen_digest = digest(original)

    class MutatingGateway(SequenceGateway):
        async def generate(self, operation: str, inputs_json: str) -> TextReply:
            response = await super().generate(operation, inputs_json)
            if len(self.calls) == 1:
                original["summary"] = "Changed by the caller while the first request was pending."
                original["rollout_feedback"].clear()
            return response

    with LearningStore(tmp_path, uuid4()) as store:
        gateway = MutatingGateway(reply(historical()["original_response_text"]), reply(corrected()))
        executor, op = TextExecutor(store, gateway, uuid4(), retry_policy=RETRY), uuid4()
        asyncio.run(
            executor.run(
                op,
                "critique",
                original,
                validator=validate,
                validator_identity=VALIDATOR_ID,
                correction_policy=policy(),
            )
        )
        source = store.binding(uuid5(op, "input"))
        assert source is not None and artifact_body(source)["inputs_sha256"] == frozen_digest
        assert digest(original) != frozen_digest
        assert_fixed_inputs(store, corrected_attempts=1)
        assert terminal(store, op)["stop_reason"] == "succeeded"


def test_feedback_survives_transient_attempt_with_cumulative_receipts(tmp_path: Path) -> None:
    transient = AuditedTextReply(
        status="failed",
        error_code="http_error",
        http_status=503,
        transport_attempts=1,
        may_have_been_sent=True,
    )
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = SequenceGateway(
            reply(historical()["original_response_text"]), transient, reply(corrected())
        )
        executor = TextExecutor(store, gateway, uuid4(), retry_policy=RETRY)
        op = uuid4()
        run(executor, op)
        assert terminal(store, op)["stop_reason"] == "succeeded"
        assert terminal(store, op)["format_failures"] == 1
        assert_fixed_inputs(store, corrected_attempts=2)
        assert gateway.calls[1]["validation_feedback"] == gateway.calls[2]["validation_feedback"]
        usage = executor.scope.usage()
        assert usage["physical_attempts"] == usage["external_calls"] == 3
        assert usage["unknown_usage_attempts"] == 1
        assert usage["output_tokens"] == 64 + 14
        assert len(store.artifacts("generation-validation-feedback")) == 1


def test_unknown_retains_feedback_and_requires_same_parent_explicit_decision(
    tmp_path: Path,
) -> None:
    store_id, scope, op = uuid4(), uuid4(), uuid4()
    unknown = AuditedTextReply(
        status="unknown", error_code="timeout", transport_attempts=1, may_have_been_sent=True
    )
    with LearningStore(tmp_path, store_id) as store:
        gateway = SequenceGateway(reply(historical()["original_response_text"]), unknown)
        executor = TextExecutor(store, gateway, scope, retry_policy=RETRY)
        assert artifact_body(try_run(executor, op))["status"] == "deferred"
        assert (
            artifact_body(try_run(executor, op))["status"] == "deferred" and len(gateway.calls) == 2
        )
        request_ids = [item.artifact_id for item in requests(store)]
        feedback = store.artifacts("generation-validation-feedback")[0]
    with LearningStore(tmp_path, store_id) as store:
        gateway = SequenceGateway(reply(corrected()))
        executor = TextExecutor(store, gateway, scope, retry_policy=RETRY)
        assert artifact_body(try_run(executor, op))["status"] == "deferred" and not gateway.calls
        with pytest.raises(ContractError, match="Stale retry parent"):
            authorize_generation_retry(
                store, op, parent_attempt_id=attempt_id(op, 0), reason="Wrong known parent"
            )
        authorize_generation_retry(
            store,
            op,
            parent_attempt_id=attempt_id(op, 1),
            reason="Synthetic explicit unknown retry",
        )
        run(executor, op)
        assert len(gateway.calls) == 1 and terminal(store, op)["stop_reason"] == "succeeded"
        assert terminal(store, op)["format_failures"] == 1
        assert [item.artifact_id for item in requests(store)][:2] == request_ids
        assert gateway.calls[0]["validation_feedback"]["artifact_id"] == feedback.artifact_id
        usage = executor.scope.usage()
        assert usage["physical_attempts"] == 3 and usage["unknown_usage_attempts"] == 1
        assert usage["known_output_tokens"] == 14 and usage["output_tokens"] == 78
        assert run(executor, op) == store.artifact(terminal(store, op)["selected_result_id"])
        assert len(gateway.calls) == 1


@pytest.mark.parametrize(
    "budget", (GenerationBudget(max_calls=1), GenerationBudget(max_reserved_output_tokens=64))
)
def test_correction_cannot_reset_cumulative_budget_on_reopen(
    tmp_path: Path, budget: GenerationBudget
) -> None:
    store_id, scope, op = uuid4(), uuid4(), uuid4()
    with LearningStore(tmp_path, store_id) as store:
        gateway = SequenceGateway(reply(historical()["original_response_text"]))
        executor = TextExecutor(store, gateway, scope, budget, retry_policy=RETRY)
        assert artifact_body(try_run(executor, op))["error_code"] == "generation_budget_exhausted"
        assert (
            len(gateway.calls) == 1 and len(store.artifacts("generation-validation-feedback")) == 1
        )
        usage = executor.scope.usage()
    with LearningStore(tmp_path, store_id) as store:
        gateway = SequenceGateway()
        executor = TextExecutor(store, gateway, scope, budget, retry_policy=RETRY)
        assert artifact_body(try_run(executor, op))["error_code"] == "generation_budget_exhausted"
        assert not gateway.calls and executor.scope.usage() == usage


@pytest.mark.parametrize("new_scope", (False, True))
@pytest.mark.parametrize("last_slot", (False, True))
def test_changing_logical_id_cannot_bypass_unknown_corrected_request(
    tmp_path: Path, new_scope: bool, last_slot: bool
) -> None:
    unknown = AuditedTextReply(
        status="unknown", error_code="timeout", transport_attempts=1, may_have_been_sent=True
    )
    retry = replace(RETRY, max_attempts=2 if last_slot else 3)
    with LearningStore(tmp_path, uuid4()) as store:
        original_gateway = SequenceGateway(reply(historical()["original_response_text"]), unknown)
        scope, first, second = uuid4(), uuid4(), uuid4()
        executor = TextExecutor(store, original_gateway, scope, retry_policy=retry)
        assert artifact_body(try_run(executor, first))["status"] == (
            "unknown" if last_slot else "deferred"
        )
        other_gateway = SequenceGateway(reply(corrected()))
        other = TextExecutor(
            store, other_gateway, uuid4() if new_scope else scope, retry_policy=retry
        )
        blocked = try_run(other, second)
        assert artifact_body(blocked)["error_code"] == (
            "generation_attempt_limit_unknown"
            if last_slot
            else "generation_in_progress_or_interrupted"
        )
        assert not other_gateway.calls and len(store.attempts()) == 2
        if last_slot:
            with pytest.raises(ContractError, match="terminal|attempt limit"):
                authorize_generation_retry(
                    store,
                    first,
                    parent_attempt_id=attempt_id(first, 1),
                    reason="Cannot extend terminal unknown by authorization",
                )
        else:
            authorize_generation_retry(
                store,
                first,
                parent_attempt_id=attempt_id(first, 1),
                reason="Explicit fixture recovery of original logical operation",
            )
            recovered = TextExecutor(
                store, SequenceGateway(reply(corrected())), scope, retry_policy=retry
            )
            run(recovered, first)
            assert artifact_body(run(other, second))["text"] == corrected()
            assert len(other_gateway.calls) == 1
            assert recovered.scope.usage()["unknown_usage_attempts"] == 1


def test_correction_preserves_holdback_for_remaining_work(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = SequenceGateway(reply(historical()["original_response_text"]))
        executor = TextExecutor(
            store, gateway, uuid4(), GenerationBudget(max_calls=2), retry_policy=RETRY
        )
        op = uuid4()
        for _ in range(2):
            outcome = asyncio.run(
                executor.try_run(
                    op,
                    "critique",
                    inputs(),
                    validator=validate,
                    validator_identity=VALIDATOR_ID,
                    correction_policy=policy(),
                    holdback_calls=1,
                )
            )
            assert artifact_body(outcome)["error_code"] == "generation_budget_exhausted"
        assert len(gateway.calls) == 1
        assert len(store.artifacts("generation-validation-feedback")) == 1
        with pytest.raises(ContractError, match="input changed"):
            run(executor, op)


@pytest.mark.parametrize(
    "window",
    ("outcome-finish", "feedback-put", "feedback-bind", "transition-bind", "second-reserved"),
)
def test_fault_reopen_never_resends_known_outcome_or_unknown_prepared_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, window: str
) -> None:
    store_id, scope, op = uuid4(), uuid4(), uuid4()
    with LearningStore(tmp_path, store_id) as store:
        gateway = SequenceGateway(reply(historical()["original_response_text"]), reply(corrected()))
        executor = TextExecutor(store, gateway, scope, retry_policy=RETRY)
        armed = True
        with monkeypatch.context() as patch:
            if window == "outcome-finish":
                original_finish = store.finish

                def finish(*args: Any, **kwargs: Any) -> Any:
                    nonlocal armed
                    if armed:
                        armed = False
                        raise RuntimeError("Synthetic crash before finish")
                    return original_finish(*args, **kwargs)

                patch.setattr(store, "finish", finish)
            elif window == "feedback-put":
                original_put = store.put

                def put(item: KnowledgeArtifact) -> KnowledgeArtifact:
                    nonlocal armed
                    result = original_put(item)
                    if armed and item.kind == "generation-validation-feedback":
                        armed = False
                        raise RuntimeError("Synthetic crash after feedback put")
                    return result

                patch.setattr(store, "put", put)
            elif window in {"feedback-bind", "transition-bind"}:
                original_bind = store.bind
                kind = (
                    "generation-validation-feedback"
                    if window == "feedback-bind"
                    else "generation-auto-retry"
                )

                def bind(key: UUID, artifact_id: str) -> KnowledgeArtifact:
                    nonlocal armed
                    result = original_bind(key, artifact_id)
                    if armed and result.kind == kind:
                        armed = False
                        raise RuntimeError("Synthetic crash after durable bind")
                    return result

                patch.setattr(store, "bind", bind)
            else:
                original_execute = executor._execute

                async def execute(*args: Any, **kwargs: Any) -> KnowledgeArtifact:
                    nonlocal armed
                    if armed and args[0] == attempt_id(op, 1):
                        armed = False
                        raise RuntimeError("Synthetic crash after second reservation")
                    return await original_execute(*args, **kwargs)

                patch.setattr(executor, "_execute", execute)
            with pytest.raises(RuntimeError, match="Synthetic crash"):
                run(executor, op)
        assert not armed and len(gateway.calls) == 1
    with LearningStore(tmp_path, store_id) as store:
        gateway = SequenceGateway(reply(corrected()))
        executor = TextExecutor(store, gateway, scope, retry_policy=RETRY)
        if window == "second-reserved":
            assert artifact_body(try_run(executor, op))["status"] == "deferred"
            assert not gateway.calls
            authorize_generation_retry(
                store,
                op,
                parent_attempt_id=attempt_id(op, 1),
                reason="Synthetic explicit decision after prepared request",
            )
        result = run(executor, op)
        assert artifact_body(result)["text"] == corrected() and len(gateway.calls) == 1
        assert len(store.artifacts("generation-validation-feedback")) == 1
        assert len(store.artifacts("generation-validation-failure")) == 1
        assert executor.scope.usage()["physical_attempts"] == (
            3 if window == "second-reserved" else 2
        )
        assert executor.scope.usage()["unknown_usage_attempts"] == (
            1 if window == "second-reserved" else 0
        )
        assert run(executor, op) == result and len(gateway.calls) == 1


def test_legacy_none_keeps_exact_logical_request_and_cannot_be_rebound(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway, op = SequenceGateway(reply(corrected())), uuid4()
        executor = TextExecutor(store, gateway, uuid4(), retry_policy=RETRY)
        legacy_run = partial(
            executor.run,
            op,
            "critique",
            inputs(),
            validator=validate,
            validator_identity=VALIDATOR_ID,
        )
        result = asyncio.run(legacy_run())
        source = store.binding(uuid5(op, "input"))
        assert source is not None
        expected = make_artifact(
            "generation-logical-input",
            {
                "version": "learning-retry/v1",
                "operation_id": str(op),
                "operation": "critique",
                "inputs_sha256": digest(inputs()),
                "model": executor.identity,
                "policy": to_data(RETRY),
                "validator_identity": VALIDATOR_ID,
                "scope_ids": list(executor.scope.artifact_ids),
                "holdback_calls": 0,
                "holdback_output_tokens": 0,
            },
            executor.scope.artifact_ids,
        )
        assert source == expected and gateway.calls == [inputs()]
        assert asyncio.run(legacy_run(correction_policy=None)) == result
        assert not store.artifacts("generation-validation-feedback")
        with pytest.raises(ContractError, match="input changed"):
            run(executor, op)
        assert len(gateway.calls) == 1


@pytest.mark.parametrize("change", ("snapshot", "skill", "allowed", "validator", "instruction"))
def test_fixed_correction_context_or_validator_cannot_drift_on_resume(
    tmp_path: Path, change: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = SequenceGateway(reply(corrected()))
        executor, op = TextExecutor(store, gateway, uuid4(), retry_policy=RETRY), uuid4()
        run(executor, op)
        context = json.loads(policy().context_json)
        validator_id = VALIDATOR_ID
        if change == "snapshot":
            context["snapshot_id"] = "a" * 64
        elif change == "skill":
            context["exposed_skill_revision_ids"] = []
        elif change == "allowed":
            context["allowed_experience_revision_ids"] = [str(uuid4())]
        elif change == "validator":
            validator_id = "different-validator/v1"
        else:
            monkeypatch.setattr("insrc.learning.generation_retry.INSTRUCTION_SHA256", "0" * 64)
        with pytest.raises(ContractError, match="input changed"):
            asyncio.run(
                executor.run(
                    op,
                    "critique",
                    inputs(),
                    validator=validate,
                    validator_identity=validator_id,
                    correction_policy=replace(policy(), context_json=canonical(context)),
                )
            )
        assert len(gateway.calls) == 1


@pytest.mark.parametrize(
    "case",
    (
        "no-retry",
        "no-validator",
        "wrong-operation",
        "reserved-context",
        "reserved-feedback",
        "duplicate-reference",
        "invalid-snapshot",
        "unknown-field",
        "wrong-profile",
    ),
)
def test_invalid_correction_configuration_fails_before_any_attempt(
    tmp_path: Path, case: str
) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = SequenceGateway()
        executor = TextExecutor(
            store, gateway, uuid4(), retry_policy=None if case == "no-retry" else RETRY
        )
        selected_policy, data, operation = policy(), inputs(), "critique"
        validation = validate
        validation_id: str | None = VALIDATOR_ID
        context = json.loads(selected_policy.context_json)
        if case == "no-validator":
            validation, validation_id = None, None  # type: ignore[assignment]
        elif case == "wrong-operation":
            operation = "extract"
        elif case.startswith("reserved-"):
            data[
                "generation_correction_context"
                if case == "reserved-context"
                else "validation_feedback"
            ] = {}
        elif case == "duplicate-reference":
            context["exposed_skill_revision_ids"] *= 2
        elif case == "invalid-snapshot":
            context["snapshot_id"] = "bad"
        elif case == "unknown-field":
            context["hidden"] = "not allowed"
        with pytest.raises(ContractError):
            if case == "wrong-profile":
                selected_policy = replace(selected_policy, profile="invented/v1")
            selected_policy = replace(selected_policy, context_json=canonical(context))
            asyncio.run(
                executor.run(
                    uuid4(),
                    operation,
                    data,
                    validator=validation,
                    validator_identity=validation_id,
                    correction_policy=selected_policy,
                )
            )
        assert not gateway.calls and not store.attempts()


def replay_unknown_case(base: Path) -> dict[str, Any]:
    """Retain an unknown reservation while explicitly recovering the original task."""
    op, other_op, scope, store_id = uuid4(), uuid4(), uuid4(), snapshot().store_id
    unknown = AuditedTextReply(
        status="unknown", error_code="timeout", transport_attempts=1, may_have_been_sent=True
    )
    with LearningStore(base, store_id) as store:
        gateway = SequenceGateway(reply(historical()["original_response_text"]), unknown)
        executor = TextExecutor(store, gateway, scope, retry_policy=RETRY)
        require(artifact_body(try_run(executor, op))["status"] == "deferred", "Unknown lost")
        require(artifact_body(try_run(executor, op))["status"] == "deferred", "Unknown replayed")
        require(len(gateway.calls) == 2, "Unknown caused an automatic resend")
        before = executor.scope.usage()
        feedback = store.artifacts("generation-validation-feedback")[0]
        unknown_attempt = store.attempt(attempt_id(op, 1))
        require(unknown_attempt is not None, "Missing unknown attempt")
        if unknown_attempt is None:
            raise AssertionError("Missing unknown attempt")
        unknown_id = unknown_attempt.outcome_artifact_id
        other_gateway = SequenceGateway()
        other = TextExecutor(store, other_gateway, uuid4(), retry_policy=RETRY)
        blocked = try_run(other, other_op)
        require(
            artifact_body(blocked)["error_code"] == "generation_in_progress_or_interrupted"
            and not other_gateway.calls,
            "Changed logical ID/scope bypassed unknown request",
        )
        decision = authorize_generation_retry(
            store,
            op,
            parent_attempt_id=attempt_id(op, 1),
            reason="Offline replay explicitly authorizes the original unknown parent only",
        )
    with LearningStore(base, store_id) as store:
        gateway = SequenceGateway(reply(corrected()))
        executor = TextExecutor(store, gateway, scope, retry_policy=RETRY)
        result = run(executor, op)
        require(terminal(store, op)["stop_reason"] == "succeeded", "Recovery did not finish")
        require(terminal(store, op)["format_failures"] == 1, "Format allowance reset")
        require(len(gateway.calls) == 1, "Recovery sent an unexpected request count")
        require(
            gateway.calls[0]["validation_feedback"]["artifact_id"] == feedback.artifact_id,
            "Recovery dropped the fixed validation feedback",
        )
        after = executor.scope.usage()
        require(after["unknown_usage_attempts"] == 1, "Unknown usage disappeared")
        require(after["output_tokens"] == 78, "Unknown output reservation disappeared")
        require(unknown_id is not None, "Unknown receipt missing")
        if unknown_id is None:
            raise AssertionError("Unknown receipt missing")
        require(
            artifact_body(store.artifact(unknown_id))["status"] == "unknown", "Old outcome changed"
        )
        assert_fixed_inputs(store, corrected_attempts=2)
        stats = store.statistics()
        row = {
            "case_id": "explicit-unknown-recovery",
            "operation_id": str(op),
            "scope_id": str(scope),
            "unknown_result_id": unknown_id,
            "retry_decision_id": decision.artifact_id,
            "feedback_id": feedback.artifact_id,
            "blocked_new_logical_id": str(other_op),
            "blocked_result_id": blocked.artifact_id,
            "blocked_new_logical_additional_calls": 0,
            "automatic_unknown_resends": 0,
            "selected_result_id": result.artifact_id,
            "logical_result": terminal(store, op),
            "synthetic_usage_before_authorization": before,
            "synthetic_usage_after_recovery": after,
            "unknown_receipt_and_reservation_retained": True,
            "offline_gateway_calls": 3,
            "complete_original_inputs_preserved": True,
        }
    with LearningStore(base, store_id) as store:
        gateway = SequenceGateway()
        executor = TextExecutor(store, gateway, scope, retry_policy=RETRY)
        require(run(executor, op) == result and not gateway.calls, "Terminal replay sent request")
        require(store.statistics() == stats, "Terminal replay changed state")
        row["reopen_additional_gateway_calls"] = 0
    return row


def replay_evidence(store_root: Path) -> dict[str, Any]:
    """Developer/test replay: full original inputs plus explicit new correction fields."""
    require(not store_root.exists(), "Replay store must be a new directory")
    source = historical()
    store_root.mkdir(parents=True, exist_ok=False)
    cases = []
    for name, responses, max_formats in (
        ("corrected", (source["original_response_text"], corrected()), 1),
        ("exhausted", (source["original_response_text"], source["original_response_text"]), 1),
        ("no-correction-grant", (source["original_response_text"],), 0),
    ):
        op, scope, store_id = uuid4(), uuid4(), snapshot().store_id
        retry = replace(RETRY, max_format_retries=max_formats)
        with LearningStore(store_root / name, store_id) as store:
            gateway = SequenceGateway(*(reply(text) for text in responses))
            executor = TextExecutor(store, gateway, scope, retry_policy=retry)
            result = run(executor, op)
            end = terminal(store, op)
            require(
                end["stop_reason"] == ("succeeded" if name == "corrected" else "format_limit"),
                "Unexpected terminal selection",
            )
            assert_fixed_inputs(store, corrected_attempts=len(responses) - 1)
            row = {
                "case_id": name,
                "operation_id": str(op),
                "scope_id": str(scope),
                "selected_result_id": result.artifact_id,
                "logical_result": end,
                "requests": [
                    {
                        "artifact_id": item.artifact_id,
                        "inputs_sha256": sha256_text(artifact_body(item)["inputs_json"]),
                    }
                    for item in requests(store)
                ],
                "feedback": [
                    {
                        "artifact_id": item.artifact_id,
                        "parents": list(item.parents),
                        "body": artifact_body(item),
                    }
                    for item in store.artifacts("generation-validation-feedback")
                ],
                "complete_original_inputs_preserved": True,
                "original_response_retained": artifact_body(store.artifact(end["attempt_ids"][0]))[
                    "text"
                ]
                == source["original_response_text"],
                "synthetic_usage": executor.scope.usage(),
                "offline_gateway_calls": len(gateway.calls),
                "persisted_experience_operations": len(store.artifacts("experience-operations")),
            }
            if name == "corrected":
                validate(artifact_body(result)["text"])
                row["modeled_second_response_sha256"] = sha256_text(corrected())
                row["whole_array_valid"] = True
            else:
                try:
                    validate(artifact_body(result)["text"])
                except CorrectableValidationError as error:
                    row["whole_array_valid"] = False
                    row["remaining_error"] = error.code
                else:
                    raise AssertionError("Invalid historical array accepted")
            stats = store.statistics()
        with LearningStore(store_root / name, store_id) as store:
            gateway = SequenceGateway()
            executor = TextExecutor(store, gateway, scope, retry_policy=retry)
            require(run(executor, op) == result and not gateway.calls, "Reopen sent a request")
            require(store.statistics() == stats, "Closed replay changed persisted state")
            row["reopen_additional_gateway_calls"] = 0
        cases.append(row)
    cases.append(replay_unknown_case(store_root / "explicit-unknown-recovery"))
    repo = Path(__file__).resolve().parents[1]
    paths = (
        "src/insrc/learning/generation_correction.py",
        "src/insrc/learning/generation_retry.py",
        "src/insrc/learning/generation.py",
        "src/insrc/learning/experience.py",
        "tests/test_experience_reference_correction.py",
        "tests/fixtures/experience_reference_negative.json",
    )
    return {
        "schema_version": "insrc.experience-reference-replay/v1",
        "profile": PROFILE,
        "fixture_path": "tests/fixtures/experience_reference_negative.json",
        "fixture_sha256": FIXTURE_SHA256,
        "tested_file_sha256": {path: sha256_bytes((repo / path).read_bytes()) for path in paths},
        "original_artifacts": source["source_artifacts"],
        "original_inputs_sha256": source["original_inputs_sha256"],
        "original_response_sha256": source["original_response_sha256"],
        "original_historical_usage_not_new_spending": artifact_body(
            from_data(source["generation_artifact"], KnowledgeArtifact)
        )["usage"],
        "correction_policy": to_data(policy()),
        "cases": cases,
        "real_provider_calls": 0,
        "real_provider_tokens": 0,
        "real_provider_cost": 0,
        "historical_databases_opened_by_replay": 0,
        "limitations": [
            "Fresh operation/scope/request identities bind the explicit correction policy; historical records are unchanged.",
            "The corrected second response is a modeled fixture, not evidence a live model will correct itself.",
            "Synthetic receipt usage only exercises cumulative accounting; it is not new provider spending.",
            "This replay validates generation and whole-array contracts, not candidate publication or knowledge quality.",
            "The developer/test runner requires test dependencies and never instantiates a network gateway.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline full historical Experience reference replay"
    )
    parser.add_argument("--replay-store", type=Path, required=True)
    parser.add_argument("--replay-output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.replay_output.exists(), "Replay output must not already exist")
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
