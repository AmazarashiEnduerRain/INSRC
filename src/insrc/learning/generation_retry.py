"""Versioned logical generation tasks; every child keeps its own budget reservation."""

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING
from uuid import UUID, uuid5

from insrc.domain.codec import ContractError, from_data, require, strict_json, to_data
from insrc.domain.model_io import ModelUsage
from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import canonical, digest
from insrc.learning.budget import RESERVATIONS
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact, sha
from insrc.learning.generation_correction import (
    INSTRUCTION_SHA256,
    PROFILE,
    REWRITE_INSTRUCTION_SHA256,
    CorrectableValidationError,
    GenerationCorrectionPolicy,
    feedback_artifact,
    generic_validation_error,
    request_inputs,
    validate_use,
)
from insrc.learning.retry import LearningRetryPolicy, retry_delay
from insrc.learning.store import LearningStore

if TYPE_CHECKING:
    from insrc.learning.generation import TextExecutor

_ACTIVE: set[tuple[UUID, UUID]] = set()


def _instruction_hash(correction: GenerationCorrectionPolicy) -> str:
    return INSTRUCTION_SHA256 if correction.profile == PROFILE else REWRITE_INSTRUCTION_SHA256


def _correction_origin(
    executor: "TextExecutor",
    operation: str,
    inputs: dict[str, object],
    parents: tuple[str, ...],
    correction: GenerationCorrectionPolicy,
) -> str:
    from insrc.learning.generation import gateway_prompt_text, gateway_prompt_version

    gateway = executor.gateway_for(operation)
    content = make_artifact(
        "generation-content",
        {
            "operation": operation,
            "inputs_json": canonical(request_inputs(inputs, correction, None)),
            "model": gateway.identity,
            "prompt_version": gateway_prompt_version(gateway, operation),
            "prompt_sha256": digest(gateway_prompt_text(gateway, operation)),
            "output_limit": executor.output_limit(operation),
        },
        parents,
    )
    return digest(
        {
            "base_content_id": content.artifact_id,
            "policy": to_data(correction),
            "instruction_sha256": _instruction_hash(correction),
        }
    )


def _guard_corrected_unknown(
    executor: "TextExecutor", source: KnowledgeArtifact, operation_id: UUID
) -> None:
    """A new feedback ID/scope is not authority to replace an unresolved send."""
    from insrc.learning.generation import GenerationRejected

    origin = artifact_body(source).get("correction_origin_sha256")
    if origin is None:
        return
    for prior in executor.store.artifacts("generation-logical-input"):
        previous = artifact_body(prior)
        if previous.get("correction_origin_sha256") != origin:
            continue
        prior_id = UUID(previous["operation_id"])
        if prior_id == operation_id:
            continue
        if (executor.store.store_id, prior_id) in _ACTIVE:
            raise GenerationRejected("generation_in_progress_or_interrupted")
        indices = [
            index
            for index in range(previous["policy"]["max_attempts"])
            if executor.store.attempt(attempt_id(prior_id, index)) is not None
        ]
        if not indices:
            continue
        latest_index = max(indices)
        outcome = executor._completed(attempt_id(prior_id, latest_index))
        if outcome is None or artifact_body(outcome)["status"] == "unknown":
            raise GenerationRejected(
                "generation_attempt_limit_unknown"
                if latest_index + 1 >= previous["policy"]["max_attempts"]
                else "generation_in_progress_or_interrupted"
            )


def attempt_id(operation_id: UUID, index: int) -> UUID:
    return uuid5(operation_id, f"learning-attempt/v1/{index}")


def _bind(store: LearningStore, key: UUID, item: KnowledgeArtifact) -> KnowledgeArtifact:
    old = store.binding(key)
    require(old is None or old == item, "Logical generation input changed")
    store.put(item)
    return store.bind(key, item.artifact_id)


def _deferred(
    executor: "TextExecutor", source: KnowledgeArtifact, child: UUID
) -> KnowledgeArtifact:
    return executor.store.put(
        make_artifact(
            "generation-rejection",
            {
                "status": "deferred",
                "text": "",
                "operation": artifact_body(source)["operation"],
                "error_code": "generation_unknown_requires_decision",
                "may_have_been_sent": False,
                "logical_operation_id": artifact_body(source)["operation_id"],
                "parent_attempt_id": str(child),
            },
            (source.artifact_id,),
        )
    )


def authorize_retry(
    executor: "TextExecutor", operation_id: UUID, *, parent_attempt_id: UUID, reason: str
) -> KnowledgeArtifact:
    source = executor.store.binding(uuid5(operation_id, "input"))
    require(source is not None and executor.retry_policy is not None, "Retry policy/task required")
    if source is None or executor.retry_policy is None:
        raise ContractError("Retry policy/task required")
    body = artifact_body(source)
    require(
        body["policy"] == to_data(executor.retry_policy)
        and body["scope_ids"] == list(executor.scope.artifact_ids),
        "Foreign retry scope/policy",
    )
    return authorize_generation_retry(
        executor.store, operation_id, parent_attempt_id=parent_attempt_id, reason=reason
    )


def authorize_generation_retry(
    store: LearningStore,
    operation_id: UUID,
    *,
    parent_attempt_id: UUID,
    reason: str,
) -> KnowledgeArtifact:
    from insrc.learning.generation import _ACTIVE_ATTEMPTS

    require(
        type(reason) is str and 0 < len(reason.strip()) and len(reason.encode()) <= 2048,
        "Explicit retry reason required",
    )
    with RESERVATIONS:
        require(
            (store.store_id, operation_id) not in _ACTIVE
            and (store.store_id, parent_attempt_id) not in _ACTIVE_ATTEMPTS,
            "Generation task active",
        )
        source = store.binding(uuid5(operation_id, "input"))
        require(
            source is not None and source.kind == "generation-logical-input", "Unknown logical task"
        )
        if source is None:
            raise ContractError("Unknown logical task")
        body = artifact_body(source)
        require(body["operation_id"] == str(operation_id), "Logical task identity mismatch")
        policy = from_data(body["policy"], LearningRetryPolicy)
        indices = [
            i
            for i in range(policy.max_attempts)
            if store.attempt(attempt_id(operation_id, i)) is not None
        ]
        require(bool(indices), "No attempted generation to retry")
        index = max(indices)
        # Idempotent replay of an already recorded decision remains valid even after completion.
        key = uuid5(parent_attempt_id, "retry-decision")
        saved = store.binding(key)
        if saved is not None:
            saved_body = artifact_body(saved)
            require(
                saved_body["logical_operation_id"] == str(operation_id)
                and saved_body["parent_attempt_id"] == str(parent_attempt_id)
                and saved_body["reason"] == reason,
                "Retry decision changed",
            )
            return saved
        require(
            store.binding(uuid5(operation_id, "logical-result")) is None,
            "Logical generation already terminal",
        )
        require(parent_attempt_id == attempt_id(operation_id, index), "Stale retry parent")
        require(index + 1 < policy.max_attempts, "Logical generation attempt limit")
        attempt = store.attempt(parent_attempt_id)
        if attempt is None:
            raise ContractError("Missing parent attempt")
        request = store.artifact(attempt.request_artifact_id)
        request_body = artifact_body(request)
        require(
            request_body.get("logical_operation_id") == str(operation_id)
            and request_body.get("attempt_index") == index
            and request_body["scope_ids"] == body["scope_ids"],
            "Foreign parent attempt",
        )
        result = (
            store.artifact(attempt.outcome_artifact_id)
            if attempt.outcome_artifact_id
            else store.find("generation", request.artifact_id)
        )
        if result is None:
            result = store.put(
                make_artifact(
                    "generation",
                    {
                        "status": "unknown",
                        "text": "",
                        "operation": request_body["operation"],
                        "model": request_body["model"],
                        "prompt_version": request_body["prompt_version"],
                        "attempt_id": str(parent_attempt_id),
                        "error_code": "interrupted",
                        "usage": to_data(ModelUsage()),
                        "may_have_been_sent": True,
                        "elapsed_ms": 0,
                        "recovery_reason": reason,
                    },
                    (request.artifact_id,),
                )
            )
        if attempt.outcome_artifact_id is None:
            store.finish(parent_attempt_id, result.artifact_id)
        require(
            artifact_body(result)["status"] == "unknown", "Explicit retry requires unknown outcome"
        )
        item = make_artifact(
            "generation-retry-decision",
            {
                "logical_operation_id": str(operation_id),
                "parent_attempt_id": str(parent_attempt_id),
                "next_attempt_index": index + 1,
                "reason": reason,
                "unknown_result_id": result.artifact_id,
            },
            (source.artifact_id, result.artifact_id),
        )
        prior_decisions = [
            candidate
            for candidate in store.artifacts("generation-retry-decision")
            if artifact_body(candidate)["logical_operation_id"] == str(operation_id)
            and artifact_body(candidate)["parent_attempt_id"] == str(parent_attempt_id)
        ]
        require(all(previous == item for previous in prior_decisions), "Retry decision changed")
        return _bind(store, key, item)


async def run_with_retries(
    executor: "TextExecutor",
    operation_id: UUID,
    operation: str,
    inputs: dict[str, object],
    *,
    parents: tuple[str, ...],
    holdback_calls: int,
    holdback_output_tokens: int,
    validator: Callable[[str], None] | None,
    validator_identity: str | None,
    correction_policy: GenerationCorrectionPolicy | None = None,
    cache_key: str | None = None,
) -> KnowledgeArtifact:
    if cache_key is not None:
        sha(cache_key)
    policy = executor.retry_policy
    if policy is None:
        raise ContractError("Retry policy required")
    require((validator is None) == (validator_identity is None), "Validator identity required")
    require(
        validator_identity is None or 0 < len(validator_identity.encode()) <= 256,
        "Validator identity limit",
    )
    if correction_policy is not None:
        correction_policy = from_data(to_data(correction_policy), GenerationCorrectionPolicy)
        require(validator is not None, "Generation correction requires a validator")
        validate_use(correction_policy, operation, inputs)
        # A caller retaining the original dict cannot change the base task
        # while a rejected response or its corrected attempt is awaited.
        encoded_inputs = canonical(inputs)
        inputs = strict_json(encoded_inputs, max(1, len(encoded_inputs.encode("utf-8"))))
    source = make_artifact(
        "generation-logical-input",
        {
            "version": "learning-retry/v1",
            "operation_id": str(operation_id),
            "operation": operation,
            "inputs_sha256": digest(inputs),
            "model": executor.identity,
            "policy": to_data(policy),
            "validator_identity": validator_identity,
            "scope_ids": list(executor.scope.artifact_ids),
            "holdback_calls": holdback_calls,
            "holdback_output_tokens": holdback_output_tokens,
            **({"cache_key": cache_key} if cache_key is not None else {}),
            **(
                {
                    "correction_policy": to_data(correction_policy),
                    "correction_instruction_sha256": _instruction_hash(correction_policy),
                    "correction_origin_sha256": _correction_origin(
                        executor, operation, inputs, parents, correction_policy
                    ),
                }
                if correction_policy
                else {}
            ),
        },
        (*parents, *executor.scope.artifact_ids),
    )
    key = (executor.store.store_id, operation_id)
    with RESERVATIONS:
        require(key not in _ACTIVE, "Logical generation already active")
        _bind(executor.store, uuid5(operation_id, "input"), source)
        saved = executor.store.binding(uuid5(operation_id, "logical-result"))
        if saved is not None:
            require(saved.parents[0] == source.artifact_id, "Logical generation result changed")
            return executor.store.artifact(artifact_body(saved)["selected_result_id"])
        _guard_corrected_unknown(executor, source, operation_id)
        _ACTIVE.add(key)
    try:
        return await _run(
            executor,
            source,
            operation_id,
            operation,
            inputs,
            parents,
            holdback_calls,
            holdback_output_tokens,
            validator,
            correction_policy,
            cache_key=cache_key,
        )
    finally:
        with RESERVATIONS:
            _ACTIVE.remove(key)


async def _run(
    executor: "TextExecutor",
    source: KnowledgeArtifact,
    operation_id: UUID,
    operation: str,
    inputs: dict[str, object],
    parents: tuple[str, ...],
    holdback_calls: int,
    holdback_output_tokens: int,
    validator: Callable[[str], None] | None,
    correction_policy: GenerationCorrectionPolicy | None,
    *,
    cache_key: str | None = None,
) -> KnowledgeArtifact:
    policy = executor.retry_policy
    if policy is None:
        raise ContractError("Retry policy required")
    attempts: list[str] = []
    formats = 0
    stop = "attempt_limit"
    result = None
    active_feedback: KnowledgeArtifact | None = None
    for index in range(policy.max_attempts):
        child = attempt_id(operation_id, index)
        attempt_inputs = (
            request_inputs(inputs, correction_policy, active_feedback)
            if correction_policy
            else inputs
        )
        attempt_parents = (*parents, active_feedback.artifact_id) if active_feedback else parents
        try:
            result = await executor._single_run(
                child,
                operation,
                attempt_inputs,
                parents=attempt_parents,
                holdback_calls=holdback_calls,
                holdback_output_tokens=holdback_output_tokens,
                logical_operation_id=operation_id,
                attempt_index=index,
                cache_key=cache_key,
            )
        except StoreError as error:
            if error.code != "generation_in_progress_or_interrupted":
                raise
            if index + 1 < policy.max_attempts:
                return _deferred(executor, source, child)
            pending = executor.store.attempt(child)
            if pending is None:
                raise ContractError("Missing final pending generation") from None
            request = executor.store.artifact(pending.request_artifact_id)
            request_body = artifact_body(request)
            result = executor.store.put(
                make_artifact(
                    "generation",
                    {
                        "status": "unknown",
                        "text": "",
                        "operation": operation,
                        "model": request_body["model"],
                        "prompt_version": request_body["prompt_version"],
                        "attempt_id": str(child),
                        "error_code": "interrupted",
                        "usage": to_data(ModelUsage()),
                        "may_have_been_sent": True,
                        "elapsed_ms": 0,
                        "recovery_policy": "final-attempt-unknown-no-resend/v1",
                    },
                    (request.artifact_id,),
                )
            )
            executor.store.finish(child, result.artifact_id)
        body = artifact_body(result)
        attempts.append(result.artifact_id)
        invalid = False
        correction_error: CorrectableValidationError | None = None
        if body["status"] == "succeeded" and validator is not None:
            try:
                validator(body["text"])
            except (ContractError, ValueError) as error:
                invalid = True
                executor.reject_result(
                    result,
                    reason="retry_validator/" + str(artifact_body(source)["validator_identity"]),
                )
                if correction_policy is not None:
                    correction_error = (
                        error
                        if isinstance(error, CorrectableValidationError)
                        else generic_validation_error(correction_policy.profile)
                    )
        if correction_error is not None and correction_policy is not None:
            active_feedback = feedback_artifact(
                correction_policy, source, result, child, correction_error
            )
            _bind(executor.store, uuid5(child, "validation-feedback"), active_feedback)
        if body["status"] == "succeeded" and not invalid:
            stop = "succeeded"
            break
        unknown = body["status"] == "unknown" and (
            body["may_have_been_sent"]
            or body.get("error_code") not in {"timeout", "transport_error"}
        )
        delay: float | None
        if unknown:
            if index + 1 == policy.max_attempts:
                stop = "attempt_limit_unknown"
                break
            decision = executor.store.binding(uuid5(child, "retry-decision"))
            if decision is None:
                return _deferred(executor, source, child)
            require(
                artifact_body(decision)["parent_attempt_id"] == str(child)
                and decision.parents == (source.artifact_id, result.artifact_id),
                "Retry decision mismatch",
            )
            delay = 0.0
        elif invalid or (
            body.get("error_code") == "invalid_response" and body["may_have_been_sent"]
        ):
            formats += 1
            if formats > policy.max_format_retries:
                stop = "format_limit"
                break
            delay = 0.0
        else:
            delay = retry_delay(
                policy,
                index,
                http_status=body.get("http_status"),
                error_code=body.get("error_code"),
                may_have_been_sent=body["may_have_been_sent"],
                retry_after=body.get("retry_after"),
            )
            if delay is None:
                stop = "nonretryable_or_attempt_limit"
                break
        if index + 1 == policy.max_attempts:
            break
        transition = make_artifact(
            "generation-auto-retry",
            {
                "logical_operation_id": str(operation_id),
                "parent_attempt_id": str(child),
                "next_attempt_index": index + 1,
                "delay_seconds": delay,
                "reason": "explicit-unknown"
                if unknown
                else "format"
                if invalid or body.get("error_code") == "invalid_response"
                else "transient",
            },
            (source.artifact_id, result.artifact_id),
        )
        _bind(executor.store, uuid5(child, "retry-transition"), transition)
        if executor.store.attempt(attempt_id(operation_id, index + 1)) is None and delay:
            await asyncio.sleep(delay)
    if result is None:
        raise ContractError("Missing generation attempt")
    terminal = make_artifact(
        "generation-logical-result",
        {
            "operation_id": str(operation_id),
            "selected_result_id": result.artifact_id,
            "attempt_ids": attempts,
            "stop_reason": stop,
            "format_failures": formats,
        },
        (source.artifact_id, *dict.fromkeys(attempts)),
    )
    _bind(executor.store, uuid5(operation_id, "logical-result"), terminal)
    return result
