"""Retry receipts distinguish logical tasks from physical reservations and HTTP attempts."""

import asyncio
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest

from insrc.adapters.openai_compatible import ModelConfig
from insrc.domain.codec import ContractError, to_data
from insrc.domain.model_io import ModelUsage
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.embedding_retry import DurableEmbedding
from insrc.learning.embeddings import EmbeddingConfig, OpenAICompatibleEmbedding
from insrc.learning.generation import OpenAITextGateway, TextExecutor
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.store import LearningStore
from tests.test_experiment_usage import generation, report, stores


def logical(store: LearningStore, *, operation: str = "summary") -> KnowledgeArtifact:
    return store.put(
        make_artifact(
            "generation-logical-input",
            {
                "operation_id": str(uuid4()),
                "operation": operation,
            },
        )
    )


def child(
    store: LearningStore,
    source: KnowledgeArtifact,
    index: int,
    *,
    pending: bool = False,
    sent: bool = True,
    transport_attempts: int | None = 1,
    usage: ModelUsage | None = None,
    incomplete: bool = False,
) -> KnowledgeArtifact:
    operation_id = uuid4()
    request = store.put(
        make_artifact(
            "generation-request",
            {
                "operation": artifact_body(source)["operation"],
                "model": "provider-model",
                "attempt_id": str(operation_id),
                "logical_operation_id": artifact_body(source)["operation_id"],
                "attempt_index": index,
            },
            (source.artifact_id,),
        )
    )
    store.reserve(operation_id, request.artifact_id)
    if pending:
        return request
    result = store.put(
        make_artifact(
            "generation",
            {
                "operation": artifact_body(source)["operation"],
                "model": "provider-model",
                "attempt_id": str(operation_id),
                "status": "failed" if incomplete else "succeeded",
                "version": "learning-attempt/v1",
                "may_have_been_sent": sent,
                "transport_attempts": transport_attempts,
                "usage_incomplete": incomplete,
                "usage": to_data(usage or ModelUsage()),
            },
            (request.artifact_id,),
        )
    )
    store.finish(operation_id, result.artifact_id)
    return result


def embedding_child(
    store: LearningStore,
    logical_id: UUID,
    index: int,
    *,
    pending: bool = False,
) -> KnowledgeArtifact:
    request = store.put(
        make_artifact(
            "durable-embedding-attempt",
            {
                "logical_id": str(logical_id),
                "attempt_index": index,
                "identity": "provider-embedding/v1",
                "input_bytes": 20,
                "input_count": 1,
            },
        )
    )
    if pending:
        return request
    return store.put(
        make_artifact(
            "durable-embedding-outcome",
            {
                "version": "learning-attempt/v1",
                "status": "succeeded",
                "error_code": None,
                "transport_attempts": 1,
                "usage_incomplete": False,
                "may_have_been_sent": True,
                "usage": to_data(ModelUsage(input_tokens=3, total_tokens=3)),
            },
            (request.artifact_id,),
        )
    )


def test_children_count_one_logical_task_and_preserve_all_known_costs(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        source = logical(learning)
        first = child(learning, source, 0, incomplete=True)
        second = child(
            learning, source, 1, usage=ModelUsage(input_tokens=7, output_tokens=2, total_tokens=9)
        )
        learning.put(
            make_artifact(
                "generation-logical-result",
                {
                    "attempt_ids": [first.artifact_id, second.artifact_id],
                    "selected_result_id": second.artifact_id,
                    "attempts": [artifact_body(first), artifact_body(second)],
                },
                (source.artifact_id,),
            )
        )
        value = report(runtime, learning)
        assert value["usage_version"] == "experiment-observed-usage/v2"
        row = value["roles"]["knowledge_generation"]
        assert row["logical_gateway_calls"] == 1
        assert row["physical_attempts"] == row["http_attempts"] == 2
        assert row["retry_attempts"] == 1
        assert row["known_total_tokens"] == 9 and row["total_tokens"] is None
        assert row["unknown_usage_calls"] == 1


def test_pending_child_does_not_invent_send_count_and_report_is_read_only(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        child(learning, logical(learning), 0, pending=True)
        before = learning.statistics()
        first = report(runtime, learning)
        row = first["roles"]["knowledge_generation"]
        assert row["physical_attempts"] == row["pending_calls"] == 1
        assert row["http_attempts"] is None and row["unknown_http_calls"] == 1
        assert report(runtime, learning) == first and learning.statistics() == before


def test_distinct_logical_tasks_and_caption_keep_separate_counters(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        for _ in range(2):
            source = logical(learning)
            child(learning, source, 0)
            child(learning, source, 1)
        child(learning, logical(learning, operation="caption"), 0)
        value = report(runtime, learning)
        assert value["roles"]["knowledge_generation"]["logical_gateway_calls"] == 2
        assert value["roles"]["caption"]["logical_gateway_calls"] == 1
        assert value["totals"]["physical_attempts"] == 5
        assert value["totals"]["retry_attempts"] == 2


def test_preseed_retry_outcomes_reused_from_cache_are_not_recharged(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        source = logical(learning, operation="caption")
        cached = child(
            learning, source, 0, usage=ModelUsage(input_tokens=7, output_tokens=2, total_tokens=9)
        )
        anchor = learning.put(make_artifact("experiment-manifest", {"experiment": "new"}))
        logical(learning, operation="caption")
        learning.put(make_artifact("generation-cache-use", {"result_id": cached.artifact_id}))
        value = report(runtime, learning, anchor=anchor)
        assert value["totals"]["physical_attempts"] == value["totals"]["logical_gateway_calls"] == 0
        assert value["roles"]["caption"]["cache_hits"] == 1
        assert value["totals"]["known_total_tokens"] == 0


def test_durable_embedding_audit_views_and_cache_do_not_duplicate_attempts(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        operation = uuid4()
        results = [embedding_child(learning, operation, index) for index in range(2)]
        audit = {"protocol": "durable-embedding/v1", "request_ids": [r.parents[0] for r in results]}
        learning.put(
            make_artifact(
                "embedding-observation",
                {
                    "status": "succeeded",
                    "gateway_audit": audit,
                },
            )
        )
        for gateway in (audit, {"called": True, "gateway_audit": audit}):
            learning.put(
                make_artifact(
                    "retrieval-selection",
                    {
                        "retrieval_observation": {"status": "succeeded", "gateway": gateway},
                    },
                )
            )
        learning.put(
            make_artifact(
                "durable-embedding-cache-use",
                {
                    "source_outcome_ids": [r.artifact_id for r in results],
                },
            )
        )
        value = report(runtime, learning)
        row = value["roles"]["embedding"]
        assert row["logical_gateway_calls"] == 1 and row["physical_attempts"] == 2
        assert row["retry_attempts"] == 1 and row["http_attempts"] == 2
        assert row["known_total_tokens"] == row["total_tokens"] == 6
        assert row["cache_hits"] == 1 and row["unattributed_observations"] == 0


def test_missing_embedding_outcome_remains_unknown_without_double_audit(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        request = embedding_child(learning, uuid4(), 0, pending=True)
        learning.put(
            make_artifact(
                "embedding-observation",
                {
                    "status": "failed",
                    "gateway_audit": {
                        "protocol": "durable-embedding/v1",
                        "request_ids": [request.artifact_id],
                    },
                },
            )
        )
        value = report(runtime, learning)
        row = value["roles"]["embedding"]
        assert row["physical_attempts"] == row["logical_gateway_calls"] == 1
        assert row["http_attempts"] is None and row["pending_calls"] == 1
        assert row["known_total_tokens"] == 0 and row["total_tokens"] is None


@pytest.mark.parametrize("http_attempts", [0, 1])
def test_new_explicit_not_sent_telemetry_has_zero_provider_tokens(
    tmp_path: Path,
    http_attempts: int,
) -> None:
    with stores(tmp_path) as (runtime, learning):
        child(learning, logical(learning), 0, sent=False, transport_attempts=http_attempts)
        row = report(runtime, learning)["roles"]["knowledge_generation"]
        assert row["http_attempts"] == http_attempts
        assert row["total_tokens"] == 0 and row["unknown_usage_calls"] == 0


def test_positive_usage_cannot_be_erased_by_not_sent_flag(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        child(
            learning,
            logical(learning),
            0,
            sent=False,
            transport_attempts=1,
            usage=ModelUsage(input_tokens=7, output_tokens=2, total_tokens=9),
        )
        row = report(runtime, learning)["roles"]["knowledge_generation"]
        assert row["known_total_tokens"] == 9
        assert row["total_tokens"] is None and row["inconsistent_usage_calls"] == 1


def test_legacy_only_report_keeps_v1_shape_and_missing_telemetry_semantics(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        generation(learning, "summary", ModelUsage(input_tokens=2, output_tokens=1, total_tokens=3))
        value = report(runtime, learning)
        assert value["usage_version"] == "experiment-observed-usage/v1"
        assert "physical_attempts" not in value["totals"]
        assert "retry_attempts" not in value["totals"]
        assert value["totals"]["known_total_tokens"] == 3
        assert value["totals"]["http_attempts"] is None


def test_invalid_child_index_is_not_silently_miscounted(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        child(learning, logical(learning), -1)
        with pytest.raises(ContractError, match="attempt index"):
            report(runtime, learning)


def test_real_text_retry_receipts_recompute_without_counting_terminal_or_resume(
    tmp_path: Path,
) -> None:
    calls = 0

    def response(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, json={"error": "synthetic unavailable"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "Observed public summary.",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9},
            },
        )

    with stores(tmp_path) as (runtime, learning):
        gateway = OpenAITextGateway(
            ModelConfig(
                base_url="http://127.0.0.1:1/v1",
                model="usage-test",
                api_key_env=None,
                allow_loopback_http=True,
                max_output_tokens=64,
            ),
            transport=httpx.MockTransport(response),
            attempt_telemetry=True,
        )
        executor = TextExecutor(
            learning,
            gateway,
            uuid4(),
            retry_policy=LearningRetryPolicy(
                initial_delay_seconds=0,
                max_delay_seconds=0,
            ),
        )
        operation = uuid4()
        first = asyncio.run(executor.run(operation, "summary", {"trajectory": "Public evidence"}))
        assert artifact_body(first)["status"] == "succeeded" and calls == 2
        observed = report(runtime, learning)
        row = observed["roles"]["knowledge_generation"]
        assert row["logical_gateway_calls"] == 1 and row["physical_attempts"] == 2
        assert row["retry_attempts"] == 1 and row["http_attempts"] == 2
        assert row["known_total_tokens"] == 9 and row["total_tokens"] is None
        assert (
            asyncio.run(executor.run(operation, "summary", {"trajectory": "Public evidence"}))
            == first
        )
        assert report(runtime, learning) == observed and calls == 2


def test_real_embedding_retry_and_success_cache_share_durable_usage(tmp_path: Path) -> None:
    calls = 0

    def response(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, json={"error": "synthetic unavailable"})
        return httpx.Response(
            200,
            json={
                "data": [{"index": 0, "embedding": [1.0, 0.0]}],
                "usage": {"prompt_tokens": 3, "total_tokens": 3},
            },
        )

    with stores(tmp_path) as (runtime, learning):
        native = OpenAICompatibleEmbedding(
            EmbeddingConfig(
                base_url="http://127.0.0.1:1/v1",
                model="usage-test",
                model_version="test/v1",
                dimensions=2,
                api_key_env=None,
                allow_loopback_http=True,
            ),
            transport=httpx.MockTransport(response),
        )
        policy = LearningRetryPolicy(initial_delay_seconds=0, max_delay_seconds=0)
        gateway = DurableEmbedding(
            learning,
            uuid4(),
            native,
            policy=policy,
            max_calls=3,
            max_input_bytes=4096,
            timeout_seconds=5,
        )
        vectors = asyncio.run(gateway.embed(("public text",)))
        assert calls == 2
        first = report(runtime, learning)
        row = first["roles"]["embedding"]
        assert row["logical_gateway_calls"] == 1 and row["physical_attempts"] == 2
        assert row["retry_attempts"] == 1 and row["http_attempts"] == 2
        assert row["known_total_tokens"] == 3 and row["total_tokens"] is None
        learning.put(
            make_artifact(
                "embedding-observation",
                {
                    "status": "succeeded",
                    "gateway_audit": gateway.snapshot(),
                },
            )
        )
        assert report(runtime, learning) == first
        cached = DurableEmbedding(
            learning,
            uuid4(),
            native,
            policy=policy,
            max_calls=3,
            max_input_bytes=4096,
            timeout_seconds=5,
        )
        assert asyncio.run(cached.embed(("public text",))) == vectors and calls == 2
        row = report(runtime, learning)["roles"]["embedding"]
        assert row["physical_attempts"] == 2 and row["cache_hits"] == 1
