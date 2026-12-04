"""Observed costs keep missing receipts, retries and cache reuse distinct."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4, uuid5

import pytest

from insrc.adapters.fakes import SumModel
from insrc.adapters.openai_compatible import ModelConfig
from insrc.demo import demo_context
from insrc.domain.codec import ContractError, to_data
from insrc.domain.contracts import ModelRequested
from insrc.domain.model_io import (
    ModelOutcome,
    ModelPrepared,
    ModelStatus,
    ModelUsage,
    RetriedModelOutcome,
)
from insrc.durable.contracts import Fact
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.evaluation.judge import JudgeConfig, JudgeOutcome, RetriedJudgeOutcome
from insrc.experiments.usage import experiment_usage
from insrc.learning.contracts import KnowledgeArtifact, make_artifact
from insrc.learning.store import LearningStore
from tests.test_experiment_judging import Judge, case


@contextmanager
def stores(root: Path) -> Iterator[tuple[RuntimeStore, LearningStore]]:
    with (
        RuntimeStore(root / "runtime", StoreLimits.fake()) as runtime,
        LearningStore(root / "learning", uuid4()) as learning,
    ):
        yield runtime, learning


def report(
    runtime: RuntimeStore,
    learning: LearningStore,
    *,
    run_ids: tuple[UUID, ...] = (),
    anchor: KnowledgeArtifact | None = None,
    fixture: bool = False,
) -> dict[str, Any]:
    artifacts = learning.artifacts_since(anchor.artifact_id) if anchor else learning.artifacts()
    return experiment_usage(
        runtime,
        learning,
        run_ids=run_ids,
        learning_artifact_ids=tuple(item.artifact_id for item in artifacts),
        fixture=fixture,
    )


def generation(
    learning: LearningStore,
    operation: str,
    usage: ModelUsage | None = None,
    *,
    model: str = "provider-model",
    pending: bool = False,
) -> KnowledgeArtifact:
    operation_id = uuid4()
    request = learning.put(
        make_artifact(
            "generation-request",
            {
                "operation": operation,
                "model": model,
                "attempt_id": str(operation_id),
            },
        )
    )
    learning.reserve(operation_id, request.artifact_id)
    if pending:
        return request
    outcome = learning.put(
        make_artifact(
            "generation",
            {
                "operation": operation,
                "status": "succeeded",
                "model": model,
                "usage": to_data(usage or ModelUsage()),
                "may_have_been_sent": True,
            },
            (request.artifact_id,),
        )
    )
    learning.finish(operation_id, outcome.artifact_id)
    return outcome


def actor(runtime: RuntimeStore, outcome: ModelOutcome | None) -> UUID:
    context = demo_context()
    rollout = DurableRollout(context, runtime, SumModel(), DurableFakeTools(runtime))
    rollout.start()
    request = ModelRequested(
        action_id=uuid5(context.run_id, "action/1"),
        proposal_id=uuid5(context.run_id, "proposal/1"),
        step=1,
    )
    rollout.write(
        "request/1",
        (
            Fact(
                payload=request,
                action_id=request.action_id,
                cause_id=rollout.state.last_event_id,
            ),
        ),
    )
    prepared = ModelPrepared(
        adapter="fixture",
        adapter_version="v1",
        effective_config_json="{}",
        request_sha256="a" * 64,
        request_bytes=2,
    )
    rollout.write(
        "model-prepared/1",
        (
            Fact(
                payload=prepared,
                action_id=request.action_id,
                cause_id=rollout.state.actions[-1].request_event_id,
            ),
        ),
    )
    if outcome is not None:
        rollout.model_outcome(outcome)
    return context.run_id


def judge_attempt(
    learning: LearningStore,
    *,
    partition: str,
    outcome: JudgeOutcome | None,
    kind: str = "openai_compatible",
    campaign: str = "first",
) -> None:
    run_id = str(uuid4())
    if partition == "training":
        source = learning.put(
            make_artifact(
                "training-assessment-input",
                {
                    "judge_config": {"kind": kind},
                    "campaign": campaign,
                },
            )
        )
        learning.put(
            make_artifact("training-assessment-pending", {"run_id": run_id}, (source.artifact_id,))
        )
        if outcome is not None:
            learning.put(
                make_artifact(
                    "training-feedback",
                    {
                        "input_id": source.artifact_id,
                        "run_id": run_id,
                        "outcome": to_data(outcome),
                    },
                    (source.artifact_id,),
                )
            )
    else:
        source = learning.put(
            make_artifact(
                "evaluation-judgment-input",
                {
                    "judges": [{"kind": kind}],
                    "campaign": campaign,
                    "run_id": run_id,
                },
            )
        )
        attempt = learning.put(
            make_artifact(
                "evaluation-judge-attempt-input",
                {
                    "judge_index": 0,
                },
                (source.artifact_id,),
            )
        )
        learning.put(
            make_artifact("evaluation-judge-pending", {"judge_index": 0}, (attempt.artifact_id,))
        )
        if outcome is not None:
            learning.put(
                make_artifact(
                    "evaluation-judge-attempt",
                    {
                        "outcome": to_data(outcome),
                        "run_id": run_id,
                    },
                    (attempt.artifact_id, source.artifact_id),
                )
            )


def test_full_scope_separates_caption_judges_and_cache_without_charging_preseed(
    tmp_path: Path,
) -> None:
    with stores(tmp_path) as (runtime, learning):
        preseed = generation(
            learning, "extract", ModelUsage(input_tokens=90, output_tokens=10, total_tokens=100)
        )
        anchor = learning.put(make_artifact("experiment-manifest", {"name": "owned"}))
        generation(
            learning, "summary", ModelUsage(input_tokens=10, output_tokens=2, total_tokens=12)
        )
        generation(
            learning, "caption", ModelUsage(input_tokens=30, output_tokens=4, total_tokens=34)
        )
        learning.put(make_artifact("generation-cache-use", {"result_id": preseed.artifact_id}))
        judge_attempt(
            learning,
            partition="training",
            kind="exact",
            outcome=JudgeOutcome(status="scored", score=1),
        )
        for campaign in ("old", "new"):
            judge_attempt(
                learning,
                partition="evaluation",
                campaign=campaign,
                outcome=RetriedJudgeOutcome(
                    status="scored",
                    score=1,
                    may_have_been_sent=True,
                    usage=ModelUsage(input_tokens=5, output_tokens=1, total_tokens=6),
                    transport_attempts=1,
                    usage_incomplete=False,
                ),
            )
        value = report(runtime, learning, anchor=anchor)
        roles = value["roles"]
        assert value["scope_name"] == "store-since-experiment-manifest"
        assert roles["knowledge_generation"]["logical_gateway_calls"] == 1
        assert roles["knowledge_generation"]["cache_hits"] == 1
        assert roles["knowledge_generation"]["known_total_tokens"] == 12
        assert roles["caption"]["known_total_tokens"] == 34
        assert roles["training_judge"]["local_calls"] == 1
        assert roles["training_judge"]["http_attempts"] == 0
        assert roles["evaluation_judge"]["logical_gateway_calls"] == 2
        assert roles["evaluation_judge"]["http_attempts"] == 2
        assert value["totals"]["known_total_tokens"] == 58
        assert value["totals"]["unknown_http_calls"] == 2
        assert value["totals"]["http_attempts"] is None
        assert value["monetary_cost"] is None


def test_actor_retries_preserve_known_attempts_and_partial_token_coverage(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        run = actor(
            runtime,
            RetriedModelOutcome(
                status=ModelStatus.TRANSPORT_ERROR,
                request_may_have_been_sent=True,
                elapsed_ms=1,
                usage=ModelUsage(
                    input_tokens=10,
                    output_tokens=5,
                    total_tokens=15,
                    cached_input_tokens=3,
                    reasoning_output_tokens=2,
                ),
                transport_attempts=3,
                usage_incomplete=True,
            ),
        )
        value = report(runtime, learning, run_ids=(run, uuid4()))
        row = value["roles"]["actor"]
        assert row["logical_gateway_calls"] == 1
        assert row["known_http_attempts"] == row["http_attempts"] == 3
        assert row["known_total_tokens"] == 15 and row["total_tokens"] is None
        assert row["known_cached_input_tokens"] == 3
        assert row["known_reasoning_output_tokens"] == 2
        assert row["unknown_usage_calls"] == 1 and value["missing_runs"] == 1


def test_pending_and_legacy_receipts_cannot_claim_zero_network_or_usage(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        run = actor(runtime, None)
        generation(learning, "critique", pending=True)
        judge_attempt(learning, partition="evaluation", outcome=None)
        judge_attempt(
            learning,
            partition="training",
            outcome=JudgeOutcome(status="transport_error", may_have_been_sent=False),
        )
        value = report(runtime, learning, run_ids=(run,))
        assert value["totals"]["logical_gateway_calls"] == 4
        assert value["totals"]["pending_calls"] == 3
        assert value["totals"]["unknown_http_calls"] == 4
        assert value["totals"]["unknown_usage_calls"] == 4
        assert value["totals"]["http_attempts"] is None
        assert value["totals"]["total_tokens"] is None
        assert value["external_network_calls"] is None


def test_inconsistent_provider_usage_is_not_added_to_known_subtotals(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        generation(learning, "summary", ModelUsage(input_tokens=7, output_tokens=8, total_tokens=2))
        value = report(runtime, learning)
        row = value["roles"]["knowledge_generation"]
        assert row["inconsistent_usage_calls"] == row["unknown_usage_calls"] == 1
        assert row["known_total_tokens"] == row["known_input_tokens"] == 0
        assert row["total_tokens"] is None


def test_repeated_reports_are_read_only_and_do_not_count_report_artifacts(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        generation(learning, "summary", pending=True)
        first = report(runtime, learning)
        learning.put(make_artifact("experiment-report", {"usage": first}))
        before = learning.statistics()
        assert report(runtime, learning) == first
        assert report(runtime, learning) == first
        assert learning.statistics() == before
        assert learning.attempts()[0].outcome_artifact_id is None


def test_fixture_explicitly_has_zero_external_calls_even_with_pending_receipts(
    tmp_path: Path,
) -> None:
    with stores(tmp_path) as (runtime, learning):
        run = actor(runtime, None)
        generation(learning, "caption", pending=True)
        judge_attempt(learning, partition="evaluation", kind="exact", outcome=None)
        value = report(runtime, learning, run_ids=(run,), fixture=True)
        assert value["external_network_calls"] == 0
        assert value["totals"]["http_attempts"] == 0
        assert value["totals"]["total_tokens"] == 0
        assert value["totals"]["local_calls"] == 3
        assert value["totals"]["pending_calls"] == 3


@pytest.mark.parametrize("pending", [False, True])
def test_fixture_actor_does_not_hide_explicit_remote_evaluation_judge(
    tmp_path: Path, pending: bool
) -> None:
    with stores(tmp_path) as (runtime, learning):
        run = actor(runtime, None)
        outcome = (
            None
            if pending
            else RetriedJudgeOutcome(
                status="scored",
                score=1,
                may_have_been_sent=True,
                usage=ModelUsage(input_tokens=8, output_tokens=2, total_tokens=10),
                transport_attempts=2,
                usage_incomplete=False,
            )
        )
        judge_attempt(learning, partition="evaluation", outcome=outcome)
        value = report(runtime, learning, run_ids=(run,), fixture=True)
        assert value["roles"]["actor"]["http_attempts"] == 0
        assert value["roles"]["evaluation_judge"]["local_calls"] == 0
        assert value["external_network_calls"] == (None if pending else 2)
        assert value["totals"]["total_tokens"] == (None if pending else 10)


def test_embedding_audits_use_latest_call_without_cumulative_or_stale_recount(
    tmp_path: Path,
) -> None:
    with stores(tmp_path) as (runtime, learning):
        index_call = {"usage": to_data(ModelUsage(input_tokens=11, total_tokens=11))}
        index_audit = {"identity": "provider/v1", "calls": 10, "attempts": [index_call]}
        learning.put(
            make_artifact(
                "embedding-observation",
                {
                    "embedding_identity": "provider/v1",
                    "status": "succeeded",
                    "gateway_audit": index_audit,
                },
            )
        )
        learning.put(
            make_artifact(
                "retrieval-selection",
                {
                    "retrieval_observation": {
                        "status": "succeeded",
                        "gateway": {
                            "called": True,
                            "gateway_audit": {
                                "identity": "provider/v1",
                                "calls": 11,
                                "attempts": [
                                    {"usage": to_data(ModelUsage(input_tokens=3, total_tokens=3))}
                                ],
                            },
                        },
                    }
                },
            )
        )
        # Local query/index preflight failure can expose the earlier successful call again.
        learning.put(
            make_artifact(
                "retrieval-selection",
                {
                    "retrieval_observation": {
                        "status": "failed",
                        "stage": "query",
                        "gateway": index_audit,
                    }
                },
            )
        )
        learning.put(
            make_artifact(
                "embedding-observation",
                {
                    "embedding_identity": "provider/v1",
                    "status": "call_budget",
                    "gateway_audit": index_audit,
                },
            )
        )
        value = report(runtime, learning)
        row = value["roles"]["embedding"]
        assert row["logical_gateway_calls"] == 4
        assert row["known_total_tokens"] == 14
        assert row["unknown_usage_calls"] == 2
        assert row["unknown_http_calls"] == 4 and row["http_attempts"] is None


def test_maintenance_and_generic_embedding_audit_do_not_double_charge(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        request = learning.put(
            make_artifact("maintenance-embedding-request", {"identity": "provider/v1"})
        )
        learning.put(
            make_artifact(
                "maintenance-embedding-result",
                {
                    "status": "succeeded",
                    "usage": to_data(ModelUsage(input_tokens=9, total_tokens=9)),
                },
                (request.artifact_id,),
            )
        )
        learning.put(
            make_artifact(
                "embedding-observation",
                {
                    "embedding_identity": "provider/v1",
                    "status": "succeeded",
                    "gateway_audit": None,
                },
            )
        )
        value = report(runtime, learning)
        row = value["roles"]["embedding"]
        assert row["logical_gateway_calls"] == 1
        assert row["known_total_tokens"] == 9
        assert row["unattributed_observations"] == 1
        assert row["http_attempts"] is None and row["total_tokens"] is None


def test_cache_reuse_changes_evidence_digest_without_adding_provider_calls(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        saved = generation(
            learning, "caption", ModelUsage(input_tokens=1, output_tokens=2, total_tokens=3)
        )
        first = report(runtime, learning)
        learning.put(make_artifact("generation-cache-use", {"result_id": saved.artifact_id}))
        second = report(runtime, learning)
        assert first["evidence_sha256"] != second["evidence_sha256"]
        assert first["totals"]["logical_gateway_calls"] == second["totals"]["logical_gateway_calls"]
        assert second["roles"]["caption"]["cache_hits"] == 1
        assert second["totals"]["known_total_tokens"] == 3


def test_conflicting_outcomes_fail_instead_of_selecting_a_cheaper_receipt(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        request = generation(learning, "extract", pending=True)
        for count in (3, 8):
            learning.put(
                make_artifact(
                    "generation",
                    {
                        "usage": to_data(
                            ModelUsage(input_tokens=count, output_tokens=0, total_tokens=count)
                        ),
                    },
                    (request.artifact_id,),
                )
            )
        with pytest.raises(ContractError, match="Ambiguous usage"):
            report(runtime, learning)


def test_actual_durable_primary_and_fallback_count_once_across_cached_recomputation(
    tmp_path: Path,
) -> None:
    class RemoteJudge(Judge):
        def __init__(self, outcome: JudgeOutcome, timeout: float) -> None:
            super().__init__(outcome, timeout)
            self.config = JudgeConfig(
                kind="openai-compatible",
                timeout_seconds=timeout,
                model=ModelConfig(
                    base_url="http://127.0.0.1:1/v1",
                    model="mock-judge",
                    api_key_env=None,
                    allow_loopback_http=True,
                ),
            )

    primary = RemoteJudge(
        RetriedJudgeOutcome(
            status="invalid",
            may_have_been_sent=True,
            transport_attempts=2,
            usage_incomplete=True,
            usage=ModelUsage(input_tokens=4, output_tokens=1, total_tokens=5),
        ),
        30,
    )
    fallback = RemoteJudge(
        RetriedJudgeOutcome(
            status="scored",
            score=1,
            may_have_been_sent=True,
            transport_attempts=1,
            usage_incomplete=False,
            usage=ModelUsage(input_tokens=5, output_tokens=2, total_tokens=7),
        ),
        31,
    )
    with case(tmp_path, (primary, fallback)) as saved:
        result = saved.invoke()
        first = report(saved.runtime, saved.learning, run_ids=(saved.run_id,), fixture=True)
        row = first["roles"]["evaluation_judge"]
        assert row["logical_gateway_calls"] == 2 and row["http_attempts"] == 3
        assert row["known_total_tokens"] == 12 and row["unknown_usage_calls"] == 1
        assert row["total_tokens"] is None and first["external_network_calls"] == 3
        assert saved.invoke(allow_calls=False) == result
        assert report(saved.runtime, saved.learning, run_ids=(saved.run_id,), fixture=True) == first
        assert len(primary.calls) == len(fallback.calls) == 1
