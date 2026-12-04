"""Per-call accounting stays attributable, bounded and separate from budget holds."""

from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from insrc.domain.codec import ContractError, json_bytes, strict_json, to_data
from insrc.domain.model_io import ModelStatus, ModelUsage, RetriedModelOutcome
from insrc.evaluation.judge import RetriedJudgeOutcome
from insrc.experiments.epoch import ROOT_KEY
from insrc.experiments.manifest import build_manifest
from insrc.experiments.usage import experiment_usage
from insrc.experiments.usage_audit import USAGE_AUDIT_PROFILE, persist_usage_audit
from insrc.knowledge.contracts import digest
from insrc.learning.contracts import KnowledgeArtifact, artifact_body, make_artifact
from insrc.learning.store import LearningStore
from insrc.workflow.config import load_workflow_config
from tests.experiment_helpers import fixture_config, prepared_shard
from tests.test_experiment_usage import actor, judge_attempt, stores

SENSITIVE = "PRIVATE provider response and task contents must not enter usage rows"


def generated(
    learning: LearningStore,
    operation: str = "summary",
    usage: ModelUsage | None = None,
    *,
    pending: bool = False,
    sent: bool = True,
    incomplete: bool = False,
    transport: int | None = 1,
    index: int = 0,
    logical: UUID | None = None,
    output_reservation: int = 4096,
    model: str = "remote-model",
) -> tuple[KnowledgeArtifact, KnowledgeArtifact | None]:
    attempt = uuid4()
    request = learning.put(
        make_artifact(
            "generation-request",
            {
                "operation": operation,
                "model": model,
                "attempt_id": str(attempt),
                "logical_operation_id": str(logical or attempt),
                "attempt_index": index,
                "input_bytes": 8192,
                "reserved_output_tokens": output_reservation,
                "inputs_json": SENSITIVE,
            },
        )
    )
    learning.reserve(attempt, request.artifact_id)
    if pending:
        return request, None
    value: dict[str, Any] = {
        "version": "learning-attempt/v1",
        "operation": operation,
        "model": model,
        "attempt_id": str(attempt),
        "status": "succeeded" if sent else "failed",
        "usage": to_data(usage or ModelUsage()),
        "may_have_been_sent": sent,
        "usage_incomplete": incomplete,
        "text": SENSITIVE,
    }
    if transport is not None:
        value["transport_attempts"] = transport
    result = learning.put(make_artifact("generation", value, (request.artifact_id,)))
    learning.finish(attempt, result.artifact_id)
    return request, result


def embedded(learning: LearningStore, usage: ModelUsage) -> None:
    logical = uuid4()
    source = learning.put(make_artifact("durable-embedding-call", {"logical_id": str(logical)}))
    request = learning.put(
        make_artifact(
            "durable-embedding-attempt",
            {
                "identity": "remote-embedding",
                "logical_id": str(logical),
                "attempt_index": 0,
            },
            (source.artifact_id,),
        )
    )
    learning.put(
        make_artifact(
            "durable-embedding-outcome",
            {
                "usage": to_data(usage),
                "transport_attempts": 1,
                "may_have_been_sent": True,
                "usage_incomplete": False,
                "status": "succeeded",
            },
            (request.artifact_id,),
        )
    )


def usage_report(
    runtime: Any,
    learning: LearningStore,
    *,
    runs: tuple[UUID, ...] = (),
    fixture: bool = False,
    selected: tuple[str, ...] | None = None,
    profile: str | None = USAGE_AUDIT_PROFILE,
) -> dict[str, Any]:
    return experiment_usage(
        runtime,
        learning,
        run_ids=runs,
        learning_artifact_ids=selected
        if selected is not None
        else tuple(item.artifact_id for item in learning.artifacts()),
        fixture=fixture,
        usage_audit_profile=profile,
    )


def manifest(learning: LearningStore, root: Path, *, enabled: bool = True) -> KnowledgeArtifact:
    path = fixture_config(root)
    config = load_workflow_config(path)
    prepared = prepared_shard(root, "prepared", ("one",))
    recipe, _ = build_manifest((prepared,), config)
    frozen = strict_json(recipe.workflow_config_json)
    if enabled:
        frozen["experiment_usage_audit_profile"] = USAGE_AUDIT_PROFILE
    recipe = replace(recipe, workflow_config_json=json_bytes(frozen).decode())
    result = learning.put(make_artifact("experiment-manifest", to_data(recipe)))
    learning.bind(ROOT_KEY, result.artifact_id)
    return result


def audit_rows(learning: LearningStore, value: dict[str, Any]) -> list[dict[str, Any]]:
    audit = value["usage_audit"]
    snapshot = learning.artifact(audit["snapshot_id"])
    state = artifact_body(snapshot)
    assert snapshot.kind == "experiment-usage-audit-snapshot"
    assert state["page_count"] == audit["page_count"]
    assert state["row_count"] == audit["row_count"]
    current = state["tail_page_id"]
    pages: list[KnowledgeArtifact] = []
    while current is not None:
        page = learning.artifact(current)
        assert page.kind == "experiment-usage-audit-page"
        pages.append(page)
        assert page.parents[0] == state["manifest_id"]
        current = page.parents[1] if len(page.parents) == 2 else None
    pages.reverse()
    assert len(pages) == audit["page_count"]
    rows: list[dict[str, Any]] = []
    for index, page in enumerate(pages):
        body = artifact_body(page)
        assert body["page_index"] == index and body["row_offset"] == len(rows)
        assert 0 < len(body["rows"]) <= 128
        assert len(page.body_json.encode()) <= 128 * 1024
        assert body["source_identity"] == state["source_identity"]
        rows.extend(body["rows"])
    assert len(rows) == audit["row_count"]
    assert len({row["evidence_key"] for row in rows}) == len(rows)
    assert digest(rows) == state["rows_sha256"] == audit["rows_sha256"]
    assert (
        digest({key: item for key, item in value.items() if key != "usage_audit"})
        == audit["summary_sha256"]
    )
    assert snapshot.parents == (
        (state["manifest_id"], pages[-1].artifact_id) if pages else (state["manifest_id"],)
    )
    return rows


def test_six_roles_keep_exact_receipts_and_do_not_expose_payloads(tmp_path: Path) -> None:
    count = ModelUsage(input_tokens=20, output_tokens=10, total_tokens=30)
    with stores(tmp_path) as (runtime, learning):
        run = actor(
            runtime,
            RetriedModelOutcome(
                status=ModelStatus.EMPTY,
                request_may_have_been_sent=True,
                elapsed_ms=1,
                usage=count,
                transport_attempts=1,
                usage_incomplete=False,
            ),
        )
        generated(learning, usage=count)
        generated(learning, "caption", count)
        for partition in ("training", "evaluation"):
            judge_attempt(
                learning,
                partition=partition,
                outcome=RetriedJudgeOutcome(
                    status="scored",
                    score=1,
                    may_have_been_sent=True,
                    usage=count,
                    transport_attempts=1,
                    usage_incomplete=False,
                ),
            )
        embedded(learning, ModelUsage(input_tokens=20, total_tokens=20))
        result = usage_report(runtime, learning, runs=(run,))
        rows = result["call_rows"]
        assert {row["role"] for row in rows} == {
            "actor",
            "knowledge_generation",
            "caption",
            "training_judge",
            "evaluation_judge",
            "embedding",
        }
        assert len(rows) == 6 and result["totals"]["known_total_tokens"] == 170
        assert result["totals"]["known_http_attempts"] == 6
        assert result["totals"]["unknown_usage_calls"] == 0
        assert SENSITIVE not in json_bytes(rows).decode()
        for row in rows:
            assert not row["usage_missing_reasons"] and not row["transport_missing_reasons"]
            assert not row["missing_required_fields"]
            assert row["source_refs"]
            assert all(
                set(ref) == {"store", "kind", "id", "sha256", "relation"}
                for ref in row["source_refs"]
            )
            assert {ref["relation"] for ref in row["source_refs"]} >= {"outcome"}
            assert row["reported_usage"]["input_tokens"] == 20
        actor_row = next(row for row in rows if row["role"] == "actor")
        assert all(ref["store"] == "runtime" for ref in actor_row["source_refs"])
        assert actor_row["may_have_been_sent"] is True
        events = {str(event.event_id): event for event in runtime.iter_events(run)}
        for row in rows:
            for ref in row["source_refs"]:
                if ref["store"] == "runtime":
                    assert ref["sha256"] == digest(to_data(events[ref["id"]]))
                else:
                    saved = learning.artifact(ref["id"])
                    assert ref["sha256"] == saved.artifact_id and ref["kind"] == saved.kind


def test_local_synthetic_usage_is_preserved_without_becoming_external_cost(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        generated(learning, usage=ModelUsage(input_tokens=20, output_tokens=10, total_tokens=30))
        value = usage_report(runtime, learning, fixture=True)
        row = value["call_rows"][0]
        assert row["local"] is True
        assert row["reported_usage"] == to_data(
            ModelUsage(input_tokens=20, output_tokens=10, total_tokens=30)
        )
        assert value["totals"]["known_total_tokens"] == value["external_network_calls"] == 0


@pytest.mark.parametrize(
    "usage,incomplete,missing,reason",
    [
        (
            ModelUsage(),
            False,
            {"input_tokens", "output_tokens", "total_tokens"},
            "provider_usage_missing_or_invalid",
        ),
        (
            ModelUsage(input_tokens=7, total_tokens=7),
            False,
            {"output_tokens"},
            "partial_token_usage",
        ),
        (
            ModelUsage(input_tokens=7, output_tokens=2, total_tokens=9),
            True,
            set(),
            "prior_attempt_usage_unobserved",
        ),
    ],
)
def test_missing_partial_and_incomplete_usage_remain_distinct(
    tmp_path: Path, usage: ModelUsage, incomplete: bool, missing: set[str], reason: str
) -> None:
    with stores(tmp_path) as (runtime, learning):
        generated(learning, usage=usage, incomplete=incomplete)
        result = usage_report(runtime, learning)
        row = result["call_rows"][0]
        assert set(row["missing_required_fields"]) == missing
        assert row["usage_incomplete"] is incomplete and row["usage_missing_reasons"] == [reason]
        assert not row["transport_missing_reasons"]
        assert result["totals"]["unknown_usage_calls"] == 1
        assert result["totals"]["known_total_tokens"] == (usage.total_tokens or 0)
        assert result["totals"]["total_tokens"] is None


def test_inconsistent_usage_and_not_sent_conflict_have_different_known_subtotals(
    tmp_path: Path,
) -> None:
    with stores(tmp_path) as (runtime, learning):
        generated(learning, usage=ModelUsage(input_tokens=7, output_tokens=8, total_tokens=2))
        generated(
            learning,
            "caption",
            ModelUsage(input_tokens=20, output_tokens=10, total_tokens=30),
            sent=False,
            transport=0,
        )
        result = usage_report(runtime, learning)
        by_role = {row["role"]: row for row in result["call_rows"]}
        assert by_role["knowledge_generation"]["reported_usage"]["total_tokens"] == 2
        assert by_role["caption"]["reported_usage"]["total_tokens"] == 30
        assert by_role["caption"]["may_have_been_sent"] is False
        assert by_role["caption"]["usage_missing_reasons"] == ["positive_usage_on_not_sent_attempt"]
        assert by_role["knowledge_generation"]["usage_missing_reasons"] == [
            "inconsistent_provider_usage"
        ]
        assert (
            by_role["knowledge_generation"]["usage_missing_reasons"]
            != by_role["caption"]["usage_missing_reasons"]
        )
        assert result["totals"]["inconsistent_usage_calls"] == 2
        assert result["totals"]["unknown_usage_calls"] == 2
        assert result["totals"]["known_total_tokens"] == 30


def test_pending_reservation_is_not_spend_and_known_not_sent_is_not_unknown(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        generated(learning, pending=True, output_reservation=91136)
        generated(learning, "caption", sent=False, transport=0)
        value = usage_report(runtime, learning)
        pending = next(row for row in value["call_rows"] if row["pending"])
        not_sent = next(row for row in value["call_rows"] if not row["pending"])
        assert pending["reservation"] == {
            "input_bytes": 8192,
            "reserved_output_tokens": 91136,
            "reservation_is_billable": False,
        }
        assert pending["reported_usage"] is None and pending["may_have_been_sent"] is None
        assert pending["usage_missing_reasons"] and pending["transport_missing_reasons"]
        assert not_sent["may_have_been_sent"] is False
        assert not_sent["usage_missing_reasons"] == ["no_request_sent"]
        assert not_sent["external_usage_unknown"] is False
        assert value["totals"]["known_total_tokens"] == 0
        assert value["totals"]["unknown_usage_calls"] == 1
        assert value["totals"]["pending_calls"] == 1


def test_cache_refers_to_preseed_without_recounting_and_omission_matches_explicit_none(
    tmp_path: Path,
) -> None:
    with stores(tmp_path) as (runtime, learning):
        _, preseed = generated(
            learning, "caption", ModelUsage(input_tokens=90, output_tokens=10, total_tokens=100)
        )
        assert preseed is not None
        anchor = learning.put(make_artifact("test-usage-boundary", {}))
        generated(learning, usage=ModelUsage(input_tokens=2, output_tokens=1, total_tokens=3))
        learning.put(make_artifact("generation-cache-use", {"result_id": preseed.artifact_id}))
        selected = tuple(item.artifact_id for item in learning.artifacts_since(anchor.artifact_id))
        old = experiment_usage(runtime, learning, run_ids=(), learning_artifact_ids=selected)
        assert json_bytes(old) == json_bytes(
            usage_report(runtime, learning, selected=selected, profile=None)
        )
        assert "call_rows" not in old and "usage_audit" not in old
        new = usage_report(runtime, learning, selected=selected)
        assert new["totals"]["known_total_tokens"] == 3
        cached = next(row for row in new["call_rows"] if row["cache_hit"])
        assert any(
            ref["id"] == preseed.artifact_id and ref["relation"] == "cache_source"
            for ref in cached["source_refs"]
        )
        assert new["roles"]["caption"]["cache_hits"] == 1


def test_persist_refuses_legacy_manifest_before_writing_pages(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        source = manifest(learning, tmp_path, enabled=False)
        before = learning.statistics()
        with pytest.raises(ContractError):
            persist_usage_audit(runtime, learning, manifest_id=source.artifact_id)
        assert learning.statistics() == before


def test_persist_pages_are_bounded_and_reopening_adds_nothing(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        source = manifest(learning, tmp_path)
        for _ in range(259):
            generated(learning, pending=True)
        first = persist_usage_audit(runtime, learning, manifest_id=source.artifact_id)
        rows = audit_rows(learning, first)
        assert len(rows) == 259 and first["usage_audit"]["page_count"] >= 3
        assert "call_rows" not in first and first["totals"]["known_total_tokens"] == 0
        before = learning.statistics()
        assert persist_usage_audit(runtime, learning, manifest_id=source.artifact_id) == first
        assert learning.statistics() == before
        knowledge_id = learning.knowledge_store_id
    from insrc.durable.storage_support import StoreLimits
    from insrc.durable.store import RuntimeStore

    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        LearningStore(tmp_path / "learning", knowledge_id) as learning,
    ):
        before = learning.statistics()
        assert persist_usage_audit(runtime, learning, manifest_id=source.artifact_id) == first
        assert learning.statistics() == before


@pytest.mark.parametrize("kind", ["experiment-usage-audit-page", "experiment-usage-audit-snapshot"])
@pytest.mark.parametrize("after", [False, True])
def test_partial_page_or_snapshot_publication_recovers_idempotently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, after: bool
) -> None:
    with stores(tmp_path) as (runtime, learning):
        source = manifest(learning, tmp_path)
        generated(learning, pending=True)
        original = learning.put
        crashed = False

        def crash(item: KnowledgeArtifact) -> KnowledgeArtifact:
            nonlocal crashed
            if item.kind == kind and not crashed:
                crashed = True
                if after:
                    original(item)
                raise RuntimeError("Interrupted audit publication")
            return original(item)

        monkeypatch.setattr(learning, "put", crash)
        with pytest.raises(RuntimeError, match="Interrupted audit"):
            persist_usage_audit(runtime, learning, manifest_id=source.artifact_id)
        monkeypatch.setattr(learning, "put", original)
        recovered = persist_usage_audit(runtime, learning, manifest_id=source.artifact_id)
        assert len(audit_rows(learning, recovered)) == 1
        assert len(learning.artifacts("experiment-usage-audit-page")) == 1
        assert len(learning.artifacts("experiment-usage-audit-snapshot")) == 1
        before = learning.statistics()
        assert persist_usage_audit(runtime, learning, manifest_id=source.artifact_id) == recovered
        assert learning.statistics() == before


def test_new_source_evidence_gets_new_audit_without_mutating_old_pages(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        source = manifest(learning, tmp_path)
        request, _ = generated(learning, pending=True)
        old = persist_usage_audit(runtime, learning, manifest_id=source.artifact_id)
        old_rows = audit_rows(learning, old)
        old_pages = learning.artifacts("experiment-usage-audit-page")
        operation = UUID(artifact_body(request)["attempt_id"])
        result = learning.put(
            make_artifact(
                "generation",
                {
                    "version": "learning-attempt/v1",
                    "operation": "summary",
                    "status": "succeeded",
                    "attempt_id": str(operation),
                    "usage": to_data(
                        ModelUsage(input_tokens=20, output_tokens=10, total_tokens=30)
                    ),
                    "transport_attempts": 1,
                    "usage_incomplete": False,
                    "may_have_been_sent": True,
                },
                (request.artifact_id,),
            )
        )
        learning.finish(operation, result.artifact_id)
        new = persist_usage_audit(runtime, learning, manifest_id=source.artifact_id)
        assert new["usage_audit"]["snapshot_id"] != old["usage_audit"]["snapshot_id"]
        assert audit_rows(learning, old) == old_rows and old_rows[0]["pending"]
        assert not audit_rows(learning, new)[0]["pending"]
        assert all(learning.artifact(page.artifact_id) == page for page in old_pages)
        # Fixed fixture evidence preserves provider-like synthetic integers without billing them.
        assert audit_rows(learning, new)[0]["reported_usage"]["total_tokens"] == 30
        assert new["totals"]["known_total_tokens"] == 0


def test_unknown_transport_and_actor_or_judge_pending_are_not_counted_as_zero(
    tmp_path: Path,
) -> None:
    with stores(tmp_path) as (runtime, learning):
        run = actor(runtime, None)
        generated(
            learning,
            usage=ModelUsage(input_tokens=20, output_tokens=10, total_tokens=30),
            transport=None,
        )
        judge_attempt(learning, partition="training", outcome=None)
        judge_attempt(learning, partition="evaluation", outcome=None)
        value = usage_report(runtime, learning, runs=(run,))
        assert len(value["call_rows"]) == 4
        assert value["totals"]["pending_calls"] == 3
        assert value["totals"]["known_total_tokens"] == 30
        assert value["totals"]["http_attempts"] is None
        for row in value["call_rows"]:
            assert row["transport_attempts"] is None
            assert row["transport_missing_reasons"]
            if row["pending"]:
                assert row["reported_usage"] is None and row["usage_missing_reasons"]


def test_all_retry_attempts_are_audited_once_under_the_same_logical_identity(
    tmp_path: Path,
) -> None:
    with stores(tmp_path) as (runtime, learning):
        logical = uuid4()
        for index in range(3):
            generated(
                learning,
                usage=ModelUsage(input_tokens=20, output_tokens=10, total_tokens=30),
                logical=logical,
                index=index,
            )
        first = usage_report(runtime, learning)
        assert len(first["call_rows"]) == 3
        assert {row["logical_id"] for row in first["call_rows"]} == {str(logical)}
        assert {row["attempt_index"] for row in first["call_rows"]} == {0, 1, 2}
        assert first["totals"]["logical_gateway_calls"] == 1
        assert first["totals"]["physical_attempts"] == 3
        assert first["totals"]["known_total_tokens"] == 90
        assert usage_report(runtime, learning) == first


def test_empty_bound_scope_is_idempotent_and_never_invents_call_rows(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        source = manifest(learning, tmp_path)
        first = persist_usage_audit(runtime, learning, manifest_id=source.artifact_id)
        assert audit_rows(learning, first) == []
        assert first["usage_audit"]["page_count"] == 0
        assert first["totals"]["logical_gateway_calls"] == 0
        before = learning.statistics()
        learning.put(make_artifact("experiment-report", {"usage": first}, (source.artifact_id,)))
        after_report = learning.statistics()
        assert after_report != before
        assert persist_usage_audit(runtime, learning, manifest_id=source.artifact_id) == first
        assert learning.statistics() == after_report


def test_unbound_or_wrong_source_cannot_become_a_formal_usage_audit(tmp_path: Path) -> None:
    with stores(tmp_path) as (runtime, learning):
        source = manifest(learning, tmp_path)
        fake = learning.put(make_artifact("not-an-experiment", artifact_body(source)))
        altered = artifact_body(source)
        altered["batch_size"] = 1
        unbound = learning.put(make_artifact("experiment-manifest", altered))
        assert unbound.artifact_id != source.artifact_id
        before = learning.statistics()
        for identity in (fake.artifact_id, unbound.artifact_id):
            with pytest.raises(ContractError):
                persist_usage_audit(runtime, learning, manifest_id=identity)
        assert learning.statistics() == before


@pytest.mark.parametrize("profile", ["unknown/v1", "", True])
def test_unknown_usage_profile_is_rejected_before_any_write(tmp_path: Path, profile: Any) -> None:
    with stores(tmp_path) as (runtime, learning):
        before = learning.statistics()
        with pytest.raises(ContractError):
            usage_report(runtime, learning, profile=profile)
        assert learning.statistics() == before


def test_missing_runtime_is_explicit_and_cannot_reuse_another_stores_audit_identity(
    tmp_path: Path,
) -> None:
    from insrc.durable.storage_support import StoreLimits
    from insrc.durable.store import RuntimeStore

    with stores(tmp_path) as (runtime, learning):
        source = manifest(learning, tmp_path)
        run = actor(runtime, None)
        learning.put(
            make_artifact(
                "workflow-input", {"request": {"action": "infer", "operation_id": str(run)}}
            )
        )
        first = persist_usage_audit(runtime, learning, manifest_id=source.artifact_id)
        assert first["requested_runs"] == 1 and first["missing_runs"] == 0
        assert len(audit_rows(learning, first)) == 1
        with RuntimeStore(tmp_path / "different-runtime", StoreLimits.fake()) as foreign:
            second = persist_usage_audit(foreign, learning, manifest_id=source.artifact_id)
            assert second["missing_runs"] == second["requested_runs"] == 1
            assert second["usage_audit"]["snapshot_id"] != first["usage_audit"]["snapshot_id"]
            assert second["audit_source_identity"] != first["audit_source_identity"]
        assert audit_rows(learning, first)[0]["pending"]


def test_second_page_interruption_retains_the_same_first_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with stores(tmp_path) as (runtime, learning):
        source = manifest(learning, tmp_path)
        for _ in range(129):
            generated(learning, pending=True)
        original = learning.put
        pages = 0

        def crash(item: KnowledgeArtifact) -> KnowledgeArtifact:
            nonlocal pages
            if item.kind == "experiment-usage-audit-page":
                pages += 1
                if pages == 2:
                    raise RuntimeError("Second page interrupted")
            return original(item)

        monkeypatch.setattr(learning, "put", crash)
        with pytest.raises(RuntimeError, match="Second page"):
            persist_usage_audit(runtime, learning, manifest_id=source.artifact_id)
        prefix = learning.artifacts("experiment-usage-audit-page")
        assert len(prefix) == 1
        monkeypatch.setattr(learning, "put", original)
        recovered = persist_usage_audit(runtime, learning, manifest_id=source.artifact_id)
        assert len(audit_rows(learning, recovered)) == 129
        assert learning.artifact(prefix[0].artifact_id) == prefix[0]
        assert (
            len(learning.artifacts("experiment-usage-audit-page"))
            == recovered["usage_audit"]["page_count"]
        )


@pytest.mark.parametrize("case", ["missing", "invalid", "zero"])
def test_missing_legacy_telemetry_or_invalid_retained_usage_never_becomes_zero(
    tmp_path: Path, case: str
) -> None:
    with stores(tmp_path) as (runtime, learning):
        request, _ = generated(learning, pending=True)
        operation = UUID(artifact_body(request)["attempt_id"])
        raw = (
            {"unexpected_provider_payload": SENSITIVE}
            if case == "invalid"
            else to_data(ModelUsage(input_tokens=0, output_tokens=0, total_tokens=0))
            if case == "zero"
            else to_data(ModelUsage())
        )
        outcome = learning.put(
            make_artifact(
                "generation",
                {
                    "operation": "summary",
                    "status": SENSITIVE if case == "invalid" else "failed",
                    "http_status": "403" if case == "invalid" else 403,
                    "usage": raw,
                    "may_have_been_sent": False,
                },
                (request.artifact_id,),
            )
        )
        learning.finish(operation, outcome.artifact_id)
        value = usage_report(runtime, learning)
        row = value["call_rows"][0]
        expected = (
            "invalid_retained_usage" if case == "invalid" else "not_sent_prior_usage_not_recorded"
        )
        assert expected in row["usage_missing_reasons"]
        assert row["usage_incomplete"] is None
        assert row["outcome_status"] == ("unrecognized" if case == "invalid" else "failed")
        assert row["http_status"] == (None if case == "invalid" else 403)
        assert row["transport_missing_reasons"] == ["http_attempt_count_not_recorded"]
        assert value["totals"]["known_total_tokens"] == 0
        assert value["totals"]["total_tokens"] is value["totals"]["http_attempts"] is None
        assert row["external_usage_unknown"] and row["external_http_unknown"]
        assert SENSITIVE not in json_bytes(value).decode()


def test_known_not_sent_with_unknown_http_count_does_not_invent_token_uncertainty(
    tmp_path: Path,
) -> None:
    with stores(tmp_path) as (runtime, learning):
        generated(learning, sent=False, transport=None, incomplete=False)
        value = usage_report(runtime, learning)
        row = value["call_rows"][0]
        assert row["usage_missing_reasons"] == ["no_request_sent"]
        assert row["transport_missing_reasons"] == ["http_attempt_count_not_recorded"]
        assert row["external_http_unknown"] and not row["external_usage_unknown"]
        assert value["totals"]["total_tokens"] == 0
        assert value["totals"]["http_attempts"] is None
        assert value["roles"]["knowledge_generation"]["uncertainty_reasons"] == {
            "http_attempt_count_not_recorded": 1
        }
