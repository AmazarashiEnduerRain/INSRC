"""Read-only accounting of retained evidence, without invented HTTP counts or prices."""

import hashlib
from collections import Counter
from typing import Any
from uuid import UUID

from insrc.adapters.http import PROVIDER_ERROR_CODES
from insrc.domain.codec import ContractError, from_data, require, to_data
from insrc.domain.model_io import ModelOutcome, ModelStatus, ModelUsage
from insrc.durable.storage_support import StoreError
from insrc.durable.store import RuntimeStore
from insrc.experiments.usage_audit import USAGE_AUDIT_PROFILE
from insrc.knowledge.contracts import canonical, digest
from insrc.learning.budget import trustworthy_usage
from insrc.learning.contracts import KnowledgeArtifact, artifact_body
from insrc.learning.store import LearningStore

USAGE_VERSION = "experiment-observed-usage/v1"
RETRY_USAGE_VERSION = "experiment-observed-usage/v2"
AUDIT_USAGE_VERSION = "experiment-observed-usage/v3"
OUTCOME_STATUSES = frozenset(status.value for status in ModelStatus) | {
    "failed",
    "unknown",
    "scored",
    "invalid",
    "unavailable",
}
ROLES = (
    "actor",
    "knowledge_generation",
    "caption",
    "training_judge",
    "evaluation_judge",
    "embedding",
)
OPERATIONS = {
    "actor",
    "extract",
    "merge",
    "refine",
    "decompose",
    "rewrite",
    "adapt",
    "caption",
    "summary",
    "critique",
    "maintenance_incremental",
    "maintenance_reduce",
    "maintenance_refine",
    "assessment",
    "maintenance",
    "index",
    "index-unresolved",
    "query",
    "query-unresolved",
    "embedding",
}


def _source(artifact: KnowledgeArtifact, relation: str) -> dict[str, str]:
    return {
        "store": "learning",
        "kind": artifact.kind,
        "id": artifact.artifact_id,
        "sha256": artifact.artifact_id,
        "relation": relation,
    }


def _sources(
    request: KnowledgeArtifact, outcome: KnowledgeArtifact | None = None
) -> list[dict[str, str]]:
    return [_source(request, "request"), *([_source(outcome, "outcome")] if outcome else [])]


def _reservation(body: dict[str, Any]) -> dict[str, Any] | None:
    values = {name: body.get(name) for name in ("input_bytes", "reserved_output_tokens")}
    if all(value is None for value in values.values()):
        return None
    require(
        all(value is None or type(value) is int and value >= 0 for value in values.values()),
        "Invalid usage reservation evidence",
    )
    return {**values, "reservation_is_billable": False}


class _Ledger:
    def __init__(self, *, versioned: bool = False, audited: bool = False) -> None:
        self.versioned = versioned or audited
        self.audited = audited
        self.call_rows: list[dict[str, Any]] = []
        self.rows: dict[str, dict[str, Any]] = {
            role: {
                "logical_gateway_calls": 0,
                "local_calls": 0,
                "pending_calls": 0,
                "known_http_attempts": 0,
                "unknown_http_calls": 0,
                "unknown_usage_calls": 0,
                "known_input_tokens": 0,
                "known_output_tokens": 0,
                "known_total_tokens": 0,
                "known_cached_input_tokens": 0,
                "known_reasoning_output_tokens": 0,
                "cache_hits": 0,
                "inconsistent_usage_calls": 0,
                "unattributed_observations": 0,
                "operations": Counter(),
                "uncertainty_reasons": Counter(),
            }
            for role in ROLES
        }
        self.seen: set[str] = set()
        self.logical_seen: set[tuple[str, str]] = set()
        self.digest = hashlib.sha256()
        if self.versioned:
            for row in self.rows.values():
                row.update(physical_attempts=0, retry_attempts=0)

    def add(
        self,
        role: str,
        key: str,
        outcome: dict[str, Any] | None,
        *,
        local: bool,
        operation: str,
        pending: bool = False,
        logical_id: str | None = None,
        attempt_index: int = 0,
        source_refs: list[dict[str, str]] | None = None,
        reservation: dict[str, Any] | None = None,
    ) -> None:
        if self.audited:
            self._audited_add(
                role,
                key,
                outcome,
                local=local,
                operation=operation,
                pending=pending,
                logical_id=logical_id,
                attempt_index=attempt_index,
                source_refs=source_refs or [],
                reservation=reservation,
            )
            return
        require(key not in self.seen, "Duplicate usage evidence")
        self.seen.add(key)
        fingerprint: dict[str, Any] = {"role": role, "key": key, "outcome": outcome}
        if self.versioned:
            require(
                type(attempt_index) is int and attempt_index >= 0, "Invalid usage attempt index"
            )
            require(
                logical_id is None or type(logical_id) is str and bool(logical_id),
                "Invalid logical usage identity",
            )
            fingerprint.update(logical_id=logical_id, attempt_index=attempt_index, local=local)
        self.digest.update(canonical(fingerprint).encode())
        row = self.rows[role]
        if self.versioned:
            logical_key = (role, logical_id or key)
            row["logical_gateway_calls"] += logical_key not in self.logical_seen
            self.logical_seen.add(logical_key)
            row["physical_attempts"] += 1
            row["retry_attempts"] += attempt_index > 0
        else:
            row["logical_gateway_calls"] += 1
        row["local_calls"] += local
        row["pending_calls"] += pending
        row["operations"][operation if operation in OPERATIONS else "unrecognized"] += 1
        if local:
            return
        value = outcome or {}
        attempts = value.get("transport_attempts")
        if type(attempts) is int and attempts >= 0:
            row["known_http_attempts"] += attempts
        else:
            row["unknown_http_calls"] += 1
            row["uncertainty_reasons"]["http_attempt_count_not_recorded"] += 1
        raw = value.get("usage")
        usage = from_data(raw, ModelUsage) if raw is not None else ModelUsage()
        if (
            self.versioned
            and value.get("version") == "learning-attempt/v1"
            and value.get("may_have_been_sent") is False
            and not value.get("usage_incomplete")
            and not pending
            and all(
                count is None or count == 0
                for count in (
                    usage.input_tokens,
                    usage.output_tokens,
                    usage.total_tokens,
                    usage.cached_input_tokens,
                    usage.reasoning_output_tokens,
                )
            )
        ):
            return
        if not trustworthy_usage(usage):
            row["inconsistent_usage_calls"] += 1
            row["unknown_usage_calls"] += 1
            row["uncertainty_reasons"]["inconsistent_provider_usage"] += 1
            return
        inconsistent_sent = bool(
            self.versioned
            and value.get("may_have_been_sent") is False
            and any(
                count is not None and count > 0
                for count in (
                    usage.input_tokens,
                    usage.output_tokens,
                    usage.total_tokens,
                    usage.cached_input_tokens,
                    usage.reasoning_output_tokens,
                )
            )
        )
        if inconsistent_sent:
            row["inconsistent_usage_calls"] += 1
            row["uncertainty_reasons"]["positive_usage_on_not_sent_attempt"] += 1
        for field in ("input_tokens", "output_tokens", "total_tokens"):
            count = getattr(usage, field)
            if count is not None:
                row["known_" + field] += count
        row["known_cached_input_tokens"] += usage.cached_input_tokens or 0
        row["known_reasoning_output_tokens"] += usage.reasoning_output_tokens or 0
        fields: tuple[int | None, ...] = (usage.input_tokens, usage.total_tokens)
        if role != "embedding":
            fields += (usage.output_tokens,)
        if (
            any(count is None for count in fields)
            or value.get("usage_incomplete")
            or pending
            or inconsistent_sent
        ):
            row["unknown_usage_calls"] += 1
            row["uncertainty_reasons"]["missing_or_partial_token_usage"] += 1
        if pending:
            row["uncertainty_reasons"]["pending_reservation_not_proof_of_send"] += 1

    def cache_hit(
        self,
        role: str,
        key: str,
        result_id: str,
        *,
        source_refs: list[dict[str, str]] | None = None,
    ) -> None:
        require(key not in self.seen, "Duplicate usage evidence")
        self.seen.add(key)
        self.digest.update(canonical({"role": role, "key": key, "cached": result_id}).encode())
        self.rows[role]["cache_hits"] += 1
        if self.audited:
            row = self._audit_row(role, key, source_refs or [])
            row.update(cache_hit=True, usage_missing_reasons=["cache_reuse"])
            self.call_rows.append(row)

    def unattributed(
        self,
        role: str,
        key: str,
        reason: str,
        *,
        source_refs: list[dict[str, str]] | None = None,
    ) -> None:
        require(key not in self.seen, "Duplicate usage evidence")
        self.seen.add(key)
        self.digest.update(canonical({"role": role, "key": key, "reason": reason}).encode())
        self.rows[role]["unattributed_observations"] += 1
        self.rows[role]["uncertainty_reasons"][reason] += 1
        if self.audited:
            row = self._audit_row(role, key, source_refs or [])
            row.update(
                unattributed=True,
                usage_missing_reasons=[reason],
                transport_missing_reasons=[reason],
                external_usage_unknown=True,
                external_http_unknown=True,
            )
            self.call_rows.append(row)

    @staticmethod
    def _audit_row(role: str, key: str, source_refs: list[dict[str, str]]) -> dict[str, Any]:
        return {
            "evidence_key": key,
            "role": role,
            "operation": None,
            "logical_id": None,
            "attempt_index": None,
            "source_refs": source_refs,
            "reported_usage": None,
            "outcome_status": None,
            "http_status": None,
            "reservation": None,
            "local": False,
            "pending": False,
            "cache_hit": False,
            "unattributed": False,
            "may_have_been_sent": None,
            "transport_attempts": None,
            "usage_incomplete": None,
            "missing_required_fields": [],
            "usage_missing_reasons": [],
            "transport_missing_reasons": [],
            "external_usage_unknown": False,
            "external_http_unknown": False,
        }

    def _audited_add(
        self,
        role: str,
        key: str,
        outcome: dict[str, Any] | None,
        *,
        local: bool,
        operation: str,
        pending: bool,
        logical_id: str | None,
        attempt_index: int,
        source_refs: list[dict[str, str]],
        reservation: dict[str, Any] | None,
    ) -> None:
        require(key not in self.seen, "Duplicate usage evidence")
        require(type(attempt_index) is int and attempt_index >= 0, "Invalid usage attempt index")
        require(
            logical_id is None or type(logical_id) is str and bool(logical_id),
            "Invalid logical usage identity",
        )
        self.seen.add(key)
        summary = self.rows[role]
        logical_key = (role, logical_id or key)
        summary["logical_gateway_calls"] += logical_key not in self.logical_seen
        self.logical_seen.add(logical_key)
        summary["physical_attempts"] += 1
        summary["retry_attempts"] += attempt_index > 0
        summary["local_calls"] += local
        summary["pending_calls"] += pending
        operation = operation if operation in OPERATIONS else "unrecognized"
        summary["operations"][operation] += 1
        value = outcome or {}
        raw = value.get("usage")
        invalid = False
        try:
            usage = from_data(raw, ModelUsage) if raw is not None else ModelUsage()
        except ContractError:
            usage, invalid = ModelUsage(), True
        sent = value.get("request_may_have_been_sent", value.get("may_have_been_sent"))
        sent = sent if type(sent) is bool else None
        attempts = value.get("transport_attempts")
        attempts = attempts if type(attempts) is int and attempts >= 0 else None
        incomplete = value.get("usage_incomplete") is True
        status = value.get("status")
        status = (
            status
            if type(status) is str and status in OUTCOME_STATUSES
            else (None if status is None else "unrecognized")
        )
        http_status = value.get("http_status")
        http_status = (
            http_status if type(http_status) is int and 100 <= http_status <= 599 else None
        )
        fields = (
            ("input_tokens", "total_tokens")
            if role == "embedding"
            else ("input_tokens", "output_tokens", "total_tokens")
        )
        missing = [name for name in fields if getattr(usage, name) is None]
        positive = any(
            getattr(usage, name) not in (None, 0)
            for name in (
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "cached_input_tokens",
                "reasoning_output_tokens",
            )
        )
        row = self._audit_row(role, key, source_refs)
        row.update(
            operation=operation,
            logical_id=logical_id,
            attempt_index=attempt_index,
            reported_usage=to_data(usage) if raw is not None and not invalid else None,
            outcome_status=status,
            http_status=http_status,
            reservation=reservation,
            local=local,
            pending=pending,
            may_have_been_sent=sent,
            transport_attempts=attempts,
            usage_incomplete=value.get("usage_incomplete")
            if type(value.get("usage_incomplete")) is bool
            else None,
            missing_required_fields=missing,
        )
        provider_error_code = value.get("provider_error_code")
        if type(provider_error_code) is str and provider_error_code in PROVIDER_ERROR_CODES:
            row["provider_error_code"] = provider_error_code
        reasons: list[str] = row["usage_missing_reasons"]
        transport_reasons: list[str] = row["transport_missing_reasons"]
        if local:
            # Fixture/model mocks can deliberately report synthetic tokens or HTTP counts.
            # Preserve them above without presenting them as a provider invoice or traffic.
            reasons.append("local_execution_usage_not_provider_invoice")
            if pending:
                reasons.append("missing_outcome_receipt")
            if incomplete:
                reasons.append("prior_attempt_usage_unobserved")
            if invalid or not trustworthy_usage(usage):
                reasons.append("invalid_local_usage_observation")
        else:
            if attempts is None:
                summary["unknown_http_calls"] += 1
                row["external_http_unknown"] = True
                transport_reasons.append("http_attempt_count_not_recorded")
            else:
                summary["known_http_attempts"] += attempts
            safe_not_sent = (
                sent is False
                and not pending
                and not positive
                and not incomplete
                and not invalid
                and (value.get("usage_incomplete") is False or attempts == 0)
            )
            if pending or outcome is None:
                reasons.append("missing_outcome_receipt")
                if pending:
                    reasons.append("pending_reservation_not_proof_of_send")
            if incomplete:
                reasons.append("prior_attempt_usage_unobserved")
            trustworthy = not invalid and trustworthy_usage(usage)
            if not trustworthy:
                reasons.append(
                    "invalid_retained_usage" if invalid else "inconsistent_provider_usage"
                )
                summary["inconsistent_usage_calls"] += 1
            else:
                for name in ("input_tokens", "output_tokens", "total_tokens"):
                    if getattr(usage, name) is not None:
                        summary["known_" + name] += getattr(usage, name)
                summary["known_cached_input_tokens"] += usage.cached_input_tokens or 0
                summary["known_reasoning_output_tokens"] += usage.reasoning_output_tokens or 0
                if sent is False and positive:
                    reasons.append("positive_usage_on_not_sent_attempt")
                    summary["inconsistent_usage_calls"] += 1
                if safe_not_sent:
                    reasons.append("no_request_sent")
                elif sent is False and not positive and not incomplete and not pending:
                    reasons.append("not_sent_prior_usage_not_recorded")
                if missing and not safe_not_sent and outcome is not None:
                    reasons.append(
                        "provider_usage_missing_or_invalid"
                        if len(missing) == len(fields)
                        else "partial_token_usage"
                    )
            row["external_usage_unknown"] = bool(
                not trustworthy
                or incomplete
                or pending
                or outcome is None
                or sent is False
                and positive
                or missing
                and not safe_not_sent
                or "not_sent_prior_usage_not_recorded" in reasons
            )
            summary["unknown_usage_calls"] += row["external_usage_unknown"]
        # A known no-send usage explanation is not token uncertainty merely because
        # the independent HTTP count was not retained.
        if row["external_usage_unknown"]:
            for reason in reasons:
                summary["uncertainty_reasons"][reason] += 1
        if row["external_http_unknown"]:
            for reason in transport_reasons:
                summary["uncertainty_reasons"][reason] += 1
        self.call_rows.append(row)

    def report(self) -> dict[str, Any]:
        totals = {
            name: sum(row[name] for row in self.rows.values())
            for name in self.rows["actor"]
            if name not in {"operations", "uncertainty_reasons"}
        }
        for row in (*self.rows.values(), totals):
            row["http_attempts"] = (
                row["known_http_attempts"]
                if not (row["unknown_http_calls"] or row["unattributed_observations"])
                else None
            )
            for field in ("input_tokens", "output_tokens", "total_tokens"):
                row[field] = (
                    row["known_" + field]
                    if not (row["unknown_usage_calls"] or row["unattributed_observations"])
                    else None
                )
            for key in ("operations", "uncertainty_reasons"):
                if key in row:
                    row[key] = dict(sorted(row[key].items()))
        result: dict[str, Any] = {
            "roles": self.rows,
            "totals": totals,
            "evidence_sha256": self.digest.hexdigest(),
        }
        if self.audited:
            self.call_rows.sort(key=lambda row: row["evidence_key"])
            result.update(call_rows=self.call_rows, evidence_sha256=digest(self.call_rows))
        return result


class _Evidence:
    def __init__(self, artifacts: tuple[KnowledgeArtifact, ...]) -> None:
        self.artifacts = artifacts
        self.by_parent: dict[tuple[str, str], list[KnowledgeArtifact]] = {}
        self.training: dict[tuple[str, str], list[KnowledgeArtifact]] = {}
        for item in artifacts:
            if item.parents and item.kind in {
                "generation",
                "maintenance-embedding-result",
                "evaluation-judge-attempt",
                "durable-embedding-outcome",
            }:
                self.by_parent.setdefault((item.kind, item.parents[0]), []).append(item)
            if item.kind == "training-feedback":
                body = artifact_body(item)
                self.training.setdefault((body["input_id"], body["run_id"]), []).append(item)

    def matching(self, kind: str, parent: str) -> KnowledgeArtifact | None:
        matches = self.by_parent.get((kind, parent), [])
        require(len(matches) <= 1, "Ambiguous usage outcome")
        return matches[0] if matches else None


def _latest(audit: dict[str, Any] | None) -> dict[str, Any] | None:
    attempts = audit.get("attempts") if audit else None
    return attempts[-1] if type(attempts) is list and attempts else None


def _fixture_identity(identity: str) -> bool:
    return identity.startswith(("fixture/", "fixture-", "workflow-fixture-"))


def _durable_embedding_audit(value: object) -> bool:
    return isinstance(value, dict) and value.get("protocol") == "durable-embedding/v1"


def _embedding_usage(
    ledger: _Ledger, evidence: _Evidence, *, fixture: bool, learning: LearningStore
) -> None:
    for item in evidence.artifacts:
        body = artifact_body(item)
        if item.kind == "durable-embedding-attempt":
            result = evidence.matching("durable-embedding-outcome", item.artifact_id)
            ledger.add(
                "embedding",
                item.artifact_id,
                artifact_body(result) if result else None,
                local=fixture or _fixture_identity(body["identity"]),
                operation="maintenance" if body.get("purpose") == "maintenance" else "embedding",
                pending=result is None,
                logical_id=body["logical_id"],
                attempt_index=body["attempt_index"],
                source_refs=_sources(item, result),
                reservation=_reservation(body) if ledger.audited else None,
            )
        elif item.kind == "durable-embedding-cache-use":
            ledger.cache_hit(
                "embedding",
                item.artifact_id,
                canonical(body["source_outcome_ids"]),
                source_refs=[
                    _source(item, "observation"),
                    *(
                        [
                            _source(learning.artifact(key), "cache_source")
                            for key in body["source_outcome_ids"]
                        ]
                        if ledger.audited
                        else []
                    ),
                ],
            )
        elif item.kind == "maintenance-embedding-request":
            result = evidence.matching("maintenance-embedding-result", item.artifact_id)
            ledger.add(
                "embedding",
                item.artifact_id,
                artifact_body(result) if result else None,
                local=fixture or _fixture_identity(body["identity"]),
                operation="maintenance",
                pending=result is None,
                source_refs=_sources(item, result),
                reservation=_reservation(body) if ledger.audited else None,
            )
        elif item.kind == "embedding-observation":
            # Maintenance records the same invocation itself; generic index audit then has no
            # native gateway snapshot. Do not count that second view as another provider call.
            audit = body.get("gateway_audit")
            if _durable_embedding_audit(audit):
                continue
            if audit is None:
                # Generic third-party audit cannot distinguish a maintenance wrapper's
                # duplicate view from an uninstrumented independent invocation.
                if not fixture:
                    ledger.unattributed(
                        "embedding",
                        item.artifact_id,
                        "generic_embedding_observation_may_duplicate_durable_call",
                        source_refs=[_source(item, "observation")],
                    )
                continue
            ledger.add(
                "embedding",
                item.artifact_id,
                _latest(audit) if body.get("status") == "succeeded" else None,
                local=fixture or _fixture_identity(body["embedding_identity"]),
                operation="index" if body.get("status") == "succeeded" else "index-unresolved",
                source_refs=[_source(item, "observation")],
            )
        elif item.kind == "retrieval-selection":
            retrieval = body.get("retrieval_observation") or {}
            gateway = retrieval.get("gateway") or {}
            if _durable_embedding_audit(gateway) or _durable_embedding_audit(
                gateway.get("gateway_audit")
            ):
                continue
            if gateway.get("called") is True:
                audit = gateway.get("gateway_audit")
                ledger.add(
                    "embedding",
                    item.artifact_id,
                    _latest(audit),
                    local=fixture or bool(audit and _fixture_identity(audit.get("identity", ""))),
                    operation="query",
                    source_refs=[_source(item, "observation")],
                )
            elif retrieval.get("status") == "failed" and retrieval.get("stage") == "query":
                # Failed query snapshots are instance-cumulative. The latest attempt may be
                # an earlier successful index call if this query failed its local preflight.
                # Keep one uncertain query observation, without recounting those old tokens.
                ledger.add(
                    "embedding",
                    item.artifact_id,
                    None,
                    local=fixture or _fixture_identity(gateway.get("identity", "")),
                    operation="query-unresolved",
                    source_refs=[_source(item, "observation")],
                )


def experiment_usage(
    runtime: RuntimeStore,
    learning: LearningStore,
    *,
    run_ids: tuple[UUID, ...],
    learning_artifact_ids: tuple[str, ...],
    fixture: bool = False,
    usage_audit_profile: str | None = None,
) -> dict[str, Any]:
    """Account for an explicit owned-store artifact suffix, including abandoned attempts.

    The caller freezes the suffix beginning at the experiment manifest, excluding preseed
    history. All scoring campaigns within that suffix remain included; selecting a later
    score cannot erase earlier spend. No function here repairs or writes journal entries.
    """
    require(
        type(run_ids) is tuple and len(set(run_ids)) == len(run_ids), "Unique usage runs required"
    )
    require(all(type(run) is UUID for run in run_ids), "Usage run IDs required")
    require(
        type(learning_artifact_ids) is tuple
        and len(set(learning_artifact_ids)) == len(learning_artifact_ids),
        "Unique usage artifacts required",
    )
    require(type(fixture) is bool, "Usage fixture flag")
    require(usage_audit_profile in (None, USAGE_AUDIT_PROFILE), "Unsupported usage audit profile")
    audited = usage_audit_profile is not None
    artifacts = tuple(learning.artifact(key) for key in sorted(learning_artifact_ids))
    evidence = _Evidence(artifacts)
    selected = set(learning_artifact_ids)
    versioned = any(
        item.kind
        in {"generation-logical-input", "durable-embedding-scope", "durable-embedding-attempt"}
        or item.kind == "generation-request"
        and "logical_operation_id" in artifact_body(item)
        for item in artifacts
    )
    ledger = _Ledger(versioned=versioned or audited, audited=audited)
    missing_runs = 0
    for run in sorted(run_ids, key=str):
        try:
            state = runtime.state(run, rebuild=True)
        except StoreError as error:
            if error.code != "run_not_found":
                raise
            missing_runs += 1
            continue
        events = tuple(runtime.iter_events(run, through_seq=state.seq)) if audited else ()
        event_by_id = {event.event_id: event for event in events}
        for action in state.actions:
            if action.model_prepared is None and action.model_outcome is None:
                continue
            source_refs: list[dict[str, str]] = []
            if audited:
                ids = [(action.request_event_id, "request")]
                if action.model_prepared_event_id:
                    ids.append((action.model_prepared_event_id, "prepared"))
                outcome_events = [
                    event
                    for event in events
                    if event.fact.action_id == action.action_id
                    and isinstance(event.fact.payload, ModelOutcome)
                ]
                require(
                    len(outcome_events) == int(action.model_outcome is not None),
                    "Actor usage outcome evidence mismatch",
                )
                ids.extend((event.event_id, "outcome") for event in outcome_events)
                source_refs = [
                    {
                        "store": "runtime",
                        "kind": type(event_by_id[event_id].fact.payload).__name__,
                        "id": str(event_id),
                        "sha256": digest(to_data(event_by_id[event_id])),
                        "relation": relation,
                    }
                    for event_id, relation in ids
                ]
            ledger.add(
                "actor",
                f"actor/{run}/{action.action_id}",
                to_data(action.model_outcome) if action.model_outcome else None,
                local=fixture,
                operation="actor",
                pending=action.model_outcome is None,
                source_refs=source_refs,
            )
    for attempt in sorted(learning.attempts(), key=lambda value: str(value.operation_id)):
        if attempt.request_artifact_id not in selected:
            continue
        request_artifact = learning.artifact(attempt.request_artifact_id)
        request = artifact_body(request_artifact)
        result = evidence.matching("generation", attempt.request_artifact_id)
        role = "caption" if request["operation"] == "caption" else "knowledge_generation"
        ledger.add(
            role,
            f"generation/{attempt.operation_id}",
            artifact_body(result) if result else None,
            local=fixture or _fixture_identity(request["model"]),
            operation=request["operation"],
            pending=result is None,
            logical_id=request.get("logical_operation_id"),
            attempt_index=request.get("attempt_index", 0),
            source_refs=_sources(request_artifact, result),
            reservation=_reservation(request) if audited else None,
        )
    for item in artifacts:
        body = artifact_body(item)
        if item.kind == "generation-cache-use":
            cached_body = artifact_body(learning.artifact(body["result_id"]))
            role = "caption" if cached_body["operation"] == "caption" else "knowledge_generation"
            ledger.cache_hit(
                role,
                item.artifact_id,
                body["result_id"],
                source_refs=[
                    _source(item, "observation"),
                    _source(learning.artifact(body["result_id"]), "cache_source"),
                ],
            )
        elif item.kind == "training-assessment-pending":
            source = learning.artifact(item.parents[0])
            source_body = artifact_body(source)
            outcomes = evidence.training.get((source.artifact_id, body["run_id"]), [])
            require(len(outcomes) <= 1, "Ambiguous training usage outcome")
            outcome = artifact_body(outcomes[0])["outcome"] if outcomes else None
            ledger.add(
                "training_judge",
                item.artifact_id,
                outcome,
                local=source_body["judge_config"]["kind"] == "exact",
                operation="assessment",
                pending=not outcomes,
                source_refs=[
                    *_sources(item, outcomes[0] if outcomes else None),
                    _source(source, "request"),
                ],
            )
        elif item.kind == "evaluation-judge-pending":
            attempt_input = learning.artifact(item.parents[0])
            source_body = artifact_body(learning.artifact(attempt_input.parents[0]))
            judge_index = artifact_body(attempt_input)["judge_index"]
            attempt_outcome = evidence.matching(
                "evaluation-judge-attempt", attempt_input.artifact_id
            )
            ledger.add(
                "evaluation_judge",
                item.artifact_id,
                artifact_body(attempt_outcome)["outcome"] if attempt_outcome else None,
                local=source_body["judges"][judge_index]["kind"] == "exact",
                operation="assessment",
                pending=attempt_outcome is None,
                source_refs=[*_sources(item, attempt_outcome), _source(attempt_input, "request")],
            )
    _embedding_usage(ledger, evidence, fixture=fixture, learning=learning)
    observed = ledger.report()
    return {
        "usage_version": AUDIT_USAGE_VERSION
        if audited
        else RETRY_USAGE_VERSION
        if versioned
        else USAGE_VERSION,
        "scope_name": "store-since-experiment-manifest",
        "scope_notice": "Caller-supplied owned-store suffix; includes old and new attempts and scoring campaigns, excludes preseed history.",
        "fixture": fixture,
        "external_network_scope": "observed-model-and-embedding-http",
        "external_network_calls": observed["totals"]["http_attempts"],
        "requested_runs": len(run_ids),
        "missing_runs": missing_runs,
        "source_evidence_count": len(ledger.seen),
        **observed,
        **(
            {
                "usage_audit_profile": USAGE_AUDIT_PROFILE,
                "audit_source_identity": {
                    "runtime_identity": to_data(runtime.identity),
                    "learning_store_id": str(learning.store_id),
                    "requested_run_ids_sha256": digest(sorted(str(run) for run in run_ids)),
                    "contributing_evidence_sha256": observed["evidence_sha256"],
                },
            }
            if audited
            else {}
        ),
        "monetary_cost": None,
        "limitations": [
            "Counters describe retained invocation/reservation evidence, not provider invoices.",
            "Tool service RPCs, dataset fetching and artifact I/O are outside provider-usage totals.",
            "Unknown HTTP counts remain null; may_have_been_sent does not reveal transport attempt count.",
            "Known token subtotals exclude inconsistent reports; missing tokens and retry usage gaps remain explicit.",
            "Cached and reasoning token subtotals overlap input/output tokens; no pricing or cache discount is inferred.",
            "Cached generation uses are counted separately and add no new provider usage.",
            "Unattributed embedding observations may duplicate durable maintenance calls; they are not added as fresh calls.",
            "Failed embedding snapshots can refer to an earlier invocation; their tokens are not reassigned to the failed operation.",
            "Legacy retrieval snapshots may omit calls interrupted before audit persistence; absence is not proof of zero spend.",
            *(
                [
                    "physical_attempts counts durable gateway attempts/reservations, not inferred HTTP sends; legacy transport retries remain in HTTP counters.",
                    "retry_attempts counts explicit learning children with attempt_index greater than zero; logical_gateway_calls deduplicates their logical identity.",
                    "Logical terminal envelopes and durable embedding audit references add no second provider charge.",
                ]
                if versioned or audited
                else []
            ),
            *(
                [
                    "Explicit usage reasons classify retained evidence, not the provider's original cause or invoice.",
                    "Fixture/local reported numbers remain in rows but do not contribute to external HTTP or token totals.",
                    "Reservation output-token caps are admission evidence only and never replace reported usage.",
                    "Legacy not-sent receipts without prior-attempt observability do not prove zero total usage.",
                    "Audit snapshots cover official experiment entry points; standalone workflows do not automatically persist these pages.",
                ]
                if audited
                else []
            ),
        ],
    }
