"""Frozen textual mutation decisions, conservative coverage and atomic publication."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, ClassVar
from uuid import UUID, uuid5

from insrc.domain.codec import ContractError, from_data, require, strict_json, to_data
from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import (
    ActiveCapacity,
    ExpectedTransition,
    ExperienceRevision,
    KnowledgeCommand,
    KnowledgeSnapshot,
    MutationKind,
    MutationReceipt,
    Producer,
    PublicationState,
    SnapshotEntry,
    revision_digest,
)
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import (
    KnowledgeArtifact,
    LearningContract,
    artifact_body,
    make_artifact,
    sha,
)
from insrc.learning.store import LearningStore

VERSION = "text-mutation/v1"


def _label(value: str) -> None:
    require(bool(value.strip()) and len(value.encode()) <= 2048, "Invalid mutation label")


def _fragments(values: tuple[str, ...]) -> None:
    require(len(values) <= 128 and len(set(values)) == len(values), "Fragment limit or duplicate")
    for value in values:
        require(bool(value.strip()) and len(value.encode()) <= 8192, "Invalid coverage fragment")


@dataclass(frozen=True, kw_only=True)
class TextRegressionCase(LearningContract):
    case_id: str
    source_revision_id: UUID
    source_sha256: str
    conditions: tuple[str, ...]
    actions: tuple[str, ...]
    exceptions: tuple[str, ...] = ()
    forbidden_fragments: tuple[str, ...] = ()

    def validate(self) -> None:
        _label(self.case_id)
        sha(self.source_sha256)
        require(
            bool(self.conditions) and bool(self.actions), "Coverage needs conditions and actions"
        )
        for value in (self.conditions, self.actions, self.exceptions, self.forbidden_fragments):
            _fragments(value)


@dataclass(frozen=True, kw_only=True)
class RetirementAuthorization(LearningContract):
    revision_id: UUID
    revision_sha256: str
    evidence_ref: str
    basis: str

    def validate(self) -> None:
        sha(self.revision_sha256)
        _label(self.evidence_ref)
        _label(self.basis)


@dataclass(frozen=True, kw_only=True)
class TextGatePolicy(LearningContract):
    required_fragments: tuple[str, ...] = ()
    regression_cases: tuple[TextRegressionCase, ...] = ()
    preserve_source_lines: bool = True
    retire_authorizations: tuple[RetirementAuthorization, ...] = ()

    def validate(self) -> None:
        _fragments(self.required_fragments)
        require(len(self.regression_cases) <= 128, "Regression case limit")
        require(
            len({x.case_id for x in self.regression_cases}) == len(self.regression_cases),
            "Duplicate case identity",
        )
        require(len(self.retire_authorizations) <= 128, "Retirement authorization limit")
        require(
            len({x.revision_id for x in self.retire_authorizations})
            == len(self.retire_authorizations),
            "Duplicate retirement authorization",
        )


@dataclass(frozen=True, kw_only=True)
class SemanticMaintenanceGate(TextGatePolicy):
    """Opt in to model-proposed Experience rewrites, without a quality guarantee.

    A separate contract keeps the old literal policy's wire identity unchanged.
    Only a bound maintenance merge/refine may use this policy's relaxed coverage.
    """

    schema_version: ClassVar[str] = "insrc.semantic-maintenance-gate/v1"
    preserve_source_lines: bool = False

    def validate(self) -> None:
        super().validate()
        require(not self.preserve_source_lines, "Semantic maintenance rewrites source lines")


@dataclass(frozen=True, kw_only=True)
class ConservativeSemanticGate(TextGatePolicy):
    """An opt-in complete-source-block gate, not general semantic equivalence."""

    schema_version: ClassVar[str] = "insrc.conservative-semantic-gate/v1"
    preserve_source_lines: bool = False
    max_checks: int = 256
    max_input_bytes: int = 4 * 1024 * 1024
    max_model_calls: int = 0
    max_model_tokens: int = 0

    def validate(self) -> None:
        super().validate()
        require(
            self.preserve_source_lines is False, "Conservative gate uses complete source blocks"
        )
        require(
            type(self.max_checks) is int and 1 <= self.max_checks <= 1024,
            "Semantic review check budget",
        )
        require(
            type(self.max_input_bytes) is int and 1 <= self.max_input_bytes <= 64 * 1024 * 1024,
            "Semantic review input budget",
        )
        require(
            type(self.max_model_calls) is int and self.max_model_calls == 0,
            "Deterministic review cannot call a model",
        )
        require(
            type(self.max_model_tokens) is int and self.max_model_tokens == 0,
            "Deterministic review cannot consume model tokens",
        )


def decode_text_gate(value: object) -> TextGatePolicy:
    """Decode either explicit contract; never reinterpret an old literal policy."""
    expected = (
        {
            "SemanticMaintenanceGate": SemanticMaintenanceGate,
            "ConservativeSemanticGate": ConservativeSemanticGate,
        }.get(value.get("type", ""), TextGatePolicy)
        if isinstance(value, dict)
        else TextGatePolicy
    )
    return from_data(value, expected)


@dataclass(frozen=True, kw_only=True)
class MutationProposal(LearningContract):
    action: str
    parent_ids: tuple[UUID, ...]
    reason: str
    text: str | None = None
    replacement_id: UUID | None = None

    def validate(self) -> None:
        require(
            self.action in {"keep", "merge", "refine", "retire", "reject", "defer", "publish"},
            "Invalid textual mutation action",
        )
        require(
            1 <= len(self.parent_ids) <= 128 and len(set(self.parent_ids)) == len(self.parent_ids),
            "Invalid mutation parent set",
        )
        _label(self.reason)
        if self.text is not None:
            require(
                bool(self.text.strip()) and len(self.text.encode()) <= 65536,
                "Invalid mutation text",
            )
        require(
            (self.text is not None) == (self.action in {"merge", "refine"}),
            "Unexpected or missing mutation text",
        )
        require(
            self.replacement_id is None or self.action == "retire",
            "Replacement requires retirement",
        )


def text_gate(
    text: str, sources: tuple[ExperienceRevision, ...], policy: TextGatePolicy
) -> tuple[bool, str]:
    """Literal regression policy, not a claim of semantic equivalence or correctness."""
    if isinstance(policy, (SemanticMaintenanceGate, ConservativeSemanticGate)):
        return False, "semantic_maintenance_context_required"
    return _text_gate(text, sources, policy)


def _text_gate(
    text: str,
    sources: tuple[ExperienceRevision, ...],
    policy: TextGatePolicy,
    *,
    model_rewrite: bool = False,
) -> tuple[bool, str]:
    if not text.strip() or len(text.encode()) > 65536:
        return False, "invalid_output_text"
    if not all(fragment in text for fragment in policy.required_fragments):
        return False, "required_fragment_missing"
    if policy.preserve_source_lines:
        source_lines = {
            line.strip() for source in sources for line in source.text.splitlines() if line.strip()
        }
        output_lines = {line.strip() for line in text.splitlines() if line.strip()}
        if source_lines != output_lines:
            return False, "source_lines_changed"
    for source in sources:
        cases = [
            case
            for case in policy.regression_cases
            if case.source_revision_id == source.revision_id
        ]
        if not model_rewrite and not policy.preserve_source_lines and not cases:
            return False, "source_coverage_unapproved"
        for case in cases:
            if case.source_sha256 != revision_digest(source):
                return False, "regression_source_changed"
            clauses = (*case.conditions, *case.actions, *case.exceptions)
            if not all(fragment in source.text for fragment in clauses):
                return False, "regression_clause_not_in_source"
            if not all(fragment in text for fragment in clauses):
                return False, "regression_clause_missing"
            if any(fragment in text for fragment in case.forbidden_fragments):
                return False, "regression_forbidden_fragment"
    return True, "model_proposed_rewrite_unverified" if model_rewrite else "literal_coverage_passed"


def _check_semantic_maintenance(
    knowledge: KnowledgeStore,
    learning: LearningStore,
    proposal: MutationProposal,
    gate: SemanticMaintenanceGate | ConservativeSemanticGate,
    parents: tuple[str, ...],
) -> None:
    """Bind relaxation to the exact successful model proposal and frozen job.

    This validates provenance and structure, not truth or semantic equivalence.
    Ordinary mutations cannot opt in merely by passing the new policy type.
    """
    require(len(parents) == 2, "Semantic maintenance requires bound model evidence")
    request, generated = (learning.artifact(key) for key in parents)
    require(request.kind == "maintenance-unit-input", "Expected maintenance unit evidence")
    require(generated.kind == "generation", "Expected maintenance model evidence")
    job_manifest = learning.artifact(request.parents[0])
    require(job_manifest.kind == "maintenance-manifest", "Expected fixed maintenance manifest")
    job_input = learning.artifact(job_manifest.parents[0])
    require(
        job_input.kind == "maintenance-input" and artifact_body(job_input)["gate"] == to_data(gate),
        "Semantic maintenance policy differs from frozen job",
    )
    body = artifact_body(request)
    if body["phase"] == "admission":
        prior = learning.artifact(body["reused_unit_id"])
        prior_body = artifact_body(prior)
        require(
            prior.kind == "maintenance-unit"
            and prior_body["generation_id"] == generated.artifact_id
            and prior_body["proposal"] == to_data(proposal),
            "Admission must reuse the exact maintenance proposal",
        )
        request = learning.artifact(prior.parents[0])
        body = artifact_body(request)
        require(request.parents[0] == job_manifest.artifact_id, "Foreign admission proposal")
    phase, inputs = body["phase"], body["inputs"]
    require(phase in {"incremental", "reduce", "refine"}, "Invalid semantic maintenance phase")
    outcome = artifact_body(generated)
    require(
        outcome["status"] == "succeeded" and outcome["operation"] == "maintenance_" + phase,
        "Maintenance model did not produce a successful proposal",
    )
    generation_request = learning.artifact(generated.parents[0])
    generation_body = artifact_body(generation_request)
    require(generation_request.kind == "generation-request", "Expected generation request")
    require(
        generation_body["operation"] == "maintenance_" + phase
        and strict_json(generation_body["inputs_json"]) == inputs,
        "Maintenance generation input changed",
    )
    content = (
        learning.artifact(generation_body["content_id"])
        if "content_id" in generation_body
        else generation_request
    )
    require(request.artifact_id in content.parents, "Unbound maintenance generation")
    raw = strict_json(outcome["text"], 32768)
    require(
        isinstance(raw, dict)
        and set(raw) <= {"action", "parent_ids", "text", "reason", "replacement_id"},
        "Expected maintenance proposal object",
    )
    raw.setdefault("text", None)
    raw.setdefault("replacement_id", None)
    require(
        from_data(
            {**raw, "type": "MutationProposal", "schema_version": MutationProposal.schema_version},
            MutationProposal,
        )
        == proposal,
        "Mutation differs from model proposal",
    )
    items_by_id = {UUID(item["revision_id"]): item for item in inputs["items"]}
    members = {rid: item["text"] for rid, item in items_by_id.items()}
    require(set(proposal.parent_ids) <= set(members), "Proposal outside maintenance group")
    require(
        all(knowledge.revision(rid).text == members[rid] for rid in proposal.parent_ids),
        "Maintenance source text changed",
    )
    modify_keep = (
        phase == "incremental"
        and isinstance(gate, SemanticMaintenanceGate)
        and proposal.action == "keep"
        and len(proposal.parent_ids) == 1
        and inputs.get("candidate_id") is not None
        and proposal.parent_ids[0] == UUID(inputs["candidate_id"])
        and bool(knowledge.revision(proposal.parent_ids[0]).parent_revision_ids)
    )
    require(
        phase == "refine" or proposal.action == "merge" or modify_keep,
        "Refinement requires a library refinement unit",
    )
    if phase == "incremental":
        require(
            UUID(inputs["candidate_id"]) in proposal.parent_ids,
            "Incremental merge omitted candidate",
        )
    if modify_keep:
        ancestors = _unit_non_candidate_ancestors(
            knowledge,
            knowledge.revision(proposal.parent_ids[0]).parent_revision_ids,
            items_by_id,
        )
        require(bool(ancestors), "Modify publication requires published ancestor")
        require(
            all(
                rid in members and knowledge.revision(rid).text == members[rid] for rid in ancestors
            ),
            "Maintenance unit omitted published ancestor",
        )
    elif proposal.action == "merge":
        ancestors = _unit_non_candidate_ancestors(knowledge, proposal.parent_ids, items_by_id)
        require(
            all(
                rid in members and knowledge.revision(rid).text == members[rid] for rid in ancestors
            ),
            "Maintenance unit omitted published ancestor",
        )


def _unit_non_candidate_ancestors(
    knowledge: KnowledgeStore,
    roots: tuple[UUID, ...],
    items_by_id: dict[UUID, dict[str, Any]],
) -> tuple[UUID, ...]:
    """Collect terminal non-candidate ancestors reachable through unit candidates.

    Uses the unit's recorded item states when present so concurrent CAS retirements
    during model execution still proceed to _freeze_plan() for clean stale reporting.
    """
    ancestors: set[UUID] = set()
    visited: set[UUID] = set()
    pending: list[tuple[UUID, frozenset[UUID]]] = [(rid, frozenset()) for rid in roots]
    while pending:
        rid, path = pending.pop()
        require(rid not in path, "Cyclic candidate lineage")
        if rid in visited:
            continue
        visited.add(rid)
        require(len(visited) <= 128, "Candidate closure limit")
        item = items_by_id.get(rid)
        is_candidate = (
            item.get("state") == "candidate"
            if item is not None and "state" in item
            else knowledge.current(rid).state == PublicationState.CANDIDATE
        )
        if is_candidate:
            pending.extend(
                (parent, path | {rid}) for parent in knowledge.revision(rid).parent_revision_ids
            )
        else:
            ancestors.add(rid)
    return tuple(sorted(ancestors, key=str))


def _closure(
    knowledge: KnowledgeStore, direct: tuple[UUID, ...], candidates: set[UUID]
) -> tuple[UUID, ...]:
    consumed: set[UUID] = set()
    pending: list[tuple[UUID, frozenset[UUID]]] = [(rid, frozenset()) for rid in direct]
    while pending:
        rid, path = pending.pop()
        require(rid not in path, "Cyclic candidate lineage")
        if rid in consumed:
            continue
        consumed.add(rid)
        require(len(consumed) <= 128, "Candidate closure limit")
        if rid in candidates:
            pending.extend(
                (parent, path | {rid}) for parent in knowledge.revision(rid).parent_revision_ids
            )
    return tuple(sorted(consumed, key=str))


def _single_identity_chain_leaf(
    knowledge: KnowledgeStore, direct: tuple[ExperienceRevision, ...], candidate_set: set[UUID]
) -> ExperienceRevision | None:
    """Return the unique candidate tip when direct items form one linear same-identity chain."""
    if len(direct) < 2 or len({item.experience_id for item in direct}) != 1:
        return None
    closures = {
        item.revision_id: set(_closure(knowledge, (item.revision_id,), candidate_set))
        for item in direct
    }
    direct_ids = {item.revision_id for item in direct}
    tips = [
        item
        for item in direct
        if item.revision_id in candidate_set
        and not any(
            item.revision_id in closures[other.revision_id]
            for other in direct
            if other.revision_id != item.revision_id
        )
    ]
    if len(tips) == 1 and direct_ids <= closures[tips[0].revision_id]:
        return tips[0]
    return None


def _freeze_plan(
    knowledge: KnowledgeStore,
    proposal: MutationProposal,
    snapshot: KnowledgeSnapshot,
    candidate_ids: tuple[UUID, ...],
    candidate_expected: tuple[ExpectedTransition, ...],
) -> dict[str, object]:
    members = {entry.revision_id: entry for entry in snapshot.entries}
    candidates = set(candidate_ids) - set(members)
    tokens = {entry.revision_id: entry.transition_id for entry in candidate_expected}
    direct = proposal.parent_ids
    # REJECT only transitions direct candidate revisions and never touches parents.
    source_ids = (
        tuple(sorted(set(direct), key=str))
        if proposal.action == "reject"
        else _closure(knowledge, direct, candidates)
    )
    selected = tuple(rid for rid in direct if rid in candidates)
    publication_sources = (
        _closure(knowledge, knowledge.revision(selected[0]).parent_revision_ids, candidates)
        if proposal.action in {"keep", "publish"} and len(selected) == 1
        else source_ids
    )
    required = tuple(
        dict.fromkeys(
            (*source_ids, *((proposal.replacement_id,) if proposal.replacement_id else ()))
        )
    )
    expected = []
    before = []
    for rid in required:
        revision = knowledge.revision(rid)
        current = knowledge.current(rid)
        entry = members.get(rid)
        if entry is not None:
            require(
                revision.experience_id == entry.experience_id
                and revision_digest(revision) == entry.revision_sha256,
                "Snapshot revision mismatch",
            )
            if (
                current.state != PublicationState.PUBLISHED
                or current.transition_id != entry.transition_id
            ):
                return {"status": "stale", "reason": "snapshot_transition_changed"}
            before.append(to_data(entry))
        elif rid in candidates:
            if current.state != PublicationState.CANDIDATE or (
                rid in tokens and current.transition_id != tokens[rid]
            ):
                return {"status": "stale", "reason": "candidate_transition_changed"}
        else:
            return {"status": "stale", "reason": "source_outside_fixed_inputs"}
        expected.append(
            to_data(ExpectedTransition(revision_id=rid, transition_id=current.transition_id))
        )
    return {
        "status": "ready",
        "reason": "inputs_frozen",
        "source_ids": [str(x) for x in source_ids],
        "publication_source_ids": [str(x) for x in publication_sources],
        "expected": expected,
        "before_entries": before,
    }


def _result(
    learning: LearningStore,
    operation_id: UUID,
    plan: KnowledgeArtifact,
    *,
    status: str,
    reason: str,
    revision_id: UUID | None = None,
    receipt: MutationReceipt | None = None,
    knowledge: KnowledgeStore,
) -> KnowledgeArtifact:
    body = artifact_body(plan)
    before = {
        UUID(entry["revision_id"]): from_data(entry, SnapshotEntry)
        for entry in body.get("before_entries", [])
    }
    changed = {item.revision_id: item for item in receipt.transitions} if receipt else {}
    added = [
        rid
        for rid, item in changed.items()
        if item.state == PublicationState.PUBLISHED and rid not in before
    ]
    removed = [
        rid
        for rid, item in changed.items()
        if item.state != PublicationState.PUBLISHED and rid in before
    ]
    entries = [
        SnapshotEntry(
            experience_id=knowledge.revision(rid).experience_id,
            revision_id=rid,
            transition_id=changed[rid].transition_id,
            revision_sha256=revision_digest(knowledge.revision(rid)),
        )
        for rid in added
    ]
    review_fields: dict[str, Any] = {}
    request = learning.artifact(plan.parents[0])
    if (
        request.kind == "text-mutation-input"
        and artifact_body(request)["gate"].get("type") == "ConservativeSemanticGate"
    ):
        review = learning.binding(uuid5(operation_id, "semantic-review/result"))
        review_body = artifact_body(review) if review else {}
        review_fields = {
            "semantic_review_id": review.artifact_id if review else None,
            "semantic_quality_verified": status == "committed"
            and review_body.get("verdict") == "passed"
            and all(
                value == "preserved_exactly" for value in review_body.get("dimensions", {}).values()
            )
            and bool(review_body.get("dimensions")),
            "semantic_verification_scope": "complete-source-block-preservation/v1",
            "source_truth_verified": False,
        }
    artifact = make_artifact(
        "text-mutation",
        {
            "operation_id": str(operation_id),
            "status": status,
            "reason": reason,
            "revision_id": str(revision_id) if revision_id else None,
            "receipt_operation_id": str(receipt.operation_id) if receipt else None,
            "receipt": to_data(receipt) if receipt else None,
            "added_ids": [str(rid) for rid in added],
            "removed_ids": [str(rid) for rid in removed],
            "added_entries": [to_data(entry) for entry in entries],
            "candidate_outcomes": [
                {"revision_id": str(rid), "state": item.state.value}
                for rid, item in changed.items()
                if rid not in before
            ],
            "semantic_quality_verified": False,
            **review_fields,
        },
        (plan.artifact_id,),
    )
    learning.put(artifact)
    return learning.bind(uuid5(operation_id, "text-mutation/result"), artifact.artifact_id)


def _review_material(
    knowledge: KnowledgeStore,
    request: KnowledgeArtifact,
    plan: KnowledgeArtifact,
) -> tuple[
    str,
    tuple[ExperienceRevision, ...],
    tuple[tuple[ExperienceRevision, tuple[ExperienceRevision, ...]], ...],
    str,
]:
    body, frozen = artifact_body(request), artifact_body(plan)
    proposal = from_data(body["proposal"], MutationProposal)
    direct = tuple(knowledge.revision(rid) for rid in proposal.parent_ids)
    candidates = set(UUID(x) for x in body["candidate_ids"]) - {
        UUID(item["revision_id"]) for item in body["snapshot"]["entries"]
    }
    ancestry = tuple(
        (revision, tuple(knowledge.revision(rid) for rid in revision.parent_revision_ids))
        for revision in (knowledge.revision(UUID(x)) for x in frozen["source_ids"])
        if revision.revision_id in candidates and revision.parent_revision_ids
    )
    if proposal.action in {"merge", "refine"}:
        return proposal.text or "", direct, ancestry, "publication"
    if proposal.action in {"keep", "publish"}:
        target = direct[0]
        return (
            target.text,
            tuple(knowledge.revision(rid) for rid in target.parent_revision_ids)
            if target.parent_revision_ids
            else (target,),
            ancestry,
            "publication" if target.parent_revision_ids else "unchanged_add_only",
        )
    if proposal.action == "retire" and proposal.replacement_id is not None:
        return knowledge.revision(proposal.replacement_id).text, direct, ancestry, "replacement"
    return (
        "",
        direct,
        ancestry,
        "authorized_retirement" if proposal.action == "retire" else "candidate_rejection",
    )


def _review(
    knowledge: KnowledgeStore,
    learning: LearningStore,
    operation_id: UUID,
    plan: KnowledgeArtifact,
    gate: ConservativeSemanticGate,
) -> KnowledgeArtifact:
    from insrc.learning.semantic_gate import review, validate_context

    request = learning.artifact(plan.parents[0])
    manifest = validate_context(
        learning, gate, artifact_body(request)["semantic_manifest_id"], request.parents
    )
    text, sources, ancestry, mode = _review_material(knowledge, request, plan)
    return review(learning, operation_id, plan, manifest, gate, text, sources, ancestry, mode=mode)


def _commit(
    knowledge: KnowledgeStore,
    learning: LearningStore,
    operation_id: UUID,
    plan: KnowledgeArtifact,
    command_artifact: KnowledgeArtifact,
) -> KnowledgeArtifact:
    body = artifact_body(command_artifact)
    command = from_data(body["command"], KnowledgeCommand)
    capacity = from_data(body["capacity"], ActiveCapacity) if body["capacity"] is not None else None
    guards = tuple(from_data(item, ExpectedTransition) for item in body["guards"])
    rid = UUID(body["revision_id"]) if body["revision_id"] is not None else None
    request = learning.artifact(plan.parents[0])
    request_body = artifact_body(request)
    if (
        request.kind == "text-mutation-input"
        and request_body["gate"].get("type") == "ConservativeSemanticGate"
    ):
        from insrc.learning.semantic_gate import deadline_reason, validate_context, validate_review

        gate = from_data(request_body["gate"], ConservativeSemanticGate)
        manifest = validate_context(
            learning, gate, request_body["semantic_manifest_id"], request.parents
        )
        review = learning.artifact(body["semantic_review_id"])
        require(
            command_artifact.parents == (plan.artifact_id, review.artifact_id),
            "Unbound publication review",
        )
        text, sources, ancestry, mode = _review_material(knowledge, request, plan)
        validate_review(
            learning, review, operation_id, plan, manifest, gate, text, sources, ancestry, mode
        )
        proposal = from_data(request_body["proposal"], MutationProposal)
        require(
            command.operation_id == uuid5(operation_id, "commit")
            and command.decision_ref == plan.artifact_id
            and command.reason == proposal.reason
            and command.created_at == datetime.fromisoformat(request_body["created_at"]),
            "Publication command differs from reviewed proposal",
        )
        if proposal.action in {"merge", "refine", "keep", "publish"}:
            target_id = (
                uuid5(operation_id, "revision")
                if proposal.action in {"merge", "refine"}
                else proposal.parent_ids[0]
            )
            target = knowledge.revision(target_id)
            require(
                rid == target_id
                and target.text == text
                and command.kind
                == (
                    MutationKind.CONSOLIDATE if target.parent_revision_ids else MutationKind.PUBLISH
                ),
                "Publication target differs from reviewed text",
            )
            if proposal.action in {"merge", "refine"}:
                require(
                    target.parent_revision_ids == proposal.parent_ids,
                    "Publication source parents changed",
                )
            require(
                command.expected[0].revision_id == target_id, "Publication target token changed"
            )
        else:
            require(
                rid is None
                and command.kind
                == (MutationKind.RETIRE if proposal.action == "retire" else MutationKind.REJECT)
                and tuple(item.revision_id for item in command.expected) == proposal.parent_ids,
                "Non-publication command differs from review",
            )
            if proposal.action == "retire" and proposal.replacement_id is None:
                original = knowledge.revision(proposal.parent_ids[0])
                require(
                    any(
                        item.revision_id == original.revision_id
                        and item.revision_sha256 == revision_digest(original)
                        for item in gate.retire_authorizations
                    ),
                    "Retirement authorization missing",
                )
        try:
            knowledge.receipt(command.operation_id)
        except StoreError as error:
            if error.code != "missing_operation":
                raise
            reason = deadline_reason(manifest)
            if reason is not None:
                return _result(
                    learning,
                    operation_id,
                    plan,
                    status="deferred",
                    reason=reason,
                    revision_id=rid,
                    knowledge=knowledge,
                )
    try:
        receipt = knowledge.execute(command, capacity=capacity, guards=guards)
    except StoreError as error:
        if error.code not in {"cas_conflict", "identity_conflict", "active_capacity_exceeded"}:
            raise
        return _result(
            learning,
            operation_id,
            plan,
            status="deferred" if error.code == "active_capacity_exceeded" else "stale",
            reason=error.code,
            revision_id=rid,
            knowledge=knowledge,
        )
    return _result(
        learning,
        operation_id,
        plan,
        status="rejected" if command.kind == MutationKind.REJECT else "committed",
        reason=body["reason"],
        revision_id=rid,
        receipt=receipt,
        knowledge=knowledge,
    )


def apply_mutation(
    knowledge: KnowledgeStore,
    learning: LearningStore,
    operation_id: UUID,
    proposal: MutationProposal,
    *,
    snapshot: KnowledgeSnapshot,
    candidate_ids: tuple[UUID, ...] = (),
    candidate_expected: tuple[ExpectedTransition, ...] = (),
    created_at: datetime,
    gate: TextGatePolicy,
    capacity: ActiveCapacity | None = None,
    parents: tuple[str, ...] = (),
    semantic_manifest_id: str | None = None,
) -> KnowledgeArtifact:
    require(isinstance(operation_id, UUID) and operation_id.int != 0, "Invalid mutation identity")
    require(created_at.utcoffset() is not None, "Timezone-aware mutation timestamp required")
    proposal = from_data(to_data(proposal), MutationProposal)
    gate = decode_text_gate(to_data(gate))
    capacity = from_data(to_data(capacity), ActiveCapacity) if capacity is not None else None
    snapshot = from_data(to_data(snapshot), KnowledgeSnapshot)
    require(
        snapshot.store_id == knowledge.store_id == learning.knowledge_store_id,
        "Foreign mutation library",
    )
    require(
        type(candidate_ids) is tuple
        and len(candidate_ids) <= 128
        and len(set(candidate_ids)) == len(candidate_ids)
        and all(isinstance(rid, UUID) and rid.int for rid in candidate_ids),
        "Invalid candidate set",
    )
    require(
        type(candidate_expected) is tuple
        and len(candidate_expected) <= 128
        and len({x.revision_id for x in candidate_expected}) == len(candidate_expected)
        and all(x.revision_id in candidate_ids for x in candidate_expected),
        "Invalid candidate transitions",
    )
    candidate_ids_only = set(candidate_ids) - {entry.revision_id for entry in snapshot.entries}
    modify_keep_publish = False
    if (
        isinstance(gate, SemanticMaintenanceGate)
        and proposal.action == "keep"
        and len(proposal.parent_ids) == 1
        and proposal.parent_ids[0] in candidate_ids_only
    ):
        try:
            modify_keep_publish = bool(
                knowledge.revision(proposal.parent_ids[0]).parent_revision_ids
            )
        except StoreError as error:
            if error.code != "missing_revision":
                raise
    model_rewrite = isinstance(gate, SemanticMaintenanceGate) and (
        proposal.action in {"merge", "refine"} or modify_keep_publish
    )
    conservative = isinstance(gate, ConservativeSemanticGate)
    if isinstance(gate, ConservativeSemanticGate):
        from insrc.learning.semantic_gate import validate_context

        validate_context(learning, gate, semantic_manifest_id, parents)
        unit = artifact_body(learning.artifact(parents[0]))
        try:
            members = {UUID(item["revision_id"]): item["text"] for item in unit["inputs"]["items"]}
            required = {
                *proposal.parent_ids,
                *((proposal.replacement_id,) if proposal.replacement_id else ()),
            }
            require(required <= set(members), "Semantic proposal outside maintenance unit")
            require(
                all(knowledge.revision(rid).text == members[rid] for rid in required),
                "Semantic maintenance unit source changed",
            )
        except (KeyError, IndexError, TypeError, ValueError):
            raise ContractError("Invalid conservative maintenance unit evidence") from None
    else:
        require(
            semantic_manifest_id is None, "Semantic review context requires its explicit policy"
        )
    if isinstance(gate, (SemanticMaintenanceGate, ConservativeSemanticGate)) and (
        proposal.action in {"merge", "refine"} or modify_keep_publish
    ):
        try:
            _check_semantic_maintenance(knowledge, learning, proposal, gate, parents)
        except (KeyError, IndexError, TypeError, ValueError):
            raise ContractError("Invalid semantic maintenance evidence") from None
    literal_gate = (
        TextGatePolicy(
            required_fragments=gate.required_fragments,
            regression_cases=gate.regression_cases,
            retire_authorizations=gate.retire_authorizations,
        )
        if isinstance(gate, SemanticMaintenanceGate)
        else gate
    )
    request = make_artifact(
        "text-mutation-input",
        {
            "version": VERSION,
            "proposal": to_data(proposal),
            "snapshot": to_data(snapshot),
            "candidate_ids": [str(x) for x in candidate_ids],
            "candidate_expected": [to_data(x) for x in candidate_expected],
            "created_at": created_at.isoformat(),
            "gate": to_data(gate),
            "capacity": to_data(capacity) if capacity is not None else None,
            **({"semantic_manifest_id": semantic_manifest_id} if conservative else {}),
        },
        parents,
    )
    learning.put(request)
    learning.bind(uuid5(operation_id, "text-mutation/input"), request.artifact_id)
    saved = learning.binding(uuid5(operation_id, "text-mutation/result"))
    if saved is not None:
        return saved
    plan = learning.binding(uuid5(operation_id, "text-mutation/plan"))
    frozen: dict[str, Any]
    if plan is None:
        try:
            frozen = _freeze_plan(knowledge, proposal, snapshot, candidate_ids, candidate_expected)
        except ContractError:
            frozen = {"status": "stale", "reason": "invalid_fixed_sources"}
        except StoreError as error:
            if error.code != "missing_revision":
                raise
            frozen = {"status": "stale", "reason": "missing_source_revision"}
        plan = learning.put(make_artifact("text-mutation-plan", frozen, (request.artifact_id,)))
        learning.bind(uuid5(operation_id, "text-mutation/plan"), plan.artifact_id)
    frozen = artifact_body(plan)
    if frozen["status"] != "ready":
        return _result(
            learning,
            operation_id,
            plan,
            status="stale",
            reason=frozen["reason"],
            knowledge=knowledge,
        )
    committed_input = learning.binding(uuid5(operation_id, "text-mutation/command"))
    if committed_input is not None:
        return _commit(knowledge, learning, operation_id, plan, committed_input)
    expected = {
        item.revision_id: item
        for item in (from_data(x, ExpectedTransition) for x in frozen["expected"])
    }
    if any(
        knowledge.current(rid).transition_id != item.transition_id for rid, item in expected.items()
    ):
        return _result(
            learning,
            operation_id,
            plan,
            status="stale",
            reason="frozen_transition_changed",
            knowledge=knowledge,
        )
    sources = tuple(knowledge.revision(UUID(x)) for x in frozen["source_ids"])
    direct = tuple(knowledge.revision(rid) for rid in proposal.parent_ids)
    candidate_set = set(candidate_ids) - {entry.revision_id for entry in snapshot.entries}
    target: ExperienceRevision | None = None
    command: KnowledgeCommand | None = None
    reason = "decision_recorded"
    status = "kept" if proposal.action == "keep" else "deferred"
    action = proposal.action
    selected_candidates = tuple(item for item in direct if item.revision_id in candidate_set)
    if action in {"keep", "publish"} and selected_candidates:
        status = "deferred"
        if len(selected_candidates) != 1 or (conservative and len(direct) != 1):
            reason = "publication_requires_single_candidate"
        else:
            target = selected_candidates[0]
            source_ids = {target.revision_id, *(UUID(x) for x in frozen["publication_source_ids"])}
            sources = tuple(item for item in sources if item.revision_id in source_ids)
            action = "publish"
    elif action == "publish":
        reason = "publication_requires_candidate"
    elif action in {"merge", "refine"}:
        before_ids = {UUID(entry["revision_id"]) for entry in frozen["before_entries"]}
        same_identity_leaf: ExperienceRevision | None = None
        if (action == "merge" and len(direct) < 2) or (action == "refine" and len(direct) != 1):
            reason = "invalid_parent_count"
        elif action == "merge":
            exp_ids = {x.experience_id for x in direct}
            if len(exp_ids) == len(direct):
                if not (before_ids <= set(proposal.parent_ids)):
                    reason = "unreviewed_published_ancestor_in_closure"
            elif len(exp_ids) == 1:
                same_identity_leaf = _single_identity_chain_leaf(knowledge, direct, candidate_set)
                if same_identity_leaf is None:
                    reason = "overlapping_parent_identity"
                elif not (before_ids <= set(proposal.parent_ids)):
                    reason = "unreviewed_published_ancestor_in_closure"
            else:
                reason = "overlapping_parent_identity"
        if reason == "decision_recorded":
            source_refs = tuple(
                dict.fromkeys(ref for item in direct for ref in item.source_event_refs)
            )
            imports = tuple(
                dict.fromkeys(ref for item in direct for ref in item.import_sources)
            )  # 导入来源，兼容XSkill，后续可以考虑删除处理
            if len(source_refs) + len(imports) > 512:
                return _result(
                    learning,
                    operation_id,
                    plan,
                    status="deferred",
                    reason="candidate_source_limit",
                    knowledge=knowledge,
                )
            target = ExperienceRevision(
                experience_id=same_identity_leaf.experience_id
                if same_identity_leaf is not None
                else direct[0].experience_id
                if len(direct) == 1
                else uuid5(operation_id, "experience"),
                revision_id=uuid5(operation_id, "revision"),
                parent_revision_ids=(same_identity_leaf.revision_id,)
                if same_identity_leaf is not None
                else proposal.parent_ids,
                source_event_refs=source_refs,
                import_sources=imports,  # 兼容XSkill处理。后续可以考虑删除
                producer=Producer(kind="text-maintenance", version=VERSION),
                text=proposal.text or "",
                created_at=created_at,
            )
            if not conservative:
                knowledge.execute(
                    KnowledgeCommand(
                        operation_id=uuid5(operation_id, "create"),
                        kind=MutationKind.CREATE,
                        created_at=created_at,
                        decision_ref=plan.artifact_id,
                        reason=proposal.reason,
                        revisions=(target,),
                    )
                )
    if target is not None:
        if isinstance(gate, ConservativeSemanticGate):
            review_body = artifact_body(_review(knowledge, learning, operation_id, plan, gate))
            accepted, reason = review_body["verdict"] == "passed", review_body["reason"]
        else:
            accepted, reason = (
                _text_gate(target.text, sources, gate, model_rewrite=True)
                if model_rewrite
                else text_gate(target.text, sources, literal_gate)
            )
        status = "deferred"
        if accepted:
            if conservative and proposal.action in {"merge", "refine"}:
                knowledge.execute(
                    KnowledgeCommand(
                        operation_id=uuid5(operation_id, "create"),
                        kind=MutationKind.CREATE,
                        created_at=created_at,
                        decision_ref=plan.artifact_id,
                        reason=proposal.reason,
                        revisions=(target,),
                    )
                )
            # A deterministic CREATE receipt freezes the target's original token;
            # existing candidates use the token from the fixed mutation plan.
            target_token = expected.get(target.revision_id)
            if target_token is None:
                created = knowledge.receipt(uuid5(operation_id, "create"))
                target_token = ExpectedTransition(
                    revision_id=target.revision_id,
                    transition_id=created.transitions[0].transition_id,
                )
            closure_ids = {UUID(x) for x in frozen["publication_source_ids"]}
            require(closure_ids <= set(expected), "Unplanned candidate ancestry")
            command = KnowledgeCommand(
                operation_id=uuid5(operation_id, "commit"),
                kind=MutationKind.CONSOLIDATE
                if target.parent_revision_ids
                else MutationKind.PUBLISH,
                created_at=created_at,
                decision_ref=plan.artifact_id,
                reason=proposal.reason,
                expected=(target_token, *(expected[rid] for rid in sorted(closure_ids, key=str))),
            )
    elif action == "reject" and len(direct) == 1 and direct[0].revision_id in candidate_set:
        command = KnowledgeCommand(
            operation_id=uuid5(operation_id, "commit"),
            kind=MutationKind.REJECT,
            created_at=created_at,
            decision_ref=plan.artifact_id,
            reason=proposal.reason,
            expected=(expected[direct[0].revision_id],),
        )
    elif action == "retire" and len(direct) == 1 and direct[0].revision_id not in candidate_set:
        original = direct[0]
        authorized = any(
            item.revision_id == original.revision_id
            and item.revision_sha256 == revision_digest(original)
            for item in gate.retire_authorizations
        )
        if proposal.replacement_id is not None:
            replacement = knowledge.revision(proposal.replacement_id)
            authorized = (
                replacement.revision_id != original.revision_id
                and replacement.revision_id not in candidate_set
                and (
                    artifact_body(_review(knowledge, learning, operation_id, plan, gate))["verdict"]
                    == "passed"
                    if isinstance(gate, ConservativeSemanticGate)
                    else text_gate(replacement.text, (original,), literal_gate)[0]
                )
            )
        if authorized:
            command = KnowledgeCommand(
                operation_id=uuid5(operation_id, "commit"),
                kind=MutationKind.RETIRE,
                created_at=created_at,
                decision_ref=plan.artifact_id,
                reason=proposal.reason,
                expected=(expected[original.revision_id],),
            )
        else:
            reason = "retirement_not_authorized"
    if command is not None:
        review_artifact: KnowledgeArtifact | None = None
        if isinstance(gate, ConservativeSemanticGate):
            review_artifact = _review(knowledge, learning, operation_id, plan, gate)
            review_body = artifact_body(review_artifact)
            if review_body["verdict"] != "passed":
                return _result(
                    learning,
                    operation_id,
                    plan,
                    status="deferred",
                    reason=review_body["reason"],
                    revision_id=target.revision_id if target else None,
                    knowledge=knowledge,
                )
        written = {item.revision_id for item in command.expected}
        guards = tuple(item for rid, item in expected.items() if rid not in written)
        commit_input = learning.put(
            make_artifact(
                "text-mutation-command",
                {
                    "command": to_data(command),
                    "capacity": to_data(capacity) if capacity is not None else None,
                    "guards": [to_data(item) for item in guards],
                    "reason": reason,
                    "revision_id": str(target.revision_id) if target else None,
                    **(
                        {"semantic_review_id": review_artifact.artifact_id}
                        if review_artifact
                        else {}
                    ),
                },
                (plan.artifact_id, *((review_artifact.artifact_id,) if review_artifact else ())),
            )
        )
        learning.bind(uuid5(operation_id, "text-mutation/command"), commit_input.artifact_id)
        return _commit(knowledge, learning, operation_id, plan, commit_input)
    return _result(
        learning,
        operation_id,
        plan,
        status=status,
        reason=reason,
        revision_id=target.revision_id
        if target and not (conservative and proposal.action in {"merge", "refine"})
        else None,
        knowledge=knowledge,
    )


def rollback_mutation(
    knowledge: KnowledgeStore,
    learning: LearningStore,
    operation_id: UUID,
    mutation: KnowledgeArtifact,
    *,
    created_at: datetime,
    reason: str,
    capacity: ActiveCapacity | None = None,
) -> KnowledgeArtifact:
    """Append a CAS rollback of this exact committed unit, under the same capacity gate."""
    require(isinstance(operation_id, UUID) and operation_id.int != 0, "Invalid rollback identity")
    require(created_at.utcoffset() is not None, "Timezone-aware rollback timestamp required")
    _label(reason)
    capacity = from_data(to_data(capacity), ActiveCapacity) if capacity is not None else None
    require(learning.knowledge_store_id == knowledge.store_id, "Foreign rollback library")
    require(
        learning.artifact(mutation.artifact_id) == mutation and mutation.kind == "text-mutation",
        "Unrecorded mutation result",
    )
    body = artifact_body(mutation)
    require(
        learning.binding(uuid5(UUID(body["operation_id"]), "text-mutation/result")) == mutation,
        "Mutation result binding mismatch",
    )
    require(body["receipt_operation_id"] is not None, "Mutation has no commit to roll back")
    receipt = knowledge.receipt(UUID(body["receipt_operation_id"]))
    request = make_artifact(
        "text-mutation-rollback",
        {
            "operation_id": str(operation_id),
            "original_id": body["operation_id"],
            "created_at": created_at.isoformat(),
            "reason": reason,
            "capacity": to_data(capacity) if capacity else None,
        },
        (mutation.artifact_id,),
    )
    learning.put(request)
    learning.bind(uuid5(operation_id, "text-mutation/input"), request.artifact_id)
    saved = learning.binding(uuid5(operation_id, "text-mutation/result"))
    if saved is not None:
        return saved
    before = []
    for item in receipt.transitions:
        if item.state == PublicationState.PUBLISHED:
            rev = knowledge.revision(item.revision_id)
            before.append(
                to_data(
                    SnapshotEntry(
                        experience_id=rev.experience_id,
                        revision_id=rev.revision_id,
                        transition_id=item.transition_id,
                        revision_sha256=revision_digest(rev),
                    )
                )
            )
    plan = learning.put(
        make_artifact("text-mutation-plan", {"before_entries": before}, (request.artifact_id,))
    )
    command = KnowledgeCommand(
        operation_id=uuid5(operation_id, "commit"),
        kind=MutationKind.ROLLBACK,
        created_at=created_at,
        decision_ref=plan.artifact_id,
        reason=reason,
        rollback_operation_id=receipt.operation_id,
        expected=tuple(
            ExpectedTransition(revision_id=item.revision_id, transition_id=item.transition_id)
            for item in receipt.transitions
        ),
    )
    try:
        rolled = knowledge.execute(command, capacity=capacity)
    except StoreError as error:
        if error.code not in {"cas_conflict", "identity_conflict", "active_capacity_exceeded"}:
            raise
        return _result(
            learning,
            operation_id,
            plan,
            status="stale" if error.code != "active_capacity_exceeded" else "deferred",
            reason=error.code,
            knowledge=knowledge,
        )
    return _result(
        learning,
        operation_id,
        plan,
        status="committed",
        reason="rollback_committed",
        receipt=rolled,
        knowledge=knowledge,
    )
