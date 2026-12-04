"""Durable generation accounting: job ownership is separate from hard resource limits."""

import threading
from dataclasses import dataclass
from uuid import UUID, uuid5

from insrc.domain.codec import from_data, require, to_data
from insrc.domain.model_io import ModelUsage
from insrc.learning.contracts import (
    KnowledgeArtifact,
    LearningContract,
    artifact_body,
    make_artifact,
)
from insrc.learning.store import LearningStore

RESERVATIONS = threading.RLock()
MAX_CACHE_USES = 4096


@dataclass(frozen=True, kw_only=True)
class GenerationBudget(LearningContract):
    max_calls: int = 12
    max_input_bytes: int = 2 * 1024 * 1024
    # Compatibility name: settled output plus outstanding/unknown reservations.
    max_reserved_output_tokens: int = 32768
    timeout_seconds: float = 60
    max_local_attempts: int = 64

    def validate(self) -> None:
        require(1 <= self.max_calls <= 256, "Generation call budget")
        require(1 <= self.max_input_bytes <= 64 * 1024 * 1024, "Generation input budget")
        require(1 <= self.max_reserved_output_tokens <= 1048576, "Generation output budget")
        require(0 < self.timeout_seconds <= 300, "Generation timeout budget")
        require(1 <= self.max_local_attempts <= 1024, "Generation local attempt budget")


def trustworthy_usage(usage: ModelUsage) -> bool:
    """Cross-field consistency, not a claim to independently verify provider billing."""
    inp, out, total = usage.input_tokens, usage.output_tokens, usage.total_tokens
    if total is not None:
        if inp is not None and total < inp or out is not None and total < out:
            return False
        if inp is not None and out is not None and inp + out != total:
            return False
    if usage.cached_input_tokens is not None:
        if inp is None or usage.cached_input_tokens > inp:
            return False
    if usage.reasoning_output_tokens is not None:
        if out is None or usage.reasoning_output_tokens > out:
            return False
    return True


class GenerationScope:
    """Immutable scope tree. A budget-less job observes all children without capping them.

    Knowledge and caption are siblings beneath such a job. An explicitly budgeted
    job is the opt-in all-work ceiling; no child resets that ceiling on restart.
    """

    store: LearningStore
    artifact: KnowledgeArtifact
    chain: tuple["GenerationScope", ...]
    scope_id: UUID

    def __init__(
        self,
        store: LearningStore,
        scope_id: UUID,
        budget: GenerationBudget | None = None,
        *,
        category: str = "job",
        parent: "GenerationScope | None" = None,
        local_budget: GenerationBudget | None = None,
    ) -> None:
        require(isinstance(scope_id, UUID) and scope_id.int != 0, "Invalid generation scope")
        require(0 < len(category) <= 64, "Invalid scope category")
        require(parent is None or parent.store is store, "Foreign budget parent")
        ancestors = parent.chain if parent is not None else ()
        require(len(ancestors) < 8, "Generation scope depth limit")
        require(all(item.scope_id != scope_id for item in ancestors), "Cyclic budget scope")
        self.store, self.scope_id, self._budget = store, scope_id, budget
        self.category, self.parent = category, parent
        key = uuid5(scope_id, "generation-budget")
        old = store.binding(key)
        # Existing scopes keep their immutable accounting policy and identity.
        version = artifact_body(old).get("version", 1) if old is not None else 3
        require(type(version) is int and version in {1, 2, 3}, "Unknown budget scope version")
        artifact = make_artifact(
            "generation-budget",
            {
                "version": version,
                "scope_id": str(scope_id),
                "budget": to_data(budget) if budget is not None else None,
                "category": category,
                "local_policy": {
                    "max_local_attempts": local_budget.max_local_attempts,
                    "timeout_seconds": local_budget.timeout_seconds,
                }
                if local_budget is not None
                else None,
                **({"max_cache_uses": MAX_CACHE_USES} if version == 3 else {}),
            },
            (parent.artifact.artifact_id,) if parent else (),
        )
        if old is not None and "version" not in artifact_body(old):
            # Keep v1 scope identities and all their reservations; never reset old spending.
            body = artifact_body(old)
            require(parent is None and budget is not None, "Legacy scope cannot be reparented")
            legacy_budget = dict(body["budget"])
            legacy_budget.setdefault("max_local_attempts", 64)
            require(from_data(legacy_budget, GenerationBudget) == budget, "Legacy budget changed")
            self.artifact = old
        else:
            store.put(artifact)
            self.artifact = store.bind(key, artifact.artifact_id)
        self.chain = (self, *ancestors)

    @property
    def cache_use_limit(self) -> int | None:
        """New scopes isolate cheap reuse from attempts that may call the provider."""
        body = artifact_body(self.artifact)
        return int(body["max_cache_uses"]) if body.get("version") == 3 else None

    @property
    def artifact_ids(self) -> tuple[str, ...]:
        return tuple(item.artifact.artifact_id for item in self.chain)

    def _policy_artifact(self) -> KnowledgeArtifact:
        current = self.artifact
        for item in self.store.artifacts("generation-budget-extension"):
            if artifact_body(item)["scope_artifact_id"] == self.artifact.artifact_id:
                current = item
        return current

    @property
    def budget(self) -> GenerationBudget | None:
        current = self._policy_artifact()
        if current == self.artifact:
            return self._budget
        return from_data(artifact_body(current)["budget"], GenerationBudget)

    def extend_budget(
        self, operation_id: UUID, budget: GenerationBudget, *, reason: str
    ) -> KnowledgeArtifact:
        """Explicit grant only: retain scope identity/spending and every parent's ceiling.

        No retry or resume path calls this method automatically. Observation-only
        jobs cannot be retroactively turned into a hard-limit policy by this API.
        """
        require(isinstance(operation_id, UUID) and operation_id.int != 0, "Invalid budget grant")
        require(bool(reason.strip()) and len(reason.encode()) <= 2048, "Budget grant reason")
        with RESERVATIONS:
            key = uuid5(operation_id, "budget-extension")
            body: dict[str, object] = {
                "operation_id": str(operation_id),
                "scope_artifact_id": self.artifact.artifact_id,
                "budget": to_data(budget),
                "reason": reason,
            }
            old = self.store.binding(key)
            if old is not None:
                require(artifact_body(old) == body, "Budget grant input changed")
                return old
            # Recover a grant committed immediately before its binding without granting twice.
            for item in self.store.artifacts("generation-budget-extension"):
                if artifact_body(item)["operation_id"] == str(operation_id):
                    require(artifact_body(item) == body, "Budget grant input changed")
                    return self.store.bind(key, item.artifact_id)
            current = self.budget
            require(current is not None, "Cannot extend an observation-only budget")
            if current is None:
                raise ValueError("Cannot extend an observation-only budget")
            require(
                budget.max_calls >= current.max_calls
                and budget.max_input_bytes >= current.max_input_bytes
                and budget.max_reserved_output_tokens >= current.max_reserved_output_tokens
                and budget.max_local_attempts >= current.max_local_attempts
                and budget.timeout_seconds == current.timeout_seconds,
                "Budget grants only increase resource ceilings",
            )
            artifact = make_artifact(
                "generation-budget-extension", body, (self._policy_artifact().artifact_id,)
            )
            self.store.put(artifact)
            return self.store.bind(key, artifact.artifact_id)

    def usage(self) -> dict[str, int]:
        """One physical attempt appears once per scope report, never once per alias.

        Parent/child reports overlap intentionally and must not be summed together.
        Input bytes bound serialized task data, not provider input tokens or dollars.
        """
        report = dict.fromkeys(
            (
                "physical_attempts",
                "external_calls",
                "input_bytes",
                "output_tokens",
                "known_input_tokens",
                "known_output_tokens",
                "unknown_usage_attempts",
                "cache_hits",
                "local_attempts",
                "pending_attempts",
                "not_sent_attempts",
                "inconsistent_sent_state_attempts",
            ),
            0,
        )
        scope = self.artifact.artifact_id
        for attempt in self.store.attempts():
            request = self.store.artifact(attempt.request_artifact_id)
            body = artifact_body(request)
            if scope not in body.get(
                "scope_ids", request.parents
            ):  # 此处旧版兼容写法，后续考虑修改
                continue
            result = (
                self.store.artifact(attempt.outcome_artifact_id)
                if attempt.outcome_artifact_id
                else self.store.find("generation", request.artifact_id)
            )
            outcome = artifact_body(result) if result is not None else None
            report["local_attempts"] += 1
            if outcome is not None and outcome["attempt_id"] != str(attempt.operation_id):
                report["cache_hits"] += 1  # Historical v1 cache alias.
                continue
            report["physical_attempts"] += 1
            usage = from_data(outcome["usage"], ModelUsage) if outcome is not None else ModelUsage()
            inconsistent_sent = (
                outcome is not None
                and not outcome["may_have_been_sent"]
                and any(
                    value is not None and value > 0
                    for value in (
                        usage.input_tokens,
                        usage.output_tokens,
                        usage.total_tokens,
                        usage.cached_input_tokens,
                        usage.reasoning_output_tokens,
                    )
                )
            )
            if inconsistent_sent:
                report["inconsistent_sent_state_attempts"] += 1
            if outcome is not None and not outcome["may_have_been_sent"] and not inconsistent_sent:
                report["not_sent_attempts"] += 1
                continue
            report["external_calls"] += 1
            report["input_bytes"] += body["input_bytes"]
            reserved = body["reserved_output_tokens"]
            if outcome is None:
                report["pending_attempts"] += 1
                report["unknown_usage_attempts"] += 1
                report["output_tokens"] += reserved
                continue
            trusted = trustworthy_usage(usage)
            if trusted:
                report["known_input_tokens"] += usage.input_tokens or 0
                report["known_output_tokens"] += usage.output_tokens or 0
            if (
                not trusted
                or usage.input_tokens is None
                or usage.output_tokens is None
                or inconsistent_sent
            ):
                report["unknown_usage_attempts"] += 1
            report["output_tokens"] += (
                usage.output_tokens
                if trusted and usage.output_tokens is not None
                else max(reserved, usage.output_tokens or 0)
            )
        for use in self.store.artifacts("generation-cache-use"):
            if scope in artifact_body(use)["scope_ids"]:
                report["cache_hits"] += 1
                report["local_attempts"] += 1
        report["cache_use_limit"] = self.cache_use_limit or 0
        report["remaining_cache_uses"] = max(0, (self.cache_use_limit or 0) - report["cache_hits"])
        return report
