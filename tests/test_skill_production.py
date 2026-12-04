"""Independent trajectory-based Skill production, publication gates and recovery."""

import asyncio
import hashlib
import sqlite3
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest

from insrc.adapters.fakes import SumModel
from insrc.adapters.openai_compatible import ModelConfig
from insrc.demo import demo_context
from insrc.domain.codec import ContractError, strict_json, to_data
from insrc.domain.model_io import ModelUsage
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreError, StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.knowledge.contracts import canonical
from insrc.learning.contracts import KnowledgeArtifact, make_artifact
from insrc.learning.generation import (
    GenerationBudget,
    OpenAITextGateway,
    TextExecutor,
    TextReply,
)
from insrc.learning.production import (
    SkillPolicy,
    export_skill,
    produce_skill,
    publish_production,
    valid_sop,
)
from insrc.learning.runtime import freeze_trajectory
from insrc.learning.skills import SkillRevision
from insrc.learning.store import LearningStore
from tests.test_skill_store import candidate as store_candidate
from tests.test_skill_store import publish as store_publish

NOW = datetime(2026, 10, 25, tzinfo=UTC)
SOP = "# Workflow\nInspect evidence KEEP_CONDITION.\n# Checks\nVerify the tool result.\n# Failure cases\nStop on conflicting evidence KEEP_EXCEPTION."


class RecordingGateway:
    identity = "production-test/v1"
    max_output_tokens = 128

    def __init__(
        self,
        replies: dict[str, TextReply] | None = None,
        callback: Callable[[str], None] | None = None,
    ) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.replies = replies or {}
        self.callback = callback

    async def generate(self, operation: str, inputs_json: str) -> TextReply:
        self.calls.append((operation, strict_json(inputs_json)))
        if self.callback is not None:
            self.callback(operation)
        return self.replies.get(operation, TextReply(status="succeeded", text=SOP))


@pytest.fixture
def trajectory(tmp_path: Path) -> KnowledgeArtifact:
    async def create() -> KnowledgeArtifact:
        with RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime:
            context = demo_context()
            await DurableRollout(context, runtime, SumModel(), DurableFakeTools(runtime)).run()
            return freeze_trajectory(runtime, context.run_id)

    return asyncio.run(create())


def produce(
    store: LearningStore,
    gateway: RecordingGateway,
    trajectory_ids: tuple[str, ...],
    *,
    operation_id: UUID | None = None,
    scope_id: UUID | None = None,
    policy: SkillPolicy | None = None,
) -> KnowledgeArtifact:
    executor = TextExecutor(store, gateway, scope_id or uuid4())
    return asyncio.run(
        produce_skill(
            store, executor, operation_id or uuid4(), trajectory_ids, created_at=NOW, policy=policy
        )
    )


def publish_result(store: LearningStore, result: KnowledgeArtifact) -> SkillRevision:
    publish_production(
        store,
        result,
        operation_id=uuid4(),
        created_at=NOW,
        decision_ref="explicit-synthetic-review/v1",
        reason="Approved test fixture only",
    )
    published = store.published()
    assert published is not None
    return published


def test_formal_trajectory_produces_skill_without_experience_library(
    tmp_path: Path, trajectory: KnowledgeArtifact
) -> None:
    gateway = RecordingGateway()
    with LearningStore(tmp_path / "learning", uuid4()) as store:
        store.put(trajectory)
        result = produce(
            store, gateway, (trajectory.artifact_id,), policy=SkillPolicy(refine_enabled=False)
        )
        body = strict_json(result.body_json)
        assert body["status"] == "candidate"
        assert body["experience_refs"] == []
        assert store.published() is None
        assert [operation for operation, _ in gateway.calls] == ["extract", "merge"]
        extraction = gateway.calls[0][1]
        assert set(extraction) == {"sample_id", "task_identity", "trajectories"}
        assert extraction["sample_id"] == demo_context().external_task_id
        assert len(extraction["trajectories"]) == 1
        assert extraction["trajectories"][0]["run_id"] == str(demo_context().run_id)
        assert extraction["trajectories"][0]["final_commit_event_id"]
        assert "ground_truth" not in canonical(extraction)
        published = publish_result(store, result)
        assert published.trajectory_ids == (trajectory.artifact_id,)
        assert published.experience_refs == ()
        assert len(published.sop_ids) == 1
        binding = store.binding()
        assert binding is not None
        text, manifest = export_skill(store, binding)
        assert text == SOP
        assert strict_json(manifest)["binding"] == to_data(binding)
        assert (
            strict_json(manifest)["text_sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
        )
    assert not (tmp_path / "knowledge.sqlite").exists()


@pytest.mark.parametrize(
    ("policy", "refined"),
    [
        (SkillPolicy(refine_min_words=len(SOP.split())), True),
        (SkillPolicy(refine_min_words=len(SOP.split()) + 1), False),
        (SkillPolicy(final_batch=True, refine_min_words=10000), True),
        (SkillPolicy(force_refine=True, refine_min_words=10000), True),
        (SkillPolicy(refine_enabled=False, final_batch=True), False),
    ],
    ids=["equal-threshold", "below-threshold", "last-batch", "forced", "disabled"],
)
def test_refine_triggers_and_merge_intermediate_are_preserved(
    tmp_path: Path, trajectory: KnowledgeArtifact, policy: SkillPolicy, refined: bool
) -> None:
    gateway = RecordingGateway()
    with LearningStore(tmp_path / "learning", uuid4()) as store:
        store.put(trajectory)
        result = produce(store, gateway, (trajectory.artifact_id,), policy=policy)
        body = strict_json(result.body_json)
        assert body["status"] == "candidate" and body["refine_triggered"] is refined
        assert [operation for operation, _ in gateway.calls] == ["extract", "merge"] + (
            ["refine"] if refined else []
        )
        validation = store.artifact(body["validation_id"])
        generated = [
            store.artifact(parent)
            for parent in validation.parents
            if store.artifact(parent).kind == "generation"
        ]
        assert [strict_json(item.body_json)["operation"] for item in generated] == [
            "extract",
            "merge",
        ] + (["refine"] if refined else [])
        if refined:
            request = store.artifact(generated[-1].parents[0])
            content = store.artifact(strict_json(request.body_json)["content_id"])
            assert generated[-2].artifact_id in content.parents


@pytest.mark.parametrize("has_head", [False, True])
@pytest.mark.parametrize("force", [False, True])
def test_no_new_sop_can_refine_existing_head_but_never_calls_empty_document(
    tmp_path: Path, has_head: bool, force: bool
) -> None:
    gateway = RecordingGateway()
    with LearningStore(tmp_path, uuid4()) as store:
        prior = store_candidate(store, "existing") if has_head else None
        if prior is not None:
            store_publish(store, prior)
        result = produce(
            store, gateway, (), policy=SkillPolicy(force_refine=force, refine_min_words=10000)
        )
        body = strict_json(result.body_json)
        assert [operation for operation, _ in gateway.calls] == (
            ["refine"] if has_head and force else []
        )
        assert body["status"] == ("candidate" if has_head and force else "unchanged")
        assert store.published() == prior
        if has_head and force:
            revision = store.revision(UUID(body["revision_id"]))
            assert revision.parent_revision_id == prior.revision_id if prior else False
            assert revision.sop_ids == revision.trajectory_ids == ()


@pytest.mark.parametrize("stage", ["extract", "merge", "refine"])
@pytest.mark.parametrize("failure", ["failed", "structure", "coverage"])
def test_failed_generation_or_gate_retains_published_head(
    tmp_path: Path, trajectory: KnowledgeArtifact, stage: str, failure: str
) -> None:
    if failure == "failed":
        reply = TextReply(status="failed", error_code="invalid_response")
    elif failure == "structure":
        reply = TextReply(status="succeeded", text="A nonempty sentence is not a workflow.")
    else:
        reply = TextReply(status="succeeded", text=SOP.replace("KEEP_EXCEPTION", "lost"))
    gateway = RecordingGateway({stage: reply})
    with LearningStore(tmp_path / "learning", uuid4()) as store:
        store.put(trajectory)
        prior = store_candidate(store, "existing")
        store_publish(store, prior)
        before = store.binding()
        result = produce(
            store,
            gateway,
            (trajectory.artifact_id,),
            policy=SkillPolicy(
                force_refine=True, required_fragments=("KEEP_CONDITION", "KEEP_EXCEPTION")
            ),
        )
        body = strict_json(result.body_json)
        # Single-task SOPs may omit a global required fragment; the merged/refined output must retain it.
        accepted = stage == "extract" and failure == "coverage"
        assert body["status"] == ("candidate" if accepted else "failed")
        assert store.binding() == before
        assert store.published() == prior
        if not accepted:
            assert store.statistics()["revisions"] == 1
            with pytest.raises(ContractError):
                publish_result(store, result)


@pytest.mark.parametrize(
    "text",
    [
        "Mentioned headings: # Workflow # Checks # Failure cases",
        "# Workflow\n# Checks\n# Failure cases\n",
        "```markdown\n" + SOP + "\n```",
    ],
    ids=["inline-heading-words", "empty-sections", "headings-inside-code"],
)
def test_structure_gate_requires_actual_nonempty_sections(text: str) -> None:
    assert not valid_sop(text)


def test_false_trajectory_label_is_rejected_before_generation(tmp_path: Path) -> None:
    gateway = RecordingGateway()
    with LearningStore(tmp_path, uuid4()) as store:
        forged = store.put(make_artifact("trajectory", {"text": "not a formal runtime trajectory"}))
        with pytest.raises(ContractError):
            produce(store, gateway, (forged.artifact_id,))
        assert not gateway.calls


def test_parent_changed_during_generation_is_rejected_by_publication_cas(
    tmp_path: Path, trajectory: KnowledgeArtifact
) -> None:
    with LearningStore(tmp_path / "learning", uuid4()) as store:
        store.put(trajectory)
        prior = store_candidate(store, "prior")
        store_publish(store, prior)
        independent = store_candidate(store, "independent", prior)

        def supersede(operation: str) -> None:
            if operation == "extract":
                store_publish(store, independent)

        result = produce(
            store,
            RecordingGateway(callback=supersede),
            (trajectory.artifact_id,),
            policy=SkillPolicy(refine_enabled=False),
        )
        assert strict_json(result.body_json)["status"] == "candidate"
        with pytest.raises(StoreError, match="^cas_conflict$"):
            publish_result(store, result)
        assert store.published() == independent


def test_publication_rejects_result_identity_or_validation_substitution(
    tmp_path: Path, trajectory: KnowledgeArtifact
) -> None:
    gateway = RecordingGateway()
    with LearningStore(tmp_path / "learning", uuid4()) as store:
        store.put(trajectory)
        result = produce(
            store, gateway, (trajectory.artifact_id,), policy=SkillPolicy(refine_enabled=False)
        )
        body = strict_json(result.body_json)
        body["revision_id"] = str(uuid4())
        forged = store.put(make_artifact("skill-production", body, result.parents))
        with pytest.raises((ContractError, StoreError)):
            publish_result(store, forged)
        assert store.published() is None


def test_completed_production_reopen_uses_saved_result_and_never_calls_model(
    tmp_path: Path, trajectory: KnowledgeArtifact
) -> None:
    root = tmp_path / "learning"
    operation, scope = uuid4(), uuid4()
    policy = SkillPolicy(final_batch=True)
    first_gateway = RecordingGateway()
    with LearningStore(root, uuid4()) as store:
        store.put(trajectory)
        result = produce(
            store,
            first_gateway,
            (trajectory.artifact_id,),
            operation_id=operation,
            scope_id=scope,
            policy=policy,
        )
        first_count = store.statistics()["entries"]
    recovered_gateway = RecordingGateway()
    with LearningStore(root) as reopened:
        assert (
            produce(
                reopened,
                recovered_gateway,
                (trajectory.artifact_id,),
                operation_id=operation,
                scope_id=scope,
                policy=policy,
            )
            == result
        )
        assert reopened.statistics()["entries"] == first_count
        assert not recovered_gateway.calls
        with pytest.raises(StoreError, match="^binding_conflict$"):
            produce(
                reopened,
                recovered_gateway,
                (trajectory.artifact_id,),
                operation_id=operation,
                scope_id=scope,
                policy=replace(policy, refine_enabled=False),
            )


def test_committed_candidate_before_result_failure_resumes_without_generation(
    tmp_path: Path, trajectory: KnowledgeArtifact
) -> None:
    root = tmp_path / "learning"
    operation, scope = uuid4(), uuid4()
    policy = SkillPolicy(refine_enabled=False)
    armed = True

    def crash_after_candidate(point: str) -> None:
        nonlocal armed
        if point != "after_commit" or not armed:
            return
        with sqlite3.connect(root / "learning.sqlite") as connection:
            raw = connection.execute(
                "SELECT body FROM journal ORDER BY sequence DESC LIMIT 1"
            ).fetchone()[0]
        record = strict_json(raw)
        if record["kind"] == "skill":
            armed = False
            raise RuntimeError("candidate committed before result binding")

    gateway = RecordingGateway()
    with LearningStore(root, uuid4(), fault_hook=crash_after_candidate) as store:
        store.put(trajectory)
        with pytest.raises(RuntimeError, match="candidate committed"):
            produce(
                store,
                gateway,
                (trajectory.artifact_id,),
                operation_id=operation,
                scope_id=scope,
                policy=policy,
            )
    assert [kind for kind, _ in gateway.calls] == ["extract", "merge"]
    recovery_gateway = RecordingGateway()
    with LearningStore(root) as recovered:
        result = produce(
            recovered,
            recovery_gateway,
            (trajectory.artifact_id,),
            operation_id=operation,
            scope_id=scope,
            policy=policy,
        )
        assert strict_json(result.body_json)["status"] == "candidate"
        assert recovered.statistics()["revisions"] == 1
        assert not recovery_gateway.calls


class AbruptGeneration(BaseException):
    pass


def test_uncertain_started_request_cannot_be_automatically_resent(tmp_path: Path) -> None:
    class CrashingGateway(RecordingGateway):
        async def generate(self, operation: str, inputs_json: str) -> TextReply:
            self.calls.append((operation, strict_json(inputs_json)))
            raise AbruptGeneration

    scope, operation = uuid4(), uuid4()
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = CrashingGateway()
        executor = TextExecutor(store, gateway, scope)

        async def interrupt() -> None:
            with pytest.raises(AbruptGeneration):
                await executor.run(operation, "extract", {"input": "fixture"})

        asyncio.run(interrupt())
        attempt = store.attempt(operation)
        assert attempt is not None and attempt.outcome_artifact_id is None
    recovered_gateway = RecordingGateway()
    with LearningStore(tmp_path) as reopened:
        executor = TextExecutor(reopened, recovered_gateway, scope)
        with pytest.raises(StoreError, match="^generation_in_progress_or_interrupted$"):
            asyncio.run(executor.run(operation, "extract", {"input": "fixture"}))
        assert not recovered_gateway.calls


def test_late_success_after_suppressed_timeout_is_not_success(tmp_path: Path) -> None:
    class SuppressingGateway(RecordingGateway):
        async def generate(self, operation: str, inputs_json: str) -> TextReply:
            self.calls.append((operation, strict_json(inputs_json)))
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                return TextReply(
                    status="succeeded",
                    text=SOP,
                    may_have_been_sent=True,
                    usage=ModelUsage(input_tokens=7, output_tokens=11, total_tokens=18),
                )
            return TextReply(status="succeeded", text=SOP, may_have_been_sent=True)

    with LearningStore(tmp_path, uuid4()) as store:
        gateway = SuppressingGateway()
        executor = TextExecutor(store, gateway, uuid4(), GenerationBudget(timeout_seconds=0.01))
        result = asyncio.run(executor.run(uuid4(), "extract", {"input": "fixture"}))
        body = strict_json(result.body_json)
        assert body["status"] == "unknown" and body["error_code"] == "timeout"
        assert body["text"] == ""
        assert body["usage"]["total_tokens"] == 18
        assert type(body["elapsed_ms"]) is int and body["elapsed_ms"] >= 0


def test_external_cancellation_is_durable_and_never_reissued(tmp_path: Path) -> None:
    async def scenario(store: LearningStore) -> None:
        entered = asyncio.Event()

        class BlockingGateway(RecordingGateway):
            async def generate(self, operation: str, inputs_json: str) -> TextReply:
                self.calls.append((operation, strict_json(inputs_json)))
                entered.set()
                await asyncio.Event().wait()
                raise AssertionError("unreachable")

        gateway = BlockingGateway()
        executor = TextExecutor(store, gateway, uuid4())
        operation = uuid4()
        task = asyncio.create_task(executor.run(operation, "extract", {"input": "fixture"}))
        await asyncio.wait_for(entered.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        attempt = store.attempt(operation)
        assert attempt is not None and attempt.outcome_artifact_id is not None
        outcome = store.artifact(attempt.outcome_artifact_id)
        body = strict_json(outcome.body_json)
        assert body["status"] == "unknown" and body["error_code"] == "cancelled"
        assert await executor.run(operation, "extract", {"input": "fixture"}) == outcome
        assert len(gateway.calls) == 1

    with LearningStore(tmp_path, uuid4()) as store:
        asyncio.run(scenario(store))


def test_cache_hits_are_free_and_keep_original_physical_attempt_identity(tmp_path: Path) -> None:
    with LearningStore(tmp_path, uuid4()) as store:
        gateway = RecordingGateway(
            {"extract": TextReply(status="succeeded", text=SOP, may_have_been_sent=True)}
        )
        executor = TextExecutor(store, gateway, uuid4(), GenerationBudget(max_calls=1))
        first, second = uuid4(), uuid4()
        result = asyncio.run(executor.run(first, "extract", {"input": "fixture"}))
        assert asyncio.run(executor.run(second, "extract", {"input": "fixture"})) == result
        assert asyncio.run(executor.run(uuid4(), "extract", {"input": "fixture"})) == result
        assert strict_json(result.body_json)["attempt_id"] == str(first)
        assert len(store.attempts()) == 1 and len(gateway.calls) == 1
        assert executor.scope.usage()["cache_hits"] == 2
        assert executor.scope.usage()["external_calls"] == 1
        with pytest.raises(ContractError, match="generation_budget_exhausted"):
            asyncio.run(executor.run(uuid4(), "extract", {"input": "different"}))


def test_generation_scope_reservations_survive_reopen_and_configuration_changes(
    tmp_path: Path,
) -> None:
    scope, operation = uuid4(), uuid4()
    budget = GenerationBudget(max_calls=1)
    with LearningStore(tmp_path, uuid4()) as store:
        initial = RecordingGateway(
            {"extract": TextReply(status="succeeded", text=SOP, may_have_been_sent=True)}
        )
        executor = TextExecutor(store, initial, scope, budget)
        result = asyncio.run(executor.run(operation, "extract", {"input": "fixture"}))
    gateway = RecordingGateway()
    with LearningStore(tmp_path) as reopened:
        executor = TextExecutor(reopened, gateway, scope, budget)
        assert asyncio.run(executor.run(operation, "extract", {"input": "fixture"})) == result
        with pytest.raises(ContractError, match="generation_budget_exhausted"):
            asyncio.run(executor.run(uuid4(), "extract", {"input": "different"}))
        with pytest.raises(StoreError, match="^binding_conflict$"):
            TextExecutor(reopened, gateway, scope, GenerationBudget(max_calls=2))
        assert not gateway.calls


def test_http_text_gateway_has_no_tools_and_preserves_usage_without_hidden_reasoning() -> None:
    requests: list[dict[str, Any]] = []

    def reply(request: httpx.Request) -> httpx.Response:
        requests.append(strict_json(request.content.decode()))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": SOP,
                            "reasoning_content": "PRIVATE_REASONING_SENTINEL",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 7, "completion_tokens": 11, "total_tokens": 18},
            },
        )

    gateway = OpenAITextGateway(
        ModelConfig(
            base_url="http://127.0.0.1:1/v1",
            model="knowledge-fixture",
            api_key_env=None,
            allow_loopback_http=True,
            max_output_tokens=123,
        ),
        transport=httpx.MockTransport(reply),
    )
    outcome = asyncio.run(gateway.generate("extract", canonical({"trajectory": "public fixture"})))
    assert outcome.status == "succeeded" and outcome.usage.total_tokens == 18
    assert requests[0]["max_completion_tokens"] == 123
    assert "tools" not in requests[0] and "parallel_tool_calls" not in requests[0]
    assert "PRIVATE_REASONING_SENTINEL" not in canonical(outcome)


def test_gateway_timeout_does_not_accept_late_transport_success() -> None:
    async def reply(request: httpx.Request) -> httpx.Response:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            pass
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": SOP},
                    }
                ],
                "usage": {"prompt_tokens": 7, "completion_tokens": 11, "total_tokens": 18},
            },
        )

    gateway = OpenAITextGateway(
        ModelConfig(
            base_url="http://127.0.0.1:1/v1",
            model="knowledge-fixture",
            api_key_env=None,
            allow_loopback_http=True,
        ),
        timeout_seconds=0.01,
        transport=httpx.MockTransport(reply),
    )
    outcome = asyncio.run(gateway.generate("extract", canonical({"trajectory": "fixture"})))
    assert outcome.status == "unknown" and outcome.error_code == "timeout"
    assert outcome.text == ""
    assert outcome.usage.total_tokens == 18
