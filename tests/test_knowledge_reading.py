"""Reading mode, provenance, failure fallback and immutable task-binding regressions."""

import asyncio
import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4, uuid5

import httpx
import pytest

from insrc.domain.codec import strict_json
from insrc.domain.contracts import ArtifactRef, Message, Role, RunConfig, RunContext
from insrc.durable.storage_support import StoreError
from insrc.knowledge.contracts import (
    ExpectedTransition,
    ExperienceRevision,
    KnowledgeCommand,
    KnowledgeSnapshot,
    MutationKind,
)
from insrc.knowledge.legacy import build_import_command
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import KnowledgeArtifact, make_artifact
from insrc.learning.embeddings import (
    EmbeddingConfig,
    EmbeddingGateway,
    OpenAICompatibleEmbedding,
    Vectors,
)
from insrc.learning.generation import GenerationBudget, TextExecutor, TextReply
from insrc.learning.reading import ReadingPolicy, prepare_reading
from insrc.learning.retrieval import PROJECTION_VERSION, Index, IndexedRevision
from insrc.learning.runtime import format_injection, validate_reading
from insrc.learning.skills import SkillCommand, SkillRevision
from insrc.learning.store import LearningStore
from tests.test_learning_retrieval import FixtureVectors, fixture

NOW = datetime(2026, 10, 25, tzinfo=UTC)


def task(text: str = "How should the image be checked?") -> RunContext:
    run_id = uuid4()
    return RunContext(
        run_id=run_id,
        external_task_id="synthetic-reading",
        input=Message(message_id=uuid5(run_id, "input"), role=Role.USER, text=text),
        config=RunConfig(),
        model_id="fixture",
        model_version="v1",
        prompt_version="v1",
    )


def publish_experiences(store: KnowledgeStore, texts: tuple[str, ...]) -> tuple[UUID, ...]:
    created = store.execute(
        build_import_command(
            json.dumps({str(i): text for i, text in enumerate(texts)}),
            uuid4(),
            NOW,
            "fixture",
            "import",
        )
    )
    for item in created.transitions:
        store.execute(
            KnowledgeCommand(
                operation_id=uuid4(),
                kind=MutationKind.PUBLISH,
                created_at=NOW,
                decision_ref="fixture",
                reason="explicit publication",
                expected=(
                    ExpectedTransition(
                        revision_id=item.revision_id, transition_id=item.transition_id
                    ),
                ),
            )
        )
    return created.created_revision_ids


def publish_skill(
    store: LearningStore, text: str = "Global procedure: inspect, then verify."
) -> SkillRevision:
    trajectory = store.put(make_artifact("trajectory", {"source": "synthetic public fixture"}))
    sop = store.put(
        make_artifact(
            "generation",
            {"status": "succeeded", "operation": "extract", "text": "SOP"},
            (trajectory.artifact_id,),
        )
    )
    merged = store.put(
        make_artifact(
            "generation",
            {"status": "succeeded", "operation": "merge", "text": text},
            (sop.artifact_id,),
        )
    )
    revision = SkillRevision(
        skill_id=store.skill_id,
        revision_id=uuid4(),
        parent_revision_id=None,
        trajectory_ids=(trajectory.artifact_id,),
        sop_ids=(sop.artifact_id,),
        output_artifact_id=merged.artifact_id,
        experience_refs=(),
        producer="fixture",
        created_at=NOW,
    )
    store.execute(
        SkillCommand(
            operation_id=uuid4(),
            kind=MutationKind.CREATE,
            created_at=NOW,
            reason="candidate",
            decision_ref="fixture",
            revision=revision,
        )
    )
    store.execute(
        SkillCommand(
            operation_id=uuid4(),
            kind=MutationKind.PUBLISH,
            created_at=NOW,
            reason="publish",
            decision_ref="fixture",
            expected=(
                ExpectedTransition(
                    revision_id=revision.revision_id,
                    transition_id=store.current(revision.revision_id).transition_id,
                ),
            ),
        )
    )
    return revision


class ScriptedText:
    identity = "scripted-text/v1"
    max_output_tokens = 64

    def __init__(self, outputs: dict[str, str | TextReply] | None = None) -> None:
        self.outputs = outputs or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def generate(self, operation: str, inputs_json: str) -> TextReply:
        body = strict_json(inputs_json)
        self.calls.append((operation, body))
        result = self.outputs.get(operation, "# Task procedure\nInspect the supporting detail.")
        return (
            result if isinstance(result, TextReply) else TextReply(status="succeeded", text=result)
        )


def test_reading_identity_includes_per_step_model_mapping(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        publish_skill(learning)
        default = ScriptedText()
        adapted = ScriptedText()
        adapted.identity = "adapt-model/v1"
        scope, operation = uuid4(), uuid4()
        executor = TextExecutor(learning, default, scope, gateways={"adapt": adapted})
        context = task()
        policy = ReadingPolicy(mode="adapt")
        original = asyncio.run(
            prepare_reading(
                context,
                knowledge,
                learning,
                FixtureVectors(),
                operation_id=operation,
                policy=policy,
                executor=executor,
            )
        )
        assert [name for name, _ in adapted.calls] == ["adapt"] and not default.calls
        replacement = ScriptedText()
        replacement.identity = "adapt-model/v2"
        changed = TextExecutor(learning, default, scope, gateways={"adapt": replacement})
        with pytest.raises(StoreError, match="binding_conflict"):
            asyncio.run(
                prepare_reading(
                    context,
                    knowledge,
                    learning,
                    FixtureVectors(),
                    operation_id=operation,
                    policy=policy,
                    executor=changed,
                )
            )
        assert not replacement.calls and not default.calls
        assert (
            asyncio.run(
                prepare_reading(
                    context,
                    knowledge,
                    learning,
                    FixtureVectors(),
                    operation_id=operation,
                    policy=policy,
                    executor=executor,
                )
            )
            == original
        )


def data(artifact: KnowledgeArtifact) -> dict[str, Any]:
    result: dict[str, Any] = strict_json(artifact.body_json)
    return result


@pytest.mark.parametrize(
    "mode,kinds,calls",
    [
        ("none", [], []),
        ("experience", ["experience"], []),
        ("skill", ["skill"], []),
        ("raw", ["experience", "skill"], []),
        ("adapt", ["adapted"], ["adapt"]),
    ],
)
def test_five_modes_do_not_mutate_experience_library(
    tmp_path: Path, mode: str, kinds: list[str], calls: list[str]
) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        publish_experiences(knowledge, ("Experience: verify evidence.",))
        publish_skill(learning)
        text = ScriptedText()
        executor = TextExecutor(learning, text, uuid4())
        before = knowledge.statistics()
        context = task()
        result = asyncio.run(
            prepare_reading(
                context,
                knowledge,
                learning,
                FixtureVectors(),
                operation_id=uuid4(),
                policy=ReadingPolicy(mode=mode),
                executor=executor,
            )
        )
        body = data(result)
        assert [item["kind"] for item in body["selected"]] == kinds
        assert [operation for operation, _ in text.calls] == calls
        assert body["injection_text"] == format_injection(body["selected"])
        assert knowledge.statistics() == before
        assert validate_reading(context, result).injection_text == body["injection_text"]
        if mode == "adapt":
            assert [item["kind"] for item in body["adaptation_inputs"]] == ["experience", "skill"]
            assert (
                body["adaptation_inputs"][0]["text_sha256"]
                == hashlib.sha256(b"Experience: verify evidence.").hexdigest()
            )
            assert all("text" not in item for item in body["adaptation_inputs"])


@pytest.mark.parametrize(
    "response,successful",
    [
        ('{"queries":["method one","method two","method one"]}', True),
        ('{"queries":[]}', False),
        ('{"queries":[1]}', False),
        ('{"queries":["a","b","c","d"]}', False),
        ('{"queries":["a"],"extra":1}', False),
        ("not-json", False),
    ],
)
def test_decompose_strict_schema_or_raw_query_fallback(
    tmp_path: Path, response: str, successful: bool
) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        publish_experiences(knowledge, ("guidance",))
        gateway = ScriptedText({"decompose": response})
        context = task("original question")
        result = asyncio.run(
            prepare_reading(
                context,
                knowledge,
                learning,
                FixtureVectors(),
                operation_id=uuid4(),
                policy=ReadingPolicy(mode="experience", decompose=True),
                executor=TextExecutor(learning, gateway, uuid4()),
            )
        )
        body = data(result)
        assert body["queries"] == (
            ["original question", "method one", "method two"]
            if successful
            else ["original question"]
        )
        assert body["decisions"][0]["status"] == ("succeeded" if successful else "failed_raw_query")


@pytest.mark.parametrize("variant", ["subset", "empty", "unknown", "invalid-value"])
def test_rewrite_subset_empty_and_invalid_outputs(tmp_path: Path, variant: str) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        ids = publish_experiences(knowledge, ("first raw", "second raw"))
        body = {
            "subset": {str(ids[0]): "rewritten"},
            "empty": {},
            "unknown": {str(uuid4()): "invented"},
            "invalid-value": {str(ids[0]): []},
        }[variant]
        gateway = ScriptedText({"rewrite": json.dumps(body)})
        result = data(
            asyncio.run(
                prepare_reading(
                    task(),
                    knowledge,
                    learning,
                    FixtureVectors(),
                    operation_id=uuid4(),
                    policy=ReadingPolicy(mode="experience", rewrite=True),
                    executor=TextExecutor(learning, gateway, uuid4()),
                )
            )
        )
        if variant == "subset":
            assert result["selected"] == [
                {"kind": "experience", "identity": str(ids[0]), "text": "rewritten"}
            ]
            assert len(result["omitted"]) == 1
        elif variant == "empty":
            assert result["selected"] == []
            assert {item["reason"] for item in result["omitted"]} == {"rewrite_removed"}
        else:
            assert {item["text"] for item in result["selected"]} == {"first raw", "second raw"}
            assert result["decisions"][0]["status"] == "failed_raw_experience"


@pytest.mark.parametrize("failed", [False, True])
def test_adaptation_failure_or_injection_overflow_preserves_raw_inputs(
    tmp_path: Path, failed: bool
) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        publish_experiences(knowledge, ("raw experience",))
        publish_skill(learning, "raw skill")
        reply = TextReply(status="failed", error_code="invalid_response") if failed else "x" * 2000
        gateway = ScriptedText({"adapt": reply})
        result = data(
            asyncio.run(
                prepare_reading(
                    task(),
                    knowledge,
                    learning,
                    FixtureVectors(),
                    operation_id=uuid4(),
                    policy=ReadingPolicy(mode="adapt", max_injection_bytes=1000),
                    executor=TextExecutor(learning, gateway, uuid4()),
                )
            )
        )
        assert result["effective_mode"] == "raw"
        assert [item["kind"] for item in result["selected"]] == ["experience", "skill"]
        assert [item["text"] for item in result["selected"]] == ["raw experience", "raw skill"]
        assert result["decisions"][-1]["status"] == "failed_or_oversize_raw_fallback"


@pytest.mark.parametrize("stage", ["decompose", "rewrite", "adapt"])
def test_generation_preflight_budget_failure_uses_explicit_raw_fallback(
    tmp_path: Path, stage: str
) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        publish_experiences(knowledge, ("raw experience",))
        publish_skill(learning, "raw skill")
        gateway = ScriptedText()
        executor = TextExecutor(learning, gateway, uuid4(), GenerationBudget(max_input_bytes=1))
        policy = ReadingPolicy(
            mode="adapt" if stage == "adapt" else "experience",
            decompose=stage == "decompose",
            rewrite=stage == "rewrite",
        )
        result = data(
            asyncio.run(
                prepare_reading(
                    task(),
                    knowledge,
                    learning,
                    FixtureVectors(),
                    operation_id=uuid4(),
                    policy=policy,
                    executor=executor,
                )
            )
        )
        assert gateway.calls == []
        assert result["selected"][0]["text"] == "raw experience"
        assert any(
            item["stage"] == stage and item["status"].startswith("failed")
            for item in result["decisions"]
        )
        if stage == "adapt":
            assert [item["kind"] for item in result["selected"]] == ["experience", "skill"]


def test_whole_item_budget_at_global_limit_records_omission(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        publish_experiences(knowledge, tuple(str(i) * 65536 for i in range(5)))
        result = data(
            asyncio.run(
                prepare_reading(
                    task(),
                    knowledge,
                    learning,
                    FixtureVectors(),
                    operation_id=uuid4(),
                    policy=ReadingPolicy(
                        mode="experience", top_k=5, total_k=5, max_injection_bytes=256 * 1024
                    ),
                )
            )
        )
        assert len(result["selected"]) == 3
        assert all(len(item["text"]) == 65536 for item in result["selected"])
        assert len(result["omitted"]) == 2
        assert {item["reason"] for item in result["omitted"]} == {"injection_budget"}


@pytest.mark.parametrize("count", [10, 16])
def test_large_adaptation_input_falls_back_without_oversize_audit_body(
    tmp_path: Path, count: int
) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        for start in range(0, count, 8):
            publish_experiences(
                knowledge, tuple(chr(65 + i) * 65536 for i in range(start, min(start + 8, count)))
            )
        publish_skill(learning, "raw skill")
        gateway = ScriptedText()
        result = data(
            asyncio.run(
                prepare_reading(
                    task(),
                    knowledge,
                    learning,
                    FixtureVectors(),
                    operation_id=uuid4(),
                    policy=ReadingPolicy(
                        mode="adapt", top_k=count, total_k=count, max_injection_bytes=256 * 1024
                    ),
                    executor=TextExecutor(learning, gateway, uuid4()),
                )
            )
        )
        assert gateway.calls == []
        assert result["effective_mode"] == "raw"
        assert len(result["injection_text"].encode("utf-8")) <= 256 * 1024
        assert any(item["reason"] == "injection_budget" for item in result["omitted"])


def test_full_snapshot_and_escaped_injection_fit_without_duplicating_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        # A validated read-only source/index fixture isolates envelope sizing;
        # canonical repository publication and cache persistence have separate tests.
        texts = ('"' * 65000, "\\" * 65000, *("small" for _ in range(1022)))
        snapshot, revisions = fixture(texts, knowledge.store_id)
        by_id = {revision.revision_id: revision for revision in revisions}
        monkeypatch.setattr(knowledge, "capture", lambda: snapshot)
        monkeypatch.setattr(knowledge, "revision", by_id.__getitem__)

        async def build(
            snapshot: KnowledgeSnapshot,
            revisions: tuple[ExperienceRevision, ...],
            gateway: EmbeddingGateway,
            cache: LearningStore,
            *,
            projection: str = "full",
        ) -> Index:
            return Index(
                snapshot=snapshot,
                entries=tuple(
                    IndexedRevision(
                        revision_id=revision.revision_id,
                        vector=(1.0, 0.0) if i < 2 else (0.0, 1.0),
                        embedding_artifact_id="a" * 64,
                        projection=projection,
                        effective_projection=projection,
                    )
                    for i, revision in enumerate(revisions)
                ),
                embedding_identity=gateway.identity,
                dimensions=gateway.dimensions,
                projection=projection,
                projection_version=PROJECTION_VERSION,
                cache_hits=len(revisions),
                embedding_calls=0,
                input_utf8_bytes=0,
                gateway=gateway,
            )

        monkeypatch.setattr(Index, "build", build)
        context = task()
        result = asyncio.run(
            prepare_reading(
                context,
                knowledge,
                learning,
                FixtureVectors(),
                operation_id=uuid4(),
                policy=ReadingPolicy(
                    mode="experience", top_k=2, total_k=2, max_injection_bytes=256 * 1024
                ),
            )
        )
        body = data(result)
        assert len(body["selected"]) == 2 and body["omitted"] == []
        assert len(result.body_json.encode("utf-8")) < 1024 * 1024
        assert validate_reading(context, result).injection_text == body["injection_text"]
        assert body["snapshot"]["experience_snapshot"]["entry_count"] == 1024
        assert len(body["snapshot"]["experience_snapshot"]["retrieved_entries"]) == 2
        assert "entries" not in body["snapshot"]["experience_snapshot"]


def test_resume_after_retire_uses_original_snapshot_and_no_duplicate_model_calls(
    tmp_path: Path,
) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        ids = publish_experiences(knowledge, ("original eligible guidance",))
        publish_skill(learning)
        gateway = ScriptedText()
        executor = TextExecutor(learning, gateway, uuid4())
        context, operation = task(), uuid4()
        embeddings = FixtureVectors()
        first = asyncio.run(
            prepare_reading(
                context,
                knowledge,
                learning,
                embeddings,
                operation_id=operation,
                policy=ReadingPolicy(mode="adapt"),
                executor=executor,
            )
        )
        knowledge.execute(
            KnowledgeCommand(
                operation_id=uuid4(),
                kind=MutationKind.RETIRE,
                created_at=NOW,
                reason="retire",
                decision_ref="fixture",
                expected=(
                    ExpectedTransition(
                        revision_id=ids[0], transition_id=knowledge.current(ids[0]).transition_id
                    ),
                ),
            )
        )
        old_calls = (len(gateway.calls), len(embeddings.calls))
        again = asyncio.run(
            prepare_reading(
                context,
                knowledge,
                learning,
                embeddings,
                operation_id=operation,
                policy=ReadingPolicy(mode="adapt"),
                executor=executor,
            )
        )
        assert again == first
        assert (len(gateway.calls), len(embeddings.calls)) == old_calls
        frozen = data(again)["snapshot"]["experience_snapshot"]
        assert frozen["entry_count"] == 1
        assert frozen["retrieved_entries"][0]["revision_id"] == str(ids[0])
        assert knowledge.published() == ()


def test_concurrent_same_reading_operation_does_not_duplicate_query(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        publish_experiences(knowledge, ("raw guidance",))
        context, operation = task(), uuid4()
        embeddings = FixtureVectors()

        async def exercise() -> list[KnowledgeArtifact | BaseException]:
            left, right = await asyncio.gather(
                *(
                    prepare_reading(
                        context,
                        knowledge,
                        learning,
                        embeddings,
                        operation_id=operation,
                        policy=ReadingPolicy(mode="experience"),
                    )
                    for _ in range(2)
                ),
                return_exceptions=True,
            )
            return [left, right]

        results = asyncio.run(exercise())
        assert sum(isinstance(item, KnowledgeArtifact) for item in results) == 1
        assert (
            sum(
                isinstance(item, StoreError) and item.code == "reading_in_progress"
                for item in results
            )
            == 1
        )
        assert embeddings.calls.count((context.input.text,)) == 1


def test_reading_admission_is_bounded_and_released(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        publish_experiences(knowledge, ("raw guidance",))
        context = task()

        async def exercise() -> None:
            started, release = asyncio.Event(), asyncio.Event()

            class PausedVectors(FixtureVectors):
                async def embed(self, texts: tuple[str, ...]) -> Vectors:
                    started.set()
                    await release.wait()
                    return await super().embed(texts)

            embeddings = PausedVectors()

            async def prepare() -> KnowledgeArtifact:
                return await prepare_reading(
                    context,
                    knowledge,
                    learning,
                    embeddings,
                    operation_id=uuid4(),
                    policy=ReadingPolicy(mode="experience"),
                )

            pending = [asyncio.create_task(prepare()) for _ in range(8)]
            try:
                await started.wait()
                await asyncio.sleep(0)
                with pytest.raises(StoreError, match="reading_capacity"):
                    await prepare()
            finally:
                release.set()
                await asyncio.gather(*pending)
            assert (await prepare()).kind == "reading"

        asyncio.run(exercise())


def test_failed_query_persists_provider_usage_and_fixed_failure_decision(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        publish_experiences(knowledge, ("raw guidance",))
        calls: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return httpx.Response(
                200,
                json={
                    "data": [{"index": 0, "embedding": [1, 0] if len(calls) == 1 else [1]}],
                    "usage": {"prompt_tokens": 7, "total_tokens": 7},
                },
            )

        embeddings = OpenAICompatibleEmbedding(
            EmbeddingConfig(
                base_url="http://127.0.0.1:4567/v1",
                model="fixture",
                model_version="v1",
                dimensions=2,
                api_key_env=None,
                allow_loopback_http=True,
            ),
            transport=httpx.MockTransport(handler),
        )
        context, operation = task(), uuid4()
        first = asyncio.run(
            prepare_reading(context, knowledge, learning, embeddings, operation_id=operation)
        )
        body = data(first)
        observation = body["retrieval_observation"]
        assert observation["stage"] == "query"
        assert observation["status"] == "failed"
        assert observation["gateway"]["calls"] == 2
        attempt = observation["gateway"]["attempts"][0]
        assert attempt["status"] == "invalid_vectors"
        assert attempt["usage"]["input_tokens"] == 7
        assert attempt["may_have_been_sent"] is True
        assert attempt["request_bytes"] > 0 and attempt["canonical_response_bytes"] > 0
        assert body["selected"] == []
        again = asyncio.run(
            prepare_reading(context, knowledge, learning, embeddings, operation_id=operation)
        )
        assert first == again and len(calls) == 2


def test_cancelled_query_is_not_retried_on_resume(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        publish_experiences(knowledge, ("raw guidance",))
        context, operation = task(), uuid4()

        class CancelledQuery(FixtureVectors):
            async def embed(self, texts: tuple[str, ...]) -> Vectors:
                if texts == (context.input.text,):
                    self.calls.append(texts)
                    raise asyncio.CancelledError
                return await super().embed(texts)

        embeddings = CancelledQuery()
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(
                prepare_reading(context, knowledge, learning, embeddings, operation_id=operation)
            )
        result = data(
            asyncio.run(
                prepare_reading(context, knowledge, learning, embeddings, operation_id=operation)
            )
        )
        assert embeddings.calls.count((context.input.text,)) == 1
        assert result["selected"] == []
        assert result["retrieval_observation"]["error_code"] == "cancelled"


def test_interrupted_adaptation_resume_does_not_rerun_query_or_reselect(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        publish_experiences(knowledge, ("first guidance", "second guidance"))
        publish_skill(learning, "raw skill")
        context = task("query to preserve")

        class ShiftingQuery(FixtureVectors):
            def __init__(self) -> None:
                super().__init__({"first guidance": (1, 0), "second guidance": (0, 1)})
                self.query_calls = 0

            async def embed(self, texts: tuple[str, ...]) -> Vectors:
                if texts == (context.input.text,):
                    self.calls.append(texts)
                    self.query_calls += 1
                    return ((1.0, 0.0),) if self.query_calls == 1 else ((0.0, 1.0),)
                return await super().embed(texts)

        class InterruptedAdaptation(ScriptedText):
            async def generate(self, operation: str, inputs_json: str) -> TextReply:
                self.calls.append((operation, strict_json(inputs_json)))
                raise asyncio.CancelledError

        embeddings = ShiftingQuery()
        gateway = InterruptedAdaptation()
        executor = TextExecutor(learning, gateway, uuid4())
        operation = uuid4()
        policy = ReadingPolicy(mode="adapt", top_k=1, total_k=1)
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(
                prepare_reading(
                    context,
                    knowledge,
                    learning,
                    embeddings,
                    operation_id=operation,
                    policy=policy,
                    executor=executor,
                )
            )
        result = data(
            asyncio.run(
                prepare_reading(
                    context,
                    knowledge,
                    learning,
                    embeddings,
                    operation_id=operation,
                    policy=policy,
                    executor=executor,
                )
            )
        )
        assert len(gateway.calls) == 1
        assert embeddings.query_calls == 1
        assert [item["text"] for item in result["selected"]] == ["first guidance", "raw skill"]


def test_changed_task_image_model_policy_cannot_reuse_reading_binding(tmp_path: Path) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        publish_experiences(knowledge, ("experience",))
        publish_skill(learning)
        context = task()
        policy = ReadingPolicy(mode="adapt")
        gateway = ScriptedText()
        executor = TextExecutor(learning, gateway, uuid4())
        operation = uuid4()
        asyncio.run(
            prepare_reading(
                context,
                knowledge,
                learning,
                FixtureVectors(),
                operation_id=operation,
                policy=policy,
                executor=executor,
            )
        )
        image = ArtifactRef(
            artifact_id=uuid4(),
            run_id=context.run_id,
            action_id=None,
            sha256="a" * 64,
            media_type="image/png",
            byte_size=1,
            width=1,
            height=1,
        )
        variants = (
            (
                replace(context, input=replace(context.input, text="different question")),
                policy,
                executor,
            ),
            (replace(context, input=replace(context.input, images=(image,))), policy, executor),
            (context, replace(policy, total_k=1), executor),
        )
        for changed_context, changed_policy, changed_executor in variants:
            with pytest.raises(StoreError, match="binding_conflict"):
                asyncio.run(
                    prepare_reading(
                        changed_context,
                        knowledge,
                        learning,
                        FixtureVectors(),
                        operation_id=operation,
                        policy=changed_policy,
                        executor=changed_executor,
                    )
                )
            asyncio.run(
                prepare_reading(
                    changed_context,
                    knowledge,
                    learning,
                    FixtureVectors(),
                    operation_id=uuid4(),
                    policy=changed_policy,
                    executor=changed_executor,
                )
            )
        other_gateway = ScriptedText()
        other_gateway.identity = "scripted-text/v2"
        other_executor = TextExecutor(learning, other_gateway, uuid4())
        with pytest.raises(StoreError, match="binding_conflict"):
            asyncio.run(
                prepare_reading(
                    context,
                    knowledge,
                    learning,
                    FixtureVectors(),
                    operation_id=operation,
                    policy=policy,
                    executor=other_executor,
                )
            )
        asyncio.run(
            prepare_reading(
                context,
                knowledge,
                learning,
                FixtureVectors(),
                operation_id=uuid4(),
                policy=policy,
                executor=other_executor,
            )
        )
        assert len(gateway.calls) == 4 and len(other_gateway.calls) == 1


@pytest.mark.parametrize("empty_text", [False, True])
def test_empty_library_and_empty_embedding_failure_are_distinct_without_skill_adaptation(
    tmp_path: Path, empty_text: bool
) -> None:
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        if empty_text:
            publish_experiences(knowledge, (" \n",))
        gateway = ScriptedText()
        result = data(
            asyncio.run(
                prepare_reading(
                    task(),
                    knowledge,
                    learning,
                    FixtureVectors(),
                    operation_id=uuid4(),
                    policy=ReadingPolicy(mode="adapt"),
                    executor=TextExecutor(learning, gateway, uuid4()),
                )
            )
        )
        assert gateway.calls == []
        assert result["selected"] == []
        assert result["decisions"][-1]["status"] == "skipped_no_published_skill"
        if empty_text:
            assert result["decisions"][0] == {
                "stage": "retrieval",
                "status": "failed",
                "error_code": "empty_input",
            }
        else:
            assert result["retrieval_observation"]["status"] == "empty_library"
