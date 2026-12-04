"""Offline end-to-end fixture: canonical trajectory, global Skill and real actor request."""

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid5

import httpx

from insrc.adapters.application import adapter_limits
from insrc.adapters.fakes import SumModel
from insrc.adapters.openai_compatible import PROMPT_VERSION, ModelConfig, OpenAICompatibleModel
from insrc.adapters.registry import SUM, SumBackend, ToolRegistry
from insrc.demo import demo_context
from insrc.domain.codec import to_data
from insrc.domain.contracts import Message, Role, RunConfig, RunContext
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.knowledge.contracts import ExpectedTransition, KnowledgeCommand, MutationKind
from insrc.knowledge.legacy import build_import_command
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.contracts import artifact_body
from insrc.learning.embeddings import HashEmbedding
from insrc.learning.fakes import FixtureTextGateway
from insrc.learning.generation import TextExecutor
from insrc.learning.production import SkillPolicy, produce_skill, publish_production
from insrc.learning.reading import ReadingPolicy, prepare_reading
from insrc.learning.runtime import freeze_trajectory, knowledge_usage, start_with_reading
from insrc.learning.store import LearningStore


async def run_learning_demo(root: Path) -> dict[str, object]:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    with RuntimeStore(root / "source", StoreLimits.fake()) as source:
        await DurableRollout(demo_context(), source, SumModel(), DurableFakeTools(source)).run()
        trajectory = freeze_trajectory(source, demo_context().run_id)
    with (
        KnowledgeStore(root / "experiences") as knowledge,
        LearningStore(root / "learning", knowledge.store_id) as learning,
    ):
        learning.put(trajectory)
        generator = FixtureTextGateway()
        result = await produce_skill(
            learning,
            TextExecutor(learning, generator, uuid5(learning.skill_id, "production-budget")),
            uuid5(learning.skill_id, "production"),
            (trajectory.artifact_id,),
            created_at=now,
            policy=SkillPolicy(final_batch=True, required_fragments=("evidence", "conflict")),
        )
        publish_production(
            learning,
            result,
            operation_id=uuid5(learning.skill_id, "publish"),
            created_at=now,
            decision_ref="synthetic-fixture-validation/v1",
            reason="Explicit fixture publication; no model quality claim",
        )
        imported = knowledge.execute(
            build_import_command(
                '{"E7":"Check visible evidence and tool results.","E8":"UNPUBLISHED_SENTINEL"}',
                uuid5(knowledge.store_id, "import"),
                now,
                "fixture/v1",
                "Import two synthetic candidates",
            )
        )
        first = next(
            item
            for item in imported.transitions
            if knowledge.revision(item.revision_id).text.startswith("Check")
        )
        knowledge.execute(
            KnowledgeCommand(
                operation_id=uuid5(knowledge.store_id, "publish"),
                kind=MutationKind.PUBLISH,
                created_at=now,
                decision_ref="fixture/v1",
                reason="Publish only the first fixture",
                expected=(
                    ExpectedTransition(
                        revision_id=first.revision_id, transition_id=first.transition_id
                    ),
                ),
            )
        )
        bodies: list[object] = []

        async def reply(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "<answer>42</answer>"},
                        }
                    ]
                },
            )

        with RuntimeStore(root / "actor", adapter_limits()) as runtime_store:
            config = ModelConfig(
                base_url="http://127.0.0.1:1/v1",
                model="fixture-actor",
                api_key_env=None,
                allow_loopback_http=True,
            )
            registry = ToolRegistry(runtime_store, ((SUM, SumBackend()),))
            model = OpenAICompatibleModel(
                runtime_store, registry, config, transport=httpx.MockTransport(reply)
            )
            run_id = uuid5(learning.skill_id, "reading-run")
            context = RunContext(
                run_id=run_id,
                external_task_id="knowledge-fixture",
                input=Message(
                    message_id=uuid5(run_id, "question"), role=Role.USER, text="What is 20 plus 22?"
                ),
                config=RunConfig(model_timeout_seconds=10),
                model_id=config.model,
                model_version=model.version,
                prompt_version=PROMPT_VERSION,
            )
            reading = await prepare_reading(
                context,
                knowledge,
                learning,
                HashEmbedding(),
                operation_id=uuid5(run_id, "reading"),
                policy=ReadingPolicy(mode="adapt", decompose=True, rewrite=True, min_similarity=-1),
                executor=TextExecutor(learning, generator, uuid5(run_id, "reading-budget")),
            )
            start_with_reading(context, runtime_store, reading)
            state = await DurableRollout(context, runtime_store, model, registry).run()
            return {
                "status": state.status,
                "result": to_data(state.result) if state.result else None,
                "reading_id": reading.artifact_id,
                "reading": artifact_body(reading),
                "knowledge_usage": knowledge_usage(runtime_store, run_id),
                "skill_revision_id": artifact_body(result)["revision_id"],
                "generation_calls_this_process": generator.calls,
                "actor_requests_this_process": len(bodies),
                "learning_statistics": learning.statistics(),
                "experience_statistics": knowledge.statistics(),
                "external_calls": 0,
            }
