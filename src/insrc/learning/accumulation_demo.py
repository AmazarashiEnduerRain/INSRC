"""Offline multimodal accumulation fixture; candidates never grant publication."""

import base64
import io
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid5

import httpx
from PIL import Image, ImageDraw

from insrc.adapters.fakes import SumModel
from insrc.adapters.images import ingest_bytes
from insrc.adapters.openai_compatible import ModelConfig
from insrc.demo import demo_context
from insrc.domain.codec import require, strict_json
from insrc.domain.contracts import Message, Role
from insrc.durable.fakes import DurableFakeTools
from insrc.durable.runtime import DurableRollout
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.knowledge.contracts import canonical
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.accumulation import AccumulationPolicy, SampleFeedback, accumulate
from insrc.learning.contracts import artifact_body
from insrc.learning.fakes import FIXTURE_SOP
from insrc.learning.generation import operation_prompt
from insrc.learning.multimodal import OpenAIMultimodalGateway, RuntimeImageResolver
from insrc.learning.production import SkillPolicy, SkillSample
from insrc.learning.runtime import freeze_trajectory
from insrc.learning.store import LearningStore


def _image() -> bytes:
    with Image.new("RGB", (160, 80), "white") as image:
        ImageDraw.Draw(image).text((12, 25), "20 + 22", fill="black")
        stream = io.BytesIO()
        image.save(stream, "PNG")
        return stream.getvalue()


async def run_accumulation_demo(root: Path) -> dict[str, object]:
    """Two formal rollouts of one synthetic visual task, using only mock model HTTP."""
    now = datetime(2026, 11, 24, tzinfo=UTC)
    image_bytes = _image()
    with (
        RuntimeStore(root / "source", StoreLimits.fake(), max_active_runs=2) as runtime,
        KnowledgeStore(root / "experiences") as knowledge,
        LearningStore(root / "learning", knowledge.store_id) as learning,
    ):
        task_id = "synthetic-image-arithmetic"
        trajectories = []
        runtimes = {}
        for index in range(2):
            run_id = uuid5(knowledge.store_id, f"accumulation-demo/rollout/{index}")
            ref = ingest_bytes(
                runtime.files,
                image_bytes,
                run_id=run_id,
                action_id=None,
                artifact_id=uuid5(run_id, "original-image"),
            )
            context = replace(
                demo_context(),
                run_id=run_id,
                external_task_id=task_id,
                input=Message(
                    message_id=uuid5(run_id, "question"),
                    role=Role.USER,
                    text="Read the expression in the image and calculate its value.",
                    images=(ref,),
                ),
            )
            await DurableRollout(context, runtime, SumModel(), DurableFakeTools(runtime)).run()
            trajectory = learning.put(freeze_trajectory(runtime, run_id))
            trajectories.append(trajectory.artifact_id)
            runtimes[run_id] = runtime

        wire_audit: list[dict[str, Any]] = []
        responses = {
            "caption": "The image visibly shows the expression 20 + 22 in black on a white background.",
            "summary": "Both rollouts read the same visible expression, called the arithmetic tool and returned its checked result. This is shared-source evidence, not independent validation.",
            "critique": canonical(
                {
                    "operations": [
                        {
                            "operation": "add",
                            "text": "When an image contains an arithmetic expression, check the visible operands and operator before invoking a calculation tool, then verify its result against the task.",
                            "source": "synthetic two-rollout fixture",
                            "producer": "mock model declaration",
                        }
                    ]
                }
            ),
            "extract": FIXTURE_SOP,
            "merge": FIXTURE_SOP,
            "refine": FIXTURE_SOP,
        }

        def reply(request: httpx.Request) -> httpx.Response:
            body = strict_json(request.content.decode())
            system = body["messages"][0]["content"]
            operations = [name for name in responses if system.startswith(operation_prompt(name))]
            require(len(operations) == 1, "Unexpected accumulation fixture operation")
            operation = operations[0]
            user = body["messages"][1]["content"]
            if isinstance(user, list):
                inputs = strict_json(user[0]["text"])
                images = [item for item in user if item["type"] == "image_url"]
                require(
                    all(
                        item["image_url"]["url"]
                        == "data:image/png;base64," + base64.b64encode(image_bytes).decode()
                        for item in images
                    ),
                    "Fixture image content changed",
                )
            else:
                inputs, images = strict_json(user), []
            wire_audit.append(
                {"operation": operation, "image_count": len(images), "inputs": inputs}
            )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": responses[operation],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 31, "completion_tokens": 7, "total_tokens": 38},
                },
            )

        gateway = OpenAIMultimodalGateway(
            ModelConfig(
                base_url="http://127.0.0.1:1/v1",
                model="offline-accumulation-fixture",
                api_key_env=None,
                allow_loopback_http=True,
                max_output_tokens=512,
            ),
            RuntimeImageResolver(runtimes),
            transport=httpx.MockTransport(reply),
            step_output_tokens={
                "caption": 128,
                "summary": 512,
                "critique": 512,
                "extract": 512,
                "merge": 512,
                "refine": 512,
            },
        )
        result = await accumulate(
            knowledge,
            learning,
            uuid5(knowledge.store_id, "accumulation-demo/job"),
            (SkillSample(external_task_id=task_id, trajectory_ids=tuple(trajectories)),),
            gateway=gateway,
            caption_gateway=gateway,
            runtimes=runtimes,
            created_at=now,
            feedback=(
                SampleFeedback(
                    external_task_id=task_id,
                    role="training_reference",
                    text="The expected value is 42.",
                    source_ref="synthetic-demo-reference/v1",
                ),
            ),
            policy=AccumulationPolicy(skill_policy=SkillPolicy(final_batch=True)),
        )
        body = artifact_body(result)
        skill = learning.artifact(body["skill_result_id"]) if body["skill_result_id"] else None
        return {
            "status": body["status"],
            "accumulation_id": result.artifact_id,
            "accumulation": body,
            "skill": artifact_body(skill) if skill else None,
            "trajectory_ids": trajectories,
            "generation_calls_this_process": [item["operation"] for item in wire_audit],
            "request_audit_this_process": wire_audit,
            "published_experiences": len(knowledge.capture().entries),
            "published_skill": learning.published() is not None,
            "experience_statistics": knowledge.statistics(),
            "learning_statistics": learning.statistics(),
            "external_calls": 0,
            "semantic_quality_verified": False,
        }
