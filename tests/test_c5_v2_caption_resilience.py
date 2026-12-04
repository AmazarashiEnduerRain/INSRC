"""Known caption failures preserve independent SOPs; uncertainty never grants resend."""

import asyncio
from collections import Counter
from pathlib import Path
from uuid import UUID, uuid4, uuid5

import httpx
import pytest

from insrc.adapters.openai_compatible import ModelConfig
from insrc.domain.codec import strict_json
from insrc.domain.model_io import ModelUsage
from insrc.durable.storage_support import StoreLimits
from insrc.durable.store import RuntimeStore
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.accumulation import accumulate
from insrc.learning.contracts import KnowledgeArtifact, artifact_body
from insrc.learning.generation import AuditedTextReply, TextGateway, TextReply
from insrc.learning.multimodal import OpenAIMultimodalGateway, RuntimeImageResolver
from insrc.learning.production import SkillSample
from insrc.learning.retry import LearningRetryPolicy
from insrc.learning.store import LearningStore
from tests.test_accumulation import Gateway, policy
from tests.test_accumulation_operations import NOW
from tests.test_adapters import png
from tests.test_skill_sample_production import freeze_runs, sample


def pair(root: Path) -> tuple[tuple[KnowledgeArtifact, ...], tuple[SkillSample, ...]]:
    trajectories = freeze_runs(
        root / "runtime",
        (("visual", "Inspect the visible object.", (png(),)), ("text", "Check the sum.", ())),
    )
    return trajectories, tuple(
        sample(name, value) for name, value in zip(("visual", "text"), trajectories, strict=True)
    )


def execute(
    knowledge: KnowledgeStore,
    learning: LearningStore,
    operation: UUID,
    groups: tuple[SkillSample, ...],
    gateway: Gateway,
    caption: TextGateway,
    retry: LearningRetryPolicy | None = None,
) -> KnowledgeArtifact:
    return asyncio.run(
        accumulate(
            knowledge,
            learning,
            operation,
            groups,
            gateway=gateway,
            caption_gateway=caption,
            created_at=NOW,
            policy=policy(),
            retry_policy=retry,
        )
    )


@pytest.mark.parametrize("retry_enabled", [False, True])
@pytest.mark.parametrize("failure", ["http403", "invalid_response", "not_sent"])
def test_terminal_caption_failure_retains_sops_for_both_samples_and_reopen_cache(
    tmp_path: Path, failure: str, retry_enabled: bool
) -> None:
    trajectories, groups = pair(tmp_path)
    sent = failure != "not_sent"
    reply = AuditedTextReply(
        status="failed",
        error_code={
            "http403": "http_error",
            "invalid_response": "invalid_response",
            "not_sent": "credential_unavailable",
        }[failure],
        may_have_been_sent=sent,
        http_status=403 if failure == "http403" else 200 if sent else None,
        transport_attempts=int(sent),
        usage=ModelUsage(input_tokens=7, output_tokens=2, total_tokens=9) if sent else ModelUsage(),
    )
    caption, gateway, operation = Gateway(lambda *_: reply), Gateway(), uuid4()
    retry = LearningRetryPolicy(max_attempts=1, max_format_retries=0) if retry_enabled else None
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        for trajectory in trajectories:
            learning.put(trajectory)
        result = execute(knowledge, learning, operation, groups, gateway, caption, retry)
        body = artifact_body(result)
        visual, healthy = body["samples"]
        assert body["status"] == "partial"
        assert visual["status"] == "failed" and visual["stage"] == "caption"
        assert not visual["candidate_ids"] and healthy["status"] == "completed"
        assert Counter(step for step, _ in gateway.calls) == {
            "summary": 1,
            "critique": 1,
            "extract": 2,
            "merge": 1,
        }
        assert len(caption.calls) == 1
        evidence = artifact_body(learning.artifact(visual["evidence_id"]))
        retained = artifact_body(learning.artifact(evidence["captions"][0]["output_id"]))
        assert evidence["captions"][0]["status"] == "failed"
        assert retained["status"] == "failed" and retained["text"] == ""
        assert retained["error_code"] == reply.error_code
        physical = [
            artifact_body(item)
            for item in learning.artifacts("generation")
            if artifact_body(item)["operation"] == "caption"
            and "transport_attempts" in artifact_body(item)
        ]
        assert len(physical) == 1 and physical[0]["transport_attempts"] == int(sent)
        assert physical[0]["usage"]["total_tokens"] == (9 if sent else None)
        sop_input = next(
            inputs
            for step, inputs in gateway.calls
            if step == "extract" and inputs["sample_id"] == "visual"
        )
        assert sop_input["evidence"]["captions"][0]["text"] is None
        assert sop_input["trajectories"] == [artifact_body(trajectories[0])]
        skill = artifact_body(learning.artifact(body["skill_result_id"]))
        assert skill["status"] == "candidate"
        assert len(skill["sample_outcomes"]) == 2
        assert all(row["status"] == "succeeded" for row in skill["sample_outcomes"])
        assert learning.published() is None
        assert learning.binding(uuid5(operation, "result")) == result
        before = learning.statistics(), knowledge.statistics(), body["usage"]
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        recovered = execute(knowledge, learning, operation, groups, gateway, caption, retry)
        assert recovered == result
        assert (
            learning.statistics(),
            knowledge.statistics(),
            artifact_body(recovered)["usage"],
        ) == before
        assert len(caption.calls) == 1 and len(gateway.calls) == 5


@pytest.mark.parametrize(
    "payload", [{"choices": []}, {"choices": [{"message": {"content": None}}]}]
)
def test_malformed_caption_wire_is_terminal_without_fake_observation(
    tmp_path: Path, payload: dict[str, object]
) -> None:
    trajectories, groups = pair(tmp_path)
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=payload)

    gateway, operation = Gateway(), uuid4()
    with (
        RuntimeStore(tmp_path / "runtime", StoreLimits.fake()) as runtime,
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        caption = OpenAIMultimodalGateway(
            ModelConfig(
                base_url="http://127.0.0.1:1/v1",
                model="caption-protocol-fixture",
                api_key_env=None,
                allow_loopback_http=True,
            ),
            RuntimeImageResolver(
                {UUID(artifact_body(item)["run_id"]): runtime for item in trajectories}
            ),
            transport=httpx.MockTransport(respond),
            attempt_telemetry=True,
        )
        for trajectory in trajectories:
            learning.put(trajectory)
        result = execute(knowledge, learning, operation, groups, gateway, caption)
        body = artifact_body(result)
        assert body["status"] == "partial" and len(requests) == 1
        assert strict_json(requests[0].content.decode())["model"] == "caption-protocol-fixture"
        record = body["samples"][0]
        evidence = artifact_body(learning.artifact(record["evidence_id"]))
        output = artifact_body(learning.artifact(evidence["captions"][0]["output_id"]))
        assert output["error_code"] == "invalid_response" and output["text"] == ""
        assert artifact_body(learning.artifact(body["skill_result_id"]))["status"] == "candidate"
        assert execute(knowledge, learning, operation, groups, gateway, caption) == result
        assert len(requests) == 1


@pytest.mark.parametrize("uncertainty", ["unknown_outcome", "interrupted"])
def test_unresolved_caption_defers_skill_and_never_resends_on_reopen(
    tmp_path: Path, uncertainty: str
) -> None:
    class LostResponse(BaseException):
        pass

    def reply(*_: object) -> TextReply:
        if uncertainty == "interrupted":
            raise LostResponse
        return AuditedTextReply(
            status="unknown",
            error_code="transport_error",
            may_have_been_sent=True,
            transport_attempts=1,
            usage_incomplete=True,
        )

    trajectories, groups = pair(tmp_path)
    caption, gateway, operation = Gateway(reply), Gateway(), uuid4()
    retry = LearningRetryPolicy(initial_delay_seconds=0, max_delay_seconds=0)
    with (
        KnowledgeStore(tmp_path / "knowledge") as knowledge,
        LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
    ):
        for trajectory in trajectories:
            learning.put(trajectory)
        if uncertainty == "interrupted":
            with pytest.raises(LostResponse):
                execute(knowledge, learning, operation, groups, gateway, caption, retry)
        else:
            assert (
                artifact_body(
                    execute(knowledge, learning, operation, groups, gateway, caption, retry)
                )["status"]
                == "deferred"
            )
        assert learning.binding(uuid5(operation, "result")) is None
        assert not learning.artifacts("skill-production")
    for _ in range(2):
        with (
            KnowledgeStore(tmp_path / "knowledge") as knowledge,
            LearningStore(tmp_path / "learning", knowledge.store_id) as learning,
        ):
            result = execute(knowledge, learning, operation, groups, gateway, caption, retry)
            body = artifact_body(result)
            assert body["status"] == "deferred" and body["skill_result_id"] is None
            assert body["samples"][0]["evidence_id"] is None
            assert body["samples"][0]["stage"] == "caption"
            assert learning.binding(uuid5(operation, "result")) is None
            assert len(caption.calls) == 1
            assert all(step not in {"extract", "merge", "refine"} for step, _ in gateway.calls)
            assert learning.published() is None
