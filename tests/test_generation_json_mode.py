"""Provider JSON opt-in preserves old identity and never weakens textual validation."""

import asyncio
from pathlib import Path

import httpx
import pytest

from insrc.domain.codec import ContractError, to_data
from insrc.knowledge.contracts import digest
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.experience import normalize_operations
from insrc.learning.generation import (
    MAINTENANCE_PROMPTS,
    PROMPT_VERSION,
    PROMPTS,
    OpenAITextGateway,
)
from tests.test_learning_generation import completion, config


def test_default_gateway_identity_is_exactly_legacy_recipe() -> None:
    gateway = OpenAITextGateway(config())
    expected = "openai-text/v1/" + digest(
        {
            "config": to_data(config()),
            "timeout": 30,
            "prompts": PROMPTS,
            "version": PROMPT_VERSION,
            "step_output_tokens": {},
        }
    )
    assert gateway.identity == expected
    assert gateway.legacy_identity is not None
    assert "response_format" not in gateway.build_body("critique", "{}")
    structured = OpenAITextGateway(config(), json_operations=("critique",))
    assert structured.identity != gateway.identity
    assert structured.legacy_identity is None


@pytest.mark.parametrize("operation", ["critique", *MAINTENANCE_PROMPTS])
def test_json_mode_is_an_explicit_request_option(operation: str) -> None:
    gateway = OpenAITextGateway(config(), json_operations=("critique", *MAINTENANCE_PROMPTS))
    assert gateway.build_body(operation, "{}")["response_format"] == {"type": "json_object"}
    for text_operation in ("extract", "merge", "refine", "summary"):
        assert "response_format" not in gateway.build_body(text_operation, "{}")


@pytest.mark.parametrize(
    "operations", [("summary",), ("caption",), ("extract",), ("critique", "critique")]
)
def test_json_mode_rejects_non_json_operations(operations: tuple[str, ...]) -> None:
    with pytest.raises(ContractError):
        OpenAITextGateway(config(), json_operations=operations)


def test_fenced_model_text_still_fails_unchanged_normalizer(tmp_path: Path) -> None:
    body = completion()
    body["choices"][0]["message"]["content"] = '```json\n{"operations": []}\n```'
    gateway = OpenAITextGateway(
        config(),
        json_operations=("critique",),
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body)),
    )
    result = asyncio.run(gateway.generate("critique", "{}"))
    assert result.status == "succeeded"  # The public provider output stays intact for audit.
    with KnowledgeStore(tmp_path / "knowledge") as knowledge:
        with pytest.raises(ContractError):
            normalize_operations(result.text, snapshot=knowledge.capture())
