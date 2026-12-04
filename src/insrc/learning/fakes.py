"""Deterministic fixtures for engineering tests, never a knowledge quality baseline."""

from insrc.domain.codec import strict_json
from insrc.knowledge.contracts import canonical
from insrc.learning.generation import TextReply

FIXTURE_SOP = "# Workflow\nInspect the available evidence before using a tool.\n# Checks\nCheck the tool result against the question.\n# Failure cases\nIf evidence conflicts, record the conflict rather than inventing detail."


class FixtureTextGateway:
    identity = "fixture-text/v1"
    max_output_tokens = 1024

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def generate(self, operation: str, inputs_json: str) -> TextReply:
        self.calls.append(operation)
        inputs = strict_json(inputs_json)
        if operation == "extract":
            text = FIXTURE_SOP
        elif operation == "merge":
            text = "\n\n".join(
                ([inputs["previous_skill"]] if inputs["previous_skill"] else []) + inputs["sops"]
            )
        elif operation in {"refine", "adapt"}:
            text = inputs["skill"]
        elif operation == "decompose":
            text = canonical({"queries": ["check available evidence"]})
        elif operation == "rewrite":
            text = canonical(inputs["experiences"])
        else:
            return TextReply(status="failed", error_code="gateway_error")
        return TextReply(status="succeeded", text=text, may_have_been_sent=False)
