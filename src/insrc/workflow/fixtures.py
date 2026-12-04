"""Explicit synthetic profile; fixed arithmetic and literal knowledge preservation."""

from typing import Any

import httpx

from insrc.domain.codec import require, strict_json
from insrc.knowledge.contracts import canonical, digest
from insrc.learning.fakes import FixtureTextGateway
from insrc.learning.feedback_prompts import DIRECT_FEEDBACK_PROFILES
from insrc.learning.generation import TextReply, profile_prompt_text, profile_prompt_version
from insrc.learning.maintenance_prompts import maintenance_binding
from insrc.learning.mutation import TextGatePolicy
from insrc.learning.output_protocol import validate_output_profile

QUESTION = "What is 20 plus 22?"
EXPERIENCE = "When calculating a sum, inspect the operands before calling the tool.\nCheck the tool result against the question."


class WorkflowFixtureGateway(FixtureTextGateway):
    identity = "workflow-fixture-knowledge/v1"

    def __init__(
        self,
        *,
        feedback_profile: str | None = None,
        knowledge_output_profile: str | None = None,
        maintenance_prompt_profile: str | None = None,
        maintenance_gate: TextGatePolicy | None = None,
    ) -> None:
        super().__init__()
        require(feedback_profile in (None, *DIRECT_FEEDBACK_PROFILES), "Fixture feedback profile")
        self.feedback_profile = feedback_profile
        validate_output_profile(knowledge_output_profile)
        self.knowledge_output_profile = knowledge_output_profile
        self._maintenance_binding = maintenance_binding(
            maintenance_prompt_profile, maintenance_gate
        )
        if feedback_profile or knowledge_output_profile or self._maintenance_binding:
            self.identity = "workflow-fixture-knowledge/v2/" + digest(
                {
                    "knowledge_output_profile": knowledge_output_profile,
                    "maintenance": self._maintenance_binding,
                    **({"feedback_profile": feedback_profile} if feedback_profile else {}),
                }
            )

    def maintenance_binding(self) -> dict[str, object] | None:
        return (
            strict_json(canonical(self._maintenance_binding)) if self._maintenance_binding else None
        )

    def prompt_text(self, operation: str) -> str:
        return profile_prompt_text(
            operation,
            feedback_profile=self.feedback_profile,
            knowledge_output_profile=self.knowledge_output_profile,
            maintenance_policy=self._maintenance_binding,
        )

    def prompt_version(self, operation: str) -> str:
        return profile_prompt_version(
            operation,
            feedback_profile=self.feedback_profile,
            knowledge_output_profile=self.knowledge_output_profile,
            maintenance_policy=self._maintenance_binding,
        )

    async def generate(self, operation: str, inputs_json: str) -> TextReply:
        inputs = strict_json(inputs_json)
        if operation not in {"summary", "critique"} and not operation.startswith("maintenance_"):
            return await super().generate(operation, inputs_json)
        self.calls.append(operation)
        if operation == "summary":
            text = "The synthetic rollouts inspected a sum, used the sum tool, and returned its result."
        elif operation == "critique":
            text = canonical({"operations": [{"operation": "add", "text": EXPERIENCE}]})
        else:
            items = inputs["items"]
            proposal: dict[str, Any] = {
                "action": "keep",
                "parent_ids": [items[0]["revision_id"]],
                "reason": "Synthetic fixture retains unsupported-to-change knowledge.",
            }
            if inputs["phase"] == "incremental":
                proposal["parent_ids"] = [inputs["candidate_id"]]
            elif (
                inputs["phase"] == "reduce"
                and len(items) == 2
                and items[0]["text"] == items[1]["text"]
            ):
                proposal.update(
                    action="merge",
                    parent_ids=[x["revision_id"] for x in items],
                    text=items[0]["text"],
                )
            elif inputs["phase"] == "refine":
                for item in items:
                    lines = item["text"].splitlines()
                    unique = list(dict.fromkeys(lines))
                    if lines != unique:
                        proposal.update(
                            action="refine",
                            parent_ids=[item["revision_id"]],
                            text="\n".join(unique),
                        )
                        break
            text = canonical(proposal)
        return TextReply(status="succeeded", text=text)


class FixtureActor:
    """Exercise the actual actor wire adapter, including measured knowledge exposure."""

    def __init__(self) -> None:
        self.calls = 0

    def reply(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        body = strict_json(request.content.decode())
        tools = [x for x in body["messages"] if x["role"] == "tool"]
        if tools:
            require(tools[-1]["content"] == "42", "Fixture sum result changed")
            message: dict[str, Any] = {"role": "assistant", "content": "<answer>42</answer>"}
        else:
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "workflow-sum",
                        "type": "function",
                        "function": {"name": "sum", "arguments": '{"a":20,"b":22}'},
                    }
                ],
            }
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop" if tools else "tool_calls",
                        "message": message,
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            },
        )
