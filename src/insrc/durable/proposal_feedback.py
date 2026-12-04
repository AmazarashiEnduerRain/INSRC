"""Versioned, bounded proposal correction; never a tool-execution retry policy."""

from insrc.domain.codec import compact_json, require
from insrc.domain.contracts import ErrorCode
from insrc.durable.contracts import RunState

FEEDBACK_PROFILE = "xskill-tir/v1"
FEEDBACK_PROFILES = frozenset({FEEDBACK_PROFILE, "xskill-tir/v2", "xskill-tir/v3"})
MAX_PROPOSAL_FEEDBACK = 2
MAX_PROPOSAL_FEEDBACK_V3 = 4
RECOVERABLE = frozenset(
    {ErrorCode.INVALID_RESPONSE, ErrorCode.INVALID_ARGUMENTS, ErrorCode.TOOL_NOT_ALLOWED}
)


def can_feedback(state: RunState) -> bool:
    if not state.actions:
        return False
    action = state.actions[-1]
    return (
        state.context.prompt_version in FEEDBACK_PROFILES
        and state.step < state.context.config.max_steps
        and sum(a.feedback_event_id is not None and a.rejection is not None for a in state.actions)
        < (
            MAX_PROPOSAL_FEEDBACK_V3
            if state.context.prompt_version == "xskill-tir/v3"
            else MAX_PROPOSAL_FEEDBACK
        )
        and action.rejection is not None
        and action.rejection.error.code in RECOVERABLE
        and action.proposal is not None
        and action.decision is None
        and not action.calls
        and action.feedback_event_id is None
        and action.rejection_event_id == state.last_event_id
    )


def feedback_text(state: RunState) -> str:
    require(can_feedback(state), "Proposal feedback is not authorized")
    rejection = state.actions[-1].rejection
    assert rejection is not None  # noqa: S101 - checked above
    explanations = {
        ErrorCode.TOOL_NOT_ALLOWED: "The proposed tool name is not available.",
        ErrorCode.INVALID_ARGUMENTS: "Tool arguments did not satisfy the declared JSON schema.",
        ErrorCode.INVALID_RESPONSE: "The response did not satisfy the action/answer format.",
    }
    return (
        "The previous proposal was rejected before execution. No tool in that proposal ran. "
        + explanations[rejection.error.code]
        + " Available tool names: "
        + compact_json(list(state.context.config.allowed_tools))
        + ". Submit a new response using only a declared native function with valid JSON "
        "arguments, or a nonempty final answer enclosed in both <answer> and </answer>. "
        "Do not combine tool calls with a final answer. Do not call an internal or renamed "
        "tool, or place a tool invocation inside Python. The original task and remaining "
        "step budget still apply."
    )
