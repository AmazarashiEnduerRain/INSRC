"""One durable correction for a classified, known empty public model response."""

from insrc.domain.codec import require
from insrc.domain.model_io import ClassifiedModelOutcome
from insrc.durable.contracts import RunState

EMPTY_FEEDBACK_PROFILE = "xskill-tir/v3"
MAX_EMPTY_RESPONSE_FEEDBACK = 1


def can_empty_feedback(state: RunState) -> bool:
    if not state.actions or state.result is not None:
        return False
    action = state.actions[-1]
    outcome = action.model_outcome
    return (
        state.context.prompt_version == EMPTY_FEEDBACK_PROFILE
        and state.step < state.context.config.max_steps
        and sum(
            item.feedback_event_id is not None
            and item.rejection is None
            and isinstance(item.model_outcome, ClassifiedModelOutcome)
            and item.model_outcome.response_class == "known_empty_stop"
            for item in state.actions
        )
        < MAX_EMPTY_RESPONSE_FEEDBACK
        and isinstance(outcome, ClassifiedModelOutcome)
        and outcome.response_class == "known_empty_stop"
        and action.model_prepared is not None
        and action.proposal is None
        and action.rejection is None
        and action.decision is None
        and not action.calls
        and action.feedback_event_id is None
    )


def empty_feedback_text(state: RunState) -> str:
    require(can_empty_feedback(state), "Empty-response feedback is not authorized")
    return (
        "The previous model response ended without public text or a tool call. "
        "No tool was executed for that response. Submit a nonempty final answer enclosed "
        "in <answer> and </answer>, or one declared native function with valid JSON arguments. "
        "Do not combine a final answer with a function call. The original task, previously "
        "completed tool results and remaining step budget still apply."
    )
