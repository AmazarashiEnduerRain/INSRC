"""Training feedback profile; legacy prompt versions remain byte-for-byte unchanged."""

FEEDBACK_PROMPT_VERSION = "rollout-feedback/v1"
FEEDBACK_PROFILE = "rollout/v1"
_COMMON = (
    " Distinguish runtime completion from answer correctness. A completed rollout can be wrong. "
    "rollout_feedback contains attributed correct/incorrect/unknown judge assessments bound to "
    "specific run_id, trajectory_id and final_commit_event_id. A judge is fallible; do not "
    "present its assessment or explanation as objective truth or a verified causal diagnosis. "
    "Unknown, missing or failed assessments are not incorrect answers. Sample-level feedback "
    "and training_references are attributed references, not additional rollout outcomes. "
    "If reference, judge and public tool evidence disagree, preserve that uncertainty. "
    "Do not invent outcomes for unassessed trajectories or copy task-specific answers into "
    "reusable knowledge. Do not disclose private reasoning."
)
FEEDBACK_PROMPT_ADDITIONS = {
    "summary": (
        " For each rollout, identify its run_id, public actions/tool observations, committed "
        "answer outcome and available assessment. Compare successful and unsuccessful "
        "strategies using the observed evidence; separate observed failures from hypothesized "
        "causes. Retain distinct rollout labels so critique can trace each lesson." + _COMMON
    ),
    "critique": (
        " Compare sibling rollouts and their explicit assessments, including failed attempts "
        "inside completed trajectories. Derive a general correction or reusable check when "
        "the public evidence supports it. Treat attributed judge feedback as evidence to "
        "consider, never as automatic authorization to remove or rewrite an experience. "
        "Keep the required operations JSON shape." + _COMMON
    ),
    "extract": (
        " Use the public trajectories together with sample-level references and per-rollout "
        "assessments to produce the sample SOP. Preserve checks and failure lessons supported "
        "by both successful and unsuccessful rollouts; do not infer that executing without "
        "an infrastructure error proves a correct solution. Keep the required Markdown sections."
        + _COMMON
    ),
}

# A separate opt-in profile keeps every historical prompt and gateway identity stable.
DIRECT_FEEDBACK_PROFILE = "rollout-reference/v2"
DIRECT_FEEDBACK_PROMPT_VERSION = "rollout-reference-feedback/v2"
DIRECT_FEEDBACK_PROFILE_V3 = "rollout-reference/v3"
DIRECT_FEEDBACK_PROMPT_VERSION_V3 = "rollout-reference-feedback/v3"
DIRECT_FEEDBACK_PROFILE_V4 = "rollout-reference/v4"
DIRECT_FEEDBACK_PROMPT_VERSION_V4 = "rollout-reference-feedback/v4"
DIRECT_FEEDBACK_PROFILES = (
    DIRECT_FEEDBACK_PROFILE,
    DIRECT_FEEDBACK_PROFILE_V3,
    DIRECT_FEEDBACK_PROFILE_V4,
)
FEEDBACK_PROFILES = (
    FEEDBACK_PROFILE,
    DIRECT_FEEDBACK_PROFILE,
    DIRECT_FEEDBACK_PROFILE_V3,
    DIRECT_FEEDBACK_PROFILE_V4,
)
_SUPERVISION = (
    " Use training_references as the correct reference answer for this training task and "
    "rollout_feedback.assessment as the supplied per-rollout outcome: correct is a success, "
    "incorrect is a failure, and unknown remains unassessed. These are the task's training "
    "supervision; a completed runtime alone is not a correct answer. Match each outcome by "
    "run_id and trajectory_id; never assign a missing assessment. Keep the reference answer "
    "in this analysis, not in reusable experience or Skill text. Preserve feedback IDs, "
    "judge/source provenance and any disagreement with public tool evidence for audit. "
    "External assessments do not establish a causal explanation or independently verify "
    "the resulting knowledge. Do not invent tool observations or disclose private reasoning."
)
DIRECT_FEEDBACK_PROMPT_ADDITIONS = {
    "summary": (
        " Training supervision is in evidence.training_references and "
        "evidence.rollout_feedback. For each rollout, state its supplied outcome relative "
        "to the correct reference answer, then summarize the observed actions and checks "
        "that worked or failed. Keep the rollout identities distinct and distinguish an "
        "observed mistake from a possible explanation." + _SUPERVISION
    ),
    "critique": (
        " Training supervision is in the top-level training_references and rollout_feedback. "
        "Compare the supplied correct and incorrect rollouts against the correct reference "
        "answer. Identify reusable decisions, checks and corrections supported by the "
        "summary and public evidence, including unsuccessful attempts. Retain the required "
        "operations JSON and Experience reference rules; a success label does not authorize "
        "an unsupported edit." + _SUPERVISION
    ),
    "extract": FEEDBACK_PROMPT_ADDITIONS["extract"],
}

DIRECT_FEEDBACK_PROMPTS_V3 = {
    "summary": (
        "Summarize the public trajectories of this one sample/task jointly using "
        "evidence.training_references as the correct reference answer and "
        "evidence.rollout_feedback.assessment as supplied per-rollout training supervision "
        "(correct is a success, incorrect is a failure, and unknown remains unassessed; runtime "
        "completion alone is not a correct answer). Match each outcome by run_id, trajectory_id "
        "and final_commit_event_id; never assign a missing assessment. Compare successful and "
        "unsuccessful strategies relative to the correct reference answer while preserving public "
        "tool actions, observations, checks, failed attempts, uncertainty, supplied image captions, "
        "feedback IDs, judge/source provenance and any disagreement with public tool evidence. Keep "
        "rollout identities distinct and clearly distinguish observed mistakes from hypothesized "
        "root causes. Supplied original images may clarify visual observations. Do not invent tool "
        "observations, copy task-specific answers into reusable knowledge, or disclose private "
        "reasoning."
    ),
    "critique": (
        "Derive concise, general, trigger-condition-first actionable textual experiences from this "
        "sample's joint rollout summary, top-level training_references (the correct reference "
        "answer), rollout_feedback (correct/incorrect/unknown), supplied original images and "
        "actually used Experience entries. Compare supplied correct and incorrect rollouts against "
        "the correct reference answer to identify reusable decisions, checks, exceptions and "
        "corrections supported by public evidence, including failed attempts. Experience text is "
        "the canonical revision and exposure_contexts contains the injected text; attribute behavior "
        "to observed injection and distinguish indirect adaptation from direct exposure. Return only "
        "a JSON object with an operations array of add, modify or keep items: add and modify "
        "require nonempty text; modify and keep require modified_from set to a supplied Experience "
        "revision UUID (never a Skill ID or invented ID); add omits modified_from or sets it to "
        "null; empty operations is permitted when unsupported. Preserve feedback IDs and provenance "
        "for audit, treat a success label as supervision rather than authorization for unsupported "
        "edits, and do not copy task answers, generate symbolic rules/predicates, or disclose "
        "private reasoning."
    ),
    "extract": (
        "Extract one reusable single-task SOP by comparing all supplied rollouts of this sample/"
        "task together with evidence.training_references as the correct reference answer and "
        "evidence.rollout_feedback.assessment (correct/incorrect/unknown) as explicit per-rollout "
        "training supervision (executing without an infrastructure error does not prove a correct "
        "solution). Preserve applicable trigger conditions, tool order, checks, alternatives and "
        "failure lessons using generic placeholders rather than task-specific answers or private "
        "reasoning, and return Markdown with # Workflow, # Checks, and # Failure cases sections "
        "(image references identify sources; no image pixels are supplied). Uphold three "
        'anti-hallucination guardrails: (1) never report "No answer" merely because a script yields '
        "no path or fails initially—first verify and fix modeling, parsing and logic issues; "
        "(2) never fabricate or claim unobserved built-in tools or interfaces (such as an unobserved "
        "built-in OCR tool), citing only tools actually observed in the trajectories; and "
        "(3) never generalize single-instance numeric constants, precision tolerances or "
        "inclusive/exclusive interval boundary conventions into universal rules unless supported by "
        "the task specification."
    ),
}


DIRECT_FEEDBACK_PROMPTS_V4 = {
    "summary": (
        DIRECT_FEEDBACK_PROMPTS_V3["summary"]
        + " Treat internal trajectory metadata fields (such as the reading artifact reference "
        "application/vnd.insrc.reading+json, which only records background knowledge injection) "
        "as provenance metadata rather than an actor tool or pre-extracted OCR output."
    ),
    "critique": (
        "Derive concise, general, trigger-condition-first actionable textual experiences from this "
        "sample's joint rollout summary, top-level training_references (the correct reference "
        "answer), rollout_feedback (correct/incorrect/unknown), supplied original images and "
        "actually used Experience entries. Compare supplied correct and incorrect rollouts against "
        "the correct reference answer to identify reusable decisions, checks, exceptions and "
        "corrections supported by public evidence, including failed attempts. Enforce the strict "
        "canonical-identity rule between experiences and exposure_contexts: experiences[].text "
        '(with text_role = "canonical_revision") is the canonical library entry targeted by '
        "modify, whereas exposure_contexts[].exposed_selected only shows the temporary "
        "task-adapted text injected into a rollout. Before emitting modify with "
        "modified_from = <UUID>, inspect the canonical experiences[].text for that UUID: use "
        "modify ONLY to refine or correct that canonical revision within its own original task "
        "domain while preserving its still-valid steps, checks, denominators and scope. NEVER use "
        "modify to overwrite an unrelated canonical revision with advice for a different task "
        "domain (even if exposure_contexts contained an off-domain rewritten string under that "
        "UUID); emit add (with modified_from omitted or null) for any lesson belonging to a "
        "different task domain or a distinct reusable pattern. Attribute behavior to observed "
        "injection and distinguish indirect adaptation sources from direct exposure. Return only "
        "a JSON object with an operations array of add, modify or keep items: add and modify "
        "require nonempty text; modify and keep require modified_from set to a supplied Experience "
        "revision UUID (never a Skill ID or invented ID); add omits modified_from or sets it to "
        "null; empty operations is permitted when unsupported. Preserve feedback IDs and provenance "
        "for audit, treat a success label as supervision rather than authorization for unsupported "
        "edits, and do not copy task answers, generate symbolic rules/predicates, or disclose "
        "private reasoning."
    ),
    "extract": (
        "Extract one reusable single-task SOP by comparing all supplied rollouts of this sample/"
        "task together with evidence.training_references as the correct reference answer and "
        "evidence.rollout_feedback.assessment (correct/incorrect/unknown) as explicit per-rollout "
        "training supervision (executing without an infrastructure error does not prove a correct "
        "solution). Preserve applicable trigger conditions, tool order, checks, alternatives and "
        "failure lessons using generic placeholders rather than task-specific answers or private "
        "reasoning, and return Markdown with # Workflow, # Checks, and # Failure cases sections "
        "(image references identify sources; no image pixels are supplied). Uphold four "
        'anti-hallucination guardrails: (1) never report "No answer" merely because a script yields '
        "no path or fails initially—first verify and fix modeling, parsing and logic issues; "
        "(2) never fabricate or claim unobserved built-in tools or interfaces (such as an unobserved "
        "built-in OCR tool), citing only tools actually observed in the trajectories; "
        "(3) never generalize single-instance numeric constants, precision tolerances or "
        "inclusive/exclusive interval boundary conventions into universal rules unless supported by "
        "the task specification; and (4) never treat internal runtime or trajectory metadata fields "
        "(such as the reading artifact reference application/vnd.insrc.reading+json, which only "
        "records background knowledge injection, or internal run/event IDs) as user-facing files, "
        "pre-extracted OCR data, or actor-callable artifacts."
    ),
}


def is_complete_feedback_prompt(profile: str | None) -> bool:
    return profile in {DIRECT_FEEDBACK_PROFILE_V3, DIRECT_FEEDBACK_PROFILE_V4}


def feedback_prompt_additions(profile: str | None) -> dict[str, str]:
    if profile == DIRECT_FEEDBACK_PROFILE_V4:
        return DIRECT_FEEDBACK_PROMPTS_V4
    if profile == DIRECT_FEEDBACK_PROFILE_V3:
        return DIRECT_FEEDBACK_PROMPTS_V3
    if profile == DIRECT_FEEDBACK_PROFILE:
        return DIRECT_FEEDBACK_PROMPT_ADDITIONS
    return FEEDBACK_PROMPT_ADDITIONS


def feedback_prompt_version(profile: str) -> str:
    if profile == DIRECT_FEEDBACK_PROFILE_V4:
        return DIRECT_FEEDBACK_PROMPT_VERSION_V4
    if profile == DIRECT_FEEDBACK_PROFILE_V3:
        return DIRECT_FEEDBACK_PROMPT_VERSION_V3
    return (
        DIRECT_FEEDBACK_PROMPT_VERSION
        if profile == DIRECT_FEEDBACK_PROFILE
        else FEEDBACK_PROMPT_VERSION
    )
