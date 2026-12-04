"""Versioned reading prompts and a bounded, whole-response JSON envelope."""

import re
from typing import Any

from insrc.adapters.images import RECIPE
from insrc.domain.codec import require, strict_json

READING_PROMPT_VERSION = "multimodal-reading/v2"
READING_IMAGE_RECIPE = "verified-original-static/v1"
READING_IMAGE_RECIPE_V3 = RECIPE
READING_PROMPT_VERSION_V3 = "multimodal-reading/v3"
READING_PROMPT_VERSION_V4 = "multimodal-reading/v4"
READING_PROMPTS = {
    "decompose": (
        "Identify two or three reusable methodological retrieval queries for the supplied visual "
        "task; one is sufficient for a simple task. Use the supplied original images to identify "
        "technical challenges. Cover useful tool choices, reasoning procedures, or ways to avoid "
        "likely errors. Abstract instance-specific objects, numbers and labels into transferable "
        "methods. Queries should retrieve applicable experience, not search for the answer. "
        "Do not solve the task or invent unseen image details. Return exactly one JSON object "
        'with the sole key "queries", an array of one to three nonempty short strings. '
        "Return no Markdown fences, explanations, or additional keys."
    ),
    "rewrite": (
        "Review each supplied experience for this visual task, using the original images when "
        "available. Retain relevant principles and adapt their procedural wording to the task. "
        "Include actionable tool guidance, verification steps and applicable failure lessons; "
        "preserve qualifications and uncertainty. Give suggestions, not mandatory steps that "
        "override current evidence. Remove irrelevant or redundant entries. Do not infer the "
        "answer, add unsupported knowledge, or reproduce answers from past examples. Return "
        "exactly one JSON object mapping a subset of the supplied revision IDs to nonempty "
        "rewritten strings. Preserve IDs exactly. An empty object means none are useful. "
        "Return no Markdown fences, explanations, or additional keys."
    ),
    "adapt": (
        "Adapt the supplied global procedure and selected experiences to the current visual "
        "task, using original images only to identify applicable methods. Preserve useful tool "
        "choices, checks, alternatives and failure conditions; omit irrelevant guidance. "
        "Keep suggestions conditional on observed evidence. Do not solve the task, invent "
        "knowledge or copy earlier answers. Return concise nonempty procedural Markdown."
    ),
}
READING_PROMPTS_V3 = {
    operation: prompt.replace("original images", "resized image derivatives")
    for operation, prompt in READING_PROMPTS.items()
}

READING_PROMPTS_V4 = {
    "decompose": READING_PROMPTS_V3["decompose"],
    "rewrite": (
        "Review each supplied experience for relevance to this visual task, using the resized "
        "image derivatives when available. First check whether the experience's original task "
        "domain and trigger condition genuinely apply to the current task: omit any experience "
        "from a different task domain or whose method does not fit; never repurpose an unrelated "
        "revision ID into new task advice, and return {} whenever none genuinely apply. For each "
        "retained entry, stay strictly faithful to its original domain, trigger condition, "
        "actionable steps, checks and caveats while adapting phrasing cleanly. Strictly prohibit "
        "instance measurement or answer leakage: never read, estimate, count, transcribe or "
        "compute task-specific values from the image or question, and never include specific "
        "scale readings, tick counts, arithmetic equations, object counts, transcribed text, "
        "coordinates or option letters/values in rewritten text—use abstract placeholders only. "
        "Return exactly one JSON object mapping a subset of the supplied revision IDs to nonempty "
        "rewritten strings (or {} when none are useful). Preserve IDs verbatim. Return no Markdown "
        "fences, explanations, or additional keys."
    ),
    "adapt": (
        READING_PROMPTS_V3["adapt"]
        + " Never read, count, transcribe, estimate or compute task-specific values, equations, "
        "coordinates or option answers from the image; keep all guidance purely methodological "
        "with abstract placeholders."
    ),
}


def parse_reading_json(text: str, max_bytes: int) -> tuple[Any, str]:
    """Accept bare JSON or one complete JSON fence; never extract a substring.

    Envelope tolerance does not repair JSON, duplicate keys or the operation schema.
    Byte limits cover the entire response including whitespace and the fence.
    """
    require(type(text) is str and len(text.encode("utf-8")) <= max_bytes, "Reading byte limit")
    stripped = text.strip()
    match = re.fullmatch(r"```json[ \t]*\r?\n([\s\S]*?)\r?\n```", stripped)
    if match is not None:
        return strict_json(match.group(1), max_bytes), "json-fence"
    return strict_json(text, max_bytes), "bare-json"
