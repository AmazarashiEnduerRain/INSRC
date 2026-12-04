"""Explicit response examples for the opt-in compatible output validator."""

OUTPUT_PROMPT_VERSION = "knowledge-output/v2"
_SOP = (
    " Use these three top-level Markdown headings: # Workflow, # Checks, # Failure cases. "
    "Each heading must be outside code fences and each section must contain useful content, "
    "which may include code examples; do not put the entire document in a code fence. "
    "The validator tolerates case differences only for these "
    "known headings; use their canonical spelling. Preserve all required literal fragments."
)
OUTPUT_PROMPT_ADDITIONS = {
    "extract": _SOP,
    "merge": _SOP,
    "refine": _SOP,
    "critique": (
        " Use the canonical keys operation, text and modified_from. Example add: "
        '{"operations":[{"operation":"add","text":"When evidence is ambiguous, verify it before answering."}]}. '
        'Example keep: {"operations":[{"operation":"keep","modified_from":"<supplied revision UUID>"}]}. '
        "Replace the placeholder with an exact supplied UUID. A modify uses operation=modify, "
        "nonempty text and modified_from. These are Experience operations, not JSON Patch: "
        "do not emit path/value or infer text from a patch. Return only the JSON object."
    ),
}
