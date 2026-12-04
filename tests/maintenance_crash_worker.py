"""Exit without cleanup inside the candidate adoption transaction."""

import os
import sys
from pathlib import Path
from uuid import UUID

from insrc.domain.codec import from_data, strict_json
from insrc.knowledge.contracts import ActiveCapacity, ExpectedTransition, KnowledgeSnapshot
from insrc.knowledge.repository import KnowledgeStore
from insrc.learning.mutation import MutationProposal, TextGatePolicy, apply_mutation
from insrc.learning.store import LearningStore
from tests.test_accumulation_operations import NOW

CRASH_EXIT_CODE = 74


def main() -> None:
    root, request_file, boundary = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    body = strict_json(request_file.read_text(encoding="utf-8"))
    commits = 0

    def fault(point: str) -> None:
        nonlocal commits
        if point == "before_commit":
            commits += 1
        if commits == 2 and point == boundary:
            os._exit(CRASH_EXIT_CODE)

    with (
        KnowledgeStore(root / "knowledge", fault_hook=fault) as knowledge,
        LearningStore(root / "learning", knowledge.store_id) as learning,
    ):
        apply_mutation(
            knowledge,
            learning,
            UUID(body["operation_id"]),
            from_data(body["proposal"], MutationProposal),
            snapshot=from_data(body["snapshot"], KnowledgeSnapshot),
            candidate_ids=tuple(UUID(value) for value in body["candidate_ids"]),
            candidate_expected=tuple(
                from_data(value, ExpectedTransition) for value in body["candidate_expected"]
            ),
            created_at=NOW,
            gate=TextGatePolicy(),
            capacity=ActiveCapacity(max_entries=1),
        )


if __name__ == "__main__":
    main()
