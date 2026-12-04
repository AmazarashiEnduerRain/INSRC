"""Abrupt process exit at the composed workflow receipt boundary."""

import asyncio
import json
import os
import sys
from pathlib import Path
from uuid import UUID, uuid5

from insrc.learning.contracts import KnowledgeArtifact
from insrc.learning.store import LearningStore
from insrc.workflow.application import run_workflow


def main() -> None:
    store, config, request = (Path(value) for value in sys.argv[1:4])
    boundary = sys.argv[4]
    operation = UUID(json.loads(request.read_text(encoding="utf-8"))["operation_id"])
    result_key = uuid5(operation, "workflow-result/v1")
    original = LearningStore.bind

    def crash_bind(self: LearningStore, key: UUID, artifact_id: str) -> KnowledgeArtifact:
        if key == result_key and boundary == "before":
            os._exit(75)
        result = original(self, key, artifact_id)
        if key == result_key and boundary == "after":
            os._exit(75)
        return result

    LearningStore.bind = crash_bind  # type: ignore[method-assign]
    asyncio.run(run_workflow(store, config, request))


if __name__ == "__main__":
    main()
