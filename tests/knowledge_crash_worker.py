"""Abrupt process exit at an actual knowledge transaction boundary."""

import os
import sys
from pathlib import Path

from insrc.domain.codec import from_json, to_json
from insrc.knowledge.contracts import KnowledgeCommand
from insrc.knowledge.repository import KnowledgeStore

CRASH_EXIT_CODE = 73


def main() -> None:
    root, command_file, boundary = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    command = from_json(command_file.read_text(encoding="utf-8"), KnowledgeCommand)

    def fault_hook(point: str) -> None:
        if point == boundary:
            os._exit(CRASH_EXIT_CODE)

    with KnowledgeStore(root, fault_hook=fault_hook) as store:
        receipt = store.execute(command)
        print(to_json(receipt), flush=True)


if __name__ == "__main__":
    main()
