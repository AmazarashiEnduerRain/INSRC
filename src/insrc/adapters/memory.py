"""Single-process event validation, with no durability or concurrent-writer claims."""

from uuid import UUID

from insrc.domain.codec import require
from insrc.domain.contracts import RolloutEvent
from insrc.domain.projection import replay


class MemoryEventSink:
    def __init__(self) -> None:
        self._runs: dict[UUID, tuple[RolloutEvent, ...]] = {}
        self._event_ids: set[UUID] = set()

    def read(self, run_id: UUID) -> tuple[RolloutEvent, ...]:
        return self._runs.get(run_id, ())

    def append(self, event: RolloutEvent) -> None:
        require(event.event_id not in self._event_ids, "Duplicate event identity")
        candidate = (*self.read(event.run_id), event)
        replay(candidate)
        self._runs[event.run_id] = candidate
        self._event_ids.add(event.event_id)
