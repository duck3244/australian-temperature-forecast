"""
In-memory training job registry. Events are appended to a monotonic list;
SSE subscribers replay from index 0 and wait on a signal for new items.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import AsyncIterator

log = logging.getLogger(__name__)


@dataclass
class TrainingJob:
    id: str
    status: str = "pending"  # pending | running | completed | failed | cancelled
    events: list[dict] = field(default_factory=list)
    result: dict | None = None
    error: str | None = None
    config: dict | None = None
    started_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    finished_at: str | None = None
    loop: asyncio.AbstractEventLoop | None = None
    cancel_requested: bool = False
    _signal: asyncio.Event = field(default_factory=asyncio.Event)

    def record(self, event: dict) -> None:
        """Append an event and wake any waiting streams. Thread-safe."""
        self.events.append(event)
        if self.loop is None:
            return
        try:
            self.loop.call_soon_threadsafe(self._signal.set)
        except RuntimeError:
            log.debug("event loop closed; dropping signal")

    async def stream(self) -> AsyncIterator[dict]:
        terminal = {"done", "error", "cancelled"}
        idx = 0
        while True:
            while idx < len(self.events):
                event = self.events[idx]
                idx += 1
                yield event
                if event.get("type") in terminal:
                    return
            await self._signal.wait()
            self._signal.clear()


class TrainingRegistry:
    def __init__(self) -> None:
        self._jobs: dict[str, TrainingJob] = {}

    def create(self, loop: asyncio.AbstractEventLoop) -> TrainingJob:
        job = TrainingJob(id=str(uuid.uuid4()), loop=loop)
        self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> TrainingJob | None:
        return self._jobs.get(job_id)

    def list_jobs(self) -> list[TrainingJob]:
        return list(self._jobs.values())


registry = TrainingRegistry()
