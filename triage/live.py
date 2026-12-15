
from __future__ import annotations

import asyncio
import json
from typing import Any


class Broadcaster:
    def __init__(self, max_queue: int = 100):
        self.loop: asyncio.AbstractEventLoop | None = None
        self.clients: set[asyncio.Queue] = set()
        self.max_queue = max_queue
        self.published = 0

    def attach(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=self.max_queue)
        self.clients.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self.clients.discard(q)

    def _deliver(self, message: str) -> None:
        for q in list(self.clients):
            if q.full():
                q.get_nowait()
            q.put_nowait(message)

    def publish(self, event: dict[str, Any]) -> None:
        self.published += 1
        if self.loop is None or self.loop.is_closed() or not self.clients:
            return
        message = json.dumps(event, default=str)
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self.loop:
            self._deliver(message)
        else:
            self.loop.call_soon_threadsafe(self._deliver, message)
