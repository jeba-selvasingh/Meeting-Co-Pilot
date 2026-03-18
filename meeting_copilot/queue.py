from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any


@dataclass
class _QueueTask:
    func: Callable[[], Awaitable[Any]]
    future: asyncio.Future


class PriorityTaskQueue:
    """Two-lane queue: high lane is isolated from low lane work."""

    def __init__(self) -> None:
        self._high_queue: asyncio.Queue[_QueueTask | None] = asyncio.Queue()
        self._low_queue: asyncio.Queue[_QueueTask | None] = asyncio.Queue()
        self._workers: list[asyncio.Task[Any]] = []
        self._running = False

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._workers = [
            asyncio.create_task(self._worker(self._high_queue), name="high-priority-worker"),
            asyncio.create_task(self._worker(self._low_queue), name="low-priority-worker"),
        ]

    async def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        await self._high_queue.put(None)
        await self._low_queue.put(None)
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers = []

    async def submit(self, priority: str, func: Callable[[], Awaitable[Any]]) -> Any:
        if not self._running:
            await self.start()
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        payload = _QueueTask(func=func, future=future)
        if priority == "high":
            await self._high_queue.put(payload)
        else:
            await self._low_queue.put(payload)
        return await future

    async def _worker(self, queue: asyncio.Queue[_QueueTask | None]) -> None:
        while True:
            item = await queue.get()
            try:
                if item is None:
                    return
                result = await item.func()
                if not item.future.done():
                    item.future.set_result(result)
            except Exception as exc:  # pragma: no cover
                if item is not None and not item.future.done():
                    item.future.set_exception(exc)
            finally:
                queue.task_done()
