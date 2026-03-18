from __future__ import annotations

import asyncio
import queue
import threading
from collections.abc import AsyncGenerator, Callable, Iterator
from typing import Any
from collections.abc import Awaitable


class AsyncRuntime:
    """Runs coroutines on a persistent background event loop."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="meeting-copilot-async-runtime")
        self._started = threading.Event()
        self._stopped = False
        self._thread.start()
        self._started.wait(timeout=5)

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._started.set()
        self._loop.run_forever()

    def run(self, coro: Awaitable[Any]) -> Any:
        if self._stopped:
            raise RuntimeError("AsyncRuntime has been stopped.")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()

    def run_stream(self, agen_factory: Callable[[], AsyncGenerator[str, None]]) -> Iterator[str]:
        """Drain an async generator on the background loop, yielding tokens synchronously."""
        if self._stopped:
            raise RuntimeError("AsyncRuntime has been stopped.")

        token_queue: queue.Queue[str | None] = queue.Queue()

        async def _drain() -> None:
            agen = agen_factory()
            try:
                async for token in agen:
                    token_queue.put(token)
            finally:
                token_queue.put(None)  # sentinel

        asyncio.run_coroutine_threadsafe(_drain(), self._loop)

        while True:
            token = token_queue.get()
            if token is None:
                break
            yield token

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)
        self._loop.close()
