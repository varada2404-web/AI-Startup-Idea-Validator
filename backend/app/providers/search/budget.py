"""Process-wide provider-call concurrency budget shared by sync threads and async tasks."""

from __future__ import annotations

import asyncio
import threading
from collections import deque
from types import TracebackType


class UnifiedProviderCallBudget:
    """Unified bounded concurrency permit pool for synchronous threads and async tasks.

    Replaces separate sync and async semaphores so simultaneous Tavily/provider
    calls across Agent 1 (sync thread pool), Agent 2 (sync thread), Agent 3
    (async tasks), and M1 validation runs cannot exceed ``max_concurrent_calls``.

    Properties:
    - Never blocks the asyncio event loop: async waiters suspend on an
      ``asyncio.Future`` and are resumed via ``loop.call_soon_threadsafe``.
    - Thread-safe across concurrent sync worker threads and event loops.
    - Cancellation-safe: if an async waiter is cancelled before or during permit
      handoff, the reserved permit is immediately transferred to the next waiter
      or returned to the pool with zero permit leaks.
    """

    def __init__(self, max_concurrent_calls: int) -> None:
        if isinstance(max_concurrent_calls, bool) or not isinstance(max_concurrent_calls, int):
            raise ValueError("max_concurrent_calls must be a positive integer.")
        if max_concurrent_calls < 1:
            raise ValueError("max_concurrent_calls must be at least 1.")
        self._capacity = max_concurrent_calls
        self._available = max_concurrent_calls
        self._active = 0
        self._peak_active = 0
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._async_waiters: deque[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = (
            deque()
        )
        self._sync_waiters = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def active_calls(self) -> int:
        with self._lock:
            return self._active

    @property
    def available_permits(self) -> int:
        with self._lock:
            return self._available

    @property
    def peak_active_calls(self) -> int:
        with self._lock:
            return self._peak_active

    # ------------------------------------------------------------------
    # Synchronous context manager (for worker threads only)
    # ------------------------------------------------------------------

    def acquire_sync(self) -> None:
        with self._cond:
            while self._available <= 0:
                self._sync_waiters += 1
                try:
                    self._cond.wait()
                finally:
                    self._sync_waiters -= 1
            self._available -= 1
            self._active += 1
            if self._active > self._peak_active:
                self._peak_active = self._active

    def release(self) -> None:
        self._release_permit(decrement_active=True)

    def __enter__(self) -> UnifiedProviderCallBudget:
        self.acquire_sync()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc_type, exc, tb
        self.release()

    # ------------------------------------------------------------------
    # Asynchronous context manager (never blocks the event loop)
    # ------------------------------------------------------------------

    async def acquire_async(self) -> None:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] | None = None
        with self._cond:
            if self._available > 0 and not self._async_waiters:
                self._available -= 1
                self._active += 1
                if self._active > self._peak_active:
                    self._peak_active = self._active
            else:
                fut = loop.create_future()
                self._async_waiters.append((loop, fut))

        if fut is not None:
            try:
                await fut
            except BaseException:
                # If the future already completed normally right before cancellation
                # interrupted await, we own the transferred permit and must release it.
                if fut.done() and not fut.cancelled():
                    self._release_permit(decrement_active=True)
                else:
                    if not fut.done():
                        fut.cancel()
                    with self._cond:
                        try:
                            self._async_waiters.remove((loop, fut))
                        except ValueError:
                            # Already popped by _release_permit; _complete_async_waiter
                            # will observe fut.cancelled() and return the permit.
                            pass
                raise

    async def __aenter__(self) -> UnifiedProviderCallBudget:
        await self.acquire_async()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc_type, exc, tb
        self.release()

    # ------------------------------------------------------------------
    # Internal permit handoff
    # ------------------------------------------------------------------

    def _complete_async_waiter(self, fut: asyncio.Future[None]) -> None:
        if fut.done():
            # Waiter was cancelled before handoff ran; return reserved permit cleanly.
            self._release_permit(decrement_active=True)
            return
        fut.set_result(None)

    def _release_permit(self, *, decrement_active: bool) -> None:
        with self._cond:
            if decrement_active and self._active > 0:
                self._active -= 1
            while self._async_waiters:
                waiter_loop, waiter_fut = self._async_waiters.popleft()
                if waiter_fut.done():
                    continue
                # Reserve active slot for the woken async waiter until it finishes
                # or _complete_async_waiter sees cancellation and releases it.
                self._active += 1
                if self._active > self._peak_active:
                    self._peak_active = self._active
                try:
                    waiter_loop.call_soon_threadsafe(
                        self._complete_async_waiter, waiter_fut
                    )
                    return
                except RuntimeError:
                    # Event loop is already closed; undo active reservation and try next.
                    self._active -= 1
                    continue
            if self._available >= self._capacity:
                raise ValueError("UnifiedProviderCallBudget released too many times.")
            self._available += 1
            if self._sync_waiters > 0:
                self._cond.notify()


__all__ = ["UnifiedProviderCallBudget"]
