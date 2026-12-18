"""Application-scoped LLM concurrency budget for Gemini and Groq providers.

Provides independent, thread-safe, event-loop-agnostic permit pools for Gemini
and Groq so synchronous worker threads (e.g. ``asyncio.to_thread`` calls through
``LLMFallbackService``) and asynchronous coroutines (e.g. Agent 3 competitor
analysis and M1 idea understanding) share one truthful global concurrency limit
per provider within each application instance.

Key properties
--------------
- **Independent provider pools:** Gemini and Groq permits are tracked separately
  so Gemini-to-Groq fallback never holds a Gemini permit while waiting for Groq
  and never deadlocks or double-counts calls.
- **No event-loop affinity:** No ``asyncio.AbstractEventLoop`` is stored on the
  budget at initialization; each async caller resolves its running loop per call.
- **Strict FIFO fairness:** Synchronous and asynchronous waiters share one FIFO
  waiter queue per provider pool.
- **Bounded waiting & cancellation safety:** Both sync and async acquisition
  support explicit acquisition timeouts (and optional ``threading.Event``
  cancellation for sync waiters). Timed-out or cancelled waiters never leak
  permits and never initiate unintended late provider calls.
- **Synchronous thread limitation:** If a synchronous provider call has already
  started inside ``asyncio.to_thread``, cancelling the awaiting coroutine cannot
  terminate the underlying OS thread; the in-flight HTTP call remains bounded by
  its socket timeout and releases its permit in ``finally`` when it finishes.
"""

from __future__ import annotations

import asyncio
import math
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypeVar

from pydantic import BaseModel

from app.providers.llm.errors import ProviderFailure
from app.schemas.contracts import IdeaBrief, ProviderError, ProviderRunProvenance, ValidationRequest

T = TypeVar("T")
LLMProviderKey = Literal["gemini", "groq"]

DEFAULT_GEMINI_MAX_CONCURRENT = 3
DEFAULT_GROQ_MAX_CONCURRENT = 2
DEFAULT_LLM_ACQUIRE_TIMEOUT_SECONDS = 30.0

_CANCEL_POLL_INTERVAL_SECONDS = 0.02

_ACTIVE_CANCEL_EVENT: ContextVar[threading.Event | None] = ContextVar(
    "llm_budget_active_cancel_event",
    default=None,
)


def current_llm_cancel_event() -> threading.Event | None:
    """Return the active cancellation event bound to the current worker thread, if any."""
    return _ACTIVE_CANCEL_EVENT.get()


async def run_in_cancellable_thread(
    func: Callable[..., T],
    /,
    *args: Any,
    **kwargs: Any,
) -> T:
    """Run a sync callable in a worker thread with cooperative coroutine-cancellation signaling.

    When the awaiting coroutine is cancelled (or times out via ``asyncio.timeout``),
    the per-call ``threading.Event`` is immediately set before re-raising. Any
    ``BoundedStructuredLLMProvider`` waiting for a Gemini or Groq permit inside the
    worker thread observes the event, aborts without initiating a late provider
    request, and releases any race-granted permit cleanly.

    Note: If a synchronous HTTP request has already been dispatched, setting the
    event cannot forcibly terminate the OS thread; the in-flight call remains
    bounded by its socket timeout and releases its permit when it finishes.
    """
    cancel_event = threading.Event()

    def _runner() -> T:
        token = _ACTIVE_CANCEL_EVENT.set(cancel_event)
        try:
            return func(*args, **kwargs)
        finally:
            _ACTIVE_CANCEL_EVENT.reset(token)

    try:
        return await asyncio.to_thread(_runner)
    except BaseException:
        cancel_event.set()
        raise


class LLMConcurrencyError(Exception):
    """Base exception for LLM concurrency budget acquisition errors."""


class LLMConcurrencyTimeoutError(LLMConcurrencyError, TimeoutError):
    """Raised when acquiring a provider permit exceeds the configured timeout."""

    def __init__(self, provider: str, timeout_seconds: float) -> None:
        self.provider = provider
        self.timeout_seconds = timeout_seconds
        super().__init__(
            f"Timed out after {timeout_seconds:.2f}s waiting for a {provider} concurrency permit."
        )


class LLMConcurrencyCancelledError(LLMConcurrencyError):
    """Raised when a synchronous waiter is cancelled before acquiring a permit."""

    def __init__(self, provider: str) -> None:
        self.provider = provider
        super().__init__(f"Cancelled while waiting for a {provider} concurrency permit.")


class _BudgetConfigLike(Protocol):
    max_concurrent_gemini_calls: int
    max_concurrent_groq_calls: int
    llm_acquire_timeout_seconds: float


def _validate_positive_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer (>= 1).")
    return value


def _validate_positive_timeout(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number.")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"{name} must be a finite positive number.")
    return parsed


@dataclass
class _SyncWaiter:
    ready: threading.Event = field(default_factory=threading.Event)
    granted: bool = False
    cancelled: bool = False


@dataclass
class _AsyncWaiter:
    loop: asyncio.AbstractEventLoop
    future: asyncio.Future[None]


_Waiter = _SyncWaiter | _AsyncWaiter


class ProviderPermitPool:
    """Thread-safe, event-loop-agnostic FIFO permit pool for a single LLM provider."""

    def __init__(
        self,
        provider_name: str,
        max_concurrent_calls: int,
        *,
        default_acquire_timeout_seconds: float = DEFAULT_LLM_ACQUIRE_TIMEOUT_SECONDS,
    ) -> None:
        cleaned = provider_name.strip().lower()
        if not cleaned:
            raise ValueError("provider_name must be a non-empty string.")
        self._provider_name = cleaned
        self._capacity = _validate_positive_int(
            max_concurrent_calls, name="max_concurrent_calls"
        )
        self._default_acquire_timeout = _validate_positive_timeout(
            default_acquire_timeout_seconds,
            name="default_acquire_timeout_seconds",
        )
        self._available = self._capacity
        self._active = 0
        self._peak_active = 0
        self._total_acquisitions = 0
        self._total_timeouts = 0
        self._total_cancellations = 0
        self._lock = threading.Lock()
        self._waiters: deque[_Waiter] = deque()

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def default_acquire_timeout_seconds(self) -> float:
        return self._default_acquire_timeout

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

    @property
    def total_acquisitions(self) -> int:
        with self._lock:
            return self._total_acquisitions

    @property
    def total_timeouts(self) -> int:
        with self._lock:
            return self._total_timeouts

    @property
    def total_cancellations(self) -> int:
        with self._lock:
            return self._total_cancellations

    @property
    def pending_waiters(self) -> int:
        with self._lock:
            return len(self._waiters)

    def snapshot(self) -> dict[str, int | float]:
        """Return a thread-safe point-in-time telemetry snapshot."""
        with self._lock:
            return {
                "capacity": self._capacity,
                "available_permits": self._available,
                "active_calls": self._active,
                "peak_active_calls": self._peak_active,
                "total_acquisitions": self._total_acquisitions,
                "total_timeouts": self._total_timeouts,
                "total_cancellations": self._total_cancellations,
                "pending_waiters": len(self._waiters),
                "default_acquire_timeout_seconds": self._default_acquire_timeout,
            }

    # ------------------------------------------------------------------
    # Synchronous acquisition (worker threads / blocking callers)
    # ------------------------------------------------------------------

    def acquire_sync(
        self,
        timeout: float | None = None,
        *,
        cancel_event: threading.Event | None = None,
    ) -> None:
        """Acquire a permit synchronously with bounded wait and optional cancellation."""
        effective_timeout = (
            self._default_acquire_timeout
            if timeout is None
            else _validate_positive_timeout(timeout, name="timeout")
        )
        if cancel_event is not None and cancel_event.is_set():
            with self._lock:
                self._total_cancellations += 1
            raise LLMConcurrencyCancelledError(self._provider_name)

        waiter: _SyncWaiter | None = None
        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                self._total_cancellations += 1
                raise LLMConcurrencyCancelledError(self._provider_name)
            if self._available > 0 and not self._waiters:
                self._available -= 1
                self._active += 1
                self._total_acquisitions += 1
                if self._active > self._peak_active:
                    self._peak_active = self._active
                return
            waiter = _SyncWaiter()
            self._waiters.append(waiter)

        deadline = time.monotonic() + effective_timeout
        while True:
            if cancel_event is not None and cancel_event.is_set():
                self._abort_sync_waiter(waiter, cancelled=True)
                raise LLMConcurrencyCancelledError(self._provider_name)

            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                self._abort_sync_waiter(waiter, cancelled=False)
                raise LLMConcurrencyTimeoutError(self._provider_name, effective_timeout)

            wait_slice = (
                min(remaining, _CANCEL_POLL_INTERVAL_SECONDS)
                if cancel_event is not None
                else remaining
            )
            if waiter.ready.wait(timeout=wait_slice):
                if cancel_event is not None and cancel_event.is_set():
                    # Permit was granted right as cancellation fired: release immediately
                    # so no late provider call starts and no permit leaks.
                    self._release_permit(decrement_active=True)
                    with self._lock:
                        self._total_cancellations += 1
                    raise LLMConcurrencyCancelledError(self._provider_name)
                return

    def _abort_sync_waiter(self, waiter: _SyncWaiter, *, cancelled: bool) -> None:
        release_needed = False
        with self._lock:
            if waiter.granted:
                # Race: a releaser granted this waiter right as timeout/cancel fired.
                release_needed = True
            else:
                waiter.cancelled = True
                try:
                    self._waiters.remove(waiter)
                except ValueError:
                    pass
            if cancelled:
                self._total_cancellations += 1
            else:
                self._total_timeouts += 1
        if release_needed:
            self._release_permit(decrement_active=True)

    @contextmanager
    def sync_permit(
        self,
        timeout: float | None = None,
        *,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[ProviderPermitPool]:
        """Context manager guaranteeing permit release for synchronous callers."""
        self.acquire_sync(timeout=timeout, cancel_event=cancel_event)
        try:
            yield self
        finally:
            self.release()

    # ------------------------------------------------------------------
    # Asynchronous acquisition (never blocks the event loop)
    # ------------------------------------------------------------------

    async def acquire_async(self, timeout: float | None = None) -> None:
        """Acquire a permit asynchronously with bounded wait and cancellation safety."""
        effective_timeout = (
            self._default_acquire_timeout
            if timeout is None
            else _validate_positive_timeout(timeout, name="timeout")
        )
        loop = asyncio.get_running_loop()
        waiter: _AsyncWaiter | None = None
        with self._lock:
            if self._available > 0 and not self._waiters:
                self._available -= 1
                self._active += 1
                self._total_acquisitions += 1
                if self._active > self._peak_active:
                    self._peak_active = self._active
                return
            fut: asyncio.Future[None] = loop.create_future()
            waiter = _AsyncWaiter(loop=loop, future=fut)
            self._waiters.append(waiter)

        try:
            async with asyncio.timeout(effective_timeout):
                await waiter.future
        except TimeoutError as exc:
            self._abort_async_waiter(waiter, cancelled=False)
            raise LLMConcurrencyTimeoutError(self._provider_name, effective_timeout) from exc
        except BaseException:
            self._abort_async_waiter(waiter, cancelled=True)
            raise

    def _abort_async_waiter(self, waiter: _AsyncWaiter, *, cancelled: bool) -> None:
        fut = waiter.future
        # If the future already resolved with a permit before timeout/cancellation
        # interrupted await, we own that permit and must release it immediately.
        if fut.done() and not fut.cancelled():
            self._release_permit(decrement_active=True)
            with self._lock:
                if cancelled:
                    self._total_cancellations += 1
                else:
                    self._total_timeouts += 1
            return

        if not fut.done():
            fut.cancel()
        with self._lock:
            try:
                self._waiters.remove(waiter)
            except ValueError:
                # Already popped by _release_permit; _complete_async_waiter will
                # observe fut.done() and return the reserved permit cleanly.
                pass
            if cancelled:
                self._total_cancellations += 1
            else:
                self._total_timeouts += 1

    @asynccontextmanager
    async def async_permit(
        self,
        timeout: float | None = None,
    ) -> AsyncIterator[ProviderPermitPool]:
        """Async context manager guaranteeing permit release for async callers."""
        await self.acquire_async(timeout=timeout)
        try:
            yield self
        finally:
            self.release()

    # ------------------------------------------------------------------
    # Permit release & FIFO handoff
    # ------------------------------------------------------------------

    def release(self) -> None:
        """Release one previously acquired permit."""
        self._release_permit(decrement_active=True)

    def _complete_async_waiter(self, fut: asyncio.Future[None]) -> None:
        if fut.done():
            # Waiter timed out or was cancelled before the callback ran; return permit.
            self._release_permit(decrement_active=True)
            return
        with self._lock:
            self._total_acquisitions += 1
        fut.set_result(None)

    def _release_permit(self, *, decrement_active: bool) -> None:
        with self._lock:
            if decrement_active:
                if self._active <= 0:
                    raise ValueError(
                        f"ProviderPermitPool({self._provider_name!r}) released too many times."
                    )
                self._active -= 1

            while self._waiters:
                waiter = self._waiters.popleft()
                if isinstance(waiter, _SyncWaiter):
                    if waiter.cancelled:
                        continue
                    waiter.granted = True
                    self._active += 1
                    self._total_acquisitions += 1
                    if self._active > self._peak_active:
                        self._peak_active = self._active
                    waiter.ready.set()
                    return

                # _AsyncWaiter handoff
                if waiter.future.done():
                    continue
                self._active += 1
                if self._active > self._peak_active:
                    self._peak_active = self._active
                try:
                    waiter.loop.call_soon_threadsafe(
                        self._complete_async_waiter,
                        waiter.future,
                    )
                    return
                except RuntimeError:
                    # Event loop is already closed; undo active reservation and try next.
                    self._active -= 1
                    continue

            if self._available >= self._capacity:
                raise ValueError(
                    f"ProviderPermitPool({self._provider_name!r}) released too many times."
                )
            self._available += 1


class LLMConcurrencyBudget:
    """Application-scoped concurrency budget with independent Gemini and Groq pools."""

    def __init__(
        self,
        *,
        gemini_max_concurrent: int = DEFAULT_GEMINI_MAX_CONCURRENT,
        groq_max_concurrent: int = DEFAULT_GROQ_MAX_CONCURRENT,
        acquire_timeout_seconds: float = DEFAULT_LLM_ACQUIRE_TIMEOUT_SECONDS,
    ) -> None:
        self._gemini = ProviderPermitPool(
            "gemini",
            gemini_max_concurrent,
            default_acquire_timeout_seconds=acquire_timeout_seconds,
        )
        self._groq = ProviderPermitPool(
            "groq",
            groq_max_concurrent,
            default_acquire_timeout_seconds=acquire_timeout_seconds,
        )

    @classmethod
    def from_config(cls, config: _BudgetConfigLike) -> LLMConcurrencyBudget:
        """Create a dedicated application-scoped budget from ApplicationConfig."""
        return cls(
            gemini_max_concurrent=config.max_concurrent_gemini_calls,
            groq_max_concurrent=config.max_concurrent_groq_calls,
            acquire_timeout_seconds=config.llm_acquire_timeout_seconds,
        )

    @property
    def gemini(self) -> ProviderPermitPool:
        return self._gemini

    @property
    def groq(self) -> ProviderPermitPool:
        return self._groq

    def pool_for(self, provider_name: str) -> ProviderPermitPool:
        normalized = provider_name.strip().lower()
        if normalized == "gemini":
            return self._gemini
        if normalized == "groq":
            return self._groq
        raise ValueError(
            f"Unsupported LLM concurrency budget provider: {provider_name!r}. "
            "Expected 'gemini' or 'groq'."
        )

    def acquire_sync(
        self,
        provider_name: str,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        self.pool_for(provider_name).acquire_sync(timeout=timeout, cancel_event=cancel_event)

    def release(self, provider_name: str) -> None:
        self.pool_for(provider_name).release()

    def sync_permit(
        self,
        provider_name: str,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ):
        return self.pool_for(provider_name).sync_permit(
            timeout=timeout,
            cancel_event=cancel_event,
        )

    async def acquire_async(
        self,
        provider_name: str,
        *,
        timeout: float | None = None,
    ) -> None:
        await self.pool_for(provider_name).acquire_async(timeout=timeout)

    def async_permit(
        self,
        provider_name: str,
        *,
        timeout: float | None = None,
    ):
        return self.pool_for(provider_name).async_permit(timeout=timeout)

    def snapshot(self) -> dict[str, dict[str, int | float]]:
        return {
            "gemini": self._gemini.snapshot(),
            "groq": self._groq.snapshot(),
        }


# ---------------------------------------------------------------------------
# Provider Boundary Adapters
# ---------------------------------------------------------------------------


class BoundedStructuredLLMProvider:
    """Adapter bounding a synchronous StructuredLLMProvider (Gemini or Groq)."""

    def __init__(
        self,
        provider: Any,
        budget: LLMConcurrencyBudget,
        *,
        provider_name: str | None = None,
        acquire_timeout_seconds: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        resolved_name = (
            provider_name
            if provider_name is not None
            else str(getattr(provider, "provider_name", "")).strip().lower()
        )
        # Validate provider key upfront against budget pools.
        budget.pool_for(resolved_name)
        self._provider = provider
        self._budget = budget
        self.provider_name = resolved_name
        self._acquire_timeout_seconds = (
            None
            if acquire_timeout_seconds is None
            else _validate_positive_timeout(
                acquire_timeout_seconds, name="acquire_timeout_seconds"
            )
        )
        self._cancel_event = cancel_event

    @property
    def wrapped_provider(self) -> Any:
        return self._provider

    @property
    def budget(self) -> LLMConcurrencyBudget:
        return self._budget

    def get_model(self) -> str:
        if hasattr(self._provider, "get_model"):
            return str(self._provider.get_model())
        return "unknown"

    def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
        cancel_event: threading.Event | None = None,
    ) -> str:
        effective_cancel = (
            cancel_event
            if cancel_event is not None
            else (
                self._cancel_event
                if self._cancel_event is not None
                else current_llm_cancel_event()
            )
        )
        if effective_cancel is not None and effective_cancel.is_set():
            raise LLMConcurrencyCancelledError(self.provider_name)

        with self._budget.sync_permit(
            self.provider_name,
            timeout=self._acquire_timeout_seconds,
            cancel_event=effective_cancel,
        ):
            if effective_cancel is not None and effective_cancel.is_set():
                raise LLMConcurrencyCancelledError(self.provider_name)
            return self._provider.generate_json(
                prompt=prompt,
                system_instruction=system_instruction,
                response_schema=response_schema,
                temperature=temperature,
            )


def wrap_structured_llm_provider(
    provider: Any,
    budget: LLMConcurrencyBudget,
    *,
    provider_name: str | None = None,
    acquire_timeout_seconds: float | None = None,
) -> Any:
    """Wrap a StructuredLLMProvider with budget enforcement without double-wrapping."""
    if isinstance(provider, BoundedStructuredLLMProvider) and provider.budget is budget:
        return provider
    return BoundedStructuredLLMProvider(
        provider,
        budget,
        provider_name=provider_name,
        acquire_timeout_seconds=acquire_timeout_seconds,
    )


class BoundedCompetitorAnalysisProvider:
    """Adapter bounding async Agent 3 Gemini competitor analysis calls."""

    def __init__(
        self,
        provider: Any,
        budget: LLMConcurrencyBudget,
        *,
        acquire_timeout_seconds: float | None = None,
    ) -> None:
        self._provider = provider
        self._budget = budget
        self._acquire_timeout_seconds = (
            None
            if acquire_timeout_seconds is None
            else _validate_positive_timeout(
                acquire_timeout_seconds, name="acquire_timeout_seconds"
            )
        )

    @property
    def wrapped_provider(self) -> Any:
        return self._provider

    @property
    def budget(self) -> LLMConcurrencyBudget:
        return self._budget

    async def analyse(
        self,
        idea: str,
        snippets: list[dict[str, Any]],
        *,
        context: Any = None,
    ) -> Any:
        try:
            async with self._budget.async_permit(
                "gemini",
                timeout=self._acquire_timeout_seconds,
            ):
                if context is None:
                    return await self._provider.analyse(idea, snippets)
                return await self._provider.analyse(idea, snippets, context=context)
        except LLMConcurrencyTimeoutError as exc:
            raise ProviderFailure(
                ProviderError(
                    provider="gemini",
                    stage="idea_understanding",
                    code="timeout",
                    message=(
                        "Gemini competitor analysis timed out waiting for concurrency capacity."
                    ),
                    retryable=True,
                )
            ) from exc

    async def aclose(self) -> None:
        close = getattr(self._provider, "aclose", None)
        if callable(close):
            await close()


class BoundedIdeaUnderstandingProvider:
    """Adapter bounding async M1 Gemini idea-understanding calls."""

    def __init__(
        self,
        provider: Any,
        budget: LLMConcurrencyBudget,
        *,
        acquire_timeout_seconds: float | None = None,
    ) -> None:
        self._provider = provider
        self._budget = budget
        self._acquire_timeout_seconds = (
            None
            if acquire_timeout_seconds is None
            else _validate_positive_timeout(
                acquire_timeout_seconds, name="acquire_timeout_seconds"
            )
        )

    @property
    def wrapped_provider(self) -> Any:
        return self._provider

    @property
    def budget(self) -> LLMConcurrencyBudget:
        return self._budget

    @property
    def provenance(self) -> ProviderRunProvenance:
        return self._provider.provenance

    async def extract_idea_brief(self, request: ValidationRequest) -> IdeaBrief:
        try:
            async with self._budget.async_permit(
                "gemini",
                timeout=self._acquire_timeout_seconds,
            ):
                return await self._provider.extract_idea_brief(request)
        except LLMConcurrencyTimeoutError as exc:
            raise ProviderFailure(
                ProviderError(
                    provider="gemini",
                    stage="idea_understanding",
                    code="timeout",
                    message=(
                        "Gemini request timed out waiting for concurrency capacity. "
                        "Try again later."
                    ),
                    retryable=True,
                )
            ) from exc

    async def aclose(self) -> None:
        close = getattr(self._provider, "aclose", None)
        if callable(close):
            await close()


__all__ = [
    "DEFAULT_GEMINI_MAX_CONCURRENT",
    "DEFAULT_GROQ_MAX_CONCURRENT",
    "DEFAULT_LLM_ACQUIRE_TIMEOUT_SECONDS",
    "BoundedCompetitorAnalysisProvider",
    "BoundedIdeaUnderstandingProvider",
    "BoundedStructuredLLMProvider",
    "LLMConcurrencyBudget",
    "LLMConcurrencyCancelledError",
    "LLMConcurrencyError",
    "LLMConcurrencyTimeoutError",
    "LLMProviderKey",
    "ProviderPermitPool",
    "current_llm_cancel_event",
    "run_in_cancellable_thread",
    "wrap_structured_llm_provider",
]
