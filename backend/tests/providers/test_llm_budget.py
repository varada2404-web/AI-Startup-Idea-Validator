"""Comprehensive offline tests for application-scoped LLMConcurrencyBudget and provider wiring.

Covers:
- Configuration validation and env loading in ApplicationConfig
- Independent Gemini and Groq permit pools for sync, async, and mixed callers
- Strict Gemini -> Groq fallback permit release ordering (no simultaneous holds)
- Acquisition timeout and cancellation safety (zero permit leaks, zero late calls)
- Already-running sync worker permit retention until actual completion
- Application-scoped sharing, multi-app isolation, DEMO zero-permit guarantee,
  and LIVE Phase 1 + strategic-agent integration with mocked providers only
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError

from app.agents.gtm_strategy import GTMStrategyAgent
from app.agents.mvp_recommendation import MVPRecommendationAgent
from app.agents.orchestrator.schemas import AgentStatus, StartupSubmission
from app.agents.swot_risk import SWOTRiskAgent
from app.config.settings import ApplicationConfig, load_config
from app.graph.aggregator import aggregate_research_outputs
from app.graph.grounding import build_phase2_research_input
from app.main import (
    create_app,
    get_agent1_runner,
    get_gemini_provider,
    get_groq_provider,
    get_llm_service,
    get_market_analysis_agent,
)
from app.providers.gemini import GeminiRateLimitError, GeminiTimeoutError, GeminiUnavailableError
from app.providers.groq import GroqUnavailableError
from app.providers.llm.competitor_analysis import CompetitorAnalysisOutput
from app.providers.llm.errors import ProviderFailure
from app.providers.llm_budget import (
    BoundedCompetitorAnalysisProvider,
    BoundedIdeaUnderstandingProvider,
    BoundedStructuredLLMProvider,
    LLMConcurrencyBudget,
    LLMConcurrencyCancelledError,
    LLMConcurrencyTimeoutError,
    ProviderPermitPool,
    wrap_structured_llm_provider,
)
from app.providers.llm_router import LLMAllProvidersFailedError, LLMFallbackService
from app.schemas.contracts import (
    Hypothesis,
    IdeaBrief,
    Provenance,
    ProviderRunProvenance,
    ValidationRequest,
)


class _SampleSchema(BaseModel):
    answer: str


class _BlockingSyncProvider:
    """Thread-safe stub implementing StructuredLLMProvider for concurrency tests."""

    def __init__(
        self,
        provider_name: str,
        model: str,
        *,
        response_json: str = '{"answer": "ok"}',
        error: Exception | None = None,
        hold_seconds: float = 0.0,
        entered_event: threading.Event | None = None,
        release_event: threading.Event | None = None,
        on_call: Any = None,
    ) -> None:
        self.provider_name = provider_name
        self._model = model
        self._response_json = response_json
        self._error = error
        self._hold_seconds = hold_seconds
        self._entered_event = entered_event
        self._release_event = release_event
        self._on_call = on_call
        self._lock = threading.Lock()
        self.active = 0
        self.peak_active = 0
        self.calls = 0

    def get_model(self) -> str:
        return self._model

    def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
    ) -> str:
        del prompt, system_instruction, response_schema, temperature
        with self._lock:
            self.calls += 1
            self.active += 1
            if self.active > self.peak_active:
                self.peak_active = self.active
        try:
            if self._on_call is not None:
                self._on_call()
            if self._entered_event is not None:
                self._entered_event.set()
            if self._release_event is not None:
                self._release_event.wait(timeout=5.0)
            if self._hold_seconds > 0:
                time.sleep(self._hold_seconds)
            if self._error is not None:
                raise self._error
            return self._response_json
        finally:
            with self._lock:
                self.active -= 1


# ---------------------------------------------------------------------------
# 1. Configuration & Validation Tests
# ---------------------------------------------------------------------------


class TestLLMBudgetConfigAndValidation:
    def test_application_config_defaults_and_env_loading(self):
        cfg = ApplicationConfig()
        assert cfg.max_concurrent_gemini_calls == 3
        assert cfg.max_concurrent_groq_calls == 2
        assert cfg.llm_acquire_timeout_seconds == 30.0

        loaded = load_config(
            {
                "VALIDATOR_MODE": "demo",
                "MAX_CONCURRENT_GEMINI_CALLS": "4",
                "MAX_CONCURRENT_GROQ_CALLS": "3",
                "LLM_ACQUIRE_TIMEOUT_SECONDS": "12.5",
            }
        )
        assert loaded.max_concurrent_gemini_calls == 4
        assert loaded.max_concurrent_groq_calls == 3
        assert loaded.llm_acquire_timeout_seconds == 12.5

        budget = LLMConcurrencyBudget.from_config(loaded)
        assert budget.gemini.capacity == 4
        assert budget.groq.capacity == 3
        assert budget.gemini.default_acquire_timeout_seconds == 12.5
        assert budget.groq.default_acquire_timeout_seconds == 12.5

    def test_rejects_invalid_limits_and_timeouts(self):
        with pytest.raises(ValidationError):
            ApplicationConfig(max_concurrent_gemini_calls=0)
        with pytest.raises(ValidationError):
            ApplicationConfig(max_concurrent_groq_calls=9)
        with pytest.raises(ValidationError):
            ApplicationConfig(llm_acquire_timeout_seconds=0)

        with pytest.raises(ValueError):
            LLMConcurrencyBudget(gemini_max_concurrent=0)
        with pytest.raises(ValueError):
            LLMConcurrencyBudget(groq_max_concurrent=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            LLMConcurrencyBudget(acquire_timeout_seconds=float("nan"))
        with pytest.raises(ValueError):
            LLMConcurrencyBudget(acquire_timeout_seconds=-1.0)

        budget = LLMConcurrencyBudget()
        with pytest.raises(ValueError, match="Unsupported LLM concurrency budget provider"):
            budget.pool_for("openai")


# ---------------------------------------------------------------------------
# 2. Permit Pool & Concurrency Enforcement Tests (Sync, Async, Mixed)
# ---------------------------------------------------------------------------


class TestLLMConcurrencyBudgetCore:
    def test_concurrent_sync_calls_never_exceed_gemini_and_groq_limits(self):
        budget = LLMConcurrencyBudget(
            gemini_max_concurrent=2,
            groq_max_concurrent=1,
            acquire_timeout_seconds=5.0,
        )
        gemini_raw = _BlockingSyncProvider("gemini", "g-model", hold_seconds=0.04)
        groq_raw = _BlockingSyncProvider("groq", "q-model", hold_seconds=0.04)
        gemini = BoundedStructuredLLMProvider(gemini_raw, budget)
        groq = BoundedStructuredLLMProvider(groq_raw, budget)

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(gemini.generate_json, "p") for _ in range(6)]
            assert all(f.result() == '{"answer": "ok"}' for f in futs)

        assert gemini_raw.calls == 6
        assert gemini_raw.peak_active == 2
        assert budget.gemini.peak_active_calls == 2
        assert budget.gemini.active_calls == 0
        assert budget.gemini.available_permits == 2

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(groq.generate_json, "p") for _ in range(4)]
            assert all(f.result() == '{"answer": "ok"}' for f in futs)

        assert groq_raw.calls == 4
        assert groq_raw.peak_active == 1
        assert budget.groq.peak_active_calls == 1
        assert budget.groq.active_calls == 0
        assert budget.groq.available_permits == 1

    def test_gemini_and_groq_limits_operate_independently(self):
        budget = LLMConcurrencyBudget(
            gemini_max_concurrent=1,
            groq_max_concurrent=1,
            acquire_timeout_seconds=2.0,
        )
        # Hold the sole Gemini permit; Groq must still acquire immediately.
        with budget.sync_permit("gemini"):
            assert budget.gemini.available_permits == 0
            assert budget.groq.available_permits == 1
            with budget.sync_permit("groq", timeout=0.2):
                assert budget.gemini.active_calls == 1
                assert budget.groq.active_calls == 1
        assert budget.gemini.active_calls == 0
        assert budget.groq.active_calls == 0

    def test_permits_release_after_exceptions(self):
        budget = LLMConcurrencyBudget(gemini_max_concurrent=1, groq_max_concurrent=1)
        failing_gemini = BoundedStructuredLLMProvider(
            _BlockingSyncProvider("gemini", "g", error=GeminiUnavailableError("503")),
            budget,
        )
        with pytest.raises(GeminiUnavailableError):
            failing_gemini.generate_json("p")

        assert budget.gemini.active_calls == 0
        assert budget.gemini.available_permits == 1
        assert budget.gemini.total_acquisitions == 1

    @pytest.mark.asyncio
    async def test_concurrent_async_calls_respect_limits_and_release_on_exception(self):
        budget = LLMConcurrencyBudget(
            gemini_max_concurrent=2,
            groq_max_concurrent=1,
            acquire_timeout_seconds=5.0,
        )
        active = 0
        peak = 0

        async def _worker(should_fail: bool) -> str:
            nonlocal active, peak
            async with budget.async_permit("gemini"):
                active += 1
                peak = max(peak, active)
                try:
                    await asyncio.sleep(0.03)
                    if should_fail:
                        raise RuntimeError("boom")
                    return "ok"
                finally:
                    active -= 1

        results = await asyncio.gather(
            _worker(False),
            _worker(True),
            _worker(False),
            _worker(False),
            _worker(True),
            return_exceptions=True,
        )
        assert sum(1 for r in results if r == "ok") == 3
        assert sum(1 for r in results if isinstance(r, RuntimeError)) == 2
        assert peak == 2
        assert budget.gemini.peak_active_calls == 2
        assert budget.gemini.active_calls == 0
        assert budget.gemini.available_permits == 2

    @pytest.mark.asyncio
    async def test_sync_and_async_callers_share_single_capacity_pool(self):
        budget = LLMConcurrencyBudget(
            gemini_max_concurrent=2,
            groq_max_concurrent=1,
            acquire_timeout_seconds=5.0,
        )
        lock = threading.Lock()
        combined_active = 0
        combined_peak = 0

        def _sync_work() -> str:
            nonlocal combined_active, combined_peak
            with budget.sync_permit("gemini"):
                with lock:
                    combined_active += 1
                    combined_peak = max(combined_peak, combined_active)
                try:
                    time.sleep(0.04)
                    return "sync"
                finally:
                    with lock:
                        combined_active -= 1

        async def _async_work() -> str:
            nonlocal combined_active, combined_peak
            async with budget.async_permit("gemini"):
                with lock:
                    combined_active += 1
                    combined_peak = max(combined_peak, combined_active)
                try:
                    await asyncio.sleep(0.04)
                    return "async"
                finally:
                    with lock:
                        combined_active -= 1

        outcomes = await asyncio.gather(
            asyncio.to_thread(_sync_work),
            _async_work(),
            asyncio.to_thread(_sync_work),
            _async_work(),
            asyncio.to_thread(_sync_work),
            _async_work(),
        )
        assert outcomes.count("sync") == 3
        assert outcomes.count("async") == 3
        assert combined_peak <= 2
        assert budget.gemini.peak_active_calls == 2
        assert budget.gemini.active_calls == 0
        assert budget.gemini.available_permits == 2


# ---------------------------------------------------------------------------
# 3. Gemini -> Groq Fallback & Provider Adapter Tests
# ---------------------------------------------------------------------------


class TestFallbackAndProviderAdapters:
    def test_gemini_success_does_not_invoke_groq_or_consume_groq_permits(self):
        budget = LLMConcurrencyBudget(gemini_max_concurrent=2, groq_max_concurrent=1)
        gemini = _BlockingSyncProvider("gemini", "gemini-2.5-flash")
        groq = _BlockingSyncProvider("groq", "llama-3.3-70b")
        service = LLMFallbackService(
            primary_provider=gemini,
            fallback_provider=groq,
            llm_budget=budget,
        )

        result = service.generate_structured(
            prompt="p",
            system_instruction="s",
            response_schema=_SampleSchema,
        )
        assert result.data.answer == "ok"
        assert result.metadata.provider == "gemini"
        assert result.metadata.fallback_used is False
        assert gemini.calls == 1
        assert groq.calls == 0
        assert budget.gemini.total_acquisitions == 1
        assert budget.groq.total_acquisitions == 0

    def test_gemini_failure_releases_gemini_permit_before_groq_acquisition_without_deadlock(self):
        budget = LLMConcurrencyBudget(
            gemini_max_concurrent=1,
            groq_max_concurrent=1,
            acquire_timeout_seconds=5.0,
        )
        gemini_active_observed_during_groq: list[int] = []

        gemini = _BlockingSyncProvider(
            "gemini",
            "gemini-2.5-flash",
            error=GeminiRateLimitError("429"),
            hold_seconds=0.02,
        )
        groq = _BlockingSyncProvider(
            "groq",
            "llama-3.3-70b",
            hold_seconds=0.03,
            on_call=lambda: gemini_active_observed_during_groq.append(budget.gemini.active_calls),
        )
        service = LLMFallbackService(
            primary_provider=gemini,
            fallback_provider=groq,
            llm_budget=budget,
        )

        # Single-threaded check: Gemini permit MUST be 0 when Groq executes.
        single_res = service.generate_structured(
            prompt="p",
            system_instruction="s",
            response_schema=_SampleSchema,
        )
        assert single_res.metadata.provider == "groq"
        assert single_res.metadata.fallback_used is True
        assert single_res.metadata.fallback_reason == "rate_limit"
        assert gemini_active_observed_during_groq == [0]

        # Concurrent check across 4 simultaneous threads with cap=1 for both pools:
        # must complete cleanly with zero deadlock and Groq peak_active == 1.
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [
                pool.submit(
                    service.generate_structured,
                    prompt="p",
                    system_instruction="s",
                    response_schema=_SampleSchema,
                )
                for _ in range(4)
            ]
            results = [f.result() for f in futs]

        assert len(results) == 4
        assert all(r.metadata.provider == "groq" and r.metadata.fallback_used for r in results)
        assert groq.peak_active == 1
        assert budget.gemini.active_calls == 0
        assert budget.groq.active_calls == 0
        assert budget.gemini.available_permits == 1
        assert budget.groq.available_permits == 1

    def test_groq_fallback_failure_releases_permit_and_preserves_error_contract(self):
        budget = LLMConcurrencyBudget(gemini_max_concurrent=1, groq_max_concurrent=1)
        gemini = _BlockingSyncProvider("gemini", "g", error=GeminiUnavailableError("503"))
        groq = _BlockingSyncProvider("groq", "q", error=GroqUnavailableError("503"))
        service = LLMFallbackService(
            primary_provider=gemini,
            fallback_provider=groq,
            llm_budget=budget,
        )

        with pytest.raises(LLMAllProvidersFailedError) as exc_info:
            service.generate_structured(
                prompt="p",
                system_instruction="s",
                response_schema=_SampleSchema,
            )

        assert exc_info.value.http_status == 503
        assert exc_info.value.attempts == [
            {"provider": "gemini", "error_type": "unavailable"},
            {"provider": "groq", "error_type": "unavailable"},
        ]
        assert budget.gemini.active_calls == 0
        assert budget.groq.active_calls == 0

    def test_gemini_permit_timeout_does_not_unexpectedly_trigger_groq_unless_opted_in(self):
        budget = LLMConcurrencyBudget(
            gemini_max_concurrent=1,
            groq_max_concurrent=1,
            acquire_timeout_seconds=0.05,
        )
        gemini = _BlockingSyncProvider("gemini", "g")
        groq = _BlockingSyncProvider("groq", "q")

        # Default policy (fallback_on_concurrency_timeout=False):
        # Local Gemini permit saturation raises GeminiTimeoutError WITHOUT calling Groq.
        default_service = LLMFallbackService(
            primary_provider=gemini,
            fallback_provider=groq,
            llm_budget=budget,
        )
        with budget.sync_permit("gemini"):
            with pytest.raises(GeminiTimeoutError):
                default_service.generate_structured(
                    prompt="p",
                    system_instruction="s",
                    response_schema=_SampleSchema,
                )
            assert gemini.calls == 0
            assert groq.calls == 0
            assert budget.groq.total_acquisitions == 0

        # Explicit opt-in policy (fallback_on_concurrency_timeout=True):
        # Saturating Gemini intentionally falls back to Groq without holding Gemini permit.
        opt_in_service = LLMFallbackService(
            primary_provider=gemini,
            fallback_provider=groq,
            llm_budget=budget,
            fallback_on_concurrency_timeout=True,
        )
        with budget.sync_permit("gemini"):
            res = opt_in_service.generate_structured(
                prompt="p",
                system_instruction="s",
                response_schema=_SampleSchema,
            )
            assert res.metadata.provider == "groq"
            assert res.metadata.fallback_used is True
            assert res.metadata.fallback_reason == "timeout"
            assert gemini.calls == 0
            assert groq.calls == 1

        # Saturate BOTH Gemini and Groq with opt-in -> LLMAllProvidersFailedError(504)
        with budget.sync_permit("gemini"), budget.sync_permit("groq"):
            with pytest.raises(LLMAllProvidersFailedError) as exc_info:
                opt_in_service.generate_structured(
                    prompt="p",
                    system_instruction="s",
                    response_schema=_SampleSchema,
                )
            assert exc_info.value.http_status == 504
            assert exc_info.value.attempts == [
                {"provider": "gemini", "error_type": "timeout"},
                {"provider": "groq", "error_type": "timeout"},
            ]
        assert budget.gemini.active_calls == 0
        assert budget.groq.active_calls == 0

    def test_wrap_structured_llm_provider_avoids_double_wrapping(self):
        budget = LLMConcurrencyBudget(gemini_max_concurrent=1)
        raw = _BlockingSyncProvider("gemini", "g")
        wrapped_once = wrap_structured_llm_provider(raw, budget)
        wrapped_twice = wrap_structured_llm_provider(wrapped_once, budget)
        assert wrapped_twice is wrapped_once
        assert wrapped_twice.generate_json("p") == '{"answer": "ok"}'
        assert budget.gemini.total_acquisitions == 1

    @pytest.mark.asyncio
    async def test_async_competitor_and_idea_understanding_adapters(self):
        budget = LLMConcurrencyBudget(
            gemini_max_concurrent=1,
            acquire_timeout_seconds=0.05,
        )

        class _FakeComp:
            def __init__(self) -> None:
                self.closed = False
                self.calls = 0

            async def analyse(self, idea: str, snippets: list[dict[str, Any]], *, context=None):
                del idea, snippets, context
                self.calls += 1
                await asyncio.sleep(0.02)
                return CompetitorAnalysisOutput(summary="bounded")

            async def aclose(self) -> None:
                self.closed = True

        class _FakeIdea:
            def __init__(self) -> None:
                self.closed = False
                self.calls = 0
                self.provenance = ProviderRunProvenance(
                    provider="gemini",
                    model_identifier="gemini-test",
                    prompt_version="v1",
                    prompt_hash="abc",
                )

            async def extract_idea_brief(self, request: ValidationRequest) -> IdeaBrief:
                self.calls += 1
                return IdeaBrief(
                    original_text=request.idea,
                    problem="Manual stock tracking",
                    solution="Automated reorder alerts",
                    target_customer=Provenance(value="SMBs", origin="user"),
                    geography=Provenance(value="India", origin="user"),
                    industry="SaaS",
                    business_model="saas",
                    hypotheses=[
                        Hypothesis(id="h1", kind="demand", statement="d", critical=True),
                        Hypothesis(
                            id="h2", kind="willingness_to_pay", statement="w", critical=True
                        ),
                        Hypothesis(id="h3", kind="competition", statement="c", critical=False),
                        Hypothesis(id="h4", kind="feasibility", statement="f", critical=False),
                        Hypothesis(id="h5", kind="timing", statement="t", critical=False),
                    ],
                    search_keywords=["saas"],
                    interpretation_mode="gemini_live",
                )

            async def aclose(self) -> None:
                self.closed = True

        raw_comp = _FakeComp()
        comp = BoundedCompetitorAnalysisProvider(raw_comp, budget)
        raw_idea = _FakeIdea()
        idea_prov = BoundedIdeaUnderstandingProvider(raw_idea, budget)

        assert idea_prov.provenance.model_identifier == "gemini-test"
        out = await comp.analyse("startup idea", [])
        assert out.summary == "bounded"
        assert budget.gemini.total_acquisitions == 1

        req = ValidationRequest(
            idea="AI inventory tool for small Indian retail shops.",
            geography="India",
            target_customer="SMBs",
        )
        brief = await idea_prov.extract_idea_brief(req)
        assert brief.industry == "SaaS"
        assert budget.gemini.total_acquisitions == 2

        # When saturated, both async adapters map acquisition timeout to retryable ProviderFailure.
        async with budget.async_permit("gemini"):
            with pytest.raises(ProviderFailure) as comp_err:
                await comp.analyse("startup idea", [])
            assert comp_err.value.error.code == "timeout"
            assert comp_err.value.error.retryable is True

            with pytest.raises(ProviderFailure) as idea_err:
                await idea_prov.extract_idea_brief(req)
            assert idea_err.value.error.code == "timeout"
            assert idea_err.value.error.retryable is True

        assert raw_comp.calls == 1
        assert raw_idea.calls == 1
        await comp.aclose()
        await idea_prov.aclose()
        assert raw_comp.closed is True
        assert raw_idea.closed is True
        assert budget.gemini.active_calls == 0
        assert budget.gemini.available_permits == 1


# ---------------------------------------------------------------------------
# 4. Cancellation & Timeout Safety Tests
# ---------------------------------------------------------------------------


class TestCancellationAndTimeoutSafety:
    def test_cancelled_sync_waiter_never_initiates_late_provider_call(self):
        budget = LLMConcurrencyBudget(
            gemini_max_concurrent=1,
            acquire_timeout_seconds=5.0,
        )
        raw = _BlockingSyncProvider("gemini", "g")
        bounded = BoundedStructuredLLMProvider(raw, budget)
        cancel_event = threading.Event()
        errors: list[BaseException] = []

        with budget.sync_permit("gemini"):

            def _queued_caller() -> None:
                try:
                    bounded.generate_json("late-prompt", cancel_event=cancel_event)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            worker = threading.Thread(target=_queued_caller)
            worker.start()
            # Wait until waiter is queued, then cancel it before releasing the permit.
            deadline = time.monotonic() + 2.0
            while budget.gemini.pending_waiters < 1 and time.monotonic() < deadline:
                time.sleep(0.005)
            assert budget.gemini.pending_waiters == 1
            cancel_event.set()
            worker.join(timeout=2.0)

        assert not worker.is_alive()
        assert len(errors) == 1
        assert isinstance(errors[0], LLMConcurrencyCancelledError)
        # After permit release, the cancelled waiter MUST NOT invoke the provider!
        assert raw.calls == 0
        assert budget.gemini.active_calls == 0
        assert budget.gemini.available_permits == 1
        assert budget.gemini.pending_waiters == 0

    def test_acquisition_timeout_does_not_leave_queued_call_starting_later(self):
        budget = LLMConcurrencyBudget(
            gemini_max_concurrent=1,
            acquire_timeout_seconds=0.04,
        )
        raw = _BlockingSyncProvider("gemini", "g")
        bounded = BoundedStructuredLLMProvider(raw, budget)

        with budget.sync_permit("gemini"):
            with pytest.raises(LLMConcurrencyTimeoutError):
                bounded.generate_json("timed-out-prompt")

        # After permit release, no queued call may wake up or run late.
        assert raw.calls == 0
        assert budget.gemini.active_calls == 0
        assert budget.gemini.available_permits == 1
        assert budget.gemini.pending_waiters == 0
        assert budget.gemini.total_timeouts == 1

    @pytest.mark.asyncio
    async def test_already_running_sync_worker_retains_permit_until_actual_completion(self):
        budget = LLMConcurrencyBudget(
            gemini_max_concurrent=1,
            acquire_timeout_seconds=5.0,
        )
        entered = threading.Event()
        release = threading.Event()
        raw = _BlockingSyncProvider(
            "gemini",
            "g",
            entered_event=entered,
            release_event=release,
        )
        bounded = BoundedStructuredLLMProvider(raw, budget)

        # Start sync call in asyncio.to_thread and time out the awaiting coroutine.
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                await asyncio.to_thread(bounded.generate_json, "slow-prompt")

        assert entered.wait(timeout=2.0)
        # While the underlying thread is still executing, the permit MUST remain held!
        assert budget.gemini.active_calls == 1
        assert budget.gemini.available_permits == 0

        # Once the underlying HTTP call completes, the permit MUST be released cleanly.
        release.set()
        deadline = time.monotonic() + 2.0
        while budget.gemini.active_calls > 0 and time.monotonic() < deadline:
            await asyncio.sleep(0.01)

        assert budget.gemini.active_calls == 0
        assert budget.gemini.available_permits == 1

    @pytest.mark.asyncio
    async def test_async_cancellation_and_repeated_timeouts_never_leak_permits(self):
        pool = ProviderPermitPool("gemini", 1, default_acquire_timeout_seconds=0.03)
        started_after_cancel = 0

        async def _cancellable_waiter() -> None:
            nonlocal started_after_cancel
            async with pool.async_permit(timeout=5.0):
                started_after_cancel += 1

        # Repeated cancel + timeout cycles while holding the sole permit.
        async with pool.async_permit(timeout=1.0):
            for _ in range(5):
                task = asyncio.create_task(_cancellable_waiter())
                await asyncio.sleep(0.005)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

                with pytest.raises(LLMConcurrencyTimeoutError):
                    await pool.acquire_async(timeout=0.02)

        # Give the event loop a turn to flush any scheduled handoff callbacks.
        await asyncio.sleep(0.01)
        assert started_after_cancel == 0
        assert pool.active_calls == 0
        assert pool.available_permits == 1
        assert pool.pending_waiters == 0
        assert pool.total_timeouts == 5
        assert pool.total_cancellations == 5

    def test_async_waiter_removed_safely_when_event_loop_is_closed(self):
        from app.providers.llm_budget import _AsyncWaiter

        pool = ProviderPermitPool("gemini", 1, default_acquire_timeout_seconds=2.0)
        closed_loop = asyncio.new_event_loop()
        pending_fut = closed_loop.create_future()
        closed_loop.close()

        # Hold the sole permit, inject an async waiter tied to the closed loop, then release.
        with pool.sync_permit():
            with pool._lock:
                pool._waiters.append(_AsyncWaiter(loop=closed_loop, future=pending_fut))

        # Releasing must cleanly skip the closed loop without leaking capacity.
        assert pool.active_calls == 0
        assert pool.available_permits == 1
        assert pool.pending_waiters == 0
        with pool.sync_permit(timeout=0.5):
            assert pool.active_calls == 1
        assert pool.active_calls == 0
        assert pool.available_permits == 1

    @pytest.mark.asyncio
    async def test_real_arun_coroutine_cancellation_prevents_late_gemini_call(self):
        """Real coroutine cancellation on agent.arun() (no manual cancel_event)."""
        from app.agents.competitor_analysis.schemas import (
            CompetitorReport,
            CompetitorSearchStatus,
            EvidenceSource,
            SourceOccurrence,
        )

        budget = LLMConcurrencyBudget(
            gemini_max_concurrent=1,
            groq_max_concurrent=1,
            acquire_timeout_seconds=5.0,
        )
        minimal_json = json.dumps({"status": "insufficient_evidence", "confidence": "insufficient"})
        req1_entered = threading.Event()
        req1_release = threading.Event()
        gemini_req1 = _BlockingSyncProvider(
            "gemini",
            "gemini-2.5-flash",
            response_json=minimal_json,
            entered_event=req1_entered,
            release_event=req1_release,
        )
        gemini_req2 = _BlockingSyncProvider(
            "gemini",
            "gemini-2.5-flash",
            response_json=minimal_json,
        )
        groq_req2 = _BlockingSyncProvider(
            "groq",
            "llama-3.3-70b",
            response_json=minimal_json,
        )

        # Build minimal usable Phase2ResearchInput so LIVE agents invoke LLM.
        a3 = CompetitorReport(
            idea="AI inventory forecasting app for independent retail shops in India.",
            competitors=[],
            summary="Single source retrieved.",
            search_queries_used=["retail inventory india"],
            sources=[
                EvidenceSource(
                    source_id="src_1",
                    url="https://example.com/retail",
                    title="Retail software overview",
                    query="retail inventory india",
                    category="direct_competitors",
                    text="Small retailers adopt mobile billing tools.",
                    occurrences=[
                        SourceOccurrence(
                            query="retail inventory india",
                            category="direct_competitors",
                        )
                    ],
                )
            ],
            evidence_status="partial",
            search_status=CompetitorSearchStatus.SUCCEEDED,
        )
        bundle = aggregate_research_outputs(
            agent1_status=AgentStatus.FAILED,
            agent1_output=None,
            agent2_status=AgentStatus.FAILED,
            agent2_output=None,
            agent3_status=AgentStatus.SUCCEEDED,
            agent3_output=a3,
        )
        research_input = build_phase2_research_input(
            submission=StartupSubmission(
                run_id="run-cancel-gemini",
                idea="AI inventory forecasting app for independent retail shops in India.",
                target_geography="India",
            ),
            aggregated_research=bundle,
        )

        # 1. Start sync Request 1 holding the sole Gemini permit.
        bounded_req1 = BoundedStructuredLLMProvider(gemini_req1, budget)
        req1_thread = threading.Thread(target=bounded_req1.generate_json, args=("req1",))
        req1_thread.start()
        assert req1_entered.wait(timeout=2.0)
        assert budget.gemini.active_calls == 1
        assert budget.gemini.available_permits == 0

        # 2. Start Request 2 via actual SWOTRiskAgent.arun() (uses run_in_cancellable_thread).
        swot = SWOTRiskAgent(
            mode="live",
            llm_service=LLMFallbackService(
                primary_provider=gemini_req2,
                fallback_provider=groq_req2,
                llm_budget=budget,
            ),
        )
        req2_task = asyncio.create_task(swot.arun(research_input))

        # 3. Confirm Request 2's worker thread is genuinely queued on Gemini permit.
        deadline = time.monotonic() + 2.0
        while budget.gemini.pending_waiters < 1 and time.monotonic() < deadline:
            await asyncio.sleep(0.005)
        assert budget.gemini.pending_waiters == 1

        # 4. Cancel the actual awaiting coroutine (NO manual cancel_event manipulation!).
        req2_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await req2_task

        # Wait for the worker thread to observe cooperative cancellation and dequeue.
        deadline = time.monotonic() + 2.0
        while budget.gemini.pending_waiters > 0 and time.monotonic() < deadline:
            await asyncio.sleep(0.005)
        assert budget.gemini.pending_waiters == 0

        # 5. Release Request 1's permit and join Request 1 cleanly.
        req1_release.set()
        req1_thread.join(timeout=2.0)
        await asyncio.sleep(0.05)

        # 6. Request 2 MUST NEVER start its Gemini or Groq provider call, and zero permits leaked!
        assert gemini_req1.calls == 1
        assert gemini_req2.calls == 0
        assert groq_req2.calls == 0
        assert budget.gemini.active_calls == 0
        assert budget.gemini.available_permits == 1
        assert budget.gemini.pending_waiters == 0
        assert budget.gemini.total_cancellations >= 1

    @pytest.mark.asyncio
    async def test_real_arun_coroutine_cancellation_while_waiting_for_groq_permit(self):
        """Real coroutine cancellation on GTM/MVP arun() while waiting for Groq fallback permit."""
        from app.agents.competitor_analysis.schemas import (
            CompetitorReport,
            CompetitorSearchStatus,
            EvidenceSource,
            SourceOccurrence,
        )

        budget = LLMConcurrencyBudget(
            gemini_max_concurrent=2,
            groq_max_concurrent=1,
            acquire_timeout_seconds=5.0,
        )
        minimal_json = json.dumps({"status": "insufficient_evidence", "confidence": "insufficient"})
        groq1_entered = threading.Event()
        groq1_release = threading.Event()
        groq_req1 = _BlockingSyncProvider(
            "groq",
            "llama-3.3-70b",
            response_json=minimal_json,
            entered_event=groq1_entered,
            release_event=groq1_release,
        )
        gemini_req2_fails = _BlockingSyncProvider(
            "gemini",
            "gemini-2.5-flash",
            error=GeminiRateLimitError("429"),
        )
        groq_req2 = _BlockingSyncProvider(
            "groq",
            "llama-3.3-70b",
            response_json=minimal_json,
        )

        a3 = CompetitorReport(
            idea="AI inventory forecasting app for independent retail shops in India.",
            competitors=[],
            summary="Single source retrieved.",
            search_queries_used=["retail inventory india"],
            sources=[
                EvidenceSource(
                    source_id="src_1",
                    url="https://example.com/retail",
                    title="Retail software overview",
                    query="retail inventory india",
                    category="direct_competitors",
                    text="Small retailers adopt mobile billing tools.",
                    occurrences=[
                        SourceOccurrence(
                            query="retail inventory india",
                            category="direct_competitors",
                        )
                    ],
                )
            ],
            evidence_status="partial",
            search_status=CompetitorSearchStatus.SUCCEEDED,
        )
        bundle = aggregate_research_outputs(
            agent1_status=AgentStatus.FAILED,
            agent1_output=None,
            agent2_status=AgentStatus.FAILED,
            agent2_output=None,
            agent3_status=AgentStatus.SUCCEEDED,
            agent3_output=a3,
        )
        research_input = build_phase2_research_input(
            submission=StartupSubmission(
                run_id="run-cancel-groq",
                idea="AI inventory forecasting app for independent retail shops in India.",
                target_geography="India",
            ),
            aggregated_research=bundle,
        )

        # 1. Hold the sole Groq permit with Request 1.
        bounded_groq1 = BoundedStructuredLLMProvider(groq_req1, budget)
        groq1_thread = threading.Thread(target=bounded_groq1.generate_json, args=("groq1",))
        groq1_thread.start()
        assert groq1_entered.wait(timeout=2.0)
        assert budget.groq.active_calls == 1
        assert budget.groq.available_permits == 0

        # 2. Start Request 2 via actual GTMStrategyAgent.arun():
        #    Gemini fails (429) -> releases Gemini permit -> queues on Groq permit!
        gtm = GTMStrategyAgent(
            mode="live",
            llm_service=LLMFallbackService(
                primary_provider=gemini_req2_fails,
                fallback_provider=groq_req2,
                llm_budget=budget,
            ),
        )
        req2_task = asyncio.create_task(gtm.arun(research_input))

        # 3. Confirm Gemini permit was released AND worker is waiting for Groq permit.
        deadline = time.monotonic() + 2.0
        while budget.groq.pending_waiters < 1 and time.monotonic() < deadline:
            await asyncio.sleep(0.005)
        assert budget.groq.pending_waiters == 1
        assert budget.gemini.active_calls == 0

        # 4. Cancel actual awaiting coroutine (NO manual cancel_event!).
        req2_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await req2_task

        deadline = time.monotonic() + 2.0
        while budget.groq.pending_waiters > 0 and time.monotonic() < deadline:
            await asyncio.sleep(0.005)
        assert budget.groq.pending_waiters == 0

        # 5. Release Request 1's Groq permit and verify Request 2 never invokes Groq.
        groq1_release.set()
        groq1_thread.join(timeout=2.0)
        await asyncio.sleep(0.05)

        assert gemini_req2_fails.calls == 1
        assert groq_req1.calls == 1
        assert groq_req2.calls == 0
        assert budget.gemini.active_calls == 0
        assert budget.groq.active_calls == 0
        assert budget.groq.available_permits == 1
        assert budget.groq.pending_waiters == 0
        assert budget.groq.total_cancellations >= 1


# ---------------------------------------------------------------------------
# 5. Application Integration, Multi-App Isolation, DEMO & Strategic Agents
# ---------------------------------------------------------------------------


class TestApplicationBudgetIntegration:
    def test_separate_apps_have_isolated_budgets_and_single_app_shares_one_budget(
        self, tmp_path: Path, monkeypatch
    ):
        monkeypatch.setattr(
            "app.staging_main.create_idea_understanding_provider",
            lambda _cfg: SimpleNamespace(
                provenance=ProviderRunProvenance(
                    provider="gemini",
                    model_identifier="m",
                    prompt_version="v1",
                    prompt_hash="h",
                ),
                extract_idea_brief=lambda _req: None,
            ),
        )
        cfg1 = ApplicationConfig(
            mode="live",
            gemini_api_key="test-key",
            tavily_api_key="test-key",
            gemini_model="gemini-2.5-flash",
            max_concurrent_gemini_calls=2,
            max_concurrent_groq_calls=1,
            llm_acquire_timeout_seconds=10.0,
        )
        cfg2 = ApplicationConfig(
            mode="live",
            gemini_api_key="test-key",
            tavily_api_key="test-key",
            gemini_model="gemini-2.5-flash",
            max_concurrent_gemini_calls=4,
            max_concurrent_groq_calls=3,
            llm_acquire_timeout_seconds=15.0,
        )
        app1 = create_app(tmp_path / "app1.sqlite3", config=cfg1)
        app2 = create_app(tmp_path / "app2.sqlite3", config=cfg2)

        b1 = app1.state.llm_concurrency_budget
        b2 = app2.state.llm_concurrency_budget
        assert isinstance(b1, LLMConcurrencyBudget)
        assert isinstance(b2, LLMConcurrencyBudget)
        assert b1 is not b2
        assert b1.gemini.capacity == 2 and b1.groq.capacity == 1
        assert b2.gemini.capacity == 4 and b2.groq.capacity == 3

        # Inside app1, interpreter, Gemini DI, and Groq DI all share b1.
        assert isinstance(app1.state.pipeline_runner.interpreter, BoundedIdeaUnderstandingProvider)
        assert app1.state.pipeline_runner.interpreter.budget is b1

        # Real LIVE GeminiIdeaUnderstandingProvider preserves class identity AND binds b1.
        monkeypatch.undo()
        app_real_live = create_app(tmp_path / "app-real-live.sqlite3", config=cfg1)
        assert app_real_live.state.pipeline_runner.interpreter.__class__.__name__ == (
            "GeminiIdeaUnderstandingProvider"
        )
        assert (
            app_real_live.state.pipeline_runner.interpreter.llm_budget
            is app_real_live.state.llm_concurrency_budget
        )

        req1 = SimpleNamespace(app=app1)
        g1 = get_gemini_provider(req1)  # type: ignore[arg-type]
        q1 = get_groq_provider(req1)  # type: ignore[arg-type]
        assert isinstance(g1, BoundedStructuredLLMProvider)
        assert isinstance(q1, BoundedStructuredLLMProvider)
        assert g1.budget is b1
        assert q1.budget is b1
        svc = get_llm_service(g1, q1)
        assert svc is not None
        assert svc._primary is g1
        assert svc._fallback is q1

    def test_demo_mode_makes_zero_external_calls_and_consumes_zero_permits(self, tmp_path: Path):
        demo_app = create_app(tmp_path / "demo.sqlite3", config=ApplicationConfig(mode="demo"))
        budget: LLMConcurrencyBudget = demo_app.state.llm_concurrency_budget

        with TestClient(demo_app) as client:
            r_orch = client.post(
                "/api/v1/orchestrator/run",
                json={
                    "idea": "AI-assisted inventory forecasting app for independent retail shops.",
                    "target_geography": "India",
                },
            )
            assert r_orch.status_code == 200
            r_a1 = client.post(
                "/api/v1/agent1/run",
                json={
                    "idea": "AI-assisted inventory forecasting app for independent retail shops.",
                    "target_geography": "India",
                },
            )
            assert r_a1.status_code == 200
            r_comp = client.post(
                "/api/v1/competitors",
                json={
                    "idea": "AI-assisted inventory forecasting app for independent retail shops.",
                },
            )
            assert r_comp.status_code == 200

        assert budget.gemini.total_acquisitions == 0
        assert budget.groq.total_acquisitions == 0
        assert budget.gemini.active_calls == 0
        assert budget.groq.active_calls == 0

    def test_live_phase1_orchestrator_and_competitors_route_through_shared_budget(
        self, tmp_path: Path, monkeypatch
    ):
        from datetime import UTC, datetime

        from app.providers.search.base import SearchResult

        class _FakeSharedSearch:
            async def search(self, query: str, category: Any, round_number: int):
                del round_number
                return [
                    SearchResult(
                        url="https://competitor.example/product",
                        domain="competitor.example",
                        title="Competitor Co",
                        query=query,
                        category=category,
                        text="Competitor Co provides billing software for Indian retail shops.",
                        retrieved_at=datetime.now(UTC),
                        simulated=False,
                        snippet="Competitor Co provides billing software.",
                    )
                ]

            async def aclose(self) -> None:
                return None

        class _FakeGeminiComp:
            def __init__(self, _cfg: ApplicationConfig) -> None:
                self.closed = False

            async def analyse(self, idea: str, snippets: list[dict[str, Any]], *, context=None):
                del idea, snippets, context
                return CompetitorAnalysisOutput(summary="ok")

            async def aclose(self) -> None:
                self.closed = True

        monkeypatch.setattr(
            "app.providers.llm.competitor_analysis.GeminiCompetitorAnalysisProvider",
            _FakeGeminiComp,
        )
        monkeypatch.setattr(
            "app.staging_main.create_search_provider",
            lambda _cfg: _FakeSharedSearch(),
        )
        monkeypatch.setattr(
            "app.staging_main.create_idea_understanding_provider",
            lambda _cfg: object(),
        )

        live_cfg = ApplicationConfig(
            mode="live",
            gemini_api_key="test-key",
            tavily_api_key="test-key",
            gemini_model="gemini-2.5-flash",
            max_concurrent_gemini_calls=2,
            max_concurrent_groq_calls=1,
        )
        live_app = create_app(tmp_path / "live-budget.sqlite3", config=live_cfg)
        budget: LLMConcurrencyBudget = live_app.state.llm_concurrency_budget

        # Stub Agent 1 & Agent 2 so /api/v1/orchestrator/run exercises Agent 3 through budget.
        live_app.dependency_overrides[get_agent1_runner] = lambda: SimpleNamespace(
            run=lambda _req: (_ for _ in ()).throw(RuntimeError("stubbed"))
        )
        live_app.dependency_overrides[get_market_analysis_agent] = lambda: SimpleNamespace(
            run=lambda _req: (_ for _ in ()).throw(RuntimeError("stubbed"))
        )

        with TestClient(live_app) as client:
            r_comp = client.post(
                "/api/v1/competitors",
                json={"idea": "AI-assisted inventory forecasting app for independent shops."},
            )
            assert r_comp.status_code == 200
            assert budget.gemini.total_acquisitions == 1
            assert budget.gemini.active_calls == 0

            r_orch = client.post(
                "/api/v1/orchestrator/run",
                json={
                    "idea": "AI-assisted inventory forecasting app for independent retail shops.",
                    "target_geography": "India",
                },
            )
            assert r_orch.status_code == 200
            assert budget.gemini.total_acquisitions == 2
            assert budget.gemini.active_calls == 0
            assert budget.gemini.available_permits == 2

    @pytest.mark.asyncio
    async def test_phase2_strategic_agents_share_llm_budget_concurrently_without_exceeding_cap(
        self,
    ):
        budget = LLMConcurrencyBudget(
            gemini_max_concurrent=2,
            groq_max_concurrent=1,
            acquire_timeout_seconds=5.0,
        )
        # Minimal valid empty-items LLM outputs that return controlled insufficient_evidence
        # responses after exercising the real LIVE LLMFallbackService + LLMConcurrencyBudget.
        minimal_json = json.dumps({"status": "insufficient_evidence", "confidence": "insufficient"})
        gemini_raw = _BlockingSyncProvider(
            "gemini",
            "gemini-2.5-flash",
            response_json=minimal_json,
            hold_seconds=0.04,
        )
        groq_raw = _BlockingSyncProvider("groq", "llama-3.3-70b", response_json=minimal_json)
        llm_service = LLMFallbackService(
            primary_provider=gemini_raw,
            fallback_provider=groq_raw,
            llm_budget=budget,
        )

        # Build a minimal usable Phase2ResearchInput (1 canonical source) so LIVE agents call LLM.
        from app.agents.competitor_analysis.schemas import (
            CompetitorReport,
            CompetitorSearchStatus,
            EvidenceSource,
            SourceOccurrence,
        )

        a3 = CompetitorReport(
            idea="AI inventory forecasting app for independent retail shops in India.",
            competitors=[],
            summary="Single source retrieved.",
            search_queries_used=["retail inventory india"],
            sources=[
                EvidenceSource(
                    source_id="src_1",
                    url="https://example.com/retail",
                    title="Retail software overview",
                    query="retail inventory india",
                    category="direct_competitors",
                    text="Small retailers adopt mobile billing tools.",
                    occurrences=[
                        SourceOccurrence(
                            query="retail inventory india",
                            category="direct_competitors",
                        )
                    ],
                )
            ],
            evidence_status="partial",
            search_status=CompetitorSearchStatus.SUCCEEDED,
        )
        bundle = aggregate_research_outputs(
            agent1_status=AgentStatus.FAILED,
            agent1_output=None,
            agent2_status=AgentStatus.FAILED,
            agent2_output=None,
            agent3_status=AgentStatus.SUCCEEDED,
            agent3_output=a3,
        )
        research_input = build_phase2_research_input(
            submission=StartupSubmission(
                run_id="run-budget-p2",
                idea="AI inventory forecasting app for independent retail shops in India.",
                target_geography="India",
            ),
            aggregated_research=bundle,
        )

        swot = SWOTRiskAgent(mode="live", llm_service=llm_service)
        mvp = MVPRecommendationAgent(mode="live", llm_service=llm_service)
        gtm = GTMStrategyAgent(mode="live", llm_service=llm_service)

        res_swot, res_mvp, res_gtm = await asyncio.gather(
            swot.arun(research_input),
            mvp.arun(research_input),
            gtm.arun(research_input),
        )
        assert res_swot is not None and res_mvp is not None and res_gtm is not None
        assert gemini_raw.calls == 3
        assert groq_raw.calls == 0
        # 3 concurrent Phase 2 agents were cleanly bounded to Gemini cap = 2!
        assert gemini_raw.peak_active == 2
        assert budget.gemini.peak_active_calls == 2
        assert budget.gemini.total_acquisitions == 3
        assert budget.gemini.active_calls == 0
        assert budget.gemini.available_permits == 2
