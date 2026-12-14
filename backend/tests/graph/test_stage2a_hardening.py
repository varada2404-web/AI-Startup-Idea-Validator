"""Stage 2A final hardening tests: non-finite deadlines/clocks and batch error precedence."""

from __future__ import annotations

import math
from typing import Any

import pytest
from pydantic import BaseModel

from app.agents.competitor_analysis.schemas import CompetitorReport
from app.agents.market_analysis.schemas import (
    MarketAnalysisResponse,
    MarketAnalysisStatus,
    MarketOverview,
)
from app.agents.orchestrator.schemas import (
    AgentStatus,
    OrchestrationStatus,
    StartupSubmission,
)
from app.agents.web_search.agent1_runner import Agent1SearchFailedError
from app.graph.builder import build_orchestration_graph
from app.graph.nodes import _elapsed_ms, _is_valid_monotonic
from app.graph.policies import (
    ErrorCategory,
    GraphExecutionPolicy,
    classify_exception,
    effective_node_timeout,
    is_valid_monotonic,
    remaining_budget_seconds,
)
from app.graph.state import create_initial_state
from app.providers.gemini import (
    GeminiRateLimitError,
    GeminiTimeoutError,
    GeminiUnavailableError,
)
from app.providers.groq import GroqInvalidResponseError
from app.providers.llm_router import LLMAllProvidersFailedError, LLMFallbackService
from app.schemas.agent1 import Agent1OverallStatus, Agent1RunResponse
from app.schemas.evidence import EvidencePackage
from app.schemas.idea import IdeaBrief
from app.schemas.research import ResearchCategory, SearchQueryError


def _submission(run_id: str = "hardening-001") -> StartupSubmission:
    return StartupSubmission(
        run_id=run_id,
        idea="A mobile app that forecasts inventory for independent retail shops.",
        target_geography="India",
        target_customer="Independent shop owners",
    )


def _agent1_output() -> Agent1RunResponse:
    return Agent1RunResponse.model_construct(
        idea_brief=IdeaBrief(
            problem="Independent shops struggle to forecast stock needs.",
            solution="A mobile inventory forecasting application.",
            target_customers=["Independent shop owners"],
            industry="Retail technology",
            business_model="Monthly subscription",
            target_geography="India",
            missing_information=[],
            assumptions=[],
        ),
        evidence_package=EvidencePackage.model_construct(
            total_sources_received=0,
            unique_sources=0,
            duplicate_sources=0,
            total_categories=0,
            categories=[],
        ),
        execution_metadata=type(
            "Agent1Metadata", (), {"overall_status": Agent1OverallStatus.SUCCESS}
        )(),
    )


def _agent2_output() -> MarketAnalysisResponse:
    return MarketAnalysisResponse.model_construct(
        status=MarketAnalysisStatus.COMPLETED,
        market_overview=MarketOverview(
            industry="Retail technology",
            sub_industry="Inventory software",
            business_model="B2B SaaS",
            target_geography=["India"],
            target_customer_segments=["Independent retailers"],
        ),
        evidence=[],
    )


class _SideEffectClock:
    def __init__(self, initial: float = 500.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _SyncStub:
    def __init__(self, output: Any, on_run: Any = None) -> None:
        self.output = output
        self.on_run = on_run
        self.calls: list[Any] = []

    def run(self, request: Any) -> Any:
        self.calls.append(request)
        if self.on_run is not None:
            self.on_run()
        return self.output


class _AsyncAgent3Stub:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    async def run(self, idea: str, *, context: Any = None) -> CompetitorReport:
        self.calls.append((idea, context))
        return CompetitorReport(
            idea=idea,
            competitors=[],
            search_queries_used=["competitor query"],
            evidence_status="degraded",
        )


def _search_err(error_type: str) -> SearchQueryError:
    return SearchQueryError(
        query="q",
        category=ResearchCategory.MARKET_RESEARCH,
        error_type=error_type,
        message="provider error",
    )


# ---------------------------------------------------------------------------
# 1. Non-finite deadline, clock, and budget validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        10**400,
        -(10**400),
        True,
        False,
        "123.4",
        None,
        {},
        [],
        object(),
    ],
)
def test_is_valid_monotonic_rejects_non_finite_booleans_and_non_numbers(invalid_value: Any):
    assert is_valid_monotonic(invalid_value) is False
    assert _is_valid_monotonic(invalid_value) is False


@pytest.mark.parametrize("valid_value", [0, 0.0, 1, 100.5, -25.0, 1_000_000.25])
def test_is_valid_monotonic_accepts_finite_numeric_values(valid_value: int | float):
    assert is_valid_monotonic(valid_value) is True
    assert _is_valid_monotonic(valid_value) is True


@pytest.mark.parametrize(
    "invalid_now",
    [float("nan"), float("inf"), float("-inf"), True, False, "100.0", []],
)
def test_create_initial_state_rejects_invalid_now_values(invalid_now: Any):
    with pytest.raises(ValueError, match="finite numeric monotonic timestamp"):
        create_initial_state(_submission(), now=invalid_now)


def test_create_initial_state_accepts_valid_finite_now():
    policy = GraphExecutionPolicy(workflow_timeout_seconds=45.0)
    state = create_initial_state(_submission(), policy=policy, now=250)
    assert state["workflow_started_monotonic"] == 250.0
    assert state["workflow_deadline_monotonic"] == 295.0
    assert math.isfinite(state["workflow_started_monotonic"])
    assert math.isfinite(state["workflow_deadline_monotonic"])


@pytest.mark.parametrize(
    "invalid_deadline",
    [float("nan"), float("inf"), float("-inf"), True, False, "500.0", None],
)
def test_remaining_budget_and_effective_timeout_fail_closed_on_invalid_deadlines(
    invalid_deadline: Any,
):
    assert remaining_budget_seconds(invalid_deadline, now=100.0) == 0.0
    assert (
        effective_node_timeout(
            30.0,
            invalid_deadline,
            min_budget_seconds=1.0,
            now=100.0,
        )
        is None
    )


@pytest.mark.parametrize(
    "invalid_now",
    [float("nan"), float("inf"), float("-inf"), True, False, "100.0"],
)
def test_remaining_budget_and_effective_timeout_fail_closed_on_invalid_now(invalid_now: Any):
    assert remaining_budget_seconds(500.0, now=invalid_now) == 0.0
    assert (
        effective_node_timeout(
            30.0,
            500.0,
            min_budget_seconds=1.0,
            now=invalid_now,
        )
        is None
    )


def test_remaining_budget_handles_valid_and_expired_finite_deadlines():
    assert remaining_budget_seconds(150.0, now=100.0) == 50.0
    assert remaining_budget_seconds(100.0, now=100.0) == 0.0
    assert remaining_budget_seconds(95.0, now=100.0) == 0.0
    assert (
        effective_node_timeout(30.0, 95.0, min_budget_seconds=0.0, now=100.0) is None
    )
    assert (
        effective_node_timeout(float("nan"), 150.0, min_budget_seconds=1.0, now=100.0) is None
    )
    assert (
        effective_node_timeout(30.0, 150.0, min_budget_seconds=float("inf"), now=100.0) is None
    )


@pytest.mark.parametrize(
    "started,ended,expected",
    [
        (100.0, 100.25, 250),
        (100.0, 100.0, 0),
        (100.0, 99.0, 0),
        (float("nan"), 100.0, 0),
        (100.0, float("nan"), 0),
        (float("inf"), 100.0, 0),
        (100.0, float("inf"), 0),
        (float("-inf"), 100.0, 0),
        (True, 100.0, 0),
        (100.0, False, 0),
        ("100.0", 101.0, 0),
        (None, 101.0, 0),
        (-1e308, 1e308, 0),
    ],
)
def test_elapsed_ms_never_crashes_or_produces_non_finite_values(
    started: Any, ended: Any, expected: int
):
    result = _elapsed_ms(started, ended)
    assert isinstance(result, int)
    assert result == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_deadline",
    [float("nan"), float("inf"), float("-inf"), True, False, "999", None],
)
async def test_direct_graph_ainvoke_rejects_invalid_deadline_and_enforces_fresh_finite_budget(
    invalid_deadline: Any,
):
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=10.0,
        agent1_timeout_seconds=10.0,
        agent2_timeout_seconds=10.0,
        agent3_timeout_seconds=10.0,
        min_node_budget_seconds=2.0,
    )
    clock = _SideEffectClock(500.0)
    agent2 = _SyncStub(_agent2_output())
    agent3 = _AsyncAgent3Stub()
    graph = build_orchestration_graph(
        agent1_runner=_SyncStub(_agent1_output(), on_run=lambda: clock.advance(9.0)),
        agent2_agent=agent2,
        agent3_agent=agent3,
        policy=policy,
        clock=clock,
    )

    final_state = await graph.ainvoke(
        {
            "submission": _submission("invalid-deadline-direct"),
            "workflow_started_monotonic": invalid_deadline,
            "workflow_deadline_monotonic": invalid_deadline,
        }
    )
    response = final_state["response"]

    # Invalid deadline was replaced once by a bounded finite deadline (500 + 10 = 510).
    assert final_state["workflow_started_monotonic"] == 500.0
    assert final_state["workflow_deadline_monotonic"] == 510.0
    assert response.agent1.status == AgentStatus.SUCCEEDED
    assert response.agent2.status == AgentStatus.FAILED
    assert response.agent2.errors[0].code == "timeout"
    assert response.agent3.status == AgentStatus.SKIPPED
    assert response.overall_status == OrchestrationStatus.PARTIAL
    assert final_state["agent2_attempts"] == 0
    assert final_state["execution_metadata"]["budget_exhausted_at"] == "agent2"
    assert not agent2.calls
    assert not agent3.calls


@pytest.mark.asyncio
async def test_direct_graph_ainvoke_preserves_expired_finite_deadline():
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=10.0,
        agent1_timeout_seconds=10.0,
        agent2_timeout_seconds=10.0,
        agent3_timeout_seconds=10.0,
        min_node_budget_seconds=1.0,
    )
    clock = _SideEffectClock(600.0)
    agent1 = _SyncStub(_agent1_output())
    agent2 = _SyncStub(_agent2_output())
    agent3 = _AsyncAgent3Stub()
    graph = build_orchestration_graph(
        agent1_runner=agent1,
        agent2_agent=agent2,
        agent3_agent=agent3,
        policy=policy,
        clock=clock,
    )

    final_state = await graph.ainvoke(
        {
            "submission": _submission("expired-finite"),
            "workflow_started_monotonic": 580.0,
            "workflow_deadline_monotonic": 590.0,
        }
    )
    response = final_state["response"]

    # Expired finite deadline is preserved, not silently refreshed.
    assert final_state["workflow_deadline_monotonic"] == 590.0
    assert response.agent1.status == AgentStatus.FAILED
    assert response.agent1.errors[0].code == "timeout"
    assert response.agent2.status == AgentStatus.SKIPPED
    assert response.agent3.status == AgentStatus.SKIPPED
    assert response.overall_status == OrchestrationStatus.FAILED
    assert final_state["agent1_attempts"] == 0
    assert not agent1.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_clock_reading", [float("nan"), float("inf"), float("-inf"), True])
async def test_invalid_clock_reading_at_node_start_fails_closed_without_crashing(
    bad_clock_reading: Any,
):
    policy = GraphExecutionPolicy(workflow_timeout_seconds=30.0, min_node_budget_seconds=1.0)
    agent1 = _SyncStub(_agent1_output())
    agent2 = _SyncStub(_agent2_output())
    agent3 = _AsyncAgent3Stub()
    graph = build_orchestration_graph(
        agent1_runner=agent1,
        agent2_agent=agent2,
        agent3_agent=agent3,
        policy=policy,
        clock=lambda: bad_clock_reading,
    )

    final_state = await graph.ainvoke({"submission": _submission("bad-clock-start")})
    response = final_state["response"]

    assert response.agent1.status == AgentStatus.FAILED
    assert response.agent1.errors[0].code == "timeout"
    assert response.agent2.status == AgentStatus.SKIPPED
    assert response.agent3.status == AgentStatus.SKIPPED
    assert response.overall_status == OrchestrationStatus.FAILED
    assert final_state["agent1_attempts"] == 0
    assert final_state["node_timings_ms"]["agent1"] == 0
    assert final_state["node_timings_ms"]["aggregate"] == 0
    assert "workflow_deadline_monotonic" not in final_state
    assert not agent1.calls


@pytest.mark.asyncio
async def test_invalid_clock_reading_at_node_end_records_zero_timing_without_crashing():
    """State-driven clock emits one invalid reading right after each agent runs.

    Decoupled from exact clock-call counts so additional internal clock reads
    cannot break the test.
    """

    class _PostRunInvalidClock:
        def __init__(self, base: float = 500.0) -> None:
            self._base = base
            self._next_invalid: Any = None

        def inject_once(self, invalid_value: Any) -> None:
            self._next_invalid = invalid_value

        def __call__(self) -> Any:
            if self._next_invalid is not None:
                val = self._next_invalid
                self._next_invalid = None
                return val
            return self._base

    clock = _PostRunInvalidClock(500.0)

    class _FlakyEndAsyncAgent3(_AsyncAgent3Stub):
        async def run(self, idea: str, *, context: Any = None) -> CompetitorReport:
            report = await super().run(idea, context=context)
            clock.inject_once(True)
            return report

    policy = GraphExecutionPolicy(workflow_timeout_seconds=30.0, min_node_budget_seconds=1.0)
    graph = build_orchestration_graph(
        agent1_runner=_SyncStub(_agent1_output(), on_run=lambda: clock.inject_once(float("nan"))),
        agent2_agent=_SyncStub(_agent2_output(), on_run=lambda: clock.inject_once(float("inf"))),
        agent3_agent=_FlakyEndAsyncAgent3(),
        policy=policy,
        clock=clock,
    )

    final_state = await graph.ainvoke(
        create_initial_state(_submission("bad-clock-end"), policy=policy, now=500.0)
    )
    response = final_state["response"]

    assert response.overall_status == OrchestrationStatus.SUCCEEDED
    assert final_state["node_timings_ms"]["agent1"] == 0
    assert final_state["node_timings_ms"]["agent2"] == 0
    assert final_state["node_timings_ms"]["agent3"] == 0
    assert isinstance(final_state["node_timings_ms"]["aggregate"], int)
    assert final_state["node_timings_ms"]["aggregate"] >= 0


# ---------------------------------------------------------------------------
# 2. Batch error classification precedence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("http_status", [502, 503, 504])
def test_empty_batch_exceptions_classify_as_non_retryable_unknown_regardless_of_http_status(
    http_status: int,
):
    llm_res = classify_exception(
        LLMAllProvidersFailedError("empty attempts", attempts=[], http_status=http_status)
    )
    assert llm_res.category == ErrorCategory.UNKNOWN
    assert llm_res.safe_code == "agent_execution_failed"
    assert llm_res.retryable is False
    assert llm_res.retry_hint == "none"

    search_res = classify_exception(
        Agent1SearchFailedError("empty errors", errors=[], http_status=http_status)
    )
    assert search_res.category == ErrorCategory.UNKNOWN
    assert search_res.safe_code == "agent_execution_failed"
    assert search_res.retryable is False
    assert search_res.retry_hint == "none"

    malformed_res = classify_exception(
        LLMAllProvidersFailedError(
            "missing error_type",
            attempts=[{"provider": "gemini"}],
            http_status=http_status,
        )
    )
    assert malformed_res.category == ErrorCategory.UNKNOWN
    assert malformed_res.retryable is False
    assert malformed_res.retry_hint == "none"


class _DummySchema(BaseModel):
    value: str


class _FailingProvider:
    def __init__(self, provider_name: str, exc: Exception) -> None:
        self.provider_name = provider_name
        self._exc = exc

    def generate_json(self, **_kwargs: Any) -> str:
        raise self._exc


@pytest.mark.parametrize(
    "primary_exc,expected_category,expected_hint",
    [
        (GeminiRateLimitError("429 quota"), ErrorCategory.RATE_LIMIT, "rate_limit_backoff"),
        (GeminiTimeoutError("deadline"), ErrorCategory.PROVIDER_UNAVAILABLE, "backoff"),
        (GeminiUnavailableError("503"), ErrorCategory.PROVIDER_UNAVAILABLE, "backoff"),
    ],
)
def test_real_llm_fallback_service_transient_primary_plus_groq_invalid_response_http_502(
    primary_exc: Exception,
    expected_category: ErrorCategory,
    expected_hint: str,
):
    router = LLMFallbackService(
        primary_provider=_FailingProvider("gemini", primary_exc),
        fallback_provider=_FailingProvider("groq", GroqInvalidResponseError("empty body")),
        enable_fallback=True,
    )

    with pytest.raises(LLMAllProvidersFailedError) as exc_info:
        router.generate_structured(
            prompt="test",
            system_instruction=None,
            response_schema=_DummySchema,
        )

    raised = exc_info.value
    assert raised.http_status == 502
    assert raised.attempts[1] == {"provider": "groq", "error_type": "invalid_output"}

    classification = classify_exception(raised)
    assert classification.category == expected_category
    assert classification.safe_code == "agent_execution_failed"
    assert classification.retryable is True
    assert classification.retry_hint == expected_hint


@pytest.mark.parametrize(
    "attempts,http_status,expected_category,expected_code,expected_retryable,expected_hint",
    [
        # Homogeneous cases with normal and conflicting HTTP status codes
        (
            [{"error_type": "timeout"}, {"error_type": "timeout"}],
            502,
            ErrorCategory.TIMEOUT,
            "timeout",
            True,
            "backoff",
        ),
        (
            [{"error_type": "rate_limit"}, {"error_type": "rate_limit"}],
            502,
            ErrorCategory.RATE_LIMIT,
            "agent_execution_failed",
            True,
            "rate_limit_backoff",
        ),
        (
            [{"error_type": "unavailable"}, {"error_type": "unavailable"}],
            502,
            ErrorCategory.PROVIDER_UNAVAILABLE,
            "agent_execution_failed",
            True,
            "backoff",
        ),
        (
            [{"error_type": "config_error"}, {"error_type": "auth_error"}],
            504,
            ErrorCategory.CONFIG_OR_AUTH,
            "agent_execution_failed",
            False,
            "none",
        ),
        (
            [{"error_type": "invalid_output"}, {"error_type": "validation_error"}],
            504,
            ErrorCategory.VALIDATION_OR_SCHEMA,
            "agent_execution_failed",
            False,
            "none",
        ),
        # Mixed transient cases
        (
            [{"error_type": "rate_limit"}, {"error_type": "timeout"}],
            503,
            ErrorCategory.RATE_LIMIT,
            "agent_execution_failed",
            True,
            "rate_limit_backoff",
        ),
        (
            [{"error_type": "timeout"}, {"error_type": "unavailable"}],
            503,
            ErrorCategory.PROVIDER_UNAVAILABLE,
            "agent_execution_failed",
            True,
            "backoff",
        ),
        (
            [{"error_type": "rate_limit"}, {"error_type": "invalid_output"}],
            502,
            ErrorCategory.RATE_LIMIT,
            "agent_execution_failed",
            True,
            "rate_limit_backoff",
        ),
        (
            [{"error_type": "timeout"}, {"error_type": "invalid_output"}],
            502,
            ErrorCategory.PROVIDER_UNAVAILABLE,
            "agent_execution_failed",
            True,
            "backoff",
        ),
        # Mixed permanent-only and unknown error_types never become retryable on 504/502
        (
            [{"error_type": "config_error"}, {"error_type": "invalid_output"}],
            504,
            ErrorCategory.UNKNOWN,
            "agent_execution_failed",
            False,
            "none",
        ),
        (
            [{"error_type": "provider_error"}],
            504,
            ErrorCategory.UNKNOWN,
            "agent_execution_failed",
            False,
            "none",
        ),
    ],
)
def test_llm_all_failed_classification_precedence_matrix(
    attempts: list[dict[str, str]],
    http_status: int,
    expected_category: ErrorCategory,
    expected_code: str,
    expected_retryable: bool,
    expected_hint: str,
):
    res = classify_exception(
        LLMAllProvidersFailedError("failed", attempts=attempts, http_status=http_status)
    )
    assert res.category == expected_category
    assert res.safe_code == expected_code
    assert res.retryable is expected_retryable
    assert res.retry_hint == expected_hint


@pytest.mark.parametrize(
    "error_types,http_status,expected_category,expected_code,expected_retryable,expected_hint",
    [
        # Homogeneous with normal and conflicting HTTP status
        (
            ["timeout", "timeout"],
            502,
            ErrorCategory.TIMEOUT,
            "timeout",
            True,
            "backoff",
        ),
        (
            ["rate_limit", "rate_limit"],
            504,
            ErrorCategory.RATE_LIMIT,
            "agent_execution_failed",
            True,
            "rate_limit_backoff",
        ),
        (
            ["unavailable", "unavailable"],
            502,
            ErrorCategory.PROVIDER_UNAVAILABLE,
            "agent_execution_failed",
            True,
            "backoff",
        ),
        (
            ["invalid_response", "invalid_response"],
            504,
            ErrorCategory.VALIDATION_OR_SCHEMA,
            "agent_execution_failed",
            False,
            "none",
        ),
        (
            ["config_error", "auth_error"],
            504,
            ErrorCategory.CONFIG_OR_AUTH,
            "agent_execution_failed",
            False,
            "none",
        ),
        # Mixed transient and transient + permanent
        (
            ["rate_limit", "timeout"],
            504,
            ErrorCategory.RATE_LIMIT,
            "agent_execution_failed",
            True,
            "rate_limit_backoff",
        ),
        (
            ["timeout", "invalid_response"],
            502,
            ErrorCategory.PROVIDER_UNAVAILABLE,
            "agent_execution_failed",
            True,
            "backoff",
        ),
        (
            ["unavailable", "invalid_response"],
            503,
            ErrorCategory.PROVIDER_UNAVAILABLE,
            "agent_execution_failed",
            True,
            "backoff",
        ),
        # Mixed permanent-only and unknown never become retryable on 504
        (
            ["auth_error", "invalid_response"],
            504,
            ErrorCategory.UNKNOWN,
            "agent_execution_failed",
            False,
            "none",
        ),
        (
            ["provider_error"],
            504,
            ErrorCategory.UNKNOWN,
            "agent_execution_failed",
            False,
            "none",
        ),
    ],
)
def test_agent1_search_failed_classification_precedence_matrix(
    error_types: list[str],
    http_status: int,
    expected_category: ErrorCategory,
    expected_code: str,
    expected_retryable: bool,
    expected_hint: str,
):
    res = classify_exception(
        Agent1SearchFailedError(
            "search failed",
            errors=[_search_err(et) for et in error_types],
            http_status=http_status,
        )
    )
    assert res.category == expected_category
    assert res.safe_code == expected_code
    assert res.retryable is expected_retryable
    assert res.retry_hint == expected_hint
