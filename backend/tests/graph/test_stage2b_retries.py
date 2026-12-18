"""Stage 2B deterministic tests for bounded retries, backoff, safety guards, and isolation."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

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
from app.graph.builder import LangGraphAgentOrchestrator, build_orchestration_graph
from app.graph.policies import (
    BOUNDED_RETRY_EXECUTION_POLICY,
    DEFAULT_EXECUTION_POLICY,
    GraphExecutionPolicy,
    compute_backoff_seconds,
    provider_already_retried,
)
from app.graph.state import create_initial_state
from app.providers.gemini import (
    GeminiConfigError,
    GeminiRateLimitError,
    GeminiTimeoutError,
)
from app.providers.groq import (
    GroqAuthError,
    GroqRateLimitError,
    GroqTimeoutError,
    GroqUnavailableError,
)
from app.providers.llm.errors import ProviderFailure
from app.providers.llm_router import (
    LLMAllProvidersFailedError,
    LLMInvalidOutputError,
    LLMOutputValidationError,
)
from app.providers.tavily import (
    TavilyAuthError,
    TavilyConfigError,
    TavilyInvalidResponseError,
    TavilyRateLimitError,
    TavilyTimeoutError,
    TavilyUnavailableError,
)
from app.schemas.agent1 import Agent1OverallStatus, Agent1RunResponse
from app.schemas.contracts import ProviderError
from app.schemas.evidence import EvidencePackage
from app.schemas.idea import IdeaBrief
from app.schemas.research import ResearchCategory, SearchQueryError


def _submission(run_id: str = "stage2b-001") -> StartupSubmission:
    return StartupSubmission(
        run_id=run_id,
        idea="A mobile app that forecasts inventory for independent retail shops.",
        target_geography="India",
        target_customer="Independent shop owners",
    )


def _agent1_output(
    status: Agent1OverallStatus = Agent1OverallStatus.SUCCESS,
) -> Agent1RunResponse:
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
        execution_metadata=type("Agent1Metadata", (), {"overall_status": status})(),
    )


def _agent2_output(
    status: MarketAnalysisStatus = MarketAnalysisStatus.COMPLETED,
) -> MarketAnalysisResponse:
    return MarketAnalysisResponse.model_construct(
        status=status,
        market_overview=MarketOverview(
            industry="Retail technology",
            sub_industry="Inventory software",
            business_model="B2B SaaS",
            target_geography=["India"],
            target_customer_segments=["Independent retailers"],
        ),
        evidence=[],
    )


def _agent3_report(
    evidence_status: str = "degraded",
    *,
    queries: list[str] | None = None,
    errors: list[str] | None = None,
) -> CompetitorReport:
    return CompetitorReport(
        idea="",
        competitors=[],
        search_queries_used=["competitor query"] if queries is None else queries,
        errors=errors or [],
        evidence_status=evidence_status,
    )


class _FakeClock:
    def __init__(self, initial: float = 1000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeSleep:
    def __init__(
        self,
        clock: _FakeClock,
        *,
        extra_clock_advance: float = 0.0,
        on_sleep: Callable[[float], None] | None = None,
    ) -> None:
        self._clock = clock
        self._extra_clock_advance = extra_clock_advance
        self._on_sleep = on_sleep
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)
        if self._on_sleep is not None:
            self._on_sleep(delay)
        self._clock.advance(delay + self._extra_clock_advance)


class _ScriptedSyncAgent:
    """Runs a deterministic sequence of outcomes (exception or return value)."""

    def __init__(self, outcomes: list[Any], *, on_call: Callable[[int], None] | None = None):
        self._outcomes = list(outcomes)
        self._on_call = on_call
        self.calls: list[Any] = []

    def run(self, request: Any) -> Any:
        idx = len(self.calls)
        self.calls.append(request)
        if self._on_call is not None:
            self._on_call(idx)
        outcome = self._outcomes[min(idx, len(self._outcomes) - 1)]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class _ScriptedAsyncAgent3:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[tuple[str, Any]] = []

    async def run(self, idea: str, *, context: Any = None) -> CompetitorReport:
        idx = len(self.calls)
        self.calls.append((idea, context))
        outcome = self._outcomes[min(idx, len(self._outcomes) - 1)]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome.model_copy(update={"idea": idea})


# ---------------------------------------------------------------------------
# 1. Policy bounds, backoff math, rate-limit backoff, and deterministic jitter
# ---------------------------------------------------------------------------


def test_retry_policy_bounds_and_backoff_math():
    assert DEFAULT_EXECUTION_POLICY.retries_enabled is False
    assert BOUNDED_RETRY_EXECUTION_POLICY.retries_enabled is True
    assert BOUNDED_RETRY_EXECUTION_POLICY.agent1_max_retries == 1

    with pytest.raises(ValidationError):
        GraphExecutionPolicy(agent1_max_retries=3)
    with pytest.raises(ValidationError):
        GraphExecutionPolicy(agent2_max_retries=3)
    with pytest.raises(ValidationError):
        GraphExecutionPolicy(agent3_max_retries=3)
    with pytest.raises(ValidationError):
        GraphExecutionPolicy(retry_jitter_ratio=0.6)

    policy = GraphExecutionPolicy(
        agent1_max_retries=2,
        retry_initial_backoff_seconds=1.5,
        retry_backoff_factor=3.0,
        retry_max_backoff_seconds=4.0,
        rate_limit_initial_backoff_seconds=2.5,
        rate_limit_max_backoff_seconds=6.0,
        retry_jitter_ratio=0.0,
    )
    # Standard exponential backoff clamped to max_delay
    assert (
        compute_backoff_seconds(retry_index=0, retry_hint="backoff", policy=policy)
        == 1.5
    )
    assert (
        compute_backoff_seconds(retry_index=1, retry_hint="backoff", policy=policy)
        == 4.0  # 1.5 * 3 = 4.5 -> clamped to 4.0
    )
    # Rate-limit-aware backoff clamped to rate_limit_max_backoff_seconds
    assert (
        compute_backoff_seconds(retry_index=0, retry_hint="rate_limit_backoff", policy=policy)
        == 2.5
    )
    assert (
        compute_backoff_seconds(retry_index=1, retry_hint="rate_limit_backoff", policy=policy)
        == 6.0  # 2.5 * 3 = 7.5 -> clamped to 6.0
    )

    # Deterministic bounded jitter (still capped at max_delay)
    jitter_policy = GraphExecutionPolicy(
        agent1_max_retries=2,
        retry_initial_backoff_seconds=2.0,
        retry_backoff_factor=2.0,
        retry_max_backoff_seconds=4.5,
        retry_jitter_ratio=0.25,
    )
    assert (
        compute_backoff_seconds(
            retry_index=0,
            retry_hint="backoff",
            policy=jitter_policy,
            jitter_fn=lambda: 0.5,
        )
        == 2.25  # 2.0 + (2.0 * 0.25 * 0.5)
    )
    assert (
        compute_backoff_seconds(
            retry_index=1,
            retry_hint="backoff",
            policy=jitter_policy,
            jitter_fn=lambda: 1.0,
        )
        == 4.5  # 4.0 + 1.0 = 5.0 -> clamped to 4.5
    )


# ---------------------------------------------------------------------------
# 2. Transient timeout, provider unavailable, rate-limit, and max-retry behavior
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_transient_timeout_and_unavailable_retries_succeed_with_accurate_metadata():
    clock = _FakeClock(1000.0)
    sleeper = _FakeSleep(clock)
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=60.0,
        agent1_max_retries=2,
        agent2_max_retries=2,
        agent3_max_retries=2,
        retry_initial_backoff_seconds=1.0,
        retry_backoff_factor=2.0,
        retry_max_backoff_seconds=5.0,
        min_node_budget_seconds=2.0,
    )

    a1_out = _agent1_output(Agent1OverallStatus.PARTIAL_SUCCESS)
    a2_out = _agent2_output(MarketAnalysisStatus.PARTIAL)
    a3_rep = _agent3_report(evidence_status="insufficient")

    # Agent 1: completed sync TavilyTimeoutError -> retry 1 succeeds.
    agent1 = _ScriptedSyncAgent([TavilyTimeoutError("timed out"), a1_out])
    # Agent 2: TavilyUnavailableError x2 -> retry 2 succeeds.
    agent2 = _ScriptedSyncAgent(
        [TavilyUnavailableError("503"), httpx.ConnectError("reset"), a2_out]
    )
    # Agent 3: Gemini ProviderFailure(network_error) -> retry 1 succeeds.
    gemini_net_err = ProviderFailure(
        ProviderError(
            provider="gemini",
            stage="idea_understanding",
            code="network_error",
            message="reset",
            retryable=True,
        )
    )
    agent3 = _ScriptedAsyncAgent3([gemini_net_err, a3_rep])

    graph = build_orchestration_graph(
        agent1_runner=agent1,
        agent2_agent=agent2,
        agent3_agent=agent3,
        policy=policy,
        clock=clock,
        sleep=sleeper,
    )
    final_state = await graph.ainvoke(
        create_initial_state(_submission("retry-success"), policy=policy, now=clock())
    )
    response = final_state["response"]

    assert response.overall_status == OrchestrationStatus.SUCCEEDED
    assert response.agent1.status == AgentStatus.SUCCEEDED
    assert response.agent1.output is a1_out
    assert response.agent2.status == AgentStatus.SUCCEEDED
    assert response.agent2.output is a2_out
    assert response.agent3.status == AgentStatus.SUCCEEDED
    assert response.agent3.output.evidence_status == "insufficient"

    assert final_state["agent1_attempts"] == 2
    assert final_state["agent2_attempts"] == 3
    assert final_state["agent3_attempts"] == 2

    meta = final_state["execution_metadata"]
    assert meta["retries_enabled"] is True
    assert meta["agent_retries"]["agent1"] == {
        "attempts": 2,
        "retries": 1,
        "retry_reasons": ["timeout:backoff"],
        "backoff_durations_seconds": [1.0],
        "retry_stop_reason": None,
    }
    assert meta["agent_retries"]["agent2"] == {
        "attempts": 3,
        "retries": 2,
        "retry_reasons": ["provider_unavailable:backoff", "provider_unavailable:backoff"],
        "backoff_durations_seconds": [1.0, 2.0],
        "retry_stop_reason": None,
    }
    assert meta["agent_retries"]["agent3"] == {
        "attempts": 2,
        "retries": 1,
        "retry_reasons": ["provider_unavailable:backoff"],
        "backoff_durations_seconds": [1.0],
        "retry_stop_reason": None,
    }
    assert sleeper.delays == [1.0, 1.0, 2.0, 1.0]


@pytest.mark.asyncio
async def test_rate_limit_uses_rate_limit_backoff_and_respects_max_retries():
    clock = _FakeClock(500.0)
    sleeper = _FakeSleep(clock)
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=100.0,
        agent1_max_retries=2,
        retry_initial_backoff_seconds=1.0,
        retry_backoff_factor=2.0,
        retry_max_backoff_seconds=3.0,
        rate_limit_initial_backoff_seconds=3.0,
        rate_limit_max_backoff_seconds=5.0,
        min_node_budget_seconds=2.0,
    )
    search_rl = Agent1SearchFailedError(
        "rate limited",
        errors=[
            SearchQueryError(
                query="q1",
                category=ResearchCategory.MARKET_RESEARCH,
                error_type="rate_limit",
                message="429",
            )
        ],
        http_status=503,
    )
    agent1 = _ScriptedSyncAgent(
        [search_rl, TavilyRateLimitError("429"), GeminiRateLimitError("429")]
    )
    agent2 = _ScriptedSyncAgent([_agent2_output()])
    agent3 = _ScriptedAsyncAgent3([_agent3_report()])

    graph = build_orchestration_graph(
        agent1_runner=agent1,
        agent2_agent=agent2,
        agent3_agent=agent3,
        policy=policy,
        clock=clock,
        sleep=sleeper,
    )
    final_state = await graph.ainvoke(
        create_initial_state(_submission("rl-exhaust"), policy=policy, now=clock())
    )
    response = final_state["response"]

    # Initial + 2 retries = 3 total attempts; rate-limit delays: 3.0, then min(5.0, 6.0)=5.0.
    assert len(agent1.calls) == 3
    assert not agent2.calls
    assert not agent3.calls
    assert response.agent1.status == AgentStatus.FAILED
    assert response.agent2.status == AgentStatus.SKIPPED
    assert response.agent3.status == AgentStatus.SKIPPED
    assert response.overall_status == OrchestrationStatus.FAILED
    assert sleeper.delays == [3.0, 5.0]
    assert final_state["execution_metadata"]["agent_retries"]["agent1"] == {
        "attempts": 3,
        "retries": 2,
        "retry_reasons": ["rate_limit:rate_limit_backoff", "rate_limit:rate_limit_backoff"],
        "backoff_durations_seconds": [3.0, 5.0],
        "retry_stop_reason": "max_retries_exhausted",
    }


# ---------------------------------------------------------------------------
# 3. Workflow deadline exhaustion before and during backoff
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_retry_or_sleep_when_remaining_budget_insufficient_for_next_attempt():
    clock = _FakeClock(100.0)
    sleeper = _FakeSleep(clock)
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=10.0,
        agent1_max_retries=2,
        retry_initial_backoff_seconds=3.0,
        min_node_budget_seconds=3.0,
    )
    # Agent 1 consumes 5s before failing -> remaining=5s; backoff=3s leaves 2s < min_budget=3s.
    agent1 = _ScriptedSyncAgent(
        [TavilyUnavailableError("503")],
        on_call=lambda _i: clock.advance(5.0),
    )
    graph = build_orchestration_graph(
        agent1_runner=agent1,
        agent2_agent=_ScriptedSyncAgent([_agent2_output()]),
        agent3_agent=_ScriptedAsyncAgent3([_agent3_report()]),
        policy=policy,
        clock=clock,
        sleep=sleeper,
    )
    final_state = await graph.ainvoke(
        create_initial_state(_submission("budget-before-sleep"), policy=policy, now=clock())
    )

    assert len(agent1.calls) == 1
    assert sleeper.delays == []
    assert final_state["response"].agent1.status == AgentStatus.FAILED
    assert (
        final_state["execution_metadata"]["agent_retries"]["agent1"]["retry_stop_reason"]
        == "insufficient_budget_for_next_attempt"
    )


@pytest.mark.asyncio
async def test_workflow_deadline_exhaustion_during_backoff_prevents_retry_and_preserves_upstream():
    clock = _FakeClock(100.0)
    # Sleep advances clock by backoff (2s) + 7s stall = 9s -> remaining=1s < min_budget=2s.
    sleeper = _FakeSleep(clock, extra_clock_advance=7.0)
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=10.0,
        agent1_max_retries=0,
        agent2_max_retries=0,
        agent3_max_retries=2,
        retry_initial_backoff_seconds=2.0,
        min_node_budget_seconds=2.0,
    )
    a1_out = _agent1_output()
    a2_out = _agent2_output()
    agent3 = _ScriptedAsyncAgent3([httpx.ConnectError("transient"), _agent3_report()])

    graph = build_orchestration_graph(
        agent1_runner=_ScriptedSyncAgent([a1_out]),
        agent2_agent=_ScriptedSyncAgent([a2_out]),
        agent3_agent=agent3,
        policy=policy,
        clock=clock,
        sleep=sleeper,
    )
    final_state = await graph.ainvoke(
        create_initial_state(_submission("budget-during-backoff"), policy=policy, now=clock())
    )
    response = final_state["response"]

    assert len(agent3.calls) == 1
    assert sleeper.delays == [2.0]
    assert response.agent1.status == AgentStatus.SUCCEEDED
    assert response.agent1.output is a1_out
    assert response.agent2.status == AgentStatus.SUCCEEDED
    assert response.agent2.output is a2_out
    assert response.agent3.status == AgentStatus.FAILED
    assert response.agent3.errors[0].code == "timeout"
    assert response.overall_status == OrchestrationStatus.PARTIAL
    assert final_state["agent3_attempts"] == 1
    assert final_state["agent3_context_mode"] == "full"
    assert final_state["execution_metadata"]["budget_exhausted_at"] == "agent3"
    assert final_state["execution_metadata"]["agent_retries"]["agent3"] == {
        "attempts": 1,
        "retries": 0,
        "retry_reasons": ["provider_unavailable:backoff"],
        "backoff_durations_seconds": [2.0],
        "retry_stop_reason": "deadline_exhausted_during_backoff",
    }


# ---------------------------------------------------------------------------
# 4. Non-retryable errors and provider-retry multiplication guards
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc,expected_stop_prefix",
    [
        (TavilyAuthError("401"), "non_retryable_config_or_auth"),
        (GroqAuthError("403"), "non_retryable_config_or_auth"),
        (GeminiConfigError("missing key"), "non_retryable_config_or_auth"),
        (TavilyConfigError("bad config"), "non_retryable_config_or_auth"),
        (TavilyInvalidResponseError("bad json"), "non_retryable_validation_or_schema"),
        (
            LLMInvalidOutputError(
                "bad json",
                attempts=[
                    {"provider": "gemini", "error_type": "rate_limit"},
                    {"provider": "groq", "error_type": "invalid_output"},
                ],
            ),
            "non_retryable_validation_or_schema",
        ),
        (
            LLMOutputValidationError(
                "bad schema",
                attempts=[
                    {"provider": "gemini", "error_type": "timeout"},
                    {"provider": "groq", "error_type": "validation_error"},
                ],
            ),
            "non_retryable_validation_or_schema",
        ),
        (RuntimeError("unexpected"), "non_retryable_unknown"),
        (OSError("generic os error"), "non_retryable_unknown"),
        # Provider-level retry multiplication guards (Section 5)
        (
            LLMAllProvidersFailedError(
                "all failed",
                attempts=[
                    {"provider": "gemini", "error_type": "rate_limit"},
                    {"provider": "groq", "error_type": "unavailable"},
                ],
                http_status=503,
            ),
            "provider_already_retried",
        ),
        (GroqRateLimitError("429"), "provider_already_retried"),
        (GroqTimeoutError("timeout"), "provider_already_retried"),
        (GroqUnavailableError("503"), "provider_already_retried"),
        (
            ProviderFailure(
                ProviderError(
                    provider="tavily",
                    stage="search",
                    code="rate_limited",
                    message="429",
                    retryable=True,
                )
            ),
            "provider_already_retried",
        ),
    ],
)
async def test_non_retryable_and_already_retried_provider_failures_never_retry(
    exc: Exception,
    expected_stop_prefix: str,
):
    clock = _FakeClock(500.0)
    sleeper = _FakeSleep(clock)
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=60.0,
        agent1_max_retries=2,
        agent2_max_retries=2,
        agent3_max_retries=2,
        retry_initial_backoff_seconds=1.0,
        min_node_budget_seconds=1.0,
    )
    agent1 = _ScriptedSyncAgent([exc])
    graph = build_orchestration_graph(
        agent1_runner=agent1,
        agent2_agent=_ScriptedSyncAgent([_agent2_output()]),
        agent3_agent=_ScriptedAsyncAgent3([_agent3_report()]),
        policy=policy,
        clock=clock,
        sleep=sleeper,
    )

    final_state = await graph.ainvoke(
        create_initial_state(_submission("no-retry"), policy=policy, now=clock())
    )
    assert len(agent1.calls) == 1
    assert sleeper.delays == []
    assert final_state["agent1_attempts"] == 1
    assert final_state["execution_metadata"]["agent_retries"]["agent1"]["retries"] == 0
    assert (
        final_state["execution_metadata"]["agent_retries"]["agent1"]["retry_stop_reason"]
        == expected_stop_prefix
    )


def test_provider_already_retried_distinguishes_retried_vs_non_retried_paths():
    assert provider_already_retried(
        LLMAllProvidersFailedError("x", attempts=[{"error_type": "timeout"}], http_status=504)
    )
    assert provider_already_retried(GroqRateLimitError("429"))
    assert provider_already_retried(
        ProviderFailure(
            ProviderError(
                provider="tavily",
                stage="search",
                code="timeout",
                message="timeout",
                retryable=True,
            )
        )
    )
    assert not provider_already_retried(TavilyTimeoutError("sync tavily has 0 retries"))
    assert not provider_already_retried(
        ProviderFailure(
            ProviderError(
                provider="gemini",
                stage="idea_understanding",
                code="rate_limited",
                message="429",
                retryable=True,
            )
        )
    )
    assert not provider_already_retried(GeminiTimeoutError("direct gemini"))


@pytest.mark.asyncio
async def test_returned_failed_schemas_are_not_retried():
    clock = _FakeClock(500.0)
    sleeper = _FakeSleep(clock)
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=60.0,
        agent1_max_retries=2,
        agent2_max_retries=2,
        agent3_max_retries=2,
    )
    # Agent 2 returns MarketAnalysisStatus.FAILED -> must NOT retry
    a1_out = _agent1_output()
    failed_a2 = _agent2_output(MarketAnalysisStatus.FAILED)
    agent2 = _ScriptedSyncAgent([failed_a2])
    agent3 = _ScriptedAsyncAgent3([_agent3_report()])
    g2 = build_orchestration_graph(
        agent1_runner=_ScriptedSyncAgent([a1_out]),
        agent2_agent=agent2,
        agent3_agent=agent3,
        policy=policy,
        clock=clock,
        sleep=sleeper,
    )
    s2 = await g2.ainvoke(
        create_initial_state(_submission("a2-ret-fail"), policy=policy, now=clock())
    )
    assert len(agent2.calls) == 1
    assert not agent3.calls
    assert s2["response"].agent1.output is a1_out
    assert s2["response"].agent2.output is failed_a2
    assert s2["response"].agent3.status == AgentStatus.SKIPPED
    assert (
        s2["execution_metadata"]["agent_retries"]["agent2"]["retry_stop_reason"]
        == "returned_failed_status"
    )

    # Agent 3 returns empty queries + errors -> must NOT retry
    failed_a3 = _agent3_report(evidence_status="insufficient", queries=[], errors=["raw error"])
    agent3_ret = _ScriptedAsyncAgent3([failed_a3])
    g3 = build_orchestration_graph(
        agent1_runner=_ScriptedSyncAgent([a1_out]),
        agent2_agent=_ScriptedSyncAgent([_agent2_output()]),
        agent3_agent=agent3_ret,
        policy=policy,
        clock=clock,
        sleep=sleeper,
    )
    s3 = await g3.ainvoke(
        create_initial_state(_submission("a3-ret-fail"), policy=policy, now=clock())
    )
    assert len(agent3_ret.calls) == 1
    assert s3["response"].agent3.status == AgentStatus.FAILED
    assert s3["response"].overall_status == OrchestrationStatus.PARTIAL
    assert (
        s3["execution_metadata"]["agent_retries"]["agent3"]["retry_stop_reason"]
        == "returned_failed_report"
    )
    assert sleeper.delays == []


# ---------------------------------------------------------------------------
# 5. Critical synchronous worker timeout safety (Agent 1 & Agent 2)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_agent", ["agent1", "agent2"])
async def test_sync_agent_node_timeout_never_retries_while_worker_may_still_be_running(
    failing_agent: str,
):
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    calls: list[Any] = []

    class _BlockingWorker:
        def __init__(self, out: Any) -> None:
            self._out = out

        def run(self, req: Any) -> Any:
            calls.append(req)
            started.set()
            release.wait(timeout=3.0)
            finished.set()
            return self._out

    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=10.0,
        agent1_timeout_seconds=0.05 if failing_agent == "agent1" else 5.0,
        agent2_timeout_seconds=0.05 if failing_agent == "agent2" else 5.0,
        agent3_timeout_seconds=5.0,
        agent1_max_retries=2,
        agent2_max_retries=2,
        agent3_max_retries=2,
        retry_initial_backoff_seconds=0.01,
        min_node_budget_seconds=0.01,
    )
    sleep_delays: list[float] = []

    async def _spy_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    a1_out = _agent1_output()
    a1_runner: Any = (
        _BlockingWorker(a1_out) if failing_agent == "agent1" else _ScriptedSyncAgent([a1_out])
    )
    a2_agent: Any = (
        _BlockingWorker(_agent2_output())
        if failing_agent == "agent2"
        else _ScriptedSyncAgent([_agent2_output()])
    )
    a3_agent = _ScriptedAsyncAgent3([_agent3_report()])

    graph = build_orchestration_graph(
        agent1_runner=a1_runner,
        agent2_agent=a2_agent,
        agent3_agent=a3_agent,
        policy=policy,
        sleep=_spy_sleep,
    )

    try:
        final_state = await graph.ainvoke(
            create_initial_state(_submission("sync-no-retry"), policy=policy)
        )
        response = final_state["response"]

        assert started.is_set() is True
        assert finished.is_set() is False
        assert len(calls) == 1
        assert sleep_delays == []
        assert not a3_agent.calls

        retry_meta = final_state["execution_metadata"]["agent_retries"][failing_agent]
        assert retry_meta["attempts"] == 1
        assert retry_meta["retries"] == 0
        assert retry_meta["retry_stop_reason"] == "sync_worker_timeout_unsafe"

        if failing_agent == "agent1":
            assert response.agent1.status == AgentStatus.FAILED
            assert response.agent1.errors[0].code == "timeout"
            assert response.agent2.status == AgentStatus.SKIPPED
            assert response.agent3.status == AgentStatus.SKIPPED
            assert response.overall_status == OrchestrationStatus.FAILED
        else:
            assert response.agent1.status == AgentStatus.SUCCEEDED
            assert response.agent1.output is a1_out
            assert response.agent2.status == AgentStatus.FAILED
            assert response.agent2.errors[0].code == "timeout"
            assert response.agent3.status == AgentStatus.SKIPPED
            assert response.overall_status == OrchestrationStatus.PARTIAL
    finally:
        release.set()

    assert await asyncio.to_thread(finished.wait, 2.0) is True
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# 6. No overlapping Agent 3 async attempts across timeout + retry
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent3_async_timeout_retry_never_overlaps_attempts():
    active = 0
    max_active = 0
    events: list[str] = []

    class _NonOverlappingAgent3:
        def __init__(self) -> None:
            self.call_count = 0

        async def run(self, idea: str, *, context: Any = None) -> CompetitorReport:
            nonlocal active, max_active
            self.call_count += 1
            attempt_no = self.call_count
            active += 1
            max_active = max(max_active, active)
            events.append(f"start-{attempt_no}")
            try:
                if attempt_no == 1:
                    # Wait until asyncio.timeout cancels attempt 1.
                    await asyncio.Future()
                return _agent3_report().model_copy(update={"idea": idea})
            finally:
                events.append(f"exit-{attempt_no}")
                active -= 1

    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=10.0,
        agent3_timeout_seconds=0.05,
        agent3_max_retries=2,
        retry_initial_backoff_seconds=0.01,
        min_node_budget_seconds=0.01,
    )
    sleep_delays: list[float] = []

    async def _fast_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    a3 = _NonOverlappingAgent3()
    graph = build_orchestration_graph(
        agent1_runner=_ScriptedSyncAgent([_agent1_output()]),
        agent2_agent=_ScriptedSyncAgent([_agent2_output()]),
        agent3_agent=a3,
        policy=policy,
        sleep=_fast_sleep,
    )
    final_state = await graph.ainvoke(
        create_initial_state(_submission("a3-no-overlap"), policy=policy)
    )

    assert final_state["response"].overall_status == OrchestrationStatus.SUCCEEDED
    assert a3.call_count == 2
    assert max_active == 1
    assert events == ["start-1", "exit-1", "start-2", "exit-2"]
    assert sleep_delays == [0.01]
    assert final_state["execution_metadata"]["agent_retries"]["agent3"] == {
        "attempts": 2,
        "retries": 1,
        "retry_reasons": ["timeout:backoff"],
        "backoff_durations_seconds": [0.01],
        "retry_stop_reason": None,
    }


# ---------------------------------------------------------------------------
# 7. Deterministic cancellation during backoff across all three agents
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("target_agent", ["agent1", "agent2", "agent3"])
async def test_cancellation_during_backoff_propagates_without_starting_next_attempt(
    target_agent: str,
):
    entered_backoff = asyncio.Event()

    async def _blocking_sleep(_delay: float) -> None:
        entered_backoff.set()
        await asyncio.Future()

    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=60.0,
        agent1_max_retries=2,
        agent2_max_retries=2,
        agent3_max_retries=2,
        retry_initial_backoff_seconds=1.0,
        min_node_budget_seconds=1.0,
    )

    a1 = _ScriptedSyncAgent(
        [TavilyUnavailableError("503"), _agent1_output()]
        if target_agent == "agent1"
        else [_agent1_output()]
    )
    a2 = _ScriptedSyncAgent(
        [TavilyUnavailableError("503"), _agent2_output()]
        if target_agent == "agent2"
        else [_agent2_output()]
    )
    a3 = _ScriptedAsyncAgent3(
        [httpx.ConnectError("503"), _agent3_report()]
        if target_agent == "agent3"
        else [_agent3_report()]
    )

    orch = LangGraphAgentOrchestrator(
        agent1_runner=a1,
        agent2_agent=a2,
        agent3_agent=a3,
        policy=policy,
        sleep=_blocking_sleep,
    )

    task = asyncio.create_task(orch.run(_submission(f"cancel-backoff-{target_agent}")))
    await asyncio.wait_for(entered_backoff.wait(), timeout=2.0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    # Only the initial attempt ran for the target agent; the retry was never started.
    if target_agent == "agent1":
        assert len(a1.calls) == 1
        assert len(a2.calls) == 0
        assert len(a3.calls) == 0
    elif target_agent == "agent2":
        assert len(a1.calls) == 1
        assert len(a2.calls) == 1
        assert len(a3.calls) == 0
    else:
        assert len(a1.calls) == 1
        assert len(a2.calls) == 1
        assert len(a3.calls) == 1


# ---------------------------------------------------------------------------
# 8. Concurrent invocations on the same compiled graph isolate retry metadata
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_invocations_on_shared_graph_isolate_retry_metadata_and_outputs():
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=60.0,
        agent1_max_retries=2,
        agent2_max_retries=2,
        agent3_max_retries=2,
        retry_initial_backoff_seconds=1.0,
        retry_backoff_factor=2.0,
        retry_max_backoff_seconds=6.0,
        min_node_budget_seconds=1.0,
    )

    per_run_counts: dict[str, int] = {}

    class _RunKeyedAgent1:
        def run(self, req: Any) -> Agent1RunResponse:
            key = req.idea
            count = per_run_counts.get(key, 0) + 1
            per_run_counts[key] = count
            if "retry-twice" in key and count <= 2:
                raise TavilyUnavailableError("503")
            if "auth-fail" in key:
                raise TavilyAuthError("401")
            return _agent1_output()

    async def _instant_sleep(_delay: float) -> None:
        await asyncio.sleep(0)

    shared_graph = build_orchestration_graph(
        agent1_runner=_RunKeyedAgent1(),
        agent2_agent=_ScriptedSyncAgent([_agent2_output()]),
        agent3_agent=_ScriptedAsyncAgent3([_agent3_report()]),
        policy=policy,
        clock=lambda: 500.0,
        sleep=_instant_sleep,
    )

    sub_retry = StartupSubmission(
        run_id="conc-retry-2",
        idea="A mobile app for retry-twice inventory forecasting in shops.",
        target_geography="India",
    )
    sub_clean = StartupSubmission(
        run_id="conc-clean",
        idea="A mobile app for clean-pass inventory forecasting in shops.",
        target_geography="India",
    )
    sub_auth = StartupSubmission(
        run_id="conc-auth-fail",
        idea="A mobile app for auth-fail inventory forecasting in shops.",
        target_geography="India",
    )

    st_retry, st_clean, st_auth = await asyncio.gather(
        shared_graph.ainvoke(create_initial_state(sub_retry, policy=policy, now=500.0)),
        shared_graph.ainvoke(create_initial_state(sub_clean, policy=policy, now=500.0)),
        shared_graph.ainvoke(create_initial_state(sub_auth, policy=policy, now=500.0)),
    )

    assert st_retry["response"].overall_status == OrchestrationStatus.SUCCEEDED
    assert st_retry["agent1_attempts"] == 3
    assert st_retry["execution_metadata"]["agent_retries"]["agent1"] == {
        "attempts": 3,
        "retries": 2,
        "retry_reasons": ["provider_unavailable:backoff", "provider_unavailable:backoff"],
        "backoff_durations_seconds": [1.0, 2.0],
        "retry_stop_reason": None,
    }

    assert st_clean["response"].overall_status == OrchestrationStatus.SUCCEEDED
    assert st_clean["agent1_attempts"] == 1
    assert st_clean["execution_metadata"]["agent_retries"]["agent1"] == {
        "attempts": 1,
        "retries": 0,
        "retry_reasons": [],
        "backoff_durations_seconds": [],
        "retry_stop_reason": None,
    }

    assert st_auth["response"].overall_status == OrchestrationStatus.FAILED
    assert st_auth["agent1_attempts"] == 1
    assert st_auth["execution_metadata"]["agent_retries"]["agent1"] == {
        "attempts": 1,
        "retries": 0,
        "retry_reasons": [],
        "backoff_durations_seconds": [],
        "retry_stop_reason": "non_retryable_config_or_auth",
    }


@pytest.mark.asyncio
async def test_agent2_retry_exhaustion_preserves_agent1_output_and_applies_injected_jitter():
    clock = _FakeClock(500.0)
    sleeper = _FakeSleep(clock)
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=60.0,
        agent2_max_retries=2,
        retry_initial_backoff_seconds=2.0,
        retry_backoff_factor=2.0,
        retry_max_backoff_seconds=5.0,
        retry_jitter_ratio=0.25,
        min_node_budget_seconds=1.0,
    )
    a1_out = _agent1_output()
    agent2 = _ScriptedSyncAgent([TavilyUnavailableError("503")])
    agent3 = _ScriptedAsyncAgent3([_agent3_report()])

    orch = LangGraphAgentOrchestrator(
        agent1_runner=_ScriptedSyncAgent([a1_out]),
        agent2_agent=agent2,
        agent3_agent=agent3,
        policy=policy,
        clock=clock,
        sleep=sleeper,
        jitter_fn=lambda: 0.5,
    )
    final_state = await orch.graph.ainvoke(
        create_initial_state(_submission("a2-jitter-exhaust"), policy=policy, now=clock())
    )
    response = final_state["response"]

    assert response.agent1.status == AgentStatus.SUCCEEDED
    assert response.agent1.output is a1_out
    assert response.agent2.status == AgentStatus.FAILED
    assert response.agent3.status == AgentStatus.SKIPPED
    assert response.overall_status == OrchestrationStatus.PARTIAL
    assert not agent3.calls
    assert len(agent2.calls) == 3
    # Retry 0: 2.0 + 2.0*0.25*0.5 = 2.25; Retry 1: min(5.0, 4.0 + 4.0*0.25*0.5) = 4.5
    assert sleeper.delays == [2.25, 4.5]
    assert final_state["execution_metadata"]["agent_retries"]["agent2"] == {
        "attempts": 3,
        "retries": 2,
        "retry_reasons": ["provider_unavailable:backoff", "provider_unavailable:backoff"],
        "backoff_durations_seconds": [2.25, 4.5],
        "retry_stop_reason": "max_retries_exhausted",
    }


@pytest.mark.asyncio
async def test_sleep_bounded_by_deadline_never_sleeps_past_remaining_budget():
    """Verify real asyncio.timeout bounds an overrunning sleep against remaining budget."""
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=0.12,
        agent1_timeout_seconds=5.0,
        agent1_max_retries=2,
        retry_initial_backoff_seconds=0.02,
        min_node_budget_seconds=0.01,
    )

    async def _overrunning_sleep(_delay: float) -> None:
        # Simulates a stalled/overrunning sleep that would exceed the 0.12s workflow budget.
        await asyncio.sleep(5.0)

    agent1 = _ScriptedSyncAgent([TavilyUnavailableError("503"), _agent1_output()])
    graph = build_orchestration_graph(
        agent1_runner=agent1,
        agent2_agent=_ScriptedSyncAgent([_agent2_output()]),
        agent3_agent=_ScriptedAsyncAgent3([_agent3_report()]),
        policy=policy,
        sleep=_overrunning_sleep,
    )
    final_state = await asyncio.wait_for(
        graph.ainvoke(create_initial_state(_submission("sleep-overrun"), policy=policy)),
        timeout=2.0,
    )
    response = final_state["response"]

    assert len(agent1.calls) == 1
    assert response.agent1.status == AgentStatus.FAILED
    assert response.agent1.errors[0].code == "timeout"
    assert final_state["execution_metadata"]["budget_exhausted_at"] == "agent1"
    assert (
        final_state["execution_metadata"]["agent_retries"]["agent1"]["retry_stop_reason"]
        == "deadline_exhausted_during_backoff"
    )
