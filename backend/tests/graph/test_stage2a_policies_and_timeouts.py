"""Stage 2A tests for execution policies, error classification, deadlines, and timeouts."""

from __future__ import annotations

import asyncio
import time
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
from app.agents.web_search.idea_analyzer import IdeaValidationError, InvalidModelOutputError
from app.agents.web_search.query_planner import (
    InvalidQueryPlanOutputError,
    QueryPlanValidationError,
)
from app.graph.builder import LangGraphAgentOrchestrator, build_orchestration_graph
from app.graph.policies import (
    DEFAULT_EXECUTION_POLICY,
    ErrorCategory,
    GraphExecutionPolicy,
    classify_exception,
    effective_node_timeout,
)
from app.graph.state import create_initial_state
from app.providers.gemini import (
    GeminiConfigError,
    GeminiInvalidResponseError,
    GeminiRateLimitError,
    GeminiTimeoutError,
    GeminiUnavailableError,
)
from app.providers.groq import (
    GroqAuthError,
    GroqConfigError,
    GroqInvalidResponseError,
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


def _submission(run_id: str = "stage2a-test-001") -> StartupSubmission:
    return StartupSubmission(
        run_id=run_id,
        idea="A mobile app that forecasts inventory for independent retail shops.",
        target_geography="India",
        target_customer="Independent shop owners",
    )


class _SideEffectClock:
    """Deterministic monotonic clock driven by agent execution, not call-count guesses."""

    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _SyncAgent1:
    def __init__(
        self,
        *,
        output: Agent1RunResponse | None = None,
        error: BaseException | None = None,
        delay_seconds: float = 0.0,
        on_run: Callable[[], None] | None = None,
    ) -> None:
        self.output = output or _agent1_output()
        self.error = error
        self.delay_seconds = delay_seconds
        self.on_run = on_run
        self.calls: list[Any] = []

    def run(self, request: Any) -> Agent1RunResponse:
        self.calls.append(request)
        if self.on_run is not None:
            self.on_run()
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)
        if self.error is not None:
            raise self.error
        return self.output


class _SyncAgent2:
    def __init__(
        self,
        *,
        output: MarketAnalysisResponse | None = None,
        error: BaseException | None = None,
        delay_seconds: float = 0.0,
        on_run: Callable[[], None] | None = None,
    ) -> None:
        self.output = output or _agent2_output()
        self.error = error
        self.delay_seconds = delay_seconds
        self.on_run = on_run
        self.calls: list[Any] = []

    def run(self, request: Any) -> MarketAnalysisResponse:
        self.calls.append(request)
        if self.on_run is not None:
            self.on_run()
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)
        if self.error is not None:
            raise self.error
        return self.output


class _AsyncAgent3:
    def __init__(
        self,
        *,
        report: CompetitorReport | None = None,
        error: BaseException | None = None,
        delay_seconds: float = 0.0,
        on_enter: asyncio.Event | None = None,
    ) -> None:
        self.report = report or CompetitorReport(
            idea="",
            competitors=[],
            search_queries_used=["competitor query"],
            evidence_status="degraded",
        )
        self.error = error
        self.delay_seconds = delay_seconds
        self.on_enter = on_enter
        self.calls: list[tuple[str, Any]] = []

    async def run(self, idea: str, *, context: Any = None) -> CompetitorReport:
        self.calls.append((idea, context))
        if self.on_enter is not None:
            self.on_enter.set()
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        if self.error is not None:
            raise self.error
        return self.report.model_copy(update={"idea": idea})


def test_execution_policy_defaults_immutability_and_stage2a_constraints():
    assert DEFAULT_EXECUTION_POLICY.agent1_max_retries == 0
    assert DEFAULT_EXECUTION_POLICY.agent2_max_retries == 0
    assert DEFAULT_EXECUTION_POLICY.agent3_max_retries == 0
    assert DEFAULT_EXECUTION_POLICY.retries_enabled is False
    assert DEFAULT_EXECUTION_POLICY.agent2_failure_policy == "skip_agent3"

    # Stage 2B bounds per-agent retries to [0, 2].
    bounded = GraphExecutionPolicy(agent1_max_retries=2, agent2_max_retries=1, agent3_max_retries=2)
    assert bounded.retries_enabled is True

    with pytest.raises(ValidationError):
        GraphExecutionPolicy(agent1_max_retries=3)

    with pytest.raises(ValidationError):
        GraphExecutionPolicy(agent2_max_retries=-1)

    with pytest.raises(ValidationError):
        GraphExecutionPolicy(agent2_failure_policy="continue_degraded")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        GraphExecutionPolicy(workflow_timeout_seconds=1.0, min_node_budget_seconds=2.0)

    with pytest.raises(ValidationError):
        DEFAULT_EXECUTION_POLICY.workflow_timeout_seconds = 10.0  # type: ignore[misc]


def test_classify_exception_separates_rate_limit_unavailable_timeout_and_permanent():
    timeout_cases: list[BaseException] = [
        TimeoutError("timed out"),
        httpx.ReadTimeout("read timed out"),
        GeminiTimeoutError("gemini timeout"),
        GroqTimeoutError("groq timeout"),
        TavilyTimeoutError("tavily timeout"),
        ProviderFailure(
            ProviderError(
                provider="gemini",
                stage="idea_understanding",
                code="timeout",
                message="timed out",
                retryable=True,
            )
        ),
        LLMAllProvidersFailedError(
            "all failed",
            attempts=[
                {"provider": "gemini", "error_type": "timeout"},
                {"provider": "groq", "error_type": "timeout"},
            ],
            http_status=504,
        ),
        Agent1SearchFailedError(
            "all timed out",
            errors=[
                SearchQueryError(
                    query="q",
                    category=ResearchCategory.MARKET_RESEARCH,
                    error_type="timeout",
                    message="timed out",
                )
            ],
            http_status=504,
        ),
    ]
    for exc in timeout_cases:
        res = classify_exception(exc)
        assert res.category == ErrorCategory.TIMEOUT
        assert res.safe_code == "timeout"
        assert res.retryable is True
        assert res.retry_hint == "backoff"

    rate_limit_cases: list[BaseException] = [
        GeminiRateLimitError("429"),
        GroqRateLimitError("429"),
        TavilyRateLimitError("429"),
        ProviderFailure(
            ProviderError(
                provider="tavily",
                stage="search",
                code="rate_limited",
                message="rate limit",
                retryable=True,
            )
        ),
    ]
    for exc in rate_limit_cases:
        res = classify_exception(exc)
        assert res.category == ErrorCategory.RATE_LIMIT
        assert res.safe_code == "agent_execution_failed"
        assert res.retryable is True
        assert res.retry_hint == "rate_limit_backoff"

    unavailable_cases: list[BaseException] = [
        GeminiUnavailableError("503"),
        GroqUnavailableError("503"),
        TavilyUnavailableError("503"),
        ConnectionResetError("connection reset"),
        httpx.ConnectError("connect failed"),
        ProviderFailure(
            ProviderError(
                provider="tavily",
                stage="search",
                code="provider_unavailable",
                message="503",
                retryable=True,
            )
        ),
    ]
    for exc in unavailable_cases:
        res = classify_exception(exc)
        assert res.category == ErrorCategory.PROVIDER_UNAVAILABLE
        assert res.safe_code == "agent_execution_failed"
        assert res.retryable is True
        assert res.retry_hint == "backoff"

    config_auth_cases: list[BaseException] = [
        GeminiConfigError("missing key"),
        GroqConfigError("missing key"),
        GroqAuthError("401"),
        TavilyConfigError("missing key"),
        TavilyAuthError("403"),
        ProviderFailure(
            ProviderError(
                provider="tavily",
                stage="search",
                code="authentication_failed",
                message="bad key",
                retryable=False,
            )
        ),
        LLMAllProvidersFailedError(
            "all config failed",
            attempts=[
                {"provider": "gemini", "error_type": "config_error"},
                {"provider": "groq", "error_type": "auth_error"},
            ],
            http_status=503,
        ),
    ]
    for exc in config_auth_cases:
        res = classify_exception(exc)
        assert res.category == ErrorCategory.CONFIG_OR_AUTH
        assert res.safe_code == "agent_execution_failed"
        assert res.retryable is False
        assert res.retry_hint == "none"

    validation_cases: list[BaseException] = [
        IdeaValidationError("bad schema"),
        InvalidModelOutputError("not json"),
        QueryPlanValidationError("bad plan"),
        InvalidQueryPlanOutputError("not json"),
        LLMInvalidOutputError("bad json"),
        LLMOutputValidationError("bad schema"),
        GeminiInvalidResponseError("empty"),
        GroqInvalidResponseError("empty"),
        TavilyInvalidResponseError("bad payload"),
        TypeError("wrong type"),
        ValueError("bad value"),
        LLMAllProvidersFailedError(
            "invalid output",
            attempts=[
                {"provider": "gemini", "error_type": "invalid_output"},
                {"provider": "groq", "error_type": "validation_error"},
            ],
            http_status=502,
        ),
    ]
    for exc in validation_cases:
        res = classify_exception(exc)
        assert res.category == ErrorCategory.VALIDATION_OR_SCHEMA
        assert res.safe_code == "agent_execution_failed"
        assert res.retryable is False
        assert res.retry_hint == "none"


def test_unknown_and_generic_oserror_exceptions_are_not_retryable():
    for exc in (
        RuntimeError("unexpected"),
        KeyError("missing"),
        OSError("generic os failure"),
        FileNotFoundError("no such file"),
        PermissionError("denied"),
    ):
        res = classify_exception(exc)
        assert res.category == ErrorCategory.UNKNOWN
        assert res.safe_code == "agent_execution_failed"
        assert res.retryable is False
        assert res.retry_hint == "none"

    cancelled = classify_exception(asyncio.CancelledError())
    assert cancelled.category == ErrorCategory.CANCELLED
    assert cancelled.safe_code == "cancelled"
    assert cancelled.retryable is False
    assert cancelled.retry_hint == "none"


@pytest.mark.asyncio
async def test_provider_timeout_exceptions_map_to_timeout_code_with_zero_retries():
    agent1 = _SyncAgent1(error=GeminiTimeoutError("secret=should-not-leak"))
    agent2 = _SyncAgent2()
    agent3 = _AsyncAgent3()
    graph = build_orchestration_graph(
        agent1_runner=agent1,
        agent2_agent=agent2,
        agent3_agent=agent3,
    )
    final_state = await graph.ainvoke(create_initial_state(_submission()))
    response = final_state["response"]

    assert response.agent1.status == AgentStatus.FAILED
    assert response.agent1.errors[0].code == "timeout"
    assert "should-not-leak" not in response.agent1.errors[0].message
    assert response.agent2.status == AgentStatus.SKIPPED
    assert response.agent3.status == AgentStatus.SKIPPED
    assert response.overall_status == OrchestrationStatus.FAILED
    assert len(agent1.calls) == 1
    assert final_state["agent1_attempts"] == 1
    assert final_state["execution_metadata"]["retries_enabled"] is False
    assert "retry_counts" not in final_state["execution_metadata"]


@pytest.mark.asyncio
async def test_cancellation_propagates_from_agent3_deterministically():
    entered = asyncio.Event()
    agent3 = _AsyncAgent3(delay_seconds=5.0, on_enter=entered)
    orch = LangGraphAgentOrchestrator(
        agent1_runner=_SyncAgent1(),
        agent2_agent=_SyncAgent2(),
        agent3_agent=agent3,
    )
    task = asyncio.create_task(orch.run(_submission()))
    await asyncio.wait_for(entered.wait(), timeout=2.0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(agent3.calls) == 1


@pytest.mark.asyncio
async def test_agent1_timeout_skips_downstream_agents():
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=5.0,
        agent1_timeout_seconds=0.03,
        agent2_timeout_seconds=1.0,
        agent3_timeout_seconds=1.0,
        min_node_budget_seconds=0.01,
    )
    agent1 = _SyncAgent1(delay_seconds=0.12)
    agent2 = _SyncAgent2()
    agent3 = _AsyncAgent3()
    graph = build_orchestration_graph(
        agent1_runner=agent1,
        agent2_agent=agent2,
        agent3_agent=agent3,
        policy=policy,
    )
    final_state = await graph.ainvoke(create_initial_state(_submission(), policy=policy))
    response = final_state["response"]

    assert response.agent1.status == AgentStatus.FAILED
    assert response.agent1.errors[0].code == "timeout"
    assert response.agent2.status == AgentStatus.SKIPPED
    assert response.agent3.status == AgentStatus.SKIPPED
    assert response.overall_status == OrchestrationStatus.FAILED
    assert len(agent1.calls) == 1
    assert final_state["agent1_attempts"] == 1
    assert final_state["agent2_attempts"] == 0
    assert final_state["agent3_attempts"] == 0
    assert final_state["agent3_context_mode"] == "skipped"
    assert not agent2.calls
    assert not agent3.calls
    await asyncio.sleep(0.15)
    assert len(agent1.calls) == 1


@pytest.mark.asyncio
async def test_agent2_timeout_preserves_agent1_output_and_skips_agent3():
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=5.0,
        agent1_timeout_seconds=1.0,
        agent2_timeout_seconds=0.03,
        agent3_timeout_seconds=1.0,
        min_node_budget_seconds=0.01,
    )
    a1_out = _agent1_output()
    agent2 = _SyncAgent2(delay_seconds=0.12)
    agent3 = _AsyncAgent3()
    graph = build_orchestration_graph(
        agent1_runner=_SyncAgent1(output=a1_out),
        agent2_agent=agent2,
        agent3_agent=agent3,
        policy=policy,
    )
    final_state = await graph.ainvoke(create_initial_state(_submission(), policy=policy))
    response = final_state["response"]

    assert response.agent1.status == AgentStatus.SUCCEEDED
    assert response.agent1.output is a1_out
    assert response.agent2.status == AgentStatus.FAILED
    assert response.agent2.output is None
    assert response.agent2.errors[0].code == "timeout"
    assert response.agent3.status == AgentStatus.SKIPPED
    assert response.overall_status == OrchestrationStatus.PARTIAL
    assert len(agent2.calls) == 1
    assert final_state["agent2_attempts"] == 1
    assert final_state["agent3_attempts"] == 0
    assert final_state["agent3_context_mode"] == "skipped"
    assert not agent3.calls
    await asyncio.sleep(0.15)
    assert len(agent2.calls) == 1


@pytest.mark.asyncio
async def test_agent3_timeout_preserves_agent1_and_agent2_outputs():
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=5.0,
        agent1_timeout_seconds=1.0,
        agent2_timeout_seconds=1.0,
        agent3_timeout_seconds=0.03,
        min_node_budget_seconds=0.01,
    )
    a1_out = _agent1_output()
    a2_out = _agent2_output()
    graph = build_orchestration_graph(
        agent1_runner=_SyncAgent1(output=a1_out),
        agent2_agent=_SyncAgent2(output=a2_out),
        agent3_agent=_AsyncAgent3(delay_seconds=0.5),
        policy=policy,
    )
    final_state = await graph.ainvoke(create_initial_state(_submission(), policy=policy))
    response = final_state["response"]

    assert response.agent1.status == AgentStatus.SUCCEEDED
    assert response.agent1.output is a1_out
    assert response.agent2.status == AgentStatus.SUCCEEDED
    assert response.agent2.output is a2_out
    assert response.agent3.status == AgentStatus.FAILED
    assert response.agent3.output is None
    assert response.agent3.errors[0].code == "timeout"
    assert response.overall_status == OrchestrationStatus.PARTIAL
    assert final_state["agent3_attempts"] == 1
    assert final_state["agent3_context_mode"] == "full"


@pytest.mark.asyncio
async def test_orchestrator_run_handles_workflow_deadline_exhausted_before_agent2():
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=10.0,
        agent1_timeout_seconds=10.0,
        agent2_timeout_seconds=10.0,
        agent3_timeout_seconds=10.0,
        min_node_budget_seconds=2.0,
    )
    clock = _SideEffectClock(100.0)
    a1_out = _agent1_output()
    agent2 = _SyncAgent2()
    agent3 = _AsyncAgent3()
    orch = LangGraphAgentOrchestrator(
        agent1_runner=_SyncAgent1(output=a1_out, on_run=lambda: clock.advance(9.0)),
        agent2_agent=agent2,
        agent3_agent=agent3,
        policy=policy,
        clock=clock,
    )

    response = await orch.run(_submission())

    assert response.agent1.status == AgentStatus.SUCCEEDED
    assert response.agent1.output is a1_out
    assert response.agent2.status == AgentStatus.FAILED
    assert response.agent2.errors[0].code == "timeout"
    assert response.agent3.status == AgentStatus.SKIPPED
    assert response.overall_status == OrchestrationStatus.PARTIAL
    assert not agent2.calls
    assert not agent3.calls


@pytest.mark.asyncio
async def test_orchestrator_run_handles_workflow_deadline_exhausted_before_agent3():
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=10.0,
        agent1_timeout_seconds=10.0,
        agent2_timeout_seconds=10.0,
        agent3_timeout_seconds=10.0,
        min_node_budget_seconds=2.0,
    )
    clock = _SideEffectClock(100.0)
    a1_out = _agent1_output()
    a2_out = _agent2_output()
    agent3 = _AsyncAgent3()
    orch = LangGraphAgentOrchestrator(
        agent1_runner=_SyncAgent1(output=a1_out, on_run=lambda: clock.advance(4.0)),
        agent2_agent=_SyncAgent2(output=a2_out, on_run=lambda: clock.advance(5.0)),
        agent3_agent=agent3,
        policy=policy,
        clock=clock,
    )

    initial = create_initial_state(_submission(), policy=policy, now=clock())
    final_state = await orch.graph.ainvoke(initial)
    response = final_state["response"]

    assert response.agent1.status == AgentStatus.SUCCEEDED
    assert response.agent1.output is a1_out
    assert response.agent2.status == AgentStatus.SUCCEEDED
    assert response.agent2.output is a2_out
    assert response.agent3.status == AgentStatus.FAILED
    assert response.agent3.errors[0].code == "timeout"
    assert response.overall_status == OrchestrationStatus.PARTIAL
    assert final_state["agent1_attempts"] == 1
    assert final_state["agent2_attempts"] == 1
    assert final_state["agent3_attempts"] == 0
    assert final_state["agent3_context_mode"] == "budget_exhausted"
    assert final_state["execution_metadata"]["budget_exhausted_at"] == "agent3"
    assert not agent3.calls

    # Also confirm through LangGraphAgentOrchestrator.run() facade directly.
    clock_2 = _SideEffectClock(200.0)
    agent3_2 = _AsyncAgent3()
    orch_2 = LangGraphAgentOrchestrator(
        agent1_runner=_SyncAgent1(output=a1_out, on_run=lambda: clock_2.advance(4.0)),
        agent2_agent=_SyncAgent2(output=a2_out, on_run=lambda: clock_2.advance(5.0)),
        agent3_agent=agent3_2,
        policy=policy,
        clock=clock_2,
    )
    res_2 = await orch_2.run(_submission())
    assert res_2.agent3.status == AgentStatus.FAILED
    assert res_2.agent3.errors[0].code == "timeout"
    assert res_2.overall_status == OrchestrationStatus.PARTIAL
    assert not agent3_2.calls


@pytest.mark.asyncio
async def test_returned_agent2_failed_status_preserves_outputs_without_retry():
    a1_out = _agent1_output()
    failed_a2 = _agent2_output(MarketAnalysisStatus.FAILED)
    agent2 = _SyncAgent2(output=failed_a2)
    agent3 = _AsyncAgent3()
    graph = build_orchestration_graph(
        agent1_runner=_SyncAgent1(output=a1_out),
        agent2_agent=agent2,
        agent3_agent=agent3,
    )
    final_state = await graph.ainvoke(create_initial_state(_submission()))
    response = final_state["response"]

    assert response.agent1.status == AgentStatus.SUCCEEDED
    assert response.agent1.output is a1_out
    assert response.agent2.status == AgentStatus.FAILED
    assert response.agent2.output is failed_a2
    assert response.agent3.status == AgentStatus.SKIPPED
    assert response.overall_status == OrchestrationStatus.PARTIAL
    assert len(agent2.calls) == 1
    assert final_state["agent2_attempts"] == 1
    assert final_state["agent3_context_mode"] == "skipped"
    assert not agent3.calls


def test_effective_node_timeout_bounds_by_remaining_budget():
    assert effective_node_timeout(120.0, 150.0, min_budget_seconds=5.0, now=100.0) == 50.0
    assert effective_node_timeout(30.0, 150.0, min_budget_seconds=5.0, now=100.0) == 30.0
    assert effective_node_timeout(30.0, 104.0, min_budget_seconds=5.0, now=100.0) is None
    assert effective_node_timeout(30.0, 99.0, min_budget_seconds=0.0, now=100.0) is None
