"""Stage 2 finalization tests: DEMO/LIVE policies, backoff bounds, sleep cap, real Agent1Runner."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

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
from app.agents.web_search.agent1_runner import Agent1Runner
from app.agents.web_search.evidence_packager import EvidencePackager
from app.agents.web_search.idea_analyzer import IdeaAnalyzer
from app.agents.web_search.query_planner import QueryPlanner
from app.agents.web_search.search_executor import SearchExecutor
from app.config.settings import ApplicationConfig
from app.graph.builder import LangGraphAgentOrchestrator
from app.graph.nodes import _sleep_bounded_by_deadline
from app.graph.policies import (
    BOUNDED_RETRY_EXECUTION_POLICY,
    DEFAULT_EXECUTION_POLICY,
    DEMO_EXECUTION_POLICY,
    LIVE_EXECUTION_POLICY,
    GraphExecutionPolicy,
    policy_for_config,
    validate_policy_for_config,
)
from app.graph.state import create_initial_state
from app.providers.llm_router import LLMFallbackService
from app.providers.tavily import (
    TavilyProvider,
    TavilySearchItem,
    TavilyUnavailableError,
)
from app.schemas.agent1 import Agent1OverallStatus, Agent1RunResponse
from app.schemas.idea import IdeaBrief
from app.schemas.research import ResearchQueryPlan


def _demo_config() -> ApplicationConfig:
    return ApplicationConfig(mode="demo")


def _live_config(*, tavily_max_retries: int = 1) -> ApplicationConfig:
    return ApplicationConfig(
        mode="live",
        gemini_api_key="test-gemini-key",
        tavily_api_key="test-tavily-key",
        gemini_model="gemini-2.5-flash",
        tavily_max_retries=tavily_max_retries,
    )


# ---------------------------------------------------------------------------
# 1. Explicit DEMO / LIVE policies and policy_for_config()
# ---------------------------------------------------------------------------


def test_explicit_demo_live_and_bounded_retry_policies():
    assert DEMO_EXECUTION_POLICY.agent1_max_retries == 0
    assert DEMO_EXECUTION_POLICY.agent2_max_retries == 0
    assert DEMO_EXECUTION_POLICY.agent3_max_retries == 0
    assert DEMO_EXECUTION_POLICY.retries_enabled is False
    assert DEMO_EXECUTION_POLICY.workflow_timeout_seconds == 300.0
    assert DEMO_EXECUTION_POLICY.agent1_timeout_seconds == 120.0
    assert DEMO_EXECUTION_POLICY.agent2_timeout_seconds == 120.0
    assert DEMO_EXECUTION_POLICY.agent3_timeout_seconds == 90.0
    assert DEMO_EXECUTION_POLICY.min_node_budget_seconds == 5.0
    assert DEMO_EXECUTION_POLICY.agent2_failure_policy == "skip_agent3"

    assert LIVE_EXECUTION_POLICY.agent1_max_retries == 1
    assert LIVE_EXECUTION_POLICY.agent2_max_retries == 0
    assert LIVE_EXECUTION_POLICY.agent3_max_retries == 0
    assert LIVE_EXECUTION_POLICY.retries_enabled is True
    assert LIVE_EXECUTION_POLICY.workflow_timeout_seconds == 300.0
    assert LIVE_EXECUTION_POLICY.agent1_timeout_seconds == 120.0
    assert LIVE_EXECUTION_POLICY.agent2_timeout_seconds == 120.0
    assert LIVE_EXECUTION_POLICY.agent3_timeout_seconds == 90.0
    assert LIVE_EXECUTION_POLICY.min_node_budget_seconds == 5.0
    assert LIVE_EXECUTION_POLICY.agent2_failure_policy == "skip_agent3"

    assert BOUNDED_RETRY_EXECUTION_POLICY == LIVE_EXECUTION_POLICY


def test_policy_for_config_selects_safe_policies_and_rejects_unsafe_live_agent3_retries():
    demo_cfg = _demo_config()
    live_cfg = _live_config(tavily_max_retries=1)
    live_no_tavily_retry_cfg = _live_config(tavily_max_retries=0)

    # DEMO always selects zero retries, even if enable_live_retries=True.
    assert policy_for_config(demo_cfg) == DEMO_EXECUTION_POLICY
    assert policy_for_config(demo_cfg, enable_live_retries=True) == DEMO_EXECUTION_POLICY

    # LIVE selects zero retries by default and 1/0/0 when explicitly enabled.
    assert policy_for_config(live_cfg) == DEFAULT_EXECUTION_POLICY
    assert policy_for_config(live_cfg).retries_enabled is False
    assert policy_for_config(live_cfg, enable_live_retries=True) == LIVE_EXECUTION_POLICY

    # Reject unsafe LIVE override where agent3_max_retries > 0 alongside tavily_max_retries > 0.
    unsafe_a3_policy = GraphExecutionPolicy(agent1_max_retries=1, agent3_max_retries=1)
    with pytest.raises(ValueError, match="agent3_max_retries"):
        policy_for_config(live_cfg, policy_override=unsafe_a3_policy)
    with pytest.raises(ValueError, match="agent3_max_retries"):
        validate_policy_for_config(unsafe_a3_policy, live_cfg)

    # Allowed when async Tavily provider retries are explicitly disabled (tavily_max_retries=0).
    assert (
        policy_for_config(live_no_tavily_retry_cfg, policy_override=unsafe_a3_policy)
        == unsafe_a3_policy
    )

    # Invalid mode or invalid tavily_max_retries rejected.
    bad_mode_cfg = type("BadMode", (), {"mode": "staging", "tavily_max_retries": 0})()
    with pytest.raises(ValueError, match="Unsupported application mode"):
        policy_for_config(bad_mode_cfg)

    bad_bool_cfg = type("BadBool", (), {"mode": "live", "tavily_max_retries": True})()
    with pytest.raises(ValueError, match="tavily_max_retries"):
        validate_policy_for_config(LIVE_EXECUTION_POLICY, bad_bool_cfg)


# ---------------------------------------------------------------------------
# 2. Backoff validation in GraphExecutionPolicy
# ---------------------------------------------------------------------------


def test_backoff_bounds_validation_rejects_inverted_initial_and_max():
    with pytest.raises(ValidationError, match="retry_initial_backoff_seconds"):
        GraphExecutionPolicy(
            retry_initial_backoff_seconds=8.0,
            retry_max_backoff_seconds=4.0,
        )

    with pytest.raises(ValidationError, match="rate_limit_initial_backoff_seconds"):
        GraphExecutionPolicy(
            rate_limit_initial_backoff_seconds=15.0,
            rate_limit_max_backoff_seconds=10.0,
        )

    # Equal initial and max bounds remain valid.
    equal_policy = GraphExecutionPolicy(
        retry_initial_backoff_seconds=3.0,
        retry_max_backoff_seconds=3.0,
        rate_limit_initial_backoff_seconds=5.0,
        rate_limit_max_backoff_seconds=5.0,
    )
    assert equal_policy.retry_initial_backoff_seconds == 3.0
    assert equal_policy.rate_limit_initial_backoff_seconds == 5.0


# ---------------------------------------------------------------------------
# 3. Deadline-aware sleep bounded by (remaining_budget - min_node_budget_seconds)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sleep_bounded_by_deadline_stops_before_sleeping_when_min_budget_cannot_be_kept():
    sleep_calls: list[float] = []

    async def _spy_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    # Remaining = 10s, min_budget = 6s -> max_sleep_budget = 4s; backoff = 5s > 4s -> refuse.
    slept = await _sleep_bounded_by_deadline(
        5.0,
        deadline=110.0,
        min_budget_seconds=6.0,
        clock=lambda: 100.0,
        sleep=_spy_sleep,
    )
    assert slept is False
    assert sleep_calls == []


@pytest.mark.asyncio
async def test_sleep_bounded_by_deadline_caps_overrunning_sleep_at_remaining_minus_min_budget():
    async def _stalled_sleep(_delay: float) -> None:
        await asyncio.sleep(5.0)

    # Remaining = 0.45s, min_budget = 0.35s -> max_sleep_budget = 0.10s.
    # Sleep must abort near 0.10s rather than waiting the full 0.45s workflow deadline.
    now = time.monotonic()
    deadline = now + 0.45
    started = time.monotonic()
    slept = await _sleep_bounded_by_deadline(
        0.02,
        deadline=deadline,
        min_budget_seconds=0.35,
        clock=time.monotonic,
        sleep=_stalled_sleep,
    )
    elapsed = time.monotonic() - started

    assert slept is False
    assert elapsed < 0.30


@pytest.mark.asyncio
async def test_sleep_bounded_by_deadline_propagates_cancellation():
    entered = asyncio.Event()

    async def _blocking_sleep(_delay: float) -> None:
        entered.set()
        await asyncio.Future()

    task = asyncio.create_task(
        _sleep_bounded_by_deadline(
            1.0,
            deadline=200.0,
            min_budget_seconds=5.0,
            clock=lambda: 100.0,
            sleep=_blocking_sleep,
        )
    )
    await asyncio.wait_for(entered.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


# ---------------------------------------------------------------------------
# 4. Offline real-Agent1Runner recovery integration test
# ---------------------------------------------------------------------------


_VALID_IDEA_BRIEF_JSON = json.dumps(
    {
        "problem": (
            "Independent retail shops suffer frequent stockouts and excess inventory "
            "because demand forecasting is done manually."
        ),
        "solution": (
            "A mobile inventory forecasting app that predicts reorder quantities from "
            "daily point-of-sale history."
        ),
        "target_customers": ["Independent retail shop owners", "Small grocery stores"],
        "industry": "Retail Technology SaaS",
        "business_model": "Monthly SaaS subscription",
        "target_geography": "India",
        "missing_information": ["Willingness to pay per store"],
        "assumptions": ["Shop owners record daily sales digitally"],
    }
)

_VALID_QUERY_PLAN_JSON = json.dumps(
    {
        "target_geography": "India",
        "industry": "Retail Technology SaaS",
        "queries": [
            {
                "category": "market_research",
                "query": "India retail inventory management software market size",
                "rationale": "Estimate India retail SaaS demand.",
                "priority": "high",
            },
            {
                "category": "market_research",
                "query": "India small retail digitization POS software adoption growth",
                "rationale": "Assess digital software adoption among independent retailers.",
                "priority": "high",
            },
            {
                "category": "competitor_research",
                "query": "inventory forecasting software competitors small retailers India",
                "rationale": "Identify direct competitors in India.",
                "priority": "high",
            },
            {
                "category": "competitor_research",
                "query": "kirana store billing inventory management apps India comparison",
                "rationale": "Compare incumbent local retail management apps.",
                "priority": "medium",
            },
            {
                "category": "customer_pain_points",
                "query": "independent retail shop owners stockout inventory challenges India",
                "rationale": "Validate operational pain points.",
                "priority": "high",
            },
            {
                "category": "customer_pain_points",
                "query": "small grocery store working capital dead stock losses India",
                "rationale": "Understand financial impact of excess inventory.",
                "priority": "medium",
            },
            {
                "category": "pricing_and_business_models",
                "query": "retail inventory SaaS monthly subscription pricing India",
                "rationale": "Benchmark pricing models.",
                "priority": "high",
            },
            {
                "category": "pricing_and_business_models",
                "query": "SMB retail POS software freemium subscription pricing INR",
                "rationale": "Compare local SMB SaaS monetization models.",
                "priority": "medium",
            },
            {
                "category": "industry_trends",
                "query": "AI demand forecasting adoption small retail shops India",
                "rationale": "Track adoption trends.",
                "priority": "medium",
            },
            {
                "category": "industry_trends",
                "query": "cloud ERP retail supply chain analytics trends India",
                "rationale": "Track broader retail analytics momentum.",
                "priority": "low",
            },
        ],
        "research_gaps": ["Actual churn rates among small retailers"],
        "assumptions_to_validate": ["POS export availability"],
    }
)


class _FakeGeminiProvider:
    provider_name = "gemini"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def get_model(self) -> str:
        return "fake-gemini-offline"

    def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        response_schema: type | None = None,
        temperature: float = 0.2,
    ) -> str:
        name = response_schema.__name__ if response_schema is not None else "unknown"
        self.calls.append(name)
        if response_schema is IdeaBrief:
            return _VALID_IDEA_BRIEF_JSON
        if response_schema is ResearchQueryPlan:
            return _VALID_QUERY_PLAN_JSON
        raise AssertionError(f"Unexpected schema requested: {name}")


class _UnusedGroqProvider:
    provider_name = "groq"

    def get_model(self) -> str:
        return "fake-groq-unused"

    def generate_json(self, **_kwargs: Any) -> str:
        raise AssertionError("Groq fallback should not be called when fake Gemini succeeds.")


class _FlakySyncTavilyProvider(TavilyProvider):
    """Fails every query during the first Agent 1 run, then succeeds on the retry run."""

    def __init__(self, *, queries_per_run: int) -> None:
        super().__init__(api_key="fake-offline-tavily-key", timeout_seconds=5.0)
        self._queries_per_run = queries_per_run
        self.search_calls: list[str] = []

    def search(
        self,
        query: str,
        *,
        max_results: int | None = None,
        search_depth: str | None = None,
    ) -> list[TavilySearchItem]:
        idx = len(self.search_calls)
        self.search_calls.append(query)
        # First Agent1Runner.run() sees every planned query fail -> Agent1SearchFailedError.
        if idx < self._queries_per_run:
            raise TavilyUnavailableError("Simulated transient 503 outage")
        return [
            TavilySearchItem(
                title=f"Retail research report for {query[:30]}",
                url=f"https://research.example/report-{idx}",
                content=(
                    "Independent retail shops in India are adopting cloud inventory "
                    "forecasting tools to cut stockouts and reduce working capital waste."
                ),
                relevance_score=0.88,
                domain="research.example",
            )
        ]


class _FakeClock:
    def __init__(self, initial: float = 1000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.mark.asyncio
async def test_real_agent1_runner_recovers_from_agent1_search_failed_error_under_live_policy():
    policy = policy_for_config(_live_config(tavily_max_retries=1), enable_live_retries=True)
    assert policy == LIVE_EXECUTION_POLICY
    assert policy.agent1_max_retries == 1
    assert policy.agent2_max_retries == 0
    assert policy.agent3_max_retries == 0

    fake_gemini = _FakeGeminiProvider()
    llm_service = LLMFallbackService(
        primary_provider=fake_gemini,
        fallback_provider=_UnusedGroqProvider(),
        enable_fallback=True,
    )
    fake_tavily = _FlakySyncTavilyProvider(queries_per_run=10)

    real_agent1_runner = Agent1Runner(
        idea_analyzer=IdeaAnalyzer(llm_service=llm_service),
        query_planner=QueryPlanner(llm_service=llm_service),
        search_executor=SearchExecutor(provider=fake_tavily),
        evidence_packager=EvidencePackager(),
    )

    a2_calls: list[Any] = []
    a2_output = MarketAnalysisResponse.model_construct(
        status=MarketAnalysisStatus.COMPLETED,
        market_overview=MarketOverview(
            industry="Retail Technology SaaS",
            sub_industry="Inventory Forecasting",
            business_model="Monthly SaaS subscription",
            target_geography=["India"],
            target_customer_segments=["Independent retail shop owners"],
        ),
        evidence=[],
    )

    class _RecordingAgent2:
        def run(self, request: Any) -> MarketAnalysisResponse:
            a2_calls.append(request)
            return a2_output

    a3_calls: list[tuple[str, Any]] = []

    class _RecordingAgent3:
        async def run(self, idea: str, *, context: Any = None) -> CompetitorReport:
            a3_calls.append((idea, context))
            return CompetitorReport(
                idea=idea,
                competitors=[],
                search_queries_used=["retail inventory competitors India"],
                evidence_status="degraded",
            )

    clock = _FakeClock(1000.0)
    sleep_delays: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)
        clock.advance(delay)

    orchestrator = LangGraphAgentOrchestrator(
        agent1_runner=real_agent1_runner,
        agent2_agent=_RecordingAgent2(),  # type: ignore[arg-type]
        agent3_agent=_RecordingAgent3(),  # type: ignore[arg-type]
        policy=policy,
        clock=clock,
        sleep=_fake_sleep,
    )

    submission = StartupSubmission(
        run_id="real-a1-recovery-001",
        idea="A mobile app that forecasts inventory for independent retail shops.",
        target_geography="India",
        target_customer="Independent retail shop owners",
    )
    final_state = await orchestrator.graph.ainvoke(
        create_initial_state(submission, policy=policy, now=clock())
    )
    response = final_state["response"]

    # End-to-end orchestration succeeded after Agent 1 recovered on retry 1.
    assert response.overall_status == OrchestrationStatus.SUCCEEDED
    assert response.agent1.status == AgentStatus.SUCCEEDED
    assert isinstance(response.agent1.output, Agent1RunResponse)
    assert response.agent1.output.execution_metadata.overall_status == Agent1OverallStatus.SUCCESS
    assert response.agent1.output.evidence_package.unique_sources == 10
    assert response.agent2.status == AgentStatus.SUCCEEDED
    assert response.agent3.status == AgentStatus.SUCCEEDED

    # Exactly 2 Agent 1 attempts (1 retry), 1 deterministic backoff sleep, 10+10 fake Tavily calls.
    assert final_state["agent1_attempts"] == 2
    assert len(fake_tavily.search_calls) == 20
    assert fake_gemini.calls == [
        "IdeaBrief",
        "ResearchQueryPlan",
        "IdeaBrief",
        "ResearchQueryPlan",
    ]
    assert sleep_delays == [1.0]

    # Retry telemetry is exact and no unintended retries occurred in Agents 2 or 3.
    agent_retries = final_state["execution_metadata"]["agent_retries"]
    assert agent_retries["agent1"] == {
        "attempts": 2,
        "retries": 1,
        "retry_reasons": ["provider_unavailable:backoff"],
        "backoff_durations_seconds": [1.0],
        "retry_stop_reason": None,
    }
    assert agent_retries["agent2"] == {
        "attempts": 1,
        "retries": 0,
        "retry_reasons": [],
        "backoff_durations_seconds": [],
        "retry_stop_reason": None,
    }
    assert agent_retries["agent3"] == {
        "attempts": 1,
        "retries": 0,
        "retry_reasons": [],
        "backoff_durations_seconds": [],
        "retry_stop_reason": None,
    }

    # Downstream handoff preserved real Agent 1 output.
    assert len(a2_calls) == 1
    assert a2_calls[0].industry_hint == "Retail Technology SaaS"
    assert a2_calls[0].business_model_hint == "Monthly SaaS subscription"
    assert len(a3_calls) == 1
    assert a3_calls[0][1].idea_brief.industry == "Retail Technology SaaS"
    assert len(a3_calls[0][1].agent1_evidence) == 10
