"""Compiled LangGraph integration tests for Step 2B: Parallel Phase 1 Orchestration."""

from __future__ import annotations

import asyncio
import threading
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from langgraph.channels import NamedBarrierValue

from app.agents.competitor_analysis.schemas import CompetitorReport, CompetitorSearchStatus
from app.agents.market_analysis.schemas import (
    MarketAnalysisRequest,
    MarketAnalysisResponse,
    MarketAnalysisStatus,
    MarketOverview,
)
from app.agents.orchestrator.schemas import (
    AgentStatus,
    OrchestrationResponse,
    OrchestrationStatus,
    StartupSubmission,
)
from app.config.settings import ApplicationConfig
from app.graph.builder import (
    LangGraphAgentOrchestrator,
    build_parallel_phase1_graph,
)
from app.graph.context import NODE_PREPARE_CONTEXT
from app.graph.contracts import SharedInputContext
from app.graph.policies import GraphExecutionPolicy
from app.graph.routing import NODE_AGENT1, NODE_AGENT2, NODE_AGENT3, NODE_RESEARCH_JOIN
from app.graph.state import create_initial_state
from app.main import create_app, get_agent1_runner, get_market_analysis_agent
from app.providers.search.base import SearchResult, SemaphoreBoundedSearchProvider
from app.providers.search.budget import UnifiedProviderCallBudget
from app.providers.tavily import (
    BoundedSyncSearchProvider,
    TavilySearchItem,
    TavilyUnavailableError,
)
from app.schemas.agent1 import Agent1OverallStatus, Agent1RunResponse
from app.schemas.evidence import EvidencePackage
from app.schemas.idea import IdeaBrief


def _submission(
    *,
    run_id: str = "step2b-parallel-run",
    target_customer: str | None = "Independent retail shop owners",
) -> StartupSubmission:
    return StartupSubmission(
        run_id=run_id,
        idea="AI-assisted inventory forecasting app for independent retail stores in India.",
        target_geography="India",
        target_customer=target_customer,
    )


def _agent1_output(
    overall_status: Agent1OverallStatus = Agent1OverallStatus.SUCCESS,
) -> Agent1RunResponse:
    return Agent1RunResponse.model_construct(
        idea_brief=IdeaBrief(
            problem="Stockouts reduce store revenue.",
            solution="Mobile AI demand forecasting.",
            target_customers=["Independent retail shop owners"],
            industry="Retail technology",
            business_model="B2B SaaS",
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
        execution_metadata=SimpleNamespace(overall_status=overall_status),
    )


def _agent2_output(
    status_value: MarketAnalysisStatus = MarketAnalysisStatus.COMPLETED,
) -> MarketAnalysisResponse:
    return MarketAnalysisResponse.model_construct(
        status=status_value,
        market_overview=MarketOverview(
            industry="Retail technology",
            sub_industry="Inventory software",
            business_model="B2B SaaS",
            target_geography=["India"],
            target_customer_segments=["Independent retail shop owners"],
        ),
        evidence=[],
    )


def _agent3_output(
    *,
    evidence_status: str = "degraded",
    search_status: CompetitorSearchStatus = CompetitorSearchStatus.SUCCEEDED,
    queries: list[str] | None = None,
    errors: list[str] | None = None,
) -> CompetitorReport:
    return CompetitorReport(
        idea="AI-assisted inventory forecasting app for independent retail stores in India.",
        competitors=[],
        search_queries_used=["inventory tools India"] if queries is None else queries,
        evidence_status=evidence_status,  # type: ignore[arg-type]
        search_status=search_status,
        errors=errors or [],
    )


class _ScriptedSyncAgent:
    def __init__(self, outcomes: list[Any], *, on_run: Any = None) -> None:
        self._outcomes = list(outcomes)
        self._on_run = on_run
        self.calls: list[Any] = []

    def run(self, arg: Any, **_kwargs: Any) -> Any:
        self.calls.append(arg)
        if self._on_run is not None:
            self._on_run(arg)
        outcome = self._outcomes[min(len(self.calls) - 1, len(self._outcomes) - 1)]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class _ScriptedAsyncAgent3:
    def __init__(self, outcomes: list[Any], *, on_run: Any = None) -> None:
        self._outcomes = list(outcomes)
        self._on_run = on_run
        self.calls: list[dict[str, Any]] = []

    async def run(
        self,
        idea: str,
        *,
        context: Any = None,
        target_geography: str | None = None,
        target_customer: str | None = None,
    ) -> CompetitorReport:
        call = {
            "idea": idea,
            "context": context,
            "target_geography": target_geography,
            "target_customer": target_customer,
        }
        self.calls.append(call)
        if self._on_run is not None:
            res = self._on_run(call)
            if asyncio.iscoroutine(res):
                await res
        outcome = self._outcomes[min(len(self.calls) - 1, len(self._outcomes) - 1)]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


# ---------------------------------------------------------------------------
# 1, 2, 3, 10, 11. Genuine Concurrent Execution, Join Barrier & Metadata Merge
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_parallel_phase1_branches_actually_overlap_and_join_waits_for_all_three():
    """Prove all 3 branches genuinely execute concurrently in ONE superstep.

    Uses a deterministic 3-party rendezvous: each branch signals arrival and
    blocks until all 3 branches are concurrently inside their run() calls.
    A sequential graph would deadlock and time out here.
    """
    a1_entered = threading.Event()
    a2_entered = threading.Event()
    a3_entered = threading.Event()
    release_all = threading.Event()
    both_sync_overlap_confirmed = threading.Event()

    def _sync_rendezvous(my_event: threading.Event) -> None:
        my_event.set()
        if a1_entered.is_set() and a2_entered.is_set() and a3_entered.is_set():
            release_all.set()
        assert release_all.wait(timeout=3.0), "Parallel branches did not overlap concurrently!"
        both_sync_overlap_confirmed.set()

    async def _async_rendezvous(_call: dict[str, Any]) -> None:
        a3_entered.set()
        # Wait without blocking the event loop until Agent 1 and Agent 2 have also entered.
        deadline = time.monotonic() + 3.0
        while not (a1_entered.is_set() and a2_entered.is_set()):
            assert time.monotonic() < deadline, "Sync branches did not overlap with Agent 3!"
            await asyncio.sleep(0.005)
        release_all.set()

    agent1 = _ScriptedSyncAgent([_agent1_output()], on_run=lambda _x: _sync_rendezvous(a1_entered))
    agent2 = _ScriptedSyncAgent([_agent2_output()], on_run=lambda _x: _sync_rendezvous(a2_entered))
    agent3 = _ScriptedAsyncAgent3([_agent3_output()], on_run=_async_rendezvous)

    graph = build_parallel_phase1_graph(
        agent1_runner=agent1,  # type: ignore[arg-type]
        agent2_agent=agent2,  # type: ignore[arg-type]
        agent3_agent=agent3,  # type: ignore[arg-type]
    )

    # Confirm LangGraph registered the explicit multi-source NamedBarrierValue join channel.
    join_barriers = [
        name for name, ch in graph.channels.items() if isinstance(ch, NamedBarrierValue)
    ]
    assert any(NODE_RESEARCH_JOIN in name for name in join_barriers)

    # Invoke directly WITHOUT pre-seeding agent1_output/agent2_output or create_initial_state.
    sub = _submission(run_id="true-parallel-001")
    final_state = await graph.ainvoke({"submission": sub})

    assert both_sync_overlap_confirmed.is_set()
    assert isinstance(final_state["shared_context"], SharedInputContext)
    assert final_state["shared_context"].target_geography == "India"
    assert final_state["shared_context"].target_customer == "Independent retail shop owners"

    # Agent 2 ran without Agent 1 output (no fabricated hints).
    a2_req: MarketAnalysisRequest = agent2.calls[0]
    assert a2_req.target_geography == "India"
    assert a2_req.target_customer == "Independent retail shop owners"
    assert a2_req.industry_hint is None
    assert a2_req.business_model_hint is None

    # Agent 3 ran without Agent 1/2 outputs using SharedInputContext.
    assert agent3.calls[0]["context"] is None
    assert agent3.calls[0]["target_geography"] == "India"
    assert agent3.calls[0]["target_customer"] == "Independent retail shop owners"
    assert final_state["agent3_context_mode"] == "shared_context"

    # Join executed and preserved all three branches and all reducer channels.
    response: OrchestrationResponse = final_state["response"]
    assert response.overall_status == OrchestrationStatus.SUCCEEDED
    assert response.agent1.status == AgentStatus.SUCCEEDED
    assert response.agent2.status == AgentStatus.SUCCEEDED
    assert response.agent3.status == AgentStatus.SUCCEEDED
    assert set(final_state["node_timings_ms"]) == {
        NODE_PREPARE_CONTEXT,
        NODE_AGENT1,
        NODE_AGENT2,
        NODE_AGENT3,
        NODE_RESEARCH_JOIN,
    }
    assert final_state["node_attempts"] == {NODE_AGENT1: 1, NODE_AGENT2: 1, NODE_AGENT3: 1}
    assert set(final_state["node_retries"]) == {NODE_AGENT1, NODE_AGENT2, NODE_AGENT3}
    assert set(final_state["execution_metadata"]["agent_retries"]) == {
        NODE_AGENT1,
        NODE_AGENT2,
        NODE_AGENT3,
    }


# ---------------------------------------------------------------------------
# 4, 5, 6, 7, 8. Partial-Failure Matrix Without Skipping Sibling Branches
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("a1_outcome", "a2_outcome", "a3_outcome", "expected_statuses", "expected_overall"),
    [
        # All succeed
        (
            _agent1_output(),
            _agent2_output(),
            _agent3_output(),
            (AgentStatus.SUCCEEDED, AgentStatus.SUCCEEDED, AgentStatus.SUCCEEDED),
            OrchestrationStatus.SUCCEEDED,
        ),
        # Agent 1 fails -> Agent 2 & 3 still execute and succeed -> PARTIAL
        (
            RuntimeError("agent1 boom"),
            _agent2_output(),
            _agent3_output(),
            (AgentStatus.FAILED, AgentStatus.SUCCEEDED, AgentStatus.SUCCEEDED),
            OrchestrationStatus.PARTIAL,
        ),
        # Agent 2 exception -> Agent 1 & 3 still succeed -> PARTIAL
        (
            _agent1_output(),
            RuntimeError("agent2 boom"),
            _agent3_output(),
            (AgentStatus.SUCCEEDED, AgentStatus.FAILED, AgentStatus.SUCCEEDED),
            OrchestrationStatus.PARTIAL,
        ),
        # Agent 2 returned FAILED status -> Agent 3 still executes and succeeds -> PARTIAL
        (
            _agent1_output(),
            _agent2_output(MarketAnalysisStatus.FAILED),
            _agent3_output(),
            (AgentStatus.SUCCEEDED, AgentStatus.FAILED, AgentStatus.SUCCEEDED),
            OrchestrationStatus.PARTIAL,
        ),
        # Agent 3 fails -> Agent 1 & 2 preserved -> PARTIAL
        (
            _agent1_output(),
            _agent2_output(),
            RuntimeError("agent3 boom"),
            (AgentStatus.SUCCEEDED, AgentStatus.SUCCEEDED, AgentStatus.FAILED),
            OrchestrationStatus.PARTIAL,
        ),
        # Agent 1 & 2 fail -> Agent 3 succeeds -> PARTIAL
        (
            RuntimeError("a1 fail"),
            RuntimeError("a2 fail"),
            _agent3_output(),
            (AgentStatus.FAILED, AgentStatus.FAILED, AgentStatus.SUCCEEDED),
            OrchestrationStatus.PARTIAL,
        ),
        # Agent 1 & 3 fail -> Agent 2 succeeds -> PARTIAL
        (
            RuntimeError("a1 fail"),
            _agent2_output(),
            RuntimeError("a3 fail"),
            (AgentStatus.FAILED, AgentStatus.SUCCEEDED, AgentStatus.FAILED),
            OrchestrationStatus.PARTIAL,
        ),
        # Agent 2 & 3 fail -> Agent 1 succeeds -> PARTIAL
        (
            _agent1_output(),
            RuntimeError("a2 fail"),
            RuntimeError("a3 fail"),
            (AgentStatus.SUCCEEDED, AgentStatus.FAILED, AgentStatus.FAILED),
            OrchestrationStatus.PARTIAL,
        ),
        # All three fail -> FAILED
        (
            RuntimeError("a1 fail"),
            RuntimeError("a2 fail"),
            RuntimeError("a3 fail"),
            (AgentStatus.FAILED, AgentStatus.FAILED, AgentStatus.FAILED),
            OrchestrationStatus.FAILED,
        ),
    ],
)
async def test_parallel_phase1_partial_failure_matrix_never_skips_siblings(
    a1_outcome: Any,
    a2_outcome: Any,
    a3_outcome: Any,
    expected_statuses: tuple[AgentStatus, AgentStatus, AgentStatus],
    expected_overall: OrchestrationStatus,
):
    a1 = _ScriptedSyncAgent([a1_outcome])
    a2 = _ScriptedSyncAgent([a2_outcome])
    a3 = _ScriptedAsyncAgent3([a3_outcome])

    orch = LangGraphAgentOrchestrator(
        agent1_runner=a1,  # type: ignore[arg-type]
        agent2_agent=a2,  # type: ignore[arg-type]
        agent3_agent=a3,  # type: ignore[arg-type]
        topology="parallel",
    )
    response = await orch.run(_submission(run_id="matrix-case"))

    # Every single branch must have executed once (no sibling skipped).
    assert len(a1.calls) == 1
    assert len(a2.calls) == 1
    assert len(a3.calls) == 1

    assert (response.agent1.status, response.agent2.status, response.agent3.status) == (
        expected_statuses
    )
    assert response.overall_status == expected_overall

    # Successful outputs are preserved; exception-failed branches never fabricate outputs.
    for res, outcome in (
        (response.agent1, a1_outcome),
        (response.agent2, a2_outcome),
        (response.agent3, a3_outcome),
    ):
        if res.status == AgentStatus.SUCCEEDED:
            assert res.output is not None
        elif isinstance(outcome, BaseException):
            assert res.output is None
            assert len(res.errors) >= 1


# ---------------------------------------------------------------------------
# 9. Execution Status Distinct From Evidence Quality
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_parallel_phase1_keeps_execution_status_distinct_from_evidence_quality():
    orch = LangGraphAgentOrchestrator(
        agent1_runner=_ScriptedSyncAgent(
            [_agent1_output(Agent1OverallStatus.PARTIAL_SUCCESS)]
        ),  # type: ignore[arg-type]
        agent2_agent=_ScriptedSyncAgent(
            [_agent2_output(MarketAnalysisStatus.PARTIAL)]
        ),  # type: ignore[arg-type]
        agent3_agent=_ScriptedAsyncAgent3(
            [_agent3_output(evidence_status="insufficient")]
        ),  # type: ignore[arg-type]
        topology="parallel",
    )
    response = await orch.run(_submission(run_id="evidence-vs-exec"))

    assert response.agent1.status == AgentStatus.SUCCEEDED
    assert response.agent2.status == AgentStatus.SUCCEEDED
    assert response.agent3.status == AgentStatus.SUCCEEDED
    assert response.overall_status == OrchestrationStatus.SUCCEEDED
    assert response.agent2.output.status == MarketAnalysisStatus.PARTIAL
    assert response.agent3.output.evidence_status == "insufficient"


# ---------------------------------------------------------------------------
# 5 & 12. Unified Provider Call Budget, Deadline Expiry & Cancellation Safety
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unified_provider_call_budget_caps_combined_sync_and_async_without_blocking_loop():
    budget = UnifiedProviderCallBudget(max_concurrent_calls=2)

    class _SlowSyncTavily:
        def search(self, query: str, **_kwargs: Any) -> list[TavilySearchItem]:
            time.sleep(0.05)
            return [TavilySearchItem(title="t", url="https://example.com", content=query)]

        def validate_config(self) -> None:
            return None

    class _SlowAsyncTavily:
        async def search(
            self, query: str, category: str, round_number: int
        ) -> list[SearchResult]:
            del round_number
            await asyncio.sleep(0.05)
            return [
                SearchResult(
                    url="https://example.com",
                    domain="example.com",
                    title="t",
                    query=query,
                    category=category,  # type: ignore[arg-type]
                    text="snippet",
                    retrieved_at=datetime.now(UTC),
                )
            ]

    sync_bounded = BoundedSyncSearchProvider(_SlowSyncTavily(), budget)  # type: ignore[arg-type]
    async_bounded = SemaphoreBoundedSearchProvider(
        _SlowAsyncTavily(), budget  # type: ignore[arg-type]
    )

    loop_ticks = 0

    async def _loop_heartbeat() -> None:
        nonlocal loop_ticks
        for _ in range(5):
            await asyncio.sleep(0.005)
            loop_ticks += 1

    # Launch 3 sync calls (threads) + 3 async calls (event loop) simultaneously against cap=2.
    await asyncio.gather(
        asyncio.to_thread(sync_bounded.search, "q1"),
        asyncio.to_thread(sync_bounded.search, "q2"),
        asyncio.to_thread(sync_bounded.search, "q3"),
        async_bounded.search("aq1", "direct_competitors", 1),
        async_bounded.search("aq2", "direct_competitors", 1),
        async_bounded.search("aq3", "direct_competitors", 1),
        _loop_heartbeat(),
    )

    # Combined sync + async active calls never exceeded budget capacity 2.
    assert budget.peak_active_calls <= 2
    assert budget.peak_active_calls == 2
    assert budget.active_calls == 0
    assert budget.available_permits == 2
    # Event loop remained responsive throughout sync contention.
    assert loop_ticks == 5


@pytest.mark.asyncio
async def test_unified_provider_call_budget_releases_permits_on_async_cancellation():
    budget = UnifiedProviderCallBudget(max_concurrent_calls=1)
    hold_release = threading.Event()
    holder_acquired = threading.Event()

    def _sync_holder() -> None:
        with budget:
            holder_acquired.set()
            hold_release.wait(timeout=3.0)

    holder_task = asyncio.create_task(asyncio.to_thread(_sync_holder))
    await asyncio.to_thread(holder_acquired.wait, 2.0)

    waiter_started = asyncio.Event()

    async def _queued_waiter() -> None:
        waiter_started.set()
        async with budget:
            await asyncio.sleep(0.1)

    waiter1 = asyncio.create_task(_queued_waiter())
    waiter2 = asyncio.create_task(_queued_waiter())
    await waiter_started.wait()
    await asyncio.sleep(0.01)

    # Cancel queued async waiters while sync thread holds the sole permit.
    waiter1.cancel()
    waiter2.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter1
    with pytest.raises(asyncio.CancelledError):
        await waiter2

    hold_release.set()
    await holder_task
    await asyncio.sleep(0.01)

    # Zero permit leaks after cancellation + release.
    assert budget.active_calls == 0
    assert budget.available_permits == 1
    async with budget:
        assert budget.active_calls == 1
    assert budget.active_calls == 0
    assert budget.available_permits == 1


@pytest.mark.asyncio
async def test_parallel_phase1_retry_and_deadline_exhaustion_preserve_metadata_and_release_slots(
    tmp_path, monkeypatch
):
    # 1. Parallel graph with Agent 1 retry succeeding alongside Agent 2 & 3.
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=60.0,
        agent1_max_retries=1,
        retry_initial_backoff_seconds=0.01,
        retry_max_backoff_seconds=0.5,
    )
    a1 = _ScriptedSyncAgent([TavilyUnavailableError("503"), _agent1_output()])
    a2 = _ScriptedSyncAgent([_agent2_output()])
    a3 = _ScriptedAsyncAgent3([_agent3_output()])

    graph = build_parallel_phase1_graph(
        agent1_runner=a1,  # type: ignore[arg-type]
        agent2_agent=a2,  # type: ignore[arg-type]
        agent3_agent=a3,  # type: ignore[arg-type]
        policy=policy,
        jitter_fn=lambda: 0.0,
    )
    final_state = await graph.ainvoke(
        create_initial_state(_submission(run_id="retry-p1"), policy=policy)
    )
    assert final_state["response"].overall_status == OrchestrationStatus.SUCCEEDED
    assert final_state["node_attempts"] == {NODE_AGENT1: 2, NODE_AGENT2: 1, NODE_AGENT3: 1}
    assert final_state["node_retries"][NODE_AGENT1]["retries"] == 1

    # 2. Already-expired deadline fails all three branches cleanly without invoking agents.
    expired_policy = GraphExecutionPolicy(
        workflow_timeout_seconds=10.0,
        min_node_budget_seconds=2.0,
    )
    a1_exp = _ScriptedSyncAgent([_agent1_output()])
    a2_exp = _ScriptedSyncAgent([_agent2_output()])
    a3_exp = _ScriptedAsyncAgent3([_agent3_output()])
    exp_graph = build_parallel_phase1_graph(
        agent1_runner=a1_exp,  # type: ignore[arg-type]
        agent2_agent=a2_exp,  # type: ignore[arg-type]
        agent3_agent=a3_exp,  # type: ignore[arg-type]
        policy=expired_policy,
        clock=lambda: 200.0,
    )
    exp_state = await exp_graph.ainvoke(
        create_initial_state(_submission(run_id="exp-p1"), policy=expired_policy, now=180.0)
    )
    assert exp_state["response"].overall_status == OrchestrationStatus.FAILED
    assert set(exp_state["budget_exhausted_nodes"]) == {NODE_AGENT1, NODE_AGENT2, NODE_AGENT3}
    assert not a1_exp.calls and not a2_exp.calls and not a3_exp.calls

    # 3. External task cancellation on LIVE /api/v1/orchestrator/run releases admission slot
    #    and closes per-request Gemini competitor provider cleanly.
    entered_a3 = asyncio.Event()
    closed_providers: list[Any] = []

    class _BlockingSearch:
        async def search(self, query: str, category: str, round_number: int) -> list[SearchResult]:
            del query, category, round_number
            entered_a3.set()
            await asyncio.sleep(5.0)
            return []

        async def aclose(self) -> None:
            return None

    class _ClosableGemini:
        def __init__(self, _cfg: Any) -> None:
            self.closed = False

        async def analyse(self, idea: str, snippets: Any, *, context: Any = None) -> Any:
            del idea, snippets, context
            from app.providers.llm.competitor_analysis import CompetitorAnalysisOutput

            return CompetitorAnalysisOutput()

        async def aclose(self) -> None:
            self.closed = True
            closed_providers.append(self)

    monkeypatch.setattr(
        "app.providers.llm.competitor_analysis.GeminiCompetitorAnalysisProvider",
        _ClosableGemini,
    )
    monkeypatch.setattr("app.staging_main.create_search_provider", lambda _cfg: _BlockingSearch())
    monkeypatch.setattr(
        "app.staging_main.create_idea_understanding_provider", lambda _cfg: object()
    )
    live_cfg = ApplicationConfig(
        mode="live",
        gemini_api_key="test-key",
        tavily_api_key="test-key",
        gemini_model="gemini-2.5-flash",
        max_active_live_runs=1,
        max_concurrent_provider_calls=2,
    )
    live_app = create_app(tmp_path / "live-cancel.sqlite3", config=live_cfg)
    live_app.dependency_overrides[get_agent1_runner] = lambda: _ScriptedSyncAgent(
        [_agent1_output()]
    )
    live_app.dependency_overrides[get_market_analysis_agent] = lambda: _ScriptedSyncAgent(
        [_agent2_output()]
    )

    transport = httpx.ASGITransport(app=live_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        req_task = asyncio.create_task(
            client.post(
                "/api/v1/orchestrator/run",
                json={
                    "run_id": "cancel-live",
                    "idea": _submission().idea,
                    "target_geography": "India",
                },
            )
        )
        await asyncio.wait_for(entered_a3.wait(), timeout=3.0)
        assert live_app.state.active_live_orchestrations == 1
        req_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await req_task
        await asyncio.sleep(0.05)

    assert live_app.state.active_live_orchestrations == 0
    assert live_app.state.provider_call_budget.active_calls == 0
    assert live_app.state.provider_call_budget.available_permits == 2
    assert len(closed_providers) == 1
    assert closed_providers[0].closed is True


# ---------------------------------------------------------------------------
# 13 & 14. Production Wiring, Unified Budget Identity & API Compatibility
# ---------------------------------------------------------------------------


def test_production_app_wires_parallel_phase1_unified_budget_and_preserves_endpoints(
    tmp_path, monkeypatch
):
    seen_topologies: list[str] = []
    orig_init = LangGraphAgentOrchestrator.__init__

    def _spy_init(self: Any, *args: Any, **kwargs: Any) -> None:
        seen_topologies.append(kwargs.get("topology", "sequential"))
        orig_init(self, *args, **kwargs)

    monkeypatch.setattr(LangGraphAgentOrchestrator, "__init__", _spy_init)

    app = create_app(
        tmp_path / "prod-parallel.sqlite3",
        config=ApplicationConfig(mode="demo", max_concurrent_provider_calls=3),
    )

    # Confirm ONE unified budget instance is shared across sync & async providers.
    assert isinstance(app.state.provider_call_budget, UnifiedProviderCallBudget)
    assert app.state.sync_provider_semaphore is app.state.provider_call_budget
    assert app.state.pipeline_runner.provider_semaphore is app.state.provider_call_budget
    assert app.state.provider_call_budget.capacity == 3

    with TestClient(app) as client:
        orch_resp = client.post(
            "/api/v1/orchestrator/run",
            json={
                "idea": _submission().idea,
                "target_geography": "India",
                "target_customer": "Independent shop owners",
            },
        )
        assert orch_resp.status_code == 200
        body = orch_resp.json()
        assert seen_topologies == ["parallel"]
        assert body["overall_status"] == "succeeded"
        assert set(body.keys()) == {
            "run_id",
            "submission",
            "agent1",
            "agent2",
            "agent3",
            "overall_status",
        }
        assert body["agent1"]["status"] == "succeeded"
        assert body["agent2"]["status"] == "succeeded"
        assert body["agent3"]["status"] == "succeeded"

        # Standalone endpoints remain compatible.
        assert (
            client.post(
                "/api/v1/agent1/run",
                json={"idea": _submission().idea, "target_geography": "India"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/v1/agent2/market-analysis",
                json={"idea": _submission().idea, "target_geography": "India"},
            ).status_code
            == 200
        )
        assert (
            client.post("/api/v1/competitors", json={"idea": _submission().idea}).status_code
            == 200
        )
