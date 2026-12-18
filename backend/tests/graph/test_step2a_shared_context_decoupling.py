"""Focused tests for Step 2A: SharedInputContext preparation and Agent 2/3 decoupling."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.agents.competitor_analysis.agent import CompetitorDiscoveryAgent
from app.agents.competitor_analysis.schemas import CompetitorReport, CompetitorSearchStatus
from app.agents.market_analysis.schemas import (
    MarketAnalysisRequest,
    MarketAnalysisResponse,
    MarketAnalysisStatus,
    MarketOverview,
)
from app.agents.orchestrator.schemas import (
    AgentStatus,
    OrchestrationStatus,
    StartupSubmission,
)
from app.config.settings import ApplicationConfig
from app.graph.builder import build_orchestration_graph
from app.graph.context import (
    NODE_PREPARE_CONTEXT,
    make_prepare_context_node,
    prepare_shared_input_context,
)
from app.graph.contracts import SharedInputContext
from app.graph.nodes import make_agent2_node, make_agent3_node
from app.graph.policies import GraphExecutionPolicy
from app.graph.state import create_initial_state
from app.main import create_app
from app.providers.search.base import SearchResult
from app.schemas.agent1 import Agent1OverallStatus, Agent1RunResponse
from app.schemas.evidence import EvidencePackage
from app.schemas.idea import IdeaBrief


def _submission(
    *,
    run_id: str = "step2a-run",
    idea: str = "  AI-assisted   inventory\nforecasting   for independent retail stores  ",
    target_geography: str = "  India  ",
    target_customer: str | None = "  Independent   retail shop owners ",
) -> StartupSubmission:
    return StartupSubmission(
        run_id=run_id,
        idea=idea,
        target_geography=target_geography,
        target_customer=target_customer,
    )


def _agent1_output() -> Agent1RunResponse:
    return Agent1RunResponse.model_construct(
        idea_brief=IdeaBrief(
            problem="Independent shops struggle to forecast stock.",
            solution="Mobile AI forecasting app.",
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
        execution_metadata=SimpleNamespace(overall_status=Agent1OverallStatus.SUCCESS),
    )


def _agent2_output() -> MarketAnalysisResponse:
    return MarketAnalysisResponse.model_construct(
        status=MarketAnalysisStatus.COMPLETED,
        market_overview=MarketOverview(
            industry="Retail technology",
            sub_industry="Inventory software",
            business_model="B2B SaaS",
            target_geography=["India"],
            target_customer_segments=["Independent retail shop owners"],
        ),
        evidence=[],
    )


class _RecordingAgent2:
    def __init__(self, output: MarketAnalysisResponse | None = None) -> None:
        self.output = output or _agent2_output()
        self.calls: list[MarketAnalysisRequest] = []

    def run(self, request: MarketAnalysisRequest) -> MarketAnalysisResponse:
        self.calls.append(request)
        return self.output


class _RecordingAgent3:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def run(
        self,
        idea: str,
        *,
        context: Any = None,
        target_geography: str | None = None,
        target_customer: str | None = None,
    ) -> CompetitorReport:
        self.calls.append(
            {
                "idea": idea,
                "context": context,
                "target_geography": target_geography,
                "target_customer": target_customer,
            }
        )
        return CompetitorReport(
            idea=idea,
            competitors=[],
            search_queries_used=["recorded query"],
            evidence_sources=[],
            errors=[],
        )


class _RecordingSearchProvider:
    """Fake async SearchProvider used with real CompetitorDiscoveryAgent."""

    def __init__(self) -> None:
        self.queries: list[tuple[str, str]] = []

    async def search(
        self, query: str, category: str = "direct_competitors", round_number: int = 1
    ) -> list[SearchResult]:
        self.queries.append((query, category))
        return [
            SearchResult(
                url="https://example.com/retail-inventory-tools",
                domain="example.com",
                title="Retail Inventory Tools Overview",
                query=query,
                category=category,  # type: ignore[arg-type]
                text="Retail inventory tools help store owners manage stock levels in India.",
                retrieved_at=datetime.now(UTC),
                simulated=True,
                snippet="Retail inventory tools help store owners manage stock levels in India.",
            )
        ]


# ---------------------------------------------------------------------------
# 1 & 2. Deterministic SharedInputContext Preparation & Missing Customer Safety
# ---------------------------------------------------------------------------


def test_prepare_shared_input_context_is_deterministic_and_preserves_original_submission():
    sub = _submission()
    original_idea_before = sub.idea
    original_geo_before = sub.target_geography
    original_customer_before = sub.target_customer

    ctx1 = prepare_shared_input_context(sub)
    ctx2 = prepare_shared_input_context(sub)

    assert ctx1 == ctx2
    assert ctx1.normalized_idea == "AI-assisted inventory forecasting for independent retail stores"
    assert ctx1.target_geography == "India"
    assert ctx1.target_customer == "Independent retail shop owners"
    assert ctx1.context_source == "user"

    # Unknowns stay unknown; zero fabricated assumptions.
    assert ctx1.problem_statement is None
    assert ctx1.industry_hypothesis is None
    assert ctx1.business_model_hypothesis is None

    # Original submission remains untouched and distinct from normalized fields.
    assert sub.idea == original_idea_before
    assert sub.target_geography == original_geo_before
    assert sub.target_customer == original_customer_before
    assert sub.idea != ctx1.normalized_idea


@pytest.mark.parametrize("missing_customer", [None, "", "   \t\n  "])
def test_prepare_shared_input_context_handles_missing_optional_customer_safely(
    missing_customer: str | None,
):
    sub = _submission(target_customer=missing_customer)
    ctx = prepare_shared_input_context(sub)

    assert ctx.target_customer is None
    assert ctx.target_geography == "India"
    assert ctx.industry_hypothesis is None
    assert ctx.business_model_hypothesis is None
    assert ctx.problem_statement is None
    assert ctx.context_source == "user"


@pytest.mark.asyncio
async def test_prepare_context_node_populates_shared_context_and_single_timing_delta():
    ticks = iter([10.0, 10.015])
    node = make_prepare_context_node(clock=lambda: next(ticks))
    state = create_initial_state(_submission(target_customer=None), now=10.0)
    assert state["shared_context"] is None

    update = await node(state)

    assert isinstance(update["shared_context"], SharedInputContext)
    assert update["shared_context"].target_geography == "India"
    assert update["shared_context"].target_customer is None
    assert update["shared_context"].industry_hypothesis is None
    assert update["shared_context"].business_model_hypothesis is None
    assert update["node_timings_ms"] == {NODE_PREPARE_CONTEXT: 15}


# ---------------------------------------------------------------------------
# 3, 5 & 7. Decoupled Agent 2 Node Execution Without Agent 1 Output
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent2_node_runs_without_agent1_output_using_shared_context():
    agent2 = _RecordingAgent2()
    node2 = make_agent2_node(
        agent2, policy=GraphExecutionPolicy(), clock=lambda: 100.0  # type: ignore[arg-type]
    )

    sub = _submission(target_geography="United States", target_customer="SMB   retailers")
    state = create_initial_state(sub, now=100.0)
    state["shared_context"] = prepare_shared_input_context(sub)
    assert state["agent1_output"] is None

    result = await node2(state)

    assert result["agent2_status"] == AgentStatus.SUCCEEDED
    assert result["agent2_attempts"] == 1
    assert len(agent2.calls) == 1

    req = agent2.calls[0]
    assert req.idea_id == sub.run_id
    assert req.idea == sub.idea
    assert req.target_geography == "United States"
    assert req.target_customer == "SMB retailers"
    # No unsupported industry or business-model assumptions fabricated.
    assert req.industry_hint is None
    assert req.business_model_hint is None
    assert result["resolved_target_customer"] == "SMB retailers"
    # Agent 2 must not write shared_context back to state.
    assert "shared_context" not in result


@pytest.mark.asyncio
async def test_agent2_node_without_agent1_or_customer_does_not_fabricate_hints():
    agent2 = _RecordingAgent2()
    node2 = make_agent2_node(
        agent2, policy=GraphExecutionPolicy(), clock=lambda: 100.0  # type: ignore[arg-type]
    )

    sub = _submission(target_geography="Germany", target_customer=None)
    state = create_initial_state(sub, now=100.0)
    # Even when shared_context was not pre-populated in state, Agent 2 falls back deterministically.
    assert state["shared_context"] is None
    assert state["agent1_output"] is None

    result = await node2(state)

    assert result["agent2_status"] == AgentStatus.SUCCEEDED
    req = agent2.calls[0]
    assert req.target_geography == "Germany"
    assert req.target_customer is None
    assert req.industry_hint is None
    assert req.business_model_hint is None
    assert result["resolved_target_customer"] is None


@pytest.mark.asyncio
async def test_agent2_node_forwards_and_clamps_explicit_shared_context_hints_when_present():
    agent2 = _RecordingAgent2()
    node2 = make_agent2_node(
        agent2, policy=GraphExecutionPolicy(), clock=lambda: 100.0  # type: ignore[arg-type]
    )

    sub = _submission(target_geography="India", target_customer="Clinics")
    state = create_initial_state(sub, now=100.0)
    state["shared_context"] = SharedInputContext.model_construct(
        normalized_idea=sub.idea,
        problem_statement=None,
        target_geography="India",
        target_customer="Clinics",
        industry_hypothesis="Healthcare software " * 15,
        business_model_hypothesis="B2B SaaS",
        context_source="user",
    )

    result = await node2(state)

    assert result["agent2_status"] == AgentStatus.SUCCEEDED
    req = agent2.calls[0]
    assert req.industry_hint is not None and len(req.industry_hint) <= 160
    assert req.business_model_hint == "B2B SaaS"


# ---------------------------------------------------------------------------
# 4, 6 & 7. Decoupled Agent 3 Node Execution Without Agent 1 or Agent 2 Output
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent3_node_runs_without_agent1_or_agent2_output_and_passes_geo_and_customer():
    agent3 = _RecordingAgent3()
    node3 = make_agent3_node(
        agent3, policy=GraphExecutionPolicy(), clock=lambda: 100.0  # type: ignore[arg-type]
    )

    sub = _submission(target_geography="Singapore", target_customer="Regional   logistics teams")
    state = create_initial_state(sub, now=100.0)
    state["shared_context"] = prepare_shared_input_context(sub)
    assert state["agent1_output"] is None
    assert state["agent2_output"] is None

    result = await node3(state)

    assert result["agent3_status"] == AgentStatus.SUCCEEDED
    assert result["agent3_attempts"] == 1
    assert result["agent3_context_mode"] == "shared_context"
    assert len(agent3.calls) == 1
    assert agent3.calls[0] == {
        "idea": sub.idea,
        "context": None,
        "target_geography": "Singapore",
        "target_customer": "Regional logistics teams",
    }
    assert "shared_context" not in result


@pytest.mark.asyncio
async def test_agent3_node_without_upstream_or_customer_preserves_none_customer():
    agent3 = _RecordingAgent3()
    node3 = make_agent3_node(
        agent3, policy=GraphExecutionPolicy(), clock=lambda: 100.0  # type: ignore[arg-type]
    )

    sub = _submission(target_geography="Canada", target_customer=None)
    state = create_initial_state(sub, now=100.0)

    result = await node3(state)

    assert result["agent3_status"] == AgentStatus.SUCCEEDED
    assert result["agent3_context_mode"] == "shared_context"
    assert agent3.calls[0]["context"] is None
    assert agent3.calls[0]["target_geography"] == "Canada"
    assert agent3.calls[0]["target_customer"] is None


@pytest.mark.asyncio
async def test_agent3_node_with_real_competitor_agent_preserves_evidence_safety_when_decoupled():
    search_provider = _RecordingSearchProvider()
    real_agent3 = CompetitorDiscoveryAgent(
        search_provider=search_provider,  # type: ignore[arg-type]
        llm_provider=None,
    )
    node3 = make_agent3_node(real_agent3, policy=GraphExecutionPolicy(), clock=lambda: 100.0)

    sub = _submission(
        idea="Automated GST invoice reconciliation software for retail pharmacies",
        target_geography="India",
        target_customer="Independent retail pharmacies",
    )
    state = create_initial_state(sub, now=100.0)
    state["shared_context"] = prepare_shared_input_context(sub)

    result = await node3(state)

    assert result["agent3_status"] == AgentStatus.SUCCEEDED
    assert result["agent3_context_mode"] == "shared_context"
    report = result["agent3_output"]
    assert isinstance(report, CompetitorReport)
    assert report.search_status == CompetitorSearchStatus.SUCCEEDED
    # Evidence-safe fallback without LLM never invents competitor claims.
    assert report.competitors == []
    assert len(report.sources) >= 1
    # Queries actually reflect geography and customer without upstream Agent 1/2 context.
    assert any("in India" in q for q, _ in search_provider.queries)
    assert any("Independent retail pharmacies" in q for q, _ in search_provider.queries)


# ---------------------------------------------------------------------------
# 8 & 9. Standalone API Compatibility & Production Sequential Graph Compatibility
# ---------------------------------------------------------------------------


def test_standalone_agent_endpoints_remain_compatible_in_demo_mode():
    config = ApplicationConfig(mode="demo")
    app = create_app(config=config)
    with TestClient(app) as client:
        r1 = client.post(
            "/api/v1/agent1/run",
            json={
                "idea": "AI-assisted inventory forecasting for independent retail shops in India.",
                "target_geography": "India",
            },
        )
        assert r1.status_code == 200
        assert "idea_brief" in r1.json()

        r2 = client.post(
            "/api/v1/agent2/market-analysis",
            json={
                "idea": "AI-assisted inventory forecasting for independent retail shops in India.",
                "target_geography": "India",
            },
        )
        assert r2.status_code == 200
        assert "market_overview" in r2.json()

        r3 = client.post(
            "/api/v1/competitors",
            json={
                "idea": "AI-assisted inventory forecasting for independent retail shops in India."
            },
        )
        assert r3.status_code == 200
        assert "evidence_status" in r3.json()
        assert "competitors" in r3.json()


@pytest.mark.asyncio
async def test_production_sequential_graph_remains_sequential_and_compatible():
    events: list[str] = []

    class _SeqA1:
        def run(self, _inp: Any) -> Agent1RunResponse:
            events.append("agent1")
            return _agent1_output()

    class _SeqA2:
        def __init__(self) -> None:
            self.requests: list[MarketAnalysisRequest] = []

        def run(self, req: MarketAnalysisRequest) -> MarketAnalysisResponse:
            events.append("agent2")
            self.requests.append(req)
            return _agent2_output()

    class _SeqA3:
        def __init__(self) -> None:
            self.contexts: list[Any] = []

        async def run(self, idea: str, *, context: Any = None) -> CompetitorReport:
            events.append("agent3")
            self.contexts.append(context)
            return CompetitorReport(
                idea=idea,
                competitors=[],
                search_queries_used=["seq query"],
                evidence_sources=[],
                errors=[],
            )

    a2 = _SeqA2()
    a3 = _SeqA3()
    graph = build_orchestration_graph(
        agent1_runner=_SeqA1(),  # type: ignore[arg-type]
        agent2_agent=a2,  # type: ignore[arg-type]
        agent3_agent=a3,  # type: ignore[arg-type]
        clock=lambda: 100.0,
    )

    final_state = await graph.ainvoke(
        create_initial_state(_submission(run_id="seq-step2a"), now=100.0)
    )

    assert events == ["agent1", "agent2", "agent3"]
    assert final_state["response"].overall_status == OrchestrationStatus.SUCCEEDED
    assert final_state["agent3_context_mode"] == "full"
    # Existing sequential handoff preserved.
    assert a2.requests[0].industry_hint == "Retail technology"
    assert a2.requests[0].business_model_hint == "B2B SaaS"
    assert a3.contexts[0] is not None
    assert a3.contexts[0].market_overview.industry == "Retail technology"
