"""Deterministic unit tests for the Stage 1 shadow LangGraph orchestrator."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest

from app.agents.competitor_analysis.schemas import CompetitorReport
from app.agents.market_analysis.schemas import (
    MarketAnalysisResponse,
    MarketAnalysisStatus,
    MarketEvidenceItem,
    MarketOverview,
)
from app.agents.orchestrator.runner import SequentialAgentOrchestrator
from app.agents.orchestrator.schemas import (
    AgentStatus,
    OrchestrationResponse,
    OrchestrationStatus,
    StartupSubmission,
)
from app.graph.builder import LangGraphAgentOrchestrator, build_orchestration_graph
from app.graph.routing import (
    NODE_AGENT2,
    NODE_AGENT3,
    NODE_AGGREGATE,
    route_after_agent1,
    route_after_agent2,
)
from app.graph.state import create_initial_state
from app.schemas.agent1 import Agent1OverallStatus, Agent1RunResponse
from app.schemas.evidence import (
    CategoryCoverageStatus,
    EvidenceCategoryGroup,
    EvidencePackage,
    PackagedEvidence,
)
from app.schemas.idea import IdeaBrief
from app.schemas.research import ResearchCategory


def _agent1_output(
    status: Agent1OverallStatus = Agent1OverallStatus.SUCCESS,
    *,
    industry: str = "Retail technology",
    business_model: str | None = "Monthly subscription",
) -> Agent1RunResponse:
    brief = IdeaBrief(
        problem="Independent shops struggle to forecast stock needs.",
        solution="A mobile inventory forecasting application.",
        target_customers=["Independent shop owners", "Small retailers"],
        industry=industry,
        business_model=business_model,
        target_geography="India",
        missing_information=["Willingness to pay"],
        assumptions=["Shop owners can use mobile apps"],
    )
    a1_source = PackagedEvidence(
        evidence_id="ev-a1-001",
        title="Retail inventory report",
        url="https://research.example/retail",
        research_category=ResearchCategory.MARKET_RESEARCH,
        originating_queries=["retail inventory demand"],
        matched_categories=[ResearchCategory.MARKET_RESEARCH],
        metadata_completeness=0.8,
    )
    group = EvidenceCategoryGroup.model_construct(
        category=ResearchCategory.MARKET_RESEARCH,
        evidence_items=[a1_source],
        total_evidence=1,
        unique_domains=["research.example"],
        coverage_status=CategoryCoverageStatus.LIMITED,
    )
    evidence = EvidencePackage.model_construct(
        total_sources_received=1,
        unique_sources=1,
        duplicate_sources=0,
        total_categories=1,
        categories=[group],
    )
    metadata = type("Agent1Metadata", (), {"overall_status": status})()
    return Agent1RunResponse.model_construct(
        idea_brief=brief,
        evidence_package=evidence,
        execution_metadata=metadata,
    )


def _agent2_output(
    status: MarketAnalysisStatus = MarketAnalysisStatus.COMPLETED,
) -> MarketAnalysisResponse:
    overview = MarketOverview(
        industry="Retail technology",
        sub_industry="Inventory software",
        business_model="B2B SaaS",
        target_geography=["India"],
        target_customer_segments=["Independent retailers"],
    )
    source = MarketEvidenceItem.model_construct(
        source_id="SRC-MKT-01",
        title="India retail software outlook",
        url="https://market.example/outlook",
        matched_queries=["India retail software market"],
        matched_categories=[],
    )
    return MarketAnalysisResponse.model_construct(
        status=status,
        market_overview=overview,
        evidence=[source],
    )


class FakeAgent1:
    def __init__(
        self,
        output: Agent1RunResponse | None = None,
        error: Exception | None = None,
        events: list[str] | None = None,
    ) -> None:
        self.output = output or _agent1_output()
        self.error = error
        self.events = events if events is not None else []
        self.calls: list[Any] = []
        self.thread_id: int | None = None

    def run(self, request: Any) -> Agent1RunResponse:
        self.thread_id = threading.get_ident()
        self.events.append("agent1")
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        return self.output


class FakeAgent2:
    def __init__(
        self,
        output: MarketAnalysisResponse | None = None,
        error: Exception | None = None,
        events: list[str] | None = None,
    ) -> None:
        self.output = output or _agent2_output()
        self.error = error
        self.events = events if events is not None else []
        self.calls: list[Any] = []
        self.thread_id: int | None = None

    def run(self, request: Any) -> MarketAnalysisResponse:
        self.thread_id = threading.get_ident()
        self.events.append("agent2")
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        return self.output


class FakeAgent3:
    def __init__(
        self,
        report: CompetitorReport | None = None,
        error: Exception | None = None,
        events: list[str] | None = None,
    ) -> None:
        self.report = report or CompetitorReport(
            idea="",
            competitors=[],
            search_queries_used=["competitor search"],
            evidence_status="degraded",
            unavailable_information=["competitor_profiles", "market_gaps"],
        )
        self.error = error
        self.events = events if events is not None else []
        self.calls: list[tuple[str, Any]] = []
        self.thread_id: int | None = None
        self.ran_on_event_loop: bool = False

    async def run(self, idea: str, *, context: Any = None) -> CompetitorReport:
        self.thread_id = threading.get_ident()
        self.ran_on_event_loop = asyncio.get_running_loop() is not None
        self.events.append("agent3_started")
        self.calls.append((idea, context))
        await asyncio.sleep(0)
        if self.error is not None:
            raise self.error
        self.events.append("agent3_finished")
        return self.report.model_copy(update={"idea": idea})


def _submission(**overrides: Any) -> StartupSubmission:
    base: dict[str, Any] = {
        "run_id": "langgraph-shadow-001",
        "idea": "A mobile app that forecasts inventory for independent retail shops.",
        "target_geography": "India",
        "target_customer": "User-specified shop owners",
    }
    base.update(overrides)
    return StartupSubmission(**base)


def _strip_error_timestamps(response: OrchestrationResponse) -> dict[str, Any]:
    dumped = response.model_dump(mode="json")
    for name in ("agent1", "agent2", "agent3"):
        for err in dumped[name]["errors"]:
            err.pop("occurred_at", None)
    return dumped


def test_routing_rules_preserve_execution_semantics():
    assert route_after_agent1({"agent1_status": AgentStatus.SUCCEEDED}) == NODE_AGENT2
    assert route_after_agent1({"agent1_status": AgentStatus.FAILED}) == NODE_AGGREGATE
    assert route_after_agent1({}) == NODE_AGGREGATE

    assert route_after_agent2({"agent2_status": AgentStatus.SUCCEEDED}) == NODE_AGENT3
    assert route_after_agent2({"agent2_status": AgentStatus.FAILED}) == NODE_AGGREGATE
    assert route_after_agent2({}) == NODE_AGGREGATE


@pytest.mark.asyncio
async def test_all_three_agents_succeed_sequentially_with_provenance_and_state():
    events: list[str] = []
    agent1 = FakeAgent1(events=events)
    agent2 = FakeAgent2(events=events)
    agent3 = FakeAgent3(events=events)
    submission = _submission()

    graph = build_orchestration_graph(
        agent1_runner=agent1,
        agent2_agent=agent2,
        agent3_agent=agent3,
    )
    initial_state = create_initial_state(submission)
    assert initial_state["agent1_status"] == AgentStatus.IDLE
    assert initial_state["agent2_status"] == AgentStatus.WAITING
    assert initial_state["agent3_status"] == AgentStatus.WAITING

    final_state = await graph.ainvoke(initial_state)

    assert events == ["agent1", "agent2", "agent3_started", "agent3_finished"]
    assert final_state["idea"] == submission.idea
    assert final_state["target_geography"] == submission.target_geography
    assert final_state["target_customer"] == submission.target_customer
    assert final_state["agent1_status"] == AgentStatus.SUCCEEDED
    assert final_state["agent2_status"] == AgentStatus.SUCCEEDED
    assert final_state["agent3_status"] == AgentStatus.SUCCEEDED
    assert final_state["overall_status"] == OrchestrationStatus.SUCCEEDED

    # Verify Agent 1 -> Agent 2 handoff
    a2_req = agent2.calls[0]
    assert a2_req.idea_id == submission.run_id
    assert a2_req.idea == submission.idea
    assert a2_req.target_geography == submission.target_geography
    assert a2_req.target_customer == submission.target_customer
    assert a2_req.industry_hint == "Retail technology"
    assert a2_req.business_model_hint == "Monthly subscription"

    # Verify Agent 1 + Agent 2 -> Agent 3 context handoff
    idea_arg, context = agent3.calls[0]
    assert idea_arg == submission.idea
    assert context.run_id == submission.run_id
    assert context.original_idea == submission.idea
    assert context.target_geography == submission.target_geography
    assert context.target_customer == submission.target_customer
    assert context.idea_brief is agent1.output.idea_brief
    assert context.market_overview is agent2.output.market_overview
    assert context.agent1_evidence[0].source_id == "ev-a1-001"
    assert context.agent2_evidence[0].source_id == "SRC-MKT-01"

    # Verify Pydantic models are preserved directly (not converted to untyped dicts)
    response = final_state["response"]
    assert isinstance(response, OrchestrationResponse)
    assert isinstance(response.agent1.output, Agent1RunResponse)
    assert isinstance(response.agent2.output, MarketAnalysisResponse)
    assert isinstance(response.agent3.output, CompetitorReport)
    assert response.run_id == submission.run_id
    assert response.submission == submission
    assert response.overall_status == OrchestrationStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_agent1_failure_skips_downstream_and_redacts_error():
    agent1 = FakeAgent1(error=RuntimeError("Bearer secret-key /private/trace"))
    agent2 = FakeAgent2()
    agent3 = FakeAgent3()

    orchestrator = LangGraphAgentOrchestrator(
        agent1_runner=agent1,
        agent2_agent=agent2,
        agent3_agent=agent3,
    )
    response = await orchestrator.run(_submission())

    assert response.agent1.status == AgentStatus.FAILED
    assert response.agent1.output is None
    assert response.agent1.errors[0].code == "agent_execution_failed"
    assert "secret-key" not in response.agent1.errors[0].message
    assert "/private/trace" not in response.agent1.errors[0].message
    assert response.agent2.status == AgentStatus.SKIPPED
    assert response.agent2.errors[0].code == "upstream_dependency_failed"
    assert response.agent3.status == AgentStatus.SKIPPED
    assert response.agent3.errors[0].code == "upstream_dependency_failed"
    assert response.overall_status == OrchestrationStatus.FAILED
    assert not agent2.calls
    assert not agent3.calls


@pytest.mark.asyncio
async def test_agent2_exception_and_failed_status_skip_agent3():
    # Case 1: Agent 2 raises exception
    agent3_exc = FakeAgent3()
    orch_exc = LangGraphAgentOrchestrator(
        agent1_runner=FakeAgent1(),
        agent2_agent=FakeAgent2(error=RuntimeError("provider-secret=leak")),
        agent3_agent=agent3_exc,
    )
    res_exc = await orch_exc.run(_submission())

    assert res_exc.agent1.status == AgentStatus.SUCCEEDED
    assert res_exc.agent2.status == AgentStatus.FAILED
    assert res_exc.agent2.output is None
    assert "provider-secret" not in res_exc.agent2.errors[0].message
    assert res_exc.agent3.status == AgentStatus.SKIPPED
    assert res_exc.overall_status == OrchestrationStatus.PARTIAL
    assert not agent3_exc.calls

    # Case 2: Agent 2 returns MarketAnalysisStatus.FAILED
    failed_a2_output = _agent2_output(MarketAnalysisStatus.FAILED)
    agent3_failed = FakeAgent3()
    orch_failed = LangGraphAgentOrchestrator(
        agent1_runner=FakeAgent1(),
        agent2_agent=FakeAgent2(output=failed_a2_output),
        agent3_agent=agent3_failed,
    )
    res_failed = await orch_failed.run(_submission())

    assert res_failed.agent1.status == AgentStatus.SUCCEEDED
    assert res_failed.agent2.status == AgentStatus.FAILED
    assert res_failed.agent2.output is failed_a2_output
    assert res_failed.agent3.status == AgentStatus.SKIPPED
    assert res_failed.overall_status == OrchestrationStatus.PARTIAL
    assert not agent3_failed.calls


@pytest.mark.asyncio
async def test_agent2_partial_output_allows_agent3_and_keeps_evidence_status_separate():
    partial_a2 = _agent2_output(MarketAnalysisStatus.PARTIAL)
    agent3 = FakeAgent3()
    orchestrator = LangGraphAgentOrchestrator(
        agent1_runner=FakeAgent1(),
        agent2_agent=FakeAgent2(output=partial_a2),
        agent3_agent=agent3,
    )

    response = await orchestrator.run(_submission())

    assert response.agent1.status == AgentStatus.SUCCEEDED
    assert response.agent2.status == AgentStatus.SUCCEEDED
    assert response.agent2.output is partial_a2
    assert response.agent2.output.status == MarketAnalysisStatus.PARTIAL
    assert response.agent3.status == AgentStatus.SUCCEEDED
    assert len(agent3.calls) == 1
    assert response.overall_status == OrchestrationStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_agent3_failure_exception_and_empty_queries_with_errors():
    # Case 1: Agent 3 raises exception — upstream Agent 1 and Agent 2 outputs stay intact
    a1_out = _agent1_output()
    a2_out = _agent2_output()
    orch_exc = LangGraphAgentOrchestrator(
        agent1_runner=FakeAgent1(output=a1_out),
        agent2_agent=FakeAgent2(output=a2_out),
        agent3_agent=FakeAgent3(error=RuntimeError("token=secret-a3")),
    )
    res_exc = await orch_exc.run(_submission())

    assert res_exc.agent1.status == AgentStatus.SUCCEEDED
    assert res_exc.agent1.output is a1_out
    assert res_exc.agent2.status == AgentStatus.SUCCEEDED
    assert res_exc.agent2.output is a2_out
    assert res_exc.agent3.status == AgentStatus.FAILED
    assert res_exc.agent3.output is None
    assert "secret-a3" not in res_exc.agent3.errors[0].message
    assert res_exc.overall_status == OrchestrationStatus.PARTIAL

    # Case 2: Agent 3 returns zero queries used + provider errors — upstream outputs stay intact
    a1_out_2 = _agent1_output()
    a2_out_2 = _agent2_output()
    failed_report = CompetitorReport(
        idea="",
        competitors=[],
        search_queries_used=[],
        errors=["raw provider secret=do-not-expose"],
        evidence_status="insufficient",
    )
    orch_err = LangGraphAgentOrchestrator(
        agent1_runner=FakeAgent1(output=a1_out_2),
        agent2_agent=FakeAgent2(output=a2_out_2),
        agent3_agent=FakeAgent3(report=failed_report),
    )
    res_err = await orch_err.run(_submission())

    assert res_err.agent1.status == AgentStatus.SUCCEEDED
    assert res_err.agent1.output is a1_out_2
    assert res_err.agent2.status == AgentStatus.SUCCEEDED
    assert res_err.agent2.output is a2_out_2
    assert res_err.agent3.status == AgentStatus.FAILED
    assert res_err.agent3.output is not None
    assert res_err.agent3.output.errors == [
        "Some competitor research operations failed; available results are retained."
    ]
    assert "do-not-expose" not in str(res_err.model_dump())
    assert res_err.agent3.errors[0].code == "agent_execution_failed"
    assert res_err.overall_status == OrchestrationStatus.PARTIAL


@pytest.mark.asyncio
async def test_agent3_insufficient_evidence_remains_succeeded_and_separate():
    a1_partial = _agent1_output(Agent1OverallStatus.PARTIAL_SUCCESS)
    a2_partial = _agent2_output(MarketAnalysisStatus.PARTIAL)
    a3_insufficient = CompetitorReport(
        idea="",
        competitors=[],
        search_queries_used=["inventory app competitors in India"],
        errors=["secret=hidden-partial-query-error"],
        evidence_status="insufficient",
        unavailable_information=["competitor_profiles", "market_gaps"],
    )
    orchestrator = LangGraphAgentOrchestrator(
        agent1_runner=FakeAgent1(output=a1_partial),
        agent2_agent=FakeAgent2(output=a2_partial),
        agent3_agent=FakeAgent3(report=a3_insufficient),
    )

    response = await orchestrator.run(_submission())

    # Execution statuses are strictly lifecycle values; evidence quality stays inside outputs.
    assert response.agent1.status == AgentStatus.SUCCEEDED
    assert (
        response.agent1.output.execution_metadata.overall_status
        == Agent1OverallStatus.PARTIAL_SUCCESS
    )
    assert response.agent2.status == AgentStatus.SUCCEEDED
    assert response.agent2.output.status == MarketAnalysisStatus.PARTIAL
    assert response.agent3.status == AgentStatus.SUCCEEDED
    assert response.agent3.output.evidence_status == "insufficient"
    assert response.agent3.output.errors == [
        "Some competitor research operations failed; available results are retained."
    ]
    assert "hidden-partial-query-error" not in str(response.model_dump())
    assert response.overall_status == OrchestrationStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_sync_agents_run_off_event_loop_and_agent3_runs_async_on_loop():
    loop_thread_id = threading.get_ident()
    agent1 = FakeAgent1()
    agent2 = FakeAgent2()
    agent3 = FakeAgent3()

    orchestrator = LangGraphAgentOrchestrator(
        agent1_runner=agent1,
        agent2_agent=agent2,
        agent3_agent=agent3,
    )
    response = await orchestrator.run(_submission())

    assert response.overall_status == OrchestrationStatus.SUCCEEDED
    assert agent1.thread_id is not None and agent1.thread_id != loop_thread_id
    assert agent2.thread_id is not None and agent2.thread_id != loop_thread_id
    assert agent3.ran_on_event_loop is True
    assert agent3.thread_id == loop_thread_id


@pytest.mark.asyncio
async def test_shadow_langgraph_matches_sequential_orchestrator_across_scenarios():
    scenarios = [
        ("all_succeed", FakeAgent1, FakeAgent2, FakeAgent3),
        (
            "agent1_fails",
            lambda: FakeAgent1(error=RuntimeError("boom-a1")),
            FakeAgent2,
            FakeAgent3,
        ),
        (
            "agent2_fails_status",
            FakeAgent1,
            lambda: FakeAgent2(output=_agent2_output(MarketAnalysisStatus.FAILED)),
            FakeAgent3,
        ),
        (
            "agent3_fails_exception",
            FakeAgent1,
            FakeAgent2,
            lambda: FakeAgent3(error=TimeoutError("timed out")),
        ),
    ]
    submission = _submission(target_customer=None)

    for _name, a1_factory, a2_factory, a3_factory in scenarios:
        seq = SequentialAgentOrchestrator(
            agent1_runner=a1_factory(),
            agent2_agent=a2_factory(),
            agent3_agent=a3_factory(),
        )
        lg = LangGraphAgentOrchestrator(
            agent1_runner=a1_factory(),
            agent2_agent=a2_factory(),
            agent3_agent=a3_factory(),
        )
        seq_res = await seq.run(submission)
        lg_res = await lg.run(submission)
        assert _strip_error_timestamps(lg_res) == _strip_error_timestamps(seq_res)


@pytest.mark.asyncio
async def test_clamps_long_hints_and_handles_malformed_hints_in_graph():
    long_output = _agent1_output(
        industry="Retail technology " * 15,
        business_model="B2B SaaS subscription " * 12,
    )
    agent2 = FakeAgent2()
    res_long = await LangGraphAgentOrchestrator(
        agent1_runner=FakeAgent1(output=long_output),
        agent2_agent=agent2,
        agent3_agent=FakeAgent3(),
    ).run(_submission())

    assert res_long.overall_status == OrchestrationStatus.SUCCEEDED
    assert len(agent2.calls[0].industry_hint) <= 160
    assert len(agent2.calls[0].business_model_hint) <= 160

    base = _agent1_output()
    malformed_brief = base.idea_brief.model_construct(
        problem=base.idea_brief.problem,
        solution=base.idea_brief.solution,
        target_customers=base.idea_brief.target_customers,
        industry={"bad": "type"},
        business_model=123,
        target_geography=base.idea_brief.target_geography,
        missing_information=[],
        assumptions=[],
    )
    malformed_output = base.model_copy(update={"idea_brief": malformed_brief})
    agent3 = FakeAgent3()
    res_bad = await LangGraphAgentOrchestrator(
        agent1_runner=FakeAgent1(output=malformed_output),
        agent2_agent=FakeAgent2(),
        agent3_agent=agent3,
    ).run(_submission())

    assert res_bad.agent1.status == AgentStatus.SUCCEEDED
    assert res_bad.agent2.status == AgentStatus.FAILED
    assert res_bad.agent3.status == AgentStatus.SKIPPED
    assert res_bad.overall_status == OrchestrationStatus.PARTIAL
    assert not agent3.calls


def test_production_endpoint_remains_wired_to_sequential_orchestrator():
    import inspect

    from app.main import get_sequential_agent_orchestrator, run_sequential_orchestration

    source = inspect.getsource(get_sequential_agent_orchestrator)
    assert "SequentialAgentOrchestrator(" in source
    assert "LangGraphAgentOrchestrator" not in source
    assert "SequentialAgentOrchestrator" in inspect.getsource(run_sequential_orchestration)
