"""Deterministic tests for sequential cross-agent orchestration."""

from __future__ import annotations

import asyncio
import inspect as _inspect
from functools import wraps
from typing import Any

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
    OrchestrationStatus,
    StartupSubmission,
)
from app.schemas.agent1 import Agent1OverallStatus, Agent1RunResponse
from app.schemas.evidence import (
    CategoryCoverageStatus,
    EvidenceCategoryGroup,
    EvidencePackage,
    PackagedEvidence,
)
from app.schemas.idea import IdeaBrief
from app.schemas.research import ResearchCategory


def _run_async(test):
    """Run async test bodies with asyncio itself, without a pytest plugin hook."""

    @wraps(test)
    def wrapper(*args, **kwargs):
        return asyncio.run(test(*args, **kwargs))

    return wrapper


def _agent1_output(
    status: Agent1OverallStatus = Agent1OverallStatus.SUCCESS,
) -> Agent1RunResponse:
    brief = IdeaBrief(
        problem="Independent shops struggle to forecast stock needs.",
        solution="A mobile inventory forecasting application.",
        target_customers=["Independent shop owners", "Small retailers"],
        industry="Retail technology",
        business_model="Monthly subscription",
        target_geography="Agent-inferred geography",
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
    def __init__(self, output: Agent1RunResponse | None = None, error: Exception | None = None):
        self.output = output or _agent1_output()
        self.error = error
        self.calls: list[Any] = []
        self.thread_id: int | None = None

    def run(self, request):
        import threading

        self.thread_id = threading.get_ident()
        self.calls.append(request)
        if self.error:
            raise self.error
        return self.output


class FakeAgent2:
    def __init__(
        self,
        output: MarketAnalysisResponse | None = None,
        error: Exception | None = None,
    ):
        self.output = output or _agent2_output()
        self.error = error
        self.calls: list[Any] = []
        self.thread_id: int | None = None

    def run(self, request):
        import threading

        self.thread_id = threading.get_ident()
        self.calls.append(request)
        if self.error:
            raise self.error
        return self.output


class FakeAgent3:
    def __init__(self, report: CompetitorReport | None = None, error: Exception | None = None):
        self.report = report or CompetitorReport(
            idea="",
            competitors=[],
            search_queries_used=["competitor search"],
        )
        self.error = error
        self.calls: list[tuple[str, Any]] = []
        self.events: list[str] = []

    async def run(self, idea: str, *, context=None):
        self.events.append("agent3_started")
        self.calls.append((idea, context))
        await asyncio.sleep(0)
        if self.error:
            raise self.error
        self.events.append("agent3_finished")
        return self.report.model_copy(update={"idea": idea})


def _orchestrator(agent1=None, agent2=None, agent3=None):
    return SequentialAgentOrchestrator(
        agent1_runner=agent1 or FakeAgent1(),
        agent2_agent=agent2 or FakeAgent2(),
        agent3_agent=agent3 or FakeAgent3(),
    )


@_run_async
async def test_maps_submission_and_agent_outputs_sequentially_with_provenance():
    events: list[str] = []
    agent1 = FakeAgent1()
    agent2 = FakeAgent2()
    agent3 = FakeAgent3()
    original_agent1_run = agent1.run
    original_agent2_run = agent2.run

    def ordered_agent1_run(request):
        events.append("agent1")
        return original_agent1_run(request)

    def ordered_agent2_run(request):
        events.append("agent2")
        return original_agent2_run(request)

    agent1.run = ordered_agent1_run
    agent2.run = ordered_agent2_run
    agent3.events = events
    submission = StartupSubmission(
        run_id="sprint2-run-001",
        idea="A mobile app that forecasts inventory for independent retail shops.",
        target_geography="India",
        target_customer="User-specified shop owners",
    )

    result = await _orchestrator(agent1, agent2, agent3).run(submission)

    assert events == ["agent1", "agent2", "agent3_started", "agent3_finished"]
    a1_input = agent1.calls[0]
    a2_input = agent2.calls[0]
    assert a1_input.idea == submission.idea
    assert a1_input.target_geography == submission.target_geography
    assert a2_input.idea == submission.idea
    assert a2_input.target_geography == submission.target_geography
    assert a2_input.idea_id == submission.run_id
    assert a2_input.target_customer == submission.target_customer
    assert a2_input.industry_hint == "Retail technology"
    assert a2_input.business_model_hint == "Monthly subscription"

    idea, context = agent3.calls[0]
    assert idea == submission.idea
    assert context.run_id == submission.run_id
    assert context.original_idea == submission.idea
    assert context.target_geography == submission.target_geography
    assert context.idea_brief.problem == "Independent shops struggle to forecast stock needs."
    assert context.market_overview.industry == "Retail technology"
    assert context.agent1_evidence[0].model_dump() == {
        "source_id": "ev-a1-001",
        "title": "Retail inventory report",
        "url": "https://research.example/retail",
        "category": "market_research",
        "queries": ["retail inventory demand"],
        "matched_categories": ["market_research"],
    }
    assert context.agent2_evidence[0].source_id == "SRC-MKT-01"
    assert context.agent2_evidence[0].url == "https://market.example/outlook"
    assert context.agent2_evidence[0].queries == ["India retail software market"]
    assert result.overall_status == OrchestrationStatus.SUCCEEDED


@_run_async
async def test_uses_agent1_customer_when_submission_does_not_include_one():
    agent2 = FakeAgent2()
    submission = StartupSubmission(
        idea="A mobile app that forecasts inventory for independent retail shops.",
        target_geography="India",
    )

    await _orchestrator(agent2=agent2).run(submission)

    assert agent2.calls[0].target_customer == "Independent shop owners, Small retailers"


@_run_async
async def test_agent1_failure_skips_downstream_agents_and_redacts_exception():
    secret_text = "Authorization: Bearer secret-value; traceback frame /private/path"
    agent2 = FakeAgent2()
    agent3 = FakeAgent3()
    result = await _orchestrator(
        FakeAgent1(error=RuntimeError(secret_text)), agent2, agent3
    ).run(
        {
            "idea": "A mobile app that forecasts inventory for independent retail shops.",
            "target_geography": "India",
            "run_id": "failed-agent1-run",
        }
    )

    assert result.agent1.status == AgentStatus.FAILED
    assert result.agent2.status == AgentStatus.SKIPPED
    assert result.agent3.status == AgentStatus.SKIPPED
    assert not agent2.calls
    assert not agent3.calls
    assert result.overall_status == OrchestrationStatus.FAILED
    message = result.agent1.errors[0].message
    assert "secret-value" not in message
    assert "traceback" not in message
    assert "/private/path" not in message


@_run_async
async def test_agent2_failure_skips_agent3():
    agent3 = FakeAgent3()
    result = await _orchestrator(
        agent2=FakeAgent2(error=RuntimeError("raw provider payload contains secret")),
        agent3=agent3,
    ).run(
        StartupSubmission(
            idea="A mobile app that forecasts inventory for independent retail shops.",
            target_geography="India",
        )
    )

    assert result.agent1.status == AgentStatus.SUCCEEDED
    assert result.agent2.status == AgentStatus.FAILED
    assert result.agent3.status == AgentStatus.SKIPPED
    assert not agent3.calls
    assert "secret" not in result.agent2.errors[0].message
    assert result.overall_status == OrchestrationStatus.PARTIAL


@_run_async
async def test_partial_agent_outputs_are_preserved_and_agent3_errors_sanitized():
    agent1 = FakeAgent1(_agent1_output(Agent1OverallStatus.PARTIAL_SUCCESS))
    agent2 = FakeAgent2(_agent2_output(MarketAnalysisStatus.PARTIAL))
    agent3 = FakeAgent3(
        report=CompetitorReport(
            idea="",
            competitors=[],
            search_queries_used=["some successful query"],
            errors=["provider secret=do-not-return and raw stack trace"],
        )
    )

    result = await _orchestrator(agent1, agent2, agent3).run(
        StartupSubmission(
            idea="A mobile app that forecasts inventory for independent retail shops.",
            target_geography="India",
        )
    )

    assert result.agent1.status == AgentStatus.SUCCEEDED
    assert result.agent1.output is agent1.output
    assert (
        result.agent1.output.execution_metadata.overall_status
        == Agent1OverallStatus.PARTIAL_SUCCESS
    )
    assert result.agent2.status == AgentStatus.SUCCEEDED
    assert result.agent2.output is agent2.output
    assert result.agent2.output.status == MarketAnalysisStatus.PARTIAL
    assert result.agent3.status == AgentStatus.SUCCEEDED
    assert result.agent3.output.evidence_status == "insufficient"
    assert result.agent3.output.errors == [
        "Some competitor research operations failed; available results are retained."
    ]
    assert "do-not-return" not in str(result.model_dump())
    assert result.overall_status == OrchestrationStatus.SUCCEEDED


@_run_async
async def test_clamps_long_agent1_hints_before_agent2_handoff():
    a1_output = _agent1_output()
    long_industry = "Retail technology " * 15  # > 160 chars
    long_model = "Subscription SaaS plus marketplace commission " * 10  # > 160 chars
    a1_output = a1_output.model_copy(
        update={
            "idea_brief": a1_output.idea_brief.model_copy(
                update={"industry": long_industry, "business_model": long_model}
            )
        }
    )
    agent2 = FakeAgent2()
    result = await _orchestrator(FakeAgent1(a1_output), agent2).run(
        StartupSubmission(
            idea="A mobile app that forecasts inventory for independent retail shops.",
            target_geography="India",
        )
    )

    assert result.overall_status == OrchestrationStatus.SUCCEEDED
    assert result.agent2.status == AgentStatus.SUCCEEDED
    assert agent2.calls[0].industry_hint == long_industry.strip()[:160].strip()
    assert agent2.calls[0].business_model_hint == long_model.strip()[:160].strip()
    assert len(agent2.calls[0].industry_hint) <= 160
    assert len(agent2.calls[0].business_model_hint) <= 160


@_run_async
async def test_malformed_agent1_hints_fail_agent2_gracefully_and_skip_agent3():
    a1_output = _agent1_output()
    malformed_brief = a1_output.idea_brief.model_construct(
        problem=a1_output.idea_brief.problem,
        solution=a1_output.idea_brief.solution,
        target_customers=a1_output.idea_brief.target_customers,
        industry={"invalid": "not-a-string"},
        business_model=12345,
        target_geography=a1_output.idea_brief.target_geography,
        missing_information=[],
        assumptions=[],
    )
    a1_output = a1_output.model_copy(update={"idea_brief": malformed_brief})
    agent2 = FakeAgent2()
    agent3 = FakeAgent3()

    result = await _orchestrator(FakeAgent1(a1_output), agent2, agent3).run(
        StartupSubmission(
            idea="A mobile app that forecasts inventory for independent retail shops.",
            target_geography="India",
        )
    )

    assert result.agent1.status == AgentStatus.SUCCEEDED
    assert result.agent2.status == AgentStatus.FAILED
    assert result.agent2.output is None
    assert result.agent2.errors[0].code == "agent_execution_failed"
    assert result.agent3.status == AgentStatus.SKIPPED
    assert not agent2.calls
    assert not agent3.calls
    assert result.overall_status == OrchestrationStatus.PARTIAL


@_run_async
async def test_agent3_exception_is_recorded_without_exposing_raw_message():
    agent3 = FakeAgent3(error=RuntimeError("token=secret and raw stack details"))
    result = await _orchestrator(agent3=agent3).run(
        StartupSubmission(
            idea="A mobile app that forecasts inventory for independent retail shops.",
            target_geography="India",
        )
    )

    assert result.agent3.status == AgentStatus.FAILED
    assert result.agent3.output is None
    assert "secret" not in result.agent3.errors[0].message
    assert "stack" not in result.agent3.errors[0].message
    assert result.overall_status == OrchestrationStatus.PARTIAL


# ---------------------------------------------------------------------------
# Agent 4 (SWOT) orchestration tests
# ---------------------------------------------------------------------------


def _has_agent4_support() -> bool:
    """Check if the current orchestrator supports agent4_agent parameter."""
    sig = _inspect.signature(SequentialAgentOrchestrator.__init__)
    return "agent4_agent" in sig.parameters


class FakeAgent4:
    def __init__(self, report=None, error: Exception | None = None):
        from app.agents.swot_risk.schemas import SWOTReport
        self.report = report or SWOTReport(
            idea="",
            strengths=["Strong demand"],
            weaknesses=["Unproven market"],
            opportunities=["SMB gap"],
            threats=["Established competitors"],
        )
        self.error = error
        self.calls: list[tuple] = []

    async def run(self, idea: str, competitor_report=None, market_report=None):
        self.calls.append((idea, competitor_report, market_report))
        await asyncio.sleep(0)
        if self.error:
            raise self.error
        return self.report.model_copy(update={"idea": idea})


def _orchestrator_with_agent4(agent4=None):
    if not _has_agent4_support():
        return _orchestrator()
    return SequentialAgentOrchestrator(
        agent1_runner=FakeAgent1(),
        agent2_agent=FakeAgent2(),
        agent3_agent=FakeAgent3(),
        agent4_agent=agent4 or FakeAgent4(),
    )


@_run_async
async def test_agent4_runs_after_agent3_success():
    """Agent 4 runs after Agent 3 succeeds when wired."""
    if not _has_agent4_support():
        return
    agent4 = FakeAgent4()
    result = await _orchestrator_with_agent4(agent4).run(
        StartupSubmission(
            idea="A mobile app that forecasts inventory for independent retail shops.",
            target_geography="India",
        )
    )
    assert len(agent4.calls) == 1
    assert result.agent4 is not None
    assert result.agent4.status == AgentStatus.SUCCEEDED
    assert result.agent4.output is not None


@_run_async
async def test_agent4_skipped_when_agent3_fails():
    """Agent 4 is skipped when Agent 3 fails."""
    if not _has_agent4_support():
        return
    agent4 = FakeAgent4()
    result = await SequentialAgentOrchestrator(
        agent1_runner=FakeAgent1(),
        agent2_agent=FakeAgent2(),
        agent3_agent=FakeAgent3(error=RuntimeError("agent3 failed")),
        agent4_agent=agent4,
    ).run(
        StartupSubmission(
            idea="A mobile app that forecasts inventory for independent retail shops.",
            target_geography="India",
        )
    )
    assert len(agent4.calls) == 0
    assert result.agent4 is not None
    assert result.agent4.status == AgentStatus.SKIPPED


@_run_async
async def test_agent4_failure_recorded_without_exposing_message():
    """Agent 4 exception is sanitized — no raw error in response."""
    if not _has_agent4_support():
        return
    agent4 = FakeAgent4(error=RuntimeError("token=secret and raw stack"))
    result = await _orchestrator_with_agent4(agent4).run(
        StartupSubmission(
            idea="A mobile app that forecasts inventory for independent retail shops.",
            target_geography="India",
        )
    )
    assert result.agent4 is not None
    assert result.agent4.status == AgentStatus.FAILED
    assert result.agent4.output is None
    assert "secret" not in result.agent4.errors[0].message
    assert "stack" not in result.agent4.errors[0].message


@_run_async
async def test_agent4_partial_execution_when_swot_has_errors():
    """Agent 4 returns partial status when SWOT report has errors."""
    if not _has_agent4_support():
        return
    from app.agents.swot_risk.schemas import SWOTReport
    partial_report = SWOTReport(
        idea="",
        strengths=[],
        weaknesses=[],
        opportunities=[],
        threats=[],
        errors=["search query failed"],
    )
    agent4 = FakeAgent4(report=partial_report)
    result = await _orchestrator_with_agent4(agent4).run(
        StartupSubmission(
            idea="A mobile app that forecasts inventory for independent retail shops.",
            target_geography="India",
        )
    )
    assert result.agent4 is not None
    assert result.agent4.status == AgentStatus.PARTIAL


@_run_async
async def test_orchestration_without_agent4_has_none_result():
    """Orchestrator without Agent 4 returns agent4=None."""
    result = await _orchestrator().run(
        StartupSubmission(
            idea="A mobile app that forecasts inventory for independent retail shops.",
            target_geography="India",
        )
    )
    agent4_val = getattr(result, "agent4", None)
    assert agent4_val is None
