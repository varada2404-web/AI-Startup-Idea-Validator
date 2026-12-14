"""
Automated tests for SWOT and Risk Analysis Agent (Milestone 3)
---------------------------------------------------------------
Run with:  pytest backend/tests/agents/test_swot_agent.py -v
"""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.agents.swot_risk import SWOTRiskAgent
from app.agents.swot_risk.schemas import SWOTReport
from app.providers.search.base import SearchResult

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_result(
    url: str = "https://example.com",
    domain: str = "example.com",
    title: str = "Example",
    text: str = "Some relevant text about the market.",
    category: str = "direct_competitors",
) -> SearchResult:
    return SearchResult(
        url=url,
        domain=domain,
        title=title,
        query="test query",
        category=category,  # type: ignore[arg-type]
        text=text,
        retrieved_at=datetime.now(UTC),
        simulated=False,
    )


@pytest.fixture
def mock_provider():
    provider = MagicMock()
    provider.search = AsyncMock(return_value=[
        _make_result(
            url="https://workday.com",
            domain="workday.com",
            title="Workday",
            text="Workday is expensive and difficult to integrate for small businesses.",
            category="negative_evidence",
        ),
        _make_result(
            url="https://greenhouse.io",
            domain="greenhouse.io",
            title="Greenhouse",
            text="Greenhouse provides structured hiring with limited AI features.",
            category="direct_competitors",
        ),
    ])
    return provider


@pytest.fixture
def agent(mock_provider):
    return SWOTRiskAgent(search_provider=mock_provider)


@pytest.fixture
def agent_no_provider():
    return SWOTRiskAgent()


@pytest.fixture
def mock_competitor_report():
    from app.agents.competitor_analysis.schemas import (
        CompetitorProfile,
        CompetitorReport,
        EvidenceClaim,
        EvidenceSource,
        SourceExcerpt,
    )

    workday_text = "Workday provides enterprise HR and recruiting software."
    workday_weak_text = "Workday is cited as too expensive for smaller teams."
    greenhouse_text = "Greenhouse provides applicant tracking software for hiring teams."
    greenhouse_weak_text = "Greenhouse has limited built-in AI screening features."
    gap_text = "No affordable AI screening for SMBs and poor integration options."

    sources = [
        EvidenceSource(
            source_id="src_workday",
            url="https://workday.com",
            title="Workday overview",
            text=workday_text,
        ),
        EvidenceSource(
            source_id="src_workday_weak",
            url="https://reviews.example/workday",
            title="Workday review",
            text=workday_weak_text,
        ),
        EvidenceSource(
            source_id="src_greenhouse",
            url="https://greenhouse.io",
            title="Greenhouse overview",
            text=greenhouse_text,
        ),
        EvidenceSource(
            source_id="src_greenhouse_weak",
            url="https://reviews.example/greenhouse",
            title="Greenhouse review",
            text=greenhouse_weak_text,
        ),
        EvidenceSource(
            source_id="src_gap",
            url="https://reviews.example/smb-gap",
            title="SMB hiring gap",
            text=gap_text,
        ),
    ]

    def _claim(field: str, source: EvidenceSource) -> EvidenceClaim:
        return EvidenceClaim(
            field=field,  # type: ignore[arg-type]
            text=source.text,
            claim_type="source_attributed",
            source_ids=[source.source_id],
            source_excerpts=[
                SourceExcerpt(
                    source_id=source.source_id,
                    excerpt=source.text,
                    source_url=source.url,
                    source_title=source.title,
                )
            ],
        )

    gap_claim = _claim("market_gap", sources[4])
    return CompetitorReport(
        idea="AI resume screener",
        competitors=[
            CompetitorProfile(
                name="Workday",
                url=sources[0].url,
                domain="workday.com",
                source_urls=[sources[0].url, sources[1].url],
                source_ids=[sources[0].source_id, sources[1].source_id],
                offerings=[f'Source excerpt [{sources[0].source_id}]: "{workday_text}"'],
                weaknesses=[f'Source excerpt [{sources[1].source_id}]: "{workday_weak_text}"'],
                claims=[
                    _claim("competitor_identity", sources[0]),
                    _claim("offering", sources[0]),
                    _claim("weakness", sources[1]),
                ],
            ),
            CompetitorProfile(
                name="Greenhouse",
                url=sources[2].url,
                domain="greenhouse.io",
                source_urls=[sources[2].url, sources[3].url],
                source_ids=[sources[2].source_id, sources[3].source_id],
                offerings=[f'Source excerpt [{sources[2].source_id}]: "{greenhouse_text}"'],
                weaknesses=[f'Source excerpt [{sources[3].source_id}]: "{greenhouse_weak_text}"'],
                claims=[
                    _claim("competitor_identity", sources[2]),
                    _claim("offering", sources[2]),
                    _claim("weakness", sources[3]),
                ],
            ),
        ],
        gap_analysis=[f'Source excerpt [{sources[4].source_id}]: "{gap_text}"'],
        market_gap_claims=[gap_claim],
        sources=sources,
        evidence_status="partial",
    )


@pytest.fixture
def mock_market_report():
    report = MagicMock()
    report.customer_analysis = MagicMock()
    report.customer_analysis.demand_signals = [
        MagicMock(signal="High demand from HR teams"),
    ]
    report.customer_analysis.pain_points = []
    report.market_growth = MagicMock()
    report.market_growth.cagr = 24.5
    report.industry_opportunities = [
        MagicMock(title="SMB segment underserved"),
        MagicMock(title="AI adoption in HR accelerating"),
    ]
    report.geographic_opportunities = [
        MagicMock(geography="India", rationale="Large talent market"),
    ]
    return report


# ---------------------------------------------------------------------------
# Query template tests
# ---------------------------------------------------------------------------

class TestQueryTemplates:
    def test_no_hardcoded_year_in_templates(self):
        from app.agents.swot_risk.agent import SWOT_QUERY_TEMPLATES
        for template, _ in SWOT_QUERY_TEMPLATES:
            assert "2024" not in template
            assert "2023" not in template

    def test_dynamic_year_injected(self):
        from datetime import datetime

        from app.agents.swot_risk.agent import _build_queries
        current_year = str(datetime.now().year)
        queries = _build_queries("test idea")
        year_queries = [q for q, _ in queries if current_year in q]
        assert len(year_queries) >= 1

    def test_queries_contain_idea(self):
        from app.agents.swot_risk.agent import _build_queries
        idea = "AI resume screener"
        queries = _build_queries(idea)
        for query, _ in queries:
            assert idea in query


# ---------------------------------------------------------------------------
# Agent run — standalone (with search provider)
# ---------------------------------------------------------------------------

class TestStandaloneRun:
    @pytest.mark.asyncio
    async def test_run_returns_swot_report(self, agent):
        report = await agent.run("AI resume screener")
        assert isinstance(report, SWOTReport)

    @pytest.mark.asyncio
    async def test_report_contains_idea(self, agent):
        report = await agent.run("AI resume screener")
        assert report.idea == "AI resume screener"

    @pytest.mark.asyncio
    async def test_report_has_all_swot_fields(self, agent):
        report = await agent.run("AI resume screener")
        assert isinstance(report.strengths, list)
        assert isinstance(report.weaknesses, list)
        assert isinstance(report.opportunities, list)
        assert isinstance(report.threats, list)

    @pytest.mark.asyncio
    async def test_report_has_risks(self, agent):
        report = await agent.run("AI resume screener")
        assert isinstance(report.risks, list)

    @pytest.mark.asyncio
    async def test_report_has_summary(self, agent):
        report = await agent.run("AI resume screener")
        assert report.summary
        assert "AI resume screener" in report.summary

    @pytest.mark.asyncio
    async def test_no_provider_returns_valid_report(self, agent_no_provider):
        report = await agent_no_provider.run("AI resume screener")
        assert isinstance(report, SWOTReport)
        assert report.strengths
        assert report.weaknesses


# ---------------------------------------------------------------------------
# Agent run — pipeline mode (with prior agent outputs)
# ---------------------------------------------------------------------------

class TestPipelineRun:
    @pytest.mark.asyncio
    async def test_uses_competitor_report_for_gaps(
        self, agent_no_provider, mock_competitor_report
    ):
        report = await agent_no_provider.run(
            "AI resume screener",
            competitor_report=mock_competitor_report,
        )
        gap_text = " ".join(report.strengths + report.opportunities)
        assert "gap" in gap_text.lower() or "SMB" in gap_text or "affordable" in gap_text

    @pytest.mark.asyncio
    async def test_uses_market_report_for_opportunities(
        self, agent_no_provider, mock_market_report
    ):
        report = await agent_no_provider.run(
            "AI resume screener",
            market_report=mock_market_report,
        )
        assert len(report.opportunities) > 0

    @pytest.mark.asyncio
    async def test_pipeline_with_both_reports(
        self, agent_no_provider, mock_competitor_report, mock_market_report
    ):
        report = await agent_no_provider.run(
            "AI resume screener",
            competitor_report=mock_competitor_report,
            market_report=mock_market_report,
        )
        assert len(report.strengths) > 0
        assert len(report.opportunities) > 0
        assert len(report.threats) > 0


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:
    @pytest.mark.asyncio
    async def test_search_failure_captured_in_errors(self, mock_provider):
        mock_provider.search = AsyncMock(side_effect=RuntimeError("network error"))
        agent = SWOTRiskAgent(search_provider=mock_provider)
        report = await agent.run("test idea")
        assert isinstance(report, SWOTReport)
        assert len(report.errors) > 0

    @pytest.mark.asyncio
    async def test_partial_failure_still_returns_report(self, mock_provider):
        call_count = 0

        async def side_effect(query, category, round_number):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("first query failed")
            return []

        mock_provider.search = side_effect
        agent = SWOTRiskAgent(search_provider=mock_provider)
        report = await agent.run("test idea")
        assert isinstance(report, SWOTReport)
        assert len(report.errors) == 1

    @pytest.mark.asyncio
    async def test_empty_results_returns_fallback_swot(self, mock_provider):
        mock_provider.search = AsyncMock(return_value=[])
        agent = SWOTRiskAgent(search_provider=mock_provider)
        report = await agent.run("test idea")
        assert report.strengths
        assert report.weaknesses
        assert report.opportunities
        assert report.threats
