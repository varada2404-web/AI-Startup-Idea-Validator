"""
SWOT and Risk Analysis Agent (Milestone 3)
-------------------------------------------
Part of: AI-Based Startup Idea Validator with Market Analysis Assistance
Author: Varada

Consumes CompetitorReport and MarketAnalysisResponse to produce a structured
SWOT analysis and risk register for the startup idea.

Works in both demo mode (rule-based) and live mode (with LLM provider).
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from app.agents.swot_risk.schemas import RiskItem, SWOTReport

if TYPE_CHECKING:
    from app.agents.competitor_analysis.schemas import CompetitorReport
    from app.agents.market_analysis.schemas import MarketAnalysisResponse

# ---------------------------------------------------------------------------
# Search query templates for standalone mode (no prior agent output)
# ---------------------------------------------------------------------------

SWOT_QUERY_TEMPLATES: list[tuple[str, str]] = [
    ("{idea} competitive advantages and unique strengths {year}", "direct_competitors"),
    ("{idea} market opportunities and growth drivers", "alternatives"),
    ("{idea} risks challenges and regulatory barriers", "negative_evidence"),
    ("{idea} market threats and competitive pressure", "direct_competitors"),
]


def _build_queries(idea: str) -> list[tuple[str, str]]:
    year = str(datetime.now().year)
    return [
        (template.format(idea=idea, year=year), category)
        for template, category in SWOT_QUERY_TEMPLATES
    ]


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class SWOTRiskAgent:
    """
    Produces a SWOT analysis and risk register for a startup idea.

    Can be used in two ways:
    1. Standalone — provide a search_provider, agent runs its own searches.
    2. Pipeline — pass competitor_report and market_report from prior agents.

    Usage (pipeline):
        agent = SWOTRiskAgent()
        report = await agent.run(
            idea="AI resume screener",
            competitor_report=competitor_report,
            market_report=market_report,
        )

    Usage (standalone):
        agent = SWOTRiskAgent(search_provider=provider)
        report = await agent.run(idea="AI resume screener")
    """

    def __init__(self, search_provider=None) -> None:  # noqa: ANN001
        self._provider = search_provider

    async def run(
        self,
        idea: str,
        competitor_report: CompetitorReport | None = None,
        market_report: MarketAnalysisResponse | None = None,
    ) -> SWOTReport:
        """
        Run SWOT and risk analysis for the given startup idea.

        Args:
            idea: Plain-text startup idea description.
            competitor_report: Optional output from CompetitorDiscoveryAgent.
            market_report: Optional output from MarketAnalysisAgent.

        Returns:
            SWOTReport with strengths, weaknesses, opportunities, threats, and risks.
        """
        errors: list[str] = []
        raw_results: list = []

        # If no prior agent output, run standalone searches
        if competitor_report is None and market_report is None and self._provider is not None:
            queries = _build_queries(idea)
            for query_str, category in queries:
                try:
                    results = await self._provider.search(
                        query=query_str,
                        category=category,  # type: ignore[arg-type]
                        round_number=1,
                    )
                    raw_results.extend(results)
                except Exception:  # noqa: BLE001
                    errors.append(
                        f"Search failed for '{query_str}': search provider request failed."
                    )

        strengths = _extract_strengths(idea, competitor_report, market_report, raw_results)
        weaknesses = _extract_weaknesses(competitor_report, raw_results)
        opportunities = _extract_opportunities(market_report, competitor_report)
        threats = _extract_threats(competitor_report, raw_results)
        risks = _build_risks(weaknesses, threats)
        summary = _build_summary(idea, strengths, weaknesses, opportunities, threats)

        return SWOTReport(
            idea=idea,
            strengths=strengths,
            weaknesses=weaknesses,
            opportunities=opportunities,
            threats=threats,
            risks=risks,
            summary=summary,
            errors=errors,
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _extract_strengths(
    idea: str,
    competitor_report: CompetitorReport | None,
    market_report: MarketAnalysisResponse | None,
    raw_results: list,
) -> list[str]:
    strengths: list[str] = []

    # From market report — growth and demand signals
    if market_report is not None:
        for signal in market_report.customer_analysis.demand_signals[:2]:
            strengths.append(f"Strong demand: {signal.signal}")
        if market_report.market_growth.cagr:
            strengths.append(
                f"Growing market with {market_report.market_growth.cagr}% CAGR"
            )

    # From competitor report — gaps are strengths for the new entrant
    if competitor_report is not None:
        for gap in competitor_report.gap_analysis[:2]:
            strengths.append(f"Opportunity from competitor gap: {gap}")

    # Fallback from raw search results
    if not strengths:
        keywords = ["advantage", "unique", "innovative", "first", "leading"]
        for result in raw_results:
            text = result.text or ""
            for sentence in text.split("."):
                if any(kw in sentence.lower() for kw in keywords):
                    strengths.append(sentence.strip())
                    break
            if len(strengths) >= 3:
                break

    if not strengths:
        strengths.append(f"Addresses a real problem in the {idea} space")

    return strengths[:5]


def _extract_weaknesses(
    competitor_report: CompetitorReport | None,
    raw_results: list,
) -> list[str]:
    weaknesses: list[str] = []

    if competitor_report is not None:
        for competitor in competitor_report.competitors[:3]:
            for weakness in competitor.weaknesses[:1]:
                weaknesses.append(f"Must overcome: {weakness}")

    if not weaknesses:
        keywords = ["expensive", "difficult", "lack", "limited", "poor", "missing"]
        for result in raw_results:
            text = result.text or ""
            for sentence in text.split("."):
                if any(kw in sentence.lower() for kw in keywords):
                    weaknesses.append(sentence.strip())
                    break
            if len(weaknesses) >= 3:
                break

    if not weaknesses:
        weaknesses.append("Unproven market fit — requires validation")
        weaknesses.append("High customer acquisition cost in competitive market")

    return weaknesses[:5]


def _extract_opportunities(
    market_report: MarketAnalysisResponse | None,
    competitor_report: CompetitorReport | None,
) -> list[str]:
    opportunities: list[str] = []

    if market_report is not None:
        for opp in market_report.industry_opportunities[:3]:
            opportunities.append(opp.title)
        for geo in market_report.geographic_opportunities[:2]:
            opportunities.append(f"Geographic expansion: {geo.geography} — {geo.rationale}")

    if competitor_report is not None:
        for gap in competitor_report.gap_analysis[:2]:
            opportunities.append(f"Market gap: {gap}")

    if not opportunities:
        opportunities.append("Growing demand for AI-powered solutions")
        opportunities.append("Underserved customer segments in existing market")

    return opportunities[:5]


def _extract_threats(
    competitor_report: CompetitorReport | None,
    raw_results: list,
) -> list[str]:
    threats: list[str] = []

    if competitor_report is not None and competitor_report.competitors:
        names = ", ".join(c.name for c in competitor_report.competitors[:3])
        threats.append(f"Established competitors: {names}")

    keywords = ["regulation", "risk", "barrier", "threat", "competition", "disruption"]
    for result in raw_results:
        if result.category == "negative_evidence":
            text = result.text or ""
            for sentence in text.split("."):
                if any(kw in sentence.lower() for kw in keywords):
                    threats.append(sentence.strip())
                    break
            if len(threats) >= 4:
                break

    if not threats:
        threats.append("Risk of larger players entering the market")
        threats.append("Regulatory changes affecting AI and data privacy")

    return threats[:5]


def _build_risks(weaknesses: list[str], threats: list[str]) -> list[RiskItem]:
    risks: list[RiskItem] = []

    for threat in threats[:3]:
        risks.append(RiskItem(
            title="Market Threat",
            description=threat,
            severity="high",
            mitigation="Build strong differentiation and customer loyalty early.",
        ))

    for weakness in weaknesses[:2]:
        risks.append(RiskItem(
            title="Operational Risk",
            description=weakness,
            severity="medium",
            mitigation="Address through targeted product improvements and partnerships.",
        ))

    return risks


def _build_summary(
    idea: str,
    strengths: list[str],
    weaknesses: list[str],
    opportunities: list[str],
    threats: list[str],
) -> str:
    return (
        f"SWOT analysis for '{idea}': "
        f"{len(strengths)} strengths, {len(weaknesses)} weaknesses, "
        f"{len(opportunities)} opportunities, {len(threats)} threats identified. "
        f"Key strength: {strengths[0] if strengths else 'N/A'}. "
        f"Key threat: {threats[0] if threats else 'N/A'}."
    )
