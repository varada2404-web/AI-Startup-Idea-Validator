"""End-to-end orchestration runner for Agent 2 — Market Analysis Agent."""

from __future__ import annotations

from typing import Any

from app.agents.market_analysis.analyzer import MarketEvidenceAnalyzer
from app.agents.market_analysis.evidence_extractor import MarketEvidenceExtractor
from app.agents.market_analysis.market_sizer import MarketSizer
from app.agents.market_analysis.query_planner import MarketQueryPlanner
from app.agents.market_analysis.schemas import (
    ConfidenceLevel,
    EvidenceReliability,
    MarketAnalysisExecutionMetadata,
    MarketAnalysisRequest,
    MarketAnalysisResponse,
    MarketAnalysisStatus,
    MarketEvidenceItem,
    MarketGrowth,
    MarketSearchReport,
    MarketSizeBreakdown,
)
from app.agents.market_analysis.search_executor import MarketSearchExecutor
from app.providers.llm_router import LLMExecutionMetadata, LLMFallbackService
from app.providers.tavily import TavilyProvider


def _dedupe_strings(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def _compute_confidence(
    *,
    evidence: list[MarketEvidenceItem],
    market_size: MarketSizeBreakdown,
    market_growth: MarketGrowth,
    search_degraded: bool,
    llm_degraded: bool,
) -> ConfidenceLevel:
    """Deterministically score overall confidence based on evidence coverage and consistency."""
    if not evidence:
        return ConfidenceLevel.LOW

    high_trust_count = sum(
        1
        for item in evidence
        if item.reliability
        in {EvidenceReliability.OFFICIAL_STATISTICS, EvidenceReliability.INDUSTRY_REPORT}
    )
    has_tam = market_size.tam.value is not None
    has_sam = market_size.sam.value is not None
    has_growth = market_growth.cagr is not None or market_growth.historical_growth_rate is not None
    has_discrepancies = bool(market_size.discrepancies or market_growth.discrepancies)

    score = 0
    if len(evidence) >= 5:
        score += 2
    elif len(evidence) >= 2:
        score += 1

    if high_trust_count >= 2:
        score += 2
    elif high_trust_count >= 1:
        score += 1

    if has_tam:
        score += 2
    if has_sam:
        score += 1
    if has_growth:
        score += 1

    if search_degraded:
        score -= 1
    if llm_degraded:
        score -= 1
    if has_discrepancies:
        score -= 1

    if score >= 6 and not search_degraded and not llm_degraded:
        return ConfidenceLevel.HIGH
    if score >= 3:
        return ConfidenceLevel.MEDIUM
    return ConfidenceLevel.LOW


def _determine_status(
    *,
    search_report: MarketSearchReport,
    evidence: list[MarketEvidenceItem],
    market_size: MarketSizeBreakdown,
    llm_degraded: bool,
    search_degraded: bool,
) -> MarketAnalysisStatus:
    if search_report.successful_queries == 0 and search_report.failed_queries > 0:
        return MarketAnalysisStatus.FAILED
    if search_degraded or llm_degraded or not evidence or market_size.tam.value is None:
        return MarketAnalysisStatus.PARTIAL
    return MarketAnalysisStatus.COMPLETED


class MarketAnalysisRunner:
    """Coordinates the full multi-step research and deterministic sizing workflow for Agent 2."""

    def __init__(
        self,
        *,
        llm_service: LLMFallbackService | None = None,
        tavily_provider: TavilyProvider | None = None,
        query_planner: MarketQueryPlanner | None = None,
        search_executor: MarketSearchExecutor | None = None,
        evidence_extractor: MarketEvidenceExtractor | None = None,
        market_sizer: MarketSizer | None = None,
        analyzer: MarketEvidenceAnalyzer | None = None,
    ) -> None:
        self._llm_service = llm_service
        self._tavily_provider = tavily_provider
        self._query_planner = query_planner or MarketQueryPlanner(llm_service=llm_service)
        self._search_executor = search_executor or MarketSearchExecutor(
            tavily_provider=tavily_provider
        )
        self._evidence_extractor = evidence_extractor or MarketEvidenceExtractor()
        self._market_sizer = market_sizer or MarketSizer()
        self._analyzer = analyzer or MarketEvidenceAnalyzer(llm_service=llm_service)

    def run(self, request: MarketAnalysisRequest | dict[str, Any]) -> MarketAnalysisResponse:
        """Execute Agent 2 end-to-end and return a validated MarketAnalysisResponse."""
        validated_request = (
            request
            if isinstance(request, MarketAnalysisRequest)
            else MarketAnalysisRequest.model_validate(request)
        )

        limitations: list[str] = []
        llm_calls: dict[str, LLMExecutionMetadata] = {}
        llm_degraded = False

        # Step 1: Identify market context
        market_overview, id_meta, id_limitations = self._query_planner.identify_market(
            validated_request
        )
        if id_meta is not None:
            llm_calls["market_identification"] = id_meta
        else:
            llm_degraded = True
        limitations.extend(id_limitations)

        # Step 2: Plan multi-angle market research queries
        query_plan, plan_meta, plan_limitations = self._query_planner.plan_queries(
            validated_request,
            market_overview,
        )
        if plan_meta is not None:
            llm_calls["query_planning"] = plan_meta
        else:
            llm_degraded = True
        limitations.extend(plan_limitations)

        # Step 3: Execute Tavily web searches with graceful failure isolation
        search_report = self._search_executor.execute(
            query_plan,
            max_results_per_query=validated_request.max_results_per_query,
            search_depth=validated_request.search_depth,
        )
        search_degraded = search_report.failed_queries > 0
        if search_report.failed_queries > 0:
            if search_report.successful_queries == 0:
                limitations.append(
                    f"All {search_report.total_queries_executed} executed web search queries "
                    "failed; no external market evidence could be retrieved."
                )
            else:
                limitations.append(
                    f"{search_report.failed_queries} of {search_report.total_queries_executed} "
                    "web search queries failed; market coverage may be incomplete."
                )
            for err in search_report.errors[:3]:
                limitations.append(
                    f"Search failure ({err.category.value}, {err.error_type}): {err.message}"
                )

        # Step 4: Extract structured evidence & numeric facts deterministically
        evidence = self._evidence_extractor.extract(
            search_report,
            target_geography=validated_request.target_geography,
        )

        # Step 5: Perform deterministic Python TAM/SAM/SOM & growth calculations
        market_size = self._market_sizer.estimate_from_evidence(
            evidence,
            target_geography=validated_request.target_geography,
            preferred_currency=validated_request.currency,
            pricing_hint_annual=validated_request.pricing_hint_annual,
        )
        base_growth = self._market_sizer.extract_growth_metrics(evidence)

        limitations.extend(market_size.discrepancies)
        limitations.extend(base_growth.discrepancies)
        for label, est in (
            ("TAM", market_size.tam),
            ("SAM", market_size.sam),
            ("SOM", market_size.som),
        ):
            if est.value is None and est.unavailable_reason:
                limitations.append(f"{label} unavailable: {est.unavailable_reason}")

        # Step 6: Synthesize qualitative insights grounded strictly in retrieved evidence
        synthesis = self._analyzer.analyze(
            request=validated_request,
            market_overview=market_overview,
            evidence=evidence,
            market_size=market_size,
            market_growth=base_growth,
        )
        if synthesis.llm_metadata is not None:
            llm_calls["evidence_analysis"] = synthesis.llm_metadata
        if synthesis.llm_degraded:
            llm_degraded = True
        limitations.extend(synthesis.limitations)

        if evidence:
            if getattr(self._tavily_provider, "is_demo_provider", False):
                limitations.append(
                    "DEMO MODE: Evidence items and source URLs are synthetic local placeholders; "
                    "no live market research was performed and no market conclusions are supported."
                )
            else:
                limitations.append(
                    "Web search results retrieved via Tavily are not independently verified; "
                    "all numeric baselines should be audited against primary reports."
                )

        # Merge deterministic growth figures with evidence-grounded trends
        growth_source_ids = list(base_growth.source_ids)
        for trend in synthesis.trends:
            for sid in trend.source_ids:
                if sid not in growth_source_ids:
                    growth_source_ids.append(sid)

        market_growth = MarketGrowth(
            historical_growth_rate=base_growth.historical_growth_rate,
            cagr=base_growth.cagr,
            forecast_period=base_growth.forecast_period,
            trends=synthesis.trends,
            source_ids=growth_source_ids,
            discrepancies=base_growth.discrepancies,
        )

        status = _determine_status(
            search_report=search_report,
            evidence=evidence,
            market_size=market_size,
            llm_degraded=llm_degraded,
            search_degraded=search_degraded,
        )
        overall_confidence = _compute_confidence(
            evidence=evidence,
            market_size=market_size,
            market_growth=market_growth,
            search_degraded=search_degraded,
            llm_degraded=llm_degraded,
        )

        execution_metadata = MarketAnalysisExecutionMetadata(
            queries_planned=search_report.total_queries_planned,
            queries_executed=search_report.total_queries_executed,
            successful_queries=search_report.successful_queries,
            failed_queries=search_report.failed_queries,
            raw_results_count=search_report.raw_results_count,
            deduplicated_results_count=search_report.deduplicated_results_count,
            evidence_items_count=len(evidence),
            llm_calls=llm_calls,
            llm_degraded=llm_degraded,
            search_degraded=search_degraded,
        )

        return MarketAnalysisResponse(
            agent="market_analysis",
            status=status,
            idea_id=validated_request.idea_id,
            market_overview=market_overview,
            market_size=market_size,
            market_growth=market_growth,
            customer_analysis=synthesis.customer_analysis,
            industry_opportunities=synthesis.industry_opportunities,
            geographic_opportunities=synthesis.geographic_opportunities,
            evidence=evidence,
            limitations=_dedupe_strings(limitations),
            overall_confidence=overall_confidence,
            execution_metadata=execution_metadata,
        )
