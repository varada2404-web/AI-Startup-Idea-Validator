"""Comprehensive tests for Step 3B: Deterministic Research Aggregation & Validation."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import pytest
from pydantic import ValidationError

from app.agents.competitor_analysis.schemas import (
    CompetitorProfile,
    CompetitorReport,
    CompetitorSearchStatus,
    EvidenceClaim,
    EvidenceSource,
    SourceExcerpt,
    SourceOccurrence,
)
from app.agents.market_analysis.schemas import (
    ConfidenceLevel,
    CustomerAnalysis,
    CustomerPainPoint,
    CustomerSegment,
    DemandSignal,
    EvidenceReliability,
    EvidenceType,
    ExtractedNumericFact,
    GeographicOpportunity,
    IndustryOpportunity,
    MarketAnalysisExecutionMetadata,
    MarketAnalysisResponse,
    MarketAnalysisStatus,
    MarketEvidenceItem,
    MarketGrowth,
    MarketOverview,
    MarketQueryCategory,
    MarketSizeBreakdown,
    MarketSizeEstimate,
    MarketSizingMethod,
    MarketTrend,
    NumericMetricType,
)
from app.agents.orchestrator.schemas import (
    AgentError,
    AgentName,
    AgentStatus,
    OrchestrationStatus,
    StartupSubmission,
)
from app.graph.aggregator import (
    aggregate_research_outputs,
    conservative_url_identity,
    make_claim_id,
)
from app.graph.builder import build_parallel_phase1_graph
from app.graph.contracts import (
    AgentExecutionSummary,
    AggregatedNumericFact,
    AggregatedResearchBundle,
    AggregationSummary,
    CanonicalClaim,
    CanonicalExcerptRef,
    CanonicalSourceRecord,
    ConflictingClaimPosition,
    ConflictingEvidenceRecord,
    SourceOriginRef,
)
from app.graph.routing import NODE_AGENT1, NODE_AGENT2, NODE_AGENT3, NODE_RESEARCH_JOIN
from app.schemas.agent1 import Agent1ExecutionMetadata, Agent1OverallStatus, Agent1RunResponse
from app.schemas.evidence import (
    CategoryCoverageStatus,
    EvidenceCategoryGroup,
    EvidencePackage,
    MetadataQualitySummary,
    PackagedEvidence,
)
from app.schemas.idea import IdeaBrief
from app.schemas.research import ResearchCategory, SearchExecutionReport, SourceRecord

# ---------------------------------------------------------------------------
# Deterministic Test Fixture Builders
# ---------------------------------------------------------------------------


def _idea_brief() -> IdeaBrief:
    return IdeaBrief(
        problem="Independent retail shops struggle with manual stock tracking.",
        solution="Mobile AI inventory forecasting app.",
        target_customers=["Independent retail shop owners"],
        industry="Retail technology",
        business_model="B2B SaaS",
        target_geography="India",
        missing_information=["Store owner willingness to pay"],
        assumptions=["Shop owners use Android smartphones daily"],
    )


def _agent1_output(
    *,
    packaged_items: list[PackagedEvidence] | None = None,
    raw_sources: list[SourceRecord] | None = None,
    overall_status: Agent1OverallStatus = Agent1OverallStatus.SUCCESS,
    duplicate_across_categories: bool = False,
) -> Agent1RunResponse:
    items = packaged_items if packaged_items is not None else []
    groups: list[EvidenceCategoryGroup] = []
    for cat in ResearchCategory:
        if duplicate_across_categories:
            cat_items = [it for it in items if cat in it.matched_categories]
        else:
            cat_items = [it for it in items if it.research_category == cat]
        groups.append(
            EvidenceCategoryGroup(
                category=cat,
                evidence_items=cat_items,
                total_evidence=len(cat_items),
                unique_domains=sorted({it.domain for it in cat_items if it.domain}),
                coverage_status=(
                    CategoryCoverageStatus.LIMITED if cat_items else CategoryCoverageStatus.NONE
                ),
            )
        )
    pkg = EvidencePackage(
        total_sources_received=len(items),
        unique_sources=len(items),
        duplicate_sources=0,
        total_categories=len(groups),
        categories=groups,
        metadata_quality_summary=MetadataQualitySummary(
            average_completeness=1.0 if items else 0.0,
            complete_metadata_count=len(items),
            partial_metadata_count=0,
            minimal_metadata_count=0,
            missing_field_counts={},
        ),
        uncovered_categories=[g.category for g in groups if g.total_evidence == 0],
        packaging_errors=[],
    )
    meta = Agent1ExecutionMetadata(
        idea_analysis_provider="demo",
        idea_analysis_model="demo",
        idea_analysis_fallback_used=False,
        query_planning_provider="demo",
        query_planning_model="demo",
        query_planning_fallback_used=False,
        total_queries=1,
        successful_queries=1,
        failed_queries=0,
        total_sources_retrieved=len(items),
        unique_sources_count=len(items),
        packaged_unique_sources=len(items),
        duplicate_sources_merged=0,
        uncovered_categories=pkg.uncovered_categories,
        average_metadata_completeness=1.0 if items else 0.0,
        overall_status=overall_status,
    )
    search_report = (
        SearchExecutionReport.model_construct(sources=raw_sources)
        if raw_sources is not None
        else None
    )
    return Agent1RunResponse.model_construct(
        idea_brief=_idea_brief(),
        evidence_package=pkg,
        execution_metadata=meta,
        search_report=search_report,
    )


def _market_evidence_item(
    *,
    source_id: str = "SRC001",
    url: str = "https://ibef.org/industry/retail-india",
    title: str = "Indian Retail Industry Analysis",
    claim: str = "India's retail software market reached $4.0 billion in 2025.",
    publisher: str | None = "India Brand Equity Foundation",
    published_date: str | None = "2025-01-15",
    reliability: EvidenceReliability = EvidenceReliability.INDUSTRY_REPORT,
    numeric_facts: list[ExtractedNumericFact] | None = None,
    geography: str | None = "India",
    reporting_period: str | None = "2025",
) -> MarketEvidenceItem:
    return MarketEvidenceItem(
        source_id=source_id,
        title=title,
        url=url,
        publisher=publisher,
        published_date=published_date,
        claim=claim,
        numeric_facts=numeric_facts or [],
        currency="USD" if numeric_facts else None,
        unit=numeric_facts[0].unit if numeric_facts else None,
        geography=geography,
        reporting_period=reporting_period,
        evidence_type=(
            EvidenceType.INDUSTRY_ESTIMATE if numeric_facts else EvidenceType.QUALITATIVE_FINDING
        ),
        reliability=reliability,
        reliability_note="Retrieved via web search; unverified.",
        matched_queries=["India retail software market size 2025"],
        matched_categories=[MarketQueryCategory.TARGET_COUNTRY_MARKET_SIZE],
    )


def _agent2_output(
    *,
    status: MarketAnalysisStatus = MarketAnalysisStatus.COMPLETED,
    evidence: list[MarketEvidenceItem] | None = None,
    tam: MarketSizeEstimate | None = None,
    sam: MarketSizeEstimate | None = None,
    som: MarketSizeEstimate | None = None,
    size_discrepancies: list[str] | None = None,
    growth: MarketGrowth | None = None,
    customer_analysis: CustomerAnalysis | None = None,
    industry_opportunities: list[IndustryOpportunity] | None = None,
    geographic_opportunities: list[GeographicOpportunity] | None = None,
    limitations: list[str] | None = None,
    search_degraded: bool = False,
    llm_degraded: bool = False,
) -> MarketAnalysisResponse:
    ev_list = evidence if evidence is not None else []
    default_tam = tam or MarketSizeEstimate(
        value=None,
        method=MarketSizingMethod.UNAVAILABLE,
        geography="India",
        unavailable_reason="Insufficient TAM inputs.",
    )
    default_sam = sam or MarketSizeEstimate(
        value=None,
        method=MarketSizingMethod.UNAVAILABLE,
        geography="India",
        unavailable_reason="Insufficient SAM inputs.",
    )
    default_som = som or MarketSizeEstimate(
        value=None,
        method=MarketSizingMethod.UNAVAILABLE,
        geography="India",
        unavailable_reason="Insufficient SOM inputs.",
    )
    return MarketAnalysisResponse(
        status=status,
        market_overview=MarketOverview(
            industry="Retail technology",
            sub_industry="Inventory software",
            business_model="B2B SaaS",
            target_geography=["India"],
            target_customer_segments=["Independent retail shops"],
        ),
        market_size=MarketSizeBreakdown(
            currency="USD",
            tam=default_tam,
            sam=default_sam,
            som=default_som,
            discrepancies=size_discrepancies or [],
        ),
        market_growth=growth or MarketGrowth(),
        customer_analysis=customer_analysis or CustomerAnalysis(),
        industry_opportunities=industry_opportunities or [],
        geographic_opportunities=geographic_opportunities or [],
        evidence=ev_list,
        limitations=limitations or [],
        overall_confidence=ConfidenceLevel.MEDIUM if ev_list else ConfidenceLevel.LOW,
        execution_metadata=MarketAnalysisExecutionMetadata(
            queries_planned=1,
            queries_executed=1,
            successful_queries=1,
            failed_queries=0,
            raw_results_count=len(ev_list),
            deduplicated_results_count=len(ev_list),
            evidence_items_count=len(ev_list),
            search_degraded=search_degraded,
            llm_degraded=llm_degraded,
        ),
    )


def _agent3_attributed_report(
    *,
    source_url: str = "https://vyaparapp.in/product",
    source_id: str = "src_vyapar_001",
    official_url: str = "https://vyaparapp.in/official",
    official_source_id: str = "src_vyapar_official",
    evidence_status: str = "partial",
    search_status: CompetitorSearchStatus = CompetitorSearchStatus.SUCCEEDED,
    include_profile: bool = True,
) -> CompetitorReport:
    excerpt_text = (
        "Vyapar provides billing and inventory management software for small businesses in India."
    )
    src = EvidenceSource(
        source_id=source_id,
        url=source_url,
        title="Vyapar product overview",
        query="retail inventory competitors India",
        category="direct_competitors",
        text=excerpt_text,
        occurrences=[
            SourceOccurrence(
                query="retail inventory competitors India",
                category="direct_competitors",
            )
        ],
    )
    if not include_profile:
        return CompetitorReport(
            idea="Inventory forecasting app for retail shops",
            competitors=[],
            summary="Retrieved snippets retained without competitor claims.",
            search_queries_used=["retail inventory competitors India"],
            sources=[src],
            evidence_status=evidence_status,  # type: ignore[arg-type]
            search_status=search_status,
            unavailable_information=["competitor_profiles"],
        )

    official_text = f"Vyapar's official website is {official_url}"
    official_src = EvidenceSource(
        source_id=official_source_id,
        url=official_url,
        title="Vyapar official website",
        query="Vyapar official site",
        category="direct_competitors",
        text=official_text,
        occurrences=[
            SourceOccurrence(
                query="Vyapar official site",
                category="direct_competitors",
            )
        ],
    )

    ex = SourceExcerpt(
        source_id=source_id,
        excerpt=excerpt_text,
        source_url=source_url,
        source_title="Vyapar product overview",
    )
    official_ex = SourceExcerpt(
        source_id=official_source_id,
        excerpt=official_text,
        source_url=official_url,
        source_title="Vyapar official website",
    )
    id_claim = EvidenceClaim(
        field="competitor_identity",
        text=excerpt_text,
        claim_type="source_attributed",
        source_ids=[source_id],
        source_excerpts=[ex],
    )
    off_claim = EvidenceClaim(
        field="offering",
        text=excerpt_text,
        claim_type="source_attributed",
        source_ids=[source_id],
        source_excerpts=[ex],
    )
    url_claim = EvidenceClaim(
        field="official_website",
        text=official_text,
        claim_type="source_attributed",
        source_ids=[official_source_id],
        source_excerpts=[official_ex],
    )
    inf_claim = EvidenceClaim(
        field="weakness",
        text="May lack AI demand forecasting tailored to micro-retailers.",
        claim_type="inference",
        source_ids=[source_id],
        source_excerpts=[ex],
        inference_basis="Excerpt mentions billing and inventory management without AI forecasting.",
    )
    profile = CompetitorProfile(
        name="Vyapar",
        url=source_url,
        official_url=official_url,
        competitor_type="direct",
        classification_basis=(
            "Analytical inference: Both target inventory management for small shops in India."
        ),
        domain="vyaparapp.in",
        description="",
        source_urls=[source_url, official_url],
        offerings=[f'Source excerpt [{source_id}]: "{excerpt_text}"'],
        strengths=[],
        weaknesses=[],
        source_ids=[source_id, official_source_id],
        claims=[id_claim, off_claim, url_claim, inf_claim],
        evidence_quality="multiple_sources",
    )
    gap_claim = EvidenceClaim(
        field="market_gap",
        text="AI-driven replenishment forecasting appears underserved among billing tools.",
        claim_type="inference",
        source_ids=[source_id],
        source_excerpts=[ex],
        inference_basis="Retrieved offering focuses on manual billing/inventory rather than AI.",
    )
    return CompetitorReport(
        idea="Inventory forecasting app for retail shops",
        competitors=[profile],
        gap_analysis=[gap_claim.text],
        market_gap_claims=[gap_claim],
        summary="Vyapar is a prominent local player.",
        search_queries_used=["retail inventory competitors India", "Vyapar official site"],
        sources=[src, official_src],
        evidence_status=evidence_status,  # type: ignore[arg-type]
        search_status=search_status,
    )


# ---------------------------------------------------------------------------
# A. Source Preservation Tests
# ---------------------------------------------------------------------------


def test_source_preservation_multi_category_agent1_raw_supplement_and_unverified_sources():
    # Agent 1 item spans TWO categories -> must still be ingested ONCE (duplicate_count=0).
    a1_item = PackagedEvidence(
        evidence_id="ev_1234567890ab",
        title=None,  # Missing in packaged item -> safely supplemented by exact URL match.
        url="https://example.org/retail-report?id=42",
        domain="example.org",
        content_snippet=None,
        research_category=ResearchCategory.MARKET_RESEARCH,
        originating_queries=["india retail market"],
        matched_categories=[
            ResearchCategory.MARKET_RESEARCH,
            ResearchCategory.INDUSTRY_TRENDS,
        ],
        relevance_score=0.8,
        published_date=None,
        metadata_completeness=0.4,
        missing_metadata=["title", "content_snippet", "published_date"],
    )
    raw_match = SourceRecord(
        title="Retail Report 2025",
        url="https://example.org/retail-report?id=42",
        content="Independent retail stores adopt digital inventory tools across tier-2 cities.",
        query="india retail market",
        category=ResearchCategory.MARKET_RESEARCH,
        published_date="2025-02-10",
    )
    raw_extra_not_packaged = SourceRecord(
        title="Extra Raw Record",
        url="https://example.org/should-not-duplicate",
        content="Raw record not in evidence_package must not create phantom duplicate sources.",
        query="india retail market",
        category=ResearchCategory.MARKET_RESEARCH,
    )
    a1 = _agent1_output(
        packaged_items=[a1_item],
        raw_sources=[raw_match, raw_extra_not_packaged],
        duplicate_across_categories=True,
    )

    # Agent 2 unverified source with truncated snippet & missing optional publisher/date.
    a2_item = _market_evidence_item(
        source_id="SRC001",
        url="https://blog.smallshop.example/post-1",
        title="",
        claim="Shopkeepers report losing 15% margin due to manual tracking...",
        publisher=None,
        published_date=None,
        reliability=EvidenceReliability.UNVERIFIED,
    )
    a2 = _agent2_output(evidence=[a2_item])

    # Agent 3 degraded report with source but ZERO claims.
    a3 = _agent3_attributed_report(
        source_url="https://competitor-list.example/india",
        source_id="src_comp_only",
        evidence_status="degraded",
        include_profile=False,
    )

    bundle = aggregate_research_outputs(
        agent1_status=AgentStatus.SUCCEEDED,
        agent1_output=a1,
        agent2_status=AgentStatus.SUCCEEDED,
        agent2_output=a2,
        agent3_status=AgentStatus.SUCCEEDED,
        agent3_output=a3,
    )

    assert len(bundle.canonical_sources) == 3
    assert bundle.summary.duplicate_sources_merged == 0

    # Agent 1 source ingested once, original URL preserved, safely supplemented by exact URL match.
    csrc1_id = bundle.canonical_source_id_by_origin["agent1:ev_1234567890ab"]
    src1 = next(s for s in bundle.canonical_sources if s.canonical_source_id == csrc1_id)
    assert src1.url == "https://example.org/retail-report?id=42"
    assert src1.title == "Retail Report 2025"
    assert src1.published_date == "2025-02-10"
    assert src1.duplicate_count == 0
    assert len(src1.origins) == 1
    assert len(src1.snippets) == 1

    # Agent 2 unverified source preserved with truncated snippet flagged and missing fields as None.
    csrc2_id = bundle.canonical_source_id_by_origin["agent2:SRC001"]
    src2 = next(s for s in bundle.canonical_sources if s.canonical_source_id == csrc2_id)
    assert src2.reliability == EvidenceReliability.UNVERIFIED
    assert src2.publisher is None
    assert src2.published_date is None
    assert src2.snippets[0].is_truncated is True

    # Agent 3 claim-free source preserved.
    assert "agent3:src_comp_only" in bundle.canonical_source_id_by_origin
    assert bundle.summary.domain_coverage["competitor_analysis"] == "sources_only"


# ---------------------------------------------------------------------------
# B. Conservative Deduplication Tests
# ---------------------------------------------------------------------------


def test_conservative_url_identity_preserves_scheme_www_path_query_and_fragment():
    # RFC 3986 syntax-safe equivalences merge: scheme case, host case, explicit default port.
    assert conservative_url_identity("HTTP://Example.COM:80/a") == "http://example.com/a"
    assert conservative_url_identity("HTTPS://Example.COM:443/a") == "https://example.com/a"

    # Distinct identities MUST remain separate.
    distinct_urls = [
        "http://example.com/report",
        "https://example.com/report",  # HTTP vs HTTPS
        "https://www.example.com/report",  # www vs non-www
        "https://example.com/report/",  # trailing slash
        "https://example.com//report",  # repeated slash
        "https://example.com/report?a=1&b=2",
        "https://example.com/report?b=2&a=1",  # query order preserved
        "https://example.com/report?ref=partner",  # ref preserved
        "https://example.com/report?source=direct",  # source preserved
        "https://example.com/report#pricing",  # fragment preserved
        "https://example.com/report#faq",
    ]
    identities = [conservative_url_identity(u) for u in distinct_urls]
    assert all(i is not None for i in identities)
    assert len(set(identities)) == len(distinct_urls)


def test_conservative_dedup_merges_exact_cross_agent_identity_and_preserves_distinct_snippets():
    shared_url = "https://ibef.org/industry/retail-india"
    a1_item = PackagedEvidence(
        evidence_id="ev_shared0001",
        title="Indian Retail Report",
        url="HTTPS://IBEF.ORG:443/industry/retail-india",  # Syntax-equivalent to shared_url
        domain="ibef.org",
        content_snippet="Snippet from Agent 1 focusing on retail digitization.",
        research_category=ResearchCategory.MARKET_RESEARCH,
        originating_queries=["india retail digitization"],
        matched_categories=[ResearchCategory.MARKET_RESEARCH],
        metadata_completeness=0.6,
    )
    a2_item = _market_evidence_item(
        source_id="SRC001",
        url=shared_url,
        title="Indian Retail Report",
        claim="Snippet from Agent 2 focusing on $4.0B market size.",
    )
    # Different URL with SAME title and SAME domain must NOT merge!
    a2_same_title_diff_url = _market_evidence_item(
        source_id="SRC002",
        url="https://ibef.org/industry/retail-india/",  # Trailing slash -> distinct!
        title="Indian Retail Report",
        claim="Different page with identical title.",
    )
    a3_src = EvidenceSource(
        source_id="src_shared_003",
        url=shared_url,
        title="Indian Retail Report",
        query="retail competitors India",
        category="direct_competitors",
        text="Snippet from Agent 3 listing local retail POS tools.",
        occurrences=[
            SourceOccurrence(query="retail competitors India", category="direct_competitors")
        ],
    )
    a3 = CompetitorReport(
        idea="Retail inventory app",
        sources=[a3_src],
        search_queries_used=["retail competitors India"],
        evidence_status="degraded",
        search_status=CompetitorSearchStatus.SUCCEEDED,
    )

    bundle1 = aggregate_research_outputs(
        agent1_status=AgentStatus.SUCCEEDED,
        agent1_output=_agent1_output(packaged_items=[a1_item]),
        agent2_status=AgentStatus.SUCCEEDED,
        agent2_output=_agent2_output(evidence=[a2_item, a2_same_title_diff_url]),
        agent3_status=AgentStatus.SUCCEEDED,
        agent3_output=a3,
    )
    bundle2 = aggregate_research_outputs(
        agent1_status=AgentStatus.SUCCEEDED,
        agent1_output=_agent1_output(packaged_items=[a1_item]),
        agent2_status=AgentStatus.SUCCEEDED,
        agent2_output=_agent2_output(evidence=[a2_item, a2_same_title_diff_url]),
        agent3_status=AgentStatus.SUCCEEDED,
        agent3_output=a3,
    )

    # Byte-identical deterministic aggregation across repeated runs.
    assert bundle1.model_dump(mode="json") == bundle2.model_dump(mode="json")

    # 2 canonical sources: the 3-agent merged one + the trailing-slash distinct one.
    assert len(bundle1.canonical_sources) == 2
    assert bundle1.summary.duplicate_sources_merged == 2

    merged_id = bundle1.canonical_source_id_by_origin["agent1:ev_shared0001"]
    assert bundle1.canonical_source_id_by_origin["agent2:SRC001"] == merged_id
    assert bundle1.canonical_source_id_by_origin["agent3:src_shared_003"] == merged_id
    assert bundle1.canonical_source_id_by_origin["agent2:SRC002"] != merged_id

    merged = next(s for s in bundle1.canonical_sources if s.canonical_source_id == merged_id)
    assert merged.duplicate_count == 2
    assert merged.contributing_agents == ["agent1", "agent2", "agent3"]
    assert len(merged.origins) == 3
    # All three distinct snippets preserved verbatim without rewriting!
    assert len(merged.snippets) == 3
    assert [s.agent for s in merged.snippets] == ["agent1", "agent2", "agent3"]
    # Original per-agent source IDs preserved in original_source_ids dict.
    assert bundle1.original_source_ids == {
        "agent1": ["ev_shared0001"],
        "agent2": ["SRC001", "SRC002"],
        "agent3": ["src_shared_003"],
    }


def test_claim_id_normalizes_float_values_consistently():
    id_int = make_claim_id(
        category="market_size",
        epistemic_type="extracted_fact",
        subject="market_size",
        text="Market size $4B",
        inference_basis=None,
        metric_type=NumericMetricType.MARKET_SIZE,
        geography="India",
        reporting_period="2025",
        currency="USD",
        unit="billion",
        numeric_value=4,
    )
    id_float = make_claim_id(
        category="market_size",
        epistemic_type="extracted_fact",
        subject="market_size",
        text="Market size $4B",
        inference_basis=None,
        metric_type=NumericMetricType.MARKET_SIZE,
        geography="India",
        reporting_period="2025",
        currency="USD",
        unit="billion",
        numeric_value=4.0,
    )
    assert id_int == id_float
    assert id_int.startswith("clm_") and len(id_int) == 20


# ---------------------------------------------------------------------------
# C. Claim Normalization & Epistemic Grounding Tests
# ---------------------------------------------------------------------------


def test_claim_normalization_preserves_all_five_epistemic_types_and_never_fabricates():
    fact = ExtractedNumericFact(
        metric_type=NumericMetricType.MARKET_SIZE,
        value=4.0,
        normalized_value=4_000_000_000.0,
        unit="billion",
        currency="USD",
        geography="India",
        year=2025,
        raw_excerpt="India retail software market reached $4.0 billion in 2025.",
    )
    a2_item = _market_evidence_item(source_id="SRC001", numeric_facts=[fact])
    tam = MarketSizeEstimate(
        value=4.0,
        unit="billion",
        currency="USD",
        method=MarketSizingMethod.TOP_DOWN,
        year=2025,
        geography="India",
        assumptions=["Derived from India 2025 industry estimate."],
        calculation="TAM = $4.0 billion",
        source_ids=["SRC001"],
    )
    a2 = _agent2_output(
        evidence=[a2_item],
        tam=tam,
        growth=MarketGrowth(
            cagr=12.5,
            forecast_period="2025-2030",
            source_ids=["SRC001"],
            trends=[
                MarketTrend(
                    trend="Mobile ERP adoption",
                    description="Small shops are shifting to mobile billing apps.",
                    source_ids=["SRC001"],
                )
            ],
        ),
        customer_analysis=CustomerAnalysis(
            primary_segments=[
                CustomerSegment(
                    name="Independent shops",
                    description="Single-location retail shop owners.",
                    geography="India",
                    source_ids=["SRC001"],
                )
            ],
            pain_points=[
                CustomerPainPoint(
                    pain_point="Manual stock counts",
                    evidence_summary="Manual notebooks cause stockouts.",
                    source_ids=["SRC001"],
                )
            ],
            demand_signals=[
                DemandSignal(
                    signal="GST digital adoption",
                    evidence_summary="Digital billing adoption grew post-GST.",
                    source_ids=["SRC001"],
                )
            ],
        ),
        industry_opportunities=[
            IndustryOpportunity(
                title="AI stock alerts",
                description="Automate reorder alerts for small shops.",
                source_ids=["SRC001"],
            )
        ],
        geographic_opportunities=[
            GeographicOpportunity(
                geography="Tier-2 India",
                rationale="Rapid smartphone adoption in tier-2 retail.",
                source_ids=["SRC001"],
            )
        ],
    )
    a1 = _agent1_output(
        packaged_items=[
            PackagedEvidence(
                evidence_id="ev_a1_01",
                title="Retail Brief",
                url="https://agent1.example/brief",
                domain="agent1.example",
                content_snippet="Retail shop software adoption notes.",
                research_category=ResearchCategory.MARKET_RESEARCH,
                originating_queries=["retail shop software"],
                matched_categories=[ResearchCategory.MARKET_RESEARCH],
                metadata_completeness=0.6,
            )
        ]
    )
    a3 = _agent3_attributed_report()

    bundle = aggregate_research_outputs(
        agent1_status=AgentStatus.SUCCEEDED,
        agent1_output=a1,
        agent2_status=AgentStatus.SUCCEEDED,
        agent2_output=a2,
        agent3_status=AgentStatus.SUCCEEDED,
        agent3_output=a3,
    )

    epistemic_types = {c.epistemic_type for c in bundle.claims}
    assert epistemic_types == {
        "source_attributed",
        "extracted_fact",
        "derived_estimate",
        "inference",
        "analytical_synthesis",
    }

    # Agent 1 IdeaBrief never becomes a factual claim; its assumptions/missing info are metadata.
    assert not any("agent1" in c.originating_agents for c in bundle.claims)
    assert "Shop owners use Android smartphones daily" in bundle.assumptions
    assert "Store owner willingness to pay" in bundle.missing_information

    # Agent 2 extracted_fact linked 1-to-1 with numeric_facts.
    assert len(bundle.numeric_facts) == 1
    nf = bundle.numeric_facts[0]
    linked_fact_claim = next(c for c in bundle.claims if c.claim_id == nf.claim_id)
    assert linked_fact_claim.epistemic_type == "extracted_fact"
    assert linked_fact_claim.numeric_value == 4.0
    assert linked_fact_claim.text == fact.raw_excerpt

    # Derived TAM estimate is separate from extracted_fact.
    derived = [c for c in bundle.claims if c.epistemic_type == "derived_estimate"]
    assert any(c.subject == "TAM" and c.calculation == "TAM = $4.0 billion" for c in derived)

    # Analytical synthesis has zero fabricated excerpts.
    syntheses = [c for c in bundle.claims if c.epistemic_type == "analytical_synthesis"]
    assert len(syntheses) == 6
    assert all(c.supporting_excerpts == [] for c in syntheses)

    # Agent 3 source_attributed claims preserve exact text; official_website is attributed
    # separately from product evidence URL; inferences retain inference_basis;
    # competitor_classification is labeled inference; summary is NOT a source_attributed claim.
    a3_attributed = [c for c in bundle.claims if c.epistemic_type == "source_attributed"]
    official_claims = [c for c in a3_attributed if c.category == "competitor_official_website"]
    offering_claims = [c for c in a3_attributed if c.category == "competitor_offering"]
    assert len(official_claims) == 1
    assert len(offering_claims) == 1
    assert official_claims[0].canonical_source_ids != offering_claims[0].canonical_source_ids
    assert all(c.text != a3.summary for c in a3_attributed)
    a3_inferences = [c for c in bundle.claims if c.epistemic_type == "inference"]
    assert any(c.category == "competitor_classification" for c in a3_inferences)
    assert all(bool(c.inference_basis) for c in a3_inferences)


# ---------------------------------------------------------------------------
# D. Partial Output, Failure & Malformed Input Tests
# ---------------------------------------------------------------------------


def test_partial_outputs_on_failed_execution_and_malformed_outputs_handled_safely():
    # Agent 1: FAILED with no output.
    # Agent 2: FAILED execution status BUT retained a valid MarketAnalysisResponse with 1 source!
    a2_partial_on_fail = _agent2_output(
        status=MarketAnalysisStatus.FAILED,
        evidence=[_market_evidence_item(source_id="SRC001")],
        limitations=["Some queries failed."],
    )
    # Agent 3: SUCCEEDED with malformed dict object (should be excluded without crashing).
    malformed_a3 = {"broken": "not a competitor report"}

    bundle = aggregate_research_outputs(
        agent1_status=AgentStatus.FAILED,
        agent1_output=None,
        agent1_errors=[AgentError(agent=AgentName.AGENT1, code="timeout", message="Timed out.")],
        agent2_status=AgentStatus.FAILED,
        agent2_output=a2_partial_on_fail,
        agent2_errors=[
            AgentError(agent=AgentName.AGENT2, code="execution_failed", message="Failed.")
        ],
        agent3_status=AgentStatus.SUCCEEDED,
        agent3_output=malformed_a3,
    )

    by_agent = {s.agent: s for s in bundle.execution_summaries}
    assert by_agent["agent1"].has_output is False
    assert by_agent["agent1"].output_valid is False
    assert by_agent["agent1"].has_usable_evidence is False
    assert by_agent["agent1"].error_codes == ["timeout"]

    # Valid partial Agent 2 output survives FAILED execution!
    assert by_agent["agent2"].execution_status == AgentStatus.FAILED
    assert by_agent["agent2"].has_output is True
    assert by_agent["agent2"].output_valid is True
    assert by_agent["agent2"].has_usable_evidence is True
    assert by_agent["agent2"].source_count == 1
    assert bundle.summary.domain_coverage["market_analysis"] == "partial"
    assert bundle.summary.usable_for_strategic_analysis is True

    # Malformed Agent 3 output rejected cleanly without crashing.
    assert by_agent["agent3"].has_output is True
    assert by_agent["agent3"].output_valid is False
    assert by_agent["agent3"].has_usable_evidence is False
    assert bundle.summary.domain_coverage["competitor_analysis"] == "missing"
    assert any("malformed" in lim.lower() for lim in by_agent["agent3"].limitations)


def test_sparse_or_zero_evidence_does_not_classify_execution_as_failed():
    a1_empty = _agent1_output(packaged_items=[], overall_status=Agent1OverallStatus.NO_SOURCES)
    a2_empty = _agent2_output(status=MarketAnalysisStatus.PARTIAL, evidence=[])
    a3_empty = CompetitorReport(
        idea="Novel startup",
        sources=[],
        evidence_status="insufficient",
        search_status=CompetitorSearchStatus.SUCCEEDED,
    )

    bundle = aggregate_research_outputs(
        agent1_status=AgentStatus.SUCCEEDED,
        agent1_output=a1_empty,
        agent2_status=AgentStatus.SUCCEEDED,
        agent2_output=a2_empty,
        agent3_status=AgentStatus.SUCCEEDED,
        agent3_output=a3_empty,
    )

    # All three executed cleanly -> succeeded_agents (NOT failed_agents!).
    assert bundle.summary.succeeded_agents == ["agent1", "agent2", "agent3"]
    assert bundle.summary.failed_agents == []
    assert bundle.summary.available_domains == []
    assert set(bundle.summary.missing_domains) == {
        "idea_research",
        "market_analysis",
        "competitor_analysis",
    }
    assert bundle.summary.usable_for_strategic_analysis is False
    assert bundle.evidence_quality_summary.overall_sufficiency == "insufficient"


def test_all_agents_failed_and_unusable_malformed_urls_skipped_safely():
    all_failed = aggregate_research_outputs(
        agent1_status=AgentStatus.FAILED,
        agent2_status=AgentStatus.FAILED,
        agent3_status=AgentStatus.FAILED,
    )
    assert all_failed.summary.failed_agents == ["agent1", "agent2", "agent3"]
    assert all_failed.summary.usable_for_strategic_analysis is False
    assert all_failed.evidence_quality_summary.overall_sufficiency == "insufficient"

    # Source with unsupported javascript: URL is skipped defensively.
    bad_url_report = CompetitorReport(
        idea="Test",
        sources=[
            EvidenceSource(
                source_id="src_bad_url",
                url="javascript:alert(1)",
                title="Bad",
                text="Ignored",
            )
        ],
        evidence_status="degraded",
        search_status=CompetitorSearchStatus.SUCCEEDED,
    )
    bundle = aggregate_research_outputs(
        agent1_status=AgentStatus.FAILED,
        agent2_status=AgentStatus.FAILED,
        agent3_status=AgentStatus.SUCCEEDED,
        agent3_output=bad_url_report,
    )
    assert bundle.canonical_sources == []
    assert bundle.summary.usable_for_strategic_analysis is False
    assert any("unsupported or malformed URL" in lim for lim in bundle.limitations)


# ---------------------------------------------------------------------------
# E. Numeric Compatibility & Conflict Preservation Tests
# ---------------------------------------------------------------------------


def test_numeric_conflict_detection_divergent_compatible_non_comparable_and_discrepancies():
    # Two comparable India 2025 USD figures diverging by 2.0x ($4.0B vs $8,000M).
    f1 = ExtractedNumericFact(
        metric_type=NumericMetricType.MARKET_SIZE,
        value=4.0,
        normalized_value=4_000_000_000.0,
        unit="billion",
        currency="USD",
        geography="India",
        year=2025,
        raw_excerpt="India retail software market reached $4.0 billion in 2025.",
    )
    f2 = ExtractedNumericFact(
        metric_type=NumericMetricType.MARKET_SIZE,
        value=8000.0,
        normalized_value=8_000_000_000.0,
        unit="million",
        currency="USD",
        geography="India",
        year=2025,
        raw_excerpt="India retail software market estimated at USD 8,000 million in 2025.",
    )
    # Non-comparable scopes: Global (different geo) and INR (different currency).
    f_global = ExtractedNumericFact(
        metric_type=NumericMetricType.MARKET_SIZE,
        value=65.0,
        normalized_value=65_000_000_000.0,
        unit="billion",
        currency="USD",
        geography="Global",
        year=2025,
        raw_excerpt="Global retail software market reached $65 billion in 2025.",
    )
    f_inr = ExtractedNumericFact(
        metric_type=NumericMetricType.MARKET_SIZE,
        value=300.0,
        normalized_value=300_000_000_000.0,
        unit="billion",
        currency="INR",
        geography="India",
        year=2025,
        raw_excerpt="India retail software market reached INR 300 billion in 2025.",
    )
    # Compatible close CAGR values (11.0% vs 12.0%, diff 1.0pp < 3.0pp) -> NO conflict!
    cagr1 = ExtractedNumericFact(
        metric_type=NumericMetricType.CAGR,
        value=11.0,
        normalized_value=0.11,
        unit="percent",
        currency=None,
        geography="India",
        forecast_period="2025-2030",
        raw_excerpt="Projected CAGR of 11.0% during 2025-2030 in India.",
    )
    cagr2 = ExtractedNumericFact(
        metric_type=NumericMetricType.CAGR,
        value=12.0,
        normalized_value=0.12,
        unit="percent",
        currency=None,
        geography="India",
        forecast_period="2025-2030",
        raw_excerpt="Projected CAGR of 12.0% during 2025-2030 in India.",
    )

    ev = [
        _market_evidence_item(
            source_id="SRC001", url="https://r1.example/a", numeric_facts=[f1, cagr1]
        ),
        _market_evidence_item(
            source_id="SRC002", url="https://r2.example/b", numeric_facts=[f2, cagr2]
        ),
        _market_evidence_item(
            source_id="SRC003", url="https://r3.example/c", numeric_facts=[f_global]
        ),
        _market_evidence_item(
            source_id="SRC004", url="https://r4.example/d", numeric_facts=[f_inr]
        ),
    ]
    a2 = _agent2_output(
        evidence=ev,
        size_discrepancies=["MarketSizer noted divergent top-down sources across SRC001, SRC002."],
    )

    bundle = aggregate_research_outputs(
        agent1_status=AgentStatus.FAILED,
        agent2_status=AgentStatus.SUCCEEDED,
        agent2_output=a2,
        agent3_status=AgentStatus.FAILED,
    )

    divergences = [
        c for c in bundle.conflicting_evidence if c.conflict_type == "numeric_divergence"
    ]
    non_comps = [
        c for c in bundle.conflicting_evidence if c.conflict_type == "non_comparable_scope"
    ]
    reported = [
        c for c in bundle.conflicting_evidence if c.conflict_type == "reported_discrepancy"
    ]

    # Exactly 1 numeric_divergence (India 2025 USD $4.0B vs $8,000M); close CAGRs did NOT conflict!
    assert len(divergences) == 1
    div = divergences[0]
    assert div.resolution_status == "unresolved"
    assert len(div.positions) == 2
    assert {p.unit for p in div.positions} == {"billion", "million"}
    assert {p.value for p in div.positions} == {4.0, 8000.0}

    # Global and INR figures preserved as non_comparable_scope, NOT counted as unresolved!
    assert len(non_comps) == 1
    assert non_comps[0].resolution_status == "non_comparable"
    assert len(non_comps[0].positions) == 2

    # Agent 2 reported discrepancy retained separately.
    assert len(reported) == 1
    assert reported[0].resolution_status == "unresolved"

    # unresolved_conflicts_count excludes non_comparable_scope!
    assert bundle.summary.unresolved_conflicts_count == 2


# ---------------------------------------------------------------------------
# F. Referential Integrity Validator Tests (Deliberate Invalid Fixtures)
# ---------------------------------------------------------------------------


def test_bundle_validators_reject_invalid_references_and_inconsistent_records():
    valid_src = CanonicalSourceRecord(
        canonical_source_id="csrc_1111111111111111",
        canonical_url="https://example.com/a",
        url="https://example.com/a",
        origins=[
            SourceOriginRef(
                agent="agent3",
                original_source_id="src_1",
                original_url="https://example.com/a",
            )
        ],
        duplicate_count=0,
        contributing_agents=["agent3"],
        original_source_ids=["agent3:src_1"],
    )

    # 1. Paraphrased source_attributed claim rejected.
    with pytest.raises(ValidationError, match="verbatim"):
        CanonicalClaim(
            claim_id="clm_1",
            text="Paraphrased text",
            category="competitor_offering",
            epistemic_type="source_attributed",
            originating_agents=["agent3"],
            canonical_source_ids=["csrc_1111111111111111"],
            supporting_excerpts=[
                CanonicalExcerptRef(
                    canonical_source_id="csrc_1111111111111111",
                    agent="agent3",
                    original_source_id="src_1",
                    original_url="https://example.com/a",
                    excerpt="Exact text",
                )
            ],
        )

    # 2. Inference without inference_basis rejected.
    with pytest.raises(ValidationError, match="inference_basis"):
        CanonicalClaim(
            claim_id="clm_2",
            text="Inferred gap",
            category="market_gap",
            epistemic_type="inference",
            originating_agents=["agent3"],
            canonical_source_ids=["csrc_1111111111111111"],
            supporting_excerpts=[
                CanonicalExcerptRef(
                    canonical_source_id="csrc_1111111111111111",
                    agent="agent3",
                    original_source_id="src_1",
                    original_url="https://example.com/a",
                    excerpt="Exact text",
                )
            ],
        )

    # 3. Excerpt original_url mismatch against origin rejected.
    bad_excerpt_claim = CanonicalClaim(
        claim_id="clm_3",
        text="Exact text",
        category="competitor_offering",
        epistemic_type="source_attributed",
        originating_agents=["agent3"],
        canonical_source_ids=["csrc_1111111111111111"],
        supporting_excerpts=[
            CanonicalExcerptRef(
                canonical_source_id="csrc_1111111111111111",
                agent="agent3",
                original_source_id="src_1",
                original_url="https://wrong.example/a",
                excerpt="Exact text",
            )
        ],
    )
    with pytest.raises(ValidationError, match="original_url"):
        AggregatedResearchBundle(canonical_sources=[valid_src], claims=[bad_excerpt_claim])

    # 4. Numeric fact disagreeing with linked extracted_fact claim rejected.
    good_fact_claim = CanonicalClaim(
        claim_id="clm_fact_1",
        text="Market size $4B",
        category="market_size",
        epistemic_type="extracted_fact",
        originating_agents=["agent2"],
        metric_type=NumericMetricType.MARKET_SIZE,
        canonical_source_ids=["csrc_1111111111111111"],
        supporting_excerpts=[
            CanonicalExcerptRef(
                canonical_source_id="csrc_1111111111111111",
                agent="agent3",
                original_source_id="src_1",
                original_url="https://example.com/a",
                excerpt="Market size $4B",
            )
        ],
        geography="India",
        reporting_period="2025",
        numeric_value=4.0,
        normalized_numeric_value=4_000_000_000.0,
        unit="billion",
        currency="USD",
    )
    mismatched_nf = AggregatedNumericFact(
        canonical_source_id="csrc_1111111111111111",
        original_source_id="SRC001",
        originating_agent="agent2",
        claim_id="clm_fact_1",
        fact=ExtractedNumericFact(
            metric_type=NumericMetricType.MARKET_SIZE,
            value=9.0,  # Disagrees with claim's 4.0!
            normalized_value=9_000_000_000.0,
            unit="billion",
            currency="USD",
            geography="India",
            year=2025,
            raw_excerpt="Market size $4B",
        ),
    )
    with pytest.raises(ValidationError, match="disagree"):
        AggregatedResearchBundle(
            canonical_sources=[valid_src],
            claims=[good_fact_claim],
            numeric_facts=[mismatched_nf],
        )

    # 5. numeric_divergence with < 2 distinct sources rejected.
    with pytest.raises(ValidationError, match="two distinct canonical sources"):
        ConflictingEvidenceRecord(
            conflict_id="cnf_1",
            conflict_type="numeric_divergence",
            topic="market_size:india:2025:USD",
            description="Single source cannot self-conflict.",
            positions=[
                ConflictingClaimPosition(
                    agent="agent2",
                    canonical_source_ids=["csrc_1111111111111111"],
                    value=4.0,
                    geography="India",
                    reporting_period="2025",
                ),
                ConflictingClaimPosition(
                    agent="agent2",
                    canonical_source_ids=["csrc_1111111111111111"],
                    value=8.0,
                    geography="India",
                    reporting_period="2025",
                ),
            ],
            source_ids=["csrc_1111111111111111"],
            resolution_status="unresolved",
        )

    # 6. Summary partition / count mismatch rejected.
    with pytest.raises(ValidationError, match="disjoint partition"):
        AggregatedResearchBundle(
            execution_summaries=[
                AgentExecutionSummary(
                    agent="agent1",
                    execution_status=AgentStatus.SUCCEEDED,
                    has_output=True,
                    output_valid=True,
                    has_usable_evidence=False,
                ),
                AgentExecutionSummary(
                    agent="agent2",
                    execution_status=AgentStatus.SUCCEEDED,
                    has_output=True,
                    output_valid=True,
                    has_usable_evidence=False,
                ),
                AgentExecutionSummary(
                    agent="agent3",
                    execution_status=AgentStatus.SUCCEEDED,
                    has_output=True,
                    output_valid=True,
                    has_usable_evidence=False,
                ),
            ],
            summary=AggregationSummary(
                succeeded_agents=["agent1"],  # Missing agent2 & agent3!
                partial_agents=[],
                failed_agents=[],
            ),
        )


# ---------------------------------------------------------------------------
# G. Real Compiled LangGraph Integration Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_compiled_parallel_graph_populates_aggregated_research_after_all_branches():
    a1_in = threading.Event()
    a2_in = threading.Event()
    a3_in = threading.Event()
    release = threading.Event()

    def _sync_wait(ev: threading.Event) -> None:
        ev.set()
        if a1_in.is_set() and a2_in.is_set() and a3_in.is_set():
            release.set()
        assert release.wait(timeout=3.0)

    async def _async_wait() -> None:
        a3_in.set()
        end = time.monotonic() + 3.0
        while not (a1_in.is_set() and a2_in.is_set()):
            assert time.monotonic() < end
            await asyncio.sleep(0.005)
        release.set()

    a1_item = PackagedEvidence(
        evidence_id="ev_graph_001",
        title="India Retail Insights",
        url="https://ibef.org/industry/retail-india",
        domain="ibef.org",
        content_snippet="Retail digitization accelerates in India.",
        research_category=ResearchCategory.MARKET_RESEARCH,
        originating_queries=["india retail digitization"],
        matched_categories=[ResearchCategory.MARKET_RESEARCH],
        metadata_completeness=0.6,
    )
    a2_fact = ExtractedNumericFact(
        metric_type=NumericMetricType.MARKET_SIZE,
        value=4.0,
        normalized_value=4_000_000_000.0,
        unit="billion",
        currency="USD",
        geography="India",
        year=2025,
        raw_excerpt="India retail software market reached $4.0 billion in 2025.",
    )
    a2_out = _agent2_output(
        evidence=[_market_evidence_item(source_id="SRC001", numeric_facts=[a2_fact])]
    )
    a3_out = _agent3_attributed_report()

    class _A1:
        def run(self, _inp: Any) -> Agent1RunResponse:
            _sync_wait(a1_in)
            return _agent1_output(packaged_items=[a1_item])

    class _A2:
        def run(self, _req: Any) -> MarketAnalysisResponse:
            _sync_wait(a2_in)
            return a2_out

    class _A3:
        async def run(self, _idea: str, **_kwargs: Any) -> CompetitorReport:
            await _async_wait()
            return a3_out

    graph = build_parallel_phase1_graph(
        agent1_runner=_A1(),  # type: ignore[arg-type]
        agent2_agent=_A2(),  # type: ignore[arg-type]
        agent3_agent=_A3(),  # type: ignore[arg-type]
    )
    sub = StartupSubmission(
        run_id="graph-agg-001",
        idea="AI-assisted inventory forecasting app for independent retail shops in India.",
        target_geography="India",
        target_customer="Independent retail shop owners",
    )
    final_state = await graph.ainvoke({"submission": sub})

    assert final_state["response"].overall_status == OrchestrationStatus.SUCCEEDED
    bundle = final_state["aggregated_research"]
    assert isinstance(bundle, AggregatedResearchBundle)
    # Agent 1 and Agent 2 shared the exact same URL -> merged into 1 + Agent 3's 2 = 3 canonical.
    assert bundle.summary.total_canonical_sources == 3
    assert bundle.summary.duplicate_sources_merged == 1
    assert bundle.summary.usable_for_strategic_analysis is True
    assert len(bundle.numeric_facts) == 1
    assert set(final_state["node_timings_ms"]) >= {
        NODE_AGENT1,
        NODE_AGENT2,
        NODE_AGENT3,
        NODE_RESEARCH_JOIN,
    }


@pytest.mark.asyncio
async def test_compiled_parallel_graph_preserves_valid_partial_output_when_agent2_fails():
    a2_failed_with_evidence = _agent2_output(
        status=MarketAnalysisStatus.FAILED,
        evidence=[_market_evidence_item(source_id="SRC001")],
        limitations=["Sizing failed after partial search."],
    )

    class _A1Fail:
        def run(self, _inp: Any) -> Agent1RunResponse:
            raise RuntimeError("Agent 1 crashed")

    class _A2PartialFail:
        def run(self, _req: Any) -> MarketAnalysisResponse:
            return a2_failed_with_evidence

    class _A3Ok:
        async def run(self, _idea: str, **_kwargs: Any) -> CompetitorReport:
            return _agent3_attributed_report(include_profile=False, evidence_status="degraded")

    graph = build_parallel_phase1_graph(
        agent1_runner=_A1Fail(),  # type: ignore[arg-type]
        agent2_agent=_A2PartialFail(),  # type: ignore[arg-type]
        agent3_agent=_A3Ok(),  # type: ignore[arg-type]
    )
    sub = StartupSubmission(
        run_id="graph-agg-partial",
        idea="AI-assisted inventory forecasting app for independent retail shops in India.",
        target_geography="India",
    )
    final_state = await graph.ainvoke({"submission": sub})

    assert final_state["response"].overall_status == OrchestrationStatus.PARTIAL
    assert final_state["response"].agent1.status == AgentStatus.FAILED
    assert final_state["response"].agent2.status == AgentStatus.FAILED
    assert final_state["response"].agent3.status == AgentStatus.SUCCEEDED

    bundle = final_state["aggregated_research"]
    assert isinstance(bundle, AggregatedResearchBundle)
    # Agent 2's valid partial source survived FAILED execution alongside Agent 3's source!
    assert bundle.summary.total_canonical_sources == 2
    assert bundle.summary.failed_agents == ["agent1", "agent2"]
    assert bundle.summary.succeeded_agents == ["agent3"]
    assert bundle.summary.domain_coverage["market_analysis"] == "partial"
    assert bundle.summary.domain_coverage["competitor_analysis"] == "sources_only"
    assert bundle.summary.usable_for_strategic_analysis is True
