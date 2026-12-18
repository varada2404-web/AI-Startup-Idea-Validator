"""Unit and orchestration tests for Agent 2 — Market Analysis Agent (all mocked, no live calls)."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from app.agents.market_analysis import (
    ConfidenceLevel,
    EvidenceReliability,
    EvidenceType,
    ExtractedNumericFact,
    MarketAnalysisAgent,
    MarketAnalysisRequest,
    MarketAnalysisResponse,
    MarketAnalysisStatus,
    MarketEvidenceAnalyzer,
    MarketEvidenceExtractor,
    MarketEvidenceItem,
    MarketOverview,
    MarketQueryCategory,
    MarketQueryPlan,
    MarketQueryPlanner,
    MarketSearchExecutor,
    MarketSearchHit,
    MarketSearchQuery,
    MarketSearchReport,
    MarketSizeBreakdown,
    MarketSizeEstimate,
    MarketSizer,
    MarketSizingMethod,
    NumericMetricType,
    extract_numeric_facts,
)
from app.providers.gemini import GeminiTimeoutError, GeminiUnavailableError
from app.providers.groq import GroqUnavailableError
from app.providers.llm_router import LLMFallbackService
from app.providers.tavily import (
    TavilyAuthError,
    TavilySearchItem,
    TavilyTimeoutError,
    TavilyUnavailableError,
)


class _FakeLLMProvider:
    """Deterministic fake StructuredLLMProvider compatible with LLMFallbackService."""

    def __init__(
        self,
        *,
        provider_name: str = "gemini",
        model: str = "fake-gemini-model",
        responses: dict[str, dict[str, Any] | Exception] | None = None,
        default_error: Exception | None = None,
    ) -> None:
        self.provider_name = provider_name
        self._model = model
        self._responses = responses or {}
        self._default_error = default_error
        self.calls: list[str] = []

    def get_model(self) -> str:
        return self._model

    def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
    ) -> str:
        schema_name = response_schema.__name__ if response_schema else "unknown"
        self.calls.append(schema_name)
        if self._default_error is not None:
            raise self._default_error
        payload = self._responses.get(schema_name)
        if isinstance(payload, Exception):
            raise payload
        if payload is None:
            raise RuntimeError(f"Unexpected schema requested in fake provider: {schema_name}")
        return json.dumps(payload)


class _FakeTavilyProvider:
    """Deterministic fake TavilyProvider returning scripted search items or errors."""

    def __init__(
        self,
        results_by_query: dict[str, list[TavilySearchItem] | Exception] | None = None,
        default_results: list[TavilySearchItem] | Exception | None = None,
    ) -> None:
        self._results_by_query = results_by_query or {}
        self._default_results = default_results
        self.queries_executed: list[str] = []

    def search(
        self,
        query: str,
        *,
        max_results: int | None = None,
        search_depth: str | None = None,
    ) -> list[TavilySearchItem]:
        self.queries_executed.append(query)
        outcome = self._results_by_query.get(query, self._default_results)
        if isinstance(outcome, Exception):
            raise outcome
        items = list(outcome or [])
        if max_results is not None:
            return items[:max_results]
        return items


def _sample_request(**overrides: Any) -> MarketAnalysisRequest:
    base: dict[str, Any] = {
        "idea_id": "idea-001",
        "idea": (
            "AI-powered GST invoicing, cash-flow forecasting, and automated compliance "
            "platform for independent clinics and small medical practices in India."
        ),
        "target_geography": "India",
        "target_customer": "Independent clinics and small healthcare practices",
        "currency": "USD",
        "max_results_per_query": 3,
        "max_queries": 10,
    }
    base.update(overrides)
    return MarketAnalysisRequest(**base)


def _sample_llm_responses() -> dict[str, dict[str, Any]]:
    return {
        "MarketIdentificationLLMOutput": {
            "industry": "Healthcare",
            "sub_industry": "Clinic Practice Management & Healthcare FinTech",
            "business_model": "B2B SaaS",
            "target_geography": ["India", "Global"],
            "target_customer_segments": [
                "Independent outpatient clinics",
                "Small multi-specialty healthcare practices",
            ],
        },
        "PlannedQueriesLLMOutput": {
            "queries": [
                {
                    "query": "global healthcare practice management software market size 2024",
                    "category": "global_market_size",
                    "rationale": "Global baseline for top-down TAM.",
                    "geography_scope": "Global",
                },
                {
                    "query": "India clinic management software market size USD billion",
                    "category": "target_country_market_size",
                    "rationale": "India market baseline for SAM.",
                    "geography_scope": "India",
                },
                {
                    "query": "India digital health software market CAGR 2025 2030",
                    "category": "market_growth_cagr",
                    "rationale": "Projected market CAGR.",
                    "geography_scope": "India",
                },
                {
                    "query": "India independent clinics billing challenges pain points",
                    "category": "customer_pain_points",
                    "rationale": "Customer workflow bottlenecks.",
                    "geography_scope": "India",
                },
            ]
        },
        "EvidenceSynthesisLLMOutput": {
            "trends": [
                {
                    "trend": "Cloud-first clinic digitization under ABDM",
                    "description": (
                        "Independent clinics in India are adopting cloud billing and EHR tools."
                    ),
                    "source_ids": ["SRC001", "SRC002"],
                }
            ],
            "primary_segments": [
                {
                    "name": "Independent outpatient clinics in Tier-1 and Tier-2 Indian cities",
                    "description": "Small clinics handling high daily outpatient volume.",
                    "geography": "India",
                    "estimated_size_note": "Over 1.2 million clinics referenced in evidence.",
                    "source_ids": ["SRC002"],
                }
            ],
            "pain_points": [
                {
                    "pain_point": "Manual GST reconciliation and delayed claim payouts",
                    "affected_segment": "Independent outpatient clinics",
                    "evidence_summary": (
                        "Clinic administrators report fragmented billing and reconciliation errors."
                    ),
                    "source_ids": ["SRC003"],
                }
            ],
            "demand_signals": [
                {
                    "signal": "Rising SaaS adoption across outpatient practices",
                    "signal_type": "adoption",
                    "evidence_summary": (
                        "Industry report highlights double-digit CAGR in India clinic software."
                    ),
                    "source_ids": ["SRC002"],
                }
            ],
            "industry_opportunities": [
                {
                    "title": "Unified billing and GST compliance workflow",
                    "description": (
                        "Combining appointment billing with automated tax filing addresses "
                        "an underserved SMB clinic niche."
                    ),
                    "category": "workflow_inefficiency",
                    "source_ids": ["SRC003"],
                }
            ],
            "geographic_opportunities": [
                {
                    "geography": "India",
                    "rationale": (
                        "Rapid clinic digitization and strong forecast CAGR make India an "
                        "attractive beachhead market."
                    ),
                    "maturity_signal": "Emerging high-growth digital health adoption",
                    "source_ids": ["SRC002"],
                }
            ],
            "limitations": [
                "Publicly available snippets do not separate standalone billing from "
                "full EHR spend."
            ],
        },
    }


def _sample_tavily_items() -> list[TavilySearchItem]:
    return [
        TavilySearchItem(
            title=(
                "Global Independent Clinic Healthcare Practice Management "
                "Software Market Report 2024"
            ),
            url="https://www.grandviewresearch.com/industry-analysis/practice-management?utm_source=test",
            content=(
                "The global independent clinic healthcare practice management software "
                "market size was valued at "
                "$15.4 billion in 2024 and is expected to grow at a CAGR of 10.8% "
                "from 2025 to 2030."
            ),
            relevance_score=0.95,
            published_date="2024-11-15",
            domain="grandviewresearch.com",
        ),
        TavilySearchItem(
            title="India Independent Clinic Healthcare Practice Management Software Market Outlook",
            url="https://www.ibef.org/industry/healthcare-india-software-report",
            content=(
                "The India independent clinic healthcare practice management software "
                "market reached $1.2 billion in 2024 "
                "with a projected CAGR of 14.2% from 2025 to 2030 across 1.2 million clinics."
            ),
            relevance_score=0.91,
            published_date="2025-01-10",
            domain="ibef.org",
        ),
        TavilySearchItem(
            title="Why Independent Clinics Struggle With Billing and GST",
            url="https://www.reddit.com/r/indianmedschool/comments/clinic_billing_pain",
            content=(
                "Clinic owners describe manual GST invoicing and payment reconciliation as "
                "their top operational bottleneck each month."
            ),
            relevance_score=0.82,
            published_date=None,
            domain="reddit.com",
        ),
    ]


# ---------------------------------------------------------------------------
# 1 & 2. Input and Output Schema Validation
# ---------------------------------------------------------------------------


def test_request_schema_validation_accepts_valid_and_normalizes() -> None:
    req = MarketAnalysisRequest(
        idea_id="  idea-42  ",
        idea="   An AI procurement assistant for independent manufacturing SMBs in Germany.  ",
        target_geography="  Germany ",
        currency="eur",
        pricing_hint_annual=1800.0,
    )
    assert req.idea_id == "idea-42"
    assert req.target_geography == "Germany"
    assert req.currency == "EUR"
    assert req.pricing_hint_annual == 1800.0


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"idea": "Too short", "target_geography": "India"},
        {"idea": "   " * 10, "target_geography": "India"},
        {"idea": "A valid startup idea description with enough text.", "target_geography": " "},
        {
            "idea": "A valid startup idea description with enough text.",
            "target_geography": "India",
            "pricing_hint_annual": -500.0,
        },
        {
            "idea": "A valid startup idea description with enough text.",
            "target_geography": "India",
            "max_results_per_query": 20,
        },
    ],
)
def test_request_schema_rejects_invalid_inputs(bad_kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        MarketAnalysisRequest(**bad_kwargs)


def test_market_size_breakdown_enforces_som_le_sam_le_tam() -> None:
    with pytest.raises(ValidationError, match="Market sizing hierarchy violated"):
        MarketSizeBreakdown(
            currency="USD",
            tam=MarketSizeEstimate(
                value=1.0,
                unit="billion",
                currency="USD",
                method=MarketSizingMethod.TOP_DOWN,
                geography="Global",
                source_ids=["SRC001"],
            ),
            sam=MarketSizeEstimate(
                value=2.5,
                unit="billion",
                currency="USD",
                method=MarketSizingMethod.TOP_DOWN,
                geography="India",
                source_ids=["SRC002"],
            ),
            som=MarketSizeEstimate(
                value=None,
                unit=None,
                currency="USD",
                method=MarketSizingMethod.UNAVAILABLE,
                geography="India",
                unavailable_reason="Unavailable",
            ),
        )


def test_market_size_estimate_rejects_negative_and_nan_values() -> None:
    with pytest.raises(ValidationError):
        MarketSizeEstimate(
            value=-10.0,
            unit="million",
            currency="USD",
            method=MarketSizingMethod.TOP_DOWN,
            geography="India",
        )
    with pytest.raises(ValidationError):
        MarketSizeEstimate(
            value=math.nan,
            unit="million",
            currency="USD",
            method=MarketSizingMethod.TOP_DOWN,
            geography="India",
        )


# ---------------------------------------------------------------------------
# 3 & 4. Market Identification & Query Generation
# ---------------------------------------------------------------------------


def test_market_identification_uses_llm_and_preserves_target_geography() -> None:
    llm_service = LLMFallbackService(
        primary_provider=_FakeLLMProvider(responses=_sample_llm_responses()),
        enable_fallback=False,
    )
    planner = MarketQueryPlanner(llm_service=llm_service)
    overview, meta, limitations = planner.identify_market(_sample_request())

    assert overview.industry == "Healthcare"
    assert overview.business_model == "B2B SaaS"
    assert overview.target_geography[0] == "India"
    assert meta is not None and meta.provider == "gemini"
    assert limitations == []


def test_market_identification_falls_back_deterministically_when_llm_fails() -> None:
    llm_service = LLMFallbackService(
        primary_provider=_FakeLLMProvider(default_error=GeminiUnavailableError("503")),
        fallback_provider=_FakeLLMProvider(
            provider_name="groq",
            default_error=GroqUnavailableError("503"),
        ),
        enable_fallback=True,
    )
    planner = MarketQueryPlanner(llm_service=llm_service)
    overview, meta, limitations = planner.identify_market(_sample_request())

    assert overview.industry == "Healthcare"
    assert overview.target_geography[0] == "India"
    assert meta is None
    assert any("deterministic" in lim.lower() for lim in limitations)


def test_query_planner_covers_diverse_categories_and_deduplicates() -> None:
    llm_service = LLMFallbackService(
        primary_provider=_FakeLLMProvider(responses=_sample_llm_responses()),
        enable_fallback=False,
    )
    planner = MarketQueryPlanner(llm_service=llm_service)
    req = _sample_request(max_queries=10)
    overview = MarketOverview(
        industry="Healthcare",
        sub_industry="Clinic Management Software",
        business_model="B2B SaaS",
        target_geography=["India", "Global"],
        target_customer_segments=["Independent clinics"],
    )
    plan, meta, _ = planner.plan_queries(req, overview)

    assert meta is not None
    assert len(plan.queries) == 10
    categories = {q.category for q in plan.queries}
    assert MarketQueryCategory.GLOBAL_MARKET_SIZE in categories
    assert MarketQueryCategory.TARGET_COUNTRY_MARKET_SIZE in categories
    assert MarketQueryCategory.MARKET_GROWTH_CAGR in categories
    assert MarketQueryCategory.OFFICIAL_STATISTICS in categories
    normalized_queries = [q.query.casefold() for q in plan.queries]
    assert len(normalized_queries) == len(set(normalized_queries))


# ---------------------------------------------------------------------------
# 5 & 6. Search Result Processing, URL Deduplication & Tavily Failure Handling
# ---------------------------------------------------------------------------


def test_search_executor_deduplicates_canonical_urls_and_preserves_metadata() -> None:
    dup_a = TavilySearchItem(
        title="Global Report",
        url="https://www.statista.com/report/clinic-saas/?utm_source=google&ref=abc",
        content="Short snippet.",
        relevance_score=0.72,
        domain="statista.com",
    )
    dup_b = TavilySearchItem(
        title="Global Report Full",
        url="https://www.statista.com/report/clinic-saas/",
        content="Much longer snippet reporting global market size of $15.4 billion in 2024.",
        relevance_score=0.94,
        published_date="2024-10-01",
        domain="statista.com",
    )
    bad_url_item = TavilySearchItem(
        title="Broken",
        url="ftp://invalid.example.com/file",
        content="Should be ignored.",
    )
    fake_tavily = _FakeTavilyProvider(
        results_by_query={
            "query 1": [dup_a, bad_url_item],
            "query 2": [dup_b],
        }
    )
    plan = MarketQueryPlan(
        market_overview=MarketOverview(
            industry="Healthcare",
            sub_industry="Clinic Software",
            business_model="B2B SaaS",
            target_geography=["India"],
        ),
        queries=[
            MarketSearchQuery(
                query="query 1",
                category=MarketQueryCategory.GLOBAL_MARKET_SIZE,
                rationale="Global size",
                geography_scope="Global",
            ),
            MarketSearchQuery(
                query="query 2",
                category=MarketQueryCategory.MARKET_GROWTH_CAGR,
                rationale="Growth rate",
                geography_scope="Global",
            ),
        ],
    )
    executor = MarketSearchExecutor(tavily_provider=fake_tavily)  # type: ignore[arg-type]
    report = executor.execute(plan, max_results_per_query=3)

    assert report.successful_queries == 2
    assert report.failed_queries == 0
    assert report.raw_results_count == 3
    assert report.deduplicated_results_count == 1
    hit = report.hits[0]
    assert hit.relevance_score == 0.94
    assert hit.published_date == "2024-10-01"
    assert "Much longer snippet" in hit.content
    assert hit.matched_queries == ["query 1", "query 2"]
    assert set(hit.matched_categories) == {
        MarketQueryCategory.GLOBAL_MARKET_SIZE,
        MarketQueryCategory.MARKET_GROWTH_CAGR,
    }


def test_search_executor_handles_partial_and_auth_tavily_failures() -> None:
    fake_tavily = _FakeTavilyProvider(
        results_by_query={
            "global clinic market": TavilyTimeoutError("timed out"),
            "india clinic market": [
                TavilySearchItem(
                    title="Valid Hit",
                    url="https://www.ibef.org/market",
                    content="India market size is $2.5 billion.",
                    relevance_score=0.88,
                )
            ],
        }
    )
    plan = MarketQueryPlan(
        market_overview=MarketOverview(
            industry="Healthcare",
            sub_industry="Clinic Software",
            business_model="B2B SaaS",
            target_geography=["India"],
        ),
        queries=[
            MarketSearchQuery(
                query="global clinic market",
                category=MarketQueryCategory.GLOBAL_MARKET_SIZE,
                rationale="Global",
                geography_scope="Global",
            ),
            MarketSearchQuery(
                query="india clinic market",
                category=MarketQueryCategory.TARGET_COUNTRY_MARKET_SIZE,
                rationale="India",
                geography_scope="India",
            ),
        ],
    )
    executor = MarketSearchExecutor(tavily_provider=fake_tavily)  # type: ignore[arg-type]
    report = executor.execute(plan)

    assert report.successful_queries == 1
    assert report.failed_queries == 1
    assert report.errors[0].error_type == "timeout"
    assert report.deduplicated_results_count == 1

    # Auth error should abort remaining queries immediately without fabricating hits
    auth_tavily = _FakeTavilyProvider(default_results=TavilyAuthError("bad key"))
    auth_executor = MarketSearchExecutor(tavily_provider=auth_tavily)  # type: ignore[arg-type]
    auth_report = auth_executor.execute(plan)
    assert auth_report.total_queries_executed == 1
    assert auth_report.successful_queries == 0
    assert auth_report.hits == []
    assert auth_report.errors[0].error_type == "auth_error"


# ---------------------------------------------------------------------------
# 7. Evidence Extraction
# ---------------------------------------------------------------------------


def test_evidence_extractor_extracts_facts_and_never_marks_tavily_verified() -> None:
    report = MarketSearchReport(
        total_queries_planned=2,
        total_queries_executed=2,
        successful_queries=2,
        failed_queries=0,
        raw_results_count=2,
        deduplicated_results_count=2,
        hits=[
            MarketSearchHit(
                title="MSME Official Census",
                url="https://msme.gov.in/reports/2024-census",
                canonical_url="https://msme.gov.in/reports/2024-census",
                content=(
                    "India has 63 million MSMEs in 2024 with average annual spend of "
                    "$400 per year on compliance software and adoption rate of 25%."
                ),
                domain="msme.gov.in",
                published_date="2024-09-01",
                relevance_score=0.92,
                matched_queries=["msme census india"],
                matched_categories=[MarketQueryCategory.OFFICIAL_STATISTICS],
            ),
            MarketSearchHit(
                title="Random Blog Post",
                url="https://unknownstartupblog.example/post",
                canonical_url="https://unknownstartupblog.example/post",
                content=(
                    "Global market grew by 11.5% and is projected at a CAGR of 16.4% 2025-2030."
                ),
                domain="unknownstartupblog.example",
                published_date=None,
                relevance_score=0.65,
                matched_queries=["growth rate"],
                matched_categories=[MarketQueryCategory.MARKET_GROWTH_CAGR],
            ),
        ],
    )
    extractor = MarketEvidenceExtractor()
    evidence = extractor.extract(report, target_geography="India")

    assert len(evidence) == 2
    first, second = evidence
    assert first.source_id == "SRC001"
    assert first.publisher == "Ministry of MSME (India)"
    assert first.reliability == EvidenceReliability.OFFICIAL_STATISTICS
    assert first.evidence_type == EvidenceType.PUBLISHED_STATISTIC
    assert "not independently" in first.reliability_note.lower()

    metric_types = {f.metric_type for f in first.numeric_facts}
    assert NumericMetricType.CUSTOMER_COUNT in metric_types
    assert NumericMetricType.SPENDING_OR_ARPU in metric_types
    assert NumericMetricType.MARKET_SHARE in metric_types

    assert second.source_id == "SRC002"
    assert second.publisher is None  # Never fabricated for unknown domain
    assert second.published_date is None  # Never guessed
    assert second.reliability == EvidenceReliability.UNVERIFIED
    cagr_facts = [f for f in second.numeric_facts if f.metric_type == NumericMetricType.CAGR]
    assert len(cagr_facts) == 1
    assert cagr_facts[0].value == 16.4
    assert cagr_facts[0].forecast_period == "2025-2030"


# ---------------------------------------------------------------------------
# 8, 9, 10, 11, 12. Deterministic TAM/SAM/SOM Calculations & Edge Cases
# ---------------------------------------------------------------------------


def test_deterministic_bottom_up_tam_sam_som_calculation() -> None:
    sizer = MarketSizer()
    breakdown = sizer.calculate_bottom_up(
        total_customers=1_000_000,
        annual_revenue_per_customer=500.0,
        currency="USD",
        geography="India",
        source_ids=["SRC001", "SRC002"],
        year=2024,
        serviceable_customers=250_000,
        obtainable_customers=10_000,
    )
    assert breakdown.tam.method == MarketSizingMethod.BOTTOM_UP
    assert breakdown.tam.value == 500.0
    assert breakdown.tam.unit == "million"
    assert breakdown.sam.value == 125.0
    assert breakdown.sam.unit == "million"
    assert breakdown.som.value == 5.0
    assert breakdown.som.unit == "million"
    assert breakdown.tam.calculation is not None
    assert "1,000,000" in breakdown.tam.calculation


def test_deterministic_top_down_tam_sam_som_from_evidence() -> None:
    evidence = [
        MarketEvidenceItem(
            source_id="SRC001",
            title="Global SME Accounting Software Market",
            url="https://www.grandviewresearch.com/report",
            publisher="Grand View Research",
            claim="Global SME accounting software market is $15.4 billion in 2024.",
            numeric_facts=extract_numeric_facts(
                "Global SME accounting software market is $15.4 billion in 2024.",
                target_geography="India",
            ),
            currency="USD",
            unit="billion",
            geography="Global",
            reporting_period="2024",
            evidence_type=EvidenceType.INDUSTRY_ESTIMATE,
            reliability=EvidenceReliability.INDUSTRY_REPORT,
            reliability_note="Unverified web search result.",
        ),
        MarketEvidenceItem(
            source_id="SRC002",
            title="India SME Accounting Software Market",
            url="https://www.ibef.org/report",
            publisher="India Brand Equity Foundation",
            claim="India SME accounting software market is $1.2 billion in 2024.",
            numeric_facts=extract_numeric_facts(
                "India SME accounting software market is $1.2 billion in 2024.",
                target_geography="India",
            ),
            currency="USD",
            unit="billion",
            geography="India",
            reporting_period="2024",
            evidence_type=EvidenceType.INDUSTRY_ESTIMATE,
            reliability=EvidenceReliability.INDUSTRY_REPORT,
            reliability_note="Unverified web search result.",
        ),
    ]
    sizer = MarketSizer()
    breakdown = sizer.estimate_from_evidence(evidence, target_geography="India")

    assert breakdown.currency == "USD"
    assert breakdown.tam.method == MarketSizingMethod.TOP_DOWN
    assert breakdown.tam.value == 15.4
    assert breakdown.tam.unit == "billion"
    assert breakdown.tam.geography == "Global"
    assert breakdown.sam.method == MarketSizingMethod.TOP_DOWN
    assert breakdown.sam.value == 1.2
    assert breakdown.sam.unit == "billion"
    assert breakdown.sam.geography == "India"
    assert breakdown.tam.source_ids == ["SRC001"]
    assert breakdown.sam.source_ids == ["SRC002"]
    # SOM must stay None when no capture share is sourced
    assert breakdown.som.value is None
    assert breakdown.som.method == MarketSizingMethod.UNAVAILABLE
    assert breakdown.som.unavailable_reason is not None


def test_market_sizer_missing_data_returns_none_with_clear_reason() -> None:
    sizer = MarketSizer()
    breakdown = sizer.estimate_from_evidence([], target_geography="India")

    assert breakdown.tam.value is None
    assert breakdown.sam.value is None
    assert breakdown.som.value is None
    assert breakdown.tam.method == MarketSizingMethod.UNAVAILABLE
    assert breakdown.tam.unavailable_reason is not None
    assert "insufficient" in breakdown.tam.unavailable_reason.lower()


def test_market_sizer_rejects_invalid_numeric_inputs() -> None:
    sizer = MarketSizer()
    with pytest.raises(ValueError, match="positive finite"):
        sizer.calculate_bottom_up(
            total_customers=-100,
            annual_revenue_per_customer=500,
            currency="USD",
            geography="India",
            source_ids=["SRC001"],
        )
    with pytest.raises(ValueError, match="positive finite"):
        sizer.calculate_bottom_up(
            total_customers=1000,
            annual_revenue_per_customer=float("inf"),
            currency="USD",
            geography="India",
            source_ids=["SRC001"],
        )
    with pytest.raises(ValueError, match="between 0 and 1"):
        sizer.calculate_bottom_up(
            total_customers=1000,
            annual_revenue_per_customer=100,
            currency="USD",
            geography="India",
            source_ids=["SRC001"],
            serviceable_share=1.5,
        )


def test_market_sizer_detects_inconsistent_and_diverging_sources() -> None:
    evidence = [
        MarketEvidenceItem(
            source_id="SRC001",
            url="https://a.example.com/global",
            title="Global SME Accounting Software Market",
            claim="Global SME accounting software market size is $2.0 billion in 2024.",
            numeric_facts=extract_numeric_facts(
                "Global SME accounting software market size is $2.0 billion in 2024.",
                target_geography="India",
            ),
            currency="USD",
            unit="billion",
            geography="Global",
            evidence_type=EvidenceType.INDUSTRY_ESTIMATE,
            reliability=EvidenceReliability.INDUSTRY_REPORT,
            reliability_note="Unverified.",
        ),
        MarketEvidenceItem(
            source_id="SRC002",
            url="https://b.example.com/global",
            title="Global SME Accounting Software Market",
            claim="Global SME accounting software market size is $6.0 billion in 2024.",
            numeric_facts=extract_numeric_facts(
                "Global SME accounting software market size is $6.0 billion in 2024.",
                target_geography="India",
            ),
            currency="USD",
            unit="billion",
            geography="Global",
            evidence_type=EvidenceType.INDUSTRY_ESTIMATE,
            reliability=EvidenceReliability.INDUSTRY_REPORT,
            reliability_note="Unverified.",
        ),
        MarketEvidenceItem(
            source_id="SRC003",
            url="https://c.example.com/india",
            title="India SME Accounting Software Market",
            claim="India SME accounting software market size is $9.0 billion in 2024.",
            numeric_facts=extract_numeric_facts(
                "India SME accounting software market size is $9.0 billion in 2024.",
                target_geography="India",
            ),
            currency="USD",
            unit="billion",
            geography="India",
            evidence_type=EvidenceType.INDUSTRY_ESTIMATE,
            reliability=EvidenceReliability.INDUSTRY_REPORT,
            reliability_note="Unverified.",
        ),
    ]
    sizer = MarketSizer()
    breakdown = sizer.estimate_from_evidence(evidence, target_geography="India")

    # Median global TAM is 4.0B; India 9.0B > 4.0B must NOT produce invalid SAM > TAM
    assert breakdown.tam.value == 4.0
    assert breakdown.sam.value is None
    assert breakdown.sam.method == MarketSizingMethod.UNAVAILABLE
    assert len(breakdown.discrepancies) >= 2
    assert any("diverge" in d.lower() for d in breakdown.discrepancies)
    assert any("exceeds" in d.lower() for d in breakdown.discrepancies)


def _sizing_evidence(
    source_id: str,
    facts: list[ExtractedNumericFact],
    *,
    reliability: EvidenceReliability = EvidenceReliability.INDUSTRY_REPORT,
    title: str | None = None,
) -> MarketEvidenceItem:
    return MarketEvidenceItem(
        source_id=source_id,
        title=title or (facts[0].raw_excerpt if facts else ""),
        url=f"https://example.com/{source_id.lower()}",
        claim="Numeric market research evidence.",
        numeric_facts=facts,
        evidence_type=EvidenceType.INDUSTRY_ESTIMATE,
        reliability=reliability,
        reliability_note="Source retrieved for market research.",
    )


def _market_fact(
    value: float, geography: str | None, year: int | None = 2024
) -> ExtractedNumericFact:
    return ExtractedNumericFact(
        metric_type=NumericMetricType.MARKET_SIZE,
        value=value, normalized_value=value * 1_000_000_000, unit="billion", currency="USD",
        geography=geography,
        year=year,
        raw_excerpt=(
            f"{geography or 'Market'} SME accounting software market size "
            f"${value} billion in {year or 'current period'}."
        ),
    )


def _serviceable_share(
    geography: str | None,
    *,
    year: int | None = 2024,
    forecast_period: str | None = None,
    excerpt: str | None = None,
) -> ExtractedNumericFact:
    return ExtractedNumericFact(
        metric_type=NumericMetricType.MARKET_SHARE,
        value=25,
        normalized_value=0.25,
        unit="percent",
        currency=None,
        geography=geography,
        year=year,
        forecast_period=forecast_period,
        raw_excerpt=excerpt or (
            f"{geography or 'Unscoped'} SME accounting software serviceable "
            f"market share is 25 percent in {year or forecast_period}."
        ),
    )


def test_unscoped_and_unverified_market_facts_cannot_drive_estimates() -> None:
    evidence = [
        _sizing_evidence("SRC001", [_market_fact(9.0, None)]),
        _sizing_evidence(
            "SRC002",
            [_market_fact(8.0, "Global")],
            reliability=EvidenceReliability.UNVERIFIED,
        ),
    ]
    result = MarketSizer().estimate_from_evidence(evidence, target_geography="India")
    assert result.tam.value is None
    assert result.tam.source_ids == []
    assert result.discrepancies


def test_unverified_evidence_alone_cannot_drive_market_estimate() -> None:
    result = MarketSizer().estimate_from_evidence(
        [
            _sizing_evidence(
                "SRC001",
                [_market_fact(3.0, "Global")],
                reliability=EvidenceReliability.UNVERIFIED,
            )
        ],
        target_geography="India",
    )
    assert result.tam.value is None
    assert result.sam.value is None
    assert result.som.value is None


def test_market_size_facts_from_different_years_are_not_combined() -> None:
    result = MarketSizer().estimate_from_evidence(
        [_sizing_evidence("SRC001", [_market_fact(2.0, "Global", 2023)]),
         _sizing_evidence("SRC002", [_market_fact(4.0, "Global", 2024)])],
        target_geography="India",
    )
    assert result.tam.value == 4.0
    assert result.tam.year == 2024
    assert result.tam.source_ids == ["SRC002"]
    assert result.sam.value is None


def test_adoption_percentage_is_not_serviceable_market_share() -> None:
    adoption = ExtractedNumericFact(
        metric_type=NumericMetricType.MARKET_SHARE, value=40, normalized_value=0.4,
        unit="percent", currency=None, geography="Global", year=2024,
        raw_excerpt="General adoption rate is 40 percent.",
    )
    result = MarketSizer().estimate_from_evidence(
        [_sizing_evidence("SRC001", [_market_fact(10.0, "Global"), adoption])],
        target_geography="India",
    )
    assert result.tam.value == 10.0
    assert result.sam.value is None
    assert result.tam.source_ids == ["SRC001"]


@pytest.mark.parametrize(
    "excerpt",
    [
        (
            "India SME accounting software serviceable market remains a priority; "
            "adoption reached 40%."
        ),
        (
            "India SME accounting software serviceable market remains a priority. "
            "Adoption rate reached 40%."
        ),
        "India SME accounting software serviceable market remains a priority with adoption at 40%.",
        "India SME accounting software serviceable market remains a priority at 40%.",
        "40% of the India SME accounting software serviceable market has adopted the new tool.",
    ],
)
def test_serviceability_in_another_clause_or_sentence_does_not_qualify_adoption_share(
    excerpt: str,
) -> None:
    adoption = ExtractedNumericFact(
        metric_type=NumericMetricType.MARKET_SHARE, value=40, normalized_value=0.4,
        unit="percent", currency=None, geography="India", year=2024, raw_excerpt=excerpt,
    )
    result = MarketSizer().estimate_from_evidence(
        [_sizing_evidence("SRC001", [_market_fact(10.0, "India")]),
         _sizing_evidence("SRC002", [adoption])],
        target_geography="India",
    )
    assert result.tam.value == 10.0
    assert result.sam.value is None


def test_percentage_explicitly_describing_serviceable_portion_is_accepted() -> None:
    serviceable_share = ExtractedNumericFact(
        metric_type=NumericMetricType.MARKET_SHARE, value=25, normalized_value=0.25,
        unit="percent", currency=None, geography="India", year=2024,
        raw_excerpt=(
            "India SME accounting software serviceable market accounts for 25% "
            "of the India market in 2024."
        ),
    )
    result = MarketSizer().estimate_from_evidence(
        [_sizing_evidence("SRC001", [_market_fact(10.0, "India")]),
         _sizing_evidence("SRC002", [serviceable_share])],
        target_geography="India",
    )
    assert result.sam.value == 2.5
    assert result.sam.source_ids == ["SRC001", "SRC002"]


@pytest.mark.parametrize(
    ("share", "expected_sam"),
    [
        (_serviceable_share("India"), 2.5),
        (_serviceable_share(None), None),
        (_serviceable_share("Australia"), None),
        (_serviceable_share("India", year=2023), None),
        (_serviceable_share("India", year=2025, forecast_period="2025-2031"), None),
    ],
)
def test_top_down_serviceable_share_requires_matching_scope_and_period(
    share: ExtractedNumericFact, expected_sam: float | None,
) -> None:
    tam = _market_fact(10.0, "India")
    if share.forecast_period:
        tam = tam.model_copy(update={"year": 2025, "forecast_period": "2025-2030"})
    result = MarketSizer().estimate_from_evidence(
        [_sizing_evidence("SRC001", [tam]), _sizing_evidence("SRC002", [share])],
        target_geography="India",
    )
    assert result.tam.value is not None
    assert result.sam.value == expected_sam
    if expected_sam is not None:
        assert result.sam.source_ids == ["SRC001", "SRC002"]


def test_bottom_up_serviceable_share_requires_matching_scope_and_period() -> None:
    count = ExtractedNumericFact(
        metric_type=NumericMetricType.CUSTOMER_COUNT, value=1000, normalized_value=1000,
        unit="customers", geography="India", year=2024,
        raw_excerpt="India SMEs have 1000 customers for accounting software in 2024.",
    )
    arpu = ExtractedNumericFact(
        metric_type=NumericMetricType.SPENDING_OR_ARPU, value=100, normalized_value=1200,
        unit="currency_per_month", currency="USD", geography="India", year=2024,
        raw_excerpt=(
            "India small and medium enterprises pay $100 monthly for accounting "
            "software in 2024."
        ),
    )
    for share, expected_sam in [
        (_serviceable_share("India"), 300.0),
        (_serviceable_share(None), None),
        (_serviceable_share("Australia"), None),
        (_serviceable_share("India", year=2023), None),
    ]:
        result = MarketSizer().estimate_from_evidence(
            [_sizing_evidence("SRC001", [count]), _sizing_evidence("SRC002", [arpu]),
             _sizing_evidence("SRC003", [share])],
            target_geography="India",
        )
        assert result.tam.value == 1.2
        assert result.sam.value == expected_sam
        if expected_sam is not None:
            assert result.sam.source_ids == ["SRC001", "SRC002", "SRC003"]


def test_bottom_up_serviceable_share_rejects_mismatched_forecast_period() -> None:
    count = ExtractedNumericFact(
        metric_type=NumericMetricType.CUSTOMER_COUNT, value=1000, normalized_value=1000,
        unit="customers", geography="India", year=2025, forecast_period="2025-2030",
        raw_excerpt="India SMEs have 1000 customers for accounting software forecast 2025-2030.",
    )
    arpu = ExtractedNumericFact(
        metric_type=NumericMetricType.SPENDING_OR_ARPU, value=100, normalized_value=1200,
        unit="currency_per_month", currency="USD", geography="India", year=2025,
        forecast_period="2025-2030",
        raw_excerpt=(
            "India small and medium enterprises pay $100 monthly for accounting "
            "software forecast 2025-2030."
        ),
    )
    share = _serviceable_share("India", year=2025, forecast_period="2025-2031")
    result = MarketSizer().estimate_from_evidence(
        [_sizing_evidence("SRC001", [count]), _sizing_evidence("SRC002", [arpu]),
         _sizing_evidence("SRC003", [share])],
        target_geography="India",
    )
    assert result.tam.value == 1.2
    assert result.sam.value is None


def test_global_share_requires_explicit_target_share_of_global_baseline() -> None:
    global_tam = _market_fact(10.0, "Global")
    generic_global_share = _serviceable_share("Global")
    explicit_india_share = _serviceable_share(
        "India",
        excerpt=(
            "India SME accounting software serviceable market is 25 percent "
            "of the global market in 2024."
        ),
    )
    rejected = MarketSizer().estimate_from_evidence(
        [
            _sizing_evidence("SRC001", [global_tam]),
            _sizing_evidence("SRC002", [generic_global_share]),
        ],
        target_geography="India",
    )
    accepted = MarketSizer().estimate_from_evidence(
        [
            _sizing_evidence("SRC001", [global_tam]),
            _sizing_evidence("SRC002", [explicit_india_share]),
        ],
        target_geography="India",
    )
    assert rejected.sam.value is None
    assert accepted.sam.value == 2.5
    assert accepted.sam.geography == "India"


def test_global_share_relationship_must_be_in_the_percentage_clause() -> None:
    separated_relationship = _serviceable_share(
        "India",
        excerpt=(
            "India SME accounting software serviceable market is 25%; "
            "another estimate describes a share of the global market."
        ),
    )
    result = MarketSizer().estimate_from_evidence(
        [_sizing_evidence("SRC001", [_market_fact(10.0, "Global")]),
         _sizing_evidence("SRC002", [separated_relationship])],
        target_geography="India",
    )
    assert result.tam.value == 10.0
    assert result.sam.value is None


def test_unverified_serviceable_shares_are_reported_but_never_used() -> None:
    tam = _sizing_evidence("SRC001", [_market_fact(10.0, "India")])
    share_a = _sizing_evidence(
        "SRC002", [_serviceable_share("India")], reliability=EvidenceReliability.UNVERIFIED
    )
    share_b = _sizing_evidence(
        "SRC003", [_serviceable_share("India")], reliability=EvidenceReliability.UNVERIFIED
    )
    result = MarketSizer().estimate_from_evidence([tam, share_a, share_b], target_geography="India")
    explanations = [d for d in result.discrepancies if "UNVERIFIED market-share" in d]
    assert result.tam.value == 10.0
    assert result.sam.value is None
    assert len(explanations) == 1
    assert "SRC002" in explanations[0] and "SRC003" in explanations[0]


def test_bottom_up_unverified_serviceable_share_is_reported_but_never_used() -> None:
    count = ExtractedNumericFact(
        metric_type=NumericMetricType.CUSTOMER_COUNT, value=1000, normalized_value=1000,
        unit="customers", geography="India", year=2024,
        raw_excerpt="India SMEs have 1000 customers for accounting software in 2024.",
    )
    arpu = ExtractedNumericFact(
        metric_type=NumericMetricType.SPENDING_OR_ARPU, value=100, normalized_value=1200,
        unit="currency_per_month", currency="USD", geography="India", year=2024,
        raw_excerpt=(
            "India small and medium enterprises pay $100 monthly for accounting "
            "software in 2024."
        ),
    )
    unverified_share = _sizing_evidence(
        "SRC003", [_serviceable_share("India")], reliability=EvidenceReliability.UNVERIFIED
    )
    result = MarketSizer().estimate_from_evidence(
        [_sizing_evidence("SRC001", [count]), _sizing_evidence("SRC002", [arpu]), unverified_share],
        target_geography="India",
    )
    assert result.tam.value == 1.2
    assert result.sam.value is None
    assert len([d for d in result.discrepancies if "UNVERIFIED market-share" in d]) == 1
    assert "SRC003" in result.discrepancies[0]


def test_generic_business_category_cannot_join_distinct_market_definitions() -> None:
    global_fact = ExtractedNumericFact(
        metric_type=NumericMetricType.MARKET_SIZE, value=10, normalized_value=10_000_000_000,
        unit="billion", currency="USD", geography="Global", year=2024,
        raw_excerpt="Global SME business market size is $10 billion in 2024.",
    )
    india_fact = ExtractedNumericFact(
        metric_type=NumericMetricType.MARKET_SIZE, value=2, normalized_value=2_000_000_000,
        unit="billion", currency="USD", geography="India", year=2024,
        raw_excerpt="India SME business market size is $2 billion in 2024.",
    )
    result = MarketSizer().estimate_from_evidence(
        [_sizing_evidence("SRC001", [global_fact]), _sizing_evidence("SRC002", [india_fact])],
        target_geography="India",
    )
    assert result.tam.value is None
    assert result.sam.value is None


def test_generic_category_terms_alone_produce_unavailable_market_size() -> None:
    fact = ExtractedNumericFact(
        metric_type=NumericMetricType.MARKET_SIZE, value=10, normalized_value=10_000_000_000,
        unit="billion", currency="USD", geography="Global", year=2024,
        raw_excerpt=(
            "Global SME business industry sector solution company market size "
            "is $10 billion in 2024."
        ),
    )
    result = MarketSizer().estimate_from_evidence(
        [_sizing_evidence("SRC001", [fact])], target_geography="India"
    )
    assert result.tam.value is None
    assert result.sam.value is None


@pytest.mark.parametrize(
    "target_excerpt",
    [
        "India SME healthcare software market is $8 billion in 2024.",
        "India enterprise customers accounting software market is $8 billion in 2024.",
        "India SME and enterprise customers accounting software market is $8 billion in 2024.",
        "India market report is $8 billion in 2024.",
    ],
)
def test_top_down_rejects_different_or_ambiguous_market_definitions(target_excerpt: str) -> None:
    target = ExtractedNumericFact(
        metric_type=NumericMetricType.MARKET_SIZE, value=8, normalized_value=8_000_000_000,
        unit="billion", currency="USD", geography="India", year=2024,
        raw_excerpt=target_excerpt,
    )
    global_fact = _market_fact(10.0, "Global")
    result = MarketSizer().estimate_from_evidence(
        [_sizing_evidence("SRC001", [global_fact], title="Global SME Accounting Software Market"),
         _sizing_evidence("SRC002", [target])],
        target_geography="India",
    )
    assert result.tam.value == 10.0
    assert result.sam.value is None


def test_missing_market_definition_cannot_drive_estimate() -> None:
    fact = ExtractedNumericFact(
        metric_type=NumericMetricType.MARKET_SIZE, value=10, normalized_value=10_000_000_000,
        unit="billion", currency="USD", geography="Global", year=2024,
        raw_excerpt="Global market size is $10 billion in 2024.",
    )
    result = MarketSizer().estimate_from_evidence(
        [_sizing_evidence("SRC001", [fact], title="Global Market Report")],
        target_geography="India",
    )
    assert result.tam.value is None
    assert result.discrepancies


@pytest.mark.parametrize(
    ("count_text", "arpu_text", "should_match"),
    [
        ("India small and medium enterprises have 1000 customers for accounting software in 2024.",
         "India SMEs pay $100 monthly for accounting software in 2024.", True),
        ("India small business has 1000 customers for accounting software in 2024.",
         "India small businesses pay $100 monthly for accounting software in 2024.", True),
        ("India retail businesses have 1000 customers for retail services in 2024.",
         "India retail consumers pay $100 monthly for retail services in 2024.", False),
        ("India healthcare providers have 1000 customers for healthcare software in 2024.",
         "India healthcare patients pay $100 monthly for healthcare software in 2024.", False),
        ("India enterprise customers have 1000 accounts for accounting software in 2024.",
         "India small businesses pay $100 monthly for accounting software in 2024.", False),
        ("India SMEs and enterprise customers have 1000 accounts for accounting software in 2024.",
         "India SMEs pay $100 monthly for accounting software in 2024.", False),
        ("India customers have 1000 accounts for accounting software in 2024.",
         "India users pay $100 monthly for accounting software in 2024.", False),
    ],
)
def test_bottom_up_requires_exact_normalized_segment_identity(
    count_text: str, arpu_text: str, should_match: bool,
) -> None:
    count = ExtractedNumericFact(
        metric_type=NumericMetricType.CUSTOMER_COUNT, value=1000, normalized_value=1000,
        unit="customers", geography="India", year=2024, raw_excerpt=count_text,
    )
    arpu = ExtractedNumericFact(
        metric_type=NumericMetricType.SPENDING_OR_ARPU, value=100, normalized_value=1200,
        unit="currency_per_month", currency="USD", geography="India", year=2024,
        raw_excerpt=arpu_text,
    )
    result = MarketSizer().estimate_from_evidence(
        [_sizing_evidence("SRC001", [count]), _sizing_evidence("SRC002", [arpu])],
        target_geography="India",
    )
    assert (result.tam.value is not None) is should_match
    if should_match:
        assert result.tam.value == 1.2
        assert result.tam.source_ids == ["SRC001", "SRC002"]
        assert result.som.value is None


def test_bottom_up_needs_matching_target_geography_and_customer_segment() -> None:
    other_geo_count = ExtractedNumericFact(
        metric_type=NumericMetricType.CUSTOMER_COUNT, value=1000, normalized_value=1000,
        unit="customers", geography="Australia", year=2024,
        raw_excerpt="1000 Australia dental clinics are target customers.",
    )
    india_arpu = ExtractedNumericFact(
        metric_type=NumericMetricType.SPENDING_OR_ARPU, value=100, normalized_value=1200,
        unit="currency_per_month", currency="USD", geography="India", year=2024,
        raw_excerpt="India hospitals spend $100 per month per hospital.",
    )
    result = MarketSizer().estimate_from_evidence(
        [_sizing_evidence("SRC001", [other_geo_count]), _sizing_evidence("SRC002", [india_arpu])],
        target_geography="India",
    )
    assert result.tam.value is None
    assert result.tam.source_ids == []


def test_incompatible_segments_are_not_multiplied_and_som_stays_unavailable() -> None:
    count = ExtractedNumericFact(
        metric_type=NumericMetricType.CUSTOMER_COUNT, value=1000, normalized_value=1000,
        unit="customers", geography="India", year=2024,
        raw_excerpt="India dental clinics have 1000 customers.",
    )
    arpu = ExtractedNumericFact(
        metric_type=NumericMetricType.SPENDING_OR_ARPU, value=200, normalized_value=2400,
        unit="currency_per_month", currency="USD", geography="India", year=2024,
        raw_excerpt="India hospitals spend $200 per month per hospital.",
    )
    result = MarketSizer().estimate_from_evidence(
        [_sizing_evidence("SRC001", [count]), _sizing_evidence("SRC002", [arpu])],
        target_geography="India",
    )
    assert result.tam.value is None
    assert result.som.value is None


def test_unrelated_customer_count_does_not_enter_bottom_up_median() -> None:
    sme_count = ExtractedNumericFact(
        metric_type=NumericMetricType.CUSTOMER_COUNT, value=1000, normalized_value=1000,
        unit="customers", geography="India", year=2024,
        raw_excerpt="India SMEs have 1000 customers for accounting software in 2024.",
    )
    enterprise_count = ExtractedNumericFact(
        metric_type=NumericMetricType.CUSTOMER_COUNT, value=10000, normalized_value=10000,
        unit="customers", geography="India", year=2024,
        raw_excerpt=(
            "India enterprise customers have 10000 accounts for accounting "
            "software in 2024."
        ),
    )
    sme_arpu = ExtractedNumericFact(
        metric_type=NumericMetricType.SPENDING_OR_ARPU, value=100, normalized_value=1200,
        unit="currency_per_month", currency="USD", geography="India", year=2024,
        raw_excerpt=(
            "India small and medium enterprises pay $100 monthly for accounting "
            "software in 2024."
        ),
    )
    result = MarketSizer().estimate_from_evidence(
        [_sizing_evidence("SRC001", [sme_count]), _sizing_evidence("SRC002", [enterprise_count]),
         _sizing_evidence("SRC003", [sme_arpu])],
        target_geography="India",
    )
    assert result.tam.value == 1.2
    assert result.tam.source_ids == ["SRC001", "SRC003"]


# ---------------------------------------------------------------------------
# 13 & 14. Analyzer Anti-Hallucination, LLM Fallback & Failure Degradation
# ---------------------------------------------------------------------------


def test_analyzer_strips_hallucinated_source_ids_and_drops_unsupported_claims() -> None:
    hallucinating_output = {
        "trends": [
            {
                "trend": "Real grounded trend",
                "description": "Supported by SRC001 and a fabricated SRC999.",
                "source_ids": ["SRC001", "SRC999"],
            },
            {
                "trend": "Completely hallucinated trend",
                "description": "Only cites a non-existent source.",
                "source_ids": ["SRC404"],
            },
        ],
        "primary_segments": [],
        "pain_points": [],
        "demand_signals": [],
        "industry_opportunities": [],
        "geographic_opportunities": [],
        "limitations": [],
    }
    llm_service = LLMFallbackService(
        primary_provider=_FakeLLMProvider(
            responses={"EvidenceSynthesisLLMOutput": hallucinating_output}
        ),
        enable_fallback=False,
    )
    analyzer = MarketEvidenceAnalyzer(llm_service=llm_service)
    evidence = [
        MarketEvidenceItem(
            source_id="SRC001",
            title="Real Source",
            url="https://www.ibef.org/real",
            claim="India clinic software grew strongly.",
            evidence_type=EvidenceType.QUALITATIVE_FINDING,
            reliability=EvidenceReliability.INDUSTRY_REPORT,
            reliability_note="Unverified web result.",
        )
    ]
    sizer = MarketSizer()
    result = analyzer.analyze(
        request=_sample_request(),
        market_overview=MarketOverview(
            industry="Healthcare",
            sub_industry="Clinic Software",
            business_model="B2B SaaS",
            target_geography=["India"],
        ),
        evidence=evidence,
        market_size=sizer.estimate_from_evidence(evidence, target_geography="India"),
        market_growth=sizer.extract_growth_metrics(evidence),
    )

    assert len(result.trends) == 1
    assert result.trends[0].trend == "Real grounded trend"
    assert result.trends[0].source_ids == ["SRC001"]


def test_agent2_uses_groq_fallback_when_gemini_times_out() -> None:
    llm_service = LLMFallbackService(
        primary_provider=_FakeLLMProvider(
            provider_name="gemini",
            default_error=GeminiTimeoutError("Gemini timed out"),
        ),
        fallback_provider=_FakeLLMProvider(
            provider_name="groq",
            model="openai/gpt-oss-20b",
            responses=_sample_llm_responses(),
        ),
        enable_fallback=True,
    )
    fake_tavily = _FakeTavilyProvider(default_results=_sample_tavily_items())
    agent = MarketAnalysisAgent(
        llm_service=llm_service,
        tavily_provider=fake_tavily,  # type: ignore[arg-type]
    )
    result = agent.run(_sample_request())

    assert isinstance(result, MarketAnalysisResponse)
    assert result.agent == "market_analysis"
    assert result.status == MarketAnalysisStatus.COMPLETED
    assert result.execution_metadata.llm_calls["evidence_analysis"].provider == "groq"
    assert result.execution_metadata.llm_calls["evidence_analysis"].fallback_used is True
    assert result.market_size.tam.value == 15.4
    assert result.market_size.sam.value == 1.2
    assert result.market_growth.cagr is not None


def test_agent2_degrades_gracefully_when_all_llms_fail() -> None:
    llm_service = LLMFallbackService(
        primary_provider=_FakeLLMProvider(default_error=GeminiUnavailableError("503")),
        fallback_provider=_FakeLLMProvider(
            provider_name="groq",
            default_error=GroqUnavailableError("503"),
        ),
        enable_fallback=True,
    )
    fake_tavily = _FakeTavilyProvider(default_results=_sample_tavily_items())
    agent = MarketAnalysisAgent(
        llm_service=llm_service,
        tavily_provider=fake_tavily,  # type: ignore[arg-type]
    )
    result = agent.run(_sample_request())

    # Retrieved evidence and deterministic sizing must still be returned!
    assert result.status == MarketAnalysisStatus.PARTIAL
    assert result.execution_metadata.llm_degraded is True
    assert len(result.evidence) == 3
    assert result.market_size.tam.value == 15.4
    assert result.market_size.sam.value == 1.2
    assert any("llm synthesis failed" in lim.lower() for lim in result.limitations)


def test_agent2_handles_total_tavily_failure_without_fabricating_results() -> None:
    llm_service = LLMFallbackService(
        primary_provider=_FakeLLMProvider(responses=_sample_llm_responses()),
        enable_fallback=False,
    )
    failing_tavily = _FakeTavilyProvider(default_results=TavilyUnavailableError("503"))
    agent = MarketAnalysisAgent(
        llm_service=llm_service,
        tavily_provider=failing_tavily,  # type: ignore[arg-type]
    )
    result = agent.run(_sample_request())

    assert result.status == MarketAnalysisStatus.FAILED
    assert result.overall_confidence == ConfidenceLevel.LOW
    assert result.evidence == []
    assert result.market_size.tam.value is None
    assert result.market_size.sam.value is None
    assert result.market_size.som.value is None
    assert result.execution_metadata.search_degraded is True
    assert any("failed" in lim.lower() for lim in result.limitations)
