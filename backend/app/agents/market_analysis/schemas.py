"""Pydantic v2 schemas for Agent 2 — Market Analysis Agent."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.providers.llm_router import LLMExecutionMetadata


class MarketAnalysisStatus(StrEnum):
    """Overall execution status of a Market Analysis Agent run."""

    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"


class MarketSizingMethod(StrEnum):
    """Deterministic methodology used for a TAM/SAM/SOM estimate."""

    BOTTOM_UP = "bottom_up"
    TOP_DOWN = "top_down"
    UNAVAILABLE = "unavailable"


class EvidenceReliability(StrEnum):
    """Source reliability classification (Tavily retrieval is never marked verified)."""

    OFFICIAL_STATISTICS = "official_statistics"
    INDUSTRY_REPORT = "industry_report"
    SECONDARY_RESEARCH = "secondary_research"
    CUSTOMER_SIGNAL = "customer_signal"
    UNVERIFIED = "unverified"


class EvidenceType(StrEnum):
    """Distinguishes directly sourced facts from estimates, qualitative signals, and assumptions."""

    PUBLISHED_STATISTIC = "published_statistic"
    INDUSTRY_ESTIMATE = "industry_estimate"
    QUALITATIVE_FINDING = "qualitative_finding"
    CUSTOMER_FEEDBACK = "customer_feedback"
    CALCULATION_ASSUMPTION = "calculation_assumption"


class MarketQueryCategory(StrEnum):
    """Focused market research angles covered by Agent 2."""

    GLOBAL_MARKET_SIZE = "global_market_size"
    TARGET_COUNTRY_MARKET_SIZE = "target_country_market_size"
    INDUSTRY_MARKET_SIZE = "industry_market_size"
    MARKET_GROWTH_CAGR = "market_growth_cagr"
    CUSTOMER_SEGMENTS = "customer_segments"
    CUSTOMER_PAIN_POINTS = "customer_pain_points"
    MARKET_DEMAND = "market_demand"
    INDUSTRY_TRENDS = "industry_trends"
    INDUSTRY_OPPORTUNITIES = "industry_opportunities"
    OFFICIAL_STATISTICS = "official_statistics"


class NumericMetricType(StrEnum):
    """Structured metric categories extracted deterministically from evidence snippets."""

    MARKET_SIZE = "market_size"
    CAGR = "cagr"
    HISTORICAL_GROWTH = "historical_growth"
    CUSTOMER_COUNT = "customer_count"
    SPENDING_OR_ARPU = "spending_or_arpu"
    MARKET_SHARE = "market_share"


class ConfidenceLevel(StrEnum):
    """Overall confidence in the market analysis based on evidence depth and coverage."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


_SCALE_MULTIPLIERS: dict[str, float] = {
    "unit": 1.0,
    "units": 1.0,
    "usd": 1.0,
    "inr": 1.0,
    "eur": 1.0,
    "gbp": 1.0,
    "thousand": 1_000.0,
    "k": 1_000.0,
    "lakh": 100_000.0,
    "lakhs": 100_000.0,
    "million": 1_000_000.0,
    "crore": 10_000_000.0,
    "crores": 10_000_000.0,
    "billion": 1_000_000_000.0,
    "trillion": 1_000_000_000_000.0,
}


def _to_base_scale(value: float, unit: str | None) -> float | None:
    """Convert a monetary magnitude with a known scale unit to base currency units."""
    if unit is None:
        return None
    normalized = unit.strip().lower()
    multiplier = _SCALE_MULTIPLIERS.get(normalized)
    if multiplier is None:
        return None
    return value * multiplier


def _normalize_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _validate_finite(value: float | None, *, allow_negative: bool = False) -> float | None:
    if value is None:
        return None
    if not math.isfinite(value):
        raise ValueError("Numeric values must be finite.")
    if not allow_negative and value < 0:
        raise ValueError("Numeric value cannot be negative.")
    return value


class MarketAnalysisRequest(BaseModel):
    """Input payload for running Agent 2 (Market Analysis Agent)."""

    model_config = ConfigDict(str_strip_whitespace=True)

    idea_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional caller-supplied identifier for tracing this startup idea.",
    )
    idea: str = Field(
        ...,
        min_length=20,
        max_length=4000,
        description="Clear description of the startup idea, problem, solution, and target users.",
    )
    target_geography: str = Field(
        ...,
        min_length=2,
        max_length=120,
        description="Primary target country, region, or market geography (e.g., 'India', 'US').",
    )
    target_customer: str | None = Field(
        default=None,
        max_length=300,
        description="Optional explicit target customer segment or buyer persona.",
    )
    industry_hint: str | None = Field(
        default=None,
        max_length=160,
        description="Optional industry or vertical hint to focus market identification.",
    )
    business_model_hint: str | None = Field(
        default=None,
        max_length=160,
        description="Optional business model hint (e.g., 'B2B SaaS', 'Marketplace').",
    )
    pricing_hint_annual: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Optional annual revenue per customer hint used transparently as a declared "
            "user assumption for bottom-up market sizing when customer counts are sourced."
        ),
    )
    currency: str | None = Field(
        default=None,
        min_length=3,
        max_length=10,
        description="Optional ISO currency code preference (e.g., 'USD', 'INR', 'EUR').",
    )
    max_results_per_query: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Maximum number of Tavily search results requested per query.",
    )
    max_queries: int = Field(
        default=10,
        ge=3,
        le=12,
        description="Maximum number of market research queries executed in a single run.",
    )
    search_depth: Literal["basic", "advanced"] = Field(
        default="basic",
        description="Tavily search depth ('basic' or 'advanced').",
    )

    @field_validator("idea")
    @classmethod
    def validate_idea_not_blank(cls, value: str) -> str:
        if len(value.strip()) < 20:
            raise ValueError("idea must contain at least 20 non-whitespace characters.")
        return value.strip()

    @field_validator("target_geography")
    @classmethod
    def validate_geography_not_blank(cls, value: str) -> str:
        if len(value.strip()) < 2:
            raise ValueError("target_geography must contain at least 2 non-whitespace characters.")
        return value.strip()

    @field_validator("idea_id", "target_customer", "industry_hint", "business_model_hint")
    @classmethod
    def normalize_optional_strings(cls, value: str | None) -> str | None:
        return _normalize_optional_text(value)

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str | None) -> str | None:
        cleaned = _normalize_optional_text(value)
        return cleaned.upper() if cleaned else None

    @field_validator("pricing_hint_annual")
    @classmethod
    def validate_pricing_hint(cls, value: float | None) -> float | None:
        return _validate_finite(value, allow_negative=False)


class MarketOverview(BaseModel):
    """Structured market context identified for the startup idea."""

    model_config = ConfigDict(str_strip_whitespace=True)

    industry: str = Field(..., min_length=2, description="Primary industry vertical.")
    sub_industry: str = Field(..., min_length=2, description="Specific sub-industry or niche.")
    business_model: str = Field(
        ...,
        min_length=2,
        description="Likely business model (e.g., B2B SaaS, D2C, Marketplace).",
    )
    target_geography: list[str] = Field(
        default_factory=list,
        min_length=1,
        description="Target geographies researched, starting with the primary geography.",
    )
    target_customer_segments: list[str] = Field(
        default_factory=list,
        description="Initial target customer segments identified for research.",
    )


class MarketSearchQuery(BaseModel):
    """Single targeted market research query."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(..., min_length=4, max_length=300, description="Web search query text.")
    category: MarketQueryCategory = Field(
        ...,
        description="Market research dimension targeted by this query.",
    )
    rationale: str = Field(
        ...,
        min_length=4,
        description="Why this query is needed for the market analysis.",
    )
    geography_scope: str = Field(
        ...,
        min_length=2,
        description="Geographic focus of the query (e.g., 'India', 'Global').",
    )


class MarketQueryPlan(BaseModel):
    """Structured set of planned market research queries."""

    model_config = ConfigDict(str_strip_whitespace=True)

    market_overview: MarketOverview
    queries: list[MarketSearchQuery] = Field(
        ...,
        min_length=1,
        description="Deduplicated, focused market research queries.",
    )


class MarketSearchHit(BaseModel):
    """Deduplicated web search result returned by the MarketSearchExecutor."""

    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(default="", description="Source page title.")
    url: str = Field(..., min_length=1, description="Original HTTP(S) URL of the source.")
    canonical_url: str = Field(..., min_length=1, description="Canonical URL used for dedup.")
    content: str = Field(default="", description="Retrieved snippet/content (untrusted data).")
    domain: str | None = Field(default=None, description="Normalized lowercase source domain.")
    published_date: str | None = Field(
        default=None,
        description="Publication date returned by search metadata, if available.",
    )
    relevance_score: float | None = Field(
        default=None,
        description="Highest search engine relevance score observed for this URL.",
    )
    matched_queries: list[str] = Field(default_factory=list)
    matched_categories: list[MarketQueryCategory] = Field(default_factory=list)


class MarketSearchError(BaseModel):
    """Safe, secret-free record of a failed web search query."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(..., description="Query that failed.")
    category: MarketQueryCategory = Field(..., description="Category of the failed query.")
    error_type: str = Field(..., description="Safe error category (e.g., timeout, rate_limit).")
    message: str = Field(..., description="Safe human-readable error message.")


class MarketSearchReport(BaseModel):
    """Aggregated outcome of executing a MarketQueryPlan through Tavily."""

    model_config = ConfigDict(str_strip_whitespace=True)

    total_queries_planned: int = Field(..., ge=0)
    total_queries_executed: int = Field(..., ge=0)
    successful_queries: int = Field(..., ge=0)
    failed_queries: int = Field(..., ge=0)
    raw_results_count: int = Field(..., ge=0)
    deduplicated_results_count: int = Field(..., ge=0)
    hits: list[MarketSearchHit] = Field(default_factory=list)
    errors: list[MarketSearchError] = Field(default_factory=list)


class ExtractedNumericFact(BaseModel):
    """Deterministic numeric fact extracted from a retrieved evidence snippet."""

    model_config = ConfigDict(str_strip_whitespace=True)

    metric_type: NumericMetricType
    value: float = Field(..., description="Raw numeric figure as extracted.")
    normalized_value: float | None = Field(
        default=None,
        description="Base-unit magnitude when unit conversion is deterministic.",
    )
    unit: str = Field(..., description="Unit of measurement (e.g., billion, million, percent).")
    currency: str | None = Field(default=None, description="Currency code if monetary.")
    geography: str | None = Field(default=None, description="Geographic scope mentioned near fact.")
    year: int | None = Field(default=None, ge=1990, le=2100)
    forecast_period: str | None = Field(default=None, description="Forecast range, e.g. 2024-2030.")
    raw_excerpt: str = Field(..., description="Short verbatim excerpt containing this figure.")

    @field_validator("value", "normalized_value")
    @classmethod
    def validate_numeric_values(cls, value: float | None) -> float | None:
        return _validate_finite(value, allow_negative=True)

    @model_validator(mode="after")
    def validate_non_negative_magnitudes(self) -> ExtractedNumericFact:
        non_negative_types = {
            NumericMetricType.MARKET_SIZE,
            NumericMetricType.CUSTOMER_COUNT,
            NumericMetricType.SPENDING_OR_ARPU,
            NumericMetricType.MARKET_SHARE,
        }
        if self.metric_type in non_negative_types and self.value < 0:
            raise ValueError(f"{self.metric_type.value} cannot be negative.")
        if self.metric_type == NumericMetricType.MARKET_SHARE and self.value > 100:
            raise ValueError("market_share percentage cannot exceed 100.")
        return self


class MarketEvidenceItem(BaseModel):
    """Structured evidence record derived from a deduplicated web search result."""

    model_config = ConfigDict(str_strip_whitespace=True)

    source_id: str = Field(..., min_length=3, description="Unique identifier such as SRC001.")
    title: str = Field(default="", description="Source title.")
    url: str = Field(..., min_length=1, description="Source URL.")
    publisher: str | None = Field(
        default=None,
        description="Publisher name only when clearly identifiable from domain; never fabricated.",
    )
    published_date: str | None = Field(
        default=None,
        description="Publication date only when provided by source metadata; never guessed.",
    )
    claim: str = Field(..., description="Concise claim excerpted directly from retrieved content.")
    numeric_facts: list[ExtractedNumericFact] = Field(default_factory=list)
    currency: str | None = Field(default=None)
    unit: str | None = Field(default=None)
    geography: str | None = Field(default=None)
    reporting_period: str | None = Field(
        default=None,
        description="Reporting year or forecast range explicitly present in the snippet.",
    )
    evidence_type: EvidenceType
    reliability: EvidenceReliability
    reliability_note: str = Field(
        ...,
        description="Transparent note explaining reliability and unverified web search status.",
    )
    matched_queries: list[str] = Field(default_factory=list)
    matched_categories: list[MarketQueryCategory] = Field(default_factory=list)
    relevance_score: float | None = Field(default=None)


class MarketSizeEstimate(BaseModel):
    """Single deterministic market size estimate (TAM, SAM, or SOM)."""

    model_config = ConfigDict(str_strip_whitespace=True)

    value: float | None = Field(
        default=None,
        description="Deterministically calculated numeric value, or null when inputs are missing.",
    )
    unit: str | None = Field(
        default=None,
        description="Unit corresponding to value (e.g., 'billion', 'million', 'USD').",
    )
    currency: str | None = Field(
        default=None,
        description="Currency code for this estimate (e.g., 'USD', 'INR').",
    )
    method: MarketSizingMethod = Field(
        default=MarketSizingMethod.UNAVAILABLE,
        description="Calculation method used ('bottom_up', 'top_down', or 'unavailable').",
    )
    year: int | None = Field(default=None, ge=1990, le=2100)
    geography: str = Field(..., min_length=2, description="Geographic scope of this estimate.")
    assumptions: list[str] = Field(
        default_factory=list,
        description="Explicitly documented calculation inputs and assumptions.",
    )
    calculation: str | None = Field(
        default=None,
        description="Transparent deterministic formula and arithmetic steps.",
    )
    unavailable_reason: str | None = Field(
        default=None,
        description="Clear explanation when a reliable estimate cannot be computed.",
    )
    source_ids: list[str] = Field(
        default_factory=list,
        description="Evidence source IDs grounding this estimate.",
    )

    @field_validator("value")
    @classmethod
    def validate_value(cls, value: float | None) -> float | None:
        return _validate_finite(value, allow_negative=False)

    @model_validator(mode="after")
    def validate_estimate_completeness(self) -> MarketSizeEstimate:
        if self.value is None:
            if self.method != MarketSizingMethod.UNAVAILABLE:
                raise ValueError("method must be 'unavailable' when value is None.")
            if not self.unavailable_reason:
                raise ValueError("unavailable_reason is required when value is None.")
        else:
            if self.method == MarketSizingMethod.UNAVAILABLE:
                raise ValueError("method cannot be 'unavailable' when value is provided.")
            if not self.unit:
                raise ValueError("unit is required when value is provided.")
        return self


class MarketSizeBreakdown(BaseModel):
    """Combined deterministic TAM, SAM, and SOM breakdown with consistency checks."""

    model_config = ConfigDict(str_strip_whitespace=True)

    currency: str = Field(default="USD", description="Primary currency for market sizing.")
    tam: MarketSizeEstimate
    sam: MarketSizeEstimate
    som: MarketSizeEstimate
    discrepancies: list[str] = Field(
        default_factory=list,
        description="Conflicts or discrepancies detected across retrieved market size sources.",
    )

    @model_validator(mode="after")
    def validate_tam_sam_som_hierarchy(self) -> MarketSizeBreakdown:
        """Enforce 0 <= SOM <= SAM <= TAM when estimates share comparable currency and unit."""
        pairs = [
            ("SAM", self.sam, "TAM", self.tam),
            ("SOM", self.som, "SAM", self.sam),
            ("SOM", self.som, "TAM", self.tam),
        ]
        for smaller_name, smaller, larger_name, larger in pairs:
            if smaller.value is None or larger.value is None:
                continue
            smaller_curr = (smaller.currency or self.currency).upper()
            larger_curr = (larger.currency or self.currency).upper()
            if smaller_curr != larger_curr:
                continue
            smaller_base = _to_base_scale(smaller.value, smaller.unit)
            larger_base = _to_base_scale(larger.value, larger.unit)
            if smaller_base is None or larger_base is None:
                continue
            # Allow negligible floating-point rounding tolerance (1e-6 relative).
            if smaller_base > larger_base * (1.0 + 1e-6):
                raise ValueError(
                    f"Market sizing hierarchy violated: {smaller_name} "
                    f"({smaller.value} {smaller.unit} {smaller_curr}) exceeds {larger_name} "
                    f"({larger.value} {larger.unit} {larger_curr})."
                )
        return self


class MarketTrend(BaseModel):
    """Evidence-backed industry or market trend."""

    model_config = ConfigDict(str_strip_whitespace=True)

    trend: str = Field(..., min_length=3, description="Concise trend title.")
    description: str = Field(..., min_length=5, description="Evidence-grounded explanation.")
    source_ids: list[str] = Field(default_factory=list)


class MarketGrowth(BaseModel):
    """Market growth metrics and key industry trends."""

    model_config = ConfigDict(str_strip_whitespace=True)

    historical_growth_rate: float | None = Field(
        default=None,
        description="Sourced historical annual growth rate percentage, or null if unavailable.",
    )
    cagr: float | None = Field(
        default=None,
        description="Sourced projected CAGR percentage, or null if unavailable.",
    )
    forecast_period: str | None = Field(
        default=None,
        description="Forecast horizon for the reported CAGR (e.g., '2025-2030').",
    )
    trends: list[MarketTrend] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    discrepancies: list[str] = Field(
        default_factory=list,
        description="Conflicting growth/CAGR figures found across sources.",
    )

    @field_validator("historical_growth_rate", "cagr")
    @classmethod
    def validate_growth_rates(cls, value: float | None) -> float | None:
        return _validate_finite(value, allow_negative=True)


class CustomerSegment(BaseModel):
    """Identified target customer segment backed by research evidence."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(..., min_length=2)
    description: str = Field(..., min_length=5)
    geography: str | None = Field(default=None)
    estimated_size_note: str | None = Field(default=None)
    source_ids: list[str] = Field(default_factory=list)


class CustomerPainPoint(BaseModel):
    """Customer pain point surfaced from retrieved evidence."""

    model_config = ConfigDict(str_strip_whitespace=True)

    pain_point: str = Field(..., min_length=3)
    affected_segment: str | None = Field(default=None)
    evidence_summary: str = Field(..., min_length=5)
    source_ids: list[str] = Field(default_factory=list)


class DemandSignal(BaseModel):
    """Observed market demand signal grounded in evidence."""

    model_config = ConfigDict(str_strip_whitespace=True)

    signal: str = Field(..., min_length=3)
    signal_type: str = Field(
        default="market_adoption",
        description="Category such as adoption, willingness_to_pay, search_demand, regulation.",
    )
    evidence_summary: str = Field(..., min_length=5)
    source_ids: list[str] = Field(default_factory=list)


class CustomerAnalysis(BaseModel):
    """Structured customer segment, pain-point, and demand signal analysis."""

    model_config = ConfigDict(str_strip_whitespace=True)

    primary_segments: list[CustomerSegment] = Field(default_factory=list)
    pain_points: list[CustomerPainPoint] = Field(default_factory=list)
    demand_signals: list[DemandSignal] = Field(default_factory=list)


class IndustryOpportunity(BaseModel):
    """Evidence-backed opportunity within the industry or value chain."""

    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(..., min_length=3)
    description: str = Field(..., min_length=5)
    category: str = Field(
        default="segment_gap",
        description=(
            "Opportunity type such as segment_gap, underserved_niche, workflow_inefficiency, "
            "regulatory_tailwind, or technology_shift."
        ),
    )
    source_ids: list[str] = Field(default_factory=list)


class GeographicOpportunity(BaseModel):
    """Evidence-backed geographic market opportunity or regional tailwind."""

    model_config = ConfigDict(str_strip_whitespace=True)

    geography: str = Field(..., min_length=2)
    rationale: str = Field(..., min_length=5)
    maturity_signal: str | None = Field(default=None)
    source_ids: list[str] = Field(default_factory=list)


class MarketAnalysisExecutionMetadata(BaseModel):
    """Safe, secret-free telemetry for a Market Analysis Agent execution."""

    model_config = ConfigDict(str_strip_whitespace=True)

    queries_planned: int = Field(..., ge=0)
    queries_executed: int = Field(..., ge=0)
    successful_queries: int = Field(..., ge=0)
    failed_queries: int = Field(..., ge=0)
    raw_results_count: int = Field(..., ge=0)
    deduplicated_results_count: int = Field(..., ge=0)
    evidence_items_count: int = Field(..., ge=0)
    llm_calls: dict[str, LLMExecutionMetadata] = Field(default_factory=dict)
    llm_degraded: bool = Field(default=False)
    search_degraded: bool = Field(default=False)


class MarketAnalysisResponse(BaseModel):
    """Top-level validated JSON output contract for Agent 2 — Market Analysis Agent."""

    model_config = ConfigDict(str_strip_whitespace=True)

    agent: Literal["market_analysis"] = "market_analysis"
    status: MarketAnalysisStatus
    idea_id: str | None = Field(default=None)
    market_overview: MarketOverview
    market_size: MarketSizeBreakdown
    market_growth: MarketGrowth
    customer_analysis: CustomerAnalysis
    industry_opportunities: list[IndustryOpportunity] = Field(default_factory=list)
    geographic_opportunities: list[GeographicOpportunity] = Field(default_factory=list)
    evidence: list[MarketEvidenceItem] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    overall_confidence: ConfidenceLevel
    execution_metadata: MarketAnalysisExecutionMetadata


# ---------------------------------------------------------------------------
# Internal LLM structured-output schemas (strictly no Field examples= so they
# remain compatible with google-genai response_schema validation).
# ---------------------------------------------------------------------------


class MarketIdentificationLLMOutput(BaseModel):
    """LLM output for identifying market context before planning queries."""

    model_config = ConfigDict(str_strip_whitespace=True)

    industry: str = Field(..., min_length=2)
    sub_industry: str = Field(..., min_length=2)
    business_model: str = Field(..., min_length=2)
    target_geography: list[str] = Field(..., min_length=1)
    target_customer_segments: list[str] = Field(default_factory=list)


class PlannedQueryDraft(BaseModel):
    """Single query draft returned by the LLM query planner."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(..., min_length=4, max_length=300)
    category: MarketQueryCategory
    rationale: str = Field(..., min_length=4)
    geography_scope: str = Field(..., min_length=2)


class PlannedQueriesLLMOutput(BaseModel):
    """LLM output containing targeted market research queries."""

    model_config = ConfigDict(str_strip_whitespace=True)

    queries: list[PlannedQueryDraft] = Field(..., min_length=1)


class EvidenceSynthesisLLMOutput(BaseModel):
    """LLM synthesis strictly grounded in retrieved evidence source_ids."""

    model_config = ConfigDict(str_strip_whitespace=True)

    trends: list[MarketTrend] = Field(default_factory=list)
    primary_segments: list[CustomerSegment] = Field(default_factory=list)
    pain_points: list[CustomerPainPoint] = Field(default_factory=list)
    demand_signals: list[DemandSignal] = Field(default_factory=list)
    industry_opportunities: list[IndustryOpportunity] = Field(default_factory=list)
    geographic_opportunities: list[GeographicOpportunity] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
