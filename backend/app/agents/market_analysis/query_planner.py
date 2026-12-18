"""Market identification and targeted research query planning for Agent 2."""

from __future__ import annotations

import re

from app.agents.market_analysis.schemas import (
    MarketAnalysisRequest,
    MarketIdentificationLLMOutput,
    MarketOverview,
    MarketQueryCategory,
    MarketQueryPlan,
    MarketSearchQuery,
    PlannedQueriesLLMOutput,
)
from app.providers.gemini import GeminiProviderError
from app.providers.groq import GroqProviderError
from app.providers.llm_router import (
    LLMExecutionMetadata,
    LLMFallbackService,
    LLMRouterError,
)

_MARKET_IDENTIFICATION_SYSTEM_PROMPT = """\
You are a senior startup market research analyst.
Given a startup idea and target geography, classify its market context cleanly.

Rules:
1. Return ONLY valid JSON matching the requested schema.
2. Identify the primary industry, sub-industry, business model, target geographies,
   and initial target customer segments.
3. Always include the user's primary target_geography as the first item in target_geography.
4. Respect any explicit user hints (industry_hint, business_model_hint, target_customer)
   when present.
5. Do NOT invent market size numbers, growth rates, URLs, or statistics.
"""

_QUERY_PLANNER_SYSTEM_PROMPT = """\
You are a market research strategist planning web search queries for startup due diligence.
Generate concise, high-signal, non-repetitive search queries to find primary and secondary
market research evidence.

Rules:
1. Return ONLY valid JSON matching the requested schema.
2. Cover these distinct research categories as thoroughly as possible within the query limit:
   - global_market_size
   - target_country_market_size
   - industry_market_size
   - market_growth_cagr
   - customer_segments
   - customer_pain_points
   - market_demand
   - industry_trends
   - industry_opportunities
   - official_statistics
3. Queries must be practical search engine queries (6-16 words), specific to the startup's
   industry, sub-industry, customer segments, and target geography.
4. Do NOT fabricate statistics, URLs, or publisher claims inside queries.
5. Avoid duplicate or near-duplicate queries.
"""

_KEYWORD_INDUSTRY_MAP: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (
        (
            "clinic",
            "hospital",
            "patient",
            "telehealth",
            "health",
            "medical",
            "diagnostic",
            "pharma",
        ),
        "Healthcare",
        "Digital Health & Clinical Operations",
    ),
    (
        ("invoice", "payment", "lending", "credit", "gst", "accounting", "tax", "fintech", "bank"),
        "Financial Services",
        "FinTech & Financial Software",
    ),
    (
        ("student", "tutor", "school", "university", "course", "learning", "edtech", "exam"),
        "Education",
        "EdTech & Learning Platforms",
    ),
    (
        ("freight", "fleet", "warehouse", "delivery", "supply chain", "logistics", "shipping"),
        "Logistics & Supply Chain",
        "Logistics Technology",
    ),
    (
        ("kirana", "retail", "store", "ecommerce", "e-commerce", "merchant", "shop", "inventory"),
        "Retail & Commerce",
        "Retail Tech & Commerce Enablement",
    ),
    (
        ("farm", "crop", "agri", "agriculture", "farmer", "mandi", "livestock"),
        "Agriculture",
        "AgriTech",
    ),
    (
        ("solar", "ev", "battery", "climate", "carbon", "energy", "grid", "renewable"),
        "Energy & Climate",
        "CleanTech & Energy Software",
    ),
    (
        ("hiring", "recruit", "payroll", "employee", "hr", "workforce", "talent"),
        "Enterprise Software",
        "HR Tech & Workforce Management",
    ),
    (
        ("legal", "contract", "compliance", "audit", "law", "regulatory"),
        "Legal & Compliance",
        "LegalTech & RegTech",
    ),
)

_STOPWORDS = {
    "a",
    "an",
    "and",
    "app",
    "are",
    "as",
    "at",
    "be",
    "build",
    "building",
    "by",
    "can",
    "create",
    "for",
    "from",
    "help",
    "helps",
    "idea",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "our",
    "platform",
    "product",
    "service",
    "software",
    "solution",
    "startup",
    "system",
    "that",
    "the",
    "their",
    "this",
    "to",
    "tool",
    "using",
    "we",
    "with",
}


def _normalize_query_key(query: str) -> str:
    return re.sub(r"\s+", " ", query.strip().casefold())


def _dedupe_preserve_order(items: list[str]) -> list[str]:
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


def _extract_topic_phrase(idea: str, max_words: int = 5) -> str:
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-/]*", idea)
    filtered = [w for w in words if w.casefold() not in _STOPWORDS and len(w) > 2]
    if not filtered:
        return "startup software market"
    return " ".join(filtered[:max_words])


def _heuristic_identify_market(request: MarketAnalysisRequest) -> MarketOverview:
    """Deterministic fallback market identification when LLM classification is unavailable."""
    lowered = request.idea.casefold()
    industry = request.industry_hint or "Technology & Software"
    sub_industry = request.industry_hint or _extract_topic_phrase(request.idea, max_words=4)

    if not request.industry_hint:
        for keywords, matched_industry, matched_sub in _KEYWORD_INDUSTRY_MAP:
            if any(kw in lowered for kw in keywords):
                industry = matched_industry
                sub_industry = matched_sub
                break

    if request.business_model_hint:
        business_model = request.business_model_hint
    elif "marketplace" in lowered:
        business_model = "Marketplace"
    elif any(term in lowered for term in ("b2b", "sme", "smb", "enterprise", "clinic", "merchant")):
        business_model = "B2B SaaS"
    elif any(term in lowered for term in ("consumer", "d2c", "b2c", "personal", "household")):
        business_model = "B2C Subscription / Digital Service"
    else:
        business_model = "Software / Digital Platform"

    segments: list[str] = []
    if request.target_customer:
        segments.append(request.target_customer)
    elif any(term in lowered for term in ("smb", "sme", "small business", "msme")):
        segments.append("Small and Medium Businesses (SMBs)")
    elif "enterprise" in lowered:
        segments.append("Mid-market and Enterprise Teams")
    elif "clinic" in lowered or "hospital" in lowered:
        segments.append("Independent Clinics and Healthcare Providers")
    else:
        segments.append(f"{sub_industry} buyers in {request.target_geography}")

    geographies = _dedupe_preserve_order([request.target_geography, "Global"])
    return MarketOverview(
        industry=industry,
        sub_industry=sub_industry,
        business_model=business_model,
        target_geography=geographies,
        target_customer_segments=segments,
    )


def _build_deterministic_queries(
    request: MarketAnalysisRequest,
    overview: MarketOverview,
) -> list[MarketSearchQuery]:
    """Build focused, deterministic fallback queries covering all 10 research angles."""
    geo = request.target_geography
    focus = overview.sub_industry
    industry = overview.industry
    default_customer = (
        overview.target_customer_segments[0]
        if overview.target_customer_segments
        else "customers"
    )
    primary_customer = request.target_customer or default_customer
    is_global_target = geo.casefold() in {"global", "worldwide", "international"}
    country_scope = "Global" if is_global_target else geo

    templates: list[MarketSearchQuery] = [
        MarketSearchQuery(
            query=f"global {focus} market size report valuation",
            category=MarketQueryCategory.GLOBAL_MARKET_SIZE,
            rationale="Establish global market size baseline for top-down TAM context.",
            geography_scope="Global",
        ),
        MarketSearchQuery(
            query=f"{country_scope} {focus} market size revenue report",
            category=MarketQueryCategory.TARGET_COUNTRY_MARKET_SIZE,
            rationale=f"Find target-geography ({country_scope}) market size figures.",
            geography_scope=country_scope,
        ),
        MarketSearchQuery(
            query=f"{country_scope} {industry} software market size spending",
            category=MarketQueryCategory.INDUSTRY_MARKET_SIZE,
            rationale="Capture broader industry spending context around the sub-industry.",
            geography_scope=country_scope,
        ),
        MarketSearchQuery(
            query=f"{focus} market CAGR growth rate forecast {country_scope}",
            category=MarketQueryCategory.MARKET_GROWTH_CAGR,
            rationale="Retrieve published historical growth and forecast CAGR figures.",
            geography_scope=country_scope,
        ),
        MarketSearchQuery(
            query=f"number of {primary_customer} in {country_scope} statistics",
            category=MarketQueryCategory.CUSTOMER_SEGMENTS,
            rationale="Gather customer population counts for bottom-up market sizing.",
            geography_scope=country_scope,
        ),
        MarketSearchQuery(
            query=f"{primary_customer} challenges pain points {focus} {country_scope}",
            category=MarketQueryCategory.CUSTOMER_PAIN_POINTS,
            rationale="Identify documented customer pain points and workflow bottlenecks.",
            geography_scope=country_scope,
        ),
        MarketSearchQuery(
            query=f"{focus} adoption demand survey {primary_customer} {country_scope}",
            category=MarketQueryCategory.MARKET_DEMAND,
            rationale="Surface adoption rates, willingness to pay, and demand signals.",
            geography_scope=country_scope,
        ),
        MarketSearchQuery(
            query=f"{industry} {focus} industry trends outlook {country_scope}",
            category=MarketQueryCategory.INDUSTRY_TRENDS,
            rationale="Capture major structural, technology, and regulatory trends.",
            geography_scope=country_scope,
        ),
        MarketSearchQuery(
            query=f"underserved gaps opportunities {focus} {country_scope}",
            category=MarketQueryCategory.INDUSTRY_OPPORTUNITIES,
            rationale="Identify whitespace segments and geographic expansion opportunities.",
            geography_scope=country_scope,
        ),
        MarketSearchQuery(
            query=f"{country_scope} government official statistics {industry} {primary_customer}",
            category=MarketQueryCategory.OFFICIAL_STATISTICS,
            rationale="Locate official government or institutional baseline statistics.",
            geography_scope=country_scope,
        ),
    ]
    return templates


class MarketQueryPlanner:
    """Identifies market context and plans targeted web search queries for Agent 2."""

    def __init__(self, llm_service: LLMFallbackService | None = None) -> None:
        self._llm_service = llm_service

    def identify_market(
        self,
        request: MarketAnalysisRequest,
    ) -> tuple[MarketOverview, LLMExecutionMetadata | None, list[str]]:
        """Classify industry, sub-industry, business model, geography, and customer segments."""
        limitations: list[str] = []
        if self._llm_service is None:
            limitations.append(
                "Market identification used deterministic heuristics because no LLM service "
                "was configured."
            )
            return _heuristic_identify_market(request), None, limitations

        prompt = (
            f"Startup idea: {request.idea}\n"
            f"Primary target geography: {request.target_geography}\n"
            f"Target customer hint: {request.target_customer or 'Not provided'}\n"
            f"Industry hint: {request.industry_hint or 'Not provided'}\n"
            f"Business model hint: {request.business_model_hint or 'Not provided'}\n"
            "Identify the industry, sub_industry, business_model, target_geography list, "
            "and target_customer_segments."
        )

        try:
            result = self._llm_service.generate_structured(
                prompt=prompt,
                system_instruction=_MARKET_IDENTIFICATION_SYSTEM_PROMPT,
                response_schema=MarketIdentificationLLMOutput,
                temperature=0.1,
            )
            data = result.data
            geographies = _dedupe_preserve_order(
                [request.target_geography, *data.target_geography]
            )
            segments = _dedupe_preserve_order(
                ([request.target_customer] if request.target_customer else [])
                + data.target_customer_segments
            )
            overview = MarketOverview(
                industry=request.industry_hint or data.industry,
                sub_industry=data.sub_industry,
                business_model=request.business_model_hint or data.business_model,
                target_geography=geographies,
                target_customer_segments=segments,
            )
            return overview, result.metadata, limitations
        except (LLMRouterError, GeminiProviderError, GroqProviderError):
            limitations.append(
                "LLM market identification failed; fell back to deterministic market "
                "classification."
            )
            return _heuristic_identify_market(request), None, limitations

    def plan_queries(
        self,
        request: MarketAnalysisRequest,
        market_overview: MarketOverview,
    ) -> tuple[MarketQueryPlan, LLMExecutionMetadata | None, list[str]]:
        """Generate deduplicated, multi-angle market research queries."""
        limitations: list[str] = []
        deterministic_queries = _build_deterministic_queries(request, market_overview)
        llm_metadata: LLMExecutionMetadata | None = None
        selected: list[MarketSearchQuery] = []
        seen_keys: set[str] = set()
        covered_categories: set[MarketQueryCategory] = set()

        if self._llm_service is not None:
            prompt = (
                f"Startup idea: {request.idea}\n"
                f"Industry: {market_overview.industry}\n"
                f"Sub-industry: {market_overview.sub_industry}\n"
                f"Business model: {market_overview.business_model}\n"
                f"Primary target geography: {request.target_geography}\n"
                f"Target geographies: {', '.join(market_overview.target_geography)}\n"
                f"Target customer segments: "
                f"{', '.join(market_overview.target_customer_segments) or 'Not specified'}\n"
                f"Generate up to {request.max_queries} focused, distinct search queries covering "
                "global market size, target-country market size, industry market size, "
                "growth/CAGR, customer segments, pain points, market demand, industry trends, "
                "industry opportunities, and official/government statistics."
            )
            try:
                result = self._llm_service.generate_structured(
                    prompt=prompt,
                    system_instruction=_QUERY_PLANNER_SYSTEM_PROMPT,
                    response_schema=PlannedQueriesLLMOutput,
                    temperature=0.2,
                )
                llm_metadata = result.metadata
                for draft in result.data.queries:
                    key = _normalize_query_key(draft.query)
                    if not key or key in seen_keys:
                        continue
                    seen_keys.add(key)
                    covered_categories.add(draft.category)
                    selected.append(
                        MarketSearchQuery(
                            query=draft.query,
                            category=draft.category,
                            rationale=draft.rationale,
                            geography_scope=draft.geography_scope,
                        )
                    )
                    if len(selected) >= request.max_queries:
                        break
            except (LLMRouterError, GeminiProviderError, GroqProviderError):
                limitations.append(
                    "LLM query planning failed; used deterministic market research query templates."
                )
        else:
            limitations.append(
                "Query planning used deterministic templates because no LLM service was configured."
            )

        # Ensure essential categories are covered without exceeding max_queries.
        for fallback_query in deterministic_queries:
            if len(selected) >= request.max_queries:
                break
            if fallback_query.category in covered_categories:
                continue
            key = _normalize_query_key(fallback_query.query)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            covered_categories.add(fallback_query.category)
            selected.append(fallback_query)

        # If still below minimum coverage because LLM returned duplicates, fill remaining slots.
        if not selected:
            selected = deterministic_queries[: request.max_queries]

        return (
            MarketQueryPlan(market_overview=market_overview, queries=selected),
            llm_metadata,
            limitations,
        )
