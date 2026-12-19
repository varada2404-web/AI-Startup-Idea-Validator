"""Deterministic local providers for the legacy Agent 1 and Agent 2 interfaces."""

from __future__ import annotations

import hashlib
import re

from app.providers.llm_router import LLMExecutionMetadata
from app.providers.tavily import TavilySearchItem
from app.schemas.idea import IdeaBrief, StartupIdeaInput
from app.schemas.research import (
    QueryPriority,
    ResearchCategory,
    ResearchQuery,
    ResearchQueryPlan,
)

DEMO_PROVIDER_METADATA = LLMExecutionMetadata(
    provider="demo",
    model="deterministic-local",
    fallback_used=False,
    attempted_providers=["demo"],
    fallback_reason=None,
)


class DemoIdeaAnalyzer:
    """Build a schema-valid, caveated idea brief without an LLM call."""

    @staticmethod
    def analyze_with_metadata(
        startup_input: StartupIdeaInput,
    ) -> tuple[IdeaBrief, LLMExecutionMetadata]:
        idea = startup_input.idea.strip()
        target_match = re.search(
            r"\b(?:for|helps?|serves?)\s+(?:the\s+)?(.+?)\s+"
            r"(?:to\s+|manage\s+|reduce\s+|track\s+|forecast\s+|find\s+|book\s+|"
            r"schedule\s+|predict\s+|automate\s+|using\s+|through\s+)",
            idea,
            flags=re.IGNORECASE,
        )
        target_customers = (
            [target_match.group(1).strip(" .,!?")] if target_match else []
        )
        lowered = idea.casefold()
        industry = "Not classified in DEMO mode"
        for markers, label in (
            (("retail", "grocer", "shop", "inventory"), "Retail technology (demo inference)"),
            (("clinic", "hospital", "patient", "health"), "Digital health (demo inference)"),
            (("farm", "crop", "agri", "farmer"), "Agriculture technology (demo inference)"),
            (("student", "school", "course", "learning"), "Education technology (demo inference)"),
            (("invoice", "payment", "lending", "finance"), "Financial technology (demo inference)"),
        ):
            if any(marker in lowered for marker in markers):
                industry = label
                break

        brief = IdeaBrief(
            problem=(
                "Unverified problem framing based only on the submitted description: "
                f"{idea[:350]}"
            ),
            solution=f"Founder-submitted concept: {idea[:500]}",
            target_customers=target_customers,
            industry=industry,
            business_model=None,
            target_geography=startup_input.target_geography,
            missing_information=[
                "Customer demand and willingness to pay were not researched in DEMO mode.",
                "Industry classification is a deterministic demo inference, not a market finding.",
            ],
            assumptions=[
                "The submitted description reflects the founder's current concept; "
                "this has not been independently assessed."
            ],
        )
        return brief, DEMO_PROVIDER_METADATA

    def analyze(self, startup_input: StartupIdeaInput) -> IdeaBrief:
        brief, _ = self.analyze_with_metadata(startup_input)
        return brief


class DemoQueryPlanner:
    """Produce bounded, deterministic query plans for the legacy Agent 1 contract."""

    @staticmethod
    def plan_with_metadata(
        idea_brief: IdeaBrief,
    ) -> tuple[ResearchQueryPlan, LLMExecutionMetadata]:
        industry = idea_brief.industry
        geography = idea_brief.target_geography
        customer = idea_brief.target_customers[0] if idea_brief.target_customers else "target users"
        templates = {
            ResearchCategory.MARKET_RESEARCH: (
                f"{industry} market landscape in {geography}",
                f"{customer} market context {geography}",
            ),
            ResearchCategory.COMPETITOR_RESEARCH: (
                f"Alternatives serving {customer} in {geography}",
                f"Existing {industry} solutions and providers",
            ),
            ResearchCategory.CUSTOMER_PAIN_POINTS: (
                f"Challenges experienced by {customer} in {geography}",
                f"Unmet needs in {industry} workflows",
            ),
            ResearchCategory.PRICING_AND_BUSINESS_MODELS: (
                f"Pricing models for {industry} products",
                f"{customer} purchasing and payment preferences",
            ),
            ResearchCategory.INDUSTRY_TRENDS: (
                f"Recent {industry} adoption trends in {geography}",
                f"Technology changes affecting {industry} users",
            ),
        }
        queries = [
            ResearchQuery(
                category=category,
                query=query,
                rationale="Deterministic demo query; it does not represent completed research.",
                priority=QueryPriority.MEDIUM,
            )
            for category, category_queries in templates.items()
            for query in category_queries
        ]
        plan = ResearchQueryPlan(
            target_geography=geography,
            industry=industry,
            queries=queries,
            research_gaps=[
                "Live market and customer evidence is unavailable in DEMO mode."
            ],
            assumptions_to_validate=[
                "All demand, pricing, competition, feasibility, and timing assumptions "
                "remain unassessed."
            ],
        )
        return plan, DEMO_PROVIDER_METADATA

    def plan(self, idea_brief: IdeaBrief) -> ResearchQueryPlan:
        plan, _ = self.plan_with_metadata(idea_brief)
        return plan


class DemoLegacySearchProvider:
    """Tavily-shaped local provider returning explicit synthetic placeholders only."""

    is_demo_provider = True

    def validate_config(self) -> None:
        """Demo mode has no external search configuration to validate."""

    def search(
        self,
        query: str,
        *,
        max_results: int | None = None,
        search_depth: str | None = None,
    ) -> list[TavilySearchItem]:
        del search_depth
        digest = hashlib.sha256(query.casefold().encode("utf-8")).hexdigest()[:12]
        count = max(1, min(max_results or 1, 2))
        return [
            TavilySearchItem(
                title=f"SIMULATED DEMO SOURCE — Local placeholder {index + 1}",
                url=f"mock://demo.invalid/legacy/{digest}/{index + 1}",
                content=(
                    "SIMULATED DEMO CONTENT ONLY. This local placeholder demonstrates query, "
                    "category, and source handling. It contains no real market data, customer "
                    "evidence, publisher claim, competitor finding, or live web research."
                ),
                domain="demo.invalid",
                relevance_score=None,
                published_date=None,
            )
            for index in range(count)
        ]
