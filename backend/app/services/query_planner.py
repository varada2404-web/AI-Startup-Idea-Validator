"""Bounded seven-category query planning for M1."""

from app.schemas.contracts import IdeaBrief, QueryPlanItem, ResearchCategory

CATEGORY_ORDER: tuple[ResearchCategory, ...] = (
    "customer_pain",
    "market",
    "direct_competitors",
    "alternatives",
    "pricing",
    "recent_developments",
    "negative_evidence",
)

# Natural-language query templates per category.
# {topic} is replaced with the idea's search keyword phrase.
CATEGORY_QUERY_TEMPLATES: dict[ResearchCategory, str] = {
    "customer_pain": "{topic} customer problems and pain points",
    "market": "{topic} market size and industry overview",
    "direct_competitors": "{topic} competitors and existing products",
    "alternatives": "{topic} alternatives and workarounds people use today",
    "pricing": "{topic} pricing models and cost",
    "recent_developments": "{topic} recent news and trends",
    "negative_evidence": "{topic} failures limitations and complaints",
}

FOLLOW_UP_QUERY_TEMPLATES: dict[ResearchCategory, str] = {
    "customer_pain": "who needs {topic} and what problems do they face",
    "market": "{topic} market growth and demand",
    "direct_competitors": "{topic} best alternatives comparison",
    "alternatives": "how people solve {topic} problem without a dedicated tool",
    "pricing": "how much do people pay for {topic} solutions",
    "recent_developments": "{topic} startups launched recent years",
    "negative_evidence": "why {topic} startups fail barriers and risks",
}


def _topic(brief: IdeaBrief) -> str:
    """Build a concise topic phrase from the idea brief's search keywords."""
    # Use the problem + solution fields for a richer topic when available,
    # otherwise fall back to keywords.
    keywords = brief.search_keywords[:5]
    if keywords:
        return " ".join(keywords)
    # Last resort: first 60 chars of the original idea
    return brief.original_text[:60].strip()


def plan_initial_queries(brief: IdeaBrief) -> list[QueryPlanItem]:
    topic = _topic(brief)
    return [
        QueryPlanItem(
            category=category,
            query=CATEGORY_QUERY_TEMPLATES[category].format(topic=topic),
        )
        for category in CATEGORY_ORDER
    ]


def plan_follow_up_queries(
    brief: IdeaBrief, missing_categories: list[ResearchCategory], limit: int = 4
) -> list[QueryPlanItem]:
    topic = _topic(brief)
    return [
        QueryPlanItem(
            category=category,
            query=FOLLOW_UP_QUERY_TEMPLATES[category].format(topic=topic),
            round=2,
        )
        for category in missing_categories[:limit]
    ]
