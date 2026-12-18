"""
Automated tests for Competitor Discovery and Comparison Agent (Milestone 2)
---------------------------------------------------------------------------
Run with:  pytest backend/tests/agents/test_competitor_agent.py -v
"""

import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from app.agents.competitor_analysis import CompetitorDiscoveryAgent
from app.agents.competitor_analysis.schemas import (
    CompetitorProfile,
    CompetitorReport,
    CompetitorSearchStatus,
    EvidenceClaim,
    EvidenceSource,
    SourceExcerpt,
    SourceOccurrence,
)
from app.agents.market_analysis.schemas import MarketOverview
from app.agents.orchestrator.schemas import Agent3Context
from app.providers.llm.competitor_analysis import (
    CompetitorAnalysisOutput,
    CompetitorClaimOutput,
    CompetitorProfileOutput,
)
from app.providers.search.base import SearchResult
from app.schemas.idea import IdeaBrief

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_result(
    url: str = "https://example.com",
    domain: str = "example.com",
    title: str = "Example Tool",
    text: str = "A tool for HR teams",
    category: str = "direct_competitors",
    query: str = "test query",
) -> SearchResult:
    return SearchResult(
        url=url,
        domain=domain,
        title=title,
        query=query,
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
            url="https://workday.com/hiring",
            domain="workday.com",
            title="Workday - AI Hiring Solution",
            text="Workday offers AI-powered resume screening with ATS integration.",
            category="direct_competitors",
        ),
        _make_result(
            url="https://greenhouse.io/product",
            domain="greenhouse.io",
            title="Greenhouse | Recruiting Software",
            text="Greenhouse provides structured hiring with limited AI features.",
            category="direct_competitors",
        ),
        _make_result(
            url="https://review.io/complaints",
            domain="review.io",
            title="User Reviews",
            text="Users say it is expensive and difficult to use with no integration available.",
            category="negative_evidence",
        ),
    ])
    return provider


@pytest.fixture
def agent(mock_provider):
    return CompetitorDiscoveryAgent(search_provider=mock_provider)


class RecordingSearchProvider:
    """Capture exact search requests made by Agent 3 without external calls."""

    def __init__(self):
        self.calls: list[tuple[str, str, int]] = []

    async def search(self, query, category, round_number):
        self.calls.append((query, category, round_number))
        return []


def _recorded_queries(idea, *, target_geography=None, target_customer=None, context=None):
    provider = RecordingSearchProvider()
    agent = CompetitorDiscoveryAgent(search_provider=provider)
    asyncio.run(
        agent.run(
            idea,
            target_geography=target_geography,
            target_customer=target_customer,
            context=context,
        )
    )
    return provider.calls


def _agent3_context() -> Agent3Context:
    idea = "AI-powered inventory management for small retail businesses"
    return Agent3Context(
        run_id="agent3-query-plan-test",
        original_idea=idea,
        target_geography="India",
        target_customer="Small and medium retail businesses",
        idea_brief=IdeaBrief(
            problem="Retailers struggle to manage stock.",
            solution="An inventory management service.",
            target_customers=["Small retailers"],
            industry="Retail technology",
            target_geography="India",
        ),
        market_overview=MarketOverview(
            industry="Retail technology",
            sub_industry="Inventory management",
            business_model="B2B SaaS",
            target_geography=["India"],
            target_customer_segments=["Small retailers"],
        ),
    )


class FixedSearchProvider:
    def __init__(self, results):
        self.results = results
        self.queries = []

    async def search(self, query, category, round_number):
        self.queries.append((query, category, round_number))
        return self.results


class FixedAnalysisProvider:
    def __init__(self, output):
        self.output = output
        self.snippets = None

    async def analyse(self, idea, snippets, *, context=None):
        self.snippets = snippets
        return self.output


def _claim(
    field,
    text,
    source_ids,
    claim_type="source_attributed",
    source_excerpts=(),
    inference_basis=None,
):
    return CompetitorClaimOutput(
        field=field,
        text=text,
        source_ids=source_ids,
        claim_type=claim_type,
        source_excerpts=list(source_excerpts),
        inference_basis=inference_basis,
    )


def _source_excerpt(result):
    return SourceExcerpt(
        source_id=_source_id(result),
        excerpt=result.text,
        source_url=result.url,
        source_title=result.title,
    )


def _source_claim(result, field="offering"):
    excerpt = _source_excerpt(result)
    return _claim(
        field,
        excerpt.excerpt,
        [excerpt.source_id],
        source_excerpts=[excerpt],
    )


def _candidate(
    name,
    url,
    claims,
    *,
    official_url=None,
    competitor_type="unknown",
    classification_basis=None,
):
    return CompetitorProfileOutput(
        name=name,
        url=url,
        claims=claims,
        official_url=official_url,
        competitor_type=competitor_type,
        classification_basis=classification_basis,
    )


def _analysis(competitors=(), gap_analysis=(), summary="untrusted model summary"):
    return CompetitorAnalysisOutput(
        competitors=list(competitors),
        gap_analysis=list(gap_analysis),
        summary=summary,
    )


def _live_agent(results, analysis):
    from app.agents.competitor_analysis.agent import _prepare_sources

    provider = FixedSearchProvider(results)
    llm = FixedAnalysisProvider(analysis)
    agent = CompetitorDiscoveryAgent(search_provider=provider, llm_provider=llm)
    return agent, provider, llm, _prepare_sources(results)


def _source_id(result):
    from app.agents.competitor_analysis.agent import _prepare_sources

    return _prepare_sources([result])[0].source_id


def _schema_profile(name="Acme", source_id="src_acme", url="https://acme.example/products",
                    text="Acme provides inventory software.", *, extra_claims=(), **values):
    title = "Acme products"
    identity = EvidenceClaim(
        field="competitor_identity", text=text, claim_type="source_attributed",
        source_ids=[source_id], source_excerpts=[SourceExcerpt(
            source_id=source_id, excerpt=text, source_url=url, source_title=title,
        )],
    )
    offering = EvidenceClaim(
        field="offering", text=text, claim_type="source_attributed",
        source_ids=[source_id], source_excerpts=[SourceExcerpt(
            source_id=source_id, excerpt=text, source_url=url, source_title=title,
        )],
    )
    claims = [identity, offering, *extra_claims]
    ids = list(dict.fromkeys(sid for claim in claims for sid in claim.source_ids))
    offerings = values.pop(
        "offerings", [f'Source excerpt [{source_id}]: "{text}"']
    )
    return CompetitorProfile(
        name=name, url=values.pop("profile_url", url),
        domain=values.pop("domain", url.split("/")[2].removeprefix("www.") if "/" in url else ""),
        source_urls=[url], source_ids=ids, claims=claims,
        offerings=offerings, **values,
    )


def _official_report(source_url, official_url, excerpt):
    source_id = "src_official_test"
    identity_source_id = "src_identity_test"
    source = EvidenceSource(
        source_id=source_id,
        url=source_url,
        title="Acme official website",
        text=excerpt,
    )
    identity_text = "Acme provides inventory management software."
    identity_url = "https://acme.example/profile"
    identity_source = EvidenceSource(
        source_id=identity_source_id, url=identity_url,
        title="Acme profile", text=identity_text,
    )
    identity = EvidenceClaim(
        field="competitor_identity",
        text=identity_text,
        claim_type="source_attributed",
        source_ids=[identity_source_id],
        source_excerpts=[SourceExcerpt(
            source_id=identity_source_id, excerpt=identity_text, source_url=identity_url,
            source_title=identity_source.title,
        )],
    )
    offering_text = identity_text
    offering = EvidenceClaim(
        field="offering",
        text=offering_text,
        claim_type="source_attributed",
        source_ids=[identity_source_id],
        source_excerpts=[SourceExcerpt(
            source_id=identity_source_id, excerpt=identity_text, source_url=identity_url,
            source_title=identity_source.title,
        )],
    )
    claim = EvidenceClaim(
        field="official_website",
        text=excerpt,
        claim_type="source_attributed",
        source_ids=[source_id],
        source_excerpts=[
            SourceExcerpt(
                source_id=source_id,
                excerpt=excerpt,
                source_url=source_url,
                source_title=source.title,
            )
        ],
    )
    profile = CompetitorProfile(
        name="Acme",
        url=identity_url,
        official_url=official_url,
        source_urls=[identity_url, source_url],
        source_ids=[identity_source_id, source_id],
        domain="acme.example",
        offerings=[f'Source excerpt [{identity_source_id}]: "{offering_text}"'],
        claims=[identity, offering, claim],
    )
    return CompetitorReport(
        idea="Inventory software",
        competitors=[profile],
        sources=[identity_source, source],
    )


# ---------------------------------------------------------------------------
# CompetitorDiscoveryAgent — query generation
# ---------------------------------------------------------------------------

class TestQueryGeneration:
    def test_no_hardcoded_year_in_templates(self):
        """Query templates must not contain hardcoded years."""
        from app.agents.competitor_analysis.agent import COMPETITOR_QUERY_TEMPLATES
        for template, _ in COMPETITOR_QUERY_TEMPLATES:
            assert "2024" not in template, f"Hardcoded year in: '{template}'"
            assert "2023" not in template, f"Hardcoded year in: '{template}'"

    def test_queries_contain_idea(self):
        """All generated queries must contain the startup idea."""
        from app.agents.competitor_analysis.agent import _build_queries
        idea = "AI resume screener"
        queries = _build_queries(idea)
        for query, _ in queries:
            assert idea in query, f"Idea missing from query: '{query}'"

    def test_generates_correct_number_of_queries(self):
        """Should generate one query per template."""
        from app.agents.competitor_analysis.agent import (
            COMPETITOR_QUERY_TEMPLATES,
            _build_queries,
        )
        queries = _build_queries("test idea")
        assert len(queries) == len(COMPETITOR_QUERY_TEMPLATES)

    def test_dynamic_year_in_queries(self):
        """The year in queries must match the current year."""
        from datetime import datetime

        from app.agents.competitor_analysis.agent import _build_queries
        current_year = str(datetime.now().year)
        queries = _build_queries("some startup idea")
        year_queries = [q for q, _ in queries if current_year in q]
        assert len(year_queries) >= 1, "At least one query should include the current year"

    def test_geography_is_used_in_market_searches_sent_to_provider(self):
        calls = _recorded_queries(
            "AI inventory management software", target_geography="India"
        )
        queries = [query.casefold() for query, _, _ in calls]
        assert any("competitors" in query and "in india" in query for query in queries)
        assert any("platforms" in query and "in india" in query for query in queries)

    def test_customer_segment_is_used_in_searches_sent_to_provider(self):
        calls = _recorded_queries(
            "AI inventory management software", target_customer="small retail businesses"
        )
        queries = [query.casefold() for query, _, _ in calls]
        assert any("serving small retail businesses" in query for query in queries)
        assert any("alternatives and substitute solutions for small retail businesses" in query
                   for query in queries)

    def test_geography_and_customer_use_differentiated_search_intents(self):
        calls = _recorded_queries(
            "AI inventory management software",
            target_geography="India",
            target_customer="small retail businesses",
        )
        queries = [query.casefold() for query, _, _ in calls]
        assert any("competitors and alternatives in india" in query for query in queries)
        assert any("serving small retail businesses in india" in query for query in queries)
        assert any("substitute solutions for small retail businesses" in query for query in queries)
        assert any("global" in query and "small retail businesses" in query for query in queries)

    def test_missing_geography_keeps_global_search_without_inventing_location(self):
        calls = _recorded_queries("AI inventory management software")
        queries = [query.casefold() for query, _, _ in calls]
        assert any("global" in query and "competitors" in query for query in queries)
        assert not any(" in india" in query or " in usa" in query for query in queries)

    def test_missing_customer_is_handled_without_inventing_a_segment(self):
        calls = _recorded_queries(
            "AI inventory management software", target_geography="India"
        )
        queries = [query.casefold() for query, _, _ in calls]
        assert all("serving " not in query for query in queries)
        assert any("global ai inventory management software competitors" in query
                   for query in queries)

    def test_duplicate_queries_are_removed_before_search(self, monkeypatch):
        from app.agents.competitor_analysis import agent as competitor_agent_module

        monkeypatch.setattr(
            competitor_agent_module,
            "COMPETITOR_QUERY_TEMPLATES",
            [
                ("{idea} competitors", "direct_competitors"),
                ("{idea}   competitors!", "direct_competitors"),
                ("{idea} alternatives", "alternatives"),
            ],
        )
        calls = _recorded_queries("Inventory management")
        assert [query for query, _, _ in calls] == [
            "Inventory management competitors",
            "Inventory management alternatives",
        ]

    def test_search_count_is_bounded(self):
        from app.agents.competitor_analysis.agent import MAX_COMPETITOR_SEARCH_QUERIES

        calls = _recorded_queries(
            "AI inventory management software",
            target_geography="India",
            target_customer="small retail businesses",
        )
        assert 0 < len(calls) <= MAX_COMPETITOR_SEARCH_QUERIES == 6

    def test_orchestrator_context_reaches_planner_before_search(self):
        calls = _recorded_queries(
            "AI-powered inventory management for small retail businesses",
            context=_agent3_context(),
        )
        queries = [query.casefold() for query, _, _ in calls]
        assert any("in india" in query for query in queries)
        assert any("small and medium retail businesses" in query for query in queries)


class TestEvidenceValidation:
    def test_official_url_requires_explicit_source_statement_and_exact_url(self):
        official_result = _make_result(
            url="https://acme.example/",
            title="Acme official website",
            text="Acme's official website is https://acme.example/",
        )
        product_result = _make_result(
            url="https://acme.example/products",
            title="Acme inventory products",
            text="Acme provides inventory management software for retailers.",
        )
        official_claim = _claim(
            "official_website",
            official_result.text,
            [_source_id(official_result)],
            source_excerpts=[_source_excerpt(official_result)],
        )
        agent, _, _, _ = _live_agent(
            [official_result, product_result],
            _analysis(
                competitors=[
                    _candidate(
                        "Acme",
                        product_result.url,
                        [_source_claim(product_result), official_claim],
                        official_url="https://acme.example/",
                        competitor_type="direct",
                        classification_basis=(
                            "Analytical inference: This product targets the same retail "
                            "inventory need described by the startup idea."
                        ),
                    )
                ]
            ),
        )

        report = asyncio.run(agent.run("Inventory software for retailers"))

        assert report.competitors[0].official_url == "https://acme.example/"
        assert report.competitors[0].url == product_result.url
        assert report.competitors[0].competitor_type == "direct"
        assert report.competitors[0].classification_basis.startswith("Analytical inference:")
        assert report.evidence_status == "partial"
        assert "official_website" in [claim.field for claim in report.competitors[0].claims]

    def test_third_party_review_url_is_not_presented_as_official(self):
        result = _make_result(
            url="https://reviews.example/acme",
            title="Acme Reviews",
            text=(
                "Acme provides inventory software. Acme's official website offers this "
                "software. Reviewers compare it with others."
            ),
        )
        official_claim = _claim(
            "official_website",
            result.text,
            [_source_id(result)],
            source_excerpts=[_source_excerpt(result)],
        )
        agent, _, _, _ = _live_agent(
            [result],
            _analysis(
                competitors=[
                    _candidate(
                        "Acme",
                        result.url,
                        [_source_claim(result), official_claim],
                        official_url=result.url,
                    )
                ]
            ),
        )

        report = asyncio.run(agent.run("Inventory software for retailers"))

        assert report.competitors[0].official_url is None
        assert "official_url" in report.competitors[0].unavailable_fields
        assert result.url in report.competitors[0].source_urls
        assert report.competitors[0].domain == "reviews.example"

    def test_explicitly_denied_official_ownership_remains_unavailable(self):
        result = _make_result(
            url="https://reviews.example/acme",
            title="Acme review article",
            text=(
                "Acme provides inventory software. Acme's official website is "
                "https://fake.example, but that link is not "
                "owned or controlled by Acme."
            ),
        )
        claim = _claim(
            "official_website",
            result.text,
            [_source_id(result)],
            source_excerpts=[_source_excerpt(result)],
        )
        agent, _, _, _ = _live_agent(
            [result],
            _analysis(
                competitors=[
                    _candidate(
                        "Acme",
                        result.url,
                        [_source_claim(result), claim],
                        official_url="https://fake.example",
                    )
                ]
            ),
        )

        report = asyncio.run(agent.run("Inventory software for retailers"))

        assert report.competitors[0].official_url is None
        assert result.url in report.competitors[0].source_urls

    @pytest.mark.parametrize("conflict_text", [
        "https://acme.example does not belong to Acme.",
        "Acme official website is https://different.example",
    ])
    def test_agent_rejects_official_url_conflict_from_another_source(self, conflict_text):
        official = _make_result(
            url="https://acme.example", title="Acme product page",
            text="Acme official website is https://acme.example",
        )
        product = _make_result(
            url="https://acme.example/product", title="Acme product",
            text="Acme provides inventory software for retailers.",
        )
        conflict = _make_result(
            url="https://news.example/acme", title="News report", text=conflict_text,
        )
        official_claim = _claim(
            "official_website", official.text, [_source_id(official)],
            source_excerpts=[_source_excerpt(official)],
        )
        candidate = _candidate(
            "Acme", product.url,
            [_source_claim(product), official_claim], official_url=official.url,
        )
        agent, _, _, _ = _live_agent([official, product, conflict], _analysis([candidate]))
        report = asyncio.run(agent.run("Inventory software"))
        assert report.competitors[0].official_url is None

    def test_agent_ignores_unrelated_url_when_checking_official_conflicts(self):
        official = _make_result(
            url="https://acme.example", title="Acme product page",
            text="Acme official website is https://acme.example",
        )
        product = _make_result(
            url="https://acme.example/product", title="Acme product",
            text="Acme provides inventory software for retailers.",
        )
        unrelated = _make_result(
            url="https://news.example/item", title="News",
            text="Another unrelated company website is https://other.example",
        )
        official_claim = _claim(
            "official_website", official.text, [_source_id(official)],
            source_excerpts=[_source_excerpt(official)],
        )
        agent, _, _, _ = _live_agent(
            [official, product, unrelated],
            _analysis([_candidate("Acme", product.url, [_source_claim(product), official_claim],
                                  official_url=official.url)]),
        )
        report = asyncio.run(agent.run("Inventory software"))
        assert report.competitors[0].official_url == official.url

    @pytest.mark.parametrize("basis", [
        "Analytical inference:",
        "Analytical inference: unknown",
        "Analytical inference: the relationship cannot be determined from available evidence.",
    ])
    def test_agent_downgrades_invalid_classification_reasoning(self, basis):
        result = _make_result(
            url="https://acme.example/products",
            text="Acme provides inventory software for retailers.",
        )
        agent, _, _, _ = _live_agent(
            [result], _analysis([_candidate(
                "Acme", result.url, [_source_claim(result)], competitor_type="direct",
                classification_basis=basis,
            )]),
        )
        report = asyncio.run(agent.run("Inventory software"))
        assert report.competitors[0].competitor_type == "unknown"

    def test_unknown_official_url_is_unavailable_without_exact_source_text(self):
        result = _make_result(
            url="https://acme.example/products",
            text="Acme provides inventory software for independent retailers.",
        )
        official_claim = _claim(
            "official_website",
            result.text,
            [_source_id(result)],
            source_excerpts=[_source_excerpt(result)],
        )
        agent, _, _, _ = _live_agent(
            [result],
            _analysis(
                competitors=[
                    _candidate(
                        "Acme",
                        result.url,
                        [_source_claim(result), official_claim],
                        official_url="https://acme-company.example",
                    )
                ]
            ),
        )

        report = asyncio.run(agent.run("Inventory software for retailers"))

        assert report.competitors[0].official_url is None
        assert "official_url" in report.competitors[0].unavailable_fields

    def test_all_competitor_classifications_are_preserved_and_invalid_value_rejected(self):
        kinds = ("direct", "indirect", "substitute", "unknown")
        results = [
            _make_result(
                url=f"https://company-{kind}.example/product",
                text=f"Company {kind} provides a relevant product for retailers.",
            )
            for kind in kinds
        ]
        candidates = [
            _candidate(
                f"Company {kind}",
                result.url,
                [_source_claim(result)],
                competitor_type=kind,
                classification_basis=(
                    "Analytical inference: This classification reflects the relationship "
                    "to the stated retail inventory need."
                    if kind != "unknown"
                    else (
                        "Analytical inference: Available evidence does not clarify "
                        "the relationship."
                    )
                ),
            )
            for kind, result in zip(kinds, results)
        ]
        agent, _, _, _ = _live_agent(results, _analysis(competitors=candidates))

        report = asyncio.run(agent.run("Inventory software for retailers"))

        assert [profile.competitor_type for profile in report.competitors] == list(kinds)
        assert all(
            profile.classification_basis.startswith("Analytical inference:")
            for profile in report.competitors
        )
        with pytest.raises(ValidationError):
            CompetitorProfileOutput.model_validate(
                {"name": "Acme", "url": "https://acme.example", "competitor_type": "adjacent"}
            )
        with pytest.raises(ValidationError):
            CompetitorProfile(
                name="Acme",
                url="https://acme.example",
                competitor_type="adjacent",
                classification_basis="Analytical inference: unsupported value.",
            )

    def test_missing_classification_basis_downgrades_candidate_to_unknown(self):
        result = _make_result(
            url="https://acme.example/products",
            text="Acme provides inventory management software for retailers.",
        )
        agent, _, _, _ = _live_agent(
            [result],
            _analysis(
                competitors=[
                    _candidate(
                        "Acme",
                        result.url,
                        [_source_claim(result)],
                        competitor_type="direct",
                    )
                ]
            ),
        )

        report = asyncio.run(agent.run("Inventory software for retailers"))

        assert report.competitors[0].competitor_type == "unknown"
        assert "No acceptable classification basis" in report.competitors[0].classification_basis

    @pytest.mark.parametrize("basis", [
        (
            "Analytical inference: We have no basis to tell if the offering competes "
            "directly with this product."
        ),
        "Analytical inference: Cannot determine whether this is a direct competitor.",
        "Analytical inference: Insufficient evidence to classify this company.",
        "Analytical inference: The available evidence is too incomplete to judge the relationship.",
        (
            "Analytical inference: Available evidence is insufficient to establish "
            "whether this company competes directly."
        ),
        (
            "Analytical inference: Evidence is inadequate to establish if this offering "
            "competes with ours."
        ),
    ])
    def test_agent_downgrades_explicit_classification_uncertainty(self, basis):
        result = _make_result(
            url="https://acme.example/products",
            text="Acme provides inventory management software for retailers.",
        )
        agent, _, _, _ = _live_agent(
            [result], _analysis([_candidate(
                "Acme", result.url, [_source_claim(result)], competitor_type="direct",
                classification_basis=basis,
            )]),
        )
        report = asyncio.run(agent.run("Inventory software"))
        assert report.competitors[0].competitor_type == "unknown"

    @pytest.mark.parametrize("text", [
        "Acme was not our vendor.",
        "The article uses Acme as an example before discussing another company.",
        'The report quotes "Acme provides inventory software" without identifying a provider.',
        "Beta provides inventory software; Acme is mentioned only as an example.",
    ])
    def test_agent_omits_incidental_or_negated_identity(self, text):
        result = _make_result(url="https://evidence.example/acme", text=text)
        agent, _, _, _ = _live_agent(
            [result], _analysis([_candidate("Acme", result.url, [_source_claim(result)])]),
        )
        report = asyncio.run(agent.run("Inventory software"))
        assert report.competitors == []
        assert report.evidence_status == "insufficient"

    def test_agent_rejects_quote_about_another_company_as_identity_and_offering(self):
        result = _make_result(
            url="https://evidence.example/acme",
            text="Acme provides a quotation about Beta inventory software while Beta sells it.",
        )
        agent, _, _, _ = _live_agent(
            [result], _analysis([_candidate("Acme", result.url, [_source_claim(result)])]),
        )
        report = asyncio.run(agent.run("Inventory software"))
        assert report.competitors == []
        assert report.evidence_status == "insufficient"

    @pytest.mark.parametrize("text", [
        "Acme's inventory software belongs to Beta.",
        "Acme's product is made by Beta.",
        "Acme's platform is developed by Beta.",
        "Acme's software is owned by Beta.",
        "Acme's inventory product is manufactured by Beta.",
        "Acme's product is provided by Beta.",
        "Acme's software is licensed from Beta.",
        "Acme's platform is licensed by Beta.",
        "Beta owns Acme's inventory software.",
    ])
    def test_agent_rejects_possessive_offering_attributed_to_another_company(self, text):
        result = _make_result(
            url="https://evidence.example/acme",
            text=text,
        )
        agent, _, _, _ = _live_agent(
            [result], _analysis([_candidate("Acme", result.url, [_source_claim(result)])]),
        )
        report = asyncio.run(agent.run("Inventory software"))
        assert report.competitors == []
        assert report.evidence_status == "insufficient"

    def test_agent_accepts_independent_identity_and_offering_source_with_conflicting_source_present(
        self,
    ):
        conflicting = _make_result(
            url="https://evidence.example/acme-ownership",
            text="Acme's inventory software belongs to Beta.",
        )
        independent = _make_result(
            url="https://acme.example/products",
            text="Acme provides inventory management software for retailers.",
        )
        agent, _, _, _ = _live_agent(
            [conflicting, independent],
            _analysis([_candidate(
                "Acme", independent.url, [_source_claim(independent)],
            )]),
        )
        report = asyncio.run(agent.run("Inventory software"))
        assert len(report.competitors) == 1
        assert report.competitors[0].name == "Acme"
        assert all(
            "belongs to Beta" not in claim.text for claim in report.competitors[0].claims
        )

    def test_agent_rejects_offering_not_associated_with_candidate(self):
        identity = _make_result(
            url="https://acme.example/about",
            text="Acme is a company that serves independent retailers.",
        )
        unrelated_offering = _make_result(
            url="https://catalog.example/beta",
            text="Acme appears in this article. Beta supplies inventory software to retailers.",
        )
        agent, _, _, _ = _live_agent(
            [identity, unrelated_offering],
            _analysis([_candidate(
                "Acme", identity.url, [_source_claim(unrelated_offering)],
            )]),
        )
        report = asyncio.run(agent.run("Inventory software"))
        assert report.competitors == []
        assert report.evidence_status == "insufficient"

    def test_agent_canonical_source_is_stable_when_search_results_reverse(self):
        first = _make_result(
            url="https://alpha.example/acme",
            title="Acme provider profile",
            text="Acme provides inventory software for retailers.",
        )
        second = _make_result(
            url="https://beta.example/acme",
            title="Acme company profile",
            text="Acme is a company that provides retail inventory tools.",
        )
        output = _analysis([_candidate("Acme", first.url, [_source_claim(first)])])
        reports = []
        for results in ([first, second], [second, first]):
            agent, _, _, _ = _live_agent(results, output)
            reports.append(asyncio.run(agent.run("Inventory software")))
        assert reports[0].competitors[0].url == reports[1].competitors[0].url
        assert reports[0].competitors[0].domain == reports[1].competitors[0].domain
        assert reports[0].competitors[0].url == "https://alpha.example/acme"

    def test_duplicate_source_content_preserves_distinct_retrieval_occurrences(self):
        from app.agents.competitor_analysis.agent import _prepare_sources

        first = _make_result(
            url="https://acme.example/product",
            title="Acme Inventory",
            text="Acme provides inventory management software.",
            query="inventory competitors",
            category="direct_competitors",
        )
        second = _make_result(
            url="https://acme.example/product",
            title="Acme Inventory",
            text="Acme provides inventory management software.",
            query="retail inventory alternatives",
            category="alternatives",
        )

        sources = _prepare_sources([first, second, first])
        reversed_sources = _prepare_sources([second, first, second])

        assert len(sources) == 1
        assert sources[0].source_id == _source_id(first) == _source_id(second)
        assert reversed_sources[0].source_id == sources[0].source_id
        assert sources[0].occurrences == [
            SourceOccurrence(query="inventory competitors", category="direct_competitors"),
            SourceOccurrence(query="retail inventory alternatives", category="alternatives"),
        ]
        occurrence_content = {(item.query, item.category) for item in sources[0].occurrences}
        reversed_occurrence_content = {
            (item.query, item.category) for item in reversed_sources[0].occurrences
        }
        assert occurrence_content == reversed_occurrence_content
        assert (sources[0].query, sources[0].category) == (
            "inventory competitors",
            "direct_competitors",
        )
        assert (reversed_sources[0].query, reversed_sources[0].category) == (
            "retail inventory alternatives",
            "alternatives",
        )

    def test_profile_factual_fields_require_source_attributed_claims(self):
        with pytest.raises(ValueError, match="description must be populated only"):
            _schema_profile(description="Unattributed company description")

    def test_inference_claim_cannot_populate_factual_profile_fields(self):
        source_id = "src_acme"
        inference = EvidenceClaim(
            field="offering",
            text="Analytical inference: Acme may forecast inventory.",
            claim_type="inference",
            source_ids=[source_id],
            source_excerpts=[
                SourceExcerpt(source_id=source_id, excerpt="Acme provides inventory software.")
            ],
            inference_basis="The source mentions Acme's inventory software.",
        )
        with pytest.raises(ValueError, match="offerings must be populated only"):
            _schema_profile(
                extra_claims=[inference],
                offerings=["Analytical inference: Acme may forecast inventory."],
            )

    def test_insufficient_evidence_report_remains_valid(self):
        report = CompetitorReport(
            idea="A new retail inventory tool",
            evidence_status="insufficient",
            unavailable_information=["competitor_profiles", "market_gaps"],
        )
        assert report.competitors == []
        assert report.sources == []

    def test_profile_source_ids_must_resolve_to_report_sources(self):
        source_id = "src_missing"
        profile = _schema_profile(source_id=source_id)
        with pytest.raises(ValueError, match="Profile source IDs must exist"):
            CompetitorReport(idea="Retail inventory software", competitors=[profile])

    def test_public_schema_rejects_contradictory_ownership_excerpt(self):
        excerpt = (
            "Acme's official website is https://fake.example, but that link is not owned "
            "or controlled by Acme."
        )
        with pytest.raises(ValueError, match="affirmative ownership excerpt"):
            _official_report("https://fake.example", "https://fake.example", excerpt)

    def test_public_schema_rejects_unrelated_ownership_excerpt(self):
        excerpt = "The official website of Beta is https://beta.example"
        with pytest.raises(ValueError, match="affirmative ownership excerpt"):
            _official_report("https://beta.example", "https://beta.example", excerpt)

    def test_public_schema_rejects_url_absent_from_ownership_excerpt(self):
        excerpt = "Acme official website is https://acme.example"
        with pytest.raises(ValueError, match="affirmative ownership excerpt"):
            _official_report("https://acme.example", "https://other.example", excerpt)

    def test_public_schema_rejects_invalid_official_url_scheme(self):
        excerpt = "Acme official website is javascript:alert(1)"
        with pytest.raises(ValueError, match="affirmative ownership excerpt"):
            _official_report("javascript:alert(1)", "javascript:alert(1)", excerpt)

    def test_public_schema_accepts_exact_affirmative_ownership_evidence(self):
        excerpt = "Acme official website is https://acme.example"
        report = _official_report("https://acme.example", "https://acme.example", excerpt)
        assert report.competitors[0].official_url == "https://acme.example"

    def test_public_schema_rejects_fabricated_identity_name(self):
        with pytest.raises(ValueError, match="affirmatively associate"):
            _schema_profile(name="Fabricated Corp")

    @pytest.mark.parametrize("text", [
        "Acme was not our vendor.",
        "The article uses Acme as an example before discussing another company.",
        'The report quotes "Acme provides inventory software" without identifying a provider.',
        "Beta provides inventory software; Acme is mentioned only as an example.",
    ])
    def test_public_schema_rejects_nonaffirmative_identity(self, text):
        with pytest.raises(ValueError, match="affirmatively associate"):
            _schema_profile(text=text)

    @pytest.mark.parametrize("text", [
        "Acme is a company that provides inventory software.",
        "Acme supplies inventory management software to retailers.",
    ])
    def test_public_schema_accepts_affirmative_company_and_provider_identity(self, text):
        assert _schema_profile(text=text).name == "Acme"

    def test_public_schema_rejects_offering_from_unrelated_context(self):
        unrelated = EvidenceClaim(
            field="offering",
            text="Acme was mentioned in the article; Beta supplies retail inventory software.",
            claim_type="source_attributed",
            source_ids=["src_other"],
            source_excerpts=[SourceExcerpt(
                source_id="src_other",
                excerpt=(
                    "Acme was mentioned in the article; "
                    "Beta supplies retail inventory software."
                ),
                source_url="https://catalog.example/acme",
                source_title="Inventory catalog",
            )],
        )
        with pytest.raises(ValueError, match="Offering evidence must affirmatively associate"):
            _schema_profile(extra_claims=[unrelated])

    def test_public_schema_rejects_quote_about_another_company_as_identity_and_offering(self):
        with pytest.raises(ValueError, match="affirmatively associate"):
            _schema_profile(
                text="Acme provides a quotation about Beta inventory software while Beta sells it."
            )

    @pytest.mark.parametrize("text", [
        "Acme's inventory software belongs to Beta.",
        "Acme's product is made by Beta.",
        "Acme's platform is developed by Beta.",
        "Acme's software is owned by Beta.",
        "Acme's inventory product is manufactured by Beta.",
        "Acme's product is provided by Beta.",
        "Acme's software is licensed from Beta.",
        "Acme's platform is licensed by Beta.",
        "Beta owns Acme's inventory software.",
    ])
    def test_public_schema_rejects_possessive_offering_attributed_to_another_company(self, text):
        with pytest.raises(ValueError, match="affirmatively associate"):
            _schema_profile(text=text)

    def test_public_schema_accepts_independent_identity_with_conflicting_source_present(self):
        positive_text = "Acme provides inventory management software for retailers."
        profile = _schema_profile(text=positive_text)
        report = CompetitorReport(
            idea="Inventory management software",
            competitors=[profile],
            sources=[
                EvidenceSource(
                    source_id="src_acme", url="https://acme.example/products",
                    title="Acme products", text=positive_text,
                ),
                EvidenceSource(
                    source_id="src_conflict", url="https://evidence.example/acme",
                    title="Product attribution", text="Acme's inventory software belongs to Beta.",
                ),
            ],
            evidence_status="partial",
        )
        assert report.competitors[0].name == "Acme"

    @pytest.mark.parametrize("competitor_type", ["direct", "indirect", "substitute"])
    def test_public_schema_accepts_meaningful_classification_reasoning(self, competitor_type):
        profile = _schema_profile(
            competitor_type=competitor_type,
            classification_basis=(
                "Analytical inference: The offering addresses the same retail stock need, "
                "with a different delivery model and customer workflow."
            ),
        )
        assert profile.competitor_type == competitor_type

    def test_public_schema_keeps_qualified_reasoning_when_uncertainty_is_not_about_relation(self):
        profile = _schema_profile(
            competitor_type="direct",
            classification_basis=(
                "Analytical inference: Pricing remains uncertain, but the documented "
                "inventory offering serves the same retailer stock-management need."
            ),
        )
        assert profile.competitor_type == "direct"

    def test_public_schema_rejects_identity_inference_or_missing_identity(self):
        with pytest.raises(ValueError, match="source-attributed identity"):
            _schema_profile(extra_claims=[EvidenceClaim(
                field="competitor_identity", text="Analytical inference: likely Acme.",
                claim_type="inference", source_ids=["src_acme"],
                source_excerpts=[SourceExcerpt(
                    source_id="src_acme", excerpt="Acme provides inventory software.",
                    source_url="https://acme.example/products", source_title="Acme products",
                )], inference_basis="The source appears related.",
            )])
        offering = EvidenceClaim(
            field="offering", text="Acme provides inventory software.",
            claim_type="source_attributed", source_ids=["src_acme"],
            source_excerpts=[SourceExcerpt(
                source_id="src_acme", excerpt="Acme provides inventory software.",
                source_url="https://acme.example/products", source_title="Acme products",
            )],
        )
        with pytest.raises(ValueError, match="source-attributed identity"):
            CompetitorProfile(
                name="Acme", url="https://acme.example/products", domain="acme.example",
                source_ids=["src_acme"], claims=[offering],
                offerings=['Source excerpt [src_acme]: "Acme provides inventory software."'],
            )

    def test_public_schema_validates_representative_evidence_domain(self):
        profile = _schema_profile(url="https://www.evidence.example/acme")
        assert profile.domain == "evidence.example"
        for bad_domain in ("acme.example", "unrelated.example", ""):
            with pytest.raises(ValueError, match="domain must match"):
                _schema_profile(url="https://evidence.example/acme", domain=bad_domain)

    def test_public_schema_uses_identity_source_for_domain_with_multiple_sources(self):
        identity_text = "Acme provides inventory software."
        first_id, second_id = "src_identity", "src_product"
        identity_claim = EvidenceClaim(
            field="competitor_identity", text=identity_text,
            claim_type="source_attributed", source_ids=[first_id, second_id],
            source_excerpts=[
                SourceExcerpt(
                    source_id=first_id, excerpt=identity_text,
                    source_url="https://evidence.example/acme", source_title="Acme profile",
                ),
                SourceExcerpt(
                    source_id=second_id, excerpt=identity_text,
                    source_url="https://catalog.example/acme", source_title="Acme listing",
                ),
            ],
        )
        offering = EvidenceClaim(
            field="offering", text=identity_text, claim_type="source_attributed",
            source_ids=[first_id], source_excerpts=[SourceExcerpt(
                source_id=first_id, excerpt=identity_text,
                source_url="https://evidence.example/acme", source_title="Acme profile",
            )],
        )
        profile = CompetitorProfile(
            name="Acme", url="https://evidence.example/acme", domain="evidence.example",
            source_urls=["https://evidence.example/acme", "https://catalog.example/acme"],
            source_ids=[first_id, second_id], claims=[identity_claim, offering],
            offerings=[f'Source excerpt [{first_id}]: "{identity_text}"'],
        )
        report = CompetitorReport(
            idea="Retail inventory",
            competitors=[profile],
            sources=[
                EvidenceSource(
                    source_id=first_id, url="https://evidence.example/acme",
                    title="Acme profile", text=identity_text,
                ),
                EvidenceSource(
                    source_id=second_id, url="https://catalog.example/acme",
                    title="Acme listing", text=identity_text,
                ),
            ],
        )
        assert report.competitors[0].domain == "evidence.example"

    def test_canonical_source_is_independent_of_claim_excerpt_and_report_order(self):
        text = "Acme provides inventory software for retailers."
        source_records = {
            "src_a": EvidenceSource(
                source_id="src_a", url="https://alpha.example/acme",
                title="Acme profile", text=text,
            ),
            "src_b": EvidenceSource(
                source_id="src_b", url="https://beta.example/acme",
                title="Acme provider profile", text=text,
            ),
        }

        def build_report(
            reverse_claims=False, reverse_excerpts=False, reverse_sources=False, grouped=False
        ):
            ids = ["src_a", "src_b"]
            if reverse_excerpts:
                ids.reverse()
            identity_claims = (
                [EvidenceClaim(
                    field="competitor_identity", text=text, claim_type="source_attributed",
                    source_ids=ids, source_excerpts=[SourceExcerpt(
                        source_id=source_id, excerpt=text,
                        source_url=source_records[source_id].url,
                        source_title=source_records[source_id].title,
                    ) for source_id in ids],
                )]
                if grouped
                else [EvidenceClaim(
                    field="competitor_identity", text=text, claim_type="source_attributed",
                    source_ids=[source_id], source_excerpts=[SourceExcerpt(
                        source_id=source_id, excerpt=text,
                        source_url=source_records[source_id].url,
                        source_title=source_records[source_id].title,
                    )],
                ) for source_id in ids]
            )
            if reverse_claims:
                identity_claims.reverse()
            canonical_id = "src_a"
            offering = EvidenceClaim(
                field="offering", text=text, claim_type="source_attributed",
                source_ids=[canonical_id], source_excerpts=[SourceExcerpt(
                    source_id=canonical_id, excerpt=text,
                    source_url=source_records[canonical_id].url,
                    source_title=source_records[canonical_id].title,
                )],
            )
            claims = [*identity_claims, offering]
            profile_ids = list(dict.fromkeys(
                source_id for claim in claims for source_id in claim.source_ids
            ))
            profile = CompetitorProfile(
                name="Acme", url=source_records[canonical_id].url,
                domain="alpha.example",
                source_urls=[source_records[source_id].url for source_id in profile_ids],
                source_ids=profile_ids, claims=claims,
                offerings=[f'Source excerpt [{canonical_id}]: "{text}"'],
            )
            source_order = ["src_a", "src_b"]
            if reverse_sources:
                source_order.reverse()
            return CompetitorReport(
                idea="Inventory software", competitors=[profile],
                sources=[source_records[source_id] for source_id in source_order],
            )

        reports = [
            build_report(),
            build_report(reverse_claims=True),
            build_report(reverse_excerpts=True),
            build_report(reverse_claims=True, reverse_excerpts=True, reverse_sources=True),
            build_report(grouped=True),
            build_report(grouped=True, reverse_excerpts=True, reverse_sources=True),
        ]
        assert {report.competitors[0].url for report in reports} == {
            "https://alpha.example/acme"
        }
        assert {report.competitors[0].domain for report in reports} == {"alpha.example"}

    def test_public_schema_rejects_forged_canonical_url_and_domain(self):
        for overrides in (
            {"profile_url": "https://beta.example/acme"},
            {"domain": "beta.example"},
        ):
            with pytest.raises(
                ValueError, match="legacy profile URL|representative evidence-source URL"
            ):
                _schema_profile(**overrides)

    def test_public_schema_requires_valid_representative_source_url(self):
        with pytest.raises(ValueError, match=r"valid HTTP\(S\) source URL"):
            CompetitorProfile(
                name="Acme", url="not-a-url", domain="", source_ids=["src_acme"],
                claims=[EvidenceClaim(
                    field="competitor_identity", text="Acme provides inventory software.",
                    claim_type="source_attributed", source_ids=["src_acme"],
                    source_excerpts=[SourceExcerpt(
                        source_id="src_acme", excerpt="Acme provides inventory software.",
                        source_url="not-a-url",
                    )],
                )],
            )
        with pytest.raises(ValueError, match="requires its source URL metadata"):
            CompetitorProfile(
                name="Acme", url="https://acme.example/products", domain="acme.example",
                source_ids=["src_acme"], claims=[EvidenceClaim(
                    field="competitor_identity", text="Acme provides inventory software.",
                    claim_type="source_attributed", source_ids=["src_acme"],
                    source_excerpts=[SourceExcerpt(
                        source_id="src_acme", excerpt="Acme provides inventory software.",
                    )],
                )],
            )

    def test_public_schema_rejects_cross_source_official_url_conflicts(self):
        excerpt = "Acme official website is https://acme.example"
        report = _official_report("https://acme.example", "https://acme.example", excerpt)
        report.sources.append(EvidenceSource(
            source_id="src_denial", url="https://news.example/item", title="News",
            text="https://acme.example does not belong to Acme.",
        ))
        with pytest.raises(ValueError, match="conflicts with another retrieved source"):
            report.__class__.model_validate(report.model_dump())

    def test_public_schema_rejects_conflicting_explicit_official_urls(self):
        excerpt = "Acme official website is https://acme.example"
        report = _official_report("https://acme.example", "https://acme.example", excerpt)
        report.sources.append(EvidenceSource(
            source_id="src_conflict", url="https://news.example/item", title="News",
            text="official website of Acme is https://different.example",
        ))
        with pytest.raises(ValueError, match="conflicts with another retrieved source"):
            CompetitorReport.model_validate(report.model_dump())

    def test_public_schema_ignores_unrelated_url_as_official_conflict(self):
        excerpt = "Acme official website is https://acme.example"
        report = _official_report("https://acme.example", "https://acme.example", excerpt)
        report.sources.append(EvidenceSource(
            source_id="src_unrelated", url="https://news.example/item", title="News",
            text="Another unrelated company website is https://other.example",
        ))
        validated = CompetitorReport.model_validate(report.model_dump())
        assert validated.competitors[0].official_url == "https://acme.example"

    @pytest.mark.parametrize("basis", [
        "Analytical inference:",
        "Analytical inference: unclear",
        "Analytical inference: not enough information to determine the relationship.",
        (
            "Analytical inference: Available evidence is insufficient to establish "
            "whether this company competes directly."
        ),
        (
            "Analytical inference: Evidence is inadequate to establish if this offering "
            "competes with ours."
        ),
    ])
    def test_public_schema_downgrades_empty_placeholder_or_uncertain_classification(self, basis):
        profile = _schema_profile(
            competitor_type="direct", classification_basis=basis,
        )
        assert profile.competitor_type == "unknown"
        assert "could not be established" in profile.classification_basis

    def test_report_cannot_label_analytical_competitor_type_source_attributed(self):
        excerpt = "Acme provides inventory management software for small retailers."
        source_id = "src_classification"
        source = EvidenceSource(
            source_id=source_id,
            url="https://acme.example/products",
            text=excerpt,
        )
        profile = _schema_profile(
            source_id=source_id, url=source.url, text=excerpt,
            competitor_type="direct",
            classification_basis="Analytical inference: same need and customer segment.",
        )
        with pytest.raises(ValueError, match="cannot be labeled source_attributed"):
            CompetitorReport(
                idea="Retail inventory software",
                competitors=[profile],
                sources=[source],
                evidence_status="source_attributed",
            )

    def test_public_schema_rejects_ownership_claim_from_third_party_record(self):
        excerpt = "Acme official website is https://acme.example"
        with pytest.raises(ValueError, match="affirmative ownership excerpt"):
            _official_report("https://reviews.example/acme", "https://acme.example", excerpt)

    def test_public_schema_rejects_official_url_without_claim(self):
        with pytest.raises(ValueError, match="source-attributed official_website claim"):
            _schema_profile(official_url="https://acme.example")

    def test_public_schema_rejects_excerpt_that_differs_from_report_source(self):
        source_id = "src_mismatch"
        source = EvidenceSource(
            source_id=source_id,
            url="https://acme.example/products",
            text="Acme offers inventory software.",
        )
        excerpt = "Acme offers a verified forecasting feature."
        profile = _schema_profile(source_id=source_id, url=source.url, text=excerpt)
        with pytest.raises(ValueError, match="match an existing report source"):
            CompetitorReport(
                idea="Retail inventory software",
                competitors=[profile],
                sources=[source],
            )

    def test_classification_basis_is_required_to_be_explicitly_analytical(self):
        profile = _schema_profile(
            competitor_type="direct", classification_basis="Acme is a direct competitor."
        )
        assert profile.competitor_type == "unknown"
        with pytest.raises(ValueError, match="identity evidence"):
            CompetitorProfile(name="Unknown", url="https://source.example")

    def test_empty_insufficient_evidence_report_remains_valid(self):
        report = CompetitorReport(idea="Unknown", evidence_status="insufficient")
        assert report.competitors == []

    def test_valid_exact_excerpt_and_source_id_are_attributed(self):
        result = _make_result(
            url="https://Acme.example:443/products/",
            title="Acme products",
            text="Acme provides inventory management software for independent retailers.",
        )
        agent, _, _, sources = _live_agent(
            [result],
            _analysis(
                competitors=[
                    _candidate(
                        "Acme",
                        "https://acme.example/products",
                        [_source_claim(result)],
                    )
                ]
            ),
        )
        generated_id = sources[0].source_id
        report = asyncio.run(agent.run("Inventory management for retailers"))

        assert len(report.competitors) == 1
        assert report.competitors[0].url == result.url
        assert report.competitors[0].source_ids == [generated_id]
        assert report.evidence_status == "partial"
        claim = report.competitors[0].claims[-1]
        assert claim.claim_type == "source_attributed"
        assert claim.text == claim.source_excerpts[0].excerpt == result.text
        assert report.competitors[0].offerings[0].startswith("Source excerpt [")

    def test_fabricated_gemini_url_is_rejected(self):
        result = _make_result(
            url="https://acme.example/products",
            text="Acme provides inventory management software for independent retailers.",
        )
        agent, _, _, _ = _live_agent(
            [result],
            _analysis(
                competitors=[
                    _candidate(
                        "Acme",
                        "https://fabricated.example/products",
                        [_source_claim(result)],
                    )
                ]
            ),
        )
        report = asyncio.run(agent.run("Inventory management for retailers"))

        assert report.competitors == []
        assert report.evidence_status == "insufficient"
        assert "No competitor profiles passed source-attribution" in report.summary

    def test_unrelated_path_on_same_domain_is_not_a_url_match(self):
        result = _make_result(
            url="https://acme.example/products/inventory",
            text="Acme provides inventory management software for independent retailers.",
        )
        agent, _, _, _ = _live_agent(
            [result],
            _analysis(
                competitors=[
                    _candidate(
                        "Acme",
                        "https://acme.example/reviews/other-company",
                        [_source_claim(result)],
                    )
                ]
            ),
        )
        report = asyncio.run(agent.run("Inventory management for retailers"))

        assert report.competitors == []
        assert report.evidence_status == "insufficient"

    def test_unsupported_excerpt_is_dropped_even_with_valid_url(self):
        result = _make_result(
            url="https://acme.example/products",
            text="Acme provides inventory management software for independent retailers.",
        )
        agent, _, _, _ = _live_agent(
            [result],
            _analysis(
                competitors=[
                    _candidate(
                        "Acme",
                        result.url,
                        [
                            _source_claim(result),
                            _claim(
                                "strength",
                                "Acme serves 9 million customers worldwide",
                                [_source_id(result)],
                                source_excerpts=[_source_excerpt(result)],
                            ),
                        ],
                    )
                ]
            ),
        )
        report = asyncio.run(agent.run("Inventory management for retailers"))

        assert len(report.competitors) == 1
        profile = report.competitors[0]
        assert len(profile.offerings) == 1
        assert "Source excerpt [" in profile.offerings[0]
        assert profile.strengths == []
        assert "strengths" in profile.unavailable_fields
        assert all("9 million" not in claim.text for claim in profile.claims)
        assert report.evidence_status == "partial"
        assert report.unsupported_claims_count == 1

    def test_result_title_alone_does_not_establish_competitor_identity(self):
        result = _make_result(
            url="https://reviews.example/inventory",
            title="User Reviews",
            text="Customers say inventory software can be expensive and difficult to use.",
        )
        agent, _, _, _ = _live_agent(
            [result],
            _analysis(
                competitors=[
                    _candidate(
                        "User Reviews",
                        result.url,
                        [_claim(
                            "offering",
                            "User Reviews offers inventory software",
                            [],
                            source_excerpts=[],
                        )],
                    )
                ]
            ),
        )
        report = asyncio.run(agent.run("Inventory management for retailers"))

        assert report.competitors == []
        assert report.evidence_status == "insufficient"

    def test_each_source_attribution_keeps_its_own_source_id(self):
        result_one = _make_result(
            url="https://acme.example/products",
            title="Acme inventory software",
            text="Acme provides inventory management software for retailers.",
        )
        result_two = _make_result(
            url="https://acme.example/products?source=second",
            title="Acme integrations",
            text=result_one.text,
        )
        _, _, _, sources = _live_agent([result_one, result_two], _analysis())
        first_id, second_id = [source.source_id for source in sources]
        agent, _, _, _ = _live_agent(
            [result_one, result_two],
            _analysis(
                competitors=[
                    _candidate(
                        "Acme",
                        result_one.url,
                        [
                            _claim(
                                "offering",
                                result_one.text,
                                [first_id, second_id],
                                source_excerpts=[
                                    _source_excerpt(result_one),
                                    _source_excerpt(result_two),
                                ],
                            ),
                        ],
                    )
                ]
            ),
        )
        report = asyncio.run(agent.run("Inventory management for retailers"))

        claim = report.competitors[0].claims[-1]
        assert claim.source_ids == [first_id, second_id]
        assert [citation.excerpt for citation in claim.source_excerpts] == [
            result_one.text,
            result_two.text,
        ]

    def test_missing_source_ids_are_generated_deterministically_and_not_guessed(self):
        result = _make_result(
            url="https://acme.example/products",
            text="Acme provides inventory management software for independent retailers.",
        )
        output = _analysis(
            competitors=[
                _candidate(
                    "Acme",
                    result.url,
                    [
                            _claim(
                                "offering",
                                result.text,
                                [],
                                source_excerpts=[_source_excerpt(result)],
                            )
                    ],
                )
            ]
        )
        agent, _, llm, sources = _live_agent([result], output)
        first_report = asyncio.run(agent.run("Inventory management for retailers"))
        first_id = llm.snippets[0]["source_id"]
        agent._llm = FixedAnalysisProvider(output)
        second_report = asyncio.run(agent.run("Inventory management for retailers"))
        second_id = agent._llm.snippets[0]["source_id"]

        assert first_id == second_id == sources[0].source_id
        assert first_id.startswith("src_")
        assert first_report.competitors == second_report.competitors == []

    def test_unknown_source_id_is_rejected(self):
        result = _make_result(
            url="https://acme.example/products",
            text="Acme provides inventory management software for independent retailers.",
        )
        agent, _, _, _ = _live_agent(
            [result],
            _analysis(
                competitors=[
                    _candidate(
                        "Acme",
                        result.url,
                        [
                            _claim(
                                "offering",
                                result.text,
                                ["unknown-source-id"],
                                source_excerpts=[
                                    SourceExcerpt(
                                        source_id="unknown-source-id", excerpt=result.text
                                    )
                                ],
                            )
                        ],
                    )
                ]
            ),
        )
        report = asyncio.run(agent.run("Inventory management for retailers"))

        assert report.competitors == []
        assert report.unsupported_claims_count >= 1
        assert report.evidence_status == "insufficient"

    def test_fabricated_excerpt_is_rejected_with_valid_source_id(self):
        result = _make_result(
            url="https://acme.example/products",
            text="Acme provides inventory management software for independent retailers.",
        )
        source_id = _source_id(result)
        fabricated_excerpt = "Acme serves 9 million retailers worldwide."
        agent, _, _, _ = _live_agent(
            [result],
            _analysis(
                competitors=[
                    _candidate(
                        "Acme",
                        result.url,
                        [
                            _claim(
                                "offering",
                                fabricated_excerpt,
                                [source_id],
                                source_excerpts=[
                                    SourceExcerpt(
                                        source_id=source_id,
                                        excerpt=fabricated_excerpt,
                                    )
                                ],
                            )
                        ],
                    )
                ]
            ),
        )
        report = asyncio.run(agent.run("Inventory management for retailers"))

        assert report.competitors == []
        assert report.unsupported_claims_count >= 1
        assert report.evidence_status == "insufficient"

    def test_claim_followed_by_explicit_negation_is_retained_only_in_full_context(self):
        result = _make_result(
            url="https://acme.example/products",
            text="Acme offers forecasting. However, Acme does not offer forecasting.",
        )
        truncated = "Acme offers forecasting."
        agent, _, _, _ = _live_agent(
            [result],
            _analysis(
                competitors=[
                    _candidate(
                        "Acme",
                        result.url,
                        [
                            _claim(
                                "offering",
                                truncated,
                                [_source_id(result)],
                                source_excerpts=[
                                    SourceExcerpt(
                                        source_id=_source_id(result), excerpt=truncated
                                    )
                                ],
                            )
                        ],
                    )
                ]
            ),
        )
        report = asyncio.run(agent.run("Inventory forecasting"))

        assert report.competitors == []
        assert report.evidence_status == "insufficient"

    def test_denial_cannot_be_rewritten_as_a_positive_fact(self):
        result = _make_result(
            url="https://acme.example/products",
            text="Acme does not provide inventory forecasting.",
        )
        agent, _, _, _ = _live_agent(
            [result],
            _analysis(
                competitors=[
                    _candidate(
                        "Acme",
                        result.url,
                        [
                            _claim(
                                "offering",
                                "Acme provides inventory forecasting.",
                                [_source_id(result)],
                                source_excerpts=[_source_excerpt(result)],
                            )
                        ],
                    )
                ]
            ),
        )
        report = asyncio.run(agent.run("Inventory forecasting"))

        assert report.competitors == []
        assert report.unsupported_claims_count >= 1

    def test_quote_or_attribution_is_returned_as_a_source_excerpt_not_fact(self):
        result = _make_result(
            url="https://reviews.example/acme",
            text=(
                'A reviewer wrote, "Acme offers inventory forecasting," but the reviewer '
                "could not confirm the feature."
            ),
        )
        agent, _, _, _ = _live_agent(
            [result],
            _analysis(
                competitors=[
                    _candidate("Acme", result.url, [_source_claim(result)])
                ]
            ),
        )
        report = asyncio.run(agent.run("Inventory forecasting"))

        assert report.competitors == []
        assert report.evidence_status == "insufficient"

    def test_matching_words_in_unrelated_context_do_not_validate_paraphrase(self):
        result = _make_result(
            url="https://acme.example/about",
            text=(
                "Acme appears in this article. The phrase ‘Acme offers free inventory "
                "forecasting’ is an unrelated example, not a statement about Acme."
            ),
        )
        agent, _, _, _ = _live_agent(
            [result],
            _analysis(
                competitors=[
                    _candidate(
                        "Acme",
                        result.url,
                        [
                            _claim(
                                "offering",
                                "Acme offers free inventory forecasting",
                                [_source_id(result)],
                                source_excerpts=[_source_excerpt(result)],
                            )
                        ],
                    )
                ]
            ),
        )
        report = asyncio.run(agent.run("Inventory forecasting"))

        assert report.competitors == []
        assert report.evidence_status == "insufficient"

    def test_unrelated_inference_source_is_rejected(self):
        acme = _make_result(
            url="https://acme.example/products",
            text="Acme provides inventory forecasting for independent retailers.",
        )
        beta = _make_result(
            url="https://beta.example/products",
            text="Beta provides inventory forecasting for large distributors.",
        )
        agent, _, _, _ = _live_agent(
            [acme, beta],
            _analysis(
                competitors=[
                    _candidate(
                        "Acme",
                        acme.url,
                        [
                            _source_claim(acme),
                            _claim(
                                "strength",
                                "Analytical inference: Acme is preferred by small shops.",
                                [_source_id(beta)],
                                claim_type="inference",
                                source_excerpts=[_source_excerpt(beta)],
                                inference_basis="The cited text concerns inventory products.",
                            ),
                        ],
                    )
                ]
            ),
        )
        report = asyncio.run(agent.run("Inventory forecasting"))

        assert len(report.competitors) == 1
        assert all(claim.claim_type != "inference" for claim in report.competitors[0].claims)
        assert report.evidence_status == "partial"

    def test_relevant_inference_is_labeled_and_excluded_from_factual_fields(self):
        result = _make_result(
            url="https://acme.example/products",
            text="Acme provides inventory forecasting for independent retailers.",
        )
        inference = _claim(
            "strength",
            "Analytical inference: Acme may suit retailers with limited staff.",
            [_source_id(result)],
            claim_type="inference",
            source_excerpts=[_source_excerpt(result)],
            inference_basis=(
                "The excerpt names Acme and describes inventory forecasting for retailers."
            ),
        )
        agent, _, _, _ = _live_agent(
            [result],
            _analysis(
                competitors=[
                    _candidate("Acme", result.url, [_source_claim(result), inference])
                ]
            ),
        )
        report = asyncio.run(agent.run("Inventory forecasting"))

        profile = report.competitors[0]
        assert any(claim.claim_type == "inference" for claim in profile.claims)
        assert all("Analytical inference" not in value for value in profile.strengths)
        assert report.evidence_status == "partial"

    def test_paraphrased_supported_statement_is_rejected_without_verification(self):
        result = _make_result(
            url="https://acme.example/products",
            text="Acme provides inventory forecasting software to independent retailers.",
        )
        agent, _, _, _ = _live_agent(
            [result],
            _analysis(
                competitors=[
                    _candidate(
                        "Acme",
                        result.url,
                        [
                            _claim(
                                "offering",
                                "Acme offers inventory prediction tools to small shops.",
                                [_source_id(result)],
                                source_excerpts=[_source_excerpt(result)],
                            )
                        ],
                    )
                ]
            ),
        )
        report = asyncio.run(agent.run("Inventory forecasting"))

        assert report.competitors == []
        assert report.evidence_status == "insufficient"

    def test_source_id_encoding_does_not_collide_on_field_delimiters(self):
        first = _make_result(
            url="https://source.example/item",
            title="title\x1fmiddle",
            text="end",
        )
        second = _make_result(
            url="https://source.example/item",
            title="title",
            text="middle\x1fend",
        )
        agent, _, llm, sources = _live_agent([first, second], _analysis())
        report = asyncio.run(agent.run("Inventory product research"))

        assert len(sources) == 2
        assert sources[0].source_id != sources[1].source_id
        assert report.sources[0].text == first.text
        assert llm.snippets[1]["source_id"] == sources[1].source_id

    def test_rule_based_fallback_does_not_publish_heuristic_competitors(self):
        result = _make_result(
            url="https://reviews.example/inventory",
            title="Acme Inventory Software Reviews",
            text="A tool for retailers. Users say the product is expensive.",
        )
        provider = FixedSearchProvider([result])
        report = asyncio.run(
            CompetitorDiscoveryAgent(search_provider=provider).run(
                "Inventory management for retailers"
            )
        )

        assert report.competitors == []
        assert report.gap_analysis == []
        assert report.sources
        assert report.evidence_status == "degraded"
        assert report.unavailable_information == ["competitor_profiles", "market_gaps"]
        assert "validation was unavailable" in report.summary

    def test_rejected_candidates_return_safe_insufficient_evidence(self):
        result = _make_result(
            url="https://reviews.example/inventory",
            title="Inventory Reviews",
            text="Retail customers discuss several inventory products.",
        )
        agent, _, _, sources = _live_agent(
            [result],
            _analysis(
                competitors=[
                    _candidate("Invented Inc", "https://invented.example", []),
                    _candidate(
                        "Inventory Reviews",
                        result.url,
                        [_claim("offering", "Inventory Reviews sells inventory software", [""])],
                    ),
                ],
                gap_analysis=[
                    _claim("market_gap", "Retailers pay $100 monthly", ["unknown"])
                ],
            ),
        )
        # Exercise deterministic source references even though these candidates are rejected.
        assert sources[0].source_id
        report = asyncio.run(agent.run("Inventory management for retailers"))

        assert report.competitors == []
        assert report.gap_analysis == []
        assert report.evidence_status == "insufficient"
        assert report.summary.startswith("No competitor profiles passed source-attribution")


# ---------------------------------------------------------------------------
# CompetitorDiscoveryAgent — run output
# ---------------------------------------------------------------------------

class TestAgentRun:
    @pytest.mark.asyncio
    async def test_run_returns_competitor_report(self, agent):
        """run() must return a CompetitorReport instance."""
        report = await agent.run("AI resume screener for HR")
        assert isinstance(report, CompetitorReport)

    @pytest.mark.asyncio
    async def test_report_contains_idea(self, agent):
        """Report must echo the input idea."""
        idea = "AI resume screener for HR"
        report = await agent.run(idea)
        assert report.idea == idea

    @pytest.mark.asyncio
    async def test_report_has_competitors(self, agent):
        """Fallback must not present heuristic snippets as verified competitors."""
        report = await agent.run("AI resume screener for HR")
        assert report.competitors == []
        assert report.evidence_status == "degraded"

    @pytest.mark.asyncio
    async def test_competitors_have_required_fields(self, agent):
        """Fallback returns source evidence without unsupported competitor profiles."""
        report = await agent.run("AI resume screener for HR")
        assert report.competitors == []
        assert report.sources

    @pytest.mark.asyncio
    async def test_report_has_search_queries(self, agent):
        """Report must list the queries that were used."""
        report = await agent.run("AI resume screener for HR")
        assert len(report.search_queries_used) > 0

    @pytest.mark.asyncio
    async def test_report_has_summary(self, agent):
        """Report must include a non-empty summary."""
        report = await agent.run("AI resume screener for HR")
        assert report.summary

    @pytest.mark.asyncio
    async def test_gap_analysis_populated_from_negative_evidence(self, agent):
        """Keyword matches are not promoted to unsupported market-gap claims."""
        report = await agent.run("AI resume screener for HR")
        assert report.gap_analysis == []
        assert report.market_gap_claims == []

    @pytest.mark.asyncio
    async def test_fallback_does_not_treat_domain_or_title_as_company_identity(
        self, mock_provider
    ):
        """A shared domain and search-result titles alone do not establish a competitor."""
        mock_provider.search = AsyncMock(return_value=[
            _make_result(url="https://workday.com/page1", domain="workday.com", title="Workday A"),
            _make_result(url="https://workday.com/page2", domain="workday.com", title="Workday B"),
        ])
        agent = CompetitorDiscoveryAgent(search_provider=mock_provider)
        report = await agent.run("test idea")
        assert report.competitors == []
        assert report.evidence_status == "degraded"


# ---------------------------------------------------------------------------
# CompetitorDiscoveryAgent — error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:
    @pytest.mark.asyncio
    async def test_partial_search_failure_captured_in_errors(self, mock_provider):
        """Partial search failures should be captured in report.errors."""
        call_count = 0

        async def side_effect(query, category, round_number):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("Simulated search failure")
            return []

        mock_provider.search = side_effect
        agent = CompetitorDiscoveryAgent(search_provider=mock_provider)
        report = await agent.run("test idea")
        assert len(report.errors) == 1
        assert report.search_status == CompetitorSearchStatus.PARTIAL
        assert "Simulated search failure" not in report.errors[0]

    @pytest.mark.asyncio
    async def test_all_searches_fail_returns_empty_report(self, mock_provider):
        """All searches failing should return an empty but valid report."""
        mock_provider.search = AsyncMock(side_effect=RuntimeError("network error"))
        agent = CompetitorDiscoveryAgent(search_provider=mock_provider)
        report = await agent.run("test idea")
        assert isinstance(report, CompetitorReport)
        assert report.competitors == []
        assert len(report.errors) > 0
        assert report.search_status == CompetitorSearchStatus.FAILED
        assert report.evidence_status == "insufficient"
        assert "searches failed" in report.summary
        assert all("network error" not in err for err in report.errors)

    @pytest.mark.asyncio
    async def test_empty_results_handled_gracefully(self, mock_provider):
        """Empty search results should return an empty but valid report."""
        mock_provider.search = AsyncMock(return_value=[])
        agent = CompetitorDiscoveryAgent(search_provider=mock_provider)
        report = await agent.run("test idea")
        assert isinstance(report, CompetitorReport)
        assert report.competitors == []
        assert report.search_status == CompetitorSearchStatus.SUCCEEDED
        assert report.evidence_status == "insufficient"
        assert "Insufficient retrieved evidence" in report.summary
        assert "no usable competitor evidence was found" in report.summary
        assert "does not establish that competitors are absent" in report.summary

    @pytest.mark.asyncio
    async def test_all_searches_fail_returns_search_failed_status(self, mock_provider):
        """All searches failing must return search_failed status, not a market finding."""
        mock_provider.search = AsyncMock(side_effect=RuntimeError("network error"))
        agent = CompetitorDiscoveryAgent(search_provider=mock_provider)
        report = await agent.run("test idea")
        assert isinstance(report, CompetitorReport)
        assert report.search_status.value == "failed"
        assert report.competitors == []
        summary_lower = report.summary.lower()
        assert (
            "no conclusion" in summary_lower
            or "no usable" in summary_lower
            or "failed" in summary_lower
        )
