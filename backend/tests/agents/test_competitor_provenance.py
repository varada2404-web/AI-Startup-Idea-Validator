"""Focused provenance and insufficient-evidence regressions for Agent 3."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from app.agents.competitor_analysis.agent import CompetitorDiscoveryAgent, _prepare_sources
from app.agents.competitor_analysis.schemas import CompetitorSearchStatus, SourceExcerpt
from app.providers.llm.competitor_analysis import (
    CompetitorAnalysisOutput,
    CompetitorClaimOutput,
    CompetitorProfileOutput,
)
from app.providers.search.base import SearchResult


def _result(
    url: str = "https://evidence.example/report?id=5",
    *,
    title: str = "Retrieved evidence",
    text: str = "ClinicFlow provides scheduling software for independent clinics.",
) -> SearchResult:
    return SearchResult(
        url=url,
        domain="evidence.example",
        title=title,
        query="competitor research query",
        category="direct_competitors",  # type: ignore[arg-type]
        text=text,
        retrieved_at=datetime.now(UTC),
        simulated=False,
    )


def _source_id(result: SearchResult) -> str:
    return _prepare_sources([result])[0].source_id


def _offering_claim(result: SearchResult) -> CompetitorClaimOutput:
    sid = _source_id(result)
    return CompetitorClaimOutput(
        field="offering",
        text=result.text,
        claim_type="source_attributed",
        source_ids=[sid],
        source_excerpts=[
            SourceExcerpt(
                source_id=sid,
                excerpt=result.text,
                source_url=result.url,
                source_title=result.title,
            )
        ],
    )


class _Search:
    def __init__(self, results: list[SearchResult] | None = None, fail: bool = False):
        self.results = results or []
        self.fail = fail

    async def search(self, *, query: str, category: str, round_number: int):
        del query, category, round_number
        if self.fail:
            raise RuntimeError("token=private provider detail")
        return self.results


class _LLM:
    def __init__(self, candidates: list[CompetitorProfileOutput]):
        self.output = CompetitorAnalysisOutput(
            competitors=candidates,
            gap_analysis=[],
            summary="Model supplied summary is replaced by evidence-aware summary.",
        )

    async def analyse(self, idea, snippets, *, context=None):
        del idea, snippets, context
        return self.output


def _run(agent: CompetitorDiscoveryAgent):
    return asyncio.run(agent.run("Scheduling software for independent clinics"))


def test_generated_source_url_matching_retrieved_evidence_is_preserved_as_retrieved_url():
    retrieved = _result()
    candidate = CompetitorProfileOutput(
        name="ClinicFlow",
        url="HTTPS://EVIDENCE.EXAMPLE/report?id=5#section",
        competitor_type="direct",
        classification_basis=(
            "Analytical inference: ClinicFlow directly provides clinic scheduling software."
        ),
        claims=[_offering_claim(retrieved)],
    )
    report = _run(CompetitorDiscoveryAgent(_Search([retrieved]), _LLM([candidate])))

    assert len(report.competitors) == 1
    assert report.competitors[0].source_urls == [retrieved.url]
    assert report.competitors[0].url == retrieved.url
    assert report.search_status == CompetitorSearchStatus.SUCCEEDED


def test_generated_source_url_not_retrieved_is_not_promoted_to_evidence():
    retrieved = _result()
    candidate = CompetitorProfileOutput(
        name="ClinicFlow",
        url="https://invented.example/claims",
        competitor_type="direct",
        classification_basis=(
            "Analytical inference: ClinicFlow directly provides clinic scheduling software."
        ),
        claims=[_offering_claim(retrieved)],
    )
    report = _run(CompetitorDiscoveryAgent(_Search([retrieved]), _LLM([candidate])))

    assert report.competitors == []
    assert report.evidence_status == "insufficient"
    assert report.search_status == CompetitorSearchStatus.SUCCEEDED


def test_distinct_source_query_is_not_collapsed_by_url_normalization():
    retrieved = _result("https://evidence.example/report?id=5")
    candidate = CompetitorProfileOutput(
        name="ClinicFlow",
        url="https://evidence.example/report?id=6",
        competitor_type="direct",
        classification_basis=(
            "Analytical inference: ClinicFlow directly provides clinic scheduling software."
        ),
        claims=[_offering_claim(retrieved)],
    )
    report = _run(CompetitorDiscoveryAgent(_Search([retrieved]), _LLM([candidate])))

    assert report.competitors == []
    assert report.evidence_status == "insufficient"


def test_competitor_website_is_separate_from_supporting_evidence_urls():
    retrieved_product = _result(
        "https://journal.example/review/clinicflow",
        title="ClinicFlow review",
        text="ClinicFlow provides scheduling software for independent clinics.",
    )
    retrieved_official = _result(
        "https://clinicflow.example/product",
        title="ClinicFlow official website",
        text="ClinicFlow's official website is https://clinicflow.example/product",
    )
    official_sid = _source_id(retrieved_official)
    official_claim = CompetitorClaimOutput(
        field="official_website",
        text=retrieved_official.text,
        claim_type="source_attributed",
        source_ids=[official_sid],
        source_excerpts=[
            SourceExcerpt(
                source_id=official_sid,
                excerpt=retrieved_official.text,
                source_url=retrieved_official.url,
                source_title=retrieved_official.title,
            )
        ],
    )
    candidate = CompetitorProfileOutput(
        name="ClinicFlow",
        url=retrieved_product.url,
        official_url="https://clinicflow.example/product",
        competitor_type="direct",
        classification_basis=(
            "Analytical inference: ClinicFlow directly provides clinic scheduling software."
        ),
        claims=[_offering_claim(retrieved_product), official_claim],
    )
    report = _run(
        CompetitorDiscoveryAgent(
            _Search([retrieved_product, retrieved_official]),
            _LLM([candidate]),
        )
    )

    assert len(report.competitors) == 1
    profile = report.competitors[0]
    assert profile.url == retrieved_product.url
    assert profile.official_url == "https://clinicflow.example/product"
    assert retrieved_product.url in profile.source_urls


def test_missing_or_malformed_generated_urls_are_not_exposed_as_links_or_sources():
    retrieved = _result()
    candidate = CompetitorProfileOutput(
        name="Unverified candidate",
        url="javascript:alert(1)",
        official_url="http://[malformed",
        claims=[_offering_claim(retrieved)],
    )
    report = _run(CompetitorDiscoveryAgent(_Search([retrieved]), _LLM([candidate])))

    assert report.competitors == []
    assert report.evidence_status == "insufficient"


def test_successful_empty_search_is_insufficient_evidence_not_market_conclusion():
    report = _run(CompetitorDiscoveryAgent(_Search()))

    assert report.search_status == CompetitorSearchStatus.SUCCEEDED
    assert report.evidence_status == "insufficient"
    assert report.search_queries_used
    assert report.competitors == []
    assert "does not establish that competitors are absent" in report.summary
    assert "emerging market" not in report.summary
    assert "niche" not in report.summary


def test_failed_search_is_distinguished_and_provider_details_are_sanitized():
    report = _run(CompetitorDiscoveryAgent(_Search(fail=True)))

    assert report.search_status == CompetitorSearchStatus.FAILED
    assert report.evidence_status == "insufficient"
    assert report.search_queries_used == []
    assert "searches failed" in report.summary
    assert "No conclusion" in report.summary
    assert all("private provider detail" not in error for error in report.errors)
