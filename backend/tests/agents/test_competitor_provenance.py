"""Focused provenance and insufficient-evidence regressions for Agent 3."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from app.agents.competitor_analysis.agent import CompetitorDiscoveryAgent
from app.agents.competitor_analysis.schemas import CompetitorSearchStatus
from app.providers.llm.competitor_analysis import (
    CompetitorAnalysisOutput,
    CompetitorProfileOutput,
)
from app.providers.search.base import SearchResult


def _result(url: str = "https://evidence.example/report?id=5") -> SearchResult:
    return SearchResult(
        url=url,
        domain="evidence.example",
        title="Retrieved evidence",
        query="competitor research query",
        category="direct_competitors",  # type: ignore[arg-type]
        text="A retrieved page describing a product and its features.",
        retrieved_at=datetime.now(UTC),
        simulated=False,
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
        url="https://clinicflow.example/",
        source_urls=["HTTPS://EVIDENCE.EXAMPLE/report?id=5#section"],
    )
    report = _run(CompetitorDiscoveryAgent(_Search([retrieved]), _LLM([candidate])))

    assert report.competitors[0].source_urls == [retrieved.url]
    assert report.competitors[0].url == "https://clinicflow.example/"
    assert report.search_status == CompetitorSearchStatus.SUCCEEDED


def test_generated_source_url_not_retrieved_is_not_promoted_to_evidence():
    candidate = CompetitorProfileOutput(
        name="ClinicFlow",
        url="https://clinicflow.example/",
        source_urls=["https://invented.example/claims"],
    )
    report = _run(
        CompetitorDiscoveryAgent(_Search([_result()]), _LLM([candidate]))
    )

    assert report.competitors[0].url == "https://clinicflow.example/"
    assert report.competitors[0].source_urls == []
    assert "unverified leads" in report.summary


def test_distinct_source_query_is_not_collapsed_by_url_normalization():
    candidate = CompetitorProfileOutput(
        name="ClinicFlow",
        url="https://clinicflow.example/",
        source_urls=["https://evidence.example/report?id=6"],
    )
    retrieved = _result("https://evidence.example/report?id=5")
    report = _run(CompetitorDiscoveryAgent(_Search([retrieved]), _LLM([candidate])))

    assert report.competitors[0].source_urls == []
    assert "unverified leads" in report.summary


def test_competitor_website_is_separate_from_supporting_evidence_urls():
    retrieved = _result("https://journal.example/review/clinicflow")
    candidate = CompetitorProfileOutput(
        name="ClinicFlow",
        url="https://clinicflow.example/product",
        source_urls=[retrieved.url],
    )
    report = _run(
        CompetitorDiscoveryAgent(_Search([retrieved]), _LLM([candidate]))
    )

    profile = report.competitors[0]
    assert profile.url == "https://clinicflow.example/product"
    assert profile.source_urls == ["https://journal.example/review/clinicflow"]
    assert profile.url not in profile.source_urls


def test_missing_or_malformed_generated_urls_are_not_exposed_as_links_or_sources():
    candidate = CompetitorProfileOutput(
        name="Unverified candidate",
        url="javascript:alert(1)",
        source_urls=["http://[malformed"],
    )
    report = _run(
        CompetitorDiscoveryAgent(_Search([_result()]), _LLM([candidate]))
    )

    assert report.competitors[0].url == ""
    assert report.competitors[0].source_urls == []
    assert "unverified leads" in report.summary


def test_successful_empty_search_is_insufficient_evidence_not_market_conclusion():
    report = _run(CompetitorDiscoveryAgent(_Search()))

    assert report.search_status == CompetitorSearchStatus.SUCCEEDED
    assert report.search_queries_used
    assert report.competitors == []
    assert "does not establish that competitors are absent" in report.summary
    assert "emerging market" not in report.summary
    assert "niche" not in report.summary


def test_failed_search_is_distinguished_and_provider_details_are_sanitized():
    report = _run(CompetitorDiscoveryAgent(_Search(fail=True)))

    assert report.search_status == CompetitorSearchStatus.FAILED
    assert report.search_queries_used == []
    assert "searches failed" in report.summary
    assert "No conclusion" in report.summary
    assert all("private provider detail" not in error for error in report.errors)
