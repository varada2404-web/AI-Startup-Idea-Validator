"""
Competitor Discovery and Comparison Agent (Milestone 2)
---------------------------------------------------------
Part of: AI-Based Startup Idea Validator with Market Analysis Assistance

Discovers existing players in the market for a startup idea, compares their
offerings, and identifies gaps.

In LIVE mode: Tavily retrieves real web snippets; Gemini reasons over them to
produce structured competitor profiles, gap analysis, and a summary.

In DEMO mode: MockSearchProvider returns placeholder results and rule-based
helpers extract a minimal structure (no network calls, no LLM calls).
"""

from __future__ import annotations

import ipaddress
from datetime import datetime
from typing import TYPE_CHECKING
from urllib.parse import urlsplit, urlunsplit

from app.agents.competitor_analysis.schemas import (
    CompetitorProfile,
    CompetitorReport,
    CompetitorSearchStatus,
)
from app.providers.search.base import SearchProvider

if TYPE_CHECKING:
    from app.agents.orchestrator.schemas import Agent3Context
    from app.providers.llm.competitor_analysis import GeminiCompetitorAnalysisProvider

# ---------------------------------------------------------------------------
# Query templates
# ---------------------------------------------------------------------------

COMPETITOR_QUERY_TEMPLATES: list[tuple[str, str]] = [
    ("{idea} direct competitors and alternatives", "direct_competitors"),
    ("{idea} existing products and startups {year}", "direct_competitors"),
    ("{idea} market players comparison pricing", "pricing"),
    ("{idea} similar tools weaknesses and complaints", "negative_evidence"),
    ("{idea} gaps and unmet needs in market", "alternatives"),
]


def _build_queries(idea: str) -> list[tuple[str, str]]:
    """Return (query_string, category) pairs with the current year injected."""
    year = str(datetime.now().year)
    return [
        (template.format(idea=idea, year=year), category)
        for template, category in COMPETITOR_QUERY_TEMPLATES
    ]


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class CompetitorDiscoveryAgent:
    """
    Discovers competitors and compares their offerings for a given startup idea.

    In live mode an LLM provider is required so that Gemini can reason over
    the raw Tavily search snippets to produce structured output.  In demo mode
    the llm_provider argument is ignored and rule-based helpers are used.

    Usage (live):
        agent = CompetitorDiscoveryAgent(search_provider=tavily, llm_provider=gemini_competitor)
        report = await agent.run("AI resume screener for HR teams")

    Usage (demo):
        agent = CompetitorDiscoveryAgent(search_provider=mock_provider)
        report = await agent.run("AI resume screener for HR teams")
    """

    def __init__(
        self,
        search_provider: SearchProvider,
        llm_provider: GeminiCompetitorAnalysisProvider | None = None,
    ) -> None:
        self._search = search_provider
        self._llm = llm_provider

    async def run(
        self, idea: str, *, context: Agent3Context | None = None
    ) -> CompetitorReport:
        """
        Run competitor discovery for the given startup idea.

        Args:
            idea: Plain-text startup idea description.

        Returns:
            CompetitorReport with competitors, gap analysis, and summary.
        """
        queries = _build_queries(idea)
        all_results = []
        errors: list[str] = []
        search_errors = 0
        queries_used: list[str] = []

        for query_str, category in queries:
            try:
                results = await self._search.search(
                    query=query_str,
                    category=category,  # type: ignore[arg-type]
                    round_number=1,
                )
                all_results.extend(results)
                queries_used.append(query_str)
            except Exception:  # noqa: BLE001
                search_errors += 1
                errors.append("A competitor search query failed; available results are retained.")

        search_status = (
            CompetitorSearchStatus.FAILED
            if not queries_used
            else CompetitorSearchStatus.PARTIAL
            if search_errors
            else CompetitorSearchStatus.SUCCEEDED
        )

        # In live mode, hand all snippets to Gemini for analysis.
        if self._llm is not None and all_results:
            try:
                return await self._run_llm_analysis(
                    idea,
                    all_results,
                    queries_used,
                    errors,
                    search_status=search_status,
                    context=context,
                )
            except Exception:  # noqa: BLE001
                # If the LLM call fails, record the error and fall through to
                # rule-based extraction so the endpoint still returns something.
                errors.append(
                    "Competitor synthesis was unavailable; rule-based extraction was used."
                )

        # Demo mode (or LLM fallback): rule-based extraction.
        return self._run_rule_based(
            idea, all_results, queries_used, errors, search_status=search_status
        )

    # ------------------------------------------------------------------
    # LLM-based path (live mode)
    # ------------------------------------------------------------------

    async def _run_llm_analysis(
        self,
        idea: str,
        all_results: list,
        queries_used: list[str],
        errors: list[str],
        *,
        search_status: CompetitorSearchStatus,
        context: Agent3Context | None = None,
    ) -> CompetitorReport:
        """Pass search snippets to Gemini and map its output to CompetitorReport."""
        snippets = [
            {
                "query": r.query,
                "title": r.title or "",
                "url": r.url,
                "text": r.text or "",
            }
            for r in all_results
        ]

        if context is None:
            analysis = await self._llm.analyse(idea, snippets)  # type: ignore[union-attr]
        else:
            analysis = await self._llm.analyse(  # type: ignore[union-attr]
                idea, snippets, context=context
            )

        retrieved_urls: dict[str, str] = {}
        for result in all_results:
            normalized = _normalize_evidence_url(result.url)
            if normalized is not None:
                retrieved_urls.setdefault(normalized, result.url)

        competitors = []
        for candidate in analysis.competitors:
            supporting_urls: list[str] = []
            seen_support: set[str] = set()
            for generated_url in candidate.source_urls:
                normalized = _normalize_evidence_url(generated_url)
                retrieved_url = retrieved_urls.get(normalized) if normalized else None
                if retrieved_url is not None and retrieved_url not in seen_support:
                    supporting_urls.append(retrieved_url)
                    seen_support.add(retrieved_url)

            website = _safe_http_url(candidate.url) or ""
            competitors.append(
                CompetitorProfile(
                    name=candidate.name,
                    url=website,
                    domain=_extract_domain(website),
                    description=candidate.description,
                    source_urls=supporting_urls,
                    offerings=candidate.offerings,
                    strengths=candidate.strengths,
                    weaknesses=candidate.weaknesses,
                )
            )

        summary = _build_summary(idea, competitors, analysis.gap_analysis, search_status)
        if competitors and not any(item.source_urls for item in competitors):
            summary = (
                "Candidate competitor profiles were returned, but none had a supporting URL "
                "that matched retrieved evidence. Treat these profiles as unverified leads, "
                "not findings."
            )
        elif search_status == CompetitorSearchStatus.PARTIAL and competitors:
            summary = "Search coverage was partial. " + summary

        return CompetitorReport(
            idea=idea,
            competitors=competitors,
            gap_analysis=analysis.gap_analysis,
            summary=summary,
            search_queries_used=queries_used,
            errors=errors,
            search_status=search_status,
        )

    # ------------------------------------------------------------------
    # Rule-based path (demo mode / LLM fallback)
    # ------------------------------------------------------------------

    def _run_rule_based(
        self,
        idea: str,
        all_results: list,
        queries_used: list[str],
        errors: list[str],
        *,
        search_status: CompetitorSearchStatus,
    ) -> CompetitorReport:
        competitor_results = [r for r in all_results if r.category == "direct_competitors"]
        negative_results = [r for r in all_results if r.category == "negative_evidence"]

        competitors = _build_competitor_profiles(competitor_results)
        gap_analysis = _extract_gaps(negative_results)
        summary = _build_summary(idea, competitors, gap_analysis, search_status)

        return CompetitorReport(
            idea=idea,
            competitors=competitors,
            gap_analysis=gap_analysis,
            summary=summary,
            search_queries_used=queries_used,
            errors=errors,
            search_status=search_status,
        )


# ---------------------------------------------------------------------------
# Rule-based helpers (demo mode only)
# ---------------------------------------------------------------------------


def _extract_domain(url: str) -> str:
    try:
        hostname = urlsplit(url).hostname or ""
        return hostname.encode("idna").decode("ascii").lower().removeprefix("www.")
    except Exception:  # noqa: BLE001
        return ""


def _normalize_evidence_url(raw_url: str) -> str | None:
    """Normalize URL spelling conservatively for retrieved-source matching.

    Scheme, host casing, IDNA spelling, default ports, and fragments are normalized.
    Paths (including case/trailing slash) and query strings remain intact so distinct
    resources are not accidentally collapsed.
    """
    safe_url = _safe_http_url(raw_url)
    if safe_url is None:
        return None
    try:
        parts = urlsplit(safe_url)
        hostname = parts.hostname or ""
        try:
            address = ipaddress.ip_address(hostname)
        except ValueError:
            host = hostname.encode("idna").decode("ascii").lower()
        else:
            host = address.compressed.lower()
            if address.version == 6:
                host = f"[{host}]"
        port = parts.port
        if port is not None and not (
            (parts.scheme == "http" and port == 80)
            or (parts.scheme == "https" and port == 443)
        ):
            host = f"{host}:{port}"
        return urlunsplit((parts.scheme.lower(), host, parts.path or "/", parts.query, ""))
    except (UnicodeError, ValueError):
        return None


def _safe_http_url(raw_url: str) -> str | None:
    """Return a syntactically safe HTTP(S) URL without embedded credentials."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        return None
    try:
        parts = urlsplit(raw_url.strip())
        if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
            return None
        if parts.username is not None or parts.password is not None:
            return None
        _ = parts.port  # Validate malformed/out-of-range ports.
        return raw_url.strip()
    except ValueError:
        return None


def _build_competitor_profiles(results: list) -> list[CompetitorProfile]:
    domain_map: dict[str, CompetitorProfile] = {}
    for result in results:
        domain = _extract_domain(result.url)
        if not domain:
            continue
        if domain not in domain_map:
            domain_map[domain] = CompetitorProfile(
                name=result.title or domain,
                url=result.url,
                domain=domain,
                description=result.text or "",
                source_urls=[result.url],
                offerings=_extract_offerings(result.text or ""),
                strengths=_extract_strengths(result.text or ""),
                weaknesses=[],
            )
        else:
            profile = domain_map[domain]
            if result.url not in profile.source_urls:
                profile.source_urls.append(result.url)
            new_offerings = _extract_offerings(result.text or "")
            existing = set(profile.offerings)
            profile.offerings.extend(o for o in new_offerings if o not in existing)
    return list(domain_map.values())


def _extract_offerings(text: str) -> list[str]:
    if not text:
        return []
    sentences = [s.strip() for s in text.split(".") if len(s.strip()) > 20]
    return sentences[:3]


def _extract_strengths(text: str) -> list[str]:
    if not text:
        return []
    keywords = ["offers", "provides", "features", "supports", "integrates", "includes"]
    sentences = [s.strip() for s in text.split(".") if s.strip()]
    return [s for s in sentences if any(kw in s.lower() for kw in keywords)][:2]


def _extract_gaps(negative_results: list) -> list[str]:
    gaps: list[str] = []
    keywords = [
        "expensive", "difficult", "no integration", "missing", "lack",
        "fail", "complaint", "limitation", "not support", "doesn't", "poor",
    ]
    for result in negative_results:
        text = result.text or ""
        for sentence in [s.strip() for s in text.split(".") if s.strip()]:
            if any(kw in sentence.lower() for kw in keywords):
                gaps.append(sentence)
    return gaps[:5]


def _build_summary(
    idea: str,
    competitors: list[CompetitorProfile],
    gap_analysis: list[str],
    search_status: CompetitorSearchStatus = CompetitorSearchStatus.UNKNOWN,
) -> str:
    if not competitors:
        del idea
        if search_status == CompetitorSearchStatus.FAILED:
            return (
                "Competitor searches failed before usable results could be collected. "
                "No conclusion about the competitive landscape can be drawn."
            )
        if search_status == CompetitorSearchStatus.PARTIAL:
            return (
                "Some competitor searches failed and no usable competitor profiles were "
                "supported by available results. The competitive landscape remains unassessed."
            )
        if search_status == CompetitorSearchStatus.SUCCEEDED:
            return (
                "Searches completed, but no usable competitor evidence was found. This does "
                "not establish that competitors are absent; treat the competitive landscape "
                "as unassessed."
            )
        return "There is not enough search outcome information to assess the competitive landscape."
    names = ", ".join(c.name for c in competitors[:5])
    gap_text = (
        f" Key gaps identified: {gap_analysis[0]}."
        if gap_analysis
        else " No clear gaps identified from available data."
    )
    return f"Found {len(competitors)} competitor(s) for '{idea}': {names}.{gap_text}"
