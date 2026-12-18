"""
Competitor Discovery and Comparison Agent (Milestone 2)
---------------------------------------------------------
Part of: AI-Based Startup Idea Validator with Market Analysis Assistance

Discovers existing players in the market for a startup idea, compares their
offerings, and identifies gaps.

In LIVE mode: Tavily retrieves real web snippets; Gemini reasons over them to
produce structured competitor profiles, gap analysis, and a summary.

Without an analysis provider, retrieved snippets are returned as evidence
with a degraded/insufficient status; heuristics are not promoted to facts.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from typing import TYPE_CHECKING
from urllib.parse import urlsplit, urlunsplit

import httpx

from app.agents.competitor_analysis.schemas import (
    CompetitorProfile,
    CompetitorReport,
    CompetitorSearchStatus,
    EvidenceClaim,
    EvidenceSource,
    SourceExcerpt,
    SourceOccurrence,
    _canonical_identity_excerpt,
    _classification_basis_is_valid,
    _evidence_domain,
    _has_affirmative_identity_evidence,
    _has_affirmative_offering_evidence,
    _is_explicit_official_ownership,
    _looks_like_third_party_metadata,
    _normalize_http_url,
    _official_url_has_conflict,
)
from app.providers.llm.errors import ProviderFailure
from app.providers.search.base import SearchProvider, SearchResult
from app.providers.tavily import TavilyProviderError

if TYPE_CHECKING:
    from app.agents.orchestrator.schemas import Agent3Context
    from app.providers.llm.competitor_analysis import GeminiCompetitorAnalysisProvider

# ---------------------------------------------------------------------------
# Query templates
# ---------------------------------------------------------------------------

COMPETITOR_QUERY_TEMPLATES: list[tuple[str, str]] = [
    ("{idea} competitors and alternatives{geography_phrase}", "direct_competitors"),
    ("{idea} companies{customer_serving_phrase}{geography_phrase}", "direct_competitors"),
    ("{idea} products services and platforms{geography_phrase}", "direct_competitors"),
    ("{idea} alternatives and substitute solutions{customer_alternative_phrase}", "alternatives"),
    ("global {idea} competitors{customer_serving_phrase} {year}", "direct_competitors"),
    ("{idea} pricing reviews weaknesses and unmet needs", "negative_evidence"),
]


MAX_COMPETITOR_SEARCH_QUERIES = len(COMPETITOR_QUERY_TEMPLATES)
MIN_CONCURRENT_SEARCHES = 1
MAX_CONCURRENT_SEARCHES = 4
DEFAULT_MAX_CONCURRENT_SEARCHES = 1

# Expected provider/query failures isolated per query so sibling queries still run.
# asyncio.CancelledError and unexpected programming errors (TypeError, KeyError,
# AttributeError, etc.) are intentionally excluded and propagate out of TaskGroup,
# cancelling and joining all sibling tasks cleanly.
_EXPECTED_QUERY_EXCEPTIONS: tuple[type[Exception], ...] = (
    ProviderFailure,
    TavilyProviderError,
    httpx.HTTPError,
    TimeoutError,
    ConnectionError,
    OSError,
    RuntimeError,
)


@dataclass(frozen=True)
class _SearchQueryOutcome:
    """Immutable per-query search outcome used for deterministic ordered reduction."""

    index: int
    query: str
    category: str
    results: tuple[SearchResult, ...] = ()
    error: str | None = None


def _validate_max_concurrent_searches(value: object) -> int:
    """Validate bounded per-run search concurrency in [1, 4], rejecting bools/non-ints."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"max_concurrent_searches must be an integer between "
            f"{MIN_CONCURRENT_SEARCHES} and {MAX_CONCURRENT_SEARCHES}."
        )
    if not (MIN_CONCURRENT_SEARCHES <= value <= MAX_CONCURRENT_SEARCHES):
        raise ValueError(
            f"max_concurrent_searches must be between "
            f"{MIN_CONCURRENT_SEARCHES} and {MAX_CONCURRENT_SEARCHES}."
        )
    return value


def _reduce_search_outcomes(
    outcomes: list[_SearchQueryOutcome],
) -> tuple[list[SearchResult], list[str], list[str]]:
    """Deterministically reduce indexed search outcomes strictly in original query order."""
    ordered = sorted(outcomes, key=lambda outcome: outcome.index)
    all_results: list[SearchResult] = []
    queries_used: list[str] = []
    errors: list[str] = []
    for outcome in ordered:
        if outcome.error is not None:
            errors.append(outcome.error)
        else:
            all_results.extend(outcome.results)
            queries_used.append(outcome.query)
    return all_results, queries_used, errors


def _build_queries(
    idea: str,
    target_geography: str | None = None,
    target_customer: str | None = None,
) -> list[tuple[str, str]]:
    """Build a bounded, differentiated search plan from supplied market context."""
    year = str(datetime.now().year)
    geography = target_geography.strip() if target_geography and target_geography.strip() else None
    customer = target_customer.strip() if target_customer and target_customer.strip() else None
    values = {
        "idea": idea.strip(),
        "year": year,
        "geography_phrase": f" in {geography}" if geography else "",
        "customer_serving_phrase": f" serving {customer}" if customer else "",
        "customer_alternative_phrase": f" for {customer}" if customer else "",
    }

    queries: list[tuple[str, str]] = []
    seen: set[str] = set()
    for template, category in COMPETITOR_QUERY_TEMPLATES:
        query = re.sub(r"\s+", " ", template.format(**values)).strip()
        normalized = re.sub(r"[^\w]+", " ", query).casefold().strip()
        if normalized and normalized not in seen:
            queries.append((query, category))
            seen.add(normalized)
        if len(queries) >= MAX_COMPETITOR_SEARCH_QUERIES:
            break
    return queries


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class CompetitorDiscoveryAgent:
    """
    Discovers competitors and compares their offerings for a given startup idea.

    In live mode an LLM provider is required so that Gemini can reason over
    the raw Tavily search snippets to produce structured output. Without an
    LLM provider, the report retains sources without asserting competitor facts.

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
        *,
        max_concurrent_searches: int = DEFAULT_MAX_CONCURRENT_SEARCHES,
    ) -> None:
        self._search = search_provider
        self._llm = llm_provider
        self._max_concurrent_searches = _validate_max_concurrent_searches(
            max_concurrent_searches
        )

    @property
    def max_concurrent_searches(self) -> int:
        """Configured per-run concurrency limit for planned search queries (1..4)."""
        return self._max_concurrent_searches

    async def _execute_single_query(
        self, index: int, query_str: str, category: str
    ) -> _SearchQueryOutcome:
        try:
            results = await self._search.search(
                query=query_str,
                category=category,  # type: ignore[arg-type]
                round_number=1,
            )
            return _SearchQueryOutcome(
                index=index,
                query=query_str,
                category=category,
                results=tuple(results),
            )
        except _EXPECTED_QUERY_EXCEPTIONS:
            return _SearchQueryOutcome(
                index=index,
                query=query_str,
                category=category,
                error=f"Query failed '{query_str}': search provider request failed.",
            )

    async def _execute_searches(
        self, queries: list[tuple[str, str]]
    ) -> list[_SearchQueryOutcome]:
        """Run planned searches with per-run bounded concurrency and structured cleanup.

        Uses a fresh per-run asyncio.Semaphore (never shared across event loops)
        and asyncio.TaskGroup so external cancellation, timeouts, or unexpected
        programming errors cancel and join all sibling tasks before exiting.
        """
        if not queries:
            return []

        if self._max_concurrent_searches == 1:
            return [
                await self._execute_single_query(index, query_str, category)
                for index, (query_str, category) in enumerate(queries)
            ]

        semaphore = asyncio.Semaphore(self._max_concurrent_searches)

        async def _bounded_query(
            index: int, query_str: str, category: str
        ) -> _SearchQueryOutcome:
            async with semaphore:
                return await self._execute_single_query(index, query_str, category)

        tasks: list[asyncio.Task[_SearchQueryOutcome]] = []
        async with asyncio.TaskGroup() as tg:
            for index, (query_str, category) in enumerate(queries):
                tasks.append(tg.create_task(_bounded_query(index, query_str, category)))

        outcomes = [task.result() for task in tasks]
        outcomes.sort(key=lambda outcome: outcome.index)
        return outcomes

    async def run(
        self,
        idea: str,
        *,
        context: Agent3Context | None = None,
        target_geography: str | None = None,
        target_customer: str | None = None,
    ) -> CompetitorReport:
        """
        Run competitor discovery for the given startup idea.

        Args:
            idea: Plain-text startup idea description.

        Returns:
            CompetitorReport with competitors, gap analysis, and summary.
        """
        if context is not None:
            target_geography = target_geography or context.target_geography
            target_customer = target_customer or context.target_customer
        queries = _build_queries(idea, target_geography, target_customer)
        outcomes = await self._execute_searches(queries)
        all_results, queries_used, errors = _reduce_search_outcomes(outcomes)

        search_status = (
            CompetitorSearchStatus.FAILED
            if not queries_used
            else CompetitorSearchStatus.PARTIAL
            if errors
            else CompetitorSearchStatus.SUCCEEDED
        )

        evidence_sources = _prepare_sources(all_results)

        # In live mode, hand identified snippets to Gemini for analysis.
        if self._llm is not None and all_results:
            try:
                return await self._run_llm_analysis(
                    idea,
                    evidence_sources,
                    queries_used,
                    errors,
                    search_status=search_status,
                    context=context,
                )
            except Exception:  # noqa: BLE001
                # If the LLM call fails, record a sanitized error and return degraded evidence.
                errors.append("LLM analysis failed; returned only degraded evidence.")

        # Demo mode (or LLM fallback): retain sources without heuristic claims.
        return self._run_evidence_safe_fallback(
            idea,
            evidence_sources,
            queries_used,
            errors,
            search_status=search_status,
        )

    # ------------------------------------------------------------------
    # LLM-based path (live mode)
    # ------------------------------------------------------------------

    async def _run_llm_analysis(
        self,
        idea: str,
        evidence_sources: list[EvidenceSource],
        queries_used: list[str],
        errors: list[str],
        *,
        search_status: CompetitorSearchStatus = CompetitorSearchStatus.UNKNOWN,
        context: Agent3Context | None = None,
    ) -> CompetitorReport:
        """Pass search snippets to Gemini and map its output to CompetitorReport."""
        snippets = [source.model_dump() for source in evidence_sources]

        if context is None:
            analysis = await self._llm.analyse(idea, snippets)  # type: ignore[union-attr]
        else:
            analysis = await self._llm.analyse(  # type: ignore[union-attr]
                idea, snippets, context=context
            )

        source_index = {source.source_id: source for source in evidence_sources}
        sources_by_url: dict[str, list[EvidenceSource]] = {}
        for source in evidence_sources:
            normalized_url = _canonicalize_url(source.url)
            if normalized_url:
                sources_by_url.setdefault(normalized_url, []).append(source)

        competitors: list[CompetitorProfile] = []
        rejected_candidates = 0
        dropped_claims = 0
        has_inference = False
        for candidate in analysis.competitors:
            normalized_url = _canonicalize_url(candidate.url)
            matching_url_sources = sources_by_url.get(normalized_url or "", [])
            identity_sources = [
                source for source in evidence_sources
                if _has_affirmative_identity_evidence(source.text, candidate.name)
            ]
            if (
                not candidate.name.strip()
                or not identity_sources
                or not any(source.source_id in {item.source_id for item in identity_sources}
                           for source in matching_url_sources)
            ):
                rejected_candidates += 1
                dropped_claims += max(1, len(candidate.claims))
                continue

            verified_claims, rejected_claims = _validate_claims(
                candidate.claims,
                source_index,
                required_phrase=candidate.name,
            )
            official_url, official_claims, rejected_official_claims = _validate_official_url(
                candidate.official_url,
                verified_claims,
                candidate.name,
                source_index,
                evidence_sources,
            )
            verified_claims = [
                claim for claim in verified_claims if claim.field != "official_website"
            ] + official_claims
            dropped_claims += rejected_claims
            dropped_claims += rejected_official_claims
            has_inference |= any(claim.claim_type == "inference" for claim in verified_claims)
            classification_basis = candidate.classification_basis
            competitor_type = candidate.competitor_type
            if not _classification_basis_is_valid(competitor_type, classification_basis):
                competitor_type = "unknown"
                classification_basis = (
                    "Analytical inference: No acceptable classification basis was supplied; "
                    "the competitor relationship remains unknown."
                )
            # Classification is a model judgment even when its factual claims are attributed.
            has_inference = True
            if not any(
                claim.claim_type == "source_attributed"
                and claim.field in {"description", "offering"}
                for claim in verified_claims
            ):
                rejected_candidates += 1
                dropped_claims += 1
                continue

            identity_claims = [
                EvidenceClaim(
                    field="competitor_identity",
                    text=source.text,
                    claim_type="source_attributed",
                    source_ids=[source.source_id],
                    source_excerpts=[
                        SourceExcerpt(
                            source_id=source.source_id,
                            excerpt=source.text,
                            source_url=source.url,
                            source_title=source.title,
                        )
                    ],
                )
                for source in sorted(identity_sources, key=lambda source: source.source_id)
            ]
            claims = [*identity_claims, *verified_claims]
            representative_excerpt = _canonical_identity_excerpt(
                identity_claims, candidate.name, source_index
            )
            representative_source = source_index[representative_excerpt.source_id]
            profile_source_ids = list(dict.fromkeys(
                source_id for claim in claims for source_id in claim.source_ids
            ))
            profile_sources = [source_index[source_id] for source_id in profile_source_ids]
            verified_url = representative_source.url
            attributed_claims = [
                claim for claim in verified_claims if claim.claim_type == "source_attributed"
            ]
            evidence_source_count = len(set(profile_source_ids + [
                source_id
                for claim in attributed_claims
                for source_id in claim.source_ids
            ]))
            available_fields = {claim.field for claim in attributed_claims}
            competitors.append(
                CompetitorProfile(
                    name=candidate.name.strip(),
                    url=verified_url,
                    official_url=official_url,
                    competitor_type=competitor_type,
                    classification_basis=classification_basis,
                    domain=_evidence_domain(verified_url) or "",
                    description="; ".join(
                        _attributed_claim_text(claim)
                        for claim in attributed_claims
                        if claim.field == "description"
                    ),
                    source_urls=list(dict.fromkeys(source.url for source in profile_sources)),
                    offerings=[
                        _attributed_claim_text(claim)
                        for claim in attributed_claims
                        if claim.field == "offering"
                    ],
                    strengths=[
                        _attributed_claim_text(claim)
                        for claim in attributed_claims
                        if claim.field == "strength"
                    ],
                    weaknesses=[
                        _attributed_claim_text(claim)
                        for claim in attributed_claims
                        if claim.field == "weakness"
                    ],
                    source_ids=profile_source_ids,
                    claims=claims,
                    evidence_quality=(
                        "multiple_sources" if evidence_source_count > 1 else "single_source"
                    ),
                    unavailable_fields=[
                        field_name
                        for field_name, claim_field in (
                            ("description", "description"),
                            ("offerings", "offering"),
                            ("strengths", "strength"),
                            ("weaknesses", "weakness"),
                        )
                        if claim_field not in available_fields
                    ] + (["official_url"] if official_url is None else []),
                )
            )

        market_gap_claims, rejected_gaps = _validate_claims(
            analysis.gap_analysis,
            source_index,
            expected_field="market_gap",
            allow_inference=False,
        )
        dropped_claims += rejected_gaps
        has_inference |= any(claim.claim_type == "inference" for claim in market_gap_claims)
        sourced_gaps = [
            claim
            for claim in market_gap_claims
            if claim.claim_type == "source_attributed"
        ]
        if not competitors:
            evidence_status = "insufficient"
            summary = (
                "No competitor profiles passed source-attribution requirements; available "
                "evidence is insufficient for a meaningful profile."
            )
        elif errors or rejected_candidates or dropped_claims or has_inference:
            evidence_status = "partial"
            summary = (
                "Some claims were unsupported or are analytical inferences. Included "
                "source-attributed excerpts reproduce retrieved text; they are not "
                "independent factual verification."
            )
        else:
            evidence_status = "source_attributed"
            names = ", ".join(profile.name for profile in competitors)
            summary = (
                f"Retrieved snippets contain source-attributed excerpts for these candidates: "
                f"{names}. The excerpts are not independent factual verification."
            )

        return CompetitorReport(
            idea=idea,
            competitors=competitors,
            gap_analysis=[_attributed_claim_text(claim) for claim in sourced_gaps],
            market_gap_claims=market_gap_claims,
            summary=summary,
            search_queries_used=queries_used,
            errors=errors,
            sources=evidence_sources,
            evidence_status=evidence_status,
            search_status=search_status,
            unavailable_information=(
                (["competitor_profiles"] if not competitors else [])
                + (["market_gaps"] if not sourced_gaps else [])
            ),
            unsupported_claims_count=dropped_claims,
        )

    # ------------------------------------------------------------------
    # Evidence-safe fallback (demo mode / LLM fallback)
    # ------------------------------------------------------------------

    def _run_evidence_safe_fallback(
        self,
        idea: str,
        evidence_sources: list[EvidenceSource],
        queries_used: list[str],
        errors: list[str],
        *,
        search_status: CompetitorSearchStatus = CompetitorSearchStatus.UNKNOWN,
    ) -> CompetitorReport:
        has_evidence = bool(evidence_sources)
        evidence_status = "degraded" if has_evidence else "insufficient"
        summary = (
            "No competitor profiles are reported because source-grounded model validation "
            "was unavailable. Retrieved snippets are retained for review."
            if has_evidence
            else _empty_evidence_summary(search_status)
        )

        return CompetitorReport(
            idea=idea,
            competitors=[],
            gap_analysis=[],
            summary=summary,
            search_queries_used=queries_used,
            errors=errors,
            sources=evidence_sources,
            evidence_status=evidence_status,
            search_status=search_status,
            unavailable_information=["competitor_profiles", "market_gaps"],
        )


# ---------------------------------------------------------------------------
# Evidence validation helpers
# ---------------------------------------------------------------------------


def _prepare_sources(results: list[SearchResult]) -> list[EvidenceSource]:
    """Deduplicate source content while retaining each query/category occurrence."""
    sources: dict[str, EvidenceSource] = {}
    for result in results:
        text = result.text or result.snippet or ""
        canonical_url = _canonicalize_url(result.url) or result.url.strip()
        identity = json.dumps(
            [canonical_url, result.title or "", text],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        source_id = "src_" + sha256(identity.encode("utf-8")).hexdigest()
        occurrence = SourceOccurrence(query=result.query or "", category=str(result.category))
        if source_id not in sources:
            sources[source_id] = EvidenceSource(
                source_id=source_id,
                url=result.url,
                title=result.title or "",
                query=result.query or "",
                category=str(result.category),
                text=text,
                occurrences=[occurrence],
            )
        elif occurrence not in sources[source_id].occurrences:
            sources[source_id].occurrences.append(occurrence)
    return list(sources.values())


def _validate_official_url(
    proposed_url: str | None,
    claims: list[EvidenceClaim],
    competitor_name: str,
    source_index: dict[str, EvidenceSource],
    all_sources: list[EvidenceSource] | None = None,
) -> tuple[str | None, list[EvidenceClaim], int]:
    """Accept only an exact assertion without recognized conflicts in retrieved evidence."""
    official_claims = [
        claim
        for claim in claims
        if claim.field == "official_website" and claim.claim_type == "source_attributed"
    ]
    if proposed_url is None:
        return None, [], len(official_claims)
    normalized_proposed = _normalize_http_url(proposed_url)
    if not normalized_proposed:
        return None, [], max(1, len(official_claims))

    accepted: list[EvidenceClaim] = []
    for claim in official_claims:
        if len(claim.source_ids) != 1:
            continue
        for citation in claim.source_excerpts:
            source = source_index.get(citation.source_id)
            if source is None or not source.title.strip():
                continue
            if _normalize_http_url(source.url) != normalized_proposed:
                continue
            if _looks_like_third_party_metadata(source.url, source.title):
                continue
            if not _is_explicit_official_ownership(
                competitor_name, proposed_url, citation.excerpt
            ):
                continue
            accepted.append(claim)
            break
    evidence_texts = [source.text for source in (all_sources or list(source_index.values()))]
    if not accepted or _official_url_has_conflict(competitor_name, proposed_url, evidence_texts):
        return None, [], max(1, len(official_claims))
    # The proposed URL is accepted only because it occurs verbatim in a cited excerpt.
    return proposed_url, accepted, len(official_claims) - len(accepted)


def _canonicalize_url(value: str) -> str | None:
    """Normalize URL host casing, default ports, and one trailing path slash."""
    try:
        parsed = urlsplit(value.strip())
        scheme = parsed.scheme.casefold()
        hostname = parsed.hostname
        if (
            scheme not in {"http", "https"}
            or not hostname
            or parsed.username is not None
            or parsed.password is not None
        ):
            return None
        port = parsed.port
        hostname = hostname.casefold().rstrip(".")
        host = f"[{hostname}]" if ":" in hostname else hostname
        if port is not None and not (
            (scheme == "http" and port == 80)
            or (scheme == "https" and port == 443)
        ):
            host = f"{host}:{port}"
        path = parsed.path
        if path.endswith("/"):
            path = path[:-1]
        return urlunsplit((scheme, host, path, parsed.query, ""))
    except (ValueError, TypeError):
        return None


def _normalize_text(value: str) -> str:
    return re.sub(r"\W+", " ", value.casefold()).strip()


def _contains_phrase(text: str, phrase: str) -> bool:
    normalized_text = _normalize_text(text)
    normalized_phrase = _normalize_text(phrase)
    return bool(normalized_phrase and f" {normalized_phrase} " in f" {normalized_text} ")


def _validate_claims(
    candidates: list,
    source_index: dict[str, EvidenceSource],
    *,
    expected_field: str | None = None,
    required_phrase: str | None = None,
    allow_inference: bool = True,
) -> tuple[list[EvidenceClaim], int]:
    """Keep only exact full-snippet attributions or relevant, labeled inferences."""
    claims: list[EvidenceClaim] = []
    rejected = 0
    for candidate in candidates:
        text = candidate.text.strip()
        field = candidate.field
        if not text or (expected_field is not None and field != expected_field):
            rejected += 1
            continue
        excerpts = candidate.source_excerpts
        excerpt_ids = [item.source_id for item in excerpts]
        if (
            not candidate.source_ids
            or not excerpts
            or candidate.source_ids != excerpt_ids
            or any(source_id not in source_index for source_id in excerpt_ids)
        ):
            rejected += 1
            continue
        source_attributions: list[tuple[str, str]] = []
        for item in excerpts:
            source = source_index[item.source_id]
            excerpt_is_exact_source = item.excerpt == source.text
            competitor_is_named = (
                required_phrase is None
                or _contains_phrase(item.excerpt, required_phrase)
            )
            offering_is_associated = (
                field != "offering"
                or candidate.claim_type != "source_attributed"
                or required_phrase is None
                or _has_affirmative_offering_evidence(item.excerpt, required_phrase)
            )
            if not excerpt_is_exact_source or not competitor_is_named or not offering_is_associated:
                source_attributions = []
                break
            source_attributions.append((item.source_id, item.excerpt))
        if not source_attributions:
            rejected += 1
            continue

        if candidate.claim_type == "source_attributed":
            if any(text != excerpt for _, excerpt in source_attributions):
                rejected += 1
                continue
            if candidate.inference_basis:
                rejected += 1
                continue
        elif candidate.claim_type == "inference":
            if (
                not allow_inference
                or not text.startswith("Analytical inference:")
                or not (candidate.inference_basis or "").strip()
            ):
                rejected += 1
                continue
        else:
            rejected += 1
            continue

        claims.append(
            EvidenceClaim(
                field=field,
                text=text,
                claim_type=candidate.claim_type,
                source_ids=candidate.source_ids,
                source_excerpts=[
                    SourceExcerpt(
                        source_id=source_id,
                        excerpt=excerpt,
                        source_url=source_index[source_id].url,
                        source_title=source_index[source_id].title,
                    )
                    for source_id, excerpt in source_attributions
                ],
                inference_basis=(
                    candidate.inference_basis
                    if candidate.claim_type == "inference"
                    else None
                ),
            )
        )
    return claims, rejected


def _attributed_claim_text(claim: EvidenceClaim) -> str:
    """Format a quote so legacy string fields retain explicit attribution."""
    source_labels = ", ".join(claim.source_ids)
    return f"Source excerpt [{source_labels}]: \"{claim.text}\""


def _empty_evidence_summary(search_status: CompetitorSearchStatus) -> str:
    """Return an honest summary distinguishing search failures from empty search results."""
    if search_status == CompetitorSearchStatus.FAILED:
        return (
            "Competitor searches failed before usable results could be collected. "
            "No conclusion about the competitive landscape can be drawn."
        )
    if search_status == CompetitorSearchStatus.PARTIAL:
        return (
            "Insufficient retrieved evidence: some competitor searches failed and "
            "no usable competitor evidence was found. This does not establish that "
            "competitors are absent; treat the competitive landscape as unassessed."
        )
    if search_status == CompetitorSearchStatus.SUCCEEDED:
        return (
            "Insufficient retrieved evidence: searches completed, but no usable "
            "competitor evidence was found. This does not establish that competitors "
            "are absent; treat the competitive landscape as unassessed."
        )
    return (
        "Insufficient retrieved evidence: there is not enough search outcome "
        "information to assess the competitive landscape."
    )


def _extract_domain(url: str) -> str:
    try:
        hostname = urlsplit(url).hostname or ""
        return hostname.encode("idna").decode("ascii").casefold().removeprefix("www.")
    except Exception:  # noqa: BLE001
        return ""
