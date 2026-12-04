"""Tavily-backed market search execution with deduplication and safe error handling."""

from __future__ import annotations

from urllib.parse import urlparse

from app.agents.market_analysis.schemas import (
    MarketQueryCategory,
    MarketQueryPlan,
    MarketSearchError,
    MarketSearchHit,
    MarketSearchReport,
)
from app.providers.tavily import (
    TavilyAuthError,
    TavilyConfigError,
    TavilyInvalidResponseError,
    TavilyProvider,
    TavilyProviderError,
    TavilyRateLimitError,
    TavilySearchItem,
    TavilyTimeoutError,
    TavilyUnavailableError,
)
from app.services.deduplication import canonicalize_url


def _is_valid_http_url(url: str, *, allow_demo_urls: bool = False) -> bool:
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme in {"http", "https"} and bool(parsed.netloc):
        return True
    return (
        allow_demo_urls
        and parsed.scheme == "mock"
        and parsed.hostname == "demo.invalid"
        and parsed.path.startswith("/legacy/")
        and parsed.username is None
        and parsed.password is None
        and parsed.port is None
    )


def _extract_domain(url: str) -> str | None:
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return None
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    host = (parsed.hostname or "").strip().lower()
    if host.startswith("www."):
        host = host[4:]
    return host or None


def _classify_tavily_error(exc: TavilyProviderError) -> tuple[str, str]:
    """Return a safe, secret-free (error_type, message) pair for Tavily failures."""
    if isinstance(exc, TavilyConfigError):
        return ("config_error", "Web search provider configuration is missing or invalid.")
    if isinstance(exc, TavilyAuthError):
        return ("auth_error", "Web search provider authentication failed.")
    if isinstance(exc, TavilyRateLimitError):
        return ("rate_limit", "Web search provider rate limit was exceeded.")
    if isinstance(exc, TavilyTimeoutError):
        return ("timeout", "Web search request timed out.")
    if isinstance(exc, TavilyInvalidResponseError):
        return ("invalid_response", "Web search provider returned an unreadable response.")
    if isinstance(exc, TavilyUnavailableError):
        return ("unavailable", "Web search provider is temporarily unavailable.")
    return ("provider_error", "Web search provider failed to complete the query.")


class MarketSearchExecutor:
    """Executes MarketQueryPlan queries using the shared TavilyProvider."""

    def __init__(self, tavily_provider: TavilyProvider | None = None) -> None:
        self._provider = tavily_provider or TavilyProvider()

    def execute(
        self,
        plan: MarketQueryPlan,
        *,
        max_results_per_query: int = 3,
        search_depth: str = "basic",
    ) -> MarketSearchReport:
        """Execute planned queries, isolate errors, and deduplicate URLs deterministically."""
        deduped_by_url: dict[str, MarketSearchHit] = {}
        errors: list[MarketSearchError] = []
        raw_results_count = 0
        successful_queries = 0
        executed_queries = 0

        for planned_query in plan.queries:
            executed_queries += 1
            try:
                items: list[TavilySearchItem] = self._provider.search(
                    planned_query.query,
                    max_results=max_results_per_query,
                    search_depth=search_depth,
                )
            except (TavilyConfigError, TavilyAuthError) as fatal_exc:
                error_type, safe_message = _classify_tavily_error(fatal_exc)
                errors.append(
                    MarketSearchError(
                        query=planned_query.query,
                        category=planned_query.category,
                        error_type=error_type,
                        message=safe_message,
                    )
                )
                # Abort remaining queries immediately on missing config or bad credentials.
                break
            except TavilyProviderError as exc:
                error_type, safe_message = _classify_tavily_error(exc)
                errors.append(
                    MarketSearchError(
                        query=planned_query.query,
                        category=planned_query.category,
                        error_type=error_type,
                        message=safe_message,
                    )
                )
                continue

            successful_queries += 1
            for item in items:
                raw_results_count += 1
                self._merge_item(
                    deduped_by_url,
                    item=item,
                    query=planned_query.query,
                    category=planned_query.category,
                    allow_demo_urls=bool(getattr(self._provider, "is_demo_provider", False)),
                )

        ordered_hits = sorted(
            deduped_by_url.values(),
            key=lambda hit: (
                -(hit.relevance_score if hit.relevance_score is not None else -1.0),
                -len(hit.matched_categories),
                hit.canonical_url,
            ),
        )

        return MarketSearchReport(
            total_queries_planned=len(plan.queries),
            total_queries_executed=executed_queries,
            successful_queries=successful_queries,
            failed_queries=len(errors),
            raw_results_count=raw_results_count,
            deduplicated_results_count=len(ordered_hits),
            hits=ordered_hits,
            errors=errors,
        )

    @staticmethod
    def _merge_item(
        deduped: dict[str, MarketSearchHit],
        *,
        item: TavilySearchItem,
        query: str,
        category: MarketQueryCategory,
        allow_demo_urls: bool = False,
    ) -> None:
        url = (item.url or "").strip()
        if not url or not _is_valid_http_url(url, allow_demo_urls=allow_demo_urls):
            return

        canonical = canonicalize_url(url)
        if not canonical:
            return

        domain = item.domain or _extract_domain(url)
        existing = deduped.get(canonical)
        if existing is None:
            deduped[canonical] = MarketSearchHit(
                title=(item.title or "").strip(),
                url=url,
                canonical_url=canonical,
                content=(item.content or "").strip(),
                domain=domain,
                published_date=item.published_date,
                relevance_score=item.relevance_score,
                matched_queries=[query],
                matched_categories=[category],
            )
            return

        if query not in existing.matched_queries:
            existing.matched_queries.append(query)
        if category not in existing.matched_categories:
            existing.matched_categories.append(category)
        if not existing.title and item.title:
            existing.title = item.title.strip()
        if item.content and len(item.content.strip()) > len(existing.content):
            existing.content = item.content.strip()
        if not existing.published_date and item.published_date:
            existing.published_date = item.published_date
        if item.relevance_score is not None and (
            existing.relevance_score is None or item.relevance_score > existing.relevance_score
        ):
            existing.relevance_score = item.relevance_score
