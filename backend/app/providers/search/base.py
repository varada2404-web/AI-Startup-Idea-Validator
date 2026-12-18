"""Typed interface shared by local and future search providers."""

import asyncio
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from app.providers.search.budget import UnifiedProviderCallBudget
from app.schemas.contracts import ResearchCategory


@dataclass(frozen=True)
class SearchResult:
    url: str
    domain: str
    title: str
    query: str
    category: ResearchCategory
    text: str
    retrieved_at: datetime
    simulated: bool = True
    snippet: str | None = None
    provider_score: float | None = None
    published_at: datetime | None = None
    provider_metadata: dict[str, str | int | float | bool | None] | None = None


@dataclass(frozen=True)
class ExtractionResult:
    url: str
    content: str | None
    failed: bool = False


class SearchProvider(Protocol):
    async def search(
        self, query: str, category: ResearchCategory, round_number: int
    ) -> list[SearchResult]: ...


class SourceExtractionProvider(Protocol):
    async def extract(self, urls: list[str]) -> list[ExtractionResult]: ...


class SemaphoreBoundedSearchProvider:
    """Thin adapter bounding async search calls with an app-scoped semaphore.

    Does not own or close the wrapped provider; lifespan ownership remains with the app.
    """

    def __init__(
        self,
        provider: SearchProvider,
        semaphore: asyncio.Semaphore | UnifiedProviderCallBudget,
    ) -> None:
        self._provider = provider
        self._semaphore = semaphore

    async def search(
        self, query: str, category: ResearchCategory, round_number: int
    ) -> list[SearchResult]:
        async with self._semaphore:
            return await self._provider.search(query, category, round_number)
