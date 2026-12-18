"""Public interface for Agent 2 — Market Analysis Agent."""

from __future__ import annotations

from typing import Any

from app.agents.market_analysis.runner import MarketAnalysisRunner
from app.agents.market_analysis.schemas import MarketAnalysisRequest, MarketAnalysisResponse
from app.providers.llm_router import LLMFallbackService
from app.providers.tavily import TavilyProvider


class MarketAnalysisAgent:
    """Independent, evidence-driven Market Analysis Agent callable directly or via orchestrator."""

    name: str = "market_analysis"

    def __init__(
        self,
        *,
        llm_service: LLMFallbackService | None = None,
        tavily_provider: TavilyProvider | None = None,
        runner: MarketAnalysisRunner | None = None,
    ) -> None:
        self._runner = runner or MarketAnalysisRunner(
            llm_service=llm_service,
            tavily_provider=tavily_provider,
        )

    def run(self, request: MarketAnalysisRequest | dict[str, Any]) -> MarketAnalysisResponse:
        """Execute independent market research and deterministic TAM/SAM/SOM analysis."""
        return self._runner.run(request)

    def analyze(self, request: MarketAnalysisRequest | dict[str, Any]) -> MarketAnalysisResponse:
        """Alias for run() to provide a clear semantic entry point for orchestrators."""
        return self.run(request)
