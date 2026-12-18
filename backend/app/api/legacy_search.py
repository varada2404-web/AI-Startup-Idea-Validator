"""
FastAPI router — Tavily Search Agent endpoint
----------------------------------------------
Exposes POST /api/search so other team members (Prajna's LLM extraction
endpoint, Harshita's architecture layer) can call it over HTTP.
"""

import threading
from contextlib import nullcontext
from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.agents.web_search.legacy_tavily_agent import SearchError, TavilySearchAgent
from app.providers.search.budget import UnifiedProviderCallBudget

router = APIRouter(prefix="/api", tags=["search"])


# ---------------------------------------------------------------------------
# Dependency injection — agent initialized per-request, not at import time
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _get_agent() -> TavilySearchAgent:
    """
    Return a shared TavilySearchAgent instance.
    Initialized on first request, not at module load time.
    If TAVILY_API_KEY is missing the error surfaces at request time,
    not at application startup.
    """
    return TavilySearchAgent()


def get_agent(request: Request) -> TavilySearchAgent:
    config = getattr(request.app.state, "config", None)
    if config is not None and getattr(config, "mode", "demo") == "demo":
        raise HTTPException(
            status_code=503,
            detail="Legacy /api/search endpoints are disabled in DEMO mode.",
        )
    return _get_agent()


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class SearchRequest(BaseModel):
    idea: str = Field(..., min_length=3, description="Startup idea to research")
    max_results: int = Field(default=5, ge=1, le=10)


class SingleSearchRequest(BaseModel):
    query: str = Field(..., min_length=3, description="Arbitrary search query")
    max_results: int = Field(default=5, ge=1, le=10)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.post("/search", deprecated=True)
def run_market_research(
    payload: SearchRequest,
    request: Request,
    agent: TavilySearchAgent = Depends(get_agent),  # noqa: B008
):
    """
    Deprecated legacy endpoint for structured market research via TavilySearchAgent.
    Disabled in DEMO mode; prefer POST /api/v1/orchestrator/run or /api/v1/agent1/run.
    """
    sync_semaphore = getattr(request.app.state, "sync_provider_semaphore", None)
    guard = (
        sync_semaphore
        if isinstance(sync_semaphore, (threading.BoundedSemaphore, UnifiedProviderCallBudget))
        else nullcontext()
    )
    try:
        with guard:
            result = agent.run(payload.idea, payload.max_results)
    except SearchError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during web search.",
        ) from exc

    # Surface per-query errors as a warning but still return partial results
    if result.get("errors"):
        result["warning"] = "Some queries failed. See 'errors' field for details."

    return {"status": "success", "data": result}


@router.post("/search/single", deprecated=True)
def run_single_search(
    payload: SingleSearchRequest,
    request: Request,
    agent: TavilySearchAgent = Depends(get_agent),  # noqa: B008
):
    """
    Deprecated legacy endpoint for a single arbitrary Tavily search query.
    Disabled in DEMO mode; prefer POST /api/v1/agent1/run.
    """
    sync_semaphore = getattr(request.app.state, "sync_provider_semaphore", None)
    guard = (
        sync_semaphore
        if isinstance(sync_semaphore, (threading.BoundedSemaphore, UnifiedProviderCallBudget))
        else nullcontext()
    )
    try:
        with guard:
            results = agent.search_single(payload.query, payload.max_results)
    except SearchError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during web search.",
        ) from exc

    return {"status": "success", "query": payload.query, "results": results}


@router.get("/health")
def health_check():
    return {"status": "ok", "agent": "TavilySearchAgent"}
