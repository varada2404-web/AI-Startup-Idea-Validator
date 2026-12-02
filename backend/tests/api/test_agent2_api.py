"""FastAPI endpoint tests for Agent 2 (POST /api/v1/agent2/market-analysis) & Agent 1 regression."""

from __future__ import annotations

import json
from typing import Any

from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.agents.market_analysis import MarketAnalysisAgent
from app.main import app, get_market_analysis_agent
from app.providers.gemini import GeminiTimeoutError
from app.providers.llm_router import LLMFallbackService
from app.providers.tavily import TavilySearchItem, TavilyUnavailableError


class _StubLLMProvider:
    def __init__(
        self,
        *,
        provider_name: str = "gemini",
        model: str = "stub-gemini",
        responses: dict[str, dict[str, Any]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.provider_name = provider_name
        self._model = model
        self._responses = responses or {}
        self._error = error

    def get_model(self) -> str:
        return self._model

    def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
    ) -> str:
        if self._error is not None:
            raise self._error
        schema_name = response_schema.__name__ if response_schema else "unknown"
        return json.dumps(self._responses[schema_name])


class _StubTavilyProvider:
    def __init__(
        self,
        items: list[TavilySearchItem] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._items = items or []
        self._error = error

    def search(
        self,
        query: str,
        *,
        max_results: int | None = None,
        search_depth: str | None = None,
    ) -> list[TavilySearchItem]:
        if self._error is not None:
            raise self._error
        return self._items[: (max_results or 3)]


def _mock_responses() -> dict[str, dict[str, Any]]:
    return {
        "MarketIdentificationLLMOutput": {
            "industry": "Financial Services",
            "sub_industry": "SMB GST & Cash-Flow SaaS",
            "business_model": "B2B SaaS",
            "target_geography": ["India", "Global"],
            "target_customer_segments": ["Small and Medium Businesses (SMBs)"],
        },
        "PlannedQueriesLLMOutput": {
            "queries": [
                {
                    "query": "global small business accounting software market size 2024",
                    "category": "global_market_size",
                    "rationale": "Global market size baseline",
                    "geography_scope": "Global",
                },
                {
                    "query": "India SMB accounting GST software market size CAGR",
                    "category": "target_country_market_size",
                    "rationale": "India target market baseline",
                    "geography_scope": "India",
                },
            ]
        },
        "EvidenceSynthesisLLMOutput": {
            "trends": [
                {
                    "trend": "Automated GST compliance digitization",
                    "description": "Indian SMBs are adopting cloud tax automation tools.",
                    "source_ids": ["SRC001"],
                }
            ],
            "primary_segments": [
                {
                    "name": "GST-registered SMBs in India",
                    "description": "Small businesses filing monthly GST returns.",
                    "geography": "India",
                    "estimated_size_note": None,
                    "source_ids": ["SRC002"],
                }
            ],
            "pain_points": [
                {
                    "pain_point": "Invoice reconciliation delays",
                    "affected_segment": "GST-registered SMBs",
                    "evidence_summary": "Manual spreadsheet tracking causes filing delays.",
                    "source_ids": ["SRC002"],
                }
            ],
            "demand_signals": [
                {
                    "signal": "Strong cloud accounting growth",
                    "signal_type": "adoption",
                    "evidence_summary": "Projected 13.5% CAGR in India SMB accounting tools.",
                    "source_ids": ["SRC002"],
                }
            ],
            "industry_opportunities": [
                {
                    "title": "Integrated cash-flow and tax forecasting",
                    "description": "SMBs lack real-time working-capital forecasting alongside GST.",
                    "category": "workflow_inefficiency",
                    "source_ids": ["SRC002"],
                }
            ],
            "geographic_opportunities": [
                {
                    "geography": "India",
                    "rationale": "Rapid SMB formalization and digital invoicing tailwinds.",
                    "maturity_signal": "High growth",
                    "source_ids": ["SRC002"],
                }
            ],
            "limitations": [],
        },
    }


def _mock_tavily_items() -> list[TavilySearchItem]:
    return [
        TavilySearchItem(
            title="Global Small Business Accounting Software Market",
            url="https://www.statista.com/outlook/smb-accounting-global",
            content=(
                "The global small business accounting software market reached "
                "$18.5 billion in 2024."
            ),
            relevance_score=0.93,
            published_date="2024-12-01",
            domain="statista.com",
        ),
        TavilySearchItem(
            title="India SMB Accounting and GST Software Report",
            url="https://www.nasscom.in/knowledge-center/india-smb-gst-saas",
            content=(
                "The India SMB accounting software market reached $1.4 billion in 2024 and is "
                "projected to grow at a CAGR of 13.5% from 2025 to 2030."
            ),
            relevance_score=0.90,
            published_date="2025-01-20",
            domain="nasscom.in",
        ),
    ]


def test_agent2_endpoint_success_returns_validated_market_analysis() -> None:
    llm_service = LLMFallbackService(
        primary_provider=_StubLLMProvider(responses=_mock_responses()),
        enable_fallback=False,
    )
    stub_agent = MarketAnalysisAgent(
        llm_service=llm_service,
        tavily_provider=_StubTavilyProvider(items=_mock_tavily_items()),  # type: ignore[arg-type]
    )
    app.dependency_overrides[get_market_analysis_agent] = lambda: stub_agent
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/agent2/market-analysis",
            json={
                "idea_id": "pitch-2025-01",
                "idea": (
                    "Automated GST reconciliation and real-time cash-flow forecasting software "
                    "for small and medium businesses across India."
                ),
                "target_geography": "India",
                "currency": "USD",
                "max_queries": 5,
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.headers.get("X-LLM-Provider") == "gemini"
    assert response.headers.get("X-LLM-Fallback-Used") == "false"

    body = response.json()
    assert body["agent"] == "market_analysis"
    assert body["status"] == "completed"
    assert body["idea_id"] == "pitch-2025-01"
    assert body["market_overview"]["industry"] == "Financial Services"
    assert body["market_size"]["currency"] == "USD"
    assert body["market_size"]["tam"]["value"] == 18.5
    assert body["market_size"]["tam"]["unit"] == "billion"
    assert body["market_size"]["sam"]["value"] == 1.4
    assert body["market_size"]["sam"]["unit"] == "billion"
    assert body["market_size"]["som"]["value"] is None
    assert body["market_growth"]["cagr"] == 13.5
    assert len(body["evidence"]) == 2
    assert body["evidence"][0]["source_id"] == "SRC001"


def test_agent2_endpoint_groq_fallback_header_and_tavily_failure_graceful() -> None:
    llm_service = LLMFallbackService(
        primary_provider=_StubLLMProvider(error=GeminiTimeoutError("timeout")),
        fallback_provider=_StubLLMProvider(
            provider_name="groq",
            model="openai/gpt-oss-20b",
            responses=_mock_responses(),
        ),
        enable_fallback=True,
    )
    stub_agent = MarketAnalysisAgent(
        llm_service=llm_service,
        tavily_provider=_StubTavilyProvider(error=TavilyUnavailableError("503")),  # type: ignore[arg-type]
    )
    app.dependency_overrides[get_market_analysis_agent] = lambda: stub_agent
    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/agent2/market-analysis",
            json={
                "idea": (
                    "Automated GST reconciliation and real-time cash-flow forecasting software "
                    "for small and medium businesses across India."
                ),
                "target_geography": "India",
                "max_queries": 3,
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.headers.get("X-LLM-Provider") == "groq"
    assert response.headers.get("X-LLM-Fallback-Used") == "true"
    body = response.json()
    assert body["status"] == "failed"
    assert body["evidence"] == []
    assert body["market_size"]["tam"]["value"] is None


def test_agent2_endpoint_invalid_input_returns_422() -> None:
    client = TestClient(app)
    response = client.post(
        "/api/v1/agent2/market-analysis",
        json={
            "idea": "too short",
            "target_geography": "",
        },
    )
    assert response.status_code == 422
    body = response.json()
    assert "detail" in body


def test_existing_agent1_and_health_endpoints_remain_functional() -> None:
    client = TestClient(app)

    health_resp = client.get("/api/v1/health")
    assert health_resp.status_code == 200

    # Confirm both Agent 1 and Agent 2 routes are registered in OpenAPI and reachable
    # before the frontend catch-all static mount.
    openapi_paths = client.get("/openapi.json").json()["paths"]
    assert "/api/v1/agent1/run" in openapi_paths
    assert "/api/v1/agent2/market-analysis" in openapi_paths
    assert "/api/v1/ideas/analyze" in openapi_paths

    # Invalid payload to Agent 1 must return 422 (confirming FastAPI route handles it, not 405)
    agent1_invalid = client.post("/api/v1/agent1/run", json={"idea": "short"})
    assert agent1_invalid.status_code == 422
    assert "detail" in agent1_invalid.json()
