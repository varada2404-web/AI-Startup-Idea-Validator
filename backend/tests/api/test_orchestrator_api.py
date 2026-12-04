"""API tests for the sequential Agent 1 → Agent 2 → Agent 3 endpoint."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi.testclient import TestClient

from app.agents.competitor_analysis.schemas import CompetitorReport
from app.agents.market_analysis.schemas import (
    MarketAnalysisResponse,
    MarketAnalysisStatus,
    MarketOverview,
)
from app.agents.orchestrator.runner import SequentialAgentOrchestrator
from app.main import app, get_sequential_agent_orchestrator
from app.schemas.agent1 import Agent1OverallStatus, Agent1RunResponse
from app.schemas.evidence import EvidencePackage
from app.schemas.idea import IdeaBrief


def _agent1_output() -> Agent1RunResponse:
    return Agent1RunResponse.model_construct(
        idea_brief=IdeaBrief(
            problem="Independent shops struggle to forecast stock needs.",
            solution="A mobile inventory forecasting application.",
            target_customers=["Independent shop owners"],
            industry="Retail technology",
            business_model="Monthly subscription",
            target_geography="India",
            missing_information=[],
            assumptions=[],
        ),
        evidence_package=EvidencePackage.model_construct(
            total_sources_received=0,
            unique_sources=0,
            duplicate_sources=0,
            total_categories=0,
            categories=[],
        ),
        execution_metadata=type(
            "Agent1Metadata", (), {"overall_status": Agent1OverallStatus.SUCCESS}
        )(),
    )


def _agent2_output(status_value: MarketAnalysisStatus) -> MarketAnalysisResponse:
    return MarketAnalysisResponse.model_construct(
        status=status_value,
        market_overview=MarketOverview(
            industry="Retail technology",
            sub_industry="Inventory software",
            business_model="B2B SaaS",
            target_geography=["India"],
            target_customer_segments=["Independent retailers"],
        ),
        evidence=[],
    )


class _FakeAgent1:
    def __init__(self, error: Exception | None = None):
        self.error = error

    def run(self, _request):
        if self.error:
            raise self.error
        return _agent1_output()


class _FakeAgent2:
    def __init__(self, error: Exception | None = None):
        self.error = error

    def run(self, _request):
        if self.error:
            raise self.error
        return _agent2_output(MarketAnalysisStatus.COMPLETED)


class _FakeAgent3:
    async def run(self, idea: str, *, context=None):
        await asyncio.sleep(0)
        return CompetitorReport(idea=idea, search_queries_used=["synthetic query"])


def _request() -> dict[str, Any]:
    return {
        "run_id": "api-orchestration-test",
        "idea": "A mobile app that forecasts inventory for independent retail shops.",
        "target_geography": "India",
        "target_customer": "Independent shop owners",
    }


def _install_fake_orchestrator(agent1=None, agent2=None):
    runner = SequentialAgentOrchestrator(
        agent1_runner=agent1 or _FakeAgent1(),
        agent2_agent=agent2 or _FakeAgent2(),
        agent3_agent=_FakeAgent3(),
    )
    app.dependency_overrides[get_sequential_agent_orchestrator] = lambda: runner
    return runner


def test_orchestrator_endpoint_returns_three_typed_agent_results():
    _install_fake_orchestrator()
    try:
        response = TestClient(app).post("/api/v1/orchestrator/run", json=_request())
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["run_id"] == "api-orchestration-test"
    assert body["submission"]["idea"] == _request()["idea"]
    assert body["submission"]["target_geography"] == "India"
    assert body["overall_status"] == "succeeded"
    assert body["agent1"]["status"] == "succeeded"
    assert body["agent1"]["output"]["idea_brief"]["industry"] == "Retail technology"
    assert body["agent2"]["status"] == "succeeded"
    assert body["agent2"]["output"]["market_overview"]["industry"] == "Retail technology"
    assert body["agent3"]["status"] == "succeeded"
    assert body["agent3"]["output"]["idea"] == _request()["idea"]


def test_orchestrator_endpoint_reports_agent1_failure_and_skips_downstream():
    _install_fake_orchestrator(agent1=_FakeAgent1(RuntimeError("secret provider details")))
    try:
        response = TestClient(app).post("/api/v1/orchestrator/run", json=_request())
    finally:
        app.dependency_overrides.clear()

    body = response.json()
    assert response.status_code == 200
    assert body["agent1"]["status"] == "failed"
    assert body["agent2"]["status"] == "skipped"
    assert body["agent3"]["status"] == "skipped"
    assert "secret provider details" not in response.text


def test_orchestrator_endpoint_reports_agent2_failure_and_skips_agent3():
    _install_fake_orchestrator(agent2=_FakeAgent2(RuntimeError("provider token=secret")))
    try:
        response = TestClient(app).post("/api/v1/orchestrator/run", json=_request())
    finally:
        app.dependency_overrides.clear()

    body = response.json()
    assert response.status_code == 200
    assert body["agent1"]["status"] == "succeeded"
    assert body["agent2"]["status"] == "failed"
    assert body["agent3"]["status"] == "skipped"
    assert "provider token=secret" not in response.text


def test_orchestrator_endpoint_rejects_invalid_submission():
    response = TestClient(app).post(
        "/api/v1/orchestrator/run",
        json={"idea": "short", "target_geography": "I"},
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"
