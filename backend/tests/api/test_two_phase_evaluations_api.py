"""Step 6 API integration tests for POST /api/v2/evaluations (Two-Phase LangGraph API).

Covers:
- 9.1 Request validation (valid, optional customer, missing/empty/whitespace/oversized/bad types)
- 9.2 Complete evaluation through actual compiled two-phase graph (DEMO + controlled fixtures)
- 9.3 Partial-result & insufficient-evidence HTTP 200 preservation
- 9.4 Graph construction/invocation failure, deadline expiry, missing/invalid final output,
      cancellation with slot/permit release, and serialization failure
- 9.5 App-scoped LLM service, Gemini/Groq bounded wrappers, shared budget, LIVE & DEMO wiring
- 9.6 Simultaneous concurrent HTTP requests, state isolation, shared budget caps, cancel isolation
- 9.7 Backward compatibility of existing POST /api/v1/orchestrator/run
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

import app.main as main_mod
from app.agents.competitor_analysis.schemas import (
    CompetitorReport,
    CompetitorSearchStatus,
    EvidenceSource,
    SourceOccurrence,
)
from app.agents.final_evaluation.schemas import FinalEvaluationResponse
from app.agents.gtm_strategy.schemas import GTMExecutionMetadata, GTMStrategyResponse
from app.agents.market_analysis.schemas import (
    ConfidenceLevel,
    CustomerAnalysis,
    EvidenceReliability,
    EvidenceType,
    MarketAnalysisExecutionMetadata,
    MarketAnalysisResponse,
    MarketAnalysisStatus,
    MarketEvidenceItem,
    MarketGrowth,
    MarketOverview,
    MarketSizeBreakdown,
    MarketSizeEstimate,
    MarketSizingMethod,
)
from app.agents.mvp_recommendation.schemas import (
    MVPExecutionMetadata,
    MVPFeatureSpec,
    MVPRecommendationResponse,
)
from app.agents.orchestrator.schemas import OrchestrationStatus
from app.agents.swot_risk._phase2_schemas import SWOTExecutionMetadata, SWOTRiskAnalysisResponse
from app.config.settings import ApplicationConfig
from app.graph.builder import LangGraphAgentOrchestrator
from app.graph.policies import GraphExecutionPolicy
from app.graph.routing import NODE_GTM, NODE_MVP, NODE_STRATEGIC_FANOUT, NODE_SWOT
from app.graph.state import StrategicStatus
from app.main import (
    create_app,
    get_agent1_runner,
    get_gemini_provider,
    get_groq_provider,
    get_llm_service,
    get_market_analysis_agent,
    get_shared_llm_service,
    get_two_phase_evaluation_orchestrator,
)
from app.providers.llm_budget import BoundedStructuredLLMProvider, LLMConcurrencyBudget
from app.providers.llm_router import LLMFallbackService
from app.schemas.agent1 import (
    Agent1ExecutionMetadata,
    Agent1OverallStatus,
    Agent1RunResponse,
)
from app.schemas.evidence import EvidencePackage
from app.schemas.idea import IdeaBrief

# ---------------------------------------------------------------------------
# Deterministic Offline Fixtures & Doubles (Zero Live Network Calls)
# ---------------------------------------------------------------------------


def _valid_payload(
    *,
    run_id: str | None = "api-v2-eval-001",
    idea: str = "AI-assisted inventory forecasting app for independent retail shops in India.",
    target_geography: str = "India",
    target_customer: str | None = "Independent retail shop owners",
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "idea": idea,
        "target_geography": target_geography,
    }
    if run_id is not None:
        data["run_id"] = run_id
    if target_customer is not None:
        data["target_customer"] = target_customer
    return data


def _agent1_output() -> Agent1RunResponse:
    return Agent1RunResponse.model_construct(
        idea_brief=IdeaBrief(
            problem="Stockouts reduce daily retail store revenue.",
            solution="Mobile AI demand forecasting and reorder alerts.",
            target_customers=["Independent retail shop owners"],
            industry="Retail technology",
            business_model="B2B SaaS",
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
        execution_metadata=Agent1ExecutionMetadata(
            idea_analysis_provider="demo",
            idea_analysis_model="demo-model",
            idea_analysis_fallback_used=False,
            query_planning_provider="demo",
            query_planning_model="demo-model",
            query_planning_fallback_used=False,
            total_queries=1,
            successful_queries=1,
            failed_queries=0,
            total_sources_retrieved=1,
            unique_sources_count=1,
            packaged_unique_sources=1,
            duplicate_sources_merged=0,
            average_metadata_completeness=0.9,
            overall_status=Agent1OverallStatus.SUCCESS,
        ),
    )


def _agent2_output(
    status_val: MarketAnalysisStatus = MarketAnalysisStatus.COMPLETED,
) -> MarketAnalysisResponse:
    return MarketAnalysisResponse(
        status=status_val,
        idea_id="api-v2-eval-001",
        market_overview=MarketOverview(
            industry="Retail technology",
            sub_industry="Inventory software",
            business_model="B2B SaaS",
            target_geography=["India"],
            target_customer_segments=["Independent retail shop owners"],
        ),
        market_size=MarketSizeBreakdown(
            currency="USD",
            tam=MarketSizeEstimate(
                value=4.5,
                unit="billion",
                currency="USD",
                method=MarketSizingMethod.TOP_DOWN,
                year=2025,
                geography="India",
                assumptions=["Derived top-down estimate."],
                calculation="4.5 billion USD",
                source_ids=["SRC001"],
            ),
            sam=MarketSizeEstimate(
                value=1.0,
                unit="billion",
                currency="USD",
                method=MarketSizingMethod.TOP_DOWN,
                year=2025,
                geography="India",
                assumptions=["Urban independent store subset."],
                calculation="1.0 billion USD",
                source_ids=["SRC001"],
            ),
            som=MarketSizeEstimate(
                value=None,
                method=MarketSizingMethod.UNAVAILABLE,
                geography="India",
                unavailable_reason="No validated capture assumption.",
            ),
        ),
        market_growth=MarketGrowth(cagr=13.0, forecast_period="2025-2030", source_ids=["SRC001"]),
        customer_analysis=CustomerAnalysis(),
        evidence=[
            MarketEvidenceItem(
                source_id="SRC001",
                title="India Retail Digitization Report",
                url="https://example.com/india-retail-2025",
                claim="Independent retail stores are adopting mobile billing and inventory tools.",
                geography="India",
                evidence_type=EvidenceType.INDUSTRY_ESTIMATE,
                reliability=EvidenceReliability.INDUSTRY_REPORT,
                reliability_note="Secondary search evidence.",
            )
        ],
        limitations=["Secondary research only."],
        overall_confidence=ConfidenceLevel.MEDIUM,
        execution_metadata=MarketAnalysisExecutionMetadata(
            queries_planned=1,
            queries_executed=1,
            successful_queries=1,
            failed_queries=0,
            raw_results_count=1,
            deduplicated_results_count=1,
            evidence_items_count=1,
        ),
    )


def _agent3_output(*, with_source: bool = True) -> CompetitorReport:
    sources = (
        [
            EvidenceSource(
                source_id="src_1",
                url="https://example.com/retail-competitors",
                title="Retail Billing Software Landscape",
                query="retail inventory india",
                category="direct_competitors",
                text="Small shops adopt mobile inventory apps alongside billing tools.",
                occurrences=[
                    SourceOccurrence(query="retail inventory india", category="direct_competitors")
                ],
            )
        ]
        if with_source
        else []
    )
    return CompetitorReport(
        idea="AI-assisted inventory forecasting app for independent retail shops in India.",
        competitors=[],
        summary="Retrieved retail competitor overview." if with_source else "No sources found.",
        search_queries_used=["retail inventory india"],
        sources=sources,
        evidence_status="partial" if with_source else "insufficient",
        search_status=CompetitorSearchStatus.SUCCEEDED,
    )


def _strategic_resp(kind: str, exec_status: str = "succeeded", *, tag: str = ""):
    status_map = {
        "succeeded": ("completed", "medium", f"Grounded summary{tag}."),
        "partial": ("partial", "low", f"Partial summary{tag}."),
        "insufficient_evidence": ("insufficient_evidence", "insufficient", None),
        "failed": ("unavailable", "insufficient", None),
    }
    st_val, conf, summary = status_map[exec_status]
    missing = ["No usable research evidence."] if exec_status == "insufficient_evidence" else []
    lims = ["Failed."] if exec_status == "failed" else []

    if kind == "swot":
        return SWOTRiskAnalysisResponse(
            execution_status=exec_status,  # type: ignore[arg-type]
            status=st_val,  # type: ignore[arg-type]
            summary=summary,
            confidence=conf,  # type: ignore[arg-type]
            missing_information=missing,
            limitations=lims,
            execution_metadata=SWOTExecutionMetadata(mode="demo", grounding_passed=True),
        )
    if kind == "mvp":
        features = (
            [
                MVPFeatureSpec(
                    feature_id="feat_csv",
                    name="CSV sales export",
                    description="Optional ledger export for shopkeepers.",
                    user_problem_addressed="Offline recordkeeping",
                    priority="could_have",
                    rationale="Secondary workflow convenience.",
                    epistemic_type="assumption_or_hypothesis",
                    supporting_assumptions=["Shopkeepers share CSVs with accountants."],
                    confidence="low",
                )
            ]
            if exec_status in ("succeeded", "partial")
            else []
        )
        return MVPRecommendationResponse(
            execution_status=exec_status,  # type: ignore[arg-type]
            status=st_val,  # type: ignore[arg-type]
            summary=summary,
            confidence=conf,  # type: ignore[arg-type]
            core_features=features,
            missing_information=missing,
            limitations=lims,
            execution_metadata=MVPExecutionMetadata(mode="demo", grounding_passed=True),
        )
    return GTMStrategyResponse(
        execution_status=exec_status,  # type: ignore[arg-type]
        status=st_val,  # type: ignore[arg-type]
        summary=summary,
        confidence=conf,  # type: ignore[arg-type]
        missing_information=missing,
        limitations=lims,
        execution_metadata=GTMExecutionMetadata(mode="demo", grounding_passed=True),
    )


class _SyncStub:
    def __init__(self, outcome: Any) -> None:
        self._outcome = outcome
        self.calls: list[Any] = []

    def run(self, arg: Any, **_kwargs: Any) -> Any:
        self.calls.append(arg)
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return self._outcome


class _AsyncStub3:
    def __init__(self, outcome: Any, *, delay: float = 0.0) -> None:
        self._outcome = outcome
        self._delay = delay
        self.calls: list[Any] = []

    async def run(self, idea: str, **kwargs: Any) -> Any:
        self.calls.append((idea, kwargs))
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return self._outcome


class _FakeStrategic:
    def __init__(
        self,
        *,
        kind: str = "swot",
        exec_status: str = "succeeded",
        error: BaseException | None = None,
        delay: float = 0.0,
    ) -> None:
        self._kind = kind
        self._exec_status = exec_status
        self._error = error
        self._delay = delay
        self.received_run_ids: list[str] = []

    async def arun(self, research_input: Any) -> Any:
        run_id = research_input.submission.run_id
        self.received_run_ids.append(run_id)
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        if self._error is not None:
            raise self._error
        return _strategic_resp(self._kind, self._exec_status, tag=f" [{run_id}]")


class _CountingSyncLLM:
    def __init__(self, name: str, *, hold_seconds: float = 0.0) -> None:
        self.provider_name = name
        self._hold = hold_seconds
        self._lock = threading.Lock()
        self.calls = 0
        self.active = 0
        self.peak_active = 0

    def get_model(self) -> str:
        return f"{self.provider_name}-fake-model"

    def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
    ) -> str:
        del prompt, system_instruction, response_schema, temperature
        with self._lock:
            self.calls += 1
            self.active += 1
            if self.active > self.peak_active:
                self.peak_active = self.active
        try:
            if self._hold > 0:
                time.sleep(self._hold)
            return json.dumps({"status": "insufficient_evidence", "confidence": "insufficient"})
        finally:
            with self._lock:
                self.active -= 1


def _demo_app(tmp_path: Path, name: str = "demo.sqlite3"):
    return create_app(db_path=tmp_path / name, config=ApplicationConfig(mode="demo"))


# ---------------------------------------------------------------------------
# 9.1 Request Validation Tests
# ---------------------------------------------------------------------------


class TestStep6RequestValidation:
    @pytest.mark.parametrize(
        "bad_payload",
        [
            {},
            {"idea": "Valid long startup idea description for validation."},
            {"target_geography": "India"},
            {"idea": "", "target_geography": "India"},
            {"idea": " " * 30, "target_geography": "India"},
            {"idea": "Too short", "target_geography": "India"},
            {"idea": "A" * 4001, "target_geography": "India"},
            {
                "idea": "Valid long startup idea description for validation.",
                "target_geography": "   ",
            },
            {"idea": 12345, "target_geography": "India"},
            {
                "idea": "Valid long startup idea description for validation.",
                "target_geography": "India",
                "target_customer": "C" * 301,
            },
        ],
    )
    def test_invalid_requests_return_422_with_safe_error_payload(
        self, tmp_path: Path, bad_payload: dict[str, Any]
    ):
        test_app = _demo_app(tmp_path)
        with TestClient(test_app) as client:
            resp = client.post("/api/v2/evaluations", json=bad_payload)
        assert resp.status_code == 422
        body = resp.json()
        assert "error" in body
        assert body["error"]["code"] == "invalid_request"
        assert "Traceback" not in resp.text

    def test_valid_request_with_and_without_optional_target_customer(self, tmp_path: Path):
        test_app = _demo_app(tmp_path)
        with TestClient(test_app) as client:
            r_with = client.post(
                "/api/v2/evaluations",
                json=_valid_payload(run_id="val-with-cust", target_customer="Retail owners"),
            )
            r_without = client.post(
                "/api/v2/evaluations",
                json=_valid_payload(run_id="val-no-cust", target_customer=None),
            )
        assert r_with.status_code == 200
        assert r_without.status_code == 200
        assert r_with.json()["metadata"]["target_customer"] == "Retail owners"
        assert r_without.json()["metadata"]["target_customer"] is None


# ---------------------------------------------------------------------------
# 9.2 Complete Evaluation via Real Compiled Two-Phase Graph
# ---------------------------------------------------------------------------


class TestStep6CompleteEvaluationEndToEnd:
    def test_demo_mode_executes_real_compiled_two_phase_graph_end_to_end(self, tmp_path: Path):
        """Exercises real DEMO Agents 1-6 + compiled two-phase graph + FinalEvaluationComposer."""
        test_app = _demo_app(tmp_path)
        budget: LLMConcurrencyBudget = test_app.state.llm_concurrency_budget

        with TestClient(test_app) as client:
            resp = client.post("/api/v2/evaluations", json=_valid_payload(run_id="e2e-demo-v2"))

        assert resp.status_code == 200
        body = resp.json()
        parsed = FinalEvaluationResponse.model_validate(body)

        assert parsed.metadata.run_id == "e2e-demo-v2"
        assert parsed.metadata.evaluation_id == "eval:e2e-demo-v2"
        assert parsed.metadata.phase1_status == OrchestrationStatus.SUCCEEDED
        assert parsed.metadata.phase2_status in (
            StrategicStatus.SUCCEEDED,
            StrategicStatus.PARTIAL,
            StrategicStatus.INSUFFICIENT_EVIDENCE,
        )
        assert parsed.idea_research.raw_output is not None
        assert parsed.market_assessment.raw_output is not None
        assert parsed.competitive_assessment.raw_output is not None
        assert parsed.swot_risk_assessment.raw_output is not None
        assert parsed.mvp_recommendation.raw_output is not None
        assert parsed.gtm_strategy.raw_output is not None
        assert len(parsed.execution_and_limitations.agent_records) == 6
        assert len(parsed.evidence_and_confidence.per_agent_confidence) == 6
        # DEMO mode consumes zero LLM concurrency permits
        assert budget.snapshot()["gemini"]["total_acquisitions"] == 0
        assert budget.snapshot()["groq"]["total_acquisitions"] == 0

    def test_controlled_six_agent_graph_preserves_mvp_could_have_and_provenance(
        self, tmp_path: Path
    ):
        test_app = _demo_app(tmp_path)
        orch = LangGraphAgentOrchestrator(
            agent1_runner=_SyncStub(_agent1_output()),
            agent2_agent=_SyncStub(_agent2_output()),
            agent3_agent=_AsyncStub3(_agent3_output(with_source=True)),
            swot_agent=_FakeStrategic(kind="swot"),
            mvp_agent=_FakeStrategic(kind="mvp"),
            gtm_agent=_FakeStrategic(kind="gtm"),
            topology="two_phase",
        )
        test_app.dependency_overrides[get_two_phase_evaluation_orchestrator] = lambda: orch

        with TestClient(test_app) as client:
            resp = client.post("/api/v2/evaluations", json=_valid_payload(run_id="ctrl-6-ok"))

        assert resp.status_code == 200
        body = resp.json()
        assert body["metadata"]["run_id"] == "ctrl-6-ok"
        assert body["mvp_recommendation"]["prioritized_features"][0]["priority"] == "could_have"
        assert body["market_assessment"]["tam"]["value"] == 4.5
        assert len(body["evidence_and_confidence"]["canonical_sources"]) >= 2


# ---------------------------------------------------------------------------
# 9.3 Partial-Result & Insufficient-Evidence Tests
# ---------------------------------------------------------------------------


class TestStep6PartialResultsAndInsufficientEvidence:
    @pytest.mark.parametrize(
        "case_name,a1,a2,a3,swot,mvp,gtm,expected_overall",
        [
            (
                "one_phase1_fails",
                _SyncStub(RuntimeError("a1 down")),
                _SyncStub(_agent2_output()),
                _AsyncStub3(_agent3_output()),
                _FakeStrategic(kind="swot"),
                _FakeStrategic(kind="mvp"),
                _FakeStrategic(kind="gtm"),
                "partial",
            ),
            (
                "two_phase1_fail",
                _SyncStub(RuntimeError("a1 down")),
                _SyncStub(RuntimeError("a2 down")),
                _AsyncStub3(_agent3_output()),
                _FakeStrategic(kind="swot"),
                _FakeStrategic(kind="mvp"),
                _FakeStrategic(kind="gtm"),
                "partial",
            ),
            (
                "one_phase2_fails",
                _SyncStub(_agent1_output()),
                _SyncStub(_agent2_output()),
                _AsyncStub3(_agent3_output()),
                _FakeStrategic(kind="swot", error=RuntimeError("swot err")),
                _FakeStrategic(kind="mvp"),
                _FakeStrategic(kind="gtm"),
                "partial",
            ),
            (
                "two_phase2_fail",
                _SyncStub(_agent1_output()),
                _SyncStub(_agent2_output()),
                _AsyncStub3(_agent3_output()),
                _FakeStrategic(kind="swot", error=RuntimeError("swot err")),
                _FakeStrategic(kind="mvp", error=RuntimeError("mvp err")),
                _FakeStrategic(kind="gtm"),
                "partial",
            ),
            (
                "one_strategic_partial",
                _SyncStub(_agent1_output()),
                _SyncStub(_agent2_output()),
                _AsyncStub3(_agent3_output()),
                _FakeStrategic(kind="swot", exec_status="partial"),
                _FakeStrategic(kind="mvp"),
                _FakeStrategic(kind="gtm"),
                "partial",
            ),
            (
                "insufficient_readiness",
                _SyncStub(RuntimeError("no a1")),
                _SyncStub(RuntimeError("no a2")),
                _AsyncStub3(_agent3_output(with_source=False)),
                _FakeStrategic(kind="swot"),
                _FakeStrategic(kind="mvp"),
                _FakeStrategic(kind="gtm"),
                "insufficient_evidence",
            ),
        ],
    )
    def test_partial_and_insufficient_evaluations_return_200_with_diagnostics(
        self,
        tmp_path: Path,
        case_name: str,
        a1,
        a2,
        a3,
        swot,
        mvp,
        gtm,
        expected_overall: str,
    ):
        test_app = _demo_app(tmp_path, f"{case_name}.sqlite3")
        orch = LangGraphAgentOrchestrator(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            swot_agent=swot,
            mvp_agent=mvp,
            gtm_agent=gtm,
            topology="two_phase",
        )
        test_app.dependency_overrides[get_two_phase_evaluation_orchestrator] = lambda: orch

        with TestClient(test_app) as client:
            resp = client.post(
                "/api/v2/evaluations",
                json=_valid_payload(run_id=f"run-{case_name}"),
            )

        assert resp.status_code == 200
        body = resp.json()
        assert body["metadata"]["overall_workflow_status"] == expected_overall
        if case_name == "insufficient_readiness":
            assert body["metadata"]["phase2_status"] == "insufficient_evidence"
            assert swot.received_run_ids == []
            assert mvp.received_run_ids == []
            assert gtm.received_run_ids == []


# ---------------------------------------------------------------------------
# 9.4 Failure, Timeout, Cancellation & Serialization Tests
# ---------------------------------------------------------------------------


class TestStep6FailuresTimeoutsAndCancellation:
    def test_graph_construction_failure_returns_safe_500(self, tmp_path: Path, monkeypatch):
        test_app = _demo_app(tmp_path)

        def _broken_orchestrator(*_a: Any, **_kw: Any):
            raise RuntimeError("SECRET_CONSTRUCTION_TOKEN boom")

        monkeypatch.setattr(main_mod, "LangGraphAgentOrchestrator", _broken_orchestrator)
        with TestClient(test_app) as client:
            resp = client.post("/api/v2/evaluations", json=_valid_payload())
        assert resp.status_code == 500
        assert resp.json()["error"]["code"] == "evaluation_graph_construction_failed"
        assert "SECRET_CONSTRUCTION_TOKEN" not in resp.text

    def test_graph_invocation_failure_returns_safe_500(self, tmp_path: Path):
        test_app = _demo_app(tmp_path)

        class _ExplodingOrch:
            async def run_evaluation(self, _payload):
                raise RuntimeError("AIza-SECRET-KEY-LEAK crash")

        test_app.dependency_overrides[get_two_phase_evaluation_orchestrator] = (
            lambda: _ExplodingOrch()
        )
        with TestClient(test_app) as client:
            resp = client.post("/api/v2/evaluations", json=_valid_payload())
        assert resp.status_code == 500
        assert resp.json()["error"]["code"] == "evaluation_request_failed"
        assert "AIza-SECRET" not in resp.text

    def test_missing_final_evaluation_returns_500_never_fabricates_success(self, tmp_path: Path):
        test_app = _demo_app(tmp_path)

        class _ExplodingComposer:
            def compose(self, _state):
                raise RuntimeError("composer failed")

        orch = LangGraphAgentOrchestrator(
            agent1_runner=_SyncStub(_agent1_output()),
            agent2_agent=_SyncStub(_agent2_output()),
            agent3_agent=_AsyncStub3(_agent3_output()),
            swot_agent=_FakeStrategic(kind="swot"),
            mvp_agent=_FakeStrategic(kind="mvp"),
            gtm_agent=_FakeStrategic(kind="gtm"),
            final_evaluation_composer=_ExplodingComposer(),
            topology="two_phase",
        )
        test_app.dependency_overrides[get_two_phase_evaluation_orchestrator] = lambda: orch
        with TestClient(test_app) as client:
            resp = client.post("/api/v2/evaluations", json=_valid_payload())
        assert resp.status_code == 500
        assert resp.json()["error"]["code"] == "final_evaluation_unavailable"

    def test_invalid_final_evaluation_type_returns_500(self, tmp_path: Path):
        test_app = _demo_app(tmp_path)

        class _WrongTypeComposer:
            def compose(self, _state):
                return SimpleNamespace(
                    execution_and_limitations=SimpleNamespace(composer_errors=[])
                )

        orch = LangGraphAgentOrchestrator(
            agent1_runner=_SyncStub(_agent1_output()),
            agent2_agent=_SyncStub(_agent2_output()),
            agent3_agent=_AsyncStub3(_agent3_output()),
            swot_agent=_FakeStrategic(kind="swot"),
            mvp_agent=_FakeStrategic(kind="mvp"),
            gtm_agent=_FakeStrategic(kind="gtm"),
            final_evaluation_composer=_WrongTypeComposer(),
            topology="two_phase",
        )
        test_app.dependency_overrides[get_two_phase_evaluation_orchestrator] = lambda: orch
        with TestClient(test_app) as client:
            resp = client.post("/api/v2/evaluations", json=_valid_payload())
        assert resp.status_code == 500
        assert resp.json()["error"]["code"] == "final_evaluation_invalid"

    def test_pre_expired_and_mid_execution_deadlines_preserve_diagnostics(self, tmp_path: Path):
        # 1. Pre-expired deadline -> 0 strategic calls, budget_exhausted recorded
        clock_ticks = iter([100.0] + [600.0] * 50)
        policy = GraphExecutionPolicy(workflow_timeout_seconds=360.0)
        swot_pre = _FakeStrategic(kind="swot")
        orch_pre = LangGraphAgentOrchestrator(
            agent1_runner=_SyncStub(_agent1_output()),
            agent2_agent=_SyncStub(_agent2_output()),
            agent3_agent=_AsyncStub3(_agent3_output()),
            swot_agent=swot_pre,
            mvp_agent=_FakeStrategic(kind="mvp"),
            gtm_agent=_FakeStrategic(kind="gtm"),
            policy=policy,
            clock=lambda: next(clock_ticks, 600.0),
            topology="two_phase",
        )
        app1 = _demo_app(tmp_path, "pre_exp.sqlite3")
        app1.dependency_overrides[get_two_phase_evaluation_orchestrator] = lambda: orch_pre
        with TestClient(app1) as client:
            r1 = client.post("/api/v2/evaluations", json=_valid_payload(run_id="run-pre-exp"))
        assert r1.status_code == 200
        b1 = r1.json()
        assert swot_pre.received_run_ids == []
        assert b1["metadata"]["overall_workflow_status"] == "failed"
        for node in (NODE_STRATEGIC_FANOUT, NODE_SWOT, NODE_MVP, NODE_GTM):
            assert node in b1["execution_and_limitations"]["timed_out_or_budget_exhausted_nodes"]

        # 2. Mid-execution SWOT timeout -> Phase 1 + MVP + GTM preserved
        short_policy = GraphExecutionPolicy(
            workflow_timeout_seconds=10.0,
            swot_timeout_seconds=0.05,
            mvp_timeout_seconds=5.0,
            gtm_timeout_seconds=5.0,
            min_node_budget_seconds=0.01,
        )
        orch_mid = LangGraphAgentOrchestrator(
            agent1_runner=_SyncStub(_agent1_output()),
            agent2_agent=_SyncStub(_agent2_output()),
            agent3_agent=_AsyncStub3(_agent3_output()),
            swot_agent=_FakeStrategic(kind="swot", delay=1.5),
            mvp_agent=_FakeStrategic(kind="mvp"),
            gtm_agent=_FakeStrategic(kind="gtm"),
            policy=short_policy,
            topology="two_phase",
        )
        app2 = _demo_app(tmp_path, "mid_exp.sqlite3")
        app2.dependency_overrides[get_two_phase_evaluation_orchestrator] = lambda: orch_mid
        with TestClient(app2) as client:
            r2 = client.post("/api/v2/evaluations", json=_valid_payload(run_id="run-mid-exp"))
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["swot_risk_assessment"]["availability"] == "failed"
        assert b2["mvp_recommendation"]["availability"] == "available"
        assert b2["gtm_strategy"]["availability"] == "available"

    def test_serialization_failure_returns_safe_500(self, tmp_path: Path, monkeypatch):
        test_app = _demo_app(tmp_path)
        orch = LangGraphAgentOrchestrator(
            agent1_runner=_SyncStub(_agent1_output()),
            agent2_agent=_SyncStub(_agent2_output()),
            agent3_agent=_AsyncStub3(_agent3_output()),
            swot_agent=_FakeStrategic(kind="swot"),
            mvp_agent=_FakeStrategic(kind="mvp"),
            gtm_agent=_FakeStrategic(kind="gtm"),
            topology="two_phase",
        )
        test_app.dependency_overrides[get_two_phase_evaluation_orchestrator] = lambda: orch

        def _broken_dump(self, *args: Any, **kwargs: Any):
            del self, args, kwargs
            raise TypeError("unserializable custom object")

        monkeypatch.setattr(FinalEvaluationResponse, "model_dump", _broken_dump)
        with TestClient(test_app) as client:
            resp = client.post("/api/v2/evaluations", json=_valid_payload())
        assert resp.status_code == 500
        assert resp.json()["error"]["code"] == "evaluation_serialization_failed"
        assert "unserializable custom object" not in resp.text

    @pytest.mark.asyncio
    async def test_cancellation_propagates_and_releases_live_run_slot(self, tmp_path: Path):
        live_cfg = ApplicationConfig(
            mode="live",
            gemini_api_key="test-key",
            gemini_model="gemini-2.5-flash",
            tavily_api_key="test-tavily",
            max_active_live_runs=1,
        )
        live_app = create_app(db_path=tmp_path / "cancel_live.sqlite3", config=live_cfg)
        orch = LangGraphAgentOrchestrator(
            agent1_runner=_SyncStub(_agent1_output()),
            agent2_agent=_SyncStub(_agent2_output()),
            agent3_agent=_AsyncStub3(_agent3_output(), delay=5.0),
            swot_agent=_FakeStrategic(kind="swot"),
            mvp_agent=_FakeStrategic(kind="mvp"),
            gtm_agent=_FakeStrategic(kind="gtm"),
            topology="two_phase",
        )
        live_app.dependency_overrides[get_two_phase_evaluation_orchestrator] = lambda: orch

        async with live_app.router.lifespan_context(live_app):
            transport = httpx.ASGITransport(app=live_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                task = asyncio.create_task(
                    client.post("/api/v2/evaluations", json=_valid_payload(run_id="cancel-1"))
                )
                await asyncio.sleep(0.05)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

            # Admission slot MUST be cleanly released after cancellation!
            assert live_app.state.active_live_orchestrations == 0


# ---------------------------------------------------------------------------
# 9.5 Provider Wiring & 9.6 Concurrency / Isolation Tests
# ---------------------------------------------------------------------------


class TestStep6ProviderWiringAndConcurrency:
    def test_app_scoped_live_providers_and_shared_llm_service_reused_without_duplication(
        self, tmp_path: Path, monkeypatch
    ):
        created_gemini: list[object] = []
        created_groq: list[object] = []

        class _FakeGeminiProvider:
            def __init__(self) -> None:
                created_gemini.append(self)

            def get_model(self) -> str:
                return "gemini-fake"

            def generate_json(self, *_a: Any, **_kw: Any) -> str:
                return "{}"

        class _FakeGroqProvider:
            def __init__(self) -> None:
                created_groq.append(self)

            def get_model(self) -> str:
                return "groq-fake"

            def generate_json(self, *_a: Any, **_kw: Any) -> str:
                return "{}"

        monkeypatch.setattr(main_mod, "GeminiProvider", _FakeGeminiProvider)
        monkeypatch.setattr(main_mod, "GroqProvider", _FakeGroqProvider)

        live_cfg = ApplicationConfig(
            mode="live",
            gemini_api_key="test-key",
            gemini_model="gemini-2.5-flash",
            tavily_api_key="test-tavily",
            max_active_live_runs=4,
        )
        live_app = create_app(db_path=tmp_path / "live_wiring.sqlite3", config=live_cfg)
        req = SimpleNamespace(app=live_app)

        g1 = get_gemini_provider(req)  # type: ignore[arg-type]
        g2 = get_gemini_provider(req)  # type: ignore[arg-type]
        q1 = get_groq_provider(req)  # type: ignore[arg-type]
        q2 = get_groq_provider(req)  # type: ignore[arg-type]
        s1 = get_shared_llm_service(req, get_llm_service(g1, q1))  # type: ignore[arg-type]
        s2 = get_shared_llm_service(req, get_llm_service(g2, q2))  # type: ignore[arg-type]

        # Single app-scoped wrappers & service reused across calls — zero duplicates!
        assert len(created_gemini) == 1
        assert len(created_groq) == 1
        assert g1 is g2
        assert q1 is q2
        assert s1 is s2
        assert isinstance(g1, BoundedStructuredLLMProvider)
        assert isinstance(q1, BoundedStructuredLLMProvider)
        assert g1.budget is live_app.state.llm_concurrency_budget
        assert q1.budget is live_app.state.llm_concurrency_budget

    @pytest.mark.asyncio
    async def test_live_mode_end_to_end_and_concurrent_requests_share_budget_and_isolate_state(
        self, tmp_path: Path, monkeypatch
    ):
        live_cfg = ApplicationConfig(
            mode="live",
            gemini_api_key="test-key",
            gemini_model="gemini-2.5-flash",
            tavily_api_key="test-tavily",
            max_active_live_runs=4,
            max_concurrent_gemini_calls=2,
            max_concurrent_groq_calls=1,
        )
        live_app = create_app(db_path=tmp_path / "live_concurrent.sqlite3", config=live_cfg)
        budget: LLMConcurrencyBudget = live_app.state.llm_concurrency_budget

        gemini_stub = _CountingSyncLLM("gemini", hold_seconds=0.04)
        groq_stub = _CountingSyncLLM("groq")
        shared_service = LLMFallbackService(
            primary_provider=gemini_stub,
            fallback_provider=groq_stub,
            enable_fallback=True,
            llm_budget=budget,
        )

        # Fake Agent 3 LLM provider to avoid any real network client creation
        class _FakeCompLLM:
            def __init__(self, _cfg: Any) -> None:
                pass

            async def analyze(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
                return {"competitors": [], "gap_analysis": [], "summary": "offline"}

            async def aclose(self) -> None:
                return None

        monkeypatch.setattr(
            "app.providers.llm.competitor_analysis.GeminiCompetitorAnalysisProvider",
            _FakeCompLLM,
        )

        live_app.dependency_overrides[get_agent1_runner] = lambda: _SyncStub(_agent1_output())
        live_app.dependency_overrides[get_market_analysis_agent] = lambda: _SyncStub(
            _agent2_output()
        )
        live_app.dependency_overrides[get_shared_llm_service] = lambda: shared_service

        # Replace app search provider with offline stub so Agent 3 stays 100% offline
        class _OfflineSearch:
            async def search(self, query: str, **_kw: Any):
                del query
                return []

            async def aclose(self) -> None:
                return None

        live_app.state.pipeline_runner.provider = _OfflineSearch()

        async with live_app.router.lifespan_context(live_app):
            transport = httpx.ASGITransport(app=live_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r1, r2 = await asyncio.gather(
                    client.post("/api/v2/evaluations", json=_valid_payload(run_id="conc-run-A")),
                    client.post("/api/v2/evaluations", json=_valid_payload(run_id="conc-run-B")),
                )

        assert r1.status_code == 200
        assert r2.status_code == 200
        b1, b2 = r1.json(), r2.json()
        assert b1["metadata"]["run_id"] == "conc-run-A"
        assert b2["metadata"]["run_id"] == "conc-run-B"
        assert b1["metadata"]["evaluation_id"] == "eval:conc-run-A"
        assert b2["metadata"]["evaluation_id"] == "eval:conc-run-B"
        # Both requests shared ONE app-scoped Gemini budget (max 2 concurrent) -> 3 + 3 = 6 calls!
        assert gemini_stub.calls == 6
        assert gemini_stub.peak_active <= 2
        snap = budget.snapshot()
        assert snap["gemini"]["peak_active_calls"] <= 2
        assert snap["gemini"]["active_calls"] == 0
        assert live_app.state.active_live_orchestrations == 0

    @pytest.mark.asyncio
    async def test_cancelling_one_concurrent_request_does_not_corrupt_sibling_request(
        self, tmp_path: Path
    ):
        test_app = _demo_app(tmp_path, "cancel_isolation.sqlite3")

        def _make_orch():
            # Slow only for cancel-target run_id via custom agent3
            class _SelectiveAgent3:
                async def run(self, idea: str, **_kw: Any):
                    if "CANCEL_ME" in idea:
                        await asyncio.sleep(5.0)
                    return _agent3_output()

            return LangGraphAgentOrchestrator(
                agent1_runner=_SyncStub(_agent1_output()),
                agent2_agent=_SyncStub(_agent2_output()),
                agent3_agent=_SelectiveAgent3(),
                swot_agent=_FakeStrategic(kind="swot"),
                mvp_agent=_FakeStrategic(kind="mvp"),
                gtm_agent=_FakeStrategic(kind="gtm"),
                topology="two_phase",
            )

        test_app.dependency_overrides[get_two_phase_evaluation_orchestrator] = _make_orch

        async with test_app.router.lifespan_context(test_app):
            transport = httpx.ASGITransport(app=test_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                cancel_task = asyncio.create_task(
                    client.post(
                        "/api/v2/evaluations",
                        json=_valid_payload(
                            run_id="req-to-cancel",
                            idea="CANCEL_ME startup idea for independent retail inventory testing.",
                        ),
                    )
                )
                ok_task = asyncio.create_task(
                    client.post(
                        "/api/v2/evaluations",
                        json=_valid_payload(run_id="req-must-succeed"),
                    )
                )
                await asyncio.sleep(0.05)
                cancel_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await cancel_task
                ok_resp = await ok_task

        assert ok_resp.status_code == 200
        assert ok_resp.json()["metadata"]["run_id"] == "req-must-succeed"
        assert ok_resp.json()["metadata"]["overall_workflow_status"] in ("succeeded", "partial")


# ---------------------------------------------------------------------------
# 9.7 Backward Compatibility of Existing Production Endpoint
# ---------------------------------------------------------------------------


class TestStep6BackwardCompatibility:
    def test_v1_orchestrator_endpoint_unchanged_alongside_v2_evaluations(self, tmp_path: Path):
        test_app = _demo_app(tmp_path)
        with TestClient(test_app) as client:
            r_v1 = client.post(
                "/api/v1/orchestrator/run",
                json=_valid_payload(run_id="v1-compat-run"),
            )
            r_v2 = client.post(
                "/api/v2/evaluations",
                json=_valid_payload(run_id="v2-new-run"),
            )

        assert r_v1.status_code == 200
        b1 = r_v1.json()
        # Exact existing Phase 1 OrchestrationResponse contract preserved
        assert set(b1.keys()) == {
            "run_id",
            "submission",
            "agent1",
            "agent2",
            "agent3",
            "overall_status",
        }
        assert b1["run_id"] == "v1-compat-run"
        assert b1["overall_status"] == "succeeded"

        assert r_v2.status_code == 200
        b2 = r_v2.json()
        assert b2["metadata"]["run_id"] == "v2-new-run"
        assert "swot_risk_assessment" in b2
        assert "mvp_recommendation" in b2
        assert "gtm_strategy" in b2
        assert "cross_agent_consistency" in b2
        assert "evidence_and_confidence" in b2
