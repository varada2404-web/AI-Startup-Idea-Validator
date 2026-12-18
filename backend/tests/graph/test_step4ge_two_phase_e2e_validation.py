"""Step 4G-E — Comprehensive End-to-End Validation of the Two-Phase LangGraph Workflow.

Validates the compiled `build_two_phase_graph()` state graph across:
- Phase B: Full Phase 1, Phase 2, and execution-metadata state inspection
  (including concrete response model preservation such as MVP `could_have`).
- Phase C: All 10 required end-to-end scenarios (complete success, partial Phase 1,
  individual Phase 1 failures, individual Phase 2 failures, 2/3 and 3/3 Phase 2
  failures, insufficient evidence, 3 deadline-expiry timings, Phase 1 and Phase 2
  cancellation with permit release, repeated sequential invocations on the same
  compiled graph, and concurrent invocations sharing one LLMConcurrencyBudget).
- Phase D: Real SWOT, MVP, and GTM agents in DEMO mode (verifying shared input
  identity and zero external/web calls) plus LIVE dependency wiring with fake
  providers verifying shared `LLMFallbackService` and Gemini/Groq concurrency limits.
- Phase E: Strict single-writer isolation, single-execution native barriers,
  deadline immutability, and zero accidental Phase 2 retries.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

import app.graph.nodes as phase1_nodes_mod
import app.graph.phase2_nodes as phase2_nodes_mod
from app.agents.competitor_analysis.schemas import (
    CompetitorReport,
    CompetitorSearchStatus,
    EvidenceSource,
    SourceOccurrence,
)
from app.agents.gtm_strategy.agent import GTMStrategyAgent
from app.agents.gtm_strategy.schemas import GTMExecutionMetadata, GTMStrategyResponse
from app.agents.market_analysis.schemas import (
    MarketAnalysisResponse,
    MarketAnalysisStatus,
    MarketOverview,
)
from app.agents.mvp_recommendation.agent import MVPRecommendationAgent
from app.agents.mvp_recommendation.schemas import (
    MVPExecutionMetadata,
    MVPFeatureSpec,
    MVPRecommendationResponse,
)
from app.agents.orchestrator.schemas import (
    AgentName,
    AgentStatus,
    OrchestrationResponse,
    OrchestrationStatus,
    StartupSubmission,
)
from app.agents.swot_risk.agent import SWOTRiskAgent
from app.agents.swot_risk.schemas import SWOTExecutionMetadata, SWOTRiskAnalysisResponse
from app.graph.builder import build_two_phase_graph
from app.graph.context import NODE_PREPARE_CONTEXT
from app.graph.contracts import AggregatedResearchBundle, SharedInputContext
from app.graph.phase2_contracts import Phase2ResearchInput
from app.graph.policies import GraphExecutionPolicy
from app.graph.routing import (
    NODE_AGENT1,
    NODE_AGENT2,
    NODE_AGENT3,
    NODE_GTM,
    NODE_MVP,
    NODE_RESEARCH_JOIN,
    NODE_STRATEGIC_FANOUT,
    NODE_STRATEGIC_JOIN,
    NODE_SWOT,
)
from app.graph.state import StrategicStatus, create_initial_state
from app.providers.gemini import GeminiUnavailableError
from app.providers.llm_budget import BoundedStructuredLLMProvider, LLMConcurrencyBudget
from app.providers.llm_router import LLMFallbackService
from app.schemas.agent1 import Agent1OverallStatus, Agent1RunResponse
from app.schemas.evidence import EvidencePackage
from app.schemas.idea import IdeaBrief

# ---------------------------------------------------------------------------
# Offline Fixtures & Deterministic Doubles
# ---------------------------------------------------------------------------


def _submission(run_id: str = "run-4ge-001", idea_suffix: str = "") -> StartupSubmission:
    return StartupSubmission(
        run_id=run_id,
        idea=(
            "AI-assisted inventory forecasting app for independent retail shops in India"
            f"{idea_suffix}."
        ),
        target_geography="India",
        target_customer="Independent retail shop owners",
    )


def _agent1_output(
    status_val: Agent1OverallStatus = Agent1OverallStatus.SUCCESS,
) -> Agent1RunResponse:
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
        execution_metadata=SimpleNamespace(overall_status=status_val),
    )


def _agent2_output(
    status_val: MarketAnalysisStatus = MarketAnalysisStatus.COMPLETED,
) -> MarketAnalysisResponse:
    return MarketAnalysisResponse.model_construct(
        status=status_val,
        market_overview=MarketOverview(
            industry="Retail technology",
            sub_industry="Inventory software",
            business_model="B2B SaaS",
            target_geography=["India"],
            target_customer_segments=["Independent retail shop owners"],
        ),
        evidence=[],
    )


def _agent3_output(
    *,
    with_source: bool = True,
    evidence_status: str = "partial",
    search_status: CompetitorSearchStatus = CompetitorSearchStatus.SUCCEEDED,
) -> CompetitorReport:
    sources = (
        [
            EvidenceSource(
                source_id="src_1",
                url="https://example.com/india-retail-digitization",
                title="India retail digitization overview",
                query="retail inventory india",
                category="direct_competitors",
                text="Independent retail shops adopt mobile billing and reorder tooling.",
                occurrences=[
                    SourceOccurrence(
                        query="retail inventory india",
                        category="direct_competitors",
                    )
                ],
            )
        ]
        if with_source
        else []
    )
    return CompetitorReport(
        idea="AI-assisted inventory forecasting app for independent retail shops in India.",
        competitors=[],
        summary="Verified competitor search evidence." if with_source else "No usable sources.",
        search_queries_used=["retail inventory india"],
        sources=sources,
        evidence_status=evidence_status,  # type: ignore[arg-type]
        search_status=search_status,
    )


def _strategic_response(
    kind: str,
    exec_status: str = "succeeded",
    *,
    summary_tag: str = "",
    error_code: str | None = None,
):
    status_map = {
        "succeeded": ("completed", "medium", f"Grounded summary{summary_tag}."),
        "partial": ("partial", "low", f"Partial summary{summary_tag}."),
        "insufficient_evidence": ("insufficient_evidence", "insufficient", None),
        "failed": ("unavailable", "insufficient", None),
    }
    analysis_status, confidence, summary = status_map[exec_status]
    missing = ["No usable research evidence."] if exec_status == "insufficient_evidence" else []
    limitations = ["Provider failure."] if exec_status == "failed" else []

    if kind == "swot":
        return SWOTRiskAnalysisResponse(
            execution_status=exec_status,  # type: ignore[arg-type]
            status=analysis_status,  # type: ignore[arg-type]
            summary=summary,
            confidence=confidence,  # type: ignore[arg-type]
            missing_information=missing,
            limitations=limitations,
            execution_metadata=SWOTExecutionMetadata(
                mode="demo",
                error_code=error_code,
                grounding_passed=exec_status in ("succeeded", "insufficient_evidence"),
            ),
        )
    if kind == "mvp":
        features = (
            [
                MVPFeatureSpec(
                    feature_id="feat_csv",
                    name="CSV sales export",
                    description="Optional offline export for shopkeepers.",
                    user_problem_addressed="Offline ledger backup",
                    priority="could_have",
                    rationale="Secondary workflow aid.",
                    epistemic_type="assumption_or_hypothesis",
                    confidence="low",
                )
            ]
            if exec_status in ("succeeded", "partial")
            else []
        )
        return MVPRecommendationResponse(
            execution_status=exec_status,  # type: ignore[arg-type]
            status=analysis_status,  # type: ignore[arg-type]
            summary=summary,
            confidence=confidence,  # type: ignore[arg-type]
            core_features=features,
            missing_information=missing,
            limitations=limitations,
            execution_metadata=MVPExecutionMetadata(
                mode="demo",
                error_code=error_code,
                grounding_passed=exec_status in ("succeeded", "insufficient_evidence"),
            ),
        )
    return GTMStrategyResponse(
        execution_status=exec_status,  # type: ignore[arg-type]
        status=analysis_status,  # type: ignore[arg-type]
        summary=summary,
        confidence=confidence,  # type: ignore[arg-type]
        missing_information=missing,
        limitations=limitations,
        execution_metadata=GTMExecutionMetadata(
            mode="demo",
            error_code=error_code,
            grounding_passed=exec_status in ("succeeded", "insufficient_evidence"),
        ),
    )


class _SyncPhase1Double:
    def __init__(self, outcome: Any, *, delay_seconds: float = 0.0, on_run: Any = None) -> None:
        self._outcome = outcome
        self._delay_seconds = delay_seconds
        self._on_run = on_run
        self.calls: list[Any] = []

    def run(self, arg: Any, **_kwargs: Any) -> Any:
        self.calls.append(arg)
        if self._on_run is not None:
            self._on_run(arg)
        if self._delay_seconds > 0:
            time.sleep(self._delay_seconds)
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return self._outcome


class _AsyncAgent3Double:
    def __init__(self, outcome: Any, *, delay_seconds: float = 0.0, on_run: Any = None) -> None:
        self._outcome = outcome
        self._delay_seconds = delay_seconds
        self._on_run = on_run
        self.calls: list[dict[str, Any]] = []

    async def run(
        self,
        idea: str,
        *,
        context: Any = None,
        target_geography: str | None = None,
        target_customer: str | None = None,
    ) -> CompetitorReport:
        call = {
            "idea": idea,
            "context": context,
            "target_geography": target_geography,
            "target_customer": target_customer,
        }
        self.calls.append(call)
        if self._on_run is not None:
            res = self._on_run(call)
            if asyncio.iscoroutine(res):
                await res
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return self._outcome


class _FakeStrategicAgent:
    def __init__(
        self,
        *,
        response: Any = None,
        response_factory: Any = None,
        error: BaseException | None = None,
        delay_seconds: float = 0.0,
        barrier: asyncio.Barrier | None = None,
        started_event: asyncio.Event | None = None,
        mode: str = "demo",
    ) -> None:
        self.mode = mode
        self._response = response
        self._response_factory = response_factory
        self._error = error
        self._delay_seconds = delay_seconds
        self._barrier = barrier
        self._started_event = started_event
        self.received_inputs: list[Phase2ResearchInput] = []

    async def arun(self, research_input: Phase2ResearchInput) -> Any:
        self.received_inputs.append(research_input)
        if self._started_event is not None:
            self._started_event.set()
        if self._barrier is not None:
            await self._barrier.wait()
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        if self._error is not None:
            raise self._error
        if self._response_factory is not None:
            return self._response_factory(research_input)
        return self._response


class _ControllableSyncLLM:
    """Thread-safe StructuredLLMProvider double supporting fallback, hold, and gates."""

    def __init__(
        self,
        provider_name: str,
        *,
        hold_seconds: float = 0.0,
        fail_with: Exception | None = None,
        entered_event: threading.Event | None = None,
        release_event: threading.Event | None = None,
    ) -> None:
        self.provider_name = provider_name
        self._hold_seconds = hold_seconds
        self._fail_with = fail_with
        self._entered_event = entered_event
        self._release_event = release_event
        self._lock = threading.Lock()
        self.calls = 0
        self.active = 0
        self.peak_active = 0

    def get_model(self) -> str:
        return f"{self.provider_name}-e2e-model"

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
        if self._entered_event is not None:
            self._entered_event.set()
        try:
            if self._release_event is not None:
                self._release_event.wait(timeout=5.0)
            if self._hold_seconds > 0:
                time.sleep(self._hold_seconds)
            if self._fail_with is not None:
                raise self._fail_with
            return json.dumps({"status": "insufficient_evidence", "confidence": "insufficient"})
        finally:
            with self._lock:
                self.active -= 1


def _ok_phase1():
    return (
        _SyncPhase1Double(_agent1_output()),
        _SyncPhase1Double(_agent2_output()),
        _AsyncAgent3Double(_agent3_output(with_source=True)),
    )


def _ok_phase2():
    return (
        _FakeStrategicAgent(response=_strategic_response("swot", "succeeded")),
        _FakeStrategicAgent(response=_strategic_response("mvp", "succeeded")),
        _FakeStrategicAgent(response=_strategic_response("gtm", "succeeded")),
    )


# ---------------------------------------------------------------------------
# Phase B, C & E: Core 10 End-to-End Scenarios on Compiled Two-Phase Graph
# ---------------------------------------------------------------------------


class TestStep4GECompiledTwoPhaseEndToEnd:
    @pytest.mark.asyncio
    async def test_scenario_1_complete_success_full_state_barriers_and_concrete_models(
        self, monkeypatch
    ):
        """Scenario 1 + Phase B + Phase E: all 6 succeed, both barriers run once, full state."""
        barrier_counts = {"research_join": 0, "strategic_fanout": 0, "strategic_join": 0}
        real_rj = phase1_nodes_mod.make_research_join_node
        real_sf = phase2_nodes_mod.make_strategic_fanout_node
        real_sj = phase2_nodes_mod.make_strategic_join_node

        def _wrap_rj(**kw: Any):
            fn = real_rj(**kw)

            async def _inner(st):
                barrier_counts["research_join"] += 1
                return await fn(st)

            return _inner

        def _wrap_sf(**kw: Any):
            fn = real_sf(**kw)

            async def _inner(st):
                barrier_counts["strategic_fanout"] += 1
                return await fn(st)

            return _inner

        def _wrap_sj(**kw: Any):
            fn = real_sj(**kw)

            async def _inner(st):
                barrier_counts["strategic_join"] += 1
                return await fn(st)

            return _inner

        monkeypatch.setattr("app.graph.builder.make_research_join_node", _wrap_rj)
        monkeypatch.setattr(phase2_nodes_mod, "make_strategic_fanout_node", _wrap_sf)
        monkeypatch.setattr(phase2_nodes_mod, "make_strategic_join_node", _wrap_sj)

        # Real barrier ensures all 3 strategic branches overlap before strategic_join fires.
        p2_barrier = asyncio.Barrier(3)
        a1, a2, a3 = _ok_phase1()
        swot = _FakeStrategicAgent(
            response=_strategic_response("swot", "succeeded"), barrier=p2_barrier
        )
        mvp = _FakeStrategicAgent(
            response=_strategic_response("mvp", "succeeded"), barrier=p2_barrier
        )
        gtm = _FakeStrategicAgent(
            response=_strategic_response("gtm", "succeeded"), barrier=p2_barrier
        )

        graph = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            swot_agent=swot,
            mvp_agent=mvp,
            gtm_agent=gtm,
        )
        sub = _submission("run-sc1")
        final = await graph.ainvoke(create_initial_state(sub))

        # Phase 1 state contract
        assert final["submission"] == sub
        assert isinstance(final["shared_context"], SharedInputContext)
        assert final["agent1_status"] == AgentStatus.SUCCEEDED
        assert final["agent2_status"] == AgentStatus.SUCCEEDED
        assert final["agent3_status"] == AgentStatus.SUCCEEDED
        assert final["agent1_output"] is not None
        assert final["agent2_output"] is not None
        assert final["agent3_output"] is not None
        assert isinstance(final["aggregated_research"], AggregatedResearchBundle)
        assert final["overall_status"] == OrchestrationStatus.SUCCEEDED
        assert isinstance(final["response"], OrchestrationResponse)

        # Phase 2 state contract & concrete model preservation
        shared_input = final["phase2_research_input"]
        assert isinstance(shared_input, Phase2ResearchInput)
        assert swot.received_inputs[0] is shared_input
        assert mvp.received_inputs[0] is shared_input
        assert gtm.received_inputs[0] is shared_input
        assert final["swot_status"] == AgentStatus.SUCCEEDED
        assert final["mvp_status"] == AgentStatus.SUCCEEDED
        assert final["gtm_status"] == AgentStatus.SUCCEEDED
        assert isinstance(final["swot_output"], SWOTRiskAnalysisResponse)
        assert isinstance(final["mvp_output"], MVPRecommendationResponse)
        assert isinstance(final["gtm_output"], GTMStrategyResponse)
        assert final["mvp_output"].core_features[0].priority == "could_have"
        assert final["swot_errors"] == []
        assert final["mvp_errors"] == []
        assert final["gtm_errors"] == []
        assert final["strategic_status"] == StrategicStatus.SUCCEEDED

        # Execution metadata & exact barrier counts
        assert barrier_counts == {"research_join": 1, "strategic_fanout": 1, "strategic_join": 1}
        for node_name in (
            NODE_PREPARE_CONTEXT,
            NODE_AGENT1,
            NODE_AGENT2,
            NODE_AGENT3,
            NODE_RESEARCH_JOIN,
            NODE_STRATEGIC_FANOUT,
            NODE_SWOT,
            NODE_MVP,
            NODE_GTM,
            NODE_STRATEGIC_JOIN,
        ):
            assert node_name in final["node_timings_ms"]
        for agent_node in (NODE_AGENT1, NODE_AGENT2, NODE_AGENT3, NODE_SWOT, NODE_MVP, NODE_GTM):
            assert final["node_attempts"][agent_node] == 1
            assert final["node_retries"][agent_node]["retries"] == 0
        assert final["budget_exhausted_nodes"] == []

    @pytest.mark.asyncio
    async def test_scenario_2_partial_phase1_success_flows_to_phase2(self):
        """Scenario 2: Agent 1 fails, Agent 2 & 3 succeed, Phase 2 consumes preserved research."""
        a1 = _SyncPhase1Double(RuntimeError("agent1 failure"))
        a2 = _SyncPhase1Double(_agent2_output(MarketAnalysisStatus.PARTIAL))
        a3 = _AsyncAgent3Double(_agent3_output(with_source=True, evidence_status="partial"))
        swot, mvp, gtm = _ok_phase2()

        graph = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            swot_agent=swot,
            mvp_agent=mvp,
            gtm_agent=gtm,
        )
        final = await graph.ainvoke(create_initial_state(_submission("run-sc2")))

        assert final["overall_status"] == OrchestrationStatus.PARTIAL
        assert final["agent1_status"] == AgentStatus.FAILED
        assert final["agent2_status"] == AgentStatus.SUCCEEDED
        assert final["agent3_status"] == AgentStatus.SUCCEEDED
        assert final["aggregated_research"] is not None
        assert final["aggregated_research"].canonical_sources
        assert final["aggregated_research"].evidence_quality_summary.overall_sufficiency == (
            "partial"
        )
        assert final["aggregated_research"].summary.usable_for_strategic_analysis is True
        assert final["phase2_research_input"] is not None
        assert final["strategic_status"] == StrategicStatus.SUCCEEDED
        assert swot.received_inputs[0] is mvp.received_inputs[0] is gtm.received_inputs[0]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failing_agent", ["agent1", "agent2", "agent3"])
    async def test_scenario_3_individual_phase1_failures_preserve_siblings(
        self, failing_agent: str
    ):
        """Scenario 3: Each Phase 1 agent failing independently never erases siblings."""
        a1 = _SyncPhase1Double(
            RuntimeError("a1 err") if failing_agent == "agent1" else _agent1_output()
        )
        a2 = _SyncPhase1Double(
            RuntimeError("a2 err") if failing_agent == "agent2" else _agent2_output()
        )
        a3 = _AsyncAgent3Double(
            RuntimeError("a3 err")
            if failing_agent == "agent3"
            else _agent3_output(with_source=True)
        )
        swot, mvp, gtm = _ok_phase2()

        graph = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            swot_agent=swot,
            mvp_agent=mvp,
            gtm_agent=gtm,
        )
        final = await graph.ainvoke(create_initial_state(_submission(f"run-sc3-{failing_agent}")))

        assert final["overall_status"] == OrchestrationStatus.PARTIAL
        for name in ("agent1", "agent2", "agent3"):
            if name == failing_agent:
                assert final[f"{name}_status"] == AgentStatus.FAILED
                assert final[f"{name}_output"] is None
            else:
                assert final[f"{name}_status"] == AgentStatus.SUCCEEDED
                assert final[f"{name}_output"] is not None
        assert final["aggregated_research"] is not None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "failing_prefix,expected_agent_name,failing_node",
        [
            ("swot", AgentName.SWOT_RISK, NODE_SWOT),
            ("mvp", AgentName.MVP_RECOMMENDATION, NODE_MVP),
            ("gtm", AgentName.GTM_STRATEGY, NODE_GTM),
        ],
    )
    async def test_scenario_4_individual_phase2_failures_preserve_siblings_no_retries(
        self, failing_prefix: str, expected_agent_name: AgentName, failing_node: str
    ):
        """Scenario 4: SWOT, MVP, and GTM failing independently preserve sibling outputs."""
        a1, a2, a3 = _ok_phase1()
        swot = _FakeStrategicAgent(
            error=RuntimeError("swot secret token") if failing_prefix == "swot" else None,
            response=_strategic_response("swot", "succeeded"),
        )
        mvp = _FakeStrategicAgent(
            error=RuntimeError("mvp secret token") if failing_prefix == "mvp" else None,
            response=_strategic_response("mvp", "succeeded"),
        )
        gtm = _FakeStrategicAgent(
            error=RuntimeError("gtm secret token") if failing_prefix == "gtm" else None,
            response=_strategic_response("gtm", "succeeded"),
        )

        graph = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            swot_agent=swot,
            mvp_agent=mvp,
            gtm_agent=gtm,
        )
        final = await graph.ainvoke(create_initial_state(_submission(f"run-sc4-{failing_prefix}")))

        assert final["overall_status"] == OrchestrationStatus.SUCCEEDED
        assert final["strategic_status"] == StrategicStatus.PARTIAL
        assert final[f"{failing_prefix}_status"] == AgentStatus.FAILED
        assert final[f"{failing_prefix}_output"] is None
        assert final[f"{failing_prefix}_errors"][0].agent == expected_agent_name
        assert "secret token" not in final[f"{failing_prefix}_errors"][0].message
        # Zero retries at Phase 2 graph layer!
        assert final["node_attempts"][failing_node] == 1
        assert final["node_retries"][failing_node]["retries"] == 0

        for sibling in ("swot", "mvp", "gtm"):
            if sibling != failing_prefix:
                assert final[f"{sibling}_status"] == AgentStatus.SUCCEEDED
                assert final[f"{sibling}_output"] is not None

    @pytest.mark.asyncio
    async def test_scenario_5_two_and_all_three_phase2_failures(self):
        """Scenario 5: 2/3 Phase 2 failures -> PARTIAL; 3/3 Phase 2 failures -> FAILED."""
        # 5a: Two fail (SWOT + GTM), MVP survives with concrete `could_have` feature
        a1, a2, a3 = _ok_phase1()
        g_two = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            swot_agent=_FakeStrategicAgent(error=RuntimeError("swot down")),
            mvp_agent=_FakeStrategicAgent(response=_strategic_response("mvp", "succeeded")),
            gtm_agent=_FakeStrategicAgent(
                response=_strategic_response("gtm", "failed", error_code="llm_provider_failed")
            ),
        )
        out_two = await g_two.ainvoke(create_initial_state(_submission("run-sc5-two")))
        assert out_two["overall_status"] == OrchestrationStatus.SUCCEEDED
        assert out_two["strategic_status"] == StrategicStatus.PARTIAL
        assert out_two["swot_status"] == AgentStatus.FAILED
        assert out_two["gtm_status"] == AgentStatus.FAILED
        assert out_two["gtm_output"].execution_status == "failed"
        assert out_two["mvp_status"] == AgentStatus.SUCCEEDED
        assert out_two["mvp_output"].core_features[0].priority == "could_have"

        # 5b: All three fail -> FAILED, Phase 1 completely intact
        a1b, a2b, a3b = _ok_phase1()
        g_all = build_two_phase_graph(
            agent1_runner=a1b,
            agent2_agent=a2b,
            agent3_agent=a3b,
            swot_agent=_FakeStrategicAgent(error=RuntimeError("swot err")),
            mvp_agent=_FakeStrategicAgent(error=RuntimeError("mvp err")),
            gtm_agent=_FakeStrategicAgent(error=RuntimeError("gtm err")),
        )
        out_all = await g_all.ainvoke(create_initial_state(_submission("run-sc5-all")))
        assert out_all["overall_status"] == OrchestrationStatus.SUCCEEDED
        assert out_all["response"] is not None
        assert out_all["aggregated_research"] is not None
        assert out_all["strategic_status"] == StrategicStatus.FAILED
        assert out_all["swot_status"] == AgentStatus.FAILED
        assert out_all["mvp_status"] == AgentStatus.FAILED
        assert out_all["gtm_status"] == AgentStatus.FAILED

    @pytest.mark.asyncio
    async def test_scenario_6_insufficient_evidence_makes_zero_strategic_llm_calls(self):
        """Scenario 6: No usable Phase 1 evidence -> typed INSUFFICIENT_EVIDENCE, 0 LLM calls."""
        a1 = _SyncPhase1Double(RuntimeError("no results"))
        a2 = _SyncPhase1Double(RuntimeError("no market data"))
        a3 = _AsyncAgent3Double(_agent3_output(with_source=False, evidence_status="insufficient"))
        spy_llm = _ControllableSyncLLM("gemini")
        shared_budget = LLMConcurrencyBudget(gemini_max_concurrent=2, groq_max_concurrent=1)
        llm_service = LLMFallbackService(
            primary_provider=spy_llm,
            enable_fallback=False,
            llm_budget=shared_budget,
        )

        graph = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            strategic_mode="live",
            strategic_llm_service=llm_service,
        )
        final = await graph.ainvoke(create_initial_state(_submission("run-sc6")))

        assert spy_llm.calls == 0
        assert shared_budget.snapshot()["gemini"]["total_acquisitions"] == 0
        assert final["strategic_status"] == StrategicStatus.INSUFFICIENT_EVIDENCE
        assert final["swot_status"] == AgentStatus.SKIPPED
        assert final["mvp_status"] == AgentStatus.SKIPPED
        assert final["gtm_status"] == AgentStatus.SKIPPED
        assert isinstance(final["swot_output"], SWOTRiskAnalysisResponse)
        assert isinstance(final["mvp_output"], MVPRecommendationResponse)
        assert isinstance(final["gtm_output"], GTMStrategyResponse)
        assert final["swot_output"].execution_status == "insufficient_evidence"
        assert final["mvp_output"].execution_status == "insufficient_evidence"
        assert final["gtm_output"].execution_status == "insufficient_evidence"
        assert final["node_attempts"][NODE_SWOT] == 0
        assert final["node_attempts"][NODE_MVP] == 0
        assert final["node_attempts"][NODE_GTM] == 0

    @pytest.mark.asyncio
    async def test_scenario_7_deadline_expiry_before_between_and_during_phase2(self):
        """Scenario 7: Expired before graph, between phases, and mid-strategic-node execution."""
        policy = GraphExecutionPolicy(workflow_timeout_seconds=360.0)

        # 7a: Deadline already expired BEFORE graph starts (now=600 > deadline=460)
        a1_a, a2_a, a3_a = _ok_phase1()
        swot_a, mvp_a, gtm_a = _ok_phase2()
        g_pre = build_two_phase_graph(
            agent1_runner=a1_a,
            agent2_agent=a2_a,
            agent3_agent=a3_a,
            swot_agent=swot_a,
            mvp_agent=mvp_a,
            gtm_agent=gtm_a,
            policy=policy,
            clock=lambda: 600.0,
        )
        init_pre = create_initial_state(_submission("run-sc7a"), policy=policy, now=100.0)
        out_pre = await g_pre.ainvoke(init_pre)

        assert out_pre["workflow_deadline_monotonic"] == 460.0
        assert len(a1_a.calls) == 0
        assert len(a2_a.calls) == 0
        assert len(a3_a.calls) == 0
        assert len(swot_a.received_inputs) == 0
        assert len(mvp_a.received_inputs) == 0
        assert len(gtm_a.received_inputs) == 0
        assert out_pre["overall_status"] == OrchestrationStatus.FAILED
        # Must report timeout/FAILED with budget exhaustion, NOT insufficient_evidence!
        assert out_pre["strategic_status"] == StrategicStatus.FAILED
        assert out_pre["swot_status"] == AgentStatus.FAILED
        assert out_pre["mvp_status"] == AgentStatus.FAILED
        assert out_pre["gtm_status"] == AgentStatus.FAILED
        for exhausted in (
            NODE_AGENT1,
            NODE_AGENT2,
            NODE_AGENT3,
            NODE_STRATEGIC_FANOUT,
            NODE_SWOT,
            NODE_MVP,
            NODE_GTM,
        ):
            assert exhausted in out_pre["budget_exhausted_nodes"]
            if exhausted != NODE_STRATEGIC_FANOUT:
                assert out_pre["node_attempts"][exhausted] == 0

        # 7b: Deadline expires BETWEEN Phase 1 and Phase 2
        clock_b = {"now": 100.0}

        def _expire_after_p1(_call: Any) -> None:
            clock_b["now"] = 500.0

        a1_b = _SyncPhase1Double(_agent1_output())
        a2_b = _SyncPhase1Double(_agent2_output())
        a3_b = _AsyncAgent3Double(_agent3_output(with_source=True), on_run=_expire_after_p1)
        swot_b, mvp_b, gtm_b = _ok_phase2()
        g_mid = build_two_phase_graph(
            agent1_runner=a1_b,
            agent2_agent=a2_b,
            agent3_agent=a3_b,
            swot_agent=swot_b,
            mvp_agent=mvp_b,
            gtm_agent=gtm_b,
            policy=policy,
            clock=lambda: clock_b["now"],
        )
        out_mid = await g_mid.ainvoke(
            create_initial_state(_submission("run-sc7b"), policy=policy, now=100.0)
        )
        assert out_mid["workflow_deadline_monotonic"] == 460.0
        assert out_mid["overall_status"] == OrchestrationStatus.SUCCEEDED
        assert out_mid["strategic_status"] == StrategicStatus.FAILED
        assert len(swot_b.received_inputs) == 0
        assert len(mvp_b.received_inputs) == 0
        assert len(gtm_b.received_inputs) == 0

        # 7c: Deadline expires WHILE one strategic node (SWOT) is executing; MVP/GTM finish
        short_policy = GraphExecutionPolicy(
            workflow_timeout_seconds=10.0,
            swot_timeout_seconds=0.05,
            mvp_timeout_seconds=5.0,
            gtm_timeout_seconds=5.0,
            min_node_budget_seconds=0.01,
        )
        a1_c, a2_c, a3_c = _ok_phase1()
        swot_slow = _FakeStrategicAgent(
            response=_strategic_response("swot", "succeeded"), delay_seconds=1.5
        )
        mvp_fast = _FakeStrategicAgent(response=_strategic_response("mvp", "succeeded"))
        gtm_fast = _FakeStrategicAgent(response=_strategic_response("gtm", "succeeded"))
        g_during = build_two_phase_graph(
            agent1_runner=a1_c,
            agent2_agent=a2_c,
            agent3_agent=a3_c,
            swot_agent=swot_slow,
            mvp_agent=mvp_fast,
            gtm_agent=gtm_fast,
            policy=short_policy,
        )
        out_during = await g_during.ainvoke(
            create_initial_state(_submission("run-sc7c"), policy=short_policy)
        )
        assert out_during["overall_status"] == OrchestrationStatus.SUCCEEDED
        assert out_during["swot_status"] == AgentStatus.FAILED
        assert out_during["swot_errors"][0].code == "timeout"
        assert out_during["node_attempts"][NODE_SWOT] == 1
        assert out_during["node_retries"][NODE_SWOT]["retries"] == 0
        assert out_during["mvp_status"] == AgentStatus.SUCCEEDED
        assert out_during["gtm_status"] == AgentStatus.SUCCEEDED
        assert out_during["strategic_status"] == StrategicStatus.PARTIAL

    @pytest.mark.asyncio
    async def test_scenario_8_cancellation_during_phase1_and_phase2_releases_permits(self):
        """Scenario 8: Cancellation in Phase 1 and Phase 2 propagates cleanly and frees permits."""
        # 8a: Cancel during Phase 1 (Agent 3 in-flight async wait)
        a1_1 = _SyncPhase1Double(_agent1_output())
        a2_1 = _SyncPhase1Double(_agent2_output())
        a3_1 = _AsyncAgent3Double(_agent3_output(with_source=True), delay_seconds=5.0)
        swot_1, mvp_1, gtm_1 = _ok_phase2()
        g_p1 = build_two_phase_graph(
            agent1_runner=a1_1,
            agent2_agent=a2_1,
            agent3_agent=a3_1,
            swot_agent=swot_1,
            mvp_agent=mvp_1,
            gtm_agent=gtm_1,
        )
        t1 = asyncio.create_task(g_p1.ainvoke(create_initial_state(_submission("run-sc8-p1"))))
        await asyncio.sleep(0.05)
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1
        assert len(swot_1.received_inputs) == 0

        # 8b: Cancel during Phase 2 while real strategic agents wait on shared LLMConcurrencyBudget
        budget = LLMConcurrencyBudget(
            gemini_max_concurrent=1,
            groq_max_concurrent=1,
            acquire_timeout_seconds=5.0,
        )
        entered = threading.Event()
        release = threading.Event()
        gemini_blocking = _ControllableSyncLLM(
            "gemini", entered_event=entered, release_event=release
        )
        llm_service = LLMFallbackService(
            primary_provider=gemini_blocking,
            enable_fallback=False,
            llm_budget=budget,
        )
        a1_2, a2_2, a3_2 = _ok_phase1()
        g_p2 = build_two_phase_graph(
            agent1_runner=a1_2,
            agent2_agent=a2_2,
            agent3_agent=a3_2,
            strategic_mode="live",
            strategic_llm_service=llm_service,
        )
        t2 = asyncio.create_task(g_p2.ainvoke(create_initial_state(_submission("run-sc8-p2"))))
        # Wait until the first strategic worker acquires the sole Gemini permit
        for _ in range(100):
            if entered.is_set():
                break
            await asyncio.sleep(0.01)
        assert entered.is_set()
        # Give sibling queued threads a moment to enter the permit wait queue
        await asyncio.sleep(0.04)

        t2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t2

        # Release the first in-flight worker so its permit returns; queued waiters must abort!
        release.set()
        for _ in range(100):
            if budget.snapshot()["gemini"]["active_calls"] == 0:
                break
            await asyncio.sleep(0.01)

        snap = budget.snapshot()["gemini"]
        assert snap["active_calls"] == 0
        assert snap["available_permits"] == 1
        # Queued strategic workers aborted on cancel_event -> did not run all 3 provider calls!
        assert gemini_blocking.calls < 3

    @pytest.mark.asyncio
    async def test_scenario_9_repeated_sequential_invocations_on_same_graph_no_leakage(self):
        """Scenario 9: Repeated runs on the SAME compiled graph remain isolated."""
        a1, a2, a3 = _ok_phase1()
        swot = _FakeStrategicAgent(
            response_factory=lambda ri: _strategic_response(
                "swot", "succeeded", summary_tag=f" [{ri.submission.run_id}]"
            )
        )
        mvp = _FakeStrategicAgent(
            response_factory=lambda ri: _strategic_response(
                "mvp", "succeeded", summary_tag=f" [{ri.submission.run_id}]"
            )
        )
        gtm = _FakeStrategicAgent(
            response_factory=lambda ri: _strategic_response(
                "gtm", "succeeded", summary_tag=f" [{ri.submission.run_id}]"
            )
        )
        shared_graph = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            swot_agent=swot,
            mvp_agent=mvp,
            gtm_agent=gtm,
        )

        out1 = await shared_graph.ainvoke(
            create_initial_state(_submission("run-sc9-1", " batch one"))
        )
        out2 = await shared_graph.ainvoke(
            create_initial_state(_submission("run-sc9-2", " batch two"))
        )

        assert out1["run_id"] == "run-sc9-1"
        assert out2["run_id"] == "run-sc9-2"
        assert out1["phase2_research_input"] is not out2["phase2_research_input"]
        assert out1["aggregated_research"] is not out2["aggregated_research"]
        assert "[run-sc9-1]" in (out1["swot_output"].summary or "")
        assert "[run-sc9-2]" in (out2["swot_output"].summary or "")
        assert out1["node_attempts"][NODE_SWOT] == 1
        assert out2["node_attempts"][NODE_SWOT] == 1

    @pytest.mark.asyncio
    async def test_scenario_10_concurrent_invocations_share_budget_and_isolate_failures(self):
        """Scenario 10: Concurrent runs share Gemini/Groq budget and isolate failure/cancel."""
        shared_budget = LLMConcurrencyBudget(
            gemini_max_concurrent=2,
            groq_max_concurrent=1,
            acquire_timeout_seconds=5.0,
        )
        # Gemini fails transiently -> forces Groq fallback so BOTH provider caps are exercised!
        gemini_stub = _ControllableSyncLLM(
            "gemini",
            hold_seconds=0.02,
            fail_with=GeminiUnavailableError("simulated outage"),
        )
        groq_stub = _ControllableSyncLLM("groq", hold_seconds=0.02)
        shared_llm_service = LLMFallbackService(
            primary_provider=gemini_stub,
            fallback_provider=groq_stub,
            enable_fallback=True,
            llm_budget=shared_budget,
        )

        a1_a, a2_a, a3_a = _ok_phase1()
        g_ok_1 = build_two_phase_graph(
            agent1_runner=a1_a,
            agent2_agent=a2_a,
            agent3_agent=a3_a,
            strategic_mode="live",
            strategic_llm_service=shared_llm_service,
        )

        a1_b, a2_b, a3_b = _ok_phase1()
        g_ok_2 = build_two_phase_graph(
            agent1_runner=a1_b,
            agent2_agent=a2_b,
            agent3_agent=a3_b,
            strategic_mode="live",
            strategic_llm_service=shared_llm_service,
        )

        # Third concurrent run has a failing SWOT agent; must NOT corrupt runs 1 or 2!
        a1_c, a2_c, a3_c = _ok_phase1()
        g_partial = build_two_phase_graph(
            agent1_runner=a1_c,
            agent2_agent=a2_c,
            agent3_agent=a3_c,
            swot_agent=_FakeStrategicAgent(error=RuntimeError("isolated branch boom")),
            mvp_agent=MVPRecommendationAgent(mode="live", llm_service=shared_llm_service),
            gtm_agent=GTMStrategyAgent(mode="live", llm_service=shared_llm_service),
        )

        res1, res2, res3 = await asyncio.gather(
            g_ok_1.ainvoke(create_initial_state(_submission("run-sc10-1"))),
            g_ok_2.ainvoke(create_initial_state(_submission("run-sc10-2"))),
            g_partial.ainvoke(create_initial_state(_submission("run-sc10-3"))),
        )

        assert res1["run_id"] == "run-sc10-1"
        assert res2["run_id"] == "run-sc10-2"
        assert res3["run_id"] == "run-sc10-3"
        assert res1["swot_status"] != AgentStatus.FAILED
        assert res2["swot_status"] != AgentStatus.FAILED
        assert res3["swot_status"] == AgentStatus.FAILED

        # Shared Gemini (max 2) and Groq (max 1) caps were strictly respected across all 3 runs!
        assert gemini_stub.calls == 8  # 3 + 3 + 2
        assert groq_stub.calls == 8
        assert gemini_stub.peak_active <= 2
        assert groq_stub.peak_active <= 1
        snap = shared_budget.snapshot()
        assert snap["gemini"]["peak_active_calls"] <= 2
        assert snap["groq"]["peak_active_calls"] <= 1
        assert snap["gemini"]["active_calls"] == 0
        assert snap["groq"]["active_calls"] == 0


# ---------------------------------------------------------------------------
# Phase D: Real Strategic Agent Integration (DEMO + LIVE Wiring Verification)
# ---------------------------------------------------------------------------


class TestStep4GEPhaseDActualAgentIntegration:
    @pytest.mark.asyncio
    async def test_real_demo_strategic_agents_share_exact_input_and_make_zero_external_calls(
        self, monkeypatch
    ):
        """Real SWOT, MVP, GTM in DEMO mode share one Phase2ResearchInput with 0 external calls."""
        received: dict[str, Phase2ResearchInput] = {}
        orig_swot_run = SWOTRiskAgent.run
        orig_mvp_run = MVPRecommendationAgent.run
        orig_gtm_run = GTMStrategyAgent.run

        def _spy_swot(self, ri: Phase2ResearchInput):
            received["swot"] = ri
            return orig_swot_run(self, ri)

        def _spy_mvp(self, ri: Phase2ResearchInput):
            received["mvp"] = ri
            return orig_mvp_run(self, ri)

        def _spy_gtm(self, ri: Phase2ResearchInput):
            received["gtm"] = ri
            return orig_gtm_run(self, ri)

        monkeypatch.setattr(SWOTRiskAgent, "run", _spy_swot)
        monkeypatch.setattr(MVPRecommendationAgent, "run", _spy_mvp)
        monkeypatch.setattr(GTMStrategyAgent, "run", _spy_gtm)

        # Ensure any accidental network/Tavily/Gemini/Groq client call would explode loudly!
        import app.providers.gemini as gemini_mod
        import app.providers.groq as groq_mod
        import app.providers.tavily as tavily_mod

        def _forbid(*_a: Any, **_kw: Any):
            raise AssertionError("External provider must never be invoked in DEMO mode")

        monkeypatch.setattr(gemini_mod.GeminiProvider, "generate_json", _forbid)
        monkeypatch.setattr(groq_mod.GroqProvider, "generate_json", _forbid)
        monkeypatch.setattr(tavily_mod.TavilyProvider, "search", _forbid)

        a1, a2, a3 = _ok_phase1()
        graph = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            strategic_mode="demo",
        )
        final = await graph.ainvoke(create_initial_state(_submission("run-phased-demo")))

        shared_input = final["phase2_research_input"]
        assert isinstance(shared_input, Phase2ResearchInput)
        assert received["swot"] is shared_input
        assert received["mvp"] is shared_input
        assert received["gtm"] is shared_input
        assert isinstance(final["swot_output"], SWOTRiskAnalysisResponse)
        assert isinstance(final["mvp_output"], MVPRecommendationResponse)
        assert isinstance(final["gtm_output"], GTMStrategyResponse)
        assert final["swot_output"].execution_metadata.mode == "demo"
        assert final["mvp_output"].execution_metadata.mode == "demo"
        assert final["gtm_output"].execution_metadata.mode == "demo"
        # Phase 1 agents called exactly once; strategic agents never triggered web research.
        assert len(a1.calls) == 1
        assert len(a2.calls) == 1
        assert len(a3.calls) == 1

    @pytest.mark.asyncio
    async def test_live_wiring_reuses_exact_shared_service_and_bounded_provider_wrappers(self):
        """LIVE wiring passes one shared LLMFallbackService and never bypasses budget wrappers."""
        app_budget = LLMConcurrencyBudget(
            gemini_max_concurrent=2,
            groq_max_concurrent=1,
            acquire_timeout_seconds=5.0,
        )
        raw_gemini = _ControllableSyncLLM("gemini")
        raw_groq = _ControllableSyncLLM("groq")
        # Mirror main.py's BoundedStructuredLLMProvider wrapping pattern directly
        bounded_gemini = BoundedStructuredLLMProvider(
            raw_gemini, app_budget, provider_name="gemini"
        )
        bounded_groq = BoundedStructuredLLMProvider(raw_groq, app_budget, provider_name="groq")
        shared_service = LLMFallbackService(
            primary_provider=bounded_gemini,
            fallback_provider=bounded_groq,
            enable_fallback=True,
        )

        # Verify resolved agents share the EXACT same service & budget objects (no duplicates!)
        from app.graph.builder import _resolve_strategic_agents

        swot, mvp, gtm = _resolve_strategic_agents(
            swot_agent=None,
            mvp_agent=None,
            gtm_agent=None,
            strategic_mode="live",
            strategic_llm_service=shared_service,
        )
        assert swot._llm_service is shared_service
        assert mvp._llm_service is shared_service
        assert gtm._llm_service is shared_service
        assert isinstance(shared_service._primary, BoundedStructuredLLMProvider)
        assert isinstance(shared_service._fallback, BoundedStructuredLLMProvider)
        assert shared_service._primary._budget is app_budget
        assert shared_service._fallback._budget is app_budget

        # Execute the full compiled two-phase graph through those wired agents
        a1, a2, a3 = _ok_phase1()
        graph = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            swot_agent=swot,
            mvp_agent=mvp,
            gtm_agent=gtm,
        )
        final = await graph.ainvoke(create_initial_state(_submission("run-phased-live-wire")))

        assert final["overall_status"] == OrchestrationStatus.SUCCEEDED
        assert raw_gemini.calls == 3
        assert app_budget.snapshot()["gemini"]["total_acquisitions"] == 3
        assert app_budget.snapshot()["gemini"]["active_calls"] == 0
