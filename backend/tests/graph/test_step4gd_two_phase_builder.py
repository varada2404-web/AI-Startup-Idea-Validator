"""Step 4G-D tests: opt-in two_phase LangGraph topology and end-to-end offline flows."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest
from langgraph.channels import NamedBarrierValue
from pydantic import BaseModel

import app.graph.nodes as phase1_nodes_mod
import app.graph.phase2_nodes as phase2_nodes_mod
from app.agents.competitor_analysis.schemas import (
    CompetitorReport,
    CompetitorSearchStatus,
    EvidenceSource,
    SourceOccurrence,
)
from app.agents.gtm_strategy.schemas import GTMExecutionMetadata, GTMStrategyResponse
from app.agents.market_analysis.schemas import (
    MarketAnalysisResponse,
    MarketAnalysisStatus,
    MarketOverview,
)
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
from app.agents.swot_risk.schemas import SWOTExecutionMetadata, SWOTRiskAnalysisResponse
from app.config.settings import ApplicationConfig
from app.graph.builder import (
    LangGraphAgentOrchestrator,
    build_orchestration_graph,
    build_parallel_phase1_graph,
    build_two_phase_graph,
)
from app.graph.context import NODE_PREPARE_CONTEXT
from app.graph.contracts import AggregatedResearchBundle
from app.graph.phase2_contracts import Phase2ResearchInput
from app.graph.policies import GraphExecutionPolicy
from app.graph.routing import (
    NODE_AGENT1,
    NODE_AGENT2,
    NODE_AGENT3,
    NODE_FINAL_EVALUATION,
    NODE_GTM,
    NODE_MVP,
    NODE_RESEARCH_JOIN,
    NODE_STRATEGIC_FANOUT,
    NODE_STRATEGIC_JOIN,
    NODE_SWOT,
)
from app.graph.state import StrategicStatus, create_initial_state
from app.main import create_app, get_sequential_agent_orchestrator
from app.providers.llm_budget import LLMConcurrencyBudget
from app.providers.llm_router import LLMFallbackService
from app.schemas.agent1 import Agent1OverallStatus, Agent1RunResponse
from app.schemas.evidence import EvidencePackage
from app.schemas.idea import IdeaBrief

# ---------------------------------------------------------------------------
# Deterministic offline fixtures and doubles (zero network/live calls)
# ---------------------------------------------------------------------------


def _submission(run_id: str = "run-4gd-001") -> StartupSubmission:
    return StartupSubmission(
        run_id=run_id,
        idea="AI-assisted inventory forecasting app for independent retail shops in India.",
        target_geography="India",
        target_customer="Independent retail shop owners",
    )


def _agent1_output(
    overall_status: Agent1OverallStatus = Agent1OverallStatus.SUCCESS,
) -> Agent1RunResponse:
    return Agent1RunResponse.model_construct(
        idea_brief=IdeaBrief(
            problem="Stockouts reduce independent shop revenue.",
            solution="Mobile AI demand forecasting.",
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
        execution_metadata=SimpleNamespace(overall_status=overall_status),
    )


def _agent2_output(
    status_value: MarketAnalysisStatus = MarketAnalysisStatus.COMPLETED,
) -> MarketAnalysisResponse:
    return MarketAnalysisResponse.model_construct(
        status=status_value,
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
                text=(
                    "Independent retail shops increasingly adopt mobile billing and inventory apps."
                ),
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
    error_code: str | None = None,
):
    status_map = {
        "succeeded": ("completed", "medium", "Grounded strategic summary."),
        "partial": ("partial", "low", "Partial strategic summary."),
        "insufficient_evidence": ("insufficient_evidence", "insufficient", None),
        "failed": ("unavailable", "insufficient", None),
    }
    analysis_status, confidence, summary = status_map[exec_status]
    missing = ["Insufficient research evidence."] if exec_status == "insufficient_evidence" else []
    limitations = ["Execution failed."] if exec_status == "failed" else []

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
                    description="Optional export for independent shopkeepers.",
                    user_problem_addressed="Offline sales tracking",
                    priority="could_have",
                    rationale="Useful secondary feature.",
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


class _SyncPhase1Stub:
    def __init__(self, outcome: Any, *, on_run: Any = None) -> None:
        self._outcome = outcome
        self._on_run = on_run
        self.calls: list[Any] = []

    def run(self, arg: Any, **_kwargs: Any) -> Any:
        self.calls.append(arg)
        if self._on_run is not None:
            self._on_run(arg)
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return self._outcome


class _AsyncAgent3Stub:
    def __init__(self, outcome: Any, *, on_run: Any = None) -> None:
        self._outcome = outcome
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
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return self._outcome


class _FakeStrategicAgent:
    def __init__(
        self,
        *,
        response: Any = None,
        error: BaseException | None = None,
        delay_seconds: float = 0.0,
        barrier: asyncio.Barrier | None = None,
        mode: str = "demo",
    ) -> None:
        self.mode = mode
        self._response = response
        self._error = error
        self._delay_seconds = delay_seconds
        self._barrier = barrier
        self.received_inputs: list[Phase2ResearchInput] = []

    async def arun(self, research_input: Phase2ResearchInput) -> Any:
        self.received_inputs.append(research_input)
        if self._barrier is not None:
            await self._barrier.wait()
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        if self._error is not None:
            raise self._error
        return self._response


class _CountingSyncLLM:
    """Thread-safe stub implementing StructuredLLMProvider for shared-budget E2E tests."""

    def __init__(self, provider_name: str, *, hold_seconds: float = 0.0) -> None:
        self.provider_name = provider_name
        self._hold_seconds = hold_seconds
        self._lock = threading.Lock()
        self.calls = 0
        self.active = 0
        self.peak_active = 0

    def get_model(self) -> str:
        return f"{self.provider_name}-stub-model"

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
            if self._hold_seconds > 0:
                time.sleep(self._hold_seconds)
            return json.dumps({"status": "insufficient_evidence", "confidence": "insufficient"})
        finally:
            with self._lock:
                self.active -= 1


def _default_phase1_stubs():
    return (
        _SyncPhase1Stub(_agent1_output()),
        _SyncPhase1Stub(_agent2_output()),
        _AsyncAgent3Stub(_agent3_output(with_source=True)),
    )


def _default_phase2_stubs():
    return (
        _FakeStrategicAgent(response=_strategic_response("swot", "succeeded")),
        _FakeStrategicAgent(response=_strategic_response("mvp", "succeeded")),
        _FakeStrategicAgent(response=_strategic_response("gtm", "succeeded")),
    )


# ---------------------------------------------------------------------------
# 1. Topology & Builder Structure Tests
# ---------------------------------------------------------------------------


class TestTwoPhaseTopologyStructure:
    def test_parallel_graph_unchanged_and_two_phase_has_exact_nodes_and_barriers(self):
        a1, a2, a3 = _default_phase1_stubs()
        swot, mvp, gtm = _default_phase2_stubs()

        parallel_graph = build_parallel_phase1_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
        )
        parallel_via_factory = build_orchestration_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            topology="parallel",
        )
        expected_parallel_nodes = {
            "__start__",
            NODE_PREPARE_CONTEXT,
            NODE_AGENT1,
            NODE_AGENT2,
            NODE_AGENT3,
            NODE_RESEARCH_JOIN,
        }
        assert set(parallel_graph.nodes.keys()) == expected_parallel_nodes
        assert set(parallel_via_factory.nodes.keys()) == expected_parallel_nodes
        for phase2_node in (
            NODE_STRATEGIC_FANOUT,
            NODE_SWOT,
            NODE_MVP,
            NODE_GTM,
            NODE_STRATEGIC_JOIN,
            NODE_FINAL_EVALUATION,
        ):
            assert phase2_node not in parallel_graph.nodes

        two_phase_graph = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            swot_agent=swot,
            mvp_agent=mvp,
            gtm_agent=gtm,
        )
        two_phase_via_factory = build_orchestration_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            swot_agent=swot,
            mvp_agent=mvp,
            gtm_agent=gtm,
            topology="two_phase",
        )
        expected_two_phase_nodes = {
            "__start__",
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
            NODE_FINAL_EVALUATION,
        }
        assert set(two_phase_graph.nodes.keys()) == expected_two_phase_nodes
        assert set(two_phase_via_factory.nodes.keys()) == expected_two_phase_nodes

        # Verify both native NamedBarrierValue fan-in channels exist in compiled graph!
        barrier_channels = {
            name: ch
            for name, ch in two_phase_graph.channels.items()
            if isinstance(ch, NamedBarrierValue)
        }
        barrier_sets = [set(ch.names) for ch in barrier_channels.values()]
        assert {NODE_AGENT1, NODE_AGENT2, NODE_AGENT3} in barrier_sets
        assert {NODE_SWOT, NODE_MVP, NODE_GTM} in barrier_sets

    @pytest.mark.asyncio
    async def test_production_orchestrator_dependency_keeps_parallel_default(self, tmp_path):
        app = create_app(
            db_path=tmp_path / "demo_parallel_check.sqlite3",
            config=ApplicationConfig(mode="demo"),
        )
        a1, a2, a3 = _default_phase1_stubs()
        del a3
        async with app.router.lifespan_context(app):
            req = SimpleNamespace(app=app)
            gen = get_sequential_agent_orchestrator(req, agent1_runner=a1, agent2_agent=a2)
            orchestrator = await anext(gen)
            try:
                assert orchestrator.topology == "parallel"
                assert NODE_STRATEGIC_FANOUT not in orchestrator.graph.nodes
                assert NODE_STRATEGIC_JOIN not in orchestrator.graph.nodes
            finally:
                with pytest.raises(StopAsyncIteration):
                    await anext(gen)

    def test_live_mode_without_shared_llm_service_raises_explicit_error(self):
        a1, a2, a3 = _default_phase1_stubs()
        with pytest.raises(ValueError, match="strategic_llm_service"):
            build_two_phase_graph(
                agent1_runner=a1,
                agent2_agent=a2,
                agent3_agent=a3,
                strategic_mode="live",
                strategic_llm_service=None,
            )

    def test_unsupported_topology_raises_value_error(self):
        a1, a2, a3 = _default_phase1_stubs()
        with pytest.raises(ValueError, match="Unsupported graph topology"):
            build_orchestration_graph(
                agent1_runner=a1,
                agent2_agent=a2,
                agent3_agent=a3,
                topology="invalid_topology",  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# 2. End-to-End Offline Two-Phase Execution Tests
# ---------------------------------------------------------------------------


class TestTwoPhaseEndToEndOffline:
    @pytest.mark.asyncio
    async def test_1_all_six_agents_succeed_once_with_shared_input_and_single_deadline(
        self, monkeypatch
    ):
        # Track execution counts for join/fanout barriers to guarantee single execution.
        counts = {"research_join": 0, "strategic_fanout": 0, "strategic_join": 0}
        real_make_rj = phase1_nodes_mod.make_research_join_node
        real_make_sf = phase2_nodes_mod.make_strategic_fanout_node
        real_make_sj = phase2_nodes_mod.make_strategic_join_node

        def _counting_rj(**kw: Any):
            fn = real_make_rj(**kw)

            async def _wrapped(st):
                counts["research_join"] += 1
                return await fn(st)

            return _wrapped

        def _counting_sf(**kw: Any):
            fn = real_make_sf(**kw)

            async def _wrapped(st):
                counts["strategic_fanout"] += 1
                return await fn(st)

            return _wrapped

        def _counting_sj(**kw: Any):
            fn = real_make_sj(**kw)

            async def _wrapped(st):
                counts["strategic_join"] += 1
                return await fn(st)

            return _wrapped

        monkeypatch.setattr("app.graph.builder.make_research_join_node", _counting_rj)
        monkeypatch.setattr(phase2_nodes_mod, "make_strategic_fanout_node", _counting_sf)
        monkeypatch.setattr(phase2_nodes_mod, "make_strategic_join_node", _counting_sj)

        # True concurrency barrier in Phase 2 proves all 3 strategic branches overlap!
        phase2_barrier = asyncio.Barrier(3)
        a1, a2, a3 = _default_phase1_stubs()
        swot = _FakeStrategicAgent(
            response=_strategic_response("swot", "succeeded"), barrier=phase2_barrier
        )
        mvp = _FakeStrategicAgent(
            response=_strategic_response("mvp", "succeeded"), barrier=phase2_barrier
        )
        gtm = _FakeStrategicAgent(
            response=_strategic_response("gtm", "succeeded"), barrier=phase2_barrier
        )

        # Deterministic clock advancing slightly per read so we verify deadline is NOT reset.
        t = {"val": 500.0}

        def _clock() -> float:
            t["val"] += 0.5
            return t["val"]

        policy = GraphExecutionPolicy(workflow_timeout_seconds=360.0)
        graph = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            swot_agent=swot,
            mvp_agent=mvp,
            gtm_agent=gtm,
            policy=policy,
            clock=_clock,
        )

        initial = create_initial_state(_submission("run-e2e-1"), policy=policy, now=500.0)
        expected_deadline = initial["workflow_deadline_monotonic"]
        assert expected_deadline == 860.0

        final = await graph.ainvoke(initial)

        # Exact single execution of all 6 agents + 3 barrier/fanout nodes.
        assert len(a1.calls) == 1
        assert len(a2.calls) == 1
        assert len(a3.calls) == 1
        assert len(swot.received_inputs) == 1
        assert len(mvp.received_inputs) == 1
        assert len(gtm.received_inputs) == 1
        assert counts == {"research_join": 1, "strategic_fanout": 1, "strategic_join": 1}

        # Exact single Phase2ResearchInput object shared by identity across all 3 agents!
        shared_input = final["phase2_research_input"]
        assert isinstance(shared_input, Phase2ResearchInput)
        assert swot.received_inputs[0] is shared_input
        assert mvp.received_inputs[0] is shared_input
        assert gtm.received_inputs[0] is shared_input

        # Workflow deadline was NEVER reset between Phase 1 and Phase 2!
        assert final["workflow_started_monotonic"] == 500.0
        assert final["workflow_deadline_monotonic"] == expected_deadline

        # Complete returned state contract.
        assert final["overall_status"] == OrchestrationStatus.SUCCEEDED
        assert final["strategic_status"] == StrategicStatus.SUCCEEDED
        assert isinstance(final["response"], OrchestrationResponse)
        assert isinstance(final["aggregated_research"], AggregatedResearchBundle)
        assert isinstance(final["swot_output"], SWOTRiskAnalysisResponse)
        assert isinstance(final["mvp_output"], MVPRecommendationResponse)
        assert isinstance(final["gtm_output"], GTMStrategyResponse)
        assert final["mvp_output"].core_features[0].priority == "could_have"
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

    @pytest.mark.asyncio
    async def test_2_one_phase1_agent_fails_remaining_results_reach_phase2(self):
        a1 = _SyncPhase1Stub(RuntimeError("agent1 failed"))
        a2 = _SyncPhase1Stub(_agent2_output())
        a3 = _AsyncAgent3Stub(_agent3_output(with_source=True))
        swot, mvp, gtm = _default_phase2_stubs()

        graph = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            swot_agent=swot,
            mvp_agent=mvp,
            gtm_agent=gtm,
        )
        final = await graph.ainvoke(create_initial_state(_submission("run-e2e-2")))

        assert final["agent1_status"] == AgentStatus.FAILED
        assert final["agent2_status"] == AgentStatus.SUCCEEDED
        assert final["agent3_status"] == AgentStatus.SUCCEEDED
        assert final["overall_status"] == OrchestrationStatus.PARTIAL
        assert final["strategic_status"] == StrategicStatus.SUCCEEDED
        assert len(swot.received_inputs) == 1
        assert swot.received_inputs[0] is mvp.received_inputs[0] is gtm.received_inputs[0]

    @pytest.mark.asyncio
    async def test_3_one_phase2_agent_fails_sibling_strategic_outputs_preserved(self):
        a1, a2, a3 = _default_phase1_stubs()
        swot = _FakeStrategicAgent(error=RuntimeError("AIza-SECRET-123 failed"))
        mvp = _FakeStrategicAgent(response=_strategic_response("mvp", "succeeded"))
        gtm = _FakeStrategicAgent(response=_strategic_response("gtm", "succeeded"))

        graph = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            swot_agent=swot,
            mvp_agent=mvp,
            gtm_agent=gtm,
        )
        final = await graph.ainvoke(create_initial_state(_submission("run-e2e-3")))

        assert final["overall_status"] == OrchestrationStatus.SUCCEEDED
        assert final["strategic_status"] == StrategicStatus.PARTIAL
        assert final["swot_status"] == AgentStatus.FAILED
        assert final["swot_output"] is None
        assert final["swot_errors"][0].agent == AgentName.SWOT_RISK
        assert "AIza-SECRET" not in final["swot_errors"][0].message
        assert final["mvp_status"] == AgentStatus.SUCCEEDED
        assert isinstance(final["mvp_output"], MVPRecommendationResponse)
        assert final["gtm_status"] == AgentStatus.SUCCEEDED
        assert isinstance(final["gtm_output"], GTMStrategyResponse)

    @pytest.mark.asyncio
    async def test_4_all_three_phase2_agents_fail_phase1_outputs_preserved(self):
        a1, a2, a3 = _default_phase1_stubs()
        swot = _FakeStrategicAgent(error=RuntimeError("swot err"))
        mvp = _FakeStrategicAgent(error=RuntimeError("mvp err"))
        gtm = _FakeStrategicAgent(error=RuntimeError("gtm err"))

        graph = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            swot_agent=swot,
            mvp_agent=mvp,
            gtm_agent=gtm,
        )
        final = await graph.ainvoke(create_initial_state(_submission("run-e2e-4")))

        assert final["overall_status"] == OrchestrationStatus.SUCCEEDED
        assert final["agent1_status"] == AgentStatus.SUCCEEDED
        assert final["agent2_status"] == AgentStatus.SUCCEEDED
        assert final["agent3_status"] == AgentStatus.SUCCEEDED
        assert final["response"] is not None
        assert final["aggregated_research"] is not None
        assert final["strategic_status"] == StrategicStatus.FAILED
        assert final["swot_status"] == AgentStatus.FAILED
        assert final["mvp_status"] == AgentStatus.FAILED
        assert final["gtm_status"] == AgentStatus.FAILED

    @pytest.mark.asyncio
    async def test_5_insufficient_readiness_makes_zero_strategic_provider_calls(self):
        # All 3 Phase 1 agents fail -> aggregated_research has 0 usable evidence.
        a1 = _SyncPhase1Stub(RuntimeError("a1 down"))
        a2 = _SyncPhase1Stub(RuntimeError("a2 down"))
        a3 = _AsyncAgent3Stub(RuntimeError("a3 down"))
        swot, mvp, gtm = _default_phase2_stubs()

        graph = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            swot_agent=swot,
            mvp_agent=mvp,
            gtm_agent=gtm,
        )
        final = await graph.ainvoke(create_initial_state(_submission("run-e2e-5")))

        assert final["overall_status"] == OrchestrationStatus.FAILED
        assert final["strategic_status"] == StrategicStatus.INSUFFICIENT_EVIDENCE
        assert len(swot.received_inputs) == 0
        assert len(mvp.received_inputs) == 0
        assert len(gtm.received_inputs) == 0
        assert final["swot_status"] == AgentStatus.SKIPPED
        assert final["mvp_status"] == AgentStatus.SKIPPED
        assert final["gtm_status"] == AgentStatus.SKIPPED
        assert final["swot_output"].execution_status == "insufficient_evidence"
        assert final["mvp_output"].execution_status == "insufficient_evidence"
        assert final["gtm_output"].execution_status == "insufficient_evidence"

    @pytest.mark.asyncio
    async def test_6_deadline_expires_between_phase1_and_phase2_no_strategic_calls(self):
        # Clock starts at 100.0 (deadline = 460.0), then jumps past 460.0 once Agent 3 runs.
        clock_val = {"now": 100.0}

        def _advance_past_deadline(_call: Any) -> None:
            clock_val["now"] = 600.0

        a1 = _SyncPhase1Stub(_agent1_output())
        a2 = _SyncPhase1Stub(_agent2_output())
        a3 = _AsyncAgent3Stub(_agent3_output(with_source=True), on_run=_advance_past_deadline)
        swot, mvp, gtm = _default_phase2_stubs()

        policy = GraphExecutionPolicy(workflow_timeout_seconds=360.0)
        graph = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            swot_agent=swot,
            mvp_agent=mvp,
            gtm_agent=gtm,
            policy=policy,
            clock=lambda: clock_val["now"],
        )
        initial = create_initial_state(_submission("run-e2e-6"), policy=policy, now=100.0)
        final = await graph.ainvoke(initial)

        # Deadline was NOT reset!
        assert final["workflow_deadline_monotonic"] == 460.0
        # Phase 1 outputs and status preserved!
        assert final["overall_status"] == OrchestrationStatus.SUCCEEDED
        assert final["agent1_status"] == AgentStatus.SUCCEEDED
        assert final["agent2_status"] == AgentStatus.SUCCEEDED
        assert final["agent3_status"] == AgentStatus.SUCCEEDED
        assert final["response"] is not None
        # Zero strategic agent/provider invocations occurred after deadline expired!
        assert len(swot.received_inputs) == 0
        assert len(mvp.received_inputs) == 0
        assert len(gtm.received_inputs) == 0
        assert final["strategic_status"] == StrategicStatus.FAILED
        assert final["swot_status"] == AgentStatus.FAILED
        assert final["mvp_status"] == AgentStatus.FAILED
        assert final["gtm_status"] == AgentStatus.FAILED
        assert NODE_STRATEGIC_FANOUT in final["budget_exhausted_nodes"]
        assert NODE_SWOT in final["budget_exhausted_nodes"]
        assert NODE_MVP in final["budget_exhausted_nodes"]
        assert NODE_GTM in final["budget_exhausted_nodes"]

    @pytest.mark.asyncio
    async def test_7_partial_phase1_results_flow_into_phase2(self):
        a1 = _SyncPhase1Stub(_agent1_output(Agent1OverallStatus.PARTIAL_SUCCESS))
        a2 = _SyncPhase1Stub(_agent2_output(MarketAnalysisStatus.PARTIAL))
        a3 = _AsyncAgent3Stub(_agent3_output(with_source=True, evidence_status="partial"))
        swot, mvp, gtm = _default_phase2_stubs()

        graph = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            swot_agent=swot,
            mvp_agent=mvp,
            gtm_agent=gtm,
        )
        final = await graph.ainvoke(create_initial_state(_submission("run-e2e-7")))

        assert final["overall_status"] == OrchestrationStatus.SUCCEEDED
        assert final["strategic_status"] == StrategicStatus.SUCCEEDED
        assert final["phase2_research_input"] is not None
        assert len(swot.received_inputs) == 1

    @pytest.mark.asyncio
    async def test_8_partial_strategic_results_preserved(self):
        a1, a2, a3 = _default_phase1_stubs()
        swot = _FakeStrategicAgent(response=_strategic_response("swot", "partial"))
        mvp = _FakeStrategicAgent(response=_strategic_response("mvp", "succeeded"))
        gtm = _FakeStrategicAgent(response=_strategic_response("gtm", "succeeded"))

        graph = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            swot_agent=swot,
            mvp_agent=mvp,
            gtm_agent=gtm,
        )
        final = await graph.ainvoke(create_initial_state(_submission("run-e2e-8")))

        assert final["overall_status"] == OrchestrationStatus.SUCCEEDED
        assert final["strategic_status"] == StrategicStatus.PARTIAL
        assert final["swot_status"] == AgentStatus.SUCCEEDED
        assert final["swot_output"].execution_status == "partial"
        assert final["mvp_output"].core_features[0].priority == "could_have"

    @pytest.mark.asyncio
    async def test_9_demo_mode_uses_real_strategic_agents_with_zero_external_calls(self):
        a1, a2, a3 = _default_phase1_stubs()
        # Omit swot_agent/mvp_agent/gtm_agent so builder instantiates real DEMO strategic agents.
        graph = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            strategic_mode="demo",
        )
        final = await graph.ainvoke(create_initial_state(_submission("run-e2e-9-demo")))

        assert final["overall_status"] == OrchestrationStatus.SUCCEEDED
        assert final["strategic_status"] in (
            StrategicStatus.SUCCEEDED,
            StrategicStatus.PARTIAL,
        )
        assert isinstance(final["swot_output"], SWOTRiskAnalysisResponse)
        assert isinstance(final["mvp_output"], MVPRecommendationResponse)
        assert isinstance(final["gtm_output"], GTMStrategyResponse)
        assert final["swot_output"].execution_metadata.mode == "demo"
        assert final["mvp_output"].execution_metadata.mode == "demo"
        assert final["gtm_output"].execution_metadata.mode == "demo"

    @pytest.mark.asyncio
    async def test_10_two_independent_invocations_do_not_leak_state(self):
        a1, a2, a3 = _default_phase1_stubs()
        swot1, mvp1, gtm1 = _default_phase2_stubs()
        g1 = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            swot_agent=swot1,
            mvp_agent=mvp1,
            gtm_agent=gtm1,
        )
        out1 = await g1.ainvoke(create_initial_state(_submission("run-iso-A")))

        a1b, a2b, a3b = _default_phase1_stubs()
        g2 = build_two_phase_graph(
            agent1_runner=a1b,
            agent2_agent=a2b,
            agent3_agent=a3b,
            swot_agent=_FakeStrategicAgent(error=RuntimeError("fail A")),
            mvp_agent=_FakeStrategicAgent(response=_strategic_response("mvp", "succeeded")),
            gtm_agent=_FakeStrategicAgent(response=_strategic_response("gtm", "succeeded")),
        )
        out2 = await g2.ainvoke(create_initial_state(_submission("run-iso-B")))

        assert out1["run_id"] == "run-iso-A"
        assert out2["run_id"] == "run-iso-B"
        assert out1["strategic_status"] == StrategicStatus.SUCCEEDED
        assert out2["strategic_status"] == StrategicStatus.PARTIAL
        assert out1["swot_status"] == AgentStatus.SUCCEEDED
        assert out2["swot_status"] == AgentStatus.FAILED
        assert out1["phase2_research_input"] is not out2["phase2_research_input"]

    @pytest.mark.asyncio
    async def test_11_live_mode_reuses_single_shared_llm_service_and_concurrency_budget(self):
        shared_budget = LLMConcurrencyBudget(
            gemini_max_concurrent=2,
            groq_max_concurrent=1,
            acquire_timeout_seconds=5.0,
        )
        gemini_stub = _CountingSyncLLM("gemini", hold_seconds=0.04)
        groq_stub = _CountingSyncLLM("groq")
        shared_llm_service = LLMFallbackService(
            primary_provider=gemini_stub,
            fallback_provider=groq_stub,
            llm_budget=shared_budget,
        )

        a1, a2, a3 = _default_phase1_stubs()
        graph = build_orchestration_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            topology="two_phase",
            strategic_mode="live",
            strategic_llm_service=shared_llm_service,
        )
        final = await graph.ainvoke(create_initial_state(_submission("run-e2e-11-budget")))

        assert final["overall_status"] == OrchestrationStatus.SUCCEEDED
        assert gemini_stub.calls == 3
        assert gemini_stub.peak_active <= 2
        gemini_snap = shared_budget.snapshot()["gemini"]
        groq_snap = shared_budget.snapshot()["groq"]
        assert gemini_snap["total_acquisitions"] == 3
        assert gemini_snap["peak_active_calls"] <= 2
        assert gemini_snap["active_calls"] == 0
        assert groq_snap["active_calls"] == 0

    @pytest.mark.asyncio
    async def test_12_cancellation_propagates_without_false_success(self):
        a1, a2, a3 = _default_phase1_stubs()
        swot = _FakeStrategicAgent(
            response=_strategic_response("swot", "succeeded"), delay_seconds=5.0
        )
        mvp = _FakeStrategicAgent(
            response=_strategic_response("mvp", "succeeded"), delay_seconds=5.0
        )
        gtm = _FakeStrategicAgent(
            response=_strategic_response("gtm", "succeeded"), delay_seconds=5.0
        )
        graph = build_two_phase_graph(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            swot_agent=swot,
            mvp_agent=mvp,
            gtm_agent=gtm,
        )
        task = asyncio.create_task(graph.ainvoke(create_initial_state(_submission("run-e2e-12"))))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    @pytest.mark.asyncio
    async def test_13_existing_parallel_topology_and_orchestrator_regression(self):
        a1, a2, a3 = _default_phase1_stubs()
        orchestrator = LangGraphAgentOrchestrator(
            agent1_runner=a1,
            agent2_agent=a2,
            agent3_agent=a3,
            topology="parallel",
        )
        assert orchestrator.topology == "parallel"
        response = await orchestrator.run(_submission("run-e2e-13-parallel"))
        assert isinstance(response, OrchestrationResponse)
        assert response.overall_status == OrchestrationStatus.SUCCEEDED
        assert response.agent1.status == AgentStatus.SUCCEEDED
        assert response.agent2.status == AgentStatus.SUCCEEDED
        assert response.agent3.status == AgentStatus.SUCCEEDED

        # Direct parallel state invocation leaves Phase 2 untouched.
        final_parallel = await orchestrator.graph.ainvoke(
            create_initial_state(_submission("run-e2e-13-state"))
        )
        assert final_parallel["strategic_status"] == StrategicStatus.NOT_STARTED
        assert final_parallel["phase2_research_input"] is None
        assert final_parallel["swot_output"] is None
        assert final_parallel["mvp_output"] is None
        assert final_parallel["gtm_output"] is None
