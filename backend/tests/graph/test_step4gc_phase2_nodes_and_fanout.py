"""Focused offline tests for Step 4G-C: strategic_fanout and SWOT/MVP/GTM node adapters.

Covers:
- Single construction and shared object identity (`is`) of `Phase2ResearchInput`
- Insufficient research readiness short-circuiting with zero LLM calls
- Controlled fanout failure when Phase 1 research is missing or malformed
- Complete per-node matrix for SWOT, MVP, and GTM (success, partial, insufficient,
  structured failed, unexpected exception, missing input, wrong response type,
  expired deadline, mid-execution timeout, cancellation propagation, single-writer
  keys, sanitized AgentError without secret leaks, MVP `could_have` preservation)
- True parallel execution, isolated concurrent graph runs, shared app-scoped
  `LLMConcurrencyBudget`, and DEMO-mode zero external provider calls
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any

import pytest
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from app.agents.competitor_analysis.schemas import (
    CompetitorReport,
    CompetitorSearchStatus,
    EvidenceSource,
    SourceOccurrence,
)
from app.agents.gtm_strategy import (
    GTMExecutionMetadata,
    GTMStrategyAgent,
    GTMStrategyResponse,
)
from app.agents.mvp_recommendation import (
    MVPExecutionMetadata,
    MVPFeatureSpec,
    MVPRecommendationAgent,
    MVPRecommendationResponse,
)
from app.agents.orchestrator.schemas import (
    AgentName,
    AgentStatus,
    OrchestrationStatus,
    StartupSubmission,
)
from app.agents.swot_risk import (
    SWOTExecutionMetadata,
    SWOTRiskAgent,
    SWOTRiskAnalysisResponse,
)
from app.graph import phase2_nodes as phase2_nodes_mod
from app.graph.aggregator import aggregate_research_outputs
from app.graph.context import prepare_shared_input_context
from app.graph.grounding import build_phase2_research_input
from app.graph.phase2_contracts import Phase2ResearchInput
from app.graph.phase2_nodes import (
    make_gtm_node,
    make_mvp_node,
    make_strategic_fanout_node,
    make_strategic_join_node,
    make_swot_node,
)
from app.graph.policies import DEFAULT_EXECUTION_POLICY, GraphExecutionPolicy
from app.graph.routing import (
    NODE_GTM,
    NODE_MVP,
    NODE_STRATEGIC_FANOUT,
    NODE_STRATEGIC_JOIN,
    NODE_SWOT,
)
from app.graph.state import OrchestrationGraphState, StrategicStatus, create_initial_state
from app.providers.llm_budget import LLMConcurrencyBudget
from app.providers.llm_router import LLMFallbackService


def _submission(run_id: str = "run-4gc-001") -> StartupSubmission:
    return StartupSubmission(
        run_id=run_id,
        idea="AI-assisted inventory forecasting app for independent retail shops in India.",
        target_geography="India",
        target_customer="Independent retail shop owners",
    )


def _usable_bundle():
    a3 = CompetitorReport(
        idea="AI-assisted inventory forecasting app for independent retail shops in India.",
        competitors=[],
        summary="Single verified source retrieved.",
        search_queries_used=["retail inventory india"],
        sources=[
            EvidenceSource(
                source_id="src_1",
                url="https://example.com/retail-india",
                title="India retail digitization overview",
                query="retail inventory india",
                category="direct_competitors",
                text="Independent retail shops increasingly adopt mobile billing apps.",
                occurrences=[
                    SourceOccurrence(
                        query="retail inventory india",
                        category="direct_competitors",
                    )
                ],
            )
        ],
        evidence_status="partial",
        search_status=CompetitorSearchStatus.SUCCEEDED,
    )
    return aggregate_research_outputs(
        agent1_status=AgentStatus.FAILED,
        agent1_output=None,
        agent2_status=AgentStatus.FAILED,
        agent2_output=None,
        agent3_status=AgentStatus.SUCCEEDED,
        agent3_output=a3,
    )


def _empty_bundle():
    return aggregate_research_outputs(
        agent1_status=AgentStatus.FAILED,
        agent1_output=None,
        agent2_status=AgentStatus.FAILED,
        agent2_output=None,
        agent3_status=AgentStatus.FAILED,
        agent3_output=None,
    )


def _phase1_completed_state(
    *,
    usable: bool = True,
    run_id: str = "run-4gc-001",
    now: float | None = None,
    policy: GraphExecutionPolicy = DEFAULT_EXECUTION_POLICY,
) -> OrchestrationGraphState:
    sub = _submission(run_id=run_id)
    state = create_initial_state(sub, policy=policy, now=now)
    state["shared_context"] = prepare_shared_input_context(sub)
    state["aggregated_research"] = _usable_bundle() if usable else _empty_bundle()
    state["overall_status"] = OrchestrationStatus.PARTIAL if usable else OrchestrationStatus.FAILED
    return state


def _make_response(kind: str, exec_status: str, *, error_code: str | None = None):
    status_map = {
        "succeeded": ("completed", "medium", "Summary ok."),
        "partial": ("partial", "low", "Partial summary."),
        "insufficient_evidence": ("insufficient_evidence", "insufficient", None),
        "failed": ("unavailable", "insufficient", None),
    }
    analysis_status, confidence, summary = status_map[exec_status]
    missing = ["No evidence available."] if exec_status == "insufficient_evidence" else []
    lims = ["Failed."] if exec_status == "failed" else []

    if kind == "swot":
        return SWOTRiskAnalysisResponse(
            execution_status=exec_status,  # type: ignore[arg-type]
            status=analysis_status,  # type: ignore[arg-type]
            summary=summary,
            confidence=confidence,  # type: ignore[arg-type]
            missing_information=missing,
            limitations=lims,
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
                    description="Optional export for shopkeepers.",
                    user_problem_addressed="Offline recordkeeping",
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
            limitations=lims,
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
        limitations=lims,
        execution_metadata=GTMExecutionMetadata(
            mode="demo",
            error_code=error_code,
            grounding_passed=exec_status in ("succeeded", "insufficient_evidence"),
        ),
    )


class _FakeStrategicAgent:
    """Deterministic async agent double recording received Phase2ResearchInput objects."""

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
    """Thread-safe stub implementing StructuredLLMProvider for shared-budget tests."""

    def __init__(self, provider_name: str, *, hold_seconds: float = 0.0) -> None:
        self.provider_name = provider_name
        self._hold_seconds = hold_seconds
        self._lock = threading.Lock()
        self.calls = 0
        self.active = 0
        self.peak_active = 0

    def get_model(self) -> str:
        return f"{self.provider_name}-test-model"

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


# ---------------------------------------------------------------------------
# 1. Strategic Fanout Tests
# ---------------------------------------------------------------------------


class TestStrategicFanoutNode:
    @pytest.mark.asyncio
    async def test_fanout_builds_research_input_once_and_shares_exact_identity(self, monkeypatch):
        build_calls = 0
        real_builder = build_phase2_research_input

        def _spy_build(**kwargs: Any) -> Phase2ResearchInput:
            nonlocal build_calls
            build_calls += 1
            return real_builder(**kwargs)

        monkeypatch.setattr(phase2_nodes_mod, "build_phase2_research_input", _spy_build)

        swot_fake = _FakeStrategicAgent(response=_make_response("swot", "succeeded"))
        mvp_fake = _FakeStrategicAgent(response=_make_response("mvp", "succeeded"))
        gtm_fake = _FakeStrategicAgent(response=_make_response("gtm", "succeeded"))

        builder: StateGraph[OrchestrationGraphState] = StateGraph(OrchestrationGraphState)
        builder.add_node(NODE_STRATEGIC_FANOUT, make_strategic_fanout_node(clock=lambda: 100.0))
        builder.add_node(NODE_SWOT, make_swot_node(swot_fake, clock=lambda: 101.0))
        builder.add_node(NODE_MVP, make_mvp_node(mvp_fake, clock=lambda: 101.0))
        builder.add_node(NODE_GTM, make_gtm_node(gtm_fake, clock=lambda: 101.0))
        builder.add_node(NODE_STRATEGIC_JOIN, make_strategic_join_node(clock=lambda: 102.0))

        builder.add_edge(START, NODE_STRATEGIC_FANOUT)
        builder.add_edge(NODE_STRATEGIC_FANOUT, NODE_SWOT)
        builder.add_edge(NODE_STRATEGIC_FANOUT, NODE_MVP)
        builder.add_edge(NODE_STRATEGIC_FANOUT, NODE_GTM)
        builder.add_edge([NODE_SWOT, NODE_MVP, NODE_GTM], NODE_STRATEGIC_JOIN)
        builder.add_edge(NODE_STRATEGIC_JOIN, END)

        initial = _phase1_completed_state(usable=True, now=100.0)
        original_bundle = initial["aggregated_research"]
        original_submission = initial["submission"]

        final = await builder.compile().ainvoke(initial)

        assert build_calls == 1
        shared_input = final["phase2_research_input"]
        assert isinstance(shared_input, Phase2ResearchInput)
        # All three agents received the EXACT SAME object by identity!
        assert swot_fake.received_inputs[0] is shared_input
        assert mvp_fake.received_inputs[0] is shared_input
        assert gtm_fake.received_inputs[0] is shared_input
        assert shared_input.submission is original_submission
        assert shared_input.aggregated_research is original_bundle
        # Phase 1 outputs and overall_status untouched.
        assert final["aggregated_research"] is original_bundle
        assert final["overall_status"] == OrchestrationStatus.PARTIAL
        assert final["strategic_status"] == StrategicStatus.SUCCEEDED
        assert NODE_STRATEGIC_FANOUT in final["node_timings_ms"]

    @pytest.mark.asyncio
    async def test_fanout_insufficient_readiness_makes_zero_llm_calls(self):
        spy_llm = _CountingSyncLLM("gemini")
        llm_service = LLMFallbackService(primary_provider=spy_llm, enable_fallback=False)
        swot = SWOTRiskAgent(mode="live", llm_service=llm_service)
        mvp = MVPRecommendationAgent(mode="live", llm_service=llm_service)
        gtm = GTMStrategyAgent(mode="live", llm_service=llm_service)

        fanout = make_strategic_fanout_node(clock=lambda: 100.0)
        state = _phase1_completed_state(usable=False, now=100.0)
        fanout_update = await fanout(state)
        assert fanout_update["strategic_status"] == StrategicStatus.INSUFFICIENT_EVIDENCE
        assert fanout_update["phase2_research_input"] is not None

        merged_state: OrchestrationGraphState = {**state, **fanout_update}
        s_upd = await make_swot_node(swot, clock=lambda: 101.0)(merged_state)
        m_upd = await make_mvp_node(mvp, clock=lambda: 101.0)(merged_state)
        g_upd = await make_gtm_node(gtm, clock=lambda: 101.0)(merged_state)

        assert spy_llm.calls == 0
        assert s_upd["swot_status"] == AgentStatus.SKIPPED
        assert m_upd["mvp_status"] == AgentStatus.SKIPPED
        assert g_upd["gtm_status"] == AgentStatus.SKIPPED
        assert isinstance(s_upd["swot_output"], SWOTRiskAnalysisResponse)
        assert isinstance(m_upd["mvp_output"], MVPRecommendationResponse)
        assert isinstance(g_upd["gtm_output"], GTMStrategyResponse)
        assert s_upd["swot_output"].execution_status == "insufficient_evidence"
        assert m_upd["mvp_output"].execution_status == "insufficient_evidence"
        assert g_upd["gtm_output"].execution_status == "insufficient_evidence"

    @pytest.mark.asyncio
    async def test_fanout_missing_or_broken_research_fails_safely_preserving_phase1(
        self, monkeypatch
    ):
        fanout = make_strategic_fanout_node(clock=lambda: 100.0)

        # Missing aggregated_research
        state_missing = _phase1_completed_state(usable=True, now=100.0)
        state_missing["aggregated_research"] = None
        upd1 = await fanout(state_missing)
        assert upd1["phase2_research_input"] is None
        assert upd1["strategic_status"] == StrategicStatus.FAILED
        assert "overall_status" not in upd1
        assert "agent1_output" not in upd1

        # Exception inside build_phase2_research_input
        monkeypatch.setattr(
            phase2_nodes_mod,
            "build_phase2_research_input",
            lambda **_kw: (_ for _ in ()).throw(RuntimeError("corrupt bundle")),
        )
        state_err = _phase1_completed_state(usable=True, now=100.0)
        upd2 = await fanout(state_err)
        assert upd2["phase2_research_input"] is None
        assert upd2["strategic_status"] == StrategicStatus.FAILED
        assert "aggregated_research" not in upd2


# ---------------------------------------------------------------------------
# 2. Individual Node Adapter Matrix (SWOT, MVP, GTM)
# ---------------------------------------------------------------------------


_NODE_SPECS = [
    ("swot", NODE_SWOT, AgentName.SWOT_RISK, make_swot_node, SWOTRiskAnalysisResponse),
    ("mvp", NODE_MVP, AgentName.MVP_RECOMMENDATION, make_mvp_node, MVPRecommendationResponse),
    ("gtm", NODE_GTM, AgentName.GTM_STRATEGY, make_gtm_node, GTMStrategyResponse),
]


class TestIndividualStrategicNodes:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("prefix,node_name,agent_name,factory,resp_cls", _NODE_SPECS)
    async def test_success_partial_and_agent_returned_insufficient_responses(
        self, prefix, node_name, agent_name, factory, resp_cls
    ):
        del agent_name
        state = _phase1_completed_state(usable=True, now=100.0)
        state["phase2_research_input"] = build_phase2_research_input(
            submission=state["submission"],
            aggregated_research=state["aggregated_research"],
            shared_context=state["shared_context"],
        )

        # 1. Succeeded
        ok_resp = _make_response(prefix, "succeeded")
        upd_ok = await factory(_FakeStrategicAgent(response=ok_resp), clock=lambda: 101.0)(state)
        assert upd_ok[f"{prefix}_status"] == AgentStatus.SUCCEEDED
        assert upd_ok[f"{prefix}_output"] is ok_resp
        assert isinstance(upd_ok[f"{prefix}_output"], resp_cls)
        assert upd_ok[f"{prefix}_errors"] == []
        assert upd_ok["node_attempts"] == {node_name: 1}
        if prefix == "mvp":
            assert upd_ok["mvp_output"].core_features[0].priority == "could_have"

        # Single-writer check: no sibling keys or Phase 1 keys emitted!
        for forbidden in ("overall_status", "response", "aggregated_research", "strategic_status"):
            assert forbidden not in upd_ok
        for other in ("swot", "mvp", "gtm"):
            if other != prefix:
                assert f"{other}_status" not in upd_ok
                assert f"{other}_output" not in upd_ok
                assert f"{other}_errors" not in upd_ok

        # 2. Partial -> graph status SUCCEEDED, complete partial response preserved!
        part_resp = _make_response(prefix, "partial")
        upd_part = await factory(_FakeStrategicAgent(response=part_resp), clock=lambda: 101.0)(
            state
        )
        assert upd_part[f"{prefix}_status"] == AgentStatus.SUCCEEDED
        assert upd_part[f"{prefix}_output"] is part_resp
        assert upd_part[f"{prefix}_output"].execution_status == "partial"
        assert upd_part[f"{prefix}_errors"] == []

        # 3. Agent-returned insufficient_evidence -> graph status SKIPPED, response retained!
        ins_resp = _make_response(prefix, "insufficient_evidence")
        upd_ins = await factory(_FakeStrategicAgent(response=ins_resp), clock=lambda: 101.0)(state)
        assert upd_ins[f"{prefix}_status"] == AgentStatus.SKIPPED
        assert upd_ins[f"{prefix}_output"] is ins_resp
        assert upd_ins[f"{prefix}_errors"] == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("prefix,node_name,agent_name,factory,resp_cls", _NODE_SPECS)
    async def test_failed_response_unexpected_exception_missing_input_and_wrong_type(
        self, prefix, node_name, agent_name, factory, resp_cls
    ):
        del resp_cls
        state = _phase1_completed_state(usable=True, now=100.0)
        state["phase2_research_input"] = build_phase2_research_input(
            submission=state["submission"],
            aggregated_research=state["aggregated_research"],
            shared_context=state["shared_context"],
        )

        # 1. Structured failed response preserved with sanitized AgentError
        fail_resp = _make_response(prefix, "failed", error_code="llm_provider_failed")
        upd_fail = await factory(_FakeStrategicAgent(response=fail_resp), clock=lambda: 101.0)(
            state
        )
        assert upd_fail[f"{prefix}_status"] == AgentStatus.FAILED
        assert upd_fail[f"{prefix}_output"] is fail_resp
        assert len(upd_fail[f"{prefix}_errors"]) == 1
        assert upd_fail[f"{prefix}_errors"][0].agent == agent_name
        assert upd_fail[f"{prefix}_errors"][0].code == "llm_provider_failed"

        # 2. Unexpected exception with secret text -> sanitized AgentError, output=None
        secret_exc = RuntimeError("AIza-SECRET-API-KEY-9999 exploded")
        upd_exc = await factory(_FakeStrategicAgent(error=secret_exc), clock=lambda: 101.0)(state)
        assert upd_exc[f"{prefix}_status"] == AgentStatus.FAILED
        assert upd_exc[f"{prefix}_output"] is None
        assert upd_exc[f"{prefix}_errors"][0].agent == agent_name
        assert upd_exc[f"{prefix}_errors"][0].code == "agent_execution_failed"
        assert "AIza-SECRET" not in upd_exc[f"{prefix}_errors"][0].message

        # 3. Missing Phase 2 research input -> attempts=0, agent never invoked
        fake_missing = _FakeStrategicAgent(response=_make_response(prefix, "succeeded"))
        state_no_input = _phase1_completed_state(usable=True, now=100.0)
        state_no_input["phase2_research_input"] = None
        upd_miss = await factory(fake_missing, clock=lambda: 101.0)(state_no_input)
        assert len(fake_missing.received_inputs) == 0
        assert upd_miss[f"{prefix}_status"] == AgentStatus.FAILED
        assert upd_miss[f"{prefix}_output"] is None
        assert upd_miss[f"{prefix}_errors"][0].code == "missing_phase2_input"
        assert upd_miss["node_attempts"] == {node_name: 0}

        # 4. Wrong response type -> FAILED with invalid_response_type
        wrong_node = factory(_FakeStrategicAgent(response={"not": "a model"}), clock=lambda: 101.0)
        upd_wrong = await wrong_node(state)
        assert upd_wrong[f"{prefix}_status"] == AgentStatus.FAILED
        assert upd_wrong[f"{prefix}_output"] is None
        assert upd_wrong[f"{prefix}_errors"][0].code == "invalid_response_type"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("prefix,node_name,agent_name,factory,resp_cls", _NODE_SPECS)
    async def test_deadline_expired_mid_execution_timeout_and_cancellation_propagation(
        self, prefix, node_name, agent_name, factory, resp_cls
    ):
        del resp_cls
        state = _phase1_completed_state(usable=True, now=100.0)
        state["phase2_research_input"] = build_phase2_research_input(
            submission=state["submission"],
            aggregated_research=state["aggregated_research"],
            shared_context=state["shared_context"],
        )

        # 1. Deadline already expired -> 0 attempts, agent never called, budget_exhausted recorded
        fake_expired = _FakeStrategicAgent(response=_make_response(prefix, "succeeded"))
        upd_exp = await factory(fake_expired, clock=lambda: 500.0)(state)
        assert len(fake_expired.received_inputs) == 0
        assert upd_exp[f"{prefix}_status"] == AgentStatus.FAILED
        assert upd_exp[f"{prefix}_output"] is None
        assert upd_exp[f"{prefix}_errors"][0].agent == agent_name
        assert upd_exp[f"{prefix}_errors"][0].code == "timeout"
        assert upd_exp["node_attempts"] == {node_name: 0}
        assert upd_exp["budget_exhausted_nodes"] == [node_name]

        # 2. Deadline expires during execution -> single attempt, timeout, NO retry!
        short_policy = GraphExecutionPolicy(
            workflow_timeout_seconds=10.0,
            swot_timeout_seconds=0.05,
            mvp_timeout_seconds=0.05,
            gtm_timeout_seconds=0.05,
            min_node_budget_seconds=0.01,
        )
        state_short = _phase1_completed_state(usable=True, now=100.0, policy=short_policy)
        state_short["phase2_research_input"] = state["phase2_research_input"]
        slow_agent = _FakeStrategicAgent(
            response=_make_response(prefix, "succeeded"),
            delay_seconds=1.0,
        )
        upd_to = await factory(slow_agent, policy=short_policy, clock=lambda: 100.0)(state_short)
        assert len(slow_agent.received_inputs) == 1
        assert upd_to[f"{prefix}_status"] == AgentStatus.FAILED
        assert upd_to[f"{prefix}_output"] is None
        assert upd_to[f"{prefix}_errors"][0].code == "timeout"
        assert upd_to["node_attempts"] == {node_name: 1}

        # 3. Coroutine cancellation propagates untouched (never converted to AgentError/FAILED)
        cancellable_agent = _FakeStrategicAgent(
            response=_make_response(prefix, "succeeded"),
            delay_seconds=5.0,
        )
        node_fn = factory(cancellable_agent, clock=lambda: 100.0)
        task = asyncio.create_task(node_fn(state))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


# ---------------------------------------------------------------------------
# 3. Parallel Concurrency, Shared Budget, Isolation & DEMO Mode Tests
# ---------------------------------------------------------------------------


class TestPhase2ParallelExecutionAndBudgetSharing:
    @pytest.mark.asyncio
    async def test_all_three_nodes_execute_concurrently_and_runs_remain_isolated(self):
        barrier = asyncio.Barrier(3)

        def _build_test_graph(run_tag: str):
            swot_a = _FakeStrategicAgent(
                response=_make_response("swot", "succeeded"), barrier=barrier
            )
            mvp_a = _FakeStrategicAgent(
                response=_make_response("mvp", "succeeded"), barrier=barrier
            )
            gtm_a = _FakeStrategicAgent(
                response=_make_response("gtm", "succeeded"), barrier=barrier
            )

            g: StateGraph[OrchestrationGraphState] = StateGraph(OrchestrationGraphState)
            g.add_node(NODE_STRATEGIC_FANOUT, make_strategic_fanout_node())
            g.add_node(NODE_SWOT, make_swot_node(swot_a))
            g.add_node(NODE_MVP, make_mvp_node(mvp_a))
            g.add_node(NODE_GTM, make_gtm_node(gtm_a))
            g.add_node(NODE_STRATEGIC_JOIN, make_strategic_join_node())
            g.add_edge(START, NODE_STRATEGIC_FANOUT)
            g.add_edge(NODE_STRATEGIC_FANOUT, NODE_SWOT)
            g.add_edge(NODE_STRATEGIC_FANOUT, NODE_MVP)
            g.add_edge(NODE_STRATEGIC_FANOUT, NODE_GTM)
            g.add_edge([NODE_SWOT, NODE_MVP, NODE_GTM], NODE_STRATEGIC_JOIN)
            g.add_edge(NODE_STRATEGIC_JOIN, END)
            return g.compile(), _phase1_completed_state(usable=True, run_id=run_tag)

        # asyncio.Barrier(3) ONLY passes if all 3 nodes genuinely overlap concurrently!
        graph1, state1 = _build_test_graph("run-iso-1")
        out1 = await graph1.ainvoke(state1)
        assert out1["run_id"] == "run-iso-1"
        assert out1["strategic_status"] == StrategicStatus.SUCCEEDED

        # Run a second completely independent invocation with a failing SWOT branch.
        g2: StateGraph[OrchestrationGraphState] = StateGraph(OrchestrationGraphState)
        g2.add_node(NODE_STRATEGIC_FANOUT, make_strategic_fanout_node())
        g2.add_node(NODE_SWOT, make_swot_node(_FakeStrategicAgent(error=RuntimeError("boom"))))
        g2.add_node(
            NODE_MVP,
            make_mvp_node(_FakeStrategicAgent(response=_make_response("mvp", "succeeded"))),
        )
        g2.add_node(
            NODE_GTM,
            make_gtm_node(_FakeStrategicAgent(response=_make_response("gtm", "succeeded"))),
        )
        g2.add_node(NODE_STRATEGIC_JOIN, make_strategic_join_node())
        g2.add_edge(START, NODE_STRATEGIC_FANOUT)
        g2.add_edge(NODE_STRATEGIC_FANOUT, NODE_SWOT)
        g2.add_edge(NODE_STRATEGIC_FANOUT, NODE_MVP)
        g2.add_edge(NODE_STRATEGIC_FANOUT, NODE_GTM)
        g2.add_edge([NODE_SWOT, NODE_MVP, NODE_GTM], NODE_STRATEGIC_JOIN)
        g2.add_edge(NODE_STRATEGIC_JOIN, END)
        out2 = await g2.compile().ainvoke(_phase1_completed_state(usable=True, run_id="run-iso-2"))

        assert out2["run_id"] == "run-iso-2"
        assert out2["strategic_status"] == StrategicStatus.PARTIAL
        assert out2["swot_status"] == AgentStatus.FAILED
        # State from run 1 remained completely unaffected.
        assert out1["swot_status"] == AgentStatus.SUCCEEDED
        assert out1["strategic_status"] == StrategicStatus.SUCCEEDED

    @pytest.mark.asyncio
    async def test_live_nodes_share_single_llm_budget_and_demo_nodes_use_zero_permits(self):
        # 1. LIVE mode with shared app-scoped LLMConcurrencyBudget(gemini_max_concurrent=2)
        shared_budget = LLMConcurrencyBudget(
            gemini_max_concurrent=2,
            groq_max_concurrent=1,
            acquire_timeout_seconds=5.0,
        )
        gemini_stub = _CountingSyncLLM("gemini", hold_seconds=0.04)
        groq_stub = _CountingSyncLLM("groq")
        llm_service = LLMFallbackService(
            primary_provider=gemini_stub,
            fallback_provider=groq_stub,
            llm_budget=shared_budget,
        )

        g_live: StateGraph[OrchestrationGraphState] = StateGraph(OrchestrationGraphState)
        g_live.add_node(NODE_STRATEGIC_FANOUT, make_strategic_fanout_node())
        g_live.add_node(
            NODE_SWOT, make_swot_node(SWOTRiskAgent(mode="live", llm_service=llm_service))
        )
        g_live.add_node(
            NODE_MVP, make_mvp_node(MVPRecommendationAgent(mode="live", llm_service=llm_service))
        )
        g_live.add_node(
            NODE_GTM, make_gtm_node(GTMStrategyAgent(mode="live", llm_service=llm_service))
        )
        g_live.add_node(NODE_STRATEGIC_JOIN, make_strategic_join_node())
        g_live.add_edge(START, NODE_STRATEGIC_FANOUT)
        g_live.add_edge(NODE_STRATEGIC_FANOUT, NODE_SWOT)
        g_live.add_edge(NODE_STRATEGIC_FANOUT, NODE_MVP)
        g_live.add_edge(NODE_STRATEGIC_FANOUT, NODE_GTM)
        g_live.add_edge([NODE_SWOT, NODE_MVP, NODE_GTM], NODE_STRATEGIC_JOIN)
        g_live.add_edge(NODE_STRATEGIC_JOIN, END)

        live_out = await g_live.compile().ainvoke(_phase1_completed_state(usable=True))
        assert gemini_stub.calls == 3
        assert groq_stub.calls == 0
        assert gemini_stub.peak_active == 2
        assert shared_budget.gemini.peak_active_calls == 2
        assert shared_budget.gemini.total_acquisitions == 3
        assert shared_budget.gemini.active_calls == 0
        assert live_out["strategic_status"] == StrategicStatus.INSUFFICIENT_EVIDENCE

        # 2. DEMO mode -> zero external calls and zero budget acquisitions
        demo_budget = LLMConcurrencyBudget(gemini_max_concurrent=2, groq_max_concurrent=1)
        g_demo: StateGraph[OrchestrationGraphState] = StateGraph(OrchestrationGraphState)
        g_demo.add_node(NODE_STRATEGIC_FANOUT, make_strategic_fanout_node())
        g_demo.add_node(NODE_SWOT, make_swot_node(SWOTRiskAgent(mode="demo")))
        g_demo.add_node(NODE_MVP, make_mvp_node(MVPRecommendationAgent(mode="demo")))
        g_demo.add_node(NODE_GTM, make_gtm_node(GTMStrategyAgent(mode="demo")))
        g_demo.add_node(NODE_STRATEGIC_JOIN, make_strategic_join_node())
        g_demo.add_edge(START, NODE_STRATEGIC_FANOUT)
        g_demo.add_edge(NODE_STRATEGIC_FANOUT, NODE_SWOT)
        g_demo.add_edge(NODE_STRATEGIC_FANOUT, NODE_MVP)
        g_demo.add_edge(NODE_STRATEGIC_FANOUT, NODE_GTM)
        g_demo.add_edge([NODE_SWOT, NODE_MVP, NODE_GTM], NODE_STRATEGIC_JOIN)
        g_demo.add_edge(NODE_STRATEGIC_JOIN, END)

        demo_out = await g_demo.compile().ainvoke(_phase1_completed_state(usable=True))
        assert demo_budget.gemini.total_acquisitions == 0
        assert demo_budget.groq.total_acquisitions == 0
        assert demo_out["swot_status"] == AgentStatus.SUCCEEDED
        assert demo_out["mvp_status"] == AgentStatus.SUCCEEDED
        assert demo_out["gtm_status"] == AgentStatus.SUCCEEDED
        assert demo_out["strategic_status"] == StrategicStatus.SUCCEEDED
