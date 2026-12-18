"""Focused tests for Step 4G-B: Phase 2 graph state, contracts, and execution policies.

Covers:
- Phase 2 shared input (`phase2_research_input`) and independent `strategic_status`
- Concrete SWOT/MVP/GTM response storage in `OrchestrationGraphState` without down-conversion
  (specifically verifying MVP `could_have` feature priority survives LangGraph execution)
- Single-writer LastValue ownership vs unchanged shared metadata reducers
- `AgentName` extension and `AgentError` serialization compatibility
- Phase 2 execution policies (zero default retries, deadline-bounded timeouts,
  cancellation classification, unchanged Phase 1 policies)
- Fresh-process bidirectional import safety across graph and strategic agent modules
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path

import pytest
from langgraph.channels.binop import BinaryOperatorAggregate
from langgraph.channels.last_value import LastValue
from langgraph.errors import InvalidUpdateError
from langgraph.graph import END, START, StateGraph

from app.agents.gtm_strategy import GTMStrategyResponse
from app.agents.mvp_recommendation import MVPFeatureSpec, MVPRecommendationResponse
from app.agents.orchestrator.schemas import (
    AgentError,
    AgentName,
    AgentStatus,
    OrchestrationStatus,
    StartupSubmission,
)
from app.agents.swot_risk import SWOTRiskAnalysisResponse
from app.graph.aggregator import aggregate_research_outputs
from app.graph.grounding import build_phase2_research_input
from app.graph.policies import (
    BOUNDED_RETRY_EXECUTION_POLICY,
    DEFAULT_EXECUTION_POLICY,
    DEMO_EXECUTION_POLICY,
    LIVE_EXECUTION_POLICY,
    ErrorCategory,
    GraphExecutionPolicy,
    classify_exception,
    evaluate_retry_eligibility,
    phase2_node_timeout,
)
from app.graph.state import (
    OrchestrationGraphState,
    StrategicStatus,
    create_initial_state,
    merge_budget_exhausted_nodes,
    merge_execution_metadata,
    merge_node_attempts,
    merge_node_retries,
    merge_node_timings,
)
from app.providers.llm_budget import LLMConcurrencyCancelledError, LLMConcurrencyTimeoutError

_BACKEND_DIR = str(Path(__file__).resolve().parents[2])


def _submission(run_id: str = "step4gb-run-1") -> StartupSubmission:
    return StartupSubmission(
        run_id=run_id,
        idea="AI-assisted inventory forecasting app for independent retail shops in India.",
        target_geography="India",
        target_customer="Independent retail shop owners",
    )


# ---------------------------------------------------------------------------
# 1. Graph State & Concrete Phase 2 Output Tests
# ---------------------------------------------------------------------------


class TestPhase2GraphStateFoundation:
    def test_initial_state_preserves_phase1_defaults_and_adds_phase2_defaults(self):
        sub = _submission()
        state = create_initial_state(sub, policy=DEFAULT_EXECUTION_POLICY, now=200.0)

        # Phase 1 defaults remain unchanged.
        assert state["run_id"] == sub.run_id
        assert state["agent1_status"] == AgentStatus.IDLE
        assert state["agent2_status"] == AgentStatus.WAITING
        assert state["agent3_status"] == AgentStatus.WAITING
        assert state["overall_status"] is None
        assert state["response"] is None

        # New Step 4G-B Phase 2 defaults.
        assert state["phase2_research_input"] is None
        assert state["strategic_status"] == StrategicStatus.NOT_STARTED
        assert state["strategic_status"] == "not_started"
        assert state["swot_status"] == AgentStatus.WAITING
        assert state["swot_output"] is None
        assert state["swot_errors"] == []
        assert state["mvp_status"] == AgentStatus.WAITING
        assert state["mvp_output"] is None
        assert state["mvp_errors"] == []
        assert state["gtm_status"] == AgentStatus.WAITING
        assert state["gtm_output"] is None
        assert state["gtm_errors"] == []

    def test_strategic_status_enum_values_and_independence_from_overall_status(self):
        assert [s.value for s in StrategicStatus] == [
            "not_started",
            "running",
            "succeeded",
            "partial",
            "insufficient_evidence",
            "failed",
        ]
        state = create_initial_state(_submission(), now=100.0)
        state["overall_status"] = OrchestrationStatus.SUCCEEDED
        state["strategic_status"] = StrategicStatus.FAILED
        assert state["overall_status"] == OrchestrationStatus.SUCCEEDED
        assert state["strategic_status"] == StrategicStatus.FAILED

    @pytest.mark.asyncio
    async def test_concrete_phase2_responses_and_mvp_could_have_survive_langgraph_state(self):
        sub = _submission()
        bundle = aggregate_research_outputs(
            agent1_status=AgentStatus.FAILED,
            agent1_output=None,
            agent2_status=AgentStatus.FAILED,
            agent2_output=None,
            agent3_status=AgentStatus.FAILED,
            agent3_output=None,
        )
        p2_input = build_phase2_research_input(submission=sub, aggregated_research=bundle)

        swot_resp = SWOTRiskAnalysisResponse(
            execution_status="insufficient_evidence",
            status="insufficient_evidence",
            confidence="insufficient",
            missing_information=["No usable Phase 1 evidence available."],
        )
        mvp_resp = MVPRecommendationResponse(
            execution_status="succeeded",
            status="partial",
            summary="Minimal reorder MVP with could_have feature.",
            confidence="low",
            core_features=[
                MVPFeatureSpec(
                    feature_id="feat_optional_export",
                    name="CSV sales export",
                    description="Export weekly reorder summaries to CSV.",
                    user_problem_addressed="Offline owner reporting",
                    priority="could_have",
                    rationale="Useful secondary capability after core alerts.",
                    epistemic_type="assumption_or_hypothesis",
                    confidence="low",
                )
            ],
        )
        gtm_resp = GTMStrategyResponse(
            execution_status="insufficient_evidence",
            status="insufficient_evidence",
            confidence="insufficient",
            missing_information=["No usable Phase 1 evidence available."],
        )

        # Build a minimal test graph (not production topology) to verify LangGraph
        # LastValue channels carry concrete responses without down-conversion.
        builder: StateGraph[OrchestrationGraphState] = StateGraph(OrchestrationGraphState)

        async def _prep(state: OrchestrationGraphState) -> OrchestrationGraphState:
            del state
            return {
                "phase2_research_input": p2_input,
                "strategic_status": StrategicStatus.RUNNING,
                "overall_status": OrchestrationStatus.PARTIAL,
            }

        async def _swot_branch(state: OrchestrationGraphState) -> OrchestrationGraphState:
            assert state["phase2_research_input"] is p2_input
            return {
                "swot_status": AgentStatus.SUCCEEDED,
                "swot_output": swot_resp,
                "node_timings_ms": {"swot_risk": 12},
                "node_attempts": {"swot_risk": 1},
            }

        async def _mvp_branch(state: OrchestrationGraphState) -> OrchestrationGraphState:
            assert state["phase2_research_input"] is p2_input
            return {
                "mvp_status": AgentStatus.SUCCEEDED,
                "mvp_output": mvp_resp,
                "node_timings_ms": {"mvp_recommendation": 18},
                "node_attempts": {"mvp_recommendation": 1},
            }

        async def _gtm_branch(state: OrchestrationGraphState) -> OrchestrationGraphState:
            assert state["phase2_research_input"] is p2_input
            return {
                "gtm_status": AgentStatus.FAILED,
                "gtm_output": gtm_resp,
                "gtm_errors": [
                    AgentError(
                        agent=AgentName.GTM_STRATEGY,
                        code="timeout",
                        message="GTM Strategy timed out.",
                    )
                ],
                "node_timings_ms": {"gtm_strategy": 25},
                "node_attempts": {"gtm_strategy": 1},
            }

        async def _join(state: OrchestrationGraphState) -> OrchestrationGraphState:
            del state
            return {"strategic_status": StrategicStatus.PARTIAL}

        builder.add_node("prep", _prep)
        builder.add_node("swot", _swot_branch)
        builder.add_node("mvp", _mvp_branch)
        builder.add_node("gtm", _gtm_branch)
        builder.add_node("join", _join)

        builder.add_edge(START, "prep")
        builder.add_edge("prep", "swot")
        builder.add_edge("prep", "mvp")
        builder.add_edge("prep", "gtm")
        builder.add_edge(["swot", "mvp", "gtm"], "join")
        builder.add_edge("join", END)

        compiled = builder.compile()
        final = await compiled.ainvoke(create_initial_state(sub, now=100.0))

        assert final["phase2_research_input"] is p2_input
        assert final["overall_status"] == OrchestrationStatus.PARTIAL
        assert final["strategic_status"] == StrategicStatus.PARTIAL
        assert isinstance(final["swot_output"], SWOTRiskAnalysisResponse)
        assert isinstance(final["mvp_output"], MVPRecommendationResponse)
        assert isinstance(final["gtm_output"], GTMStrategyResponse)
        # Critical MVP rule: `could_have` must survive verbatim without down-conversion!
        assert final["mvp_output"].core_features[0].priority == "could_have"
        assert final["gtm_errors"][0].agent == AgentName.GTM_STRATEGY
        assert final["node_timings_ms"] == {
            "swot_risk": 12,
            "mvp_recommendation": 18,
            "gtm_strategy": 25,
        }
        assert final["node_attempts"] == {
            "swot_risk": 1,
            "mvp_recommendation": 1,
            "gtm_strategy": 1,
        }

    @pytest.mark.asyncio
    async def test_phase2_fields_remain_single_writer_and_reducers_stay_unchanged(self):
        builder: StateGraph[OrchestrationGraphState] = StateGraph(OrchestrationGraphState)
        builder.add_node("noop", lambda state: {})
        builder.add_edge(START, "noop")
        builder.add_edge("noop", END)
        compiled = builder.compile()

        expected_reducers = {
            "execution_metadata": merge_execution_metadata,
            "node_timings_ms": merge_node_timings,
            "node_attempts": merge_node_attempts,
            "node_retries": merge_node_retries,
            "budget_exhausted_nodes": merge_budget_exhausted_nodes,
        }
        for name, op in expected_reducers.items():
            assert isinstance(compiled.channels[name], BinaryOperatorAggregate)
            assert compiled.channels[name].operator is op

        for single_writer_field in (
            "phase2_research_input",
            "strategic_status",
            "swot_status",
            "swot_output",
            "swot_errors",
            "mvp_status",
            "mvp_output",
            "mvp_errors",
            "gtm_status",
            "gtm_output",
            "gtm_errors",
        ):
            assert isinstance(compiled.channels[single_writer_field], LastValue)

        # Concurrent writes to the same single-writer Phase 2 slot must fail fast.
        conflict_builder: StateGraph[OrchestrationGraphState] = StateGraph(OrchestrationGraphState)
        conflict_builder.add_node("a", lambda s: {"strategic_status": StrategicStatus.RUNNING})
        conflict_builder.add_node("b", lambda s: {"strategic_status": StrategicStatus.FAILED})
        conflict_builder.add_edge(START, "a")
        conflict_builder.add_edge(START, "b")
        conflict_builder.add_edge(["a", "b"], END)
        conflict_graph = conflict_builder.compile()

        with pytest.raises(InvalidUpdateError):
            await conflict_graph.ainvoke(create_initial_state(_submission(), now=100.0))


# ---------------------------------------------------------------------------
# 2. Agent Identity & Error Contract Tests
# ---------------------------------------------------------------------------


class TestAgentIdentityAndErrors:
    def test_agent_name_preserves_phase1_values_and_adds_strategic_identities(self):
        assert AgentName.AGENT1 == "agent1"
        assert AgentName.AGENT2 == "agent2"
        assert AgentName.AGENT3 == "agent3"
        assert AgentName.SWOT_RISK == "swot_risk"
        assert AgentName.MVP_RECOMMENDATION == "mvp_recommendation"
        assert AgentName.GTM_STRATEGY == "gtm_strategy"

        for agent in (
            AgentName.AGENT1,
            AgentName.AGENT2,
            AgentName.AGENT3,
            AgentName.SWOT_RISK,
            AgentName.MVP_RECOMMENDATION,
            AgentName.GTM_STRATEGY,
        ):
            err = AgentError(agent=agent, code="timeout", message=f"{agent.value} timed out.")
            dumped = err.model_dump(mode="json")
            assert dumped["agent"] == agent.value
            reloaded = AgentError.model_validate(dumped)
            assert reloaded.agent == agent


# ---------------------------------------------------------------------------
# 3. Phase 2 Execution Policy Tests
# ---------------------------------------------------------------------------


class TestPhase2ExecutionPolicies:
    def test_phase2_retry_defaults_are_zero_and_phase1_policies_unchanged(self):
        # Phase 1 defaults preserved verbatim.
        assert DEFAULT_EXECUTION_POLICY.workflow_timeout_seconds == 300.0
        assert DEFAULT_EXECUTION_POLICY.agent1_timeout_seconds == 120.0
        assert DEFAULT_EXECUTION_POLICY.agent2_timeout_seconds == 120.0
        assert DEFAULT_EXECUTION_POLICY.agent3_timeout_seconds == 90.0
        assert DEFAULT_EXECUTION_POLICY.min_node_budget_seconds == 5.0
        assert DEFAULT_EXECUTION_POLICY.retries_enabled is False

        assert DEMO_EXECUTION_POLICY.retries_enabled is False
        assert LIVE_EXECUTION_POLICY.agent1_max_retries == 1
        assert LIVE_EXECUTION_POLICY.agent2_max_retries == 0
        assert LIVE_EXECUTION_POLICY.agent3_max_retries == 0
        assert BOUNDED_RETRY_EXECUTION_POLICY == LIVE_EXECUTION_POLICY

        # Phase 2 retry counts default to 0 across all presets.
        for policy in (
            DEFAULT_EXECUTION_POLICY,
            DEMO_EXECUTION_POLICY,
            LIVE_EXECUTION_POLICY,
        ):
            assert policy.swot_max_retries == 0
            assert policy.mvp_max_retries == 0
            assert policy.gtm_max_retries == 0
            assert policy.swot_timeout_seconds == 90.0
            assert policy.mvp_timeout_seconds == 90.0
            assert policy.gtm_timeout_seconds == 90.0
            for agent in ("swot_risk", "mvp_recommendation", "gtm_strategy"):
                assert policy.max_retries_for_phase2_agent(agent) == 0
                assert policy.timeout_for_phase2_agent(agent) == 90.0

        with pytest.raises(ValueError):
            DEFAULT_EXECUTION_POLICY.timeout_for_phase2_agent("unknown_agent")
        with pytest.raises(ValueError):
            DEFAULT_EXECUTION_POLICY.max_retries_for_phase2_agent("unknown_agent")

    def test_phase2_timeout_bounded_by_workflow_deadline_and_expired_fails_closed(self):
        policy = GraphExecutionPolicy(
            workflow_timeout_seconds=300.0,
            swot_timeout_seconds=90.0,
            mvp_timeout_seconds=75.0,
            gtm_timeout_seconds=60.0,
            min_node_budget_seconds=5.0,
        )
        deadline = 400.0

        # Plenty of budget remaining -> uses configured Phase 2 timeout.
        assert phase2_node_timeout(policy, "swot_risk", deadline, now=200.0) == 90.0
        assert phase2_node_timeout(policy, "mvp_recommendation", deadline, now=200.0) == 75.0
        assert phase2_node_timeout(policy, "gtm_strategy", deadline, now=200.0) == 60.0

        # Tight remaining budget -> clamped to remaining workflow seconds.
        assert phase2_node_timeout(policy, "swot_risk", deadline, now=360.0) == 40.0

        # Below min_node_budget_seconds or expired -> fails closed (None).
        assert phase2_node_timeout(policy, "swot_risk", deadline, now=396.0) is None
        assert phase2_node_timeout(policy, "mvp_recommendation", deadline, now=400.0) is None
        assert phase2_node_timeout(policy, "gtm_strategy", deadline, now=450.0) is None
        assert phase2_node_timeout(policy, "swot_risk", float("nan"), now=200.0) is None

    def test_cancellation_and_sync_worker_timeout_never_become_retryable(self):
        for exc in (asyncio.CancelledError(), LLMConcurrencyCancelledError("gemini")):
            cls = classify_exception(exc)
            assert cls.category == ErrorCategory.CANCELLED
            assert cls.safe_code == "cancelled"
            assert cls.retryable is False
            assert cls.retry_hint == "none"

            decision = evaluate_retry_eligibility(
                exc,
                cls,
                is_sync_node=True,
                sync_worker_may_be_running=False,
                retries_used=0,
                max_retries=2,
                policy=DEFAULT_EXECUTION_POLICY,
                deadline_monotonic=1000.0,
                now=100.0,
            )
            assert decision.should_retry is False
            assert decision.reason == "cancelled"

        # Acquisition timeout classifies as TIMEOUT, and sync worker timeout never retries.
        timeout_exc = LLMConcurrencyTimeoutError("gemini", 30.0)
        t_cls = classify_exception(timeout_exc)
        assert t_cls.category == ErrorCategory.TIMEOUT
        assert t_cls.safe_code == "timeout"

        sync_decision = evaluate_retry_eligibility(
            timeout_exc,
            t_cls,
            is_sync_node=True,
            sync_worker_may_be_running=True,
            retries_used=0,
            max_retries=1,
            policy=DEFAULT_EXECUTION_POLICY,
            deadline_monotonic=1000.0,
            now=100.0,
        )
        assert sync_decision.should_retry is False
        assert sync_decision.reason == "sync_worker_timeout_unsafe"


# ---------------------------------------------------------------------------
# 4. Fresh-Process Bidirectional Import Safety Tests
# ---------------------------------------------------------------------------


class TestBidirectionalImportSafety:
    @pytest.mark.parametrize(
        "import_stmt",
        [
            (
                "from app.graph.state import OrchestrationGraphState, StrategicStatus; "
                "from app.agents.swot_risk import SWOTRiskAgent, SWOTRiskAnalysisResponse; "
                "from app.agents.mvp_recommendation import (MVPRecommendationAgent, "
                "MVPRecommendationResponse); "
                "from app.agents.gtm_strategy import GTMStrategyAgent, GTMStrategyResponse"
            ),
            (
                "from app.agents.swot_risk import SWOTRiskAgent, SWOTRiskAnalysisResponse; "
                "from app.graph.state import OrchestrationGraphState, StrategicStatus"
            ),
            (
                "from app.agents.mvp_recommendation import (MVPRecommendationAgent, "
                "MVPRecommendationResponse); "
                "from app.graph.state import OrchestrationGraphState, StrategicStatus"
            ),
            (
                "from app.agents.gtm_strategy import GTMStrategyAgent, GTMStrategyResponse; "
                "from app.graph.state import OrchestrationGraphState, StrategicStatus"
            ),
            (
                "from app.agents.orchestrator.schemas import AgentError, AgentName; "
                "import app.graph; import app.main"
            ),
            (
                "import app.main; "
                "from app.graph.state import OrchestrationGraphState, StrategicStatus; "
                "from app.graph.policies import phase2_node_timeout"
            ),
        ],
    )
    def test_fresh_process_bidirectional_imports_have_no_cycles(self, import_stmt: str):
        code = f"import sys; sys.path.insert(0, {_BACKEND_DIR!r}); {import_stmt}; print('OK')"
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, f"Import failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        assert "OK" in proc.stdout
