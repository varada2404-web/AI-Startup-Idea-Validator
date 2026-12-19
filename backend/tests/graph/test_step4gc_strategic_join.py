"""Focused offline tests for Step 4G-C: strategic_join deterministic outcome consolidation.

Covers:
- All three succeed -> SUCCEEDED
- One partial + two succeeded -> PARTIAL (all responses preserved)
- One failure + two succeeded -> PARTIAL
- Two failures + one succeeded -> PARTIAL
- All three fail -> FAILED
- All three insufficient evidence -> INSUFFICIENT_EVIDENCE (non-failure)
- Mixed insufficient evidence + failures (no usable result) -> FAILED
- Mixed insufficient evidence + one partial/succeeded -> PARTIAL
- Defensive guard when status is SUCCEEDED with output=None
- Preservation of Phase 1 outputs and overall_status across every scenario
"""

from __future__ import annotations

import pytest

from app.agents.gtm_strategy import GTMStrategyResponse
from app.agents.mvp_recommendation import MVPRecommendationResponse
from app.agents.orchestrator.schemas import (
    AgentError,
    AgentName,
    AgentStatus,
    OrchestrationStatus,
    StartupSubmission,
)
from app.agents.swot_risk import SWOTRiskAnalysisResponse
from app.graph.aggregator import aggregate_research_outputs
from app.graph.phase2_nodes import make_strategic_join_node, resolve_strategic_status
from app.graph.routing import NODE_STRATEGIC_JOIN
from app.graph.state import OrchestrationGraphState, StrategicStatus, create_initial_state


def _base_state(
    overall: OrchestrationStatus = OrchestrationStatus.SUCCEEDED,
) -> OrchestrationGraphState:
    sub = StartupSubmission(
        run_id="run-join-4gc",
        idea="AI-assisted inventory forecasting app for independent retail shops in India.",
        target_geography="India",
        target_customer="Independent retail shop owners",
    )
    state = create_initial_state(sub, now=100.0)
    state["overall_status"] = overall
    state["aggregated_research"] = aggregate_research_outputs(
        agent1_status=AgentStatus.FAILED,
        agent1_output=None,
        agent2_status=AgentStatus.FAILED,
        agent2_output=None,
        agent3_status=AgentStatus.FAILED,
        agent3_output=None,
    )
    return state


def _swot(exec_status: str) -> SWOTRiskAnalysisResponse:
    st_map = {
        "succeeded": ("completed", "medium", "SWOT ok"),
        "partial": ("partial", "low", "SWOT partial"),
        "insufficient_evidence": ("insufficient_evidence", "insufficient", None),
        "failed": ("unavailable", "insufficient", None),
    }
    st, conf, summary = st_map[exec_status]
    return SWOTRiskAnalysisResponse(
        execution_status=exec_status,  # type: ignore[arg-type]
        status=st,  # type: ignore[arg-type]
        summary=summary,
        confidence=conf,  # type: ignore[arg-type]
        missing_information=["No evidence."] if exec_status == "insufficient_evidence" else [],
        limitations=["Failed."] if exec_status == "failed" else [],
    )


def _mvp(exec_status: str) -> MVPRecommendationResponse:
    st_map = {
        "succeeded": ("completed", "medium", "MVP ok"),
        "partial": ("partial", "low", "MVP partial"),
        "insufficient_evidence": ("insufficient_evidence", "insufficient", None),
        "failed": ("unavailable", "insufficient", None),
    }
    st, conf, summary = st_map[exec_status]
    return MVPRecommendationResponse(
        execution_status=exec_status,  # type: ignore[arg-type]
        status=st,  # type: ignore[arg-type]
        summary=summary,
        confidence=conf,  # type: ignore[arg-type]
        missing_information=["No evidence."] if exec_status == "insufficient_evidence" else [],
        limitations=["Failed."] if exec_status == "failed" else [],
    )


def _gtm(exec_status: str) -> GTMStrategyResponse:
    st_map = {
        "succeeded": ("completed", "medium", "GTM ok"),
        "partial": ("partial", "low", "GTM partial"),
        "insufficient_evidence": ("insufficient_evidence", "insufficient", None),
        "failed": ("unavailable", "insufficient", None),
    }
    st, conf, summary = st_map[exec_status]
    return GTMStrategyResponse(
        execution_status=exec_status,  # type: ignore[arg-type]
        status=st,  # type: ignore[arg-type]
        summary=summary,
        confidence=conf,  # type: ignore[arg-type]
        missing_information=["No evidence."] if exec_status == "insufficient_evidence" else [],
        limitations=["Failed."] if exec_status == "failed" else [],
    )


class TestStrategicJoinNode:
    @pytest.mark.asyncio
    async def test_all_three_succeed(self):
        state = _base_state()
        state["swot_status"], state["swot_output"] = AgentStatus.SUCCEEDED, _swot("succeeded")
        state["mvp_status"], state["mvp_output"] = AgentStatus.SUCCEEDED, _mvp("succeeded")
        state["gtm_status"], state["gtm_output"] = AgentStatus.SUCCEEDED, _gtm("succeeded")

        join_fn = make_strategic_join_node(clock=lambda: 110.0)
        upd = await join_fn(state)

        assert upd["strategic_status"] == StrategicStatus.SUCCEEDED
        assert NODE_STRATEGIC_JOIN in upd["node_timings_ms"]
        assert "overall_status" not in upd
        assert "aggregated_research" not in upd
        assert "swot_output" not in upd

    @pytest.mark.asyncio
    async def test_one_partial_and_two_succeeded_yields_partial_and_preserves_outputs(self):
        state = _base_state()
        state["swot_status"], state["swot_output"] = AgentStatus.SUCCEEDED, _swot("partial")
        state["mvp_status"], state["mvp_output"] = AgentStatus.SUCCEEDED, _mvp("succeeded")
        state["gtm_status"], state["gtm_output"] = AgentStatus.SUCCEEDED, _gtm("succeeded")

        upd = await make_strategic_join_node(clock=lambda: 110.0)(state)
        assert upd["strategic_status"] == StrategicStatus.PARTIAL
        assert state["swot_output"] is not None
        assert state["mvp_output"] is not None
        assert state["gtm_output"] is not None

    @pytest.mark.asyncio
    async def test_one_failure_and_two_succeeded_yields_partial(self):
        state = _base_state(overall=OrchestrationStatus.SUCCEEDED)
        state["swot_status"], state["swot_output"] = AgentStatus.SUCCEEDED, _swot("succeeded")
        state["mvp_status"], state["mvp_output"] = AgentStatus.SUCCEEDED, _mvp("succeeded")
        state["gtm_status"], state["gtm_output"] = AgentStatus.FAILED, _gtm("failed")
        state["gtm_errors"] = [
            AgentError(agent=AgentName.GTM_STRATEGY, code="timeout", message="Timed out.")
        ]

        upd = await make_strategic_join_node(clock=lambda: 110.0)(state)
        assert upd["strategic_status"] == StrategicStatus.PARTIAL
        assert state["overall_status"] == OrchestrationStatus.SUCCEEDED

    @pytest.mark.asyncio
    async def test_two_failures_and_one_succeeded_yields_partial(self):
        state = _base_state()
        state["swot_status"], state["swot_output"] = AgentStatus.FAILED, None
        state["mvp_status"], state["mvp_output"] = AgentStatus.SUCCEEDED, _mvp("succeeded")
        state["gtm_status"], state["gtm_output"] = AgentStatus.FAILED, None

        upd = await make_strategic_join_node(clock=lambda: 110.0)(state)
        assert upd["strategic_status"] == StrategicStatus.PARTIAL

    @pytest.mark.asyncio
    async def test_all_three_fail_yields_failed_without_touching_phase1(self):
        state = _base_state(overall=OrchestrationStatus.SUCCEEDED)
        state["swot_status"], state["swot_output"] = AgentStatus.FAILED, _swot("failed")
        state["mvp_status"], state["mvp_output"] = AgentStatus.FAILED, None
        state["gtm_status"], state["gtm_output"] = AgentStatus.FAILED, None

        upd = await make_strategic_join_node(clock=lambda: 110.0)(state)
        assert upd["strategic_status"] == StrategicStatus.FAILED
        assert "overall_status" not in upd
        assert state["overall_status"] == OrchestrationStatus.SUCCEEDED

    @pytest.mark.asyncio
    async def test_all_three_insufficient_evidence_yields_non_failure_status(self):
        state = _base_state(overall=OrchestrationStatus.FAILED)
        state["swot_status"], state["swot_output"] = (
            AgentStatus.SKIPPED,
            _swot("insufficient_evidence"),
        )
        state["mvp_status"], state["mvp_output"] = (
            AgentStatus.SKIPPED,
            _mvp("insufficient_evidence"),
        )
        state["gtm_status"], state["gtm_output"] = (
            AgentStatus.SKIPPED,
            _gtm("insufficient_evidence"),
        )

        upd = await make_strategic_join_node(clock=lambda: 110.0)(state)
        assert upd["strategic_status"] == StrategicStatus.INSUFFICIENT_EVIDENCE
        assert upd["strategic_status"] != StrategicStatus.FAILED

    @pytest.mark.asyncio
    async def test_mixed_insufficient_evidence_and_failures_without_usable_output_yields_failed(
        self,
    ):
        state = _base_state()
        state["swot_status"], state["swot_output"] = (
            AgentStatus.SKIPPED,
            _swot("insufficient_evidence"),
        )
        state["mvp_status"], state["mvp_output"] = AgentStatus.FAILED, None
        state["gtm_status"], state["gtm_output"] = (
            AgentStatus.SKIPPED,
            _gtm("insufficient_evidence"),
        )

        assert resolve_strategic_status(state) == StrategicStatus.FAILED

    @pytest.mark.asyncio
    async def test_mixed_insufficient_evidence_and_one_partial_yields_partial(self):
        state = _base_state()
        state["swot_status"], state["swot_output"] = AgentStatus.SUCCEEDED, _swot("partial")
        state["mvp_status"], state["mvp_output"] = (
            AgentStatus.SKIPPED,
            _mvp("insufficient_evidence"),
        )
        state["gtm_status"], state["gtm_output"] = (
            AgentStatus.SKIPPED,
            _gtm("insufficient_evidence"),
        )

        assert resolve_strategic_status(state) == StrategicStatus.PARTIAL

    def test_succeeded_status_with_none_output_treated_as_failure_deterministically(self):
        state = _base_state()
        state["swot_status"], state["swot_output"] = AgentStatus.SUCCEEDED, None
        state["mvp_status"], state["mvp_output"] = AgentStatus.SUCCEEDED, None
        state["gtm_status"], state["gtm_output"] = AgentStatus.SUCCEEDED, None

        assert resolve_strategic_status(state) == StrategicStatus.FAILED
        assert resolve_strategic_status(state) == StrategicStatus.FAILED
