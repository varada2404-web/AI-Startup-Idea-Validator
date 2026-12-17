"""Conditional routing for the LangGraph shadow orchestrator."""

from __future__ import annotations

from typing import Literal

from app.agents.orchestrator.schemas import AgentStatus
from app.graph.state import OrchestrationGraphState

NODE_AGENT1 = "agent1"
NODE_AGENT2 = "agent2"
NODE_AGENT3 = "agent3"
NODE_AGGREGATE = "aggregate"
NODE_RESEARCH_JOIN = "research_join"
NODE_STRATEGIC_FANOUT = "strategic_fanout"
NODE_SWOT = "swot_risk"
NODE_MVP = "mvp_recommendation"
NODE_GTM = "gtm_strategy"
NODE_STRATEGIC_JOIN = "strategic_join"
NODE_FINAL_EVALUATION = "final_evaluation_composer"


def route_after_agent1(
    state: OrchestrationGraphState,
) -> Literal["agent2", "aggregate"]:
    """Advance to Agent 2 only when Agent 1 execution succeeded."""
    if state.get("agent1_status") == AgentStatus.SUCCEEDED:
        return NODE_AGENT2
    return NODE_AGGREGATE


def route_after_agent2(
    state: OrchestrationGraphState,
) -> Literal["agent3", "aggregate"]:
    """Advance to Agent 3 when Agent 2 completed (including partial market evidence)."""
    if state.get("agent2_status") == AgentStatus.SUCCEEDED:
        return NODE_AGENT3
    return NODE_AGGREGATE
