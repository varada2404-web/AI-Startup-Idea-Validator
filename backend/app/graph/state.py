"""Typed LangGraph state definition for the shadow multi-agent orchestrator."""

from __future__ import annotations

import math
import time
from typing import Literal, TypedDict

from app.agents.competitor_analysis.schemas import CompetitorReport
from app.agents.market_analysis.schemas import MarketAnalysisResponse
from app.agents.orchestrator.schemas import (
    AgentError,
    AgentStatus,
    OrchestrationResponse,
    OrchestrationStatus,
    StartupSubmission,
)
from app.graph.policies import DEFAULT_EXECUTION_POLICY, GraphExecutionPolicy, is_valid_monotonic
from app.schemas.agent1 import Agent1RunResponse

Agent3ContextMode = Literal["pending", "full", "skipped", "budget_exhausted"]


class OrchestrationGraphState(TypedDict, total=False):
    """Typed shared state flowing through the LangGraph shadow orchestrator.

    Preserves existing Pydantic contracts directly and excludes provider clients
    or other non-serializable runtime objects.
    """

    run_id: str
    submission: StartupSubmission

    # Original submission fields exposed explicitly for graph routing and inspection.
    idea: str
    target_geography: str
    target_customer: str | None
    resolved_target_customer: str | None

    # Agent 1 — Idea Research
    agent1_status: AgentStatus
    agent1_output: Agent1RunResponse | None
    agent1_errors: list[AgentError]

    # Agent 2 — Market Analysis
    agent2_status: AgentStatus
    agent2_output: MarketAnalysisResponse | None
    agent2_errors: list[AgentError]

    # Agent 3 — Competitor Analysis
    agent3_status: AgentStatus
    agent3_output: CompetitorReport | None
    agent3_errors: list[AgentError]

    # Internal Stage 2A execution, deadline, and observability metadata
    workflow_started_monotonic: float
    workflow_deadline_monotonic: float
    agent1_attempts: int
    agent2_attempts: int
    agent3_attempts: int
    node_timings_ms: dict[str, int]
    agent3_context_mode: Agent3ContextMode
    execution_metadata: dict[str, object]

    # Final workflow outcome
    overall_status: OrchestrationStatus | None
    response: OrchestrationResponse | None


def empty_agent_retry_record() -> dict[str, object]:
    """Return a fresh, request-scoped retry telemetry record for a single agent node."""
    return {
        "attempts": 0,
        "retries": 0,
        "retry_reasons": [],
        "backoff_durations_seconds": [],
        "retry_stop_reason": None,
    }


def default_execution_metadata(policy: GraphExecutionPolicy) -> dict[str, object]:
    """Build fresh, request-scoped execution metadata without shared mutable state."""
    return {
        "workflow_timeout_seconds": policy.workflow_timeout_seconds,
        "agent2_failure_policy": policy.agent2_failure_policy,
        "retries_enabled": policy.retries_enabled,
        "budget_exhausted_at": None,
        "agent_retries": {
            "agent1": empty_agent_retry_record(),
            "agent2": empty_agent_retry_record(),
            "agent3": empty_agent_retry_record(),
        },
    }


def create_initial_state(
    submission: StartupSubmission | dict[str, object],
    *,
    policy: GraphExecutionPolicy | None = None,
    now: float | None = None,
) -> OrchestrationGraphState:
    """Build a fresh, isolated initial graph state with a monotonic workflow deadline."""
    original = (
        submission
        if isinstance(submission, StartupSubmission)
        else StartupSubmission.model_validate(submission)
    )
    active_policy = policy or DEFAULT_EXECUTION_POLICY
    if now is None:
        started = time.monotonic()
    else:
        if not is_valid_monotonic(now):
            raise ValueError(
                "now must be a finite numeric monotonic timestamp (not bool, NaN, or infinity)."
            )
        started = float(now)
    deadline = started + active_policy.workflow_timeout_seconds
    if not math.isfinite(deadline):
        raise ValueError("Computed workflow deadline must be a finite monotonic timestamp.")

    return {
        "run_id": original.run_id,
        "submission": original,
        "idea": original.idea,
        "target_geography": original.target_geography,
        "target_customer": original.target_customer,
        "resolved_target_customer": original.target_customer,
        "agent1_status": AgentStatus.IDLE,
        "agent1_output": None,
        "agent1_errors": [],
        "agent2_status": AgentStatus.WAITING,
        "agent2_output": None,
        "agent2_errors": [],
        "agent3_status": AgentStatus.WAITING,
        "agent3_output": None,
        "agent3_errors": [],
        "workflow_started_monotonic": started,
        "workflow_deadline_monotonic": deadline,
        "agent1_attempts": 0,
        "agent2_attempts": 0,
        "agent3_attempts": 0,
        "node_timings_ms": {},
        "agent3_context_mode": "pending",
        "execution_metadata": default_execution_metadata(active_policy),
        "overall_status": None,
        "response": None,
    }
