"""Typed LangGraph state definition and parallel-safe reducers for PitchCheck.

State Ownership Contract
------------------------
To support future two-phase parallel execution safely under LangGraph supersteps,
every field in `OrchestrationGraphState` belongs to one of three ownership classes:

1. **Read-only / workflow-initialized fields** (set once in `create_initial_state()`
   or during initial input normalization; never concurrently mutated):
   - `run_id`, `submission`, `idea`, `target_geography`, `target_customer`
   - `workflow_started_monotonic`, `workflow_deadline_monotonic`
   - `shared_context` (written exclusively by the future input-context node)

2. **Exclusive single-owner fields** (NO reducers; each field is owned by a single
   node or a strictly sequential downstream join/aggregation node so concurrent
   writes are rejected by LangGraph's `LastValue` channel):
   - Phase 1 research: `agent1_*`, `agent2_*`, `agent3_*` (plus legacy sequential
     `resolved_target_customer`, `agent1_attempts`, `agent2_attempts`,
     `agent3_attempts`, `agent3_context_mode`, `execution_metadata`)
   - Research aggregation barrier: `aggregated_research`
   - Phase 2 shared input & strategic status: `phase2_research_input`,
     `strategic_status` (exclusive single-owner at sequential fanout/join boundaries)
   - Phase 2 strategic analysis: `swot_*`, `mvp_*`, `gtm_*` (disjoint single-owner
     per strategic branch; stores concrete response models without down-conversion)
   - Synthesis & final output: `advisor_*`, `validation_report`, `overall_status`,
     `response`

3. **Shared execution metadata fields with explicit pure reducers** (`Annotated`):
   - `node_timings_ms`: `merge_node_timings`
   - `node_attempts`: `merge_node_attempts`
   - `node_retries`: `merge_node_retries`
   - `budget_exhausted_nodes`: `merge_budget_exhausted_nodes`
   - `execution_metadata`: `merge_execution_metadata`

Duplicate-Key Policy for Mapping Reducers
-----------------------------------------
- Disjoint keys merge deterministically into a new dictionary without mutating inputs.
- Re-emitting an already-present key with an identical value is treated as an
  idempotent no-op (preserving backward compatibility with sequential replay).
- Emitting a different value for an existing key raises `ValueError` loudly so
  accidental concurrent overwrites fail fast rather than silently dropping data.
- In `merge_execution_metadata`, pre-initialized `empty_agent_retry_record()`
  placeholders inside `agent_retries` may transition to a populated node record
  once, while two different populated records for the same agent key raise
  `ValueError`. Legacy scalar `budget_exhausted_at` preserves the first recorded
  node deterministically while `budget_exhausted_nodes` captures all exhausted nodes.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypedDict

from app.agents.competitor_analysis.schemas import CompetitorReport
from app.agents.market_analysis.schemas import MarketAnalysisResponse
from app.agents.orchestrator.schemas import (
    AgentError,
    AgentStatus,
    OrchestrationResponse,
    OrchestrationStatus,
    StartupSubmission,
)
from app.graph.contracts import (
    AgentExecutionSummary,
    AggregatedNumericFact,
    AggregatedResearchBundle,
    AggregationSummary,
    CanonicalClaim,
    CanonicalExcerptRef,
    CanonicalSourceRecord,
    ClaimCategory,
    ClaimEpistemicType,
    ConflictingClaimPosition,
    ConflictingEvidenceRecord,
    ConflictResolutionStatus,
    ConflictType,
    ContextSource,
    DomainCoverage,
    EvidenceQualitySummary,
    EvidenceSufficiencyLevel,
    ProvisionalGTMOutput,
    ProvisionalMVPOutput,
    ProvisionalStartupAdvisorOutput,
    ProvisionalSWOTOutput,
    ProvisionalValidationReport,
    ResearchAgentId,
    ResearchDomain,
    SharedInputContext,
    SourceOriginRef,
    SourceSnippetRecord,
)
from app.graph.phase2_contracts import (
    GTMStrategyOutput,
    MVPRecommendationOutput,
    Phase2ResearchInput,
    SWOTRiskOutput,
)
from app.graph.policies import DEFAULT_EXECUTION_POLICY, GraphExecutionPolicy, is_valid_monotonic
from app.schemas.agent1 import Agent1RunResponse

if TYPE_CHECKING:
    from app.agents.final_evaluation.schemas import ComposerError, FinalEvaluationResponse
    from app.agents.gtm_strategy.schemas import GTMStrategyResponse
    from app.agents.mvp_recommendation.schemas import MVPRecommendationResponse
    from app.agents.swot_risk._phase2_schemas import SWOTRiskAnalysisResponse
else:
    # Runtime aliases to base Phase 2 contracts avoid circular imports across
    # agent.schemas -> graph.grounding -> graph.context -> graph.state while
    # allowing LangGraph get_type_hints() to resolve cleanly and LastValue
    # channels to store concrete response instances verbatim (preserving MVP
    # `could_have` priority without down-conversion).
    SWOTRiskAnalysisResponse = SWOTRiskOutput
    MVPRecommendationResponse = MVPRecommendationOutput
    GTMStrategyResponse = GTMStrategyOutput
    FinalEvaluationResponse = Any
    ComposerError = Any

Agent3ContextMode = Literal["pending", "full", "shared_context", "skipped", "budget_exhausted"]


class StrategicStatus(StrEnum):
    """Workflow-level lifecycle status for Phase 2 strategic analysis, independent of Phase 1."""

    NOT_STARTED = "not_started"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    PARTIAL = "partial"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    FAILED = "failed"


def _values_strictly_equal(left: object, right: object) -> bool:
    """Compare values without conflating bool and int (e.g. True != 1)."""
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            return False
        return all(_values_strictly_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return False
        return all(_values_strictly_equal(a, b) for a, b in zip(left, right, strict=True))
    return bool(left == right)


def _merge_mapping(
    left: Mapping[str, object] | None,
    right: Mapping[str, object] | None,
    *,
    field_name: str,
    deepcopy_values: bool,
) -> dict[str, object]:
    """Pure, deterministic dictionary reducer with fail-fast conflict detection."""
    if left is not None and not isinstance(left, Mapping):
        raise TypeError(f"{field_name} reducer expected a mapping or None for left input.")
    if right is not None and not isinstance(right, Mapping):
        raise TypeError(f"{field_name} reducer expected a mapping or None for right input.")

    merged: dict[str, object] = {}
    if left:
        for key, value in left.items():
            merged[key] = copy.deepcopy(value) if deepcopy_values else value

    if right:
        for key, value in right.items():
            if key in merged:
                if _values_strictly_equal(merged[key], value):
                    continue
                raise ValueError(
                    f"Conflicting values for key {key!r} in {field_name}: "
                    f"existing={merged[key]!r}, incoming={value!r}."
                )
            merged[key] = copy.deepcopy(value) if deepcopy_values else value

    return merged


def merge_node_timings(
    left: Mapping[str, int] | None,
    right: Mapping[str, int] | None,
) -> dict[str, int]:
    """Merge per-node execution timings (ms) without mutating inputs.

    Allows disjoint keys and idempotent equal re-emissions; raises `ValueError`
    when two updates supply conflicting timings for the same node key.
    """
    return _merge_mapping(
        left,
        right,
        field_name="node_timings_ms",
        deepcopy_values=False,
    )  # type: ignore[return-value]


def merge_node_attempts(
    left: Mapping[str, int] | None,
    right: Mapping[str, int] | None,
) -> dict[str, int]:
    """Merge per-node attempt counts without mutating inputs.

    Allows disjoint keys and idempotent equal re-emissions; raises `ValueError`
    when two updates supply conflicting attempt counts for the same node key.
    """
    return _merge_mapping(
        left,
        right,
        field_name="node_attempts",
        deepcopy_values=False,
    )  # type: ignore[return-value]


def merge_node_retries(
    left: Mapping[str, dict[str, object]] | None,
    right: Mapping[str, dict[str, object]] | None,
) -> dict[str, dict[str, object]]:
    """Merge per-node retry telemetry records with deep-copied nested isolation.

    Allows disjoint keys and idempotent equal re-emissions; raises `ValueError`
    when two updates supply conflicting retry records for the same node key.
    """
    return _merge_mapping(
        left,
        right,
        field_name="node_retries",
        deepcopy_values=True,
    )  # type: ignore[return-value]


def merge_budget_exhausted_nodes(
    left: Sequence[str] | None,
    right: Sequence[str] | None,
) -> list[str]:
    """Merge budget-exhausted node names using order-preserving deduplication.

    Handles `None` and empty sequences safely, rejects raw string/bytes inputs,
    and returns a fresh list without mutating inputs.
    """
    for side_name, value in (("left", left), ("right", right)):
        if value is None:
            continue
        if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
            raise TypeError(
                f"budget_exhausted_nodes reducer expected a sequence of str or None "
                f"for {side_name} input."
            )

    merged: list[str] = []
    seen: set[str] = set()
    for seq in (left, right):
        if not seq:
            continue
        for item in seq:
            if item not in seen:
                seen.add(item)
                merged.append(item)
    return merged


def merge_execution_metadata(
    left: Mapping[str, object] | None,
    right: Mapping[str, object] | None,
) -> dict[str, object]:
    """Merge legacy `execution_metadata` dicts safely across sequential or parallel nodes.

    - Deep-copies nested structures so input mappings are never mutated.
    - Merges `agent_retries` per agent key: allows upgrading an initial
      `empty_agent_retry_record()` placeholder to a populated record and
      idempotent equal re-emissions; raises `ValueError` on conflicting
      populated records for the same agent key.
    - For `budget_exhausted_at`, upgrades `None` to the first recorded node name
      and preserves that first value deterministically if multiple concurrent
      nodes exhaust budget in the same superstep (full multi-node tracking lives
      in `budget_exhausted_nodes`).
    - For all other top-level keys (policy fields), allows disjoint or strictly
      equal values and raises `ValueError` on conflicting values.
    """
    if left is not None and not isinstance(left, Mapping):
        raise TypeError("execution_metadata reducer expected a mapping or None for left input.")
    if right is not None and not isinstance(right, Mapping):
        raise TypeError("execution_metadata reducer expected a mapping or None for right input.")

    merged: dict[str, object] = {}
    if left:
        for key, value in left.items():
            if key == "agent_retries" and not isinstance(value, Mapping):
                raise TypeError("execution_metadata['agent_retries'] must be a mapping.")
            merged[key] = copy.deepcopy(value)

    if right:
        empty_default = empty_agent_retry_record()
        for key, value in right.items():
            if key == "agent_retries":
                if not isinstance(value, Mapping):
                    raise TypeError("execution_metadata['agent_retries'] must be a mapping.")
                existing_retries_raw = merged.get("agent_retries")
                if existing_retries_raw is None:
                    merged_retries: dict[str, object] = {}
                elif isinstance(existing_retries_raw, dict):
                    merged_retries = existing_retries_raw
                else:
                    raise TypeError("execution_metadata['agent_retries'] must be a mapping.")
                for agent_key, incoming_record in value.items():
                    if agent_key not in merged_retries:
                        merged_retries[agent_key] = copy.deepcopy(incoming_record)
                        continue
                    existing_record = merged_retries[agent_key]
                    if _values_strictly_equal(existing_record, incoming_record):
                        continue
                    if _values_strictly_equal(existing_record, empty_default):
                        merged_retries[agent_key] = copy.deepcopy(incoming_record)
                        continue
                    if _values_strictly_equal(incoming_record, empty_default):
                        continue
                    raise ValueError(
                        f"Conflicting values for key {agent_key!r} in "
                        f"execution_metadata['agent_retries']: "
                        f"existing={existing_record!r}, incoming={incoming_record!r}."
                    )
                merged["agent_retries"] = merged_retries
            elif key == "budget_exhausted_at":
                if value is None:
                    merged.setdefault("budget_exhausted_at", None)
                else:
                    existing_budget = merged.get("budget_exhausted_at")
                    if existing_budget is None:
                        merged["budget_exhausted_at"] = value
            else:
                if key not in merged:
                    merged[key] = copy.deepcopy(value)
                elif not _values_strictly_equal(merged[key], value):
                    raise ValueError(
                        f"Conflicting values for key {key!r} in execution_metadata: "
                        f"existing={merged[key]!r}, incoming={value!r}."
                    )

    if merged and "budget_exhausted_at" not in merged:
        merged["budget_exhausted_at"] = None

    return merged


class OrchestrationGraphState(TypedDict, total=False):
    """Typed shared state flowing through the LangGraph orchestrator.

    Preserves all existing sequential contracts and Pydantic models directly,
    excludes provider clients and other non-serializable runtime objects, and
    adds parallel-safe metadata reducers plus typed future-state slots for the
    upcoming two-phase architecture.
    """

    # --- Workflow & original submission (read-only after initialization) ---
    run_id: str
    submission: StartupSubmission

    # Original submission fields exposed explicitly for graph routing and inspection.
    idea: str
    target_geography: str
    target_customer: str | None
    resolved_target_customer: str | None

    # --- Shared input context (future input-understanding node; exclusive owner) ---
    shared_context: SharedInputContext | None

    # --- Phase 1: Research agents (disjoint per-agent ownership; no reducers) ---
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

    # --- Research aggregation & evidence validation (barrier node; exclusive owner) ---
    aggregated_research: AggregatedResearchBundle | None

    # --- Phase 2: Shared input & independent strategic workflow status ---
    # Owned exclusively by sequential Phase 2 boundary nodes (fanout / join); read-only
    # during parallel SWOT / MVP / GTM execution.
    phase2_research_input: Phase2ResearchInput | None
    strategic_status: StrategicStatus

    # --- Phase 2: Strategic analysis agents (concrete responses; disjoint ownership) ---
    # SWOT & Risk Analysis
    swot_status: AgentStatus
    swot_output: SWOTRiskAnalysisResponse | None
    swot_errors: list[AgentError]

    # MVP Recommendation (concrete MVPRecommendationResponse preserved without down-conversion)
    mvp_status: AgentStatus
    mvp_output: MVPRecommendationResponse | None
    mvp_errors: list[AgentError]

    # Go-to-Market Strategy
    gtm_status: AgentStatus
    gtm_output: GTMStrategyResponse | None
    gtm_errors: list[AgentError]

    # --- Startup Advisor & Final Validation Report (provisional; exclusive ownership) ---
    advisor_status: AgentStatus
    advisor_output: ProvisionalStartupAdvisorOutput | None
    advisor_errors: list[AgentError]
    validation_report: ProvisionalValidationReport | None

    # --- Step 5: Deterministic Final Evaluation Composition (exclusive sequential owner) ---
    final_evaluation: FinalEvaluationResponse | None
    final_evaluation_status: AgentStatus
    final_evaluation_errors: list[ComposerError]

    # --- Internal execution, deadline, and observability metadata ---
    workflow_started_monotonic: float
    workflow_deadline_monotonic: float

    # Existing sequential attempt counters (exclusive per agent; preserved for compatibility).
    agent1_attempts: int
    agent2_attempts: int
    agent3_attempts: int
    agent3_context_mode: Agent3ContextMode

    # Shared execution metadata backed by pure parallel-safe reducers.
    execution_metadata: Annotated[dict[str, object], merge_execution_metadata]
    node_timings_ms: Annotated[dict[str, int], merge_node_timings]
    node_attempts: Annotated[dict[str, int], merge_node_attempts]
    node_retries: Annotated[dict[str, dict[str, object]], merge_node_retries]
    budget_exhausted_nodes: Annotated[list[str], merge_budget_exhausted_nodes]

    # --- Final workflow outcome (owned by aggregation node) ---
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
        "shared_context": None,
        "agent1_status": AgentStatus.IDLE,
        "agent1_output": None,
        "agent1_errors": [],
        "agent2_status": AgentStatus.WAITING,
        "agent2_output": None,
        "agent2_errors": [],
        "agent3_status": AgentStatus.WAITING,
        "agent3_output": None,
        "agent3_errors": [],
        "aggregated_research": None,
        "phase2_research_input": None,
        "strategic_status": StrategicStatus.NOT_STARTED,
        "swot_status": AgentStatus.WAITING,
        "swot_output": None,
        "swot_errors": [],
        "mvp_status": AgentStatus.WAITING,
        "mvp_output": None,
        "mvp_errors": [],
        "gtm_status": AgentStatus.WAITING,
        "gtm_output": None,
        "gtm_errors": [],
        "advisor_status": AgentStatus.WAITING,
        "advisor_output": None,
        "advisor_errors": [],
        "validation_report": None,
        "final_evaluation": None,
        "final_evaluation_status": AgentStatus.WAITING,
        "final_evaluation_errors": [],
        "workflow_started_monotonic": started,
        "workflow_deadline_monotonic": deadline,
        "agent1_attempts": 0,
        "agent2_attempts": 0,
        "agent3_attempts": 0,
        "node_timings_ms": {},
        "node_attempts": {},
        "node_retries": {},
        "budget_exhausted_nodes": [],
        "agent3_context_mode": "pending",
        "execution_metadata": default_execution_metadata(active_policy),
        "overall_status": None,
        "response": None,
    }


__all__ = [
    "Agent3ContextMode",
    "AgentExecutionSummary",
    "AggregatedNumericFact",
    "AggregatedResearchBundle",
    "AggregationSummary",
    "CanonicalClaim",
    "CanonicalExcerptRef",
    "CanonicalSourceRecord",
    "ClaimCategory",
    "ClaimEpistemicType",
    "ConflictResolutionStatus",
    "ConflictType",
    "ConflictingClaimPosition",
    "ConflictingEvidenceRecord",
    "ContextSource",
    "DomainCoverage",
    "EvidenceQualitySummary",
    "EvidenceSufficiencyLevel",
    "OrchestrationGraphState",
    "ProvisionalGTMOutput",
    "ProvisionalMVPOutput",
    "ProvisionalSWOTOutput",
    "ProvisionalStartupAdvisorOutput",
    "ProvisionalValidationReport",
    "ResearchAgentId",
    "ResearchDomain",
    "SharedInputContext",
    "SourceOriginRef",
    "SourceSnippetRecord",
    "StrategicStatus",
    "create_initial_state",
    "default_execution_metadata",
    "empty_agent_retry_record",
    "merge_budget_exhausted_nodes",
    "merge_execution_metadata",
    "merge_node_attempts",
    "merge_node_retries",
    "merge_node_timings",
]
