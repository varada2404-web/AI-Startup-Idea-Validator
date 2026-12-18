"""Focused tests for Step 1: parallel-safe GraphState foundation and pure reducers."""

from __future__ import annotations

import copy
from typing import Any

import pytest
from langgraph.channels import BinaryOperatorAggregate, LastValue
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from app.agents.market_analysis.schemas import ExtractedNumericFact, NumericMetricType
from app.agents.orchestrator.schemas import AgentStatus, StartupSubmission
from app.agents.swot_risk.schemas import RiskItem
from app.graph.contracts import (
    AggregatedNumericFact,
    AggregatedResearchBundle,
    CanonicalSourceRecord,
    ConflictingEvidenceRecord,
    EvidenceQualitySummary,
    ProvisionalGTMOutput,
    ProvisionalMVPOutput,
    ProvisionalStartupAdvisorOutput,
    ProvisionalSWOTOutput,
    ProvisionalValidationReport,
    SharedInputContext,
)
from app.graph.policies import DEFAULT_EXECUTION_POLICY
from app.graph.state import (
    OrchestrationGraphState,
    create_initial_state,
    empty_agent_retry_record,
    merge_budget_exhausted_nodes,
    merge_execution_metadata,
    merge_node_attempts,
    merge_node_retries,
    merge_node_timings,
)


def _sample_submission(run_id: str = "state-foundation-run") -> StartupSubmission:
    return StartupSubmission(
        run_id=run_id,
        idea="AI-assisted accounts receivable reconciliation tool for B2B distributors in India.",
        target_geography="India",
        target_customer="Mid-market B2B distributors",
    )


# ---------------------------------------------------------------------------
# 1. Pure Reducer Unit Tests
# ---------------------------------------------------------------------------


def test_merge_node_timings_disjoint_preserves_existing_and_does_not_mutate():
    left = {"agent1": 120}
    right = {"agent2": 240}
    left_before = dict(left)
    right_before = dict(right)

    merged = merge_node_timings(left, right)

    assert merged == {"agent1": 120, "agent2": 240}
    assert left == left_before
    assert right == right_before
    assert merged is not left
    assert merged is not right


def test_merge_node_timings_handles_none_and_empty_inputs():
    assert merge_node_timings(None, None) == {}
    assert merge_node_timings(None, {"agent1": 15}) == {"agent1": 15}
    assert merge_node_timings({"agent1": 15}, None) == {"agent1": 15}
    assert merge_node_timings({}, {"agent2": 30}) == {"agent2": 30}
    assert merge_node_timings({"agent1": 15}, {}) == {"agent1": 15}


def test_merge_node_timings_duplicate_key_policy():
    # Identical value re-emission is idempotent (compatible with existing sequential nodes).
    assert merge_node_timings({"agent1": 50}, {"agent1": 50, "agent2": 75}) == {
        "agent1": 50,
        "agent2": 75,
    }

    # Conflicting value for the same key fails loudly instead of silently overwriting.
    with pytest.raises(ValueError, match="Conflicting values for key 'agent1' in node_timings_ms"):
        merge_node_timings({"agent1": 50}, {"agent1": 51})

    # Python bool/int equality trap (True == 1) must be treated as a conflict.
    with pytest.raises(ValueError, match="Conflicting values for key 'agent1' in node_timings_ms"):
        merge_node_timings({"agent1": 1}, {"agent1": True})  # type: ignore[dict-item]


def test_merge_node_attempts_disjoint_empty_and_conflict_policy():
    left = {"agent1": 1}
    right = {"agent2": 2}
    merged = merge_node_attempts(left, right)

    assert merged == {"agent1": 1, "agent2": 2}
    assert left == {"agent1": 1}
    assert right == {"agent2": 2}

    assert merge_node_attempts(None, None) == {}
    assert merge_node_attempts(None, {"agent3": 1}) == {"agent3": 1}
    assert merge_node_attempts({"agent1": 2}, {"agent1": 2, "agent3": 1}) == {
        "agent1": 2,
        "agent3": 1,
    }

    with pytest.raises(ValueError, match="Conflicting values for key 'agent1' in node_attempts"):
        merge_node_attempts({"agent1": 1}, {"agent1": 2})


def test_merge_node_retries_deep_copies_nested_metadata_and_detects_conflicts():
    rec1 = empty_agent_retry_record()
    rec1["attempts"] = 2
    rec1["retries"] = 1
    rec1["retry_reasons"] = ["provider_unavailable"]
    rec1["backoff_durations_seconds"] = [0.5]

    rec2 = empty_agent_retry_record()
    rec2["attempts"] = 1

    left = {"agent1": rec1}
    right = {"agent2": rec2}
    left_snapshot = copy.deepcopy(left)
    right_snapshot = copy.deepcopy(right)

    merged = merge_node_retries(left, right)

    assert merged == {"agent1": rec1, "agent2": rec2}
    # Mutating source inputs after merge must not affect merged state.
    rec1["retry_reasons"].append("mutated_after_merge")
    rec2["backoff_durations_seconds"].append(99.0)
    assert merged["agent1"]["retry_reasons"] == ["provider_unavailable"]
    assert merged["agent2"]["backoff_durations_seconds"] == []

    # Mutating merged output must not affect original snapshots or other copies.
    merged["agent1"]["retry_reasons"].append("mutated_output")
    assert left_snapshot["agent1"]["retry_reasons"] == ["provider_unavailable"]
    assert right_snapshot["agent2"]["backoff_durations_seconds"] == []

    # Idempotent identical nested record succeeds.
    assert merge_node_retries(left_snapshot, copy.deepcopy(left_snapshot)) == left_snapshot

    # Conflicting nested record fails loudly.
    conflicting = copy.deepcopy(left_snapshot)
    conflicting["agent1"]["retries"] = 2
    with pytest.raises(ValueError, match="Conflicting values for key 'agent1' in node_retries"):
        merge_node_retries(left_snapshot, conflicting)


def test_merge_budget_exhausted_nodes_order_preserving_dedup_and_safety():
    left = ["agent1", "agent2"]
    right = ["agent2", "agent3", "agent1", "swot"]
    left_before = list(left)
    right_before = list(right)

    merged = merge_budget_exhausted_nodes(left, right)

    assert merged == ["agent1", "agent2", "agent3", "swot"]
    assert left == left_before
    assert right == right_before
    assert merged is not left
    assert merged is not right

    assert merge_budget_exhausted_nodes(None, None) == []
    assert merge_budget_exhausted_nodes(None, ["agent2", "agent2"]) == ["agent2"]
    assert merge_budget_exhausted_nodes(["agent1"], None) == ["agent1"]
    assert merge_budget_exhausted_nodes([], []) == []

    # Raw strings must never be iterated into individual characters.
    with pytest.raises(TypeError, match="expected a sequence of str or None"):
        merge_budget_exhausted_nodes("agent1", None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="expected a sequence of str or None"):
        merge_budget_exhausted_nodes([], "agent2")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("reducer", "bad_left", "bad_right"),
    [
        (merge_node_timings, ["agent1"], None),
        (merge_node_timings, None, "bad"),
        (merge_node_attempts, 123, None),
        (merge_node_retries, None, ["bad"]),
    ],
)
def test_mapping_reducers_reject_non_mapping_inputs(reducer: Any, bad_left: Any, bad_right: Any):
    with pytest.raises(TypeError, match="expected a mapping or None"):
        reducer(bad_left, bad_right)


def test_reducers_are_deterministic_across_repeated_calls():
    timings_a = merge_node_timings({"agent1": 10}, {"agent2": 20})
    timings_b = merge_node_timings({"agent1": 10}, {"agent2": 20})
    assert timings_a == timings_b
    assert list(timings_a.items()) == list(timings_b.items())

    budget_a = merge_budget_exhausted_nodes(["agent2", "agent3"], ["agent3", "gtm"])
    budget_b = merge_budget_exhausted_nodes(["agent2", "agent3"], ["agent3", "gtm"])
    assert budget_a == budget_b


# ---------------------------------------------------------------------------
# 2. Typed Future-State Contract Tests
# ---------------------------------------------------------------------------


def test_shared_input_context_preserves_unknowns_as_none():
    ctx = SharedInputContext(
        normalized_idea="  AI invoicing copilot for clinics  ",
        target_geography="  India ",
        problem_statement="   ",
        target_customer="",
        industry_hypothesis=None,
        business_model_hypothesis="   ",
        context_source="user",
    )

    assert ctx.normalized_idea == "AI invoicing copilot for clinics"
    assert ctx.target_geography == "India"
    assert ctx.problem_statement is None
    assert ctx.target_customer is None
    assert ctx.industry_hypothesis is None
    assert ctx.business_model_hypothesis is None
    assert ctx.context_source == "user"


def test_shared_input_context_rejects_blank_required_and_invalid_source():
    with pytest.raises(ValidationError):
        SharedInputContext(normalized_idea="   ", target_geography="India")

    with pytest.raises(ValidationError):
        SharedInputContext(normalized_idea="Valid startup idea", target_geography="   ")

    with pytest.raises(ValidationError):
        SharedInputContext(
            normalized_idea="Valid startup idea",
            target_geography="India",
            context_source="fabricated",  # type: ignore[arg-type]
        )


def test_aggregated_research_bundle_contract_supports_provenance_and_statuses():
    empty_bundle = AggregatedResearchBundle()
    assert empty_bundle.canonical_sources == []
    assert empty_bundle.original_source_ids == {}
    assert empty_bundle.numeric_facts == []
    assert empty_bundle.assumptions == []
    assert empty_bundle.missing_information == []
    assert empty_bundle.research_gaps == []
    assert empty_bundle.conflicting_evidence == []
    assert empty_bundle.limitations == []
    assert empty_bundle.evidence_quality_summary.overall_sufficiency == "unknown"
    assert empty_bundle.evidence_quality_summary.total_canonical_sources == 0
    assert empty_bundle.research_statuses == {}

    fact = ExtractedNumericFact(
        metric_type=NumericMetricType.MARKET_SIZE,
        value=4.2,
        normalized_value=4_200_000_000.0,
        unit="billion",
        currency="USD",
        geography="India",
        year=2025,
        raw_excerpt="India market size estimated at $4.2 billion in 2025.",
    )
    populated = AggregatedResearchBundle(
        canonical_sources=[
            CanonicalSourceRecord(
                canonical_source_id="CSRC001",
                canonical_url="https://example.org/report",
                url="https://example.org/report?utm=1",
                title="Industry Report",
                domain="example.org",
                contributing_agents=["agent1", "agent2"],
                original_source_ids=["EV001", "SRC001"],
            ),
            CanonicalSourceRecord(
                canonical_source_id="CSRC002",
                canonical_url="https://example.org/report-2",
                url="https://example.org/report-2",
                title="Industry Report 2",
                domain="example.org",
                contributing_agents=["agent2"],
                original_source_ids=["SRC002"],
            ),
        ],
        original_source_ids={"agent1": ["EV001"], "agent2": ["SRC001"]},
        numeric_facts=[
            AggregatedNumericFact(
                canonical_source_id="CSRC001",
                original_source_id="SRC001",
                originating_agent="agent2",
                fact=fact,
            )
        ],
        assumptions=["ARPU assumption supplied by user"],
        missing_information=["Verified churn benchmark"],
        research_gaps=["Regional enterprise pricing breakdown"],
        conflicting_evidence=[
            ConflictingEvidenceRecord(
                topic="Market size 2025",
                description="Two reports differ by 25% on addressable scope.",
                source_ids=["CSRC001", "CSRC002"],
                agents_involved=["agent2"],
            )
        ],
        limitations=["Secondary sources only"],
        evidence_quality_summary=EvidenceQualitySummary(
            overall_sufficiency="partial",
            total_canonical_sources=1,
            agent_evidence_notes={"agent2": "partial_evidence"},
        ),
        research_statuses={
            "agent1": AgentStatus.SUCCEEDED,
            "agent2": AgentStatus.SUCCEEDED,
            "agent3": AgentStatus.FAILED,
        },
    )
    assert populated.canonical_sources[0].canonical_source_id == "CSRC001"
    assert populated.numeric_facts[0].fact.value == 4.2
    assert populated.research_statuses["agent3"] == AgentStatus.FAILED


def test_provisional_phase2_advisor_and_report_contracts():
    swot = ProvisionalSWOTOutput(
        idea="Test startup",
        strengths=["Clear buyer pain"],
        risks=[RiskItem(title="Sales cycle", description="Long enterprise procurement")],
        evidence_ids=["CSRC001"],
    )
    mvp = ProvisionalMVPOutput(core_features=["Automated invoice matching"])
    gtm = ProvisionalGTMOutput(acquisition_channels=["Direct distributor partnerships"])
    advisor = ProvisionalStartupAdvisorOutput(prioritized_actions=["Validate 10 pilot buyers"])
    report = ProvisionalValidationReport(
        run_id="run-1",
        executive_summary="Evidence-backed summary.",
        agent_statuses={"agent1": AgentStatus.SUCCEEDED, "swot": AgentStatus.WAITING},
    )

    assert swot.risks[0].severity == "medium"
    assert mvp.core_features == ["Automated invoice matching"]
    assert gtm.acquisition_channels == ["Direct distributor partnerships"]
    assert advisor.prioritized_actions == ["Validate 10 pilot buyers"]
    assert report.agent_statuses["agent1"] == AgentStatus.SUCCEEDED


# ---------------------------------------------------------------------------
# 3. Initial State Compatibility & LangGraph Runtime Tests
# ---------------------------------------------------------------------------


def test_create_initial_state_preserves_existing_fields_and_initializes_new_defaults():
    sub = _sample_submission("compat-run-1")
    state = create_initial_state(sub, policy=DEFAULT_EXECUTION_POLICY, now=100.0)

    # All existing sequential fields and defaults remain identical.
    assert state["run_id"] == "compat-run-1"
    assert state["submission"] == sub
    assert state["idea"] == sub.idea
    assert state["target_geography"] == "India"
    assert state["target_customer"] == "Mid-market B2B distributors"
    assert state["resolved_target_customer"] == "Mid-market B2B distributors"
    assert state["agent1_status"] == AgentStatus.IDLE
    assert state["agent1_output"] is None
    assert state["agent1_errors"] == []
    assert state["agent2_status"] == AgentStatus.WAITING
    assert state["agent2_output"] is None
    assert state["agent2_errors"] == []
    assert state["agent3_status"] == AgentStatus.WAITING
    assert state["agent3_output"] is None
    assert state["agent3_errors"] == []
    assert state["workflow_started_monotonic"] == 100.0
    assert (
        state["workflow_deadline_monotonic"]
        == 100.0 + DEFAULT_EXECUTION_POLICY.workflow_timeout_seconds
    )
    assert state["agent1_attempts"] == 0
    assert state["agent2_attempts"] == 0
    assert state["agent3_attempts"] == 0
    assert state["node_timings_ms"] == {}
    assert state["agent3_context_mode"] == "pending"
    assert state["execution_metadata"]["retries_enabled"] is False
    assert state["overall_status"] is None
    assert state["response"] is None

    # All new future-state and reducer-backed fields have safe isolated defaults.
    assert state["shared_context"] is None
    assert state["aggregated_research"] is None
    assert state["swot_status"] == AgentStatus.WAITING
    assert state["swot_output"] is None
    assert state["swot_errors"] == []
    assert state["mvp_status"] == AgentStatus.WAITING
    assert state["mvp_output"] is None
    assert state["mvp_errors"] == []
    assert state["gtm_status"] == AgentStatus.WAITING
    assert state["gtm_output"] is None
    assert state["gtm_errors"] == []
    assert state["advisor_status"] == AgentStatus.WAITING
    assert state["advisor_output"] is None
    assert state["advisor_errors"] == []
    assert state["validation_report"] is None
    assert state["node_attempts"] == {}
    assert state["node_retries"] == {}
    assert state["budget_exhausted_nodes"] == []

    # Separate initial states must never share mutable containers.
    state2 = create_initial_state(sub, policy=DEFAULT_EXECUTION_POLICY, now=100.0)
    state["node_timings_ms"]["agent1"] = 10
    state["node_attempts"]["agent1"] = 1
    state["budget_exhausted_nodes"].append("agent2")
    state["swot_errors"].append("sentinel")  # type: ignore[arg-type]
    assert state2["node_timings_ms"] == {}
    assert state2["node_attempts"] == {}
    assert state2["budget_exhausted_nodes"] == []
    assert state2["swot_errors"] == []


def test_langgraph_registers_reducers_only_on_shared_metadata_channels():
    builder: StateGraph[OrchestrationGraphState] = StateGraph(OrchestrationGraphState)
    builder.add_node("noop", lambda state: {})
    builder.add_edge(START, "noop")
    builder.add_edge("noop", END)
    compiled = builder.compile()

    channels = compiled.channels
    expected_reducer_channels = {
        "execution_metadata": merge_execution_metadata,
        "node_timings_ms": merge_node_timings,
        "node_attempts": merge_node_attempts,
        "node_retries": merge_node_retries,
        "budget_exhausted_nodes": merge_budget_exhausted_nodes,
    }

    for field_name, expected_op in expected_reducer_channels.items():
        channel = channels[field_name]
        assert isinstance(channel, BinaryOperatorAggregate)
        assert channel.operator is expected_op

    # Exclusive-ownership agent, context, aggregation, and response fields must stay LastValue.
    exclusive_fields = [
        "run_id",
        "submission",
        "shared_context",
        "agent1_status",
        "agent1_output",
        "agent1_errors",
        "agent2_status",
        "agent2_output",
        "agent2_errors",
        "agent3_status",
        "agent3_output",
        "agent3_errors",
        "aggregated_research",
        "swot_status",
        "swot_output",
        "swot_errors",
        "mvp_status",
        "mvp_output",
        "mvp_errors",
        "gtm_status",
        "gtm_output",
        "gtm_errors",
        "advisor_status",
        "advisor_output",
        "advisor_errors",
        "validation_report",
        "overall_status",
        "response",
    ]
    for field_name in exclusive_fields:
        assert isinstance(channels[field_name], LastValue), (
            f"Expected {field_name} to remain exclusive LastValue channel, "
            f"got {type(channels[field_name]).__name__}"
        )


@pytest.mark.asyncio
async def test_langgraph_runtime_applies_metadata_reducers_and_enforces_conflicts():
    async def step_one(state: OrchestrationGraphState) -> OrchestrationGraphState:
        return {
            "node_timings_ms": {"agent1": 45},
            "node_attempts": {"agent1": 1},
            "node_retries": {"agent1": {"attempts": 1, "retries": 0}},
            "budget_exhausted_nodes": ["agent2"],
        }

    async def step_two(state: OrchestrationGraphState) -> OrchestrationGraphState:
        # Re-emitting an unchanged key (as existing sequential _updated_timings does) is safe.
        timings = dict(state.get("node_timings_ms") or {})
        timings["agent2"] = 80
        return {
            "node_timings_ms": timings,
            "node_attempts": {"agent2": 2},
            "node_retries": {"agent2": {"attempts": 2, "retries": 1}},
            "budget_exhausted_nodes": ["agent2", "agent3"],
        }

    builder: StateGraph[OrchestrationGraphState] = StateGraph(OrchestrationGraphState)
    builder.add_node("step_one", step_one)
    builder.add_node("step_two", step_two)
    builder.add_edge(START, "step_one")
    builder.add_edge("step_one", "step_two")
    builder.add_edge("step_two", END)
    compiled = builder.compile()

    initial = create_initial_state(_sample_submission("runtime-merge"), now=10.0)
    final_state = await compiled.ainvoke(initial)

    assert final_state["node_timings_ms"] == {"agent1": 45, "agent2": 80}
    assert final_state["node_attempts"] == {"agent1": 1, "agent2": 2}
    assert final_state["node_retries"] == {
        "agent1": {"attempts": 1, "retries": 0},
        "agent2": {"attempts": 2, "retries": 1},
    }
    assert final_state["budget_exhausted_nodes"] == ["agent2", "agent3"]

    # Direct partial invocation without create_initial_state() also works cleanly.
    minimal_final = await compiled.ainvoke({"idea": _sample_submission().idea})
    assert minimal_final["node_timings_ms"] == {"agent1": 45, "agent2": 80}
    assert minimal_final["budget_exhausted_nodes"] == ["agent2", "agent3"]


@pytest.mark.asyncio
async def test_langgraph_runtime_raises_on_conflicting_reducer_key_write():
    async def first_writer(_state: OrchestrationGraphState) -> OrchestrationGraphState:
        return {"node_timings_ms": {"agent1": 100}}

    async def conflicting_writer(_state: OrchestrationGraphState) -> OrchestrationGraphState:
        return {"node_timings_ms": {"agent1": 999}}

    builder: StateGraph[OrchestrationGraphState] = StateGraph(OrchestrationGraphState)
    builder.add_node("first", first_writer)
    builder.add_node("second", conflicting_writer)
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)
    compiled = builder.compile()

    with pytest.raises(ValueError, match="Conflicting values for key 'agent1' in node_timings_ms"):
        await compiled.ainvoke(create_initial_state(_sample_submission("conflict-run"), now=10.0))
