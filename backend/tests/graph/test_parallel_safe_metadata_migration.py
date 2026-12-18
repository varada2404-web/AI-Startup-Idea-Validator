"""Focused tests for Step 1B: parallel-safe node metadata migration."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import pytest
from langgraph.channels import BinaryOperatorAggregate, LastValue
from langgraph.graph import END, START, StateGraph

from app.agents.competitor_analysis.schemas import CompetitorReport
from app.agents.market_analysis.schemas import (
    MarketAnalysisResponse,
    MarketAnalysisStatus,
    MarketOverview,
)
from app.agents.orchestrator.schemas import (
    AgentStatus,
    OrchestrationStatus,
    StartupSubmission,
)
from app.graph.builder import build_orchestration_graph
from app.graph.nodes import (
    make_agent1_node,
    make_agent2_node,
    make_agent3_node,
    make_aggregate_node,
)
from app.graph.policies import GraphExecutionPolicy
from app.graph.routing import NODE_AGENT1, NODE_AGENT2, NODE_AGENT3, NODE_AGGREGATE
from app.graph.state import (
    OrchestrationGraphState,
    create_initial_state,
    default_execution_metadata,
    empty_agent_retry_record,
    merge_execution_metadata,
)
from app.providers.tavily import TavilyUnavailableError
from app.schemas.agent1 import Agent1OverallStatus, Agent1RunResponse
from app.schemas.evidence import EvidencePackage
from app.schemas.idea import IdeaBrief


class _ManualClock:
    def __init__(self, start: float = 100.0) -> None:
        self._now = start

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


def _submission(run_id: str = "step1b-run") -> StartupSubmission:
    return StartupSubmission(
        run_id=run_id,
        idea="AI-assisted accounts receivable reconciliation tool for B2B distributors in India.",
        target_geography="India",
        target_customer="Mid-market B2B distributors",
    )


def _agent1_output() -> Agent1RunResponse:
    return Agent1RunResponse.model_construct(
        idea_brief=IdeaBrief(
            problem="Manual reconciliation causes slow collections.",
            solution="Automated ERP invoice matching.",
            target_customers=["Mid-market B2B distributors"],
            industry="B2B FinTech",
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
        execution_metadata=SimpleNamespace(overall_status=Agent1OverallStatus.SUCCESS),
    )


def _agent2_output() -> MarketAnalysisResponse:
    return MarketAnalysisResponse.model_construct(
        status=MarketAnalysisStatus.COMPLETED,
        market_overview=MarketOverview(
            industry="B2B FinTech",
            sub_industry="AR Automation",
            business_model="B2B SaaS",
            target_geography=["India"],
            target_customer_segments=["Mid-market B2B distributors"],
        ),
        evidence=[],
    )


def _agent3_output() -> CompetitorReport:
    return CompetitorReport(
        idea="AI accounts receivable tool",
        competitors=[],
        search_queries_used=["AR automation India"],
        evidence_sources=[],
        errors=[],
    )


class _SyncStub:
    def __init__(self, results: list[Any]) -> None:
        self._results = list(results)
        self.calls: int = 0

    def run(self, *_args: Any, **_kwargs: Any) -> Any:
        self.calls += 1
        outcome = self._results[min(self.calls - 1, len(self._results) - 1)]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class _AsyncAgent3Stub:
    def __init__(self, results: list[Any]) -> None:
        self._results = list(results)
        self.calls: int = 0

    async def run(self, *_args: Any, **_kwargs: Any) -> CompetitorReport:
        self.calls += 1
        outcome = self._results[min(self.calls - 1, len(self._results) - 1)]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


# ---------------------------------------------------------------------------
# 1. merge_execution_metadata Unit Tests
# ---------------------------------------------------------------------------


def test_merge_execution_metadata_merges_independent_agent_deltas_without_mutation():
    policy = GraphExecutionPolicy()
    initial = default_execution_metadata(policy)
    initial_snapshot = copy.deepcopy(initial)

    delta_a1 = {
        "workflow_timeout_seconds": policy.workflow_timeout_seconds,
        "agent2_failure_policy": policy.agent2_failure_policy,
        "retries_enabled": policy.retries_enabled,
        "agent_retries": {
            "agent1": {
                "attempts": 2,
                "retries": 1,
                "retry_reasons": ["provider_unavailable"],
                "backoff_durations_seconds": [0.25],
                "retry_stop_reason": None,
            }
        },
    }
    delta_a2 = {
        "workflow_timeout_seconds": policy.workflow_timeout_seconds,
        "agent2_failure_policy": policy.agent2_failure_policy,
        "retries_enabled": policy.retries_enabled,
        "agent_retries": {
            "agent2": {
                "attempts": 1,
                "retries": 0,
                "retry_reasons": [],
                "backoff_durations_seconds": [],
                "retry_stop_reason": None,
            }
        },
    }

    after_a1 = merge_execution_metadata(initial, delta_a1)
    after_a2 = merge_execution_metadata(after_a1, delta_a2)

    assert initial == initial_snapshot
    assert after_a2["agent_retries"]["agent1"]["attempts"] == 2
    assert after_a2["agent_retries"]["agent1"]["retry_reasons"] == ["provider_unavailable"]
    assert after_a2["agent_retries"]["agent2"]["attempts"] == 1
    # Unexecuted agent retains its default empty record.
    assert after_a2["agent_retries"]["agent3"] == empty_agent_retry_record()
    assert after_a2["budget_exhausted_at"] is None

    # Mutating source delta after merge must not affect merged metadata.
    delta_a1["agent_retries"]["agent1"]["retry_reasons"].append("mutated")
    assert after_a2["agent_retries"]["agent1"]["retry_reasons"] == ["provider_unavailable"]


def test_merge_execution_metadata_rejects_conflicting_keys_and_preserves_first_exhaustion():
    rec_a = {
        "attempts": 1,
        "retries": 0,
        "retry_reasons": [],
        "backoff_durations_seconds": [],
        "retry_stop_reason": None,
    }
    rec_b = {
        "attempts": 2,
        "retries": 1,
        "retry_reasons": ["rate_limit"],
        "backoff_durations_seconds": [1.0],
        "retry_stop_reason": None,
    }

    # Conflicting populated retry records for the same agent fail loudly.
    with pytest.raises(
        ValueError, match="Conflicting values for key 'agent1' in execution_metadata"
    ):
        merge_execution_metadata(
            {"agent_retries": {"agent1": rec_a}},
            {"agent_retries": {"agent1": rec_b}},
        )

    # Conflicting top-level policy values fail loudly.
    with pytest.raises(
        ValueError, match="Conflicting values for key 'workflow_timeout_seconds'"
    ):
        merge_execution_metadata(
            {"workflow_timeout_seconds": 60.0},
            {"workflow_timeout_seconds": 120.0},
        )

    # Placeholder empty record does not overwrite an already-populated record.
    kept = merge_execution_metadata(
        {"agent_retries": {"agent1": rec_a}},
        {"agent_retries": {"agent1": empty_agent_retry_record()}},
    )
    assert kept["agent_retries"]["agent1"] == rec_a

    # First recorded budget_exhausted_at is preserved deterministically across concurrent hits.
    exhausted = merge_execution_metadata(
        {"budget_exhausted_at": "agent2"},
        {"budget_exhausted_at": "agent3"},
    )
    assert exhausted["budget_exhausted_at"] == "agent2"

    upgraded = merge_execution_metadata(
        {"budget_exhausted_at": None},
        {"budget_exhausted_at": "agent3"},
    )
    assert upgraded["budget_exhausted_at"] == "agent3"


# ---------------------------------------------------------------------------
# 2. Direct Node Delta & Disjoint LastValue Ownership Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_nodes_emit_single_key_deltas_and_have_no_overlapping_last_value_writes():
    policy = GraphExecutionPolicy()
    clock = _ManualClock(200.0)
    node1 = make_agent1_node(_SyncStub([_agent1_output()]), policy=policy, clock=clock)
    node2 = make_agent2_node(_SyncStub([_agent2_output()]), policy=policy, clock=clock)
    node3 = make_agent3_node(_AsyncAgent3Stub([_agent3_output()]), policy=policy, clock=clock)
    agg = make_aggregate_node(clock=clock)

    state = create_initial_state(_submission("delta-check"), policy=policy, now=clock())
    state["agent1_output"] = _agent1_output()
    state["agent2_output"] = _agent2_output()

    out1 = await node1(state)
    out2 = await node2(state)
    out3 = await node3(state)

    # Each node emits ONLY its own single-key delta for shared metadata channels.
    assert set(out1["node_timings_ms"]) == {NODE_AGENT1}
    assert set(out2["node_timings_ms"]) == {NODE_AGENT2}
    assert set(out3["node_timings_ms"]) == {NODE_AGENT3}

    assert out1["node_attempts"] == {NODE_AGENT1: 1}
    assert out2["node_attempts"] == {NODE_AGENT2: 1}
    assert out3["node_attempts"] == {NODE_AGENT3: 1}

    assert set(out1["node_retries"]) == {NODE_AGENT1}
    assert set(out2["node_retries"]) == {NODE_AGENT2}
    assert set(out3["node_retries"]) == {NODE_AGENT3}

    assert set(out1["execution_metadata"]["agent_retries"]) == {NODE_AGENT1}
    assert set(out2["execution_metadata"]["agent_retries"]) == {NODE_AGENT2}
    assert set(out3["execution_metadata"]["agent_retries"]) == {NODE_AGENT3}

    assert "budget_exhausted_nodes" not in out1
    assert "budget_exhausted_nodes" not in out2
    assert "budget_exhausted_nodes" not in out3

    # Deadline fields remain strictly read-only on initialized workflows.
    for out in (out1, out2, out3):
        assert "workflow_started_monotonic" not in out
        assert "workflow_deadline_monotonic" not in out
        assert "submission" not in out

    # Inspect actual LangGraph channel types and verify ZERO overlapping LastValue writes
    # across Agent 1, Agent 2, and Agent 3.
    probe_builder: StateGraph[OrchestrationGraphState] = StateGraph(OrchestrationGraphState)
    probe_builder.add_node("noop", lambda s: {})
    probe_builder.add_edge(START, "noop")
    probe_builder.add_edge("noop", END)
    channels = probe_builder.compile().channels

    last_value_keys = {
        name for name, ch in channels.items() if isinstance(ch, LastValue)
    }
    reducer_keys = {
        name for name, ch in channels.items() if isinstance(ch, BinaryOperatorAggregate)
    }
    assert reducer_keys == {
        "execution_metadata",
        "node_timings_ms",
        "node_attempts",
        "node_retries",
        "budget_exhausted_nodes",
    }

    lv1 = set(out1) & last_value_keys
    lv2 = set(out2) & last_value_keys
    lv3 = set(out3) & last_value_keys
    assert lv1.isdisjoint(lv2), f"Overlapping LastValue keys between agent1 and agent2: {lv1 & lv2}"
    assert lv1.isdisjoint(lv3), f"Overlapping LastValue keys between agent1 and agent3: {lv1 & lv3}"
    assert lv2.isdisjoint(lv3), f"Overlapping LastValue keys between agent2 and agent3: {lv2 & lv3}"

    # Aggregate emits single-key timing delta and does not overwrite agent3_context_mode
    # when Agent 3 actually executed.
    completed_state = dict(state)
    completed_state.update(
        {
            "agent1_status": AgentStatus.SUCCEEDED,
            "agent2_status": AgentStatus.SUCCEEDED,
            "agent3_status": AgentStatus.SUCCEEDED,
            "agent3_output": out3["agent3_output"],
            "agent3_context_mode": out3["agent3_context_mode"],
        }
    )
    agg_out = await agg(completed_state)  # type: ignore[arg-type]
    assert set(agg_out["node_timings_ms"]) == {NODE_AGGREGATE}
    assert "agent3_context_mode" not in agg_out


@pytest.mark.asyncio
async def test_agent2_and_agent3_never_write_deadline_fields_even_without_initial_deadline():
    policy = GraphExecutionPolicy(workflow_timeout_seconds=30.0)
    clock = _ManualClock(500.0)
    node2 = make_agent2_node(_SyncStub([_agent2_output()]), policy=policy, clock=clock)
    node3 = make_agent3_node(_AsyncAgent3Stub([_agent3_output()]), policy=policy, clock=clock)

    raw_state: OrchestrationGraphState = {
        "submission": _submission("no-deadline"),
        "agent1_output": _agent1_output(),
        "agent2_output": _agent2_output(),
    }
    out2 = await node2(raw_state)
    out3 = await node3(raw_state)

    assert "workflow_started_monotonic" not in out2
    assert "workflow_deadline_monotonic" not in out2
    assert "workflow_started_monotonic" not in out3
    assert "workflow_deadline_monotonic" not in out3


# ---------------------------------------------------------------------------
# 3. Compiled LangGraph Same-Superstep Multi-Node Fan-Out Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_compiled_langgraph_same_superstep_fanout_merges_all_metadata_safely():
    """Verify real node adapters execute in ONE LangGraph superstep without channel conflicts.

    Note: This test constructs a test-only fan-out graph with pre-seeded upstream
    fixtures solely to verify Step 1B metadata channel safety under concurrent
    superstep writes; production graph topology remains sequential.
    """
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=60.0,
        agent1_max_retries=1,
        agent2_max_retries=0,
        agent3_max_retries=0,
        retry_initial_backoff_seconds=0.1,
        retry_max_backoff_seconds=1.0,
    )
    clock = _ManualClock(1000.0)

    async def fake_sleep(seconds: float) -> None:
        clock.advance(seconds)

    agent1_stub = _SyncStub([TavilyUnavailableError("temporary 503"), _agent1_output()])
    agent2_stub = _SyncStub([_agent2_output()])
    agent3_stub = _AsyncAgent3Stub([_agent3_output()])

    builder: StateGraph[OrchestrationGraphState] = StateGraph(OrchestrationGraphState)
    builder.add_node(
        NODE_AGENT1,
        make_agent1_node(
            agent1_stub,  # type: ignore[arg-type]
            policy=policy,
            clock=clock,
            sleep=fake_sleep,
            jitter_fn=lambda: 0.0,
        ),
    )
    builder.add_node(
        NODE_AGENT2,
        make_agent2_node(
            agent2_stub,  # type: ignore[arg-type]
            policy=policy,
            clock=clock,
            sleep=fake_sleep,
        ),
    )
    builder.add_node(
        NODE_AGENT3,
        make_agent3_node(
            agent3_stub,  # type: ignore[arg-type]
            policy=policy,
            clock=clock,
            sleep=fake_sleep,
        ),
    )
    builder.add_edge(START, NODE_AGENT1)
    builder.add_edge(START, NODE_AGENT2)
    builder.add_edge(START, NODE_AGENT3)
    builder.add_edge(NODE_AGENT1, END)
    builder.add_edge(NODE_AGENT2, END)
    builder.add_edge(NODE_AGENT3, END)
    compiled = builder.compile()

    initial = create_initial_state(_submission("same-superstep-ok"), policy=policy, now=clock())
    # Pre-seed upstream fixtures so agent2 and agent3 can execute in the same superstep as agent1.
    initial["agent1_output"] = _agent1_output()
    initial["agent2_output"] = _agent2_output()

    final_state = await compiled.ainvoke(initial)

    assert final_state["agent1_status"] == AgentStatus.SUCCEEDED
    assert final_state["agent2_status"] == AgentStatus.SUCCEEDED
    assert final_state["agent3_status"] == AgentStatus.SUCCEEDED
    assert final_state["agent3_context_mode"] == "full"
    assert final_state["workflow_deadline_monotonic"] == 1060.0

    # All three nodes' timings, attempts, and retries were preserved across the same superstep.
    assert set(final_state["node_timings_ms"]) == {NODE_AGENT1, NODE_AGENT2, NODE_AGENT3}
    assert final_state["node_attempts"] == {NODE_AGENT1: 2, NODE_AGENT2: 1, NODE_AGENT3: 1}
    assert final_state["agent1_attempts"] == 2
    assert final_state["agent2_attempts"] == 1
    assert final_state["agent3_attempts"] == 1

    assert final_state["node_retries"][NODE_AGENT1]["retries"] == 1
    assert final_state["node_retries"][NODE_AGENT1]["backoff_durations_seconds"] == [0.1]
    assert final_state["node_retries"][NODE_AGENT2]["attempts"] == 1
    assert final_state["node_retries"][NODE_AGENT3]["attempts"] == 1

    # Legacy execution_metadata preserved every agent's retry record without clobbering.
    meta_retries = final_state["execution_metadata"]["agent_retries"]
    assert meta_retries[NODE_AGENT1] == final_state["node_retries"][NODE_AGENT1]
    assert meta_retries[NODE_AGENT2] == final_state["node_retries"][NODE_AGENT2]
    assert meta_retries[NODE_AGENT3] == final_state["node_retries"][NODE_AGENT3]
    assert final_state["execution_metadata"]["budget_exhausted_at"] is None
    assert final_state["budget_exhausted_nodes"] == []


@pytest.mark.asyncio
async def test_compiled_langgraph_same_superstep_concurrent_budget_exhaustion():
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=10.0,
        min_node_budget_seconds=2.0,
    )
    clock = _ManualClock(500.0)
    initial = create_initial_state(_submission("same-superstep-budget"), policy=policy, now=clock())
    clock.advance(9.5)  # Remaining 0.5s < min_node_budget_seconds (2.0s)

    builder: StateGraph[OrchestrationGraphState] = StateGraph(OrchestrationGraphState)
    builder.add_node(
        NODE_AGENT1,
        make_agent1_node(_SyncStub([_agent1_output()]), policy=policy, clock=clock),  # type: ignore[arg-type]
    )
    builder.add_node(
        NODE_AGENT2,
        make_agent2_node(_SyncStub([_agent2_output()]), policy=policy, clock=clock),  # type: ignore[arg-type]
    )
    builder.add_node(
        NODE_AGENT3,
        make_agent3_node(_AsyncAgent3Stub([_agent3_output()]), policy=policy, clock=clock),  # type: ignore[arg-type]
    )
    builder.add_edge(START, NODE_AGENT1)
    builder.add_edge(START, NODE_AGENT2)
    builder.add_edge(START, NODE_AGENT3)
    builder.add_edge(NODE_AGENT1, END)
    builder.add_edge(NODE_AGENT2, END)
    builder.add_edge(NODE_AGENT3, END)
    compiled = builder.compile()

    final_state = await compiled.ainvoke(initial)

    assert final_state["agent1_status"] == AgentStatus.FAILED
    assert final_state["agent2_status"] == AgentStatus.FAILED
    assert final_state["agent3_status"] == AgentStatus.FAILED
    assert final_state["agent3_context_mode"] == "budget_exhausted"
    assert final_state["node_attempts"] == {NODE_AGENT1: 0, NODE_AGENT2: 0, NODE_AGENT3: 0}
    assert set(final_state["budget_exhausted_nodes"]) == {NODE_AGENT1, NODE_AGENT2, NODE_AGENT3}
    assert len(final_state["budget_exhausted_nodes"]) == 3
    assert final_state["execution_metadata"]["budget_exhausted_at"] in {
        NODE_AGENT1,
        NODE_AGENT2,
        NODE_AGENT3,
    }


@pytest.mark.asyncio
async def test_compiled_langgraph_same_superstep_conflicting_metadata_raises():
    async def writer_a(_state: OrchestrationGraphState) -> OrchestrationGraphState:
        return {
            "execution_metadata": {
                "agent_retries": {
                    "agent1": {
                        "attempts": 1,
                        "retries": 0,
                        "retry_reasons": [],
                        "backoff_durations_seconds": [],
                        "retry_stop_reason": None,
                    }
                }
            }
        }

    async def writer_b(_state: OrchestrationGraphState) -> OrchestrationGraphState:
        return {
            "execution_metadata": {
                "agent_retries": {
                    "agent1": {
                        "attempts": 2,
                        "retries": 1,
                        "retry_reasons": ["timeout"],
                        "backoff_durations_seconds": [0.5],
                        "retry_stop_reason": None,
                    }
                }
            }
        }

    builder: StateGraph[OrchestrationGraphState] = StateGraph(OrchestrationGraphState)
    builder.add_node("writer_a", writer_a)
    builder.add_node("writer_b", writer_b)
    builder.add_edge(START, "writer_a")
    builder.add_edge(START, "writer_b")
    builder.add_edge("writer_a", END)
    builder.add_edge("writer_b", END)
    compiled = builder.compile()

    with pytest.raises(
        ValueError, match="Conflicting values for key 'agent1' in execution_metadata"
    ):
        await compiled.ainvoke(create_initial_state(_submission("conflict-superstep"), now=10.0))


# ---------------------------------------------------------------------------
# 4. Production Sequential Graph Parity Check
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sequential_orchestration_graph_populates_reducer_channels_consistently():
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=60.0,
        agent1_max_retries=1,
        retry_initial_backoff_seconds=0.05,
        retry_max_backoff_seconds=1.0,
    )
    clock = _ManualClock(50.0)

    async def fake_sleep(seconds: float) -> None:
        clock.advance(seconds)

    graph = build_orchestration_graph(
        agent1_runner=_SyncStub([TavilyUnavailableError("503"), _agent1_output()]),  # type: ignore[arg-type]
        agent2_agent=_SyncStub([_agent2_output()]),  # type: ignore[arg-type]
        agent3_agent=_AsyncAgent3Stub([_agent3_output()]),  # type: ignore[arg-type]
        policy=policy,
        clock=clock,
        sleep=fake_sleep,
        jitter_fn=lambda: 0.0,
    )

    final_state = await graph.ainvoke(
        create_initial_state(_submission("seq-parity"), policy=policy, now=clock())
    )
    response = final_state["response"]

    assert response.overall_status == OrchestrationStatus.SUCCEEDED
    assert set(final_state["node_timings_ms"]) == {
        NODE_AGENT1,
        NODE_AGENT2,
        NODE_AGENT3,
        NODE_AGGREGATE,
    }
    assert final_state["node_attempts"] == {NODE_AGENT1: 2, NODE_AGENT2: 1, NODE_AGENT3: 1}
    assert final_state["node_retries"][NODE_AGENT1]["retries"] == 1
    assert final_state["execution_metadata"]["agent_retries"][NODE_AGENT1]["retries"] == 1
    assert final_state["execution_metadata"]["agent_retries"][NODE_AGENT2]["attempts"] == 1
    assert final_state["execution_metadata"]["agent_retries"][NODE_AGENT3]["attempts"] == 1
    assert final_state["budget_exhausted_nodes"] == []
    assert final_state["agent3_context_mode"] == "full"
