"""Adversarial behavioral tests for Stage 2A corrective fixes (F1–F8)."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import pytest
from langgraph.errors import NodeCancelledError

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
from app.agents.web_search.agent1_runner import Agent1SearchFailedError
from app.graph.builder import LangGraphAgentOrchestrator, build_orchestration_graph
from app.graph.nodes import (
    aggregate_node,
    make_agent1_node,
    make_agent2_node,
    make_agent3_node,
)
from app.graph.policies import ErrorCategory, GraphExecutionPolicy, classify_exception
from app.graph.state import create_initial_state
from app.providers.gemini import GeminiRateLimitError
from app.providers.llm_router import LLMAllProvidersFailedError
from app.providers.tavily import TavilyUnavailableError
from app.schemas.agent1 import Agent1OverallStatus, Agent1RunResponse
from app.schemas.evidence import EvidencePackage
from app.schemas.idea import IdeaBrief
from app.schemas.research import ResearchCategory, SearchQueryError


def _agent1_output(industry: str = "Retail technology") -> Agent1RunResponse:
    return Agent1RunResponse.model_construct(
        idea_brief=IdeaBrief(
            problem="Independent shops struggle to forecast stock needs.",
            solution="A mobile inventory forecasting application.",
            target_customers=["Independent shop owners"],
            industry=industry,
            business_model="Monthly subscription",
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
        execution_metadata=type(
            "Agent1Metadata", (), {"overall_status": Agent1OverallStatus.SUCCESS}
        )(),
    )


def _agent2_output(
    status: MarketAnalysisStatus = MarketAnalysisStatus.COMPLETED,
    industry: str = "Retail technology",
) -> MarketAnalysisResponse:
    return MarketAnalysisResponse.model_construct(
        status=status,
        market_overview=MarketOverview(
            industry=industry,
            sub_industry="Inventory software",
            business_model="B2B SaaS",
            target_geography=["India"],
            target_customer_segments=["Independent retailers"],
        ),
        evidence=[],
    )


def _submission(run_id: str = "adv-run-001", geo: str = "India") -> StartupSubmission:
    return StartupSubmission(
        run_id=run_id,
        idea=f"A mobile app that forecasts inventory for independent shops ({run_id}).",
        target_geography=geo,
        target_customer="Independent shop owners",
    )


class _SideEffectClock:
    def __init__(self, initial: float = 500.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _BlockingSyncAgent:
    """Sync stub controlled by threading.Events to observe post-timeout continuation."""

    def __init__(self, output: Any) -> None:
        self.output = output
        self.started = threading.Event()
        self.allow_exit = threading.Event()
        self.finished = threading.Event()
        self.calls: list[Any] = []

    def run(self, request: Any) -> Any:
        self.calls.append(request)
        self.started.set()
        self.allow_exit.wait(timeout=3.0)
        self.finished.set()
        return self.output


class _SimpleSyncAgent:
    def __init__(
        self,
        output: Any = None,
        error: BaseException | None = None,
        on_run: Any = None,
    ) -> None:
        self.output = output
        self.error = error
        self.on_run = on_run
        self.calls: list[Any] = []

    def run(self, request: Any) -> Any:
        self.calls.append(request)
        if self.on_run is not None:
            self.on_run()
        if self.error is not None:
            raise self.error
        return self.output


class _SimpleAsyncAgent3:
    def __init__(
        self,
        report: CompetitorReport | None = None,
        error: BaseException | None = None,
        delay_seconds: float = 0.0,
        entered: asyncio.Event | None = None,
    ) -> None:
        self.report = report or CompetitorReport(
            idea="",
            competitors=[],
            search_queries_used=["competitor query"],
            evidence_status="degraded",
        )
        self.error = error
        self.delay_seconds = delay_seconds
        self.entered = entered
        self.calls: list[tuple[str, Any]] = []

    async def run(self, idea: str, *, context: Any = None) -> CompetitorReport:
        self.calls.append((idea, context))
        if self.entered is not None:
            self.entered.set()
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        if self.error is not None:
            raise self.error
        return self.report.model_copy(update={"idea": idea})


# 1 & 2. Sync Agent 1 and Agent 2 workers continue after coroutine timeout, with no duplicate calls.


@pytest.mark.asyncio
async def test_sync_agent1_worker_continues_after_timeout_without_duplicate_invocation():
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=5.0,
        agent1_timeout_seconds=0.04,
        agent2_timeout_seconds=1.0,
        agent3_timeout_seconds=1.0,
        min_node_budget_seconds=0.01,
    )
    agent1 = _BlockingSyncAgent(_agent1_output())
    agent2 = _SimpleSyncAgent(_agent2_output())
    agent3 = _SimpleAsyncAgent3()
    graph = build_orchestration_graph(
        agent1_runner=agent1,
        agent2_agent=agent2,
        agent3_agent=agent3,
        policy=policy,
    )

    try:
        final_state = await graph.ainvoke(create_initial_state(_submission(), policy=policy))
        response = final_state["response"]

        # Graph unblocked and returned timeout while the sync OS thread is still alive.
        assert agent1.started.is_set() is True
        assert agent1.finished.is_set() is False
        assert response.agent1.status == AgentStatus.FAILED
        assert response.agent1.errors[0].code == "timeout"
        assert response.agent2.status == AgentStatus.SKIPPED
        assert response.agent3.status == AgentStatus.SKIPPED
        assert response.overall_status == OrchestrationStatus.FAILED
        assert len(agent1.calls) == 1
        assert final_state["agent1_attempts"] == 1
        assert not agent2.calls
        assert not agent3.calls
    finally:
        agent1.allow_exit.set()

    # Release the thread and verify it completes cleanly with no second invocation.
    assert await asyncio.to_thread(agent1.finished.wait, 2.0) is True
    assert len(agent1.calls) == 1


@pytest.mark.asyncio
async def test_sync_agent2_worker_continues_after_timeout_without_duplicate_invocation():
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=5.0,
        agent1_timeout_seconds=1.0,
        agent2_timeout_seconds=0.04,
        agent3_timeout_seconds=1.0,
        min_node_budget_seconds=0.01,
    )
    a1_out = _agent1_output()
    agent2 = _BlockingSyncAgent(_agent2_output())
    agent3 = _SimpleAsyncAgent3()
    graph = build_orchestration_graph(
        agent1_runner=_SimpleSyncAgent(a1_out),
        agent2_agent=agent2,
        agent3_agent=agent3,
        policy=policy,
    )

    try:
        final_state = await graph.ainvoke(create_initial_state(_submission(), policy=policy))
        response = final_state["response"]

        assert agent2.started.is_set() is True
        assert agent2.finished.is_set() is False
        assert response.agent1.status == AgentStatus.SUCCEEDED
        assert response.agent1.output is a1_out
        assert response.agent2.status == AgentStatus.FAILED
        assert response.agent2.errors[0].code == "timeout"
        assert response.agent3.status == AgentStatus.SKIPPED
        assert response.overall_status == OrchestrationStatus.PARTIAL
        assert len(agent2.calls) == 1
        assert final_state["agent2_attempts"] == 1
        assert not agent3.calls
    finally:
        agent2.allow_exit.set()

    assert await asyncio.to_thread(agent2.finished.wait, 2.0) is True
    assert len(agent2.calls) == 1


# 3. Deterministic task cancellation during Agent 1, Agent 2, and Agent 3.


@pytest.mark.asyncio
async def test_deterministic_task_cancellation_during_agent1_agent2_and_agent3():
    loop = asyncio.get_running_loop()

    # Cancel during Agent 1
    entered_a1 = asyncio.Event()
    release_a1 = threading.Event()
    finished_a1 = threading.Event()

    def _run_a1(_req: Any) -> Agent1RunResponse:
        loop.call_soon_threadsafe(entered_a1.set)
        release_a1.wait(timeout=3.0)
        finished_a1.set()
        return _agent1_output()

    a2_after_a1 = _SimpleSyncAgent(_agent2_output())
    a3_after_a1 = _SimpleAsyncAgent3()
    orch1 = LangGraphAgentOrchestrator(
        agent1_runner=type("A1", (), {"run": staticmethod(_run_a1)})(),
        agent2_agent=a2_after_a1,
        agent3_agent=a3_after_a1,
    )
    task1 = asyncio.create_task(orch1.run(_submission("cancel-a1")))
    try:
        await asyncio.wait_for(entered_a1.wait(), timeout=2.0)
        task1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task1
        assert not a2_after_a1.calls
        assert not a3_after_a1.calls
    finally:
        release_a1.set()
    assert await asyncio.to_thread(finished_a1.wait, 2.0) is True

    # Cancel during Agent 2
    entered_a2 = asyncio.Event()
    release_a2 = threading.Event()
    finished_a2 = threading.Event()

    def _run_a2(_req: Any) -> MarketAnalysisResponse:
        loop.call_soon_threadsafe(entered_a2.set)
        release_a2.wait(timeout=3.0)
        finished_a2.set()
        return _agent2_output()

    a3_after_a2 = _SimpleAsyncAgent3()
    orch2 = LangGraphAgentOrchestrator(
        agent1_runner=_SimpleSyncAgent(_agent1_output()),
        agent2_agent=type("A2", (), {"run": staticmethod(_run_a2)})(),
        agent3_agent=a3_after_a2,
    )
    task2 = asyncio.create_task(orch2.run(_submission("cancel-a2")))
    try:
        await asyncio.wait_for(entered_a2.wait(), timeout=2.0)
        task2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task2
        assert not a3_after_a2.calls
    finally:
        release_a2.set()
    assert await asyncio.to_thread(finished_a2.wait, 2.0) is True

    # Cancel during Agent 3
    entered_a3 = asyncio.Event()
    orch3 = LangGraphAgentOrchestrator(
        agent1_runner=_SimpleSyncAgent(_agent1_output()),
        agent2_agent=_SimpleSyncAgent(_agent2_output()),
        agent3_agent=_SimpleAsyncAgent3(delay_seconds=5.0, entered=entered_a3),
    )
    task3 = asyncio.create_task(orch3.run(_submission("cancel-a3")))
    await asyncio.wait_for(entered_a3.wait(), timeout=2.0)
    task3.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task3


# 4. Consistent handling of uncancelled asyncio.CancelledError across all three agents.


@pytest.mark.asyncio
async def test_uncancelled_cancelled_error_handled_consistently_across_all_three_agents():
    base_state = create_initial_state(_submission())
    base_state["agent1_output"] = _agent1_output()
    base_state["agent2_output"] = _agent2_output()

    # Direct node adapters must propagate asyncio.CancelledError without AgentError conversion.
    with pytest.raises(asyncio.CancelledError):
        await make_agent1_node(_SimpleSyncAgent(error=asyncio.CancelledError()))(base_state)
    with pytest.raises(asyncio.CancelledError):
        await make_agent2_node(_SimpleSyncAgent(error=asyncio.CancelledError()))(base_state)
    with pytest.raises(asyncio.CancelledError):
        await make_agent3_node(_SimpleAsyncAgent3(error=asyncio.CancelledError()))(base_state)

    # Through LangGraph Pregel, uncancelled user-raised CancelledError surfaces as
    # NodeCancelledError (caused by CancelledError), never as an AgentError.
    for node_name, orch in (
        (
            "agent1",
            LangGraphAgentOrchestrator(
                agent1_runner=_SimpleSyncAgent(error=asyncio.CancelledError()),
                agent2_agent=_SimpleSyncAgent(_agent2_output()),
                agent3_agent=_SimpleAsyncAgent3(),
            ),
        ),
        (
            "agent2",
            LangGraphAgentOrchestrator(
                agent1_runner=_SimpleSyncAgent(_agent1_output()),
                agent2_agent=_SimpleSyncAgent(error=asyncio.CancelledError()),
                agent3_agent=_SimpleAsyncAgent3(),
            ),
        ),
        (
            "agent3",
            LangGraphAgentOrchestrator(
                agent1_runner=_SimpleSyncAgent(_agent1_output()),
                agent2_agent=_SimpleSyncAgent(_agent2_output()),
                agent3_agent=_SimpleAsyncAgent3(error=asyncio.CancelledError()),
            ),
        ),
    ):
        with pytest.raises(NodeCancelledError) as exc_info:
            await orch.run(_submission(f"uncancelled-{node_name}"))
        assert exc_info.value.node == node_name
        assert isinstance(exc_info.value.__cause__, asyncio.CancelledError)


# 5. Deadline exhaustion before Agent 1 starts, plus direct graph.ainvoke() single deadline init.


@pytest.mark.asyncio
async def test_deadline_exhausted_before_agent1_starts():
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=10.0,
        agent1_timeout_seconds=10.0,
        agent2_timeout_seconds=10.0,
        agent3_timeout_seconds=10.0,
        min_node_budget_seconds=2.0,
    )
    clock = _SideEffectClock(100.0)
    initial = create_initial_state(_submission(), policy=policy, now=clock())
    # Advance past the deadline before Agent 1 begins.
    clock.advance(9.0)

    agent1 = _SimpleSyncAgent(_agent1_output())
    agent2 = _SimpleSyncAgent(_agent2_output())
    agent3 = _SimpleAsyncAgent3()
    graph = build_orchestration_graph(
        agent1_runner=agent1,
        agent2_agent=agent2,
        agent3_agent=agent3,
        policy=policy,
        clock=clock,
    )
    final_state = await graph.ainvoke(initial)
    response = final_state["response"]

    assert response.agent1.status == AgentStatus.FAILED
    assert response.agent1.errors[0].code == "timeout"
    assert response.agent2.status == AgentStatus.SKIPPED
    assert response.agent3.status == AgentStatus.SKIPPED
    assert response.overall_status == OrchestrationStatus.FAILED
    assert final_state["agent1_attempts"] == 0
    assert final_state["agent2_attempts"] == 0
    assert final_state["agent3_attempts"] == 0
    assert final_state["agent3_context_mode"] == "skipped"
    assert final_state["execution_metadata"]["budget_exhausted_at"] == "agent1"
    assert not agent1.calls
    assert not agent2.calls
    assert not agent3.calls


@pytest.mark.asyncio
async def test_direct_graph_ainvoke_initializes_deadline_once_and_rejects_bool_deadline():
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=10.0,
        agent1_timeout_seconds=10.0,
        agent2_timeout_seconds=10.0,
        agent3_timeout_seconds=10.0,
        min_node_budget_seconds=2.0,
    )
    clock = _SideEffectClock(500.0)
    a1_out = _agent1_output()
    agent2 = _SimpleSyncAgent(_agent2_output())
    agent3 = _SimpleAsyncAgent3()
    graph = build_orchestration_graph(
        agent1_runner=_SimpleSyncAgent(a1_out, on_run=lambda: clock.advance(9.0)),
        agent2_agent=agent2,
        agent3_agent=agent3,
        policy=policy,
        clock=clock,
    )

    # Invoked directly WITHOUT create_initial_state() and with an invalid bool deadline.
    final_state = await graph.ainvoke(
        {
            "submission": _submission("direct-invoke"),
            "workflow_deadline_monotonic": True,  # type: ignore[typeddict-item]
        }
    )
    response = final_state["response"]

    # Deadline was initialized once at 500 + 10 = 510 and persisted; Agent 2 saw remaining=1 < 2.
    assert final_state["workflow_started_monotonic"] == 500.0
    assert final_state["workflow_deadline_monotonic"] == 510.0
    assert response.agent1.status == AgentStatus.SUCCEEDED
    assert response.agent2.status == AgentStatus.FAILED
    assert response.agent2.errors[0].code == "timeout"
    assert response.agent3.status == AgentStatus.SKIPPED
    assert response.overall_status == OrchestrationStatus.PARTIAL
    assert final_state["agent2_attempts"] == 0
    assert final_state["execution_metadata"]["budget_exhausted_at"] == "agent2"
    assert not agent2.calls
    assert not agent3.calls


# 6. Live remaining-workflow-budget clamping (real monotonic time).


@pytest.mark.asyncio
async def test_live_remaining_workflow_budget_clamps_agent2_timeout():
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=0.14,
        agent1_timeout_seconds=5.0,
        agent2_timeout_seconds=5.0,  # Much larger than remaining workflow budget (~0.07s)
        agent3_timeout_seconds=5.0,
        min_node_budget_seconds=0.01,
    )
    a1_out = _agent1_output()
    agent2 = _BlockingSyncAgent(_agent2_output())
    agent3 = _SimpleAsyncAgent3()
    orch = LangGraphAgentOrchestrator(
        agent1_runner=_SimpleSyncAgent(a1_out, on_run=lambda: time.sleep(0.06)),
        agent2_agent=agent2,
        agent3_agent=agent3,
        policy=policy,
    )

    started = time.monotonic()
    try:
        response = await orch.run(_submission("live-clamp"))
        elapsed = time.monotonic() - started
    finally:
        agent2.allow_exit.set()

    # Must time out well below Agent 2's 5.0s configured node timeout.
    assert elapsed < 0.8
    assert response.agent1.status == AgentStatus.SUCCEEDED
    assert response.agent1.output is a1_out
    assert response.agent2.status == AgentStatus.FAILED
    assert response.agent2.errors[0].code == "timeout"
    assert response.agent3.status == AgentStatus.SKIPPED
    assert response.overall_status == OrchestrationStatus.PARTIAL
    assert len(agent2.calls) == 1
    assert not agent3.calls
    assert await asyncio.to_thread(agent2.finished.wait, 2.0) is True


# 7. Concurrent independent graph invocations via asyncio.gather().


@pytest.mark.asyncio
async def test_concurrent_graph_invocations_remain_isolated():
    a1_ok = _agent1_output(industry="FinTech")
    a2_ok = _agent2_output(industry="FinTech")
    a1_partial = _agent1_output(industry="HealthTech")

    orch_ok = LangGraphAgentOrchestrator(
        agent1_runner=_SimpleSyncAgent(a1_ok, on_run=lambda: time.sleep(0.02)),
        agent2_agent=_SimpleSyncAgent(a2_ok, on_run=lambda: time.sleep(0.02)),
        agent3_agent=_SimpleAsyncAgent3(delay_seconds=0.02),
    )
    orch_a2_fail = LangGraphAgentOrchestrator(
        agent1_runner=_SimpleSyncAgent(a1_partial),
        agent2_agent=_SimpleSyncAgent(error=TavilyUnavailableError("503")),
        agent3_agent=_SimpleAsyncAgent3(),
    )
    orch_a1_fail = LangGraphAgentOrchestrator(
        agent1_runner=_SimpleSyncAgent(error=GeminiRateLimitError("429")),
        agent2_agent=_SimpleSyncAgent(_agent2_output()),
        agent3_agent=_SimpleAsyncAgent3(),
    )

    sub_ok = _submission("conc-ok", geo="India")
    sub_a2 = _submission("conc-a2-fail", geo="United States")
    sub_a1 = _submission("conc-a1-fail", geo="Germany")

    state_ok, state_a2, state_a1 = await asyncio.gather(
        orch_ok.graph.ainvoke(create_initial_state(sub_ok)),
        orch_a2_fail.graph.ainvoke(create_initial_state(sub_a2)),
        orch_a1_fail.graph.ainvoke(create_initial_state(sub_a1)),
    )

    assert state_ok["response"].run_id == "conc-ok"
    assert state_ok["response"].submission == sub_ok
    assert state_ok["response"].overall_status == OrchestrationStatus.SUCCEEDED
    assert state_ok["response"].agent1.output is a1_ok
    assert state_ok["response"].agent2.output is a2_ok
    assert state_ok["agent1_attempts"] == 1
    assert state_ok["agent2_attempts"] == 1
    assert state_ok["agent3_attempts"] == 1
    assert set(state_ok["node_timings_ms"]) == {"agent1", "agent2", "agent3", "aggregate"}

    assert state_a2["response"].run_id == "conc-a2-fail"
    assert state_a2["response"].submission == sub_a2
    assert state_a2["response"].overall_status == OrchestrationStatus.PARTIAL
    assert state_a2["response"].agent1.output is a1_partial
    assert state_a2["response"].agent2.status == AgentStatus.FAILED
    assert state_a2["response"].agent3.status == AgentStatus.SKIPPED
    assert state_a2["agent1_attempts"] == 1
    assert state_a2["agent2_attempts"] == 1
    assert state_a2["agent3_attempts"] == 0

    assert state_a1["response"].run_id == "conc-a1-fail"
    assert state_a1["response"].submission == sub_a1
    assert state_a1["response"].overall_status == OrchestrationStatus.FAILED
    assert state_a1["response"].agent1.status == AgentStatus.FAILED
    assert state_a1["response"].agent2.status == AgentStatus.SKIPPED
    assert state_a1["response"].agent3.status == AgentStatus.SKIPPED
    assert state_a1["agent1_attempts"] == 1
    assert state_a1["agent2_attempts"] == 0
    assert state_a1["agent3_attempts"] == 0


@pytest.mark.asyncio
async def test_concurrent_ainvoke_on_same_compiled_graph_isolates_separate_deadlines():
    policy = GraphExecutionPolicy(
        workflow_timeout_seconds=10.0,
        agent1_timeout_seconds=10.0,
        agent2_timeout_seconds=10.0,
        agent3_timeout_seconds=10.0,
        min_node_budget_seconds=1.0,
    )
    shared_graph = build_orchestration_graph(
        agent1_runner=_SimpleSyncAgent(_agent1_output()),
        agent2_agent=_SimpleSyncAgent(_agent2_output()),
        agent3_agent=_SimpleAsyncAgent3(delay_seconds=0.01),
        policy=policy,
        clock=lambda: 500.0,
    )

    sub_ok = _submission("shared-ok", geo="India")
    sub_exp = _submission("shared-expired", geo="Germany")
    sub_inf = _submission("shared-invalid-inf", geo="United States")

    state_ok, state_exp, state_inf = await asyncio.gather(
        shared_graph.ainvoke(
            {
                "submission": sub_ok,
                "workflow_started_monotonic": 500.0,
                "workflow_deadline_monotonic": 525.0,
            }
        ),
        shared_graph.ainvoke(
            {
                "submission": sub_exp,
                "workflow_started_monotonic": 480.0,
                "workflow_deadline_monotonic": 490.0,
            }
        ),
        shared_graph.ainvoke(
            {
                "submission": sub_inf,
                "workflow_deadline_monotonic": float("inf"),
            }
        ),
    )

    assert state_ok["response"].run_id == "shared-ok"
    assert state_ok["workflow_deadline_monotonic"] == 525.0
    assert state_ok["response"].overall_status == OrchestrationStatus.SUCCEEDED
    assert state_ok["agent1_attempts"] == 1
    assert state_ok["agent2_attempts"] == 1
    assert state_ok["agent3_attempts"] == 1

    assert state_exp["response"].run_id == "shared-expired"
    assert state_exp["workflow_deadline_monotonic"] == 490.0
    assert state_exp["response"].agent1.status == AgentStatus.FAILED
    assert state_exp["response"].agent1.errors[0].code == "timeout"
    assert state_exp["response"].overall_status == OrchestrationStatus.FAILED
    assert state_exp["agent1_attempts"] == 0

    assert state_inf["response"].run_id == "shared-invalid-inf"
    assert state_inf["workflow_deadline_monotonic"] == 510.0
    assert state_inf["response"].overall_status == OrchestrationStatus.SUCCEEDED
    assert state_inf["agent1_attempts"] == 1


# 8 & 9. Agent 3 non-timeout failure and returned-error failure preserve both upstream outputs.


@pytest.mark.asyncio
async def test_agent3_non_timeout_and_returned_error_failures_preserve_upstream_outputs():
    a1_out = _agent1_output(industry="EdTech")
    a2_out = _agent2_output(industry="EdTech")

    # Non-timeout exception from Agent 3
    res_exc = await LangGraphAgentOrchestrator(
        agent1_runner=_SimpleSyncAgent(a1_out),
        agent2_agent=_SimpleSyncAgent(a2_out),
        agent3_agent=_SimpleAsyncAgent3(error=RuntimeError("raw secret=no-leak")),
    ).run(_submission("a3-exc"))

    assert res_exc.agent1.status == AgentStatus.SUCCEEDED
    assert res_exc.agent1.output is a1_out
    assert res_exc.agent2.status == AgentStatus.SUCCEEDED
    assert res_exc.agent2.output is a2_out
    assert res_exc.agent3.status == AgentStatus.FAILED
    assert res_exc.agent3.output is None
    assert res_exc.agent3.errors[0].code == "agent_execution_failed"
    assert "no-leak" not in res_exc.agent3.errors[0].message
    assert res_exc.overall_status == OrchestrationStatus.PARTIAL

    # Returned empty search_queries_used + errors from Agent 3
    err_report = CompetitorReport(
        idea="",
        competitors=[],
        search_queries_used=[],
        errors=["internal token=secret-value"],
        evidence_status="insufficient",
    )
    res_ret = await LangGraphAgentOrchestrator(
        agent1_runner=_SimpleSyncAgent(a1_out),
        agent2_agent=_SimpleSyncAgent(a2_out),
        agent3_agent=_SimpleAsyncAgent3(report=err_report),
    ).run(_submission("a3-returned-err"))

    assert res_ret.agent1.status == AgentStatus.SUCCEEDED
    assert res_ret.agent1.output is a1_out
    assert res_ret.agent2.status == AgentStatus.SUCCEEDED
    assert res_ret.agent2.output is a2_out
    assert res_ret.agent3.status == AgentStatus.FAILED
    assert res_ret.agent3.output is not None
    assert "secret-value" not in str(res_ret.model_dump())
    assert res_ret.overall_status == OrchestrationStatus.PARTIAL


# 10. Malformed handoff / context construction failures report zero attempts.


@pytest.mark.asyncio
async def test_malformed_handoff_and_context_construction_report_zero_attempts():
    # Agent 2 malformed hint fails before agent2.run() is invoked.
    base_a1 = _agent1_output()
    bad_brief = base_a1.idea_brief.model_construct(
        problem=base_a1.idea_brief.problem,
        solution=base_a1.idea_brief.solution,
        target_customers=base_a1.idea_brief.target_customers,
        industry={"not": "a-string"},
        business_model=999,
        target_geography=base_a1.idea_brief.target_geography,
        missing_information=[],
        assumptions=[],
    )
    bad_a1 = base_a1.model_copy(update={"idea_brief": bad_brief})
    agent2 = _SimpleSyncAgent(_agent2_output())
    agent3 = _SimpleAsyncAgent3()

    graph_a2 = build_orchestration_graph(
        agent1_runner=_SimpleSyncAgent(bad_a1),
        agent2_agent=agent2,
        agent3_agent=agent3,
    )
    state_a2 = await graph_a2.ainvoke(create_initial_state(_submission("bad-a2-handoff")))
    assert state_a2["agent2_status"] == AgentStatus.FAILED
    assert state_a2["agent2_attempts"] == 0
    assert not agent2.calls
    assert state_a2["agent3_status"] == AgentStatus.SKIPPED
    assert state_a2["agent3_context_mode"] == "skipped"
    assert state_a2["overall_status"] == OrchestrationStatus.PARTIAL

    # Agent 3 context construction fails before agent3.run() is invoked.
    bad_a2 = MarketAnalysisResponse.model_construct(
        status=MarketAnalysisStatus.COMPLETED,
        market_overview=None,  # Invalid for Agent3Context(market_overview: MarketOverview)
        evidence=[],
    )
    agent3_ctx = _SimpleAsyncAgent3()
    graph_a3 = build_orchestration_graph(
        agent1_runner=_SimpleSyncAgent(_agent1_output()),
        agent2_agent=_SimpleSyncAgent(bad_a2),
        agent3_agent=agent3_ctx,
    )
    state_a3 = await graph_a3.ainvoke(create_initial_state(_submission("bad-a3-ctx")))
    assert state_a3["agent3_status"] == AgentStatus.FAILED
    assert state_a3["agent3_attempts"] == 0
    assert state_a3["agent3_context_mode"] == "pending"
    assert not agent3_ctx.calls
    assert state_a3["overall_status"] == OrchestrationStatus.PARTIAL


# 11. Mixed LLMAllProvidersFailedError and Agent1SearchFailedError classifications + empty lists.


def test_mixed_and_empty_provider_batch_classifications():
    # LLMAllProvidersFailedError: empty attempts -> UNKNOWN, non-retryable
    res_empty_llm = classify_exception(
        LLMAllProvidersFailedError("failed", attempts=[], http_status=503)
    )
    assert res_empty_llm.category == ErrorCategory.UNKNOWN
    assert res_empty_llm.retryable is False
    assert res_empty_llm.retry_hint == "none"

    # Mixed config + timeout -> PROVIDER_UNAVAILABLE, retryable backoff
    res_cfg_timeout = classify_exception(
        LLMAllProvidersFailedError(
            "failed",
            attempts=[
                {"provider": "gemini", "error_type": "config_error"},
                {"provider": "groq", "error_type": "timeout"},
            ],
            http_status=503,
        )
    )
    assert res_cfg_timeout.category == ErrorCategory.PROVIDER_UNAVAILABLE
    assert res_cfg_timeout.safe_code == "agent_execution_failed"
    assert res_cfg_timeout.retryable is True
    assert res_cfg_timeout.retry_hint == "backoff"

    # Mixed rate_limit + auth_error -> RATE_LIMIT, rate_limit_backoff
    res_rl_auth = classify_exception(
        LLMAllProvidersFailedError(
            "failed",
            attempts=[
                {"provider": "gemini", "error_type": "rate_limit"},
                {"provider": "groq", "error_type": "auth_error"},
            ],
            http_status=503,
        )
    )
    assert res_rl_auth.category == ErrorCategory.RATE_LIMIT
    assert res_rl_auth.retryable is True
    assert res_rl_auth.retry_hint == "rate_limit_backoff"

    # Agent1SearchFailedError: empty errors -> UNKNOWN, non-retryable
    res_empty_search = classify_exception(
        Agent1SearchFailedError("failed", errors=[], http_status=503)
    )
    assert res_empty_search.category == ErrorCategory.UNKNOWN
    assert res_empty_search.retryable is False
    assert res_empty_search.retry_hint == "none"

    # Mixed rate_limit + invalid_response -> RATE_LIMIT
    res_search_rl = classify_exception(
        Agent1SearchFailedError(
            "failed",
            errors=[
                SearchQueryError(
                    query="q1",
                    category=ResearchCategory.MARKET_RESEARCH,
                    error_type="rate_limit",
                    message="429",
                ),
                SearchQueryError(
                    query="q2",
                    category=ResearchCategory.COMPETITOR_RESEARCH,
                    error_type="invalid_response",
                    message="bad json",
                ),
            ],
            http_status=503,
        )
    )
    assert res_search_rl.category == ErrorCategory.RATE_LIMIT
    assert res_search_rl.retryable is True
    assert res_search_rl.retry_hint == "rate_limit_backoff"

    # All invalid_response -> VALIDATION_OR_SCHEMA, non-retryable
    res_search_invalid = classify_exception(
        Agent1SearchFailedError(
            "failed",
            errors=[
                SearchQueryError(
                    query="q1",
                    category=ResearchCategory.MARKET_RESEARCH,
                    error_type="invalid_response",
                    message="bad json",
                )
            ],
            http_status=503,
        )
    )
    assert res_search_invalid.category == ErrorCategory.VALIDATION_OR_SCHEMA
    assert res_search_invalid.retryable is False
    assert res_search_invalid.retry_hint == "none"


# Aggregate alignment with routing on non-SUCCEEDED states other than FAILED (F4).


@pytest.mark.asyncio
async def test_aggregate_handles_non_succeeded_non_failed_upstream_states_safely():
    # Agent 1 in IDLE -> Agents 2 & 3 must be SKIPPED (not WAITING), overall FAILED.
    state_a1_idle = create_initial_state(_submission("agg-a1-idle"))
    result_a1_idle = await aggregate_node(state_a1_idle)
    assert result_a1_idle["agent2_status"] == AgentStatus.SKIPPED
    assert result_a1_idle["agent3_status"] == AgentStatus.SKIPPED
    assert result_a1_idle["agent3_context_mode"] == "skipped"
    assert result_a1_idle["overall_status"] == OrchestrationStatus.FAILED
    assert result_a1_idle["response"].overall_status == OrchestrationStatus.FAILED

    # Agent 1 SUCCEEDED, Agent 2 WAITING -> Agent 3 must be SKIPPED (not WAITING), overall PARTIAL.
    state_a2_waiting = create_initial_state(_submission("agg-a2-waiting"))
    state_a2_waiting["agent1_status"] = AgentStatus.SUCCEEDED
    state_a2_waiting["agent1_output"] = _agent1_output()
    state_a2_waiting["agent2_status"] = AgentStatus.WAITING
    result_a2_waiting = await aggregate_node(state_a2_waiting)
    assert result_a2_waiting["agent3_status"] == AgentStatus.SKIPPED
    assert result_a2_waiting["agent3_context_mode"] == "skipped"
    assert result_a2_waiting["overall_status"] == OrchestrationStatus.PARTIAL
    assert result_a2_waiting["response"].overall_status == OrchestrationStatus.PARTIAL
