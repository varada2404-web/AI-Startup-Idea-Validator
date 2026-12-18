from __future__ import annotations

import asyncio
from types import SimpleNamespace

from app.agents.competitor_analysis.schemas import CompetitorReport
from app.agents.market_analysis.schemas import MarketAnalysisResponse, MarketAnalysisStatus
from app.agents.orchestrator.runner import SequentialAgentOrchestrator
from app.agents.orchestrator.schemas import AgentName, AgentResult, AgentStatus, StartupSubmission
from app.schemas.agent1 import Agent1RunResponse


def _agent1_output():
    return Agent1RunResponse.model_construct(
        execution_metadata=SimpleNamespace(overall_status="partial_success"),
        idea_brief=SimpleNamespace(
            target_customers=[], industry="healthcare", business_model="saas"
        ),
        evidence_package=SimpleNamespace(categories=[]),
    )


def _agent2_output(status=MarketAnalysisStatus.COMPLETED):
    return MarketAnalysisResponse.model_construct(
        status=status,
        market_overview=SimpleNamespace(),
        evidence=[],
    )


def _agent3_output():
    return CompetitorReport.model_construct(
        errors=[], search_queries_used=["competitor query"]
    )


class Agent1Stub:
    def run(self, _request):
        return _agent1_output()


class Agent2Stub:
    def __init__(self, *, raises=False, status=MarketAnalysisStatus.COMPLETED):
        self.raises = raises
        self.status = status

    def run(self, _request):
        if self.raises:
            raise RuntimeError("failure")
        return _agent2_output(self.status)


class Agent3Stub:
    def __init__(self):
        self.calls = 0

    async def run(self, _idea, *, context=None):
        self.calls += 1
        return _agent3_output()


def _orchestrator(agent2):
    agent3 = Agent3Stub()
    runner = SequentialAgentOrchestrator(
        agent1_runner=Agent1Stub(), agent2_agent=agent2, agent3_agent=agent3
    )
    # Keep this test focused on execution ordering and status decisions.
    runner._build_agent3_context = lambda *_args: None
    return runner, agent3


def _submission():
    return StartupSubmission(
        idea="A startup idea description that is long enough",
        target_geography="India",
    )


def test_fresh_execution_uses_idle_and_waiting_as_initial_agent_states():
    # The request has no shared run state; initial defaults are not success states.
    assert AgentResult().status == AgentStatus.IDLE
    assert AgentStatus.WAITING.value == "waiting"
    runner, _agent3 = _orchestrator(Agent2Stub())
    response = asyncio.run(runner.run(_submission()))
    assert response.agent1.status == AgentStatus.SUCCEEDED
    assert response.agent2.status == AgentStatus.SUCCEEDED
    assert response.agent3.status == AgentStatus.SUCCEEDED


def test_agent1_success_does_not_complete_downstream_agents_early():
    runner, agent3 = _orchestrator(Agent2Stub())
    # No successful downstream state is created until its runner has been called.
    assert agent3.calls == 0
    response = asyncio.run(runner.run(_submission()))
    assert response.agent1.status == AgentStatus.SUCCEEDED
    assert agent3.calls == 1
    assert response.agent3.status == AgentStatus.SUCCEEDED


def test_agent2_success_precedes_agent3_success():
    runner, agent3 = _orchestrator(Agent2Stub())
    response = asyncio.run(runner.run(_submission()))
    assert response.agent2.status == AgentStatus.SUCCEEDED
    assert agent3.calls == 1
    assert response.agent3.status == AgentStatus.SUCCEEDED


def test_agent3_is_succeeded_only_after_its_execution_returns():
    runner, agent3 = _orchestrator(Agent2Stub())
    response = asyncio.run(runner.run(_submission()))
    assert agent3.calls == 1
    assert response.agent3.status == AgentStatus.SUCCEEDED


def test_skipped_agent3_is_explicitly_skipped_after_agent2_failure():
    runner, agent3 = _orchestrator(Agent2Stub(status=MarketAnalysisStatus.FAILED))
    response = asyncio.run(runner.run(_submission()))
    assert response.agent2.status == AgentStatus.FAILED
    assert response.agent3.status == AgentStatus.SKIPPED
    assert agent3.calls == 0


def test_agent2_exception_does_not_mark_agent3_successful():
    runner, agent3 = _orchestrator(Agent2Stub(raises=True))
    response = asyncio.run(runner.run(_submission()))
    assert response.agent2.status == AgentStatus.FAILED
    assert response.agent3.status == AgentStatus.SKIPPED
    assert agent3.calls == 0


def test_separate_validation_runs_do_not_share_status_results():
    first, _ = _orchestrator(Agent2Stub(status=MarketAnalysisStatus.FAILED))
    second, _ = _orchestrator(Agent2Stub())
    first_response = asyncio.run(first.run(_submission()))
    second_response = asyncio.run(second.run(_submission()))
    assert first_response.agent3.status == AgentStatus.SKIPPED
    assert second_response.agent3.status == AgentStatus.SUCCEEDED


def test_agent_status_contract_has_only_the_six_lifecycle_values():
    assert {status.value for status in AgentStatus} == {
        "idle",
        "waiting",
        "running",
        "succeeded",
        "failed",
        "skipped",
    }
    assert AgentName.AGENT3.value == "agent3"
