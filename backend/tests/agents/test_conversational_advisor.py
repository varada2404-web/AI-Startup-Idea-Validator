"""
Automated tests for Conversational Advisor Agent (Milestone 3)
---------------------------------------------------------------
Run with:  pytest backend/tests/agents/test_conversational_advisor.py -v
"""

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from app.agents.conversational_advisor import ConversationalAdvisorAgent
from app.agents.conversational_advisor.schemas import (
    AdvisorRequest,
    AdvisorResponse,
    AdvisorTurn,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_request(
    question: str = "What are the main risks?",
    context: dict | None = None,
) -> AdvisorRequest:
    return AdvisorRequest(
        session_id=str(uuid4()),
        idea="AI powered resume screener for HR teams",
        question=question,
        history=[],
        context=context or {},
    )


@pytest.fixture
def agent():
    return ConversationalAdvisorAgent()


@pytest.fixture
def agent_with_llm():
    llm = MagicMock()
    llm.generate = AsyncMock(return_value="This is an LLM generated answer.")
    return ConversationalAdvisorAgent(llm_provider=llm)


# ---------------------------------------------------------------------------
# Topic detection
# ---------------------------------------------------------------------------

class TestTopicDetection:
    def test_detects_swot_topic(self):
        from app.agents.conversational_advisor.agent import _detect_topic
        assert _detect_topic("What are the strengths and weaknesses?") == "swot"

    def test_detects_market_topic(self):
        from app.agents.conversational_advisor.agent import _detect_topic
        assert _detect_topic("What is the market size and CAGR?") == "market"

    def test_detects_competitor_topic(self):
        from app.agents.conversational_advisor.agent import _detect_topic
        assert _detect_topic("Who are the main competitors?") == "competitors"

    def test_detects_mvp_topic(self):
        from app.agents.conversational_advisor.agent import _detect_topic
        assert _detect_topic("What features should the MVP include?") == "mvp"

    def test_detects_gtm_topic(self):
        from app.agents.conversational_advisor.agent import _detect_topic
        assert _detect_topic("What is the gtm strategy and pricing?") == "gtm"

    def test_detects_risks_topic(self):
        from app.agents.conversational_advisor.agent import _detect_topic
        assert _detect_topic("What are the biggest risks and challenges?") == "risks"

    def test_fallback_to_general(self):
        from app.agents.conversational_advisor.agent import _detect_topic
        assert _detect_topic("Tell me everything") == "general"


# ---------------------------------------------------------------------------
# Demo mode (no LLM)
# ---------------------------------------------------------------------------

class TestDemoMode:
    @pytest.mark.asyncio
    async def test_returns_advisor_response(self, agent):
        request = _make_request("What are the main risks?")
        response = await agent.ask(request)
        assert isinstance(response, AdvisorResponse)

    @pytest.mark.asyncio
    async def test_response_has_answer(self, agent):
        request = _make_request("What are the main risks?")
        response = await agent.ask(request)
        assert response.answer
        assert len(response.answer) > 10

    @pytest.mark.asyncio
    async def test_response_has_session_id(self, agent):
        request = _make_request()
        response = await agent.ask(request)
        assert response.session_id == request.session_id

    @pytest.mark.asyncio
    async def test_response_has_topic(self, agent):
        request = _make_request("What are the main risks?")
        response = await agent.ask(request)
        assert response.topic in ("risks", "swot", "general")

    @pytest.mark.asyncio
    async def test_response_has_follow_ups(self, agent):
        request = _make_request("What are the main risks?")
        response = await agent.ask(request)
        assert isinstance(response.suggested_follow_ups, list)
        assert len(response.suggested_follow_ups) > 0

    @pytest.mark.asyncio
    async def test_uses_context_if_provided(self, agent):
        request = _make_request(
            "Tell me about the market",
            context={"market_summary": "The AI HR market is worth $3B with 25% CAGR."},
        )
        response = await agent.ask(request)
        assert response.answer
        assert response.sources_used == ["market_summary"]

    @pytest.mark.asyncio
    async def test_no_errors_in_demo_mode(self, agent):
        request = _make_request()
        response = await agent.ask(request)
        assert response.errors == []

    @pytest.mark.asyncio
    async def test_different_topics_give_different_answers(self, agent):
        market_req = _make_request("What is the market size?")
        risk_req = _make_request("What are the biggest risks?")
        market_resp = await agent.ask(market_req)
        risk_resp = await agent.ask(risk_req)
        assert market_resp.answer != risk_resp.answer


# ---------------------------------------------------------------------------
# Live mode (with LLM)
# ---------------------------------------------------------------------------

class TestLiveMode:
    @pytest.mark.asyncio
    async def test_uses_llm_when_provided(self, agent_with_llm):
        request = _make_request("What are the main risks?")
        response = await agent_with_llm.ask(request)
        assert response.answer == "This is an LLM generated answer."
        assert response.errors == []

    @pytest.mark.asyncio
    async def test_falls_back_to_demo_on_llm_failure(self):
        llm = MagicMock()
        llm.generate = AsyncMock(side_effect=RuntimeError("LLM unavailable"))
        agent = ConversationalAdvisorAgent(llm_provider=llm)
        request = _make_request("What are the main risks?")
        response = await agent.ask(request)
        assert response.answer
        assert len(response.errors) == 1
        assert "fallback" in response.errors[0].lower()


# ---------------------------------------------------------------------------
# Session history
# ---------------------------------------------------------------------------

class TestSessionHistory:
    def test_build_session_history_limits_turns(self):
        from app.agents.conversational_advisor.agent import build_session_history
        turns = [
            AdvisorTurn(role="user", content=f"Question {i}")
            for i in range(15)
        ]
        result = build_session_history(turns)
        assert len(result) == 10

    def test_build_session_history_keeps_latest(self):
        from app.agents.conversational_advisor.agent import build_session_history
        turns = [
            AdvisorTurn(role="user", content=f"Question {i}")
            for i in range(15)
        ]
        result = build_session_history(turns)
        assert result[-1].content == "Question 14"
