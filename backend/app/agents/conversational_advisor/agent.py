"""
Conversational Advisor Agent (Milestone 3)
-------------------------------------------
Part of: AI-Based Startup Idea Validator with Market Analysis Assistance
Author: Varada

Answers follow-up questions about a startup idea using research gathered
by prior agents (SWOT, market, competitors, MVP, GTM).

In LIVE mode: uses the LLM provider to generate answers.
In DEMO mode: uses rule-based keyword matching for deterministic responses.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.agents.conversational_advisor.schemas import (
    AdvisorRequest,
    AdvisorResponse,
    AdvisorTopic,
    AdvisorTurn,
)

if TYPE_CHECKING:
    pass

# ---------------------------------------------------------------------------
# Topic detection
# ---------------------------------------------------------------------------

_TOPIC_KEYWORDS: dict[AdvisorTopic, list[str]] = {
    "swot": ["swot", "strength", "weakness", "opportunity", "threat", "risk"],
    "market": ["market", "size", "growth", "cagr", "industry", "segment", "tam", "sam", "som"],
    "competitors": ["competitor", "competition", "rival", "alternative", "player", "gap"],
    "mvp": ["mvp", "feature", "product", "build", "launch", "scope", "priority"],
    "gtm": ["gtm", "go-to-market", "channel", "pricing", "customer", "acquisition", "marketing"],
    "risks": ["risk", "challenge", "barrier", "problem", "obstacle", "concern"],
}

_FOLLOW_UP_BY_TOPIC: dict[AdvisorTopic, list[str]] = {
    "swot": [
        "What are the biggest threats to this idea?",
        "How can we turn weaknesses into strengths?",
        "What opportunities should we prioritize?",
    ],
    "market": [
        "What is the addressable market size?",
        "Which customer segment should we target first?",
        "What are the key market trends?",
    ],
    "competitors": [
        "Who are the top 3 competitors?",
        "What gaps do competitors leave open?",
        "How is this idea different from existing solutions?",
    ],
    "mvp": [
        "What is the minimum feature set for launch?",
        "How should we prioritize features?",
        "What experiments should we run first?",
    ],
    "gtm": [
        "What acquisition channels should we use?",
        "What pricing model is recommended?",
        "How should we position this product?",
    ],
    "risks": [
        "What is the highest severity risk?",
        "How can we mitigate regulatory risks?",
        "What is the most likely failure mode?",
    ],
    "general": [
        "What should I focus on first?",
        "Is this a good time to launch?",
        "What is the biggest unknown?",
    ],
}

# ---------------------------------------------------------------------------
# Demo mode rule-based answers
# ---------------------------------------------------------------------------

_DEMO_ANSWERS: dict[AdvisorTopic, str] = {
    "swot": (
        "Based on the SWOT analysis, the key strengths include market timing and product "
        "differentiation. The main weakness is early-stage market validation. "
        "Opportunities exist in underserved segments identified by the competitor analysis. "
        "Primary threats include established players and regulatory changes."
    ),
    "market": (
        "The market analysis shows significant growth potential in this sector. "
        "The TAM is substantial with a healthy CAGR. The most accessible initial segment "
        "is early adopters who face the core pain point most acutely."
    ),
    "competitors": (
        "The competitor analysis identified several existing players. Key gaps include "
        "pricing accessibility and integration simplicity. These gaps represent the "
        "primary opportunity for differentiation."
    ),
    "mvp": (
        "The MVP should focus on the must-have features that directly address the core "
        "user problem. Start with the smallest viable scope, validate with early adopters, "
        "and iterate based on feedback before adding complexity."
    ),
    "gtm": (
        "The go-to-market strategy recommends starting with direct outreach to early "
        "adopters in the primary segment. Focus on one acquisition channel initially, "
        "validate the pricing hypothesis, then expand to additional channels."
    ),
    "risks": (
        "The top risks are market adoption timing, competitive response from established "
        "players, and regulatory compliance requirements. Each has mitigation strategies "
        "documented in the risk analysis."
    ),
    "general": (
        "Based on the full analysis, this startup idea shows promise in an identified "
        "market gap. The key focus areas are: validating the core problem-solution fit, "
        "identifying early adopters, and building the minimum feature set. "
        "Start with the SWOT findings to understand the competitive landscape, "
        "then use the market analysis to size the opportunity."
    ),
}


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class ConversationalAdvisorAgent:
    """
    Answers follow-up questions about a startup idea using prior research context.

    In live mode (llm_provider provided): uses LLM to generate contextual answers.
    In demo mode: uses rule-based keyword matching for deterministic responses.

    Usage:
        agent = ConversationalAdvisorAgent()
        response = await agent.ask(request)
    """

    def __init__(self, llm_provider=None) -> None:  # noqa: ANN001
        self._llm = llm_provider

    async def ask(self, request: AdvisorRequest) -> AdvisorResponse:
        """
        Answer a follow-up question about the startup idea.

        Args:
            request: AdvisorRequest with question, idea, history, and context.

        Returns:
            AdvisorResponse with answer, topic, and suggested follow-ups.
        """
        errors: list[str] = []
        topic = _detect_topic(request.question)

        if self._llm is not None:
            try:
                answer = await self._run_llm_answer(request, topic)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"LLM unavailable, using rule-based fallback: {exc}")
                answer = _build_demo_answer(request.question, topic, request.context)
        else:
            answer = _build_demo_answer(request.question, topic, request.context)

        return AdvisorResponse(
            session_id=request.session_id,
            answer=answer,
            topic=topic,
            suggested_follow_ups=_FOLLOW_UP_BY_TOPIC.get(topic, [])[:3],
            sources_used=list(request.context.keys()),
            errors=errors,
        )

    async def _run_llm_answer(
        self, request: AdvisorRequest, topic: AdvisorTopic
    ) -> str:
        """Generate an LLM-powered answer using prior research context."""
        context_summary = "\n".join(
            f"- {key}: {value[:500]}" for key, value in request.context.items()
        )
        history_text = "\n".join(
            f"{turn.role.upper()}: {turn.content}" for turn in request.history[-6:]
        )

        prompt = (
            f"You are an expert startup advisor. Answer the following question about "
            f"the startup idea: '{request.idea}'.\n\n"
            f"Research context:\n{context_summary}\n\n"
            f"Conversation history:\n{history_text}\n\n"
            f"Question: {request.question}\n\n"
            f"Provide a concise, actionable answer based on the research context."
        )

        return await self._llm.generate(prompt)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _detect_topic(question: str) -> AdvisorTopic:
    """Detect the topic of a question using keyword matching."""
    question_lower = question.lower()
    scores: dict[AdvisorTopic, int] = {}

    for topic, keywords in _TOPIC_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in question_lower)
        if score > 0:
            scores[topic] = score

    if not scores:
        return "general"

    return max(scores, key=lambda t: scores[t])


def _build_demo_answer(
    question: str, topic: AdvisorTopic, context: dict[str, str]
) -> str:
    """Build a rule-based demo answer using context if available."""
    # Use context summary if provided
    context_key = f"{topic}_summary"
    if context_key in context:
        return (
            f"Based on the {topic} analysis: {context[context_key][:600]} "
            f"\n\nFor your specific question about '{question}', "
            f"please refer to the detailed {topic} report above."
        )

    return _DEMO_ANSWERS.get(topic, _DEMO_ANSWERS["general"])


def build_session_history(turns: list[AdvisorTurn]) -> list[AdvisorTurn]:
    """Return the last 10 turns to keep context window manageable."""
    return turns[-10:]
