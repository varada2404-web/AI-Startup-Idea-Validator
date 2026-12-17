"""Pydantic schemas for the Conversational Advisor Agent (Milestone 3).

The advisor answers follow-up questions about a startup idea using the
research already gathered by prior agents (SWOT, market, competitors, MVP, GTM).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

AdvisorRole = Literal["user", "assistant"]

AdvisorTopic = Literal[
    "swot",
    "market",
    "competitors",
    "mvp",
    "gtm",
    "risks",
    "general",
]


class AdvisorTurn(BaseModel):
    """A single message in the conversation."""

    role: AdvisorRole
    content: str = Field(..., min_length=1, max_length=4000)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    topic: AdvisorTopic = "general"


class ConversationSession(BaseModel):
    """Full conversation session for a startup idea."""

    session_id: str
    idea: str = Field(..., min_length=10, max_length=2000)
    history: list[AdvisorTurn] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AdvisorRequest(BaseModel):
    """Request to ask a follow-up question."""

    session_id: str = Field(..., min_length=1)
    idea: str = Field(..., min_length=10, max_length=2000)
    question: str = Field(..., min_length=3, max_length=1000)
    history: list[AdvisorTurn] = Field(default_factory=list)
    context: dict[str, str] = Field(
        default_factory=dict,
        description="Optional prior agent outputs as context (swot_summary, market_summary, etc.)",
    )


class AdvisorResponse(BaseModel):
    """Response from the Conversational Advisor."""

    session_id: str
    answer: str
    topic: AdvisorTopic = "general"
    suggested_follow_ups: list[str] = Field(default_factory=list)
    sources_used: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
