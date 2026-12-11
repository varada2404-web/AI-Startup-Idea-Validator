"""Typed shared contracts for sequential Agent 1 → Agent 2 → Agent 3 → Agent 4 runs."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Generic, TypeVar
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.agents.competitor_analysis.schemas import CompetitorReport
from app.agents.market_analysis.schemas import (
    MarketAnalysisResponse,
    MarketEvidenceItem,
    MarketOverview,
)
from app.agents.swot_risk.schemas import SWOTReport
from app.schemas.agent1 import Agent1RunResponse
from app.schemas.evidence import PackagedEvidence
from app.schemas.idea import IdeaBrief

AgentOutputT = TypeVar("AgentOutputT", bound=BaseModel)


class AgentStatus(StrEnum):
    """Lifecycle state recorded for one agent in the orchestration result."""

    NOT_STARTED = "not_started"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    PARTIAL = "partial"
    FAILED = "failed"
    SKIPPED = "skipped"


class OrchestrationStatus(StrEnum):
    """Aggregate result state for a sequential three-agent run."""

    SUCCEEDED = "succeeded"
    PARTIAL = "partial"
    FAILED = "failed"


class AgentName(StrEnum):
    AGENT1 = "agent1"
    AGENT2 = "agent2"
    AGENT3 = "agent3"
    AGENT4 = "agent4"


class StartupSubmission(BaseModel):
    """Original user submission retained unchanged across all agent handoffs."""

    model_config = ConfigDict(str_strip_whitespace=True)

    run_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1, max_length=128)
    idea: str = Field(min_length=20, max_length=4000)
    target_geography: str = Field(min_length=2, max_length=120)
    target_customer: str | None = Field(default=None, max_length=300)


class EvidenceReference(BaseModel):
    """Compact source pointer retaining provenance without duplicating agent schemas."""

    model_config = ConfigDict(str_strip_whitespace=True)

    source_id: str = Field(min_length=1)
    title: str | None = None
    url: str = Field(min_length=1)
    category: str | None = None
    queries: list[str] = Field(default_factory=list)
    matched_categories: list[str] = Field(default_factory=list)


class Agent3Context(BaseModel):
    """Selected, provenance-preserving context supplied to competitor analysis."""

    model_config = ConfigDict(str_strip_whitespace=True)

    run_id: str = Field(min_length=1, max_length=128)
    original_idea: str = Field(min_length=20, max_length=4000)
    target_geography: str = Field(min_length=2, max_length=120)
    target_customer: str | None = Field(default=None, max_length=300)
    idea_brief: IdeaBrief
    agent1_evidence: list[EvidenceReference] = Field(default_factory=list)
    market_overview: MarketOverview
    agent2_evidence: list[EvidenceReference] = Field(default_factory=list)


class AgentError(BaseModel):
    """Sanitized error surfaced by orchestration; never stores exception text."""

    agent: AgentName
    code: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=240)
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AgentResult(BaseModel, Generic[AgentOutputT]):
    """Typed output and status for one agent."""

    status: AgentStatus = AgentStatus.NOT_STARTED
    output: AgentOutputT | None = None
    errors: list[AgentError] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_output_for_status(self) -> AgentResult[AgentOutputT]:
        if self.status in {AgentStatus.SUCCEEDED, AgentStatus.PARTIAL} and self.output is None:
            raise ValueError("succeeded and partial agent results require an output.")
        return self


class OrchestrationResponse(BaseModel):
    """Final result retaining original input and each agent's typed outcome."""

    run_id: str = Field(min_length=1, max_length=128)
    submission: StartupSubmission
    agent1: AgentResult[Agent1RunResponse]
    agent2: AgentResult[MarketAnalysisResponse]
    agent3: AgentResult[CompetitorReport]
    agent4: AgentResult[SWOTReport] | None = None
    overall_status: OrchestrationStatus


def evidence_from_agent1(item: PackagedEvidence) -> EvidenceReference:
    """Map an Agent 1 packaged source to a compact provenance reference."""
    return EvidenceReference(
        source_id=item.evidence_id,
        title=item.title,
        url=item.url,
        category=item.research_category.value,
        queries=list(item.originating_queries),
        matched_categories=[category.value for category in item.matched_categories],
    )


def evidence_from_agent2(item: MarketEvidenceItem) -> EvidenceReference:
    """Map an Agent 2 source to a compact provenance reference."""
    # Keep the mapping explicit so source identifiers and URLs come from the
    # typed MarketEvidenceItem rather than a generated or inferred citation.
    matched_categories = list(item.matched_categories)
    return EvidenceReference(
        source_id=item.source_id,
        title=item.title,
        url=item.url,
        category=matched_categories[0].value if matched_categories else None,
        queries=list(item.matched_queries),
        matched_categories=[
            category.value for category in matched_categories
        ],
    )
