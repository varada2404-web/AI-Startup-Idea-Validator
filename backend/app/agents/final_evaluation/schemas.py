"""Typed Pydantic v2 schemas for Step 5 — Final Output Architecture and Report Composition.

All models in this module preserve original six-agent outputs, canonical evidence
provenance, epistemic classifications, individual confidence scales, and execution
limitations without averaging incompatible confidence metrics or fabricating data.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.agents.competitor_analysis.schemas import (
    CompetitorProfile,
    CompetitorReport,
    CompetitorSearchStatus,
    EvidenceClaim,
)
from app.agents.gtm_strategy.schemas import (
    GTMAcquisitionChannel,
    GTMLaunchPhase,
    GTMPricingStrategyItem,
    GTMRiskOrDependency,
    GTMStrategyResponse,
    GTMSuccessMetric,
    GTMValidationExperiment,
    MarketEntryStrategy,
    PositioningMessagingPlan,
)
from app.agents.market_analysis.schemas import (
    ConfidenceLevel,
    CustomerPainPoint,
    CustomerSegment,
    DemandSignal,
    GeographicOpportunity,
    IndustryOpportunity,
    MarketAnalysisResponse,
    MarketGrowth,
    MarketOverview,
    MarketSizeEstimate,
)
from app.agents.mvp_recommendation.schemas import (
    EarlyAdopterProfile,
    MVPDependencyItem,
    MVPFeatureSpec,
    MVPRecommendationResponse,
    MVPScopePlan,
    MVPSuccessMetric,
    MVPValidationExperiment,
    PrioritizedFeatureEntry,
    ProblemSolutionDefinition,
)
from app.agents.orchestrator.schemas import (
    AgentError,
    AgentStatus,
    OrchestrationStatus,
)
from app.agents.swot_risk._phase2_schemas import (
    PrioritizedRiskEntry,
    SWOTFinding,
    SWOTRiskAnalysisResponse,
    SWOTRiskAssessment,
)
from app.graph.contracts import (
    AggregatedNumericFact,
    CanonicalClaim,
    CanonicalSourceRecord,
    ConflictingEvidenceRecord,
)
from app.graph.phase2_contracts import EvidenceConfidence, StrategicAssumption
from app.graph.state import StrategicStatus
from app.schemas.agent1 import Agent1RunResponse
from app.schemas.idea import IdeaBrief

EvaluationCompleteness = Literal[
    "complete",
    "partial",
    "limited",
    "insufficient",
    "failed",
]
OverallWorkflowStatus = Literal[
    "succeeded",
    "partial",
    "insufficient_evidence",
    "failed",
]
SectionAvailability = Literal[
    "available",
    "partial",
    "insufficient_evidence",
    "unavailable",
    "failed",
    "malformed",
]
ComposerExecutionStatus = Literal["succeeded", "partial", "failed"]
ConsistencyClassification = Literal[
    "direct_contradiction",
    "strategic_misalignment",
    "evidence_gap",
    "unverified_assumption",
    "potential_conflict",
    "dependency_risk",
]
ConsistencySeverity = Literal["high", "medium", "low", "informational"]
ConsistencyResolutionStatus = Literal[
    "unresolved",
    "requires_founder_validation",
    "informational_tension",
]
QualitativeConfidenceLevel = Literal[
    "moderate_with_caveats",
    "low_with_gaps",
    "insufficient",
    "unavailable",
]


# ---------------------------------------------------------------------------
# 1. Evaluation Metadata
# ---------------------------------------------------------------------------


class EvaluationMetadata(BaseModel):
    """Top-level metadata describing the composed startup evaluation run."""

    model_config = ConfigDict(str_strip_whitespace=True)

    evaluation_id: str = Field(..., min_length=1, max_length=160)
    run_id: str = Field(..., min_length=1, max_length=128)
    idea: str = Field(..., min_length=1, max_length=4000)
    target_geography: str | None = Field(default=None, max_length=120)
    target_customer: str | None = Field(default=None, max_length=300)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    overall_workflow_status: OverallWorkflowStatus
    phase1_status: OrchestrationStatus | None = None
    phase2_status: StrategicStatus = StrategicStatus.NOT_STARTED
    completeness: EvaluationCompleteness
    composer_status: ComposerExecutionStatus = "succeeded"
    composer_version: str = Field(default="1.0.0", min_length=1, max_length=32)


# ---------------------------------------------------------------------------
# 2. Executive Summary
# ---------------------------------------------------------------------------


class ExecutiveSummary(BaseModel):
    """Concise, non-predictive overview separating supported findings from interpretation."""

    model_config = ConfigDict(str_strip_whitespace=True)

    startup_proposal: str = Field(..., min_length=1, max_length=2000)
    market_opportunity: str = Field(..., min_length=1, max_length=2000)
    main_customer_problem: str = Field(..., min_length=1, max_length=2000)
    competitive_context: str = Field(..., min_length=1, max_length=2000)
    strategic_direction: str = Field(..., min_length=1, max_length=2000)
    key_uncertainties: list[str] = Field(default_factory=list)
    supported_findings: list[str] = Field(default_factory=list)
    strategic_interpretations: list[str] = Field(default_factory=list)
    epistemic_note: str = Field(
        default=(
            "This summary separates evidence-attributed research findings from strategic "
            "interpretations and recommendations. It does not predict startup success."
        ),
        min_length=1,
        max_length=1000,
    )


# ---------------------------------------------------------------------------
# 3. Idea & Research Assessment (Agent 1)
# ---------------------------------------------------------------------------


class IdeaResearchAssessment(BaseModel):
    """Lossless preservation of Agent 1 Idea Research findings and coverage."""

    model_config = ConfigDict(str_strip_whitespace=True)

    availability: SectionAvailability = "unavailable"
    execution_status: AgentStatus = AgentStatus.WAITING
    interpreted_idea: IdeaBrief | None = None
    research_findings: list[str] = Field(default_factory=list)
    canonical_source_ids: list[str] = Field(default_factory=list)
    uncovered_categories: list[str] = Field(default_factory=list)
    coverage_and_limitations: list[str] = Field(default_factory=list)
    raw_output: Agent1RunResponse | None = None


# ---------------------------------------------------------------------------
# 4. Market Assessment (Agent 2)
# ---------------------------------------------------------------------------


class MarketAssessment(BaseModel):
    """Lossless preservation of Agent 2 Market Analysis without recalculating TAM/SAM/SOM."""

    model_config = ConfigDict(str_strip_whitespace=True)

    availability: SectionAvailability = "unavailable"
    execution_status: AgentStatus = AgentStatus.WAITING
    market_definition: MarketOverview | None = None
    market_size_currency: str | None = None
    tam: MarketSizeEstimate | None = None
    sam: MarketSizeEstimate | None = None
    som: MarketSizeEstimate | None = None
    market_size_discrepancies: list[str] = Field(default_factory=list)
    growth_findings: MarketGrowth | None = None
    customer_segments: list[CustomerSegment] = Field(default_factory=list)
    pain_points: list[CustomerPainPoint] = Field(default_factory=list)
    demand_signals: list[DemandSignal] = Field(default_factory=list)
    market_opportunities: list[IndustryOpportunity] = Field(default_factory=list)
    geographic_opportunities: list[GeographicOpportunity] = Field(default_factory=list)
    assumptions_and_limitations: list[str] = Field(default_factory=list)
    agent_confidence: ConfidenceLevel | None = None
    canonical_source_ids: list[str] = Field(default_factory=list)
    raw_output: MarketAnalysisResponse | None = None


# ---------------------------------------------------------------------------
# 5. Competitive Assessment (Agent 3)
# ---------------------------------------------------------------------------


class CompetitiveAssessment(BaseModel):
    """Lossless preservation of Agent 3 Competitor Analysis without upgrading inferences."""

    model_config = ConfigDict(str_strip_whitespace=True)

    availability: SectionAvailability = "unavailable"
    execution_status: AgentStatus = AgentStatus.WAITING
    search_status: CompetitorSearchStatus | None = None
    evidence_status: str | None = None
    competitors: list[CompetitorProfile] = Field(default_factory=list)
    classification_notes: list[str] = Field(default_factory=list)
    evidence_backed_offerings: dict[str, list[str]] = Field(default_factory=dict)
    competitive_positioning_summary: str | None = None
    market_gaps: list[str] = Field(default_factory=list)
    market_gap_claims: list[EvidenceClaim] = Field(default_factory=list)
    unavailable_information: list[str] = Field(default_factory=list)
    search_and_evidence_limitations: list[str] = Field(default_factory=list)
    unsupported_claims_count: int = Field(default=0, ge=0)
    canonical_source_ids: list[str] = Field(default_factory=list)
    raw_output: CompetitorReport | None = None


# ---------------------------------------------------------------------------
# 6. SWOT & Risk Assessment (Agent 4)
# ---------------------------------------------------------------------------


class SWOTRiskAssessmentSection(BaseModel):
    """Lossless preservation of Agent 4 SWOT & Risk Analysis."""

    model_config = ConfigDict(str_strip_whitespace=True)

    availability: SectionAvailability = "unavailable"
    execution_status: AgentStatus = AgentStatus.WAITING
    analysis_status: str | None = None
    summary: str | None = None
    strengths: list[SWOTFinding] = Field(default_factory=list)
    weaknesses: list[SWOTFinding] = Field(default_factory=list)
    opportunities: list[SWOTFinding] = Field(default_factory=list)
    threats: list[SWOTFinding] = Field(default_factory=list)
    technical_risks: list[SWOTRiskAssessment] = Field(default_factory=list)
    market_risks: list[SWOTRiskAssessment] = Field(default_factory=list)
    financial_risks: list[SWOTRiskAssessment] = Field(default_factory=list)
    operational_risks: list[SWOTRiskAssessment] = Field(default_factory=list)
    regulatory_risks: list[SWOTRiskAssessment] = Field(default_factory=list)
    prioritized_risks: list[PrioritizedRiskEntry] = Field(default_factory=list)
    key_strategic_observations: list[SWOTFinding] = Field(default_factory=list)
    evidence_references: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    agent_confidence: EvidenceConfidence | None = None
    raw_output: SWOTRiskAnalysisResponse | None = None


# ---------------------------------------------------------------------------
# 7. MVP Recommendation (Agent 5)
# ---------------------------------------------------------------------------


class MVPRecommendationSection(BaseModel):
    """Lossless preservation of Agent 5 MVP Recommendation including `could_have` priorities."""

    model_config = ConfigDict(str_strip_whitespace=True)

    availability: SectionAvailability = "unavailable"
    execution_status: AgentStatus = AgentStatus.WAITING
    analysis_status: str | None = None
    summary: str | None = None
    problem_solution: ProblemSolutionDefinition | None = None
    early_adopter_profile: EarlyAdopterProfile | None = None
    mvp_scope: MVPScopePlan | None = None
    prioritized_features: list[MVPFeatureSpec] = Field(default_factory=list)
    prioritized_roadmap: list[PrioritizedFeatureEntry] = Field(default_factory=list)
    deferred_features: list[MVPFeatureSpec] = Field(default_factory=list)
    dependencies: list[MVPDependencyItem] = Field(default_factory=list)
    experiments: list[MVPValidationExperiment] = Field(default_factory=list)
    success_metrics: list[MVPSuccessMetric] = Field(default_factory=list)
    assumptions: list[StrategicAssumption] = Field(default_factory=list)
    evidence_references: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    agent_confidence: EvidenceConfidence | None = None
    raw_output: MVPRecommendationResponse | None = None


# ---------------------------------------------------------------------------
# 8. Go-to-Market Strategy (Agent 6)
# ---------------------------------------------------------------------------


class GTMStrategySection(BaseModel):
    """Lossless preservation of Agent 6 GTM Strategy separating pricing hypotheses from data."""

    model_config = ConfigDict(str_strip_whitespace=True)

    availability: SectionAvailability = "unavailable"
    execution_status: AgentStatus = AgentStatus.WAITING
    analysis_status: str | None = None
    summary: str | None = None
    market_entry_strategy: MarketEntryStrategy | None = None
    positioning_messaging: PositioningMessagingPlan | None = None
    acquisition_channels: list[GTMAcquisitionChannel] = Field(default_factory=list)
    pricing_hypotheses: list[GTMPricingStrategyItem] = Field(default_factory=list)
    verified_pricing_benchmarks: list[str] = Field(default_factory=list)
    unverified_pricing_hypotheses: list[str] = Field(default_factory=list)
    launch_phases: list[GTMLaunchPhase] = Field(default_factory=list)
    experiments: list[GTMValidationExperiment] = Field(default_factory=list)
    success_metrics: list[GTMSuccessMetric] = Field(default_factory=list)
    risks_and_dependencies: list[GTMRiskOrDependency] = Field(default_factory=list)
    assumptions: list[StrategicAssumption] = Field(default_factory=list)
    evidence_references: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    agent_confidence: EvidenceConfidence | None = None
    raw_output: GTMStrategyResponse | None = None


# ---------------------------------------------------------------------------
# 9. Cross-Agent Consistency & Contradiction Detection
# ---------------------------------------------------------------------------


class ConsistencyIssue(BaseModel):
    """Conservative, deterministic cross-agent tension, misalignment, or dependency finding."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    issue_id: str = Field(..., min_length=1, max_length=96)
    category: str = Field(..., min_length=1, max_length=96)
    severity: ConsistencySeverity
    description: str = Field(..., min_length=1, max_length=2000)
    agents_involved: tuple[str, ...] = Field(..., min_length=2)
    finding_references: tuple[str, ...] = ()
    evidence_references: tuple[str, ...] = ()
    classification: ConsistencyClassification
    resolution_status: ConsistencyResolutionStatus = "unresolved"
    uncertainty_explanation: str = Field(..., min_length=1, max_length=1500)


class UndeterminedComparison(BaseModel):
    """Explicit record when a cross-agent comparison could not be reliably evaluated."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    category: str = Field(..., min_length=1, max_length=96)
    agents_involved: tuple[str, ...] = Field(..., min_length=2)
    reason: str = Field(..., min_length=1, max_length=1000)


class CrossAgentConsistencyAssessment(BaseModel):
    """Deterministic comparison summary across the six agents."""

    model_config = ConfigDict(str_strip_whitespace=True)

    issues: list[ConsistencyIssue] = Field(default_factory=list)
    comparisons_performed: list[str] = Field(default_factory=list)
    undetermined_comparisons: list[UndeterminedComparison] = Field(default_factory=list)
    counts_by_classification: dict[str, int] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# 10. Evidence Provenance & Confidence Assessment
# ---------------------------------------------------------------------------


class ProvenanceReferenceAnomaly(BaseModel):
    """Records an unresolvable or invalid evidence reference found during audit."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    agent: str = Field(..., min_length=1, max_length=64)
    reference_type: Literal["canonical_source_id", "claim_id", "original_source_id"]
    reference_id: str = Field(..., min_length=1, max_length=160)
    path: str = Field(..., min_length=1, max_length=256)
    reason: str = Field(..., min_length=1, max_length=1000)


class RejectedStrategicFindingSummary(BaseModel):
    """Surfaces findings rejected during Phase 2 grounding validation."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    agent: str = Field(..., min_length=1, max_length=64)
    item_id: str | None = None
    section: str = Field(..., min_length=1, max_length=96)
    title_or_statement: str = Field(..., min_length=1, max_length=300)
    reason_codes: tuple[str, ...] = ()


class AgentConfidenceEntry(BaseModel):
    """Preserves one agent's native confidence representation without cross-agent averaging."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    agent: str = Field(..., min_length=1, max_length=64)
    native_metric_name: str = Field(..., min_length=1, max_length=96)
    native_value: str | None = None
    scale_description: str = Field(..., min_length=1, max_length=300)
    availability: SectionAvailability


class QualitativeConfidenceAssessment(BaseModel):
    """Transparent qualitative confidence summary with no manufactured numeric score."""

    model_config = ConfigDict(str_strip_whitespace=True)

    level: QualitativeConfidenceLevel
    rationale: str = Field(..., min_length=1, max_length=1500)
    aggregation_note: str = Field(
        default=(
            "Individual agent confidence metrics use heterogeneous definitions and are "
            "preserved verbatim without numerical averaging."
        ),
        min_length=1,
        max_length=500,
    )
    key_limitations: list[str] = Field(default_factory=list)


class EvidenceConfidenceAssessment(BaseModel):
    """Authoritative canonical provenance, epistemic distribution, and honest confidence."""

    model_config = ConfigDict(str_strip_whitespace=True)

    canonical_sources: list[CanonicalSourceRecord] = Field(default_factory=list)
    original_source_id_mappings: dict[str, str] = Field(default_factory=dict)
    canonical_claims: list[CanonicalClaim] = Field(default_factory=list)
    numeric_facts: list[AggregatedNumericFact] = Field(default_factory=list)
    epistemic_distribution: dict[str, int] = Field(default_factory=dict)
    agent_source_attribution: dict[str, list[str]] = Field(default_factory=dict)
    unresolved_evidence_conflicts: list[ConflictingEvidenceRecord] = Field(default_factory=list)
    unknown_or_invalid_references: list[ProvenanceReferenceAnomaly] = Field(default_factory=list)
    rejected_strategic_findings: list[RejectedStrategicFindingSummary] = Field(default_factory=list)
    per_agent_confidence: list[AgentConfidenceEntry] = Field(default_factory=list)
    qualitative_confidence: QualitativeConfidenceAssessment
    evidence_coverage_limitations: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 11. Execution & Limitation Report
# ---------------------------------------------------------------------------


class ComposerError(BaseModel):
    """Error produced by the final composition layer, strictly distinct from agent errors."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    code: str = Field(..., min_length=1, max_length=96)
    message: str = Field(..., min_length=1, max_length=500)
    section: str | None = Field(default=None, max_length=96)


class AgentExecutionRecord(BaseModel):
    """Execution outcome, errors, attempts, and timing for one of the six agents."""

    model_config = ConfigDict(str_strip_whitespace=True)

    agent: str = Field(..., min_length=1, max_length=64)
    phase: Literal["phase1_research", "phase2_strategic"]
    status: AgentStatus
    availability: SectionAvailability
    attempts: int = Field(default=0, ge=0)
    retries: int = Field(default=0, ge=0)
    timing_ms: int | None = Field(default=None, ge=0)
    errors: list[AgentError] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class ExecutionLimitationReport(BaseModel):
    """Complete execution observability and limitation report across all six agents."""

    model_config = ConfigDict(str_strip_whitespace=True)

    agent_records: list[AgentExecutionRecord] = Field(default_factory=list)
    timed_out_or_budget_exhausted_nodes: list[str] = Field(default_factory=list)
    skipped_agents: list[str] = Field(default_factory=list)
    insufficient_evidence_agents: list[str] = Field(default_factory=list)
    partial_agents: list[str] = Field(default_factory=list)
    failed_agents: list[str] = Field(default_factory=list)
    malformed_or_missing_outputs: list[str] = Field(default_factory=list)
    provider_and_execution_limitations: list[str] = Field(default_factory=list)
    composer_errors: list[ComposerError] = Field(default_factory=list)
    node_timings_ms: dict[str, int] = Field(default_factory=dict)
    node_attempts: dict[str, int] = Field(default_factory=dict)
    node_retries: dict[str, dict[str, object]] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Top-Level Final Evaluation Response
# ---------------------------------------------------------------------------


class FinalEvaluationResponse(BaseModel):
    """Complete, structured, evidence-grounded startup evaluation across all six agents."""

    model_config = ConfigDict(str_strip_whitespace=True)

    metadata: EvaluationMetadata
    executive_summary: ExecutiveSummary
    idea_research: IdeaResearchAssessment
    market_assessment: MarketAssessment
    competitive_assessment: CompetitiveAssessment
    swot_risk_assessment: SWOTRiskAssessmentSection
    mvp_recommendation: MVPRecommendationSection
    gtm_strategy: GTMStrategySection
    cross_agent_consistency: CrossAgentConsistencyAssessment
    evidence_and_confidence: EvidenceConfidenceAssessment
    execution_and_limitations: ExecutionLimitationReport


__all__ = [
    "AgentConfidenceEntry",
    "AgentExecutionRecord",
    "CompetitiveAssessment",
    "ComposerError",
    "ComposerExecutionStatus",
    "ConsistencyClassification",
    "ConsistencyIssue",
    "ConsistencyResolutionStatus",
    "ConsistencySeverity",
    "CrossAgentConsistencyAssessment",
    "EvaluationCompleteness",
    "EvaluationMetadata",
    "EvidenceConfidenceAssessment",
    "ExecutionLimitationReport",
    "ExecutiveSummary",
    "FinalEvaluationResponse",
    "GTMStrategySection",
    "IdeaResearchAssessment",
    "MVPRecommendationSection",
    "MarketAssessment",
    "OverallWorkflowStatus",
    "ProvenanceReferenceAnomaly",
    "QualitativeConfidenceAssessment",
    "QualitativeConfidenceLevel",
    "RejectedStrategicFindingSummary",
    "SWOTRiskAssessmentSection",
    "SectionAvailability",
    "UndeterminedComparison",
]
