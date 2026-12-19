"""Typed Phase 2 shared input, evidence-grounding, and strategic output contracts.

This module establishes the Pydantic v2 contract foundation for the three
parallel Phase 2 strategic agents:

1. SWOT & Risk Analysis (`SWOTRiskOutput`)
2. MVP Recommendation (`MVPRecommendationOutput`)
3. Go-to-Market Strategy (`GTMStrategyOutput`)

All three agents consume the same immutable `Phase2ResearchInput`, which reuses
Phase 1's `StartupSubmission`, `SharedInputContext`, and
`AggregatedResearchBundle` by reference without duplicating large evidence
payloads.

Core epistemic principle:
    Every strategic statement explicitly declares its epistemic type
    (`evidence_backed`, `analytical_inference`, `strategic_recommendation`,
    `assumption_or_hypothesis`, or `insufficient_evidence`). Schemas allow
    unavailable, uncertain, and partially supported outputs rather than forcing
    fabricated conclusions.

None of these contracts alter Phase 1 agents, the Phase 1 parallel graph, or
existing public API schemas.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.agents.orchestrator.schemas import AgentStatus, StartupSubmission
from app.graph.contracts import (
    AgentExecutionSummary,
    AggregatedResearchBundle,
    DomainCoverage,
    EvidenceSufficiencyLevel,
    ResearchAgentId,
    ResearchDomain,
    SharedInputContext,
)

StrategicEpistemicType = Literal[
    "evidence_backed",
    "analytical_inference",
    "strategic_recommendation",
    "assumption_or_hypothesis",
    "insufficient_evidence",
]

EvidenceConfidence = Literal["high", "medium", "low", "insufficient"]

StrategicAnalysisStatus = Literal[
    "completed",
    "partial",
    "insufficient_evidence",
    "unavailable",
]

Phase2ReadinessLevel = Literal[
    "full_coverage",
    "partial_coverage",
    "limited_evidence",
    "no_usable_evidence",
]

RiskCategory = Literal[
    "technical",
    "market",
    "financial",
    "operational",
    "regulatory",
]

RiskLevel = Literal["low", "medium", "high", "critical", "unknown"]
RiskLikelihood = Literal["low", "medium", "high", "unknown"]

FeaturePriority = Literal["must_have", "should_have", "optional", "deferred"]

StrategicAgentType = Literal["swot_risk", "mvp_recommendation", "gtm_strategy"]

_INTERNAL_WHITESPACE_RE = re.compile(r"\s")


def _clean_opt_str(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _clean_string_list(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for raw in values:
        cleaned = raw.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def _validate_id_list(values: list[str], *, field_name: str) -> list[str]:
    cleaned_list: list[str] = []
    seen: set[str] = set()
    for raw in values:
        if not isinstance(raw, str):
            raise ValueError(f"{field_name} entries must be strings.")
        cleaned = raw.strip()
        if not cleaned:
            raise ValueError(f"{field_name} cannot contain blank identifiers.")
        if _INTERNAL_WHITESPACE_RE.search(cleaned):
            raise ValueError(
                f"{field_name} identifier {cleaned!r} cannot contain whitespace."
            )
        if len(cleaned) > 160:
            raise ValueError(f"{field_name} identifier exceeds maximum length of 160.")
        if cleaned not in seen:
            seen.add(cleaned)
            cleaned_list.append(cleaned)
    return cleaned_list


def _validate_epistemic_invariants(
    *,
    epistemic_type: StrategicEpistemicType,
    evidence_refs: StrategicEvidenceRef,
    reasoning_basis: str | None,
    supporting_assumptions: list[str],
    missing_information_needed: str | None,
    uncertainty_note: str | None,
    confidence: EvidenceConfidence,
    context_label: str,
) -> None:
    """Enforce deterministic schema-level epistemic grounding invariants."""
    has_evidence = evidence_refs.has_any_reference
    has_assumptions = bool(supporting_assumptions)

    if epistemic_type == "evidence_backed":
        if not has_evidence:
            raise ValueError(
                f"{context_label} with epistemic_type='evidence_backed' requires at least one "
                "canonical_source_id or claim_id in evidence_refs."
            )
        if confidence == "insufficient":
            raise ValueError(
                f"{context_label} with epistemic_type='evidence_backed' cannot have "
                "confidence='insufficient'."
            )
    elif epistemic_type == "analytical_inference":
        if not has_evidence:
            raise ValueError(
                f"{context_label} with epistemic_type='analytical_inference' requires at least "
                "one canonical_source_id or claim_id in evidence_refs."
            )
        if not _clean_opt_str(reasoning_basis):
            raise ValueError(
                f"{context_label} with epistemic_type='analytical_inference' requires a "
                "non-empty reasoning_basis."
            )
        if confidence == "insufficient":
            raise ValueError(
                f"{context_label} with epistemic_type='analytical_inference' cannot have "
                "confidence='insufficient'."
            )
    elif epistemic_type == "strategic_recommendation":
        if not has_evidence and not has_assumptions:
            raise ValueError(
                f"{context_label} with epistemic_type='strategic_recommendation' requires "
                "supporting evidence_refs or explicit supporting_assumptions."
            )
        if not has_evidence:
            if confidence == "high":
                raise ValueError(
                    f"{context_label} backed only by assumptions cannot claim confidence='high'."
                )
            if not _clean_opt_str(uncertainty_note):
                raise ValueError(
                    f"{context_label} backed only by assumptions requires a non-empty "
                    "uncertainty_note communicating limited evidence support."
                )
    elif epistemic_type == "assumption_or_hypothesis":
        if confidence == "high":
            raise ValueError(
                f"{context_label} with epistemic_type='assumption_or_hypothesis' cannot claim "
                "confidence='high' before validation."
            )
    elif epistemic_type == "insufficient_evidence":
        if not _clean_opt_str(missing_information_needed):
            raise ValueError(
                f"{context_label} with epistemic_type='insufficient_evidence' requires a "
                "non-empty missing_information_needed explanation."
            )
        if confidence != "insufficient":
            raise ValueError(
                f"{context_label} with epistemic_type='insufficient_evidence' must have "
                "confidence='insufficient'."
            )


# ---------------------------------------------------------------------------
# Evidence Grounding Primitives
# ---------------------------------------------------------------------------


class StrategicEvidenceRef(BaseModel):
    """Lightweight provenance pointer referencing Phase 1 `AggregatedResearchBundle` IDs.

    References canonical sources and canonical claims by ID instead of copying
    full source records or excerpts into strategic outputs.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    canonical_source_ids: list[str] = Field(default_factory=list)
    claim_ids: list[str] = Field(default_factory=list)
    original_source_ids: list[str] = Field(default_factory=list)

    @field_validator("canonical_source_ids")
    @classmethod
    def _validate_csrc_ids(cls, values: list[str]) -> list[str]:
        return _validate_id_list(values, field_name="canonical_source_ids")

    @field_validator("claim_ids")
    @classmethod
    def _validate_claim_ids(cls, values: list[str]) -> list[str]:
        return _validate_id_list(values, field_name="claim_ids")

    @field_validator("original_source_ids")
    @classmethod
    def _validate_orig_ids(cls, values: list[str]) -> list[str]:
        return _validate_id_list(values, field_name="original_source_ids")

    @property
    def has_any_reference(self) -> bool:
        """True when at least one canonical source ID or claim ID is referenced."""
        return bool(self.canonical_source_ids or self.claim_ids)

    @property
    def is_empty(self) -> bool:
        """True when no source, claim, or origin IDs are referenced."""
        return not (
            self.canonical_source_ids or self.claim_ids or self.original_source_ids
        )


class StrategicFinding(BaseModel):
    """A single epistemically grounded strategic statement.

    Supports all five epistemic classifications:
    - `evidence_backed`: directly supported by Phase 1 source/claim IDs.
    - `analytical_inference`: reasoned conclusion with `reasoning_basis` and
      supporting Phase 1 source/claim IDs.
    - `strategic_recommendation`: suggested action separating evidence from
      explicit `supporting_assumptions`, with `uncertainty_note` when unbacked
      by direct evidence.
    - `assumption_or_hypothesis`: explicitly labelled unvalidated proposition,
      optionally paired with `validation_method`.
    - `insufficient_evidence`: explicit gap marker explaining
      `missing_information_needed` rather than fabricating a conclusion.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    statement: str = Field(..., min_length=1, max_length=2000)
    epistemic_type: StrategicEpistemicType
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    validation_method: str | None = Field(default=None, max_length=1000)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"

    @field_validator(
        "reasoning_basis",
        "validation_method",
        "missing_information_needed",
        "uncertainty_note",
    )
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        return _clean_opt_str(value)

    @field_validator("supporting_assumptions")
    @classmethod
    def _clean_assumptions(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @model_validator(mode="after")
    def _validate_grounding(self) -> StrategicFinding:
        _validate_epistemic_invariants(
            epistemic_type=self.epistemic_type,
            evidence_refs=self.evidence_refs,
            reasoning_basis=self.reasoning_basis,
            supporting_assumptions=self.supporting_assumptions,
            missing_information_needed=self.missing_information_needed,
            uncertainty_note=self.uncertainty_note,
            confidence=self.confidence,
            context_label="StrategicFinding",
        )
        return self


class StrategicAssumption(BaseModel):
    """Explicit unvalidated assumption or hypothesis tracked separately from facts."""

    model_config = ConfigDict(str_strip_whitespace=True)

    statement: str = Field(..., min_length=1, max_length=1500)
    epistemic_type: Literal["assumption_or_hypothesis"] = "assumption_or_hypothesis"
    rationale: str | None = Field(default=None, max_length=1000)
    impact_if_wrong: str | None = Field(default=None, max_length=1000)
    validation_method: str | None = Field(default=None, max_length=1000)
    related_evidence_refs: StrategicEvidenceRef = Field(
        default_factory=StrategicEvidenceRef
    )

    @field_validator("rationale", "impact_if_wrong", "validation_method")
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        return _clean_opt_str(value)


# ---------------------------------------------------------------------------
# Phase 2 Shared Input Contract
# ---------------------------------------------------------------------------


class Phase2ResearchReadiness(BaseModel):
    """Deterministic assessment of Phase 1 research availability and quality.

    Explicitly separates execution outcome, output validity, evidence
    availability, evidence quality, and strategic usability. Uses no arbitrary
    minimum source counts: a unique startup idea with sparse valid evidence
    remains usable with explicit limitations.
    """

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    readiness_level: Phase2ReadinessLevel
    can_run_strategic_analysis: bool
    overall_evidence_sufficiency: EvidenceSufficiencyLevel
    usable_for_strategic_analysis: bool
    succeeded_agents: tuple[ResearchAgentId, ...] = ()
    partial_agents: tuple[ResearchAgentId, ...] = ()
    failed_agents: tuple[ResearchAgentId, ...] = ()
    failed_agents_with_partial_evidence: tuple[ResearchAgentId, ...] = ()
    valid_output_agents: tuple[ResearchAgentId, ...] = ()
    usable_evidence_agents: tuple[ResearchAgentId, ...] = ()
    domain_coverage: dict[ResearchDomain, DomainCoverage] = Field(default_factory=dict)
    available_domains: tuple[ResearchDomain, ...] = ()
    missing_domains: tuple[ResearchDomain, ...] = ()
    total_canonical_sources: int = Field(default=0, ge=0)
    total_claims: int = Field(default=0, ge=0)
    total_numeric_facts: int = Field(default=0, ge=0)
    unresolved_conflicts_count: int = Field(default=0, ge=0)
    low_reliability_source_count: int = Field(default=0, ge=0)
    unrated_reliability_source_count: int = Field(default=0, ge=0)
    required_limitations: tuple[str, ...] = ()


class Phase2ResearchInput(BaseModel):
    """Immutable shared input contract consumed by all three Phase 2 strategic agents.

    Reuses Phase 1 `StartupSubmission`, `SharedInputContext`, and
    `AggregatedResearchBundle` by reference without duplicating source records,
    claims, or numeric facts.
    """

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    submission: StartupSubmission
    shared_context: SharedInputContext
    aggregated_research: AggregatedResearchBundle
    readiness: Phase2ResearchReadiness

    @property
    def run_id(self) -> str:
        return self.submission.run_id

    @property
    def original_idea(self) -> str:
        return self.submission.idea

    @property
    def normalized_idea(self) -> str:
        return self.shared_context.normalized_idea

    @property
    def target_geography(self) -> str:
        return self.shared_context.target_geography

    @property
    def target_customer(self) -> str | None:
        return self.shared_context.target_customer

    @property
    def domain_coverage(self) -> dict[ResearchDomain, DomainCoverage]:
        return dict(self.aggregated_research.summary.domain_coverage)

    @property
    def available_domains(self) -> tuple[ResearchDomain, ...]:
        return tuple(self.aggregated_research.summary.available_domains)

    @property
    def missing_domains(self) -> tuple[ResearchDomain, ...]:
        return tuple(self.aggregated_research.summary.missing_domains)

    @property
    def execution_summaries(self) -> tuple[AgentExecutionSummary, ...]:
        return tuple(self.aggregated_research.execution_summaries)

    @property
    def research_statuses(self) -> dict[str, AgentStatus]:
        return dict(self.aggregated_research.research_statuses)

    @property
    def limitations(self) -> tuple[str, ...]:
        return tuple(self.aggregated_research.limitations)

    @property
    def missing_information(self) -> tuple[str, ...]:
        return tuple(self.aggregated_research.missing_information)

    @property
    def research_gaps(self) -> tuple[str, ...]:
        return tuple(self.aggregated_research.research_gaps)

    @property
    def usable_for_strategic_analysis(self) -> bool:
        return self.aggregated_research.summary.usable_for_strategic_analysis

    @property
    def overall_evidence_sufficiency(self) -> EvidenceSufficiencyLevel:
        return self.aggregated_research.evidence_quality_summary.overall_sufficiency

    @property
    def canonical_source_ids(self) -> frozenset[str]:
        return frozenset(
            src.canonical_source_id for src in self.aggregated_research.canonical_sources
        )

    @property
    def claim_ids(self) -> frozenset[str]:
        return frozenset(claim.claim_id for claim in self.aggregated_research.claims)


# ---------------------------------------------------------------------------
# Shared Output Base & Reusable Strategic Building Blocks
# ---------------------------------------------------------------------------


class BaseStrategicOutput(BaseModel):
    """Common status, confidence, provenance, assumption, and limitation envelope."""

    model_config = ConfigDict(str_strip_whitespace=True)

    status: StrategicAnalysisStatus = "completed"
    summary: str | None = Field(default=None, max_length=3000)
    confidence: EvidenceConfidence = "low"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    assumptions: list[StrategicAssumption] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    available_research_domains: list[ResearchDomain] = Field(default_factory=list)
    missing_research_domains: list[ResearchDomain] = Field(default_factory=list)

    @field_validator("summary")
    @classmethod
    def _normalize_summary(cls, value: str | None) -> str | None:
        return _clean_opt_str(value)

    @field_validator("missing_information", "limitations")
    @classmethod
    def _clean_text_lists(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @model_validator(mode="after")
    def _validate_base_envelope(self) -> BaseStrategicOutput:
        avail = set(self.available_research_domains)
        miss = set(self.missing_research_domains)
        if not avail.isdisjoint(miss):
            raise ValueError(
                "available_research_domains and missing_research_domains must be disjoint."
            )
        if self.status in ("insufficient_evidence", "unavailable"):
            if self.confidence != "insufficient":
                raise ValueError(
                    f"Output with status={self.status!r} must have confidence='insufficient'."
                )
            if not self.limitations and not self.missing_information:
                raise ValueError(
                    f"Output with status={self.status!r} must record at least one limitation "
                    "or missing_information entry."
                )
        return self


class ValidationExperiment(BaseModel):
    """Structured experiment to test an assumption, MVP hypothesis, or GTM channel."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(..., min_length=1, max_length=200)
    hypothesis_tested: str = Field(..., min_length=1, max_length=1000)
    method: str = Field(..., min_length=1, max_length=1500)
    target_audience: str | None = Field(default=None, max_length=500)
    success_criteria: str | None = Field(default=None, max_length=1000)
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"

    @field_validator(
        "target_audience",
        "success_criteria",
        "reasoning_basis",
        "missing_information_needed",
        "uncertainty_note",
    )
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        return _clean_opt_str(value)

    @field_validator("supporting_assumptions")
    @classmethod
    def _clean_assumptions(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @model_validator(mode="after")
    def _validate_grounding(self) -> ValidationExperiment:
        _validate_epistemic_invariants(
            epistemic_type=self.epistemic_type,
            evidence_refs=self.evidence_refs,
            reasoning_basis=self.reasoning_basis,
            supporting_assumptions=self.supporting_assumptions,
            missing_information_needed=self.missing_information_needed,
            uncertainty_note=self.uncertainty_note,
            confidence=self.confidence,
            context_label="ValidationExperiment",
        )
        return self


class StrategicMetric(BaseModel):
    """Success metric for MVP validation or Go-to-Market execution."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(..., min_length=1, max_length=200)
    definition: str = Field(..., min_length=1, max_length=1000)
    target_threshold: str | None = Field(default=None, max_length=300)
    measurement_method: str | None = Field(default=None, max_length=500)
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"

    @field_validator(
        "target_threshold",
        "measurement_method",
        "reasoning_basis",
        "missing_information_needed",
        "uncertainty_note",
    )
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        return _clean_opt_str(value)

    @field_validator("supporting_assumptions")
    @classmethod
    def _clean_assumptions(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @model_validator(mode="after")
    def _validate_grounding(self) -> StrategicMetric:
        _validate_epistemic_invariants(
            epistemic_type=self.epistemic_type,
            evidence_refs=self.evidence_refs,
            reasoning_basis=self.reasoning_basis,
            supporting_assumptions=self.supporting_assumptions,
            missing_information_needed=self.missing_information_needed,
            uncertainty_note=self.uncertainty_note,
            confidence=self.confidence,
            context_label="StrategicMetric",
        )
        return self


# ---------------------------------------------------------------------------
# A. SWOT & Risk Analysis Output Contract
# ---------------------------------------------------------------------------


class RiskMitigation(BaseModel):
    """Actionable risk mitigation separated from factual risk observations."""

    model_config = ConfigDict(str_strip_whitespace=True)

    action: str = Field(..., min_length=1, max_length=1500)
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    validation_method: str | None = Field(default=None, max_length=1000)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"

    @field_validator(
        "reasoning_basis",
        "validation_method",
        "missing_information_needed",
        "uncertainty_note",
    )
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        return _clean_opt_str(value)

    @field_validator("supporting_assumptions")
    @classmethod
    def _clean_assumptions(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @model_validator(mode="after")
    def _validate_grounding(self) -> RiskMitigation:
        _validate_epistemic_invariants(
            epistemic_type=self.epistemic_type,
            evidence_refs=self.evidence_refs,
            reasoning_basis=self.reasoning_basis,
            supporting_assumptions=self.supporting_assumptions,
            missing_information_needed=self.missing_information_needed,
            uncertainty_note=self.uncertainty_note,
            confidence=self.confidence,
            context_label="RiskMitigation",
        )
        return self


class StrategicRiskItem(BaseModel):
    """Categorized startup risk with explicit severity, likelihood, impact, and provenance."""

    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(..., min_length=1, max_length=250)
    category: RiskCategory
    description: str = Field(..., min_length=1, max_length=2000)
    epistemic_type: StrategicEpistemicType
    severity: RiskLevel = "unknown"
    likelihood: RiskLikelihood = "unknown"
    potential_impact: str | None = Field(default=None, max_length=1500)
    mitigation_recommendations: list[RiskMitigation] = Field(default_factory=list)
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    validation_method: str | None = Field(default=None, max_length=1000)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"

    @field_validator(
        "potential_impact",
        "reasoning_basis",
        "validation_method",
        "missing_information_needed",
        "uncertainty_note",
    )
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        return _clean_opt_str(value)

    @field_validator("supporting_assumptions")
    @classmethod
    def _clean_assumptions(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @model_validator(mode="after")
    def _validate_grounding(self) -> StrategicRiskItem:
        _validate_epistemic_invariants(
            epistemic_type=self.epistemic_type,
            evidence_refs=self.evidence_refs,
            reasoning_basis=self.reasoning_basis,
            supporting_assumptions=self.supporting_assumptions,
            missing_information_needed=self.missing_information_needed,
            uncertainty_note=self.uncertainty_note,
            confidence=self.confidence,
            context_label="StrategicRiskItem",
        )
        return self


class SWOTRiskOutput(BaseStrategicOutput):
    """Typed Phase 2 output contract for the SWOT & Risk Analysis Agent."""

    strengths: list[StrategicFinding] = Field(default_factory=list)
    weaknesses: list[StrategicFinding] = Field(default_factory=list)
    opportunities: list[StrategicFinding] = Field(default_factory=list)
    threats: list[StrategicFinding] = Field(default_factory=list)

    technical_risks: list[StrategicRiskItem] = Field(default_factory=list)
    market_risks: list[StrategicRiskItem] = Field(default_factory=list)
    financial_risks: list[StrategicRiskItem] = Field(default_factory=list)
    operational_risks: list[StrategicRiskItem] = Field(default_factory=list)
    regulatory_risks: list[StrategicRiskItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_risk_categories(self) -> SWOTRiskOutput:
        category_lists: tuple[tuple[RiskCategory, list[StrategicRiskItem]], ...] = (
            ("technical", self.technical_risks),
            ("market", self.market_risks),
            ("financial", self.financial_risks),
            ("operational", self.operational_risks),
            ("regulatory", self.regulatory_risks),
        )
        for expected_category, items in category_lists:
            for item in items:
                if item.category != expected_category:
                    raise ValueError(
                        f"Risk item {item.title!r} in {expected_category}_risks must have "
                        f"category={expected_category!r}, got {item.category!r}."
                    )
        return self

    @property
    def all_risks(self) -> tuple[StrategicRiskItem, ...]:
        """All categorized risks in deterministic category order."""
        return (
            *self.technical_risks,
            *self.market_risks,
            *self.financial_risks,
            *self.operational_risks,
            *self.regulatory_risks,
        )


# ---------------------------------------------------------------------------
# B. MVP Recommendation Output Contract
# ---------------------------------------------------------------------------


class MVPFeatureItem(BaseModel):
    """Prioritized MVP feature recommendation with explicit epistemic grounding."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(..., min_length=1, max_length=200)
    description: str = Field(..., min_length=1, max_length=1500)
    priority: FeaturePriority
    priority_rank: int | None = Field(default=None, ge=1, le=100)
    rationale: str | None = Field(default=None, max_length=1500)
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"

    @field_validator(
        "rationale",
        "reasoning_basis",
        "missing_information_needed",
        "uncertainty_note",
    )
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        return _clean_opt_str(value)

    @field_validator("supporting_assumptions")
    @classmethod
    def _clean_assumptions(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @model_validator(mode="after")
    def _validate_grounding(self) -> MVPFeatureItem:
        _validate_epistemic_invariants(
            epistemic_type=self.epistemic_type,
            evidence_refs=self.evidence_refs,
            reasoning_basis=self.reasoning_basis,
            supporting_assumptions=self.supporting_assumptions,
            missing_information_needed=self.missing_information_needed,
            uncertainty_note=self.uncertainty_note,
            confidence=self.confidence,
            context_label="MVPFeatureItem",
        )
        return self


class MVPScopeDefinition(BaseModel):
    """Explicit in-scope and out-of-scope boundary for the initial MVP."""

    model_config = ConfigDict(str_strip_whitespace=True)

    in_scope: list[str] = Field(default_factory=list)
    out_of_scope: list[str] = Field(default_factory=list)
    scope_rationale: str | None = Field(default=None, max_length=1500)
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"

    @field_validator("in_scope", "out_of_scope", "supporting_assumptions")
    @classmethod
    def _clean_lists(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @field_validator(
        "scope_rationale",
        "reasoning_basis",
        "missing_information_needed",
        "uncertainty_note",
    )
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        return _clean_opt_str(value)

    @model_validator(mode="after")
    def _validate_grounding(self) -> MVPScopeDefinition:
        _validate_epistemic_invariants(
            epistemic_type=self.epistemic_type,
            evidence_refs=self.evidence_refs,
            reasoning_basis=self.reasoning_basis,
            supporting_assumptions=self.supporting_assumptions,
            missing_information_needed=self.missing_information_needed,
            uncertainty_note=self.uncertainty_note,
            confidence=self.confidence,
            context_label="MVPScopeDefinition",
        )
        return self


class MVPRecommendationOutput(BaseStrategicOutput):
    """Typed Phase 2 output contract for the MVP Recommendation Agent."""

    problem_addressed: StrategicFinding | None = None
    proposed_initial_solution: StrategicFinding | None = None
    target_early_adopters: list[StrategicFinding] = Field(default_factory=list)
    core_features: list[MVPFeatureItem] = Field(default_factory=list)
    mvp_scope: MVPScopeDefinition | None = None
    validation_experiments: list[ValidationExperiment] = Field(default_factory=list)
    success_metrics: list[StrategicMetric] = Field(default_factory=list)
    dependencies: list[StrategicFinding] = Field(default_factory=list)

    @property
    def must_have_features(self) -> tuple[MVPFeatureItem, ...]:
        return tuple(f for f in self.core_features if f.priority == "must_have")

    @property
    def optional_features(self) -> tuple[MVPFeatureItem, ...]:
        return tuple(
            f for f in self.core_features if f.priority in ("should_have", "optional", "deferred")
        )


# ---------------------------------------------------------------------------
# C. Go-to-Market Strategy Output Contract
# ---------------------------------------------------------------------------


class AcquisitionChannelPlan(BaseModel):
    """Candidate customer acquisition channel with explicit grounding."""

    model_config = ConfigDict(str_strip_whitespace=True)

    channel: str = Field(..., min_length=1, max_length=200)
    rationale: str = Field(..., min_length=1, max_length=1500)
    expected_fit: str | None = Field(default=None, max_length=1000)
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    validation_method: str | None = Field(default=None, max_length=1000)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"

    @field_validator(
        "expected_fit",
        "reasoning_basis",
        "validation_method",
        "missing_information_needed",
        "uncertainty_note",
    )
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        return _clean_opt_str(value)

    @field_validator("supporting_assumptions")
    @classmethod
    def _clean_assumptions(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @model_validator(mode="after")
    def _validate_grounding(self) -> AcquisitionChannelPlan:
        _validate_epistemic_invariants(
            epistemic_type=self.epistemic_type,
            evidence_refs=self.evidence_refs,
            reasoning_basis=self.reasoning_basis,
            supporting_assumptions=self.supporting_assumptions,
            missing_information_needed=self.missing_information_needed,
            uncertainty_note=self.uncertainty_note,
            confidence=self.confidence,
            context_label="AcquisitionChannelPlan",
        )
        return self


class PricingHypothesis(BaseModel):
    """Initial pricing hypothesis kept explicitly separate from validated market pricing."""

    model_config = ConfigDict(str_strip_whitespace=True)

    pricing_model: str = Field(..., min_length=1, max_length=200)
    price_point_hypothesis: str | None = Field(default=None, max_length=300)
    rationale: str = Field(..., min_length=1, max_length=1500)
    epistemic_type: StrategicEpistemicType = "assumption_or_hypothesis"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    validation_method: str | None = Field(default=None, max_length=1000)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"

    @field_validator(
        "price_point_hypothesis",
        "reasoning_basis",
        "validation_method",
        "missing_information_needed",
        "uncertainty_note",
    )
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        return _clean_opt_str(value)

    @field_validator("supporting_assumptions")
    @classmethod
    def _clean_assumptions(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @model_validator(mode="after")
    def _validate_grounding(self) -> PricingHypothesis:
        _validate_epistemic_invariants(
            epistemic_type=self.epistemic_type,
            evidence_refs=self.evidence_refs,
            reasoning_basis=self.reasoning_basis,
            supporting_assumptions=self.supporting_assumptions,
            missing_information_needed=self.missing_information_needed,
            uncertainty_note=self.uncertainty_note,
            confidence=self.confidence,
            context_label="PricingHypothesis",
        )
        return self


class LaunchPhaseStep(BaseModel):
    """Phased launch milestone grounded in evidence or explicit assumptions."""

    model_config = ConfigDict(str_strip_whitespace=True)

    phase: str = Field(..., min_length=1, max_length=150)
    objective: str = Field(..., min_length=1, max_length=1000)
    actions: list[str] = Field(default_factory=list)
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"

    @field_validator("actions", "supporting_assumptions")
    @classmethod
    def _clean_lists(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @field_validator(
        "reasoning_basis",
        "missing_information_needed",
        "uncertainty_note",
    )
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        return _clean_opt_str(value)

    @model_validator(mode="after")
    def _validate_grounding(self) -> LaunchPhaseStep:
        _validate_epistemic_invariants(
            epistemic_type=self.epistemic_type,
            evidence_refs=self.evidence_refs,
            reasoning_basis=self.reasoning_basis,
            supporting_assumptions=self.supporting_assumptions,
            missing_information_needed=self.missing_information_needed,
            uncertainty_note=self.uncertainty_note,
            confidence=self.confidence,
            context_label="LaunchPhaseStep",
        )
        return self


class GTMStrategyOutput(BaseStrategicOutput):
    """Typed Phase 2 output contract for the Go-to-Market Strategy Agent."""

    target_customer_profile: list[StrategicFinding] = Field(default_factory=list)
    early_adopter_characteristics: list[StrategicFinding] = Field(default_factory=list)
    positioning: StrategicFinding | None = None
    differentiation: list[StrategicFinding] = Field(default_factory=list)
    acquisition_channels: list[AcquisitionChannelPlan] = Field(default_factory=list)
    pricing_hypotheses: list[PricingHypothesis] = Field(default_factory=list)
    launch_strategy: list[LaunchPhaseStep] = Field(default_factory=list)
    customer_validation_strategy: list[ValidationExperiment] = Field(
        default_factory=list
    )
    retention_considerations: list[StrategicFinding] = Field(default_factory=list)
    success_metrics: list[StrategicMetric] = Field(default_factory=list)


StrategicOutputUnion = SWOTRiskOutput | MVPRecommendationOutput | GTMStrategyOutput

__all__ = [
    "AcquisitionChannelPlan",
    "BaseStrategicOutput",
    "EvidenceConfidence",
    "FeaturePriority",
    "GTMStrategyOutput",
    "LaunchPhaseStep",
    "MVPFeatureItem",
    "MVPRecommendationOutput",
    "MVPScopeDefinition",
    "Phase2ReadinessLevel",
    "Phase2ResearchInput",
    "Phase2ResearchReadiness",
    "PricingHypothesis",
    "RiskCategory",
    "RiskLevel",
    "RiskLikelihood",
    "RiskMitigation",
    "SWOTRiskOutput",
    "StrategicAgentType",
    "StrategicAnalysisStatus",
    "StrategicAssumption",
    "StrategicEpistemicType",
    "StrategicEvidenceRef",
    "StrategicFinding",
    "StrategicMetric",
    "StrategicOutputUnion",
    "StrategicRiskItem",
    "ValidationExperiment",
]
