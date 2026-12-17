"""Internal Phase 2 SWOT & Risk Pydantic models extending `app.graph.phase2_contracts`.

Re-exported publicly through `app.agents.swot_risk.schemas` and
`app.agents.swot_risk` via lazy module attributes so legacy imports of
`app.agents.swot_risk.schemas.RiskItem` from `app.graph.contracts` never create
a circular import regardless of import order.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.graph.contracts import ResearchDomain
from app.graph.grounding import GroundingValidationIssue
from app.graph.phase2_contracts import (
    EvidenceConfidence,
    RiskCategory,
    RiskLevel,
    RiskLikelihood,
    RiskMitigation,
    StrategicAnalysisStatus,
    StrategicAssumption,
    StrategicEpistemicType,
    StrategicEvidenceRef,
    StrategicFinding,
    StrategicRiskItem,
    SWOTRiskOutput,
)

# Controlled enum for impact — assessed separately from severity and likelihood.
RiskImpact = Literal["low", "medium", "high", "critical", "unknown"]

RiskPriorityTier = Literal["critical", "high", "medium", "low", "unassessed"]

SWOTExecutionStatus = Literal[
    "succeeded",
    "partial",
    "insufficient_evidence",
    "failed",
]

SWOTExecutionMode = Literal["demo", "live"]

PRIORITIZATION_METHODOLOGY = (
    "Deterministic tiered ordering using controlled severity, impact, and likelihood "
    "enums (no arbitrary numeric risk scores): priority_tier "
    "(critical > high > medium > low > unassessed), then severity "
    "(critical > high > medium > low > unknown), impact "
    "(critical > high > medium > low > unknown), likelihood "
    "(high > medium > low > unknown), epistemic grounding strength "
    "(evidence_backed > analytical_inference > strategic_recommendation > "
    "assumption_or_hypothesis > insufficient_evidence), category order "
    "(market, technical, financial, operational, regulatory), and risk_id."
)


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


def _validate_identifier(value: str, *, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be a non-empty identifier.")
    if any(ch.isspace() for ch in cleaned):
        raise ValueError(f"{field_name} cannot contain whitespace: {cleaned!r}.")
    if len(cleaned) > 96:
        raise ValueError(f"{field_name} exceeds maximum length of 96 characters.")
    return cleaned


class SWOTFinding(StrategicFinding):
    """Structured SWOT finding extending Phase 2 `StrategicFinding`.

    `statement` holds the detailed explanation; `title` provides a concise label,
    `finding_id` uniquely identifies the finding across the report, and
    `limitations` records finding-specific caveats.
    """

    finding_id: str = Field(..., min_length=1, max_length=96)
    title: str = Field(..., min_length=1, max_length=250)
    limitations: list[str] = Field(default_factory=list)

    @field_validator("finding_id")
    @classmethod
    def _validate_finding_id(cls, value: str) -> str:
        return _validate_identifier(value, field_name="finding_id")

    @field_validator("limitations")
    @classmethod
    def _clean_limitations(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @property
    def explanation(self) -> str:
        """Readable alias for the detailed finding explanation (`statement`)."""
        return self.statement


class SWOTRiskAssessment(StrategicRiskItem):
    """Categorized startup risk extending Phase 2 `StrategicRiskItem`.

    Assesses `severity`, `likelihood`, and `impact` separately using controlled
    enums without arbitrary numerical risk scores.
    """

    risk_id: str = Field(..., min_length=1, max_length=96)
    impact: RiskImpact = "unknown"
    residual_risk: RiskLevel = "unknown"
    residual_uncertainty: str | None = Field(default=None, max_length=1000)
    limitations: list[str] = Field(default_factory=list)

    @field_validator("risk_id")
    @classmethod
    def _validate_risk_id(cls, value: str) -> str:
        return _validate_identifier(value, field_name="risk_id")

    @field_validator("residual_uncertainty")
    @classmethod
    def _normalize_residual_uncertainty(cls, value: str | None) -> str | None:
        return _clean_opt_str(value)

    @field_validator("limitations")
    @classmethod
    def _clean_limitations(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)


class PrioritizedRiskEntry(BaseModel):
    """Deterministic risk prioritization record derived strictly in Python."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    rank: int = Field(..., ge=1)
    risk_id: str = Field(..., min_length=1, max_length=96)
    title: str = Field(..., min_length=1, max_length=250)
    category: RiskCategory
    severity: RiskLevel
    likelihood: RiskLikelihood
    impact: RiskImpact
    priority_tier: RiskPriorityTier
    prioritization_basis: str = Field(..., min_length=1, max_length=500)


class RejectedFindingRecord(BaseModel):
    """Structured diagnostic capturing a proposed item rejected by grounding checks."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    item_id: str | None = Field(default=None, max_length=96)
    section: str = Field(..., min_length=1, max_length=96)
    title_or_statement: str = Field(..., min_length=1, max_length=300)
    epistemic_type: str | None = Field(default=None, max_length=64)
    reason_codes: tuple[str, ...] = ()
    messages: tuple[str, ...] = ()


class SWOTExecutionMetadata(BaseModel):
    """Safe, secret-free execution and grounding telemetry for SWOT & Risk analysis."""

    model_config = ConfigDict(str_strip_whitespace=True)

    mode: SWOTExecutionMode = "demo"
    provider: str | None = Field(default=None, max_length=64)
    model: str | None = Field(default=None, max_length=160)
    fallback_used: bool = False
    attempted_providers: list[str] = Field(default_factory=list)
    fallback_reason: str | None = Field(default=None, max_length=120)
    short_circuited: bool = False
    short_circuit_reason: str | None = Field(default=None, max_length=120)
    grounding_passed: bool = False
    grounding_error_count: int = Field(default=0, ge=0)
    grounding_warning_count: int = Field(default=0, ge=0)
    rejected_findings_count: int = Field(default=0, ge=0)
    rejected_findings: list[RejectedFindingRecord] = Field(default_factory=list)
    grounding_issues: list[GroundingValidationIssue] = Field(default_factory=list)
    error_code: str | None = Field(default=None, max_length=96)
    error_message: str | None = Field(default=None, max_length=500)
    prioritization_methodology: str = PRIORITIZATION_METHODOLOGY

    @model_validator(mode="after")
    def _validate_rejected_count(self) -> SWOTExecutionMetadata:
        if self.rejected_findings and self.rejected_findings_count != len(
            self.rejected_findings
        ):
            raise ValueError(
                "rejected_findings_count must match len(rejected_findings)."
            )
        return self


class SWOTRiskAnalysisResponse(SWOTRiskOutput):
    """Complete Phase 2 SWOT & Risk Agent response compatible with `SWOTRiskOutput`."""

    execution_status: SWOTExecutionStatus = "succeeded"

    strengths: list[SWOTFinding] = Field(default_factory=list)  # type: ignore[assignment]
    weaknesses: list[SWOTFinding] = Field(default_factory=list)  # type: ignore[assignment]
    opportunities: list[SWOTFinding] = Field(default_factory=list)  # type: ignore[assignment]
    threats: list[SWOTFinding] = Field(default_factory=list)  # type: ignore[assignment]

    technical_risks: list[SWOTRiskAssessment] = Field(default_factory=list)  # type: ignore[assignment]
    market_risks: list[SWOTRiskAssessment] = Field(default_factory=list)  # type: ignore[assignment]
    financial_risks: list[SWOTRiskAssessment] = Field(default_factory=list)  # type: ignore[assignment]
    operational_risks: list[SWOTRiskAssessment] = Field(default_factory=list)  # type: ignore[assignment]
    regulatory_risks: list[SWOTRiskAssessment] = Field(default_factory=list)  # type: ignore[assignment]

    prioritized_risks: list[PrioritizedRiskEntry] = Field(default_factory=list)
    key_strategic_observations: list[SWOTFinding] = Field(default_factory=list)
    execution_metadata: SWOTExecutionMetadata = Field(
        default_factory=SWOTExecutionMetadata
    )

    @property
    def all_swot_findings(self) -> tuple[SWOTFinding, ...]:
        """All SWOT findings and strategic observations in deterministic order."""
        return (
            *self.strengths,
            *self.weaknesses,
            *self.opportunities,
            *self.threats,
            *self.key_strategic_observations,
        )

    @property
    def all_risks(self) -> tuple[SWOTRiskAssessment, ...]:  # type: ignore[override]
        """All categorized risks in deterministic category order."""
        return (
            *self.technical_risks,
            *self.market_risks,
            *self.financial_risks,
            *self.operational_risks,
            *self.regulatory_risks,
        )

    @model_validator(mode="after")
    def _validate_swot_response_invariants(self) -> SWOTRiskAnalysisResponse:
        seen_finding_ids: set[str] = set()
        for finding in self.all_swot_findings:
            if finding.finding_id in seen_finding_ids:
                raise ValueError(
                    f"Duplicate finding_id detected: {finding.finding_id!r}."
                )
            seen_finding_ids.add(finding.finding_id)

        risk_by_id: dict[str, SWOTRiskAssessment] = {}
        for risk in self.all_risks:
            if risk.risk_id in risk_by_id:
                raise ValueError(f"Duplicate risk_id detected: {risk.risk_id!r}.")
            risk_by_id[risk.risk_id] = risk

        seen_prioritized: set[str] = set()
        for expected_rank, entry in enumerate(self.prioritized_risks, start=1):
            if entry.rank != expected_rank:
                raise ValueError(
                    f"prioritized_risks ranks must be contiguous starting at 1; "
                    f"expected {expected_rank}, got {entry.rank}."
                )
            if entry.risk_id in seen_prioritized:
                raise ValueError(
                    f"Duplicate risk_id in prioritized_risks: {entry.risk_id!r}."
                )
            if entry.risk_id not in risk_by_id:
                raise ValueError(
                    f"prioritized_risks references unknown risk_id: {entry.risk_id!r}."
                )
            seen_prioritized.add(entry.risk_id)

        if self.execution_status == "failed" and self.status == "completed":
            raise ValueError(
                "Response with execution_status='failed' cannot report status='completed'."
            )
        if self.execution_status == "insufficient_evidence" and self.status not in (
            "insufficient_evidence",
            "unavailable",
        ):
            raise ValueError(
                "Response with execution_status='insufficient_evidence' must have "
                "status 'insufficient_evidence' or 'unavailable'."
            )

        return self


class _LLMProposedFinding(BaseModel):
    """Structured LLM proposal for a SWOT finding or key observation."""

    model_config = ConfigDict(str_strip_whitespace=True)

    finding_id: str = Field(..., min_length=1, max_length=96)
    title: str = Field(..., min_length=1, max_length=250)
    statement: str = Field(..., min_length=1, max_length=2000)
    epistemic_type: StrategicEpistemicType
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    validation_method: str | None = Field(default=None, max_length=1000)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"
    limitations: list[str] = Field(default_factory=list)


class _LLMProposedMitigation(BaseModel):
    """Structured LLM proposal for a risk mitigation strategy."""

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


class _LLMProposedRisk(BaseModel):
    """Structured LLM proposal for a categorized startup risk."""

    model_config = ConfigDict(str_strip_whitespace=True)

    risk_id: str = Field(..., min_length=1, max_length=96)
    title: str = Field(..., min_length=1, max_length=250)
    category: RiskCategory
    description: str = Field(..., min_length=1, max_length=2000)
    epistemic_type: StrategicEpistemicType
    severity: RiskLevel = "unknown"
    likelihood: RiskLikelihood = "unknown"
    impact: RiskImpact = "unknown"
    potential_impact: str | None = Field(default=None, max_length=1500)
    mitigation_recommendations: list[_LLMProposedMitigation] = Field(
        default_factory=list
    )
    residual_risk: RiskLevel = "unknown"
    residual_uncertainty: str | None = Field(default=None, max_length=1000)
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    validation_method: str | None = Field(default=None, max_length=1000)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"
    limitations: list[str] = Field(default_factory=list)


class SWOTRiskLLMOutput(BaseModel):
    """Structured JSON schema requested from `LLMFallbackService` before grounding."""

    model_config = ConfigDict(str_strip_whitespace=True)

    status: StrategicAnalysisStatus = "partial"
    summary: str | None = Field(default=None, max_length=3000)
    confidence: EvidenceConfidence = "low"
    strengths: list[_LLMProposedFinding] = Field(default_factory=list)
    weaknesses: list[_LLMProposedFinding] = Field(default_factory=list)
    opportunities: list[_LLMProposedFinding] = Field(default_factory=list)
    threats: list[_LLMProposedFinding] = Field(default_factory=list)
    technical_risks: list[_LLMProposedRisk] = Field(default_factory=list)
    market_risks: list[_LLMProposedRisk] = Field(default_factory=list)
    financial_risks: list[_LLMProposedRisk] = Field(default_factory=list)
    operational_risks: list[_LLMProposedRisk] = Field(default_factory=list)
    regulatory_risks: list[_LLMProposedRisk] = Field(default_factory=list)
    key_strategic_observations: list[_LLMProposedFinding] = Field(default_factory=list)
    assumptions: list[StrategicAssumption] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    available_research_domains: list[ResearchDomain] = Field(default_factory=list)
    missing_research_domains: list[ResearchDomain] = Field(default_factory=list)


__all__ = [
    "PRIORITIZATION_METHODOLOGY",
    "EvidenceConfidence",
    "PrioritizedRiskEntry",
    "RejectedFindingRecord",
    "RiskCategory",
    "RiskImpact",
    "RiskLevel",
    "RiskLikelihood",
    "RiskMitigation",
    "RiskPriorityTier",
    "SWOTExecutionMetadata",
    "SWOTExecutionMode",
    "SWOTExecutionStatus",
    "SWOTFinding",
    "SWOTRiskAnalysisResponse",
    "SWOTRiskAssessment",
    "SWOTRiskLLMOutput",
    "StrategicAnalysisStatus",
    "StrategicAssumption",
    "StrategicEpistemicType",
    "StrategicEvidenceRef",
    "_LLMProposedFinding",
    "_LLMProposedMitigation",
    "_LLMProposedRisk",
]
