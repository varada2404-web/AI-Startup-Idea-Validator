"""Pydantic schemas for the Phase 2 Go-to-Market (GTM) Strategy Agent.

Extends the shared Phase 2 contracts (`GTMStrategyOutput`,
`AcquisitionChannelPlan`, `PricingHypothesis`, `LaunchPhaseStep`,
`ValidationExperiment`, `StrategicMetric`, `StrategicFinding`) from
`app.graph.phase2_contracts` so every output remains natively compatible with
`app.graph.grounding` and future downstream Startup Advisor / Validation Report
Generator consumers.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.graph.contracts import ResearchDomain
from app.graph.grounding import GroundingValidationIssue
from app.graph.phase2_contracts import (
    AcquisitionChannelPlan,
    EvidenceConfidence,
    GTMStrategyOutput,
    LaunchPhaseStep,
    PricingHypothesis,
    StrategicAnalysisStatus,
    StrategicAssumption,
    StrategicEpistemicType,
    StrategicEvidenceRef,
    StrategicFinding,
    StrategicMetric,
    ValidationExperiment,
    _validate_epistemic_invariants,
)

PricingEvidenceClassification = Literal[
    "observed_market_pricing",
    "derived_pricing_estimate",
    "proposed_pricing_hypothesis",
    "experimentally_validated_pricing",
]

LaunchStage = Literal[
    "pre_launch",
    "initial_launch",
    "early_adoption",
    "expansion",
]

GTMExperimentType = Literal[
    "customer_discovery_interviews",
    "channel_smoke_test",
    "landing_page_conversion_test",
    "outbound_outreach_test",
    "pricing_willingness_test",
    "partner_pilot",
    "concierge_onboarding",
    "referral_loop_test",
    "other",
]

GTMComponentArea = Literal[
    "market_entry",
    "positioning",
    "acquisition_channel",
    "pricing",
    "launch_roadmap",
    "retention",
]

GTMMetricCategory = Literal[
    "customer_acquisition",
    "activation",
    "conversion",
    "retention",
    "channel_performance",
    "cac",
    "revenue",
    "paid_conversion",
    "sales_cycle",
]

TargetBasis = Literal[
    "evidence_backed_benchmark",
    "proposed_experimental_threshold",
    "not_set",
]

GTMRiskDependencyCategory = Literal[
    "channel_dependency",
    "customer_adoption",
    "pricing_monetization",
    "competitive_positioning",
    "operational_dependency",
    "regulatory_geographic",
]

GTMSeverityLevel = Literal["critical", "high", "medium", "low", "unknown"]

GTMExecutionStatus = Literal[
    "succeeded",
    "partial",
    "insufficient_evidence",
    "failed",
]

GTMExecutionMode = Literal["demo", "live"]

GTM_ORDERING_METHODOLOGY = (
    "Deterministic non-numeric ordering using controlled enums and topology: "
    "launch_strategy ordered topologically respecting depends_on_phase_ids with "
    "stage order (pre_launch > initial_launch > early_adoption > expansion) and "
    "phase_id tie-breaker; acquisition_channels and pricing_hypotheses ordered by "
    "epistemic grounding strength (evidence_backed > analytical_inference > "
    "strategic_recommendation > assumption_or_hypothesis > insufficient_evidence), "
    "confidence, and identifier; experiments, metrics, and risks_and_dependencies "
    "ordered deterministically by category/severity and identifier."
)

_DIGIT_RE = re.compile(r"\d")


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


def _validate_id_list(values: list[str], *, field_name: str) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for raw in values:
        cleaned = _validate_identifier(raw, field_name=field_name)
        if cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


# ---------------------------------------------------------------------------
# 1. Market Entry Strategy
# ---------------------------------------------------------------------------


class MarketEntryStrategy(BaseModel):
    """Initial market-entry wedge preserving unknowns when geography/customer are absent."""

    model_config = ConfigDict(str_strip_whitespace=True)

    recommended_initial_market: str = Field(..., min_length=1, max_length=500)
    launch_geography: str | None = Field(default=None, max_length=120)
    initial_customer_segment: str | None = Field(default=None, max_length=300)
    market_entry_approach: str = Field(..., min_length=1, max_length=1500)
    entry_rationale: str = Field(..., min_length=1, max_length=2000)
    unresolved_assumptions: list[str] = Field(default_factory=list)
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    validation_method: str | None = Field(default=None, max_length=1000)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"

    @field_validator(
        "launch_geography",
        "initial_customer_segment",
        "reasoning_basis",
        "validation_method",
        "missing_information_needed",
        "uncertainty_note",
    )
    @classmethod
    def _normalize_optional(cls, value: str | None) -> str | None:
        return _clean_opt_str(value)

    @field_validator("unresolved_assumptions", "supporting_assumptions")
    @classmethod
    def _clean_lists(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @model_validator(mode="after")
    def _validate_grounding(self) -> MarketEntryStrategy:
        _validate_epistemic_invariants(
            epistemic_type=self.epistemic_type,
            evidence_refs=self.evidence_refs,
            reasoning_basis=self.reasoning_basis,
            supporting_assumptions=self.supporting_assumptions,
            missing_information_needed=self.missing_information_needed,
            uncertainty_note=self.uncertainty_note,
            confidence=self.confidence,
            context_label="MarketEntryStrategy",
        )
        return self


# ---------------------------------------------------------------------------
# 2. Positioning & Messaging
# ---------------------------------------------------------------------------


class PositioningMessagingPlan(BaseModel):
    """Proposed positioning kept strictly separate from observed competitor positioning."""

    model_config = ConfigDict(str_strip_whitespace=True)

    core_value_proposition: str = Field(..., min_length=1, max_length=1500)
    customer_problem_addressed: str = Field(..., min_length=1, max_length=1500)
    positioning_statement: str = Field(..., min_length=1, max_length=1500)
    differentiation_hypotheses: list[StrategicFinding] = Field(default_factory=list)
    observed_competitor_positioning: list[StrategicFinding] = Field(default_factory=list)
    messaging_themes: list[str] = Field(default_factory=list)
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    validation_method: str | None = Field(default=None, max_length=1000)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"

    @field_validator("messaging_themes", "supporting_assumptions")
    @classmethod
    def _clean_lists(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @field_validator(
        "reasoning_basis",
        "validation_method",
        "missing_information_needed",
        "uncertainty_note",
    )
    @classmethod
    def _normalize_optional(cls, value: str | None) -> str | None:
        return _clean_opt_str(value)

    @model_validator(mode="after")
    def _validate_grounding(self) -> PositioningMessagingPlan:
        _validate_epistemic_invariants(
            epistemic_type=self.epistemic_type,
            evidence_refs=self.evidence_refs,
            reasoning_basis=self.reasoning_basis,
            supporting_assumptions=self.supporting_assumptions,
            missing_information_needed=self.missing_information_needed,
            uncertainty_note=self.uncertainty_note,
            confidence=self.confidence,
            context_label="PositioningMessagingPlan",
        )
        return self


# ---------------------------------------------------------------------------
# 3. Customer Acquisition Strategy
# ---------------------------------------------------------------------------


class GTMAcquisitionChannel(AcquisitionChannelPlan):
    """Acquisition channel extending Phase 2 `AcquisitionChannelPlan`."""

    channel_id: str = Field(..., min_length=1, max_length=96)
    target_customer_reach: str = Field(..., min_length=1, max_length=1000)
    channel_dependencies: list[str] = Field(default_factory=list)
    related_experiment_ids: list[str] = Field(default_factory=list)
    channel_risks: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @field_validator("channel_id")
    @classmethod
    def _validate_channel_id(cls, value: str) -> str:
        return _validate_identifier(value, field_name="channel_id")

    @field_validator("related_experiment_ids")
    @classmethod
    def _validate_rel_exps(cls, values: list[str]) -> list[str]:
        return _validate_id_list(values, field_name="related_experiment_ids")

    @field_validator("channel_dependencies", "channel_risks", "limitations")
    @classmethod
    def _clean_extra_lists(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)


# ---------------------------------------------------------------------------
# 4. Pricing & Monetization
# ---------------------------------------------------------------------------


class GTMPricingStrategyItem(PricingHypothesis):
    """Pricing & monetization strategy extending Phase 2 `PricingHypothesis`.

    Explicitly separates observed market pricing, derived pricing estimates,
    proposed pricing hypotheses, and experimentally validated pricing.
    """

    pricing_id: str = Field(..., min_length=1, max_length=96)
    revenue_model: str = Field(..., min_length=1, max_length=250)
    pricing_evidence_classification: PricingEvidenceClassification = (
        "proposed_pricing_hypothesis"
    )
    pricing_structure_alternatives: list[str] = Field(default_factory=list)
    monetization_assumptions: list[str] = Field(default_factory=list)
    related_experiment_ids: list[str] = Field(default_factory=list)
    evidence_backed_benchmark: str | None = Field(default=None, max_length=500)
    limitations: list[str] = Field(default_factory=list)

    @field_validator("pricing_id")
    @classmethod
    def _validate_pricing_id(cls, value: str) -> str:
        return _validate_identifier(value, field_name="pricing_id")

    @field_validator("related_experiment_ids")
    @classmethod
    def _validate_rel_exps(cls, values: list[str]) -> list[str]:
        return _validate_id_list(values, field_name="related_experiment_ids")

    @field_validator("evidence_backed_benchmark")
    @classmethod
    def _normalize_benchmark(cls, value: str | None) -> str | None:
        return _clean_opt_str(value)

    @field_validator(
        "pricing_structure_alternatives",
        "monetization_assumptions",
        "limitations",
    )
    @classmethod
    def _clean_extra_lists(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @model_validator(mode="after")
    def _validate_pricing_honesty(self) -> GTMPricingStrategyItem:
        cls_type = self.pricing_evidence_classification
        if cls_type == "observed_market_pricing":
            if self.epistemic_type != "evidence_backed":
                raise ValueError(
                    "observed_market_pricing must use epistemic_type='evidence_backed'."
                )
            if not self.evidence_refs.has_any_reference:
                raise ValueError(
                    "observed_market_pricing requires direct supporting evidence_refs."
                )
        elif cls_type == "derived_pricing_estimate":
            if self.epistemic_type == "evidence_backed":
                raise ValueError(
                    "derived_pricing_estimate cannot be classified as 'evidence_backed'."
                )
            if not self.evidence_refs.has_any_reference:
                raise ValueError(
                    "derived_pricing_estimate requires supporting evidence_refs."
                )
        elif cls_type == "proposed_pricing_hypothesis":
            if self.epistemic_type == "evidence_backed":
                raise ValueError(
                    "proposed_pricing_hypothesis cannot use epistemic_type='evidence_backed'."
                )
            if self.confidence == "high":
                raise ValueError(
                    "proposed_pricing_hypothesis cannot claim confidence='high'."
                )
            if self.evidence_backed_benchmark is not None:
                raise ValueError(
                    "proposed_pricing_hypothesis cannot declare an evidence_backed_benchmark; "
                    "separate observed benchmarks into observed_market_pricing items."
                )
        elif cls_type == "experimentally_validated_pricing":
            if not self.evidence_refs.has_any_reference:
                raise ValueError(
                    "experimentally_validated_pricing requires direct supporting evidence_refs."
                )

        if self.evidence_backed_benchmark is not None and not self.evidence_refs.has_any_reference:
            raise ValueError(
                "evidence_backed_benchmark requires supporting evidence_refs."
            )
        return self


# ---------------------------------------------------------------------------
# 5. Launch Roadmap
# ---------------------------------------------------------------------------


class GTMLaunchPhase(LaunchPhaseStep):
    """Phased GTM launch milestone extending Phase 2 `LaunchPhaseStep`."""

    phase_id: str = Field(..., min_length=1, max_length=96)
    stage: LaunchStage
    depends_on_phase_ids: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    deliverables: list[str] = Field(default_factory=list)
    completion_criteria: list[str] = Field(default_factory=list)
    excluded_activities: list[str] = Field(default_factory=list)
    relevant_metric_ids: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @field_validator("phase_id")
    @classmethod
    def _validate_phase_id(cls, value: str) -> str:
        return _validate_identifier(value, field_name="phase_id")

    @field_validator("depends_on_phase_ids")
    @classmethod
    def _validate_dep_phases(cls, values: list[str]) -> list[str]:
        return _validate_id_list(values, field_name="depends_on_phase_ids")

    @field_validator("relevant_metric_ids")
    @classmethod
    def _validate_rel_metrics(cls, values: list[str]) -> list[str]:
        return _validate_id_list(values, field_name="relevant_metric_ids")

    @field_validator(
        "dependencies",
        "deliverables",
        "completion_criteria",
        "excluded_activities",
        "limitations",
    )
    @classmethod
    def _clean_extra_lists(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @model_validator(mode="after")
    def _validate_phase_consistency(self) -> GTMLaunchPhase:
        if self.phase_id in self.depends_on_phase_ids:
            raise ValueError(f"Launch phase {self.phase_id!r} cannot depend on itself.")
        act_norm = {a.casefold() for a in self.actions}
        excl_norm = {e.casefold() for e in self.excluded_activities}
        overlap = act_norm & excl_norm
        if overlap:
            raise ValueError(
                f"Launch phase {self.phase_id!r} has contradictory activities appearing in "
                f"both actions and excluded_activities: {sorted(overlap)!r}."
            )
        return self


# ---------------------------------------------------------------------------
# 6. GTM Validation Experiments
# ---------------------------------------------------------------------------


class GTMValidationExperiment(ValidationExperiment):
    """Structured GTM experiment extending Phase 2 `ValidationExperiment`."""

    experiment_id: str = Field(..., min_length=1, max_length=96)
    experiment_type: GTMExperimentType
    required_resources: list[str] = Field(default_factory=list)
    success_criteria: str = Field(..., min_length=1, max_length=1000)
    failure_criteria: str = Field(..., min_length=1, max_length=1000)
    primary_metric_name: str = Field(..., min_length=1, max_length=200)
    threshold_basis: TargetBasis = "proposed_experimental_threshold"
    related_gtm_components: list[GTMComponentArea] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @field_validator("experiment_id")
    @classmethod
    def _validate_experiment_id(cls, value: str) -> str:
        return _validate_identifier(value, field_name="experiment_id")

    @field_validator("required_resources", "limitations")
    @classmethod
    def _clean_extra_lists(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @model_validator(mode="after")
    def _validate_threshold_honesty(self) -> GTMValidationExperiment:
        has_digits = bool(_DIGIT_RE.search(self.success_criteria))
        if has_digits and self.threshold_basis == "not_set":
            raise ValueError(
                "GTMValidationExperiment with numerical success_criteria must declare "
                "threshold_basis as 'evidence_backed_benchmark' or "
                "'proposed_experimental_threshold'."
            )
        if self.threshold_basis == "evidence_backed_benchmark":
            if not self.evidence_refs.has_any_reference:
                raise ValueError(
                    "evidence_backed_benchmark experiment threshold requires evidence_refs."
                )
        if self.threshold_basis == "proposed_experimental_threshold" and has_digits:
            if self.confidence == "high":
                raise ValueError(
                    "Proposed experimental threshold cannot claim confidence='high'."
                )
        return self


# ---------------------------------------------------------------------------
# 7. GTM Success Metrics
# ---------------------------------------------------------------------------


class GTMSuccessMetric(StrategicMetric):
    """Measurable GTM metric extending Phase 2 `StrategicMetric`."""

    metric_id: str = Field(..., min_length=1, max_length=96)
    category: GTMMetricCategory
    why_it_matters: str = Field(..., min_length=1, max_length=1000)
    measurement_method: str = Field(..., min_length=1, max_length=500)
    related_experiment_id: str | None = Field(default=None, max_length=96)
    target_basis: TargetBasis = "not_set"
    limitations: list[str] = Field(default_factory=list)

    @field_validator("metric_id")
    @classmethod
    def _validate_metric_id(cls, value: str) -> str:
        return _validate_identifier(value, field_name="metric_id")

    @field_validator("related_experiment_id")
    @classmethod
    def _validate_rel_exp(cls, value: str | None) -> str | None:
        cleaned = _clean_opt_str(value)
        if cleaned is None:
            return None
        return _validate_identifier(cleaned, field_name="related_experiment_id")

    @field_validator("limitations")
    @classmethod
    def _clean_extra_lists(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @model_validator(mode="after")
    def _validate_target_honesty(self) -> GTMSuccessMetric:
        has_target = bool(self.target_threshold)
        has_digits = bool(self.target_threshold and _DIGIT_RE.search(self.target_threshold))

        if has_target and self.target_basis == "not_set":
            raise ValueError(
                "GTMSuccessMetric with a target_threshold must declare target_basis as "
                "'evidence_backed_benchmark' or 'proposed_experimental_threshold'."
            )
        if not has_target and self.target_basis != "not_set":
            raise ValueError(
                "GTMSuccessMetric without a target_threshold must use target_basis='not_set'."
            )
        if self.target_basis == "evidence_backed_benchmark":
            if not self.evidence_refs.has_any_reference:
                raise ValueError(
                    "evidence_backed_benchmark target_threshold requires evidence_refs."
                )
        if self.target_basis == "proposed_experimental_threshold" and has_digits:
            if self.confidence == "high":
                raise ValueError(
                    "Proposed experimental numerical threshold cannot claim confidence='high'."
                )
        return self


# ---------------------------------------------------------------------------
# 8. Risks & Dependencies
# ---------------------------------------------------------------------------


class GTMRiskOrDependency(StrategicFinding):
    """Categorized GTM risk or dependency extending `StrategicFinding`."""

    item_id: str = Field(..., min_length=1, max_length=96)
    category: GTMRiskDependencyCategory
    title: str = Field(..., min_length=1, max_length=250)
    severity_or_criticality: GTMSeverityLevel = "unknown"
    mitigation: str | None = Field(default=None, max_length=1000)
    limitations: list[str] = Field(default_factory=list)

    @field_validator("item_id")
    @classmethod
    def _validate_item_id(cls, value: str) -> str:
        return _validate_identifier(value, field_name="item_id")

    @field_validator("mitigation")
    @classmethod
    def _normalize_mitigation(cls, value: str | None) -> str | None:
        return _clean_opt_str(value)

    @field_validator("limitations")
    @classmethod
    def _clean_extra_lists(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)


# ---------------------------------------------------------------------------
# Diagnostics, Execution Metadata & Complete GTM Response
# ---------------------------------------------------------------------------


class GTMRejectedItemRecord(BaseModel):
    """Structured diagnostic capturing a GTM item rejected by grounding or rule checks."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    item_id: str | None = Field(default=None, max_length=96)
    section: str = Field(..., min_length=1, max_length=96)
    title_or_statement: str = Field(..., min_length=1, max_length=300)
    epistemic_type: str | None = Field(default=None, max_length=64)
    reason_codes: tuple[str, ...] = ()
    messages: tuple[str, ...] = ()


class GTMExecutionMetadata(BaseModel):
    """Safe, secret-free execution and grounding telemetry for GTM Strategy."""

    model_config = ConfigDict(str_strip_whitespace=True)

    mode: GTMExecutionMode = "demo"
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
    rejected_items_count: int = Field(default=0, ge=0)
    rejected_items: list[GTMRejectedItemRecord] = Field(default_factory=list)
    grounding_issues: list[GroundingValidationIssue] = Field(default_factory=list)
    digest_truncation_notes: list[str] = Field(default_factory=list)
    error_code: str | None = Field(default=None, max_length=96)
    error_message: str | None = Field(default=None, max_length=500)
    ordering_methodology: str = GTM_ORDERING_METHODOLOGY

    @model_validator(mode="after")
    def _validate_rejected_count(self) -> GTMExecutionMetadata:
        if self.rejected_items and self.rejected_items_count != len(self.rejected_items):
            raise ValueError("rejected_items_count must match len(rejected_items).")
        return self


class GTMStrategyResponse(GTMStrategyOutput):
    """Complete Phase 2 GTM Strategy response extending `GTMStrategyOutput`."""

    execution_status: GTMExecutionStatus = "succeeded"

    market_entry_strategy: MarketEntryStrategy | None = None
    positioning_messaging: PositioningMessagingPlan | None = None

    acquisition_channels: list[GTMAcquisitionChannel] = Field(  # type: ignore[assignment]
        default_factory=list
    )
    pricing_hypotheses: list[GTMPricingStrategyItem] = Field(  # type: ignore[assignment]
        default_factory=list
    )
    launch_strategy: list[GTMLaunchPhase] = Field(default_factory=list)  # type: ignore[assignment]
    customer_validation_strategy: list[GTMValidationExperiment] = Field(  # type: ignore[assignment]
        default_factory=list
    )
    success_metrics: list[GTMSuccessMetric] = Field(default_factory=list)  # type: ignore[assignment]
    risks_and_dependencies: list[GTMRiskOrDependency] = Field(default_factory=list)
    execution_metadata: GTMExecutionMetadata = Field(
        default_factory=GTMExecutionMetadata
    )

    @model_validator(mode="after")
    def _validate_gtm_response_invariants(self) -> GTMStrategyResponse:
        # 1. Unique identifiers across every section.
        exp_ids: set[str] = set()
        for exp in self.customer_validation_strategy:
            if exp.experiment_id in exp_ids:
                raise ValueError(
                    f"Duplicate experiment_id detected: {exp.experiment_id!r}."
                )
            exp_ids.add(exp.experiment_id)

        metric_ids: set[str] = set()
        for met in self.success_metrics:
            if met.metric_id in metric_ids:
                raise ValueError(f"Duplicate metric_id detected: {met.metric_id!r}.")
            metric_ids.add(met.metric_id)
            if met.related_experiment_id is not None and met.related_experiment_id not in exp_ids:
                raise ValueError(
                    f"Metric {met.metric_id!r} references unknown experiment_id "
                    f"{met.related_experiment_id!r}."
                )

        channel_ids: set[str] = set()
        for chn in self.acquisition_channels:
            if chn.channel_id in channel_ids:
                raise ValueError(f"Duplicate channel_id detected: {chn.channel_id!r}.")
            channel_ids.add(chn.channel_id)
            for eid in chn.related_experiment_ids:
                if eid not in exp_ids:
                    raise ValueError(
                        f"Channel {chn.channel_id!r} references unknown experiment_id {eid!r}."
                    )

        pricing_ids: set[str] = set()
        for prc in self.pricing_hypotheses:
            if prc.pricing_id in pricing_ids:
                raise ValueError(f"Duplicate pricing_id detected: {prc.pricing_id!r}.")
            pricing_ids.add(prc.pricing_id)
            for eid in prc.related_experiment_ids:
                if eid not in exp_ids:
                    raise ValueError(
                        f"Pricing item {prc.pricing_id!r} references unknown "
                        f"experiment_id {eid!r}."
                    )

        phase_by_id: dict[str, GTMLaunchPhase] = {}
        for ph in self.launch_strategy:
            if ph.phase_id in phase_by_id:
                raise ValueError(f"Duplicate phase_id detected: {ph.phase_id!r}.")
            phase_by_id[ph.phase_id] = ph

        for ph in self.launch_strategy:
            for dep_pid in ph.depends_on_phase_ids:
                if dep_pid not in phase_by_id:
                    raise ValueError(
                        f"Launch phase {ph.phase_id!r} references unknown dependency "
                        f"{dep_pid!r}."
                    )
            for mid in ph.relevant_metric_ids:
                if mid not in metric_ids:
                    raise ValueError(
                        f"Launch phase {ph.phase_id!r} references unknown metric_id {mid!r}."
                    )

        # Acyclic phase dependency check.
        visiting: set[str] = set()
        visited: set[str] = set()

        def _dfs(pid: str) -> None:
            if pid in visiting:
                raise ValueError(
                    f"Cyclic launch roadmap dependency detected involving {pid!r}."
                )
            if pid in visited:
                return
            visiting.add(pid)
            for dep in phase_by_id[pid].depends_on_phase_ids:
                _dfs(dep)
            visiting.remove(pid)
            visited.add(pid)

        for pid in phase_by_id:
            _dfs(pid)

        risk_ids: set[str] = set()
        for item in self.risks_and_dependencies:
            if item.item_id in risk_ids:
                raise ValueError(f"Duplicate item_id detected: {item.item_id!r}.")
            risk_ids.add(item.item_id)

        # 2. Execution status vs analysis status consistency.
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


# ---------------------------------------------------------------------------
# Strict LLM Structured Proposal Schema (Validated Deterministically in Python)
# ---------------------------------------------------------------------------


class _LLMProposedMarketEntry(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    recommended_initial_market: str = Field(..., min_length=1, max_length=500)
    launch_geography: str | None = Field(default=None, max_length=120)
    initial_customer_segment: str | None = Field(default=None, max_length=300)
    market_entry_approach: str = Field(..., min_length=1, max_length=1500)
    entry_rationale: str = Field(..., min_length=1, max_length=2000)
    unresolved_assumptions: list[str] = Field(default_factory=list)
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    validation_method: str | None = Field(default=None, max_length=1000)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"


class _LLMProposedFinding(BaseModel):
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


class _LLMProposedPositioning(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    core_value_proposition: str = Field(..., min_length=1, max_length=1500)
    customer_problem_addressed: str = Field(..., min_length=1, max_length=1500)
    positioning_statement: str = Field(..., min_length=1, max_length=1500)
    differentiation_hypotheses: list[_LLMProposedFinding] = Field(default_factory=list)
    observed_competitor_positioning: list[_LLMProposedFinding] = Field(default_factory=list)
    messaging_themes: list[str] = Field(default_factory=list)
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    validation_method: str | None = Field(default=None, max_length=1000)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"


class _LLMProposedChannel(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    channel_id: str = Field(..., min_length=1, max_length=96)
    channel: str = Field(..., min_length=1, max_length=200)
    rationale: str = Field(..., min_length=1, max_length=1500)
    expected_fit: str | None = Field(default=None, max_length=1000)
    target_customer_reach: str = Field(..., min_length=1, max_length=1000)
    channel_dependencies: list[str] = Field(default_factory=list)
    related_experiment_ids: list[str] = Field(default_factory=list)
    channel_risks: list[str] = Field(default_factory=list)
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    validation_method: str | None = Field(default=None, max_length=1000)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"
    limitations: list[str] = Field(default_factory=list)


class _LLMProposedPricing(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    pricing_id: str = Field(..., min_length=1, max_length=96)
    revenue_model: str = Field(..., min_length=1, max_length=250)
    pricing_model: str = Field(..., min_length=1, max_length=200)
    price_point_hypothesis: str | None = Field(default=None, max_length=300)
    rationale: str = Field(..., min_length=1, max_length=1500)
    pricing_evidence_classification: PricingEvidenceClassification = (
        "proposed_pricing_hypothesis"
    )
    pricing_structure_alternatives: list[str] = Field(default_factory=list)
    monetization_assumptions: list[str] = Field(default_factory=list)
    related_experiment_ids: list[str] = Field(default_factory=list)
    evidence_backed_benchmark: str | None = Field(default=None, max_length=500)
    epistemic_type: StrategicEpistemicType = "assumption_or_hypothesis"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    validation_method: str | None = Field(default=None, max_length=1000)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"
    limitations: list[str] = Field(default_factory=list)


class _LLMProposedLaunchPhase(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    phase_id: str = Field(..., min_length=1, max_length=96)
    stage: LaunchStage
    phase: str = Field(..., min_length=1, max_length=150)
    objective: str = Field(..., min_length=1, max_length=1000)
    actions: list[str] = Field(default_factory=list)
    depends_on_phase_ids: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    deliverables: list[str] = Field(default_factory=list)
    completion_criteria: list[str] = Field(default_factory=list)
    excluded_activities: list[str] = Field(default_factory=list)
    relevant_metric_ids: list[str] = Field(default_factory=list)
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"
    limitations: list[str] = Field(default_factory=list)


class _LLMProposedExperiment(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    experiment_id: str = Field(..., min_length=1, max_length=96)
    name: str = Field(..., min_length=1, max_length=200)
    experiment_type: GTMExperimentType
    hypothesis_tested: str = Field(..., min_length=1, max_length=1000)
    method: str = Field(..., min_length=1, max_length=1500)
    target_audience: str | None = Field(default=None, max_length=500)
    required_resources: list[str] = Field(default_factory=list)
    success_criteria: str = Field(..., min_length=1, max_length=1000)
    failure_criteria: str = Field(..., min_length=1, max_length=1000)
    primary_metric_name: str = Field(..., min_length=1, max_length=200)
    threshold_basis: TargetBasis = "proposed_experimental_threshold"
    related_gtm_components: list[GTMComponentArea] = Field(default_factory=list)
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"
    limitations: list[str] = Field(default_factory=list)


class _LLMProposedMetric(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    metric_id: str = Field(..., min_length=1, max_length=96)
    name: str = Field(..., min_length=1, max_length=200)
    category: GTMMetricCategory
    definition: str = Field(..., min_length=1, max_length=1000)
    why_it_matters: str = Field(..., min_length=1, max_length=1000)
    measurement_method: str = Field(..., min_length=1, max_length=500)
    related_experiment_id: str | None = Field(default=None, max_length=96)
    target_threshold: str | None = Field(default=None, max_length=300)
    target_basis: TargetBasis = "not_set"
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"
    limitations: list[str] = Field(default_factory=list)


class _LLMProposedRiskDependency(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    item_id: str = Field(..., min_length=1, max_length=96)
    category: GTMRiskDependencyCategory
    title: str = Field(..., min_length=1, max_length=250)
    statement: str = Field(..., min_length=1, max_length=2000)
    severity_or_criticality: GTMSeverityLevel = "unknown"
    mitigation: str | None = Field(default=None, max_length=1000)
    epistemic_type: StrategicEpistemicType = "assumption_or_hypothesis"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    validation_method: str | None = Field(default=None, max_length=1000)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"
    limitations: list[str] = Field(default_factory=list)


class GTMStrategyLLMOutput(BaseModel):
    """Structured JSON schema requested from `LLMFallbackService` before grounding."""

    model_config = ConfigDict(str_strip_whitespace=True)

    status: StrategicAnalysisStatus = "partial"
    summary: str | None = Field(default=None, max_length=3000)
    confidence: EvidenceConfidence = "low"
    market_entry_strategy: _LLMProposedMarketEntry | None = None
    positioning_messaging: _LLMProposedPositioning | None = None
    acquisition_channels: list[_LLMProposedChannel] = Field(default_factory=list)
    pricing_hypotheses: list[_LLMProposedPricing] = Field(default_factory=list)
    launch_strategy: list[_LLMProposedLaunchPhase] = Field(default_factory=list)
    customer_validation_strategy: list[_LLMProposedExperiment] = Field(
        default_factory=list
    )
    retention_considerations: list[_LLMProposedFinding] = Field(default_factory=list)
    success_metrics: list[_LLMProposedMetric] = Field(default_factory=list)
    risks_and_dependencies: list[_LLMProposedRiskDependency] = Field(default_factory=list)
    assumptions: list[StrategicAssumption] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    available_research_domains: list[ResearchDomain] = Field(default_factory=list)
    missing_research_domains: list[ResearchDomain] = Field(default_factory=list)


__all__ = [
    "GTM_ORDERING_METHODOLOGY",
    "EvidenceConfidence",
    "GTMAcquisitionChannel",
    "GTMComponentArea",
    "GTMExecutionMetadata",
    "GTMExecutionMode",
    "GTMExecutionStatus",
    "GTMExperimentType",
    "GTMLaunchPhase",
    "GTMMetricCategory",
    "GTMPricingStrategyItem",
    "GTMRejectedItemRecord",
    "GTMRiskDependencyCategory",
    "GTMRiskOrDependency",
    "GTMSeverityLevel",
    "GTMStrategyLLMOutput",
    "GTMStrategyResponse",
    "GTMSuccessMetric",
    "GTMValidationExperiment",
    "LaunchStage",
    "MarketEntryStrategy",
    "PositioningMessagingPlan",
    "PricingEvidenceClassification",
    "StrategicAnalysisStatus",
    "StrategicAssumption",
    "StrategicEpistemicType",
    "StrategicEvidenceRef",
    "TargetBasis",
]
