"""Pydantic schemas for the Phase 2 MVP Recommendation Agent.

Extends the shared Phase 2 contracts (`MVPFeatureItem`, `MVPScopeDefinition`,
`ValidationExperiment`, `StrategicMetric`, `StrategicFinding`, and
`MVPRecommendationOutput`) from `app.graph.phase2_contracts` so every output
remains natively compatible with `app.graph.grounding` and future downstream
Startup Advisor / Validation Report Generator consumers.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.graph.contracts import ResearchDomain
from app.graph.grounding import GroundingValidationIssue
from app.graph.phase2_contracts import (
    EvidenceConfidence,
    MVPFeatureItem,
    MVPRecommendationOutput,
    MVPScopeDefinition,
    StrategicAnalysisStatus,
    StrategicAssumption,
    StrategicEpistemicType,
    StrategicEvidenceRef,
    StrategicFinding,
    StrategicMetric,
    ValidationExperiment,
    _validate_epistemic_invariants,
)

MVPFeaturePriority = Literal["must_have", "should_have", "could_have", "deferred"]

ValuePropNecessity = Literal["essential", "high", "supporting", "non_essential"]

HypothesisTestImportance = Literal["primary", "secondary", "low"]

ImplementationComplexity = Literal["low", "medium", "high", "unknown"]

ExperimentMethodType = Literal[
    "customer_interviews",
    "landing_page_test",
    "concierge_mvp",
    "clickable_prototype",
    "pilot_program",
    "controlled_product_test",
    "wizard_of_oz",
    "smoke_test",
    "other",
]

MetricCategory = Literal[
    "product_usage",
    "customer_validation",
    "retention",
    "conversion",
    "financial_viability",
]

TargetBasis = Literal[
    "evidence_backed_benchmark",
    "proposed_experimental_threshold",
    "not_set",
]

DependencyCategory = Literal[
    "technical_infrastructure",
    "third_party_services",
    "data_availability",
    "integrations",
    "operational_resources",
    "regulatory_prerequisites",
    "customer_acquisition_access",
]

DependencyCriticality = Literal["blocking", "high", "medium", "low", "unknown"]

MVPExecutionStatus = Literal[
    "succeeded",
    "partial",
    "insufficient_evidence",
    "failed",
]

MVPExecutionMode = Literal["demo", "live"]

MVP_PRIORITIZATION_METHODOLOGY = (
    "Deterministic dependency-respecting tiered ordering using controlled enums "
    "(no arbitrary numeric scores): prerequisite promotion guarantees no must_have "
    "feature depends on a deferred/could_have feature; topological sort orders "
    "prerequisites before dependents, breaking ties by priority bucket "
    "(must_have > should_have > could_have > deferred), value_proposition_necessity "
    "(essential > high > supporting > non_essential), hypothesis_test_importance "
    "(primary > secondary > low), epistemic grounding strength "
    "(evidence_backed > analytical_inference > strategic_recommendation > "
    "assumption_or_hypothesis > insufficient_evidence), implementation_complexity "
    "(low > medium > unknown > high), and feature_id."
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
# A. Problem-Solution Definition
# ---------------------------------------------------------------------------


class ProblemSolutionDefinition(BaseModel):
    """Focused initial problem, alternatives, and smallest viable solution."""

    model_config = ConfigDict(str_strip_whitespace=True)

    problem_statement: str = Field(..., min_length=1, max_length=2000)
    target_user_segment: str = Field(..., min_length=1, max_length=500)
    existing_alternatives: list[str] = Field(default_factory=list)
    proposed_solution: str = Field(..., min_length=1, max_length=2000)
    solution_rationale: str = Field(..., min_length=1, max_length=2000)
    validation_status: Literal["unvalidated", "partially_evidenced"] = "unvalidated"
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    validation_method: str | None = Field(default=None, max_length=1000)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"

    @field_validator(
        "existing_alternatives",
        "supporting_assumptions",
        "unresolved_questions",
    )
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
    def _validate_grounding(self) -> ProblemSolutionDefinition:
        _validate_epistemic_invariants(
            epistemic_type=self.epistemic_type,
            evidence_refs=self.evidence_refs,
            reasoning_basis=self.reasoning_basis,
            supporting_assumptions=self.supporting_assumptions,
            missing_information_needed=self.missing_information_needed,
            uncertainty_note=self.uncertainty_note,
            confidence=self.confidence,
            context_label="ProblemSolutionDefinition",
        )
        return self


# ---------------------------------------------------------------------------
# B. Early Adopter Profile
# ---------------------------------------------------------------------------


class EarlyAdopterProfile(BaseModel):
    """Initial candidate customer segment targeted for MVP validation."""

    model_config = ConfigDict(str_strip_whitespace=True)

    segment_name: str = Field(..., min_length=1, max_length=250)
    user_characteristics: list[str] = Field(default_factory=list)
    unmet_need: str = Field(..., min_length=1, max_length=1500)
    why_target_first: str = Field(..., min_length=1, max_length=1500)
    adoption_barriers: list[str] = Field(default_factory=list)
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    validation_method: str | None = Field(default=None, max_length=1000)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"

    @field_validator(
        "user_characteristics",
        "adoption_barriers",
        "supporting_assumptions",
    )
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
    def _validate_grounding(self) -> EarlyAdopterProfile:
        _validate_epistemic_invariants(
            epistemic_type=self.epistemic_type,
            evidence_refs=self.evidence_refs,
            reasoning_basis=self.reasoning_basis,
            supporting_assumptions=self.supporting_assumptions,
            missing_information_needed=self.missing_information_needed,
            uncertainty_note=self.uncertainty_note,
            confidence=self.confidence,
            context_label="EarlyAdopterProfile",
        )
        return self


# ---------------------------------------------------------------------------
# C. Feature Prioritization
# ---------------------------------------------------------------------------


class MVPFeatureSpec(MVPFeatureItem):
    """Detailed MVP feature extending Phase 2 `MVPFeatureItem` with controlled prioritization."""

    feature_id: str = Field(..., min_length=1, max_length=96)
    user_problem_addressed: str = Field(..., min_length=1, max_length=1000)
    priority: MVPFeaturePriority  # type: ignore[assignment]
    rationale: str = Field(..., min_length=1, max_length=1500)
    value_proposition_necessity: ValuePropNecessity = "supporting"
    hypothesis_test_importance: HypothesisTestImportance = "secondary"
    implementation_complexity: ImplementationComplexity = "unknown"
    depends_on_feature_ids: list[str] = Field(default_factory=list)
    technical_or_operational_dependencies: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @field_validator("priority", mode="before")
    @classmethod
    def _normalize_optional_alias(cls, value: object) -> object:
        if isinstance(value, str) and value.strip().lower() == "optional":
            return "could_have"
        return value

    @field_validator("feature_id")
    @classmethod
    def _validate_feature_id(cls, value: str) -> str:
        return _validate_identifier(value, field_name="feature_id")

    @field_validator("depends_on_feature_ids")
    @classmethod
    def _validate_dep_ids(cls, values: list[str]) -> list[str]:
        return _validate_id_list(values, field_name="depends_on_feature_ids")

    @field_validator("technical_or_operational_dependencies", "limitations")
    @classmethod
    def _clean_extra_lists(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @model_validator(mode="after")
    def _reject_self_dependency(self) -> MVPFeatureSpec:
        if self.feature_id in self.depends_on_feature_ids:
            raise ValueError(
                f"Feature {self.feature_id!r} cannot depend on itself."
            )
        return self


class PrioritizedFeatureEntry(BaseModel):
    """Deterministic roadmap record produced strictly by Python prioritization."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    rank: int = Field(..., ge=1)
    feature_id: str = Field(..., min_length=1, max_length=96)
    name: str = Field(..., min_length=1, max_length=200)
    priority: MVPFeaturePriority
    in_initial_mvp: bool
    depends_on_feature_ids: tuple[str, ...] = ()
    promoted_by_dependency: bool = False
    prioritization_basis: str = Field(..., min_length=1, max_length=500)


# ---------------------------------------------------------------------------
# D. MVP Scope
# ---------------------------------------------------------------------------


class MVPScopePlan(MVPScopeDefinition):
    """Tight MVP scope extending Phase 2 `MVPScopeDefinition` with non-goals and user journey."""

    mvp_objective: str = Field(..., min_length=1, max_length=1000)
    core_user_journey: list[str] = Field(default_factory=list)
    minimum_implementation_boundaries: list[str] = Field(default_factory=list)
    critical_dependencies: list[str] = Field(default_factory=list)
    explicit_non_goals: list[str] = Field(default_factory=list)

    @field_validator(
        "core_user_journey",
        "minimum_implementation_boundaries",
        "critical_dependencies",
        "explicit_non_goals",
    )
    @classmethod
    def _clean_scope_lists(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @model_validator(mode="after")
    def _validate_disjoint_scope(self) -> MVPScopePlan:
        in_norm = {item.casefold() for item in self.in_scope}
        excluded_norm = {
            item.casefold() for item in (*self.out_of_scope, *self.explicit_non_goals)
        }
        overlap = in_norm & excluded_norm
        if overlap:
            raise ValueError(
                "MVPScopePlan in_scope items cannot also appear in out_of_scope "
                f"or explicit_non_goals: {sorted(overlap)!r}."
            )
        return self


# ---------------------------------------------------------------------------
# E. Validation Experiments
# ---------------------------------------------------------------------------


class MVPValidationExperiment(ValidationExperiment):
    """Concrete experiment testing a high-risk startup assumption."""

    experiment_id: str = Field(..., min_length=1, max_length=96)
    experiment_type: ExperimentMethodType
    what_is_tested: str = Field(..., min_length=1, max_length=1000)
    required_resources: list[str] = Field(default_factory=list)
    success_criteria: str = Field(..., min_length=1, max_length=1000)
    failure_criteria: str = Field(..., min_length=1, max_length=1000)
    primary_metric_name: str = Field(..., min_length=1, max_length=200)
    limitations: list[str] = Field(default_factory=list)

    @field_validator("experiment_id")
    @classmethod
    def _validate_experiment_id(cls, value: str) -> str:
        return _validate_identifier(value, field_name="experiment_id")

    @field_validator("required_resources", "limitations")
    @classmethod
    def _clean_exp_lists(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)


# ---------------------------------------------------------------------------
# F. Success Metrics
# ---------------------------------------------------------------------------


class MVPSuccessMetric(StrategicMetric):
    """Measurable MVP metric enforcing honest separation of benchmarks vs hypotheses."""

    metric_id: str = Field(..., min_length=1, max_length=96)
    category: MetricCategory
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
    def _validate_rel_exp_id(cls, value: str | None) -> str | None:
        cleaned = _clean_opt_str(value)
        if cleaned is None:
            return None
        return _validate_identifier(cleaned, field_name="related_experiment_id")

    @field_validator("limitations")
    @classmethod
    def _clean_metric_limitations(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)

    @model_validator(mode="after")
    def _validate_target_honesty(self) -> MVPSuccessMetric:
        has_target = bool(self.target_threshold)
        has_digits = bool(self.target_threshold and _DIGIT_RE.search(self.target_threshold))

        if has_target and self.target_basis == "not_set":
            raise ValueError(
                "MVPSuccessMetric with a target_threshold must declare target_basis as "
                "'evidence_backed_benchmark' or 'proposed_experimental_threshold'."
            )
        if not has_target and self.target_basis != "not_set":
            raise ValueError(
                "MVPSuccessMetric without a target_threshold must use target_basis='not_set'."
            )
        if self.target_basis == "evidence_backed_benchmark":
            if not self.evidence_refs.has_any_reference:
                raise ValueError(
                    "evidence_backed_benchmark target_threshold requires supporting "
                    "canonical_source_ids or claim_ids in evidence_refs."
                )
        if self.target_basis == "proposed_experimental_threshold" and has_digits:
            if self.confidence == "high":
                raise ValueError(
                    "Proposed experimental numerical threshold cannot claim confidence='high'."
                )
        return self


# ---------------------------------------------------------------------------
# G. Dependencies
# ---------------------------------------------------------------------------


class MVPDependencyItem(StrategicFinding):
    """Categorized technical, operational, data, or regulatory MVP dependency."""

    dependency_id: str = Field(..., min_length=1, max_length=96)
    category: DependencyCategory
    title: str = Field(..., min_length=1, max_length=250)
    criticality: DependencyCriticality = "unknown"
    mitigation_or_workaround: str | None = Field(default=None, max_length=1000)
    limitations: list[str] = Field(default_factory=list)

    @field_validator("dependency_id")
    @classmethod
    def _validate_dependency_id(cls, value: str) -> str:
        return _validate_identifier(value, field_name="dependency_id")

    @field_validator("mitigation_or_workaround")
    @classmethod
    def _normalize_workaround(cls, value: str | None) -> str | None:
        return _clean_opt_str(value)

    @field_validator("limitations")
    @classmethod
    def _clean_dep_limitations(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)


# ---------------------------------------------------------------------------
# H. Diagnostics, Execution Metadata & Complete MVP Response
# ---------------------------------------------------------------------------


class MVPRejectedItemRecord(BaseModel):
    """Structured diagnostic capturing an MVP item rejected by grounding or rules."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    item_id: str | None = Field(default=None, max_length=96)
    section: str = Field(..., min_length=1, max_length=96)
    title_or_statement: str = Field(..., min_length=1, max_length=300)
    epistemic_type: str | None = Field(default=None, max_length=64)
    reason_codes: tuple[str, ...] = ()
    messages: tuple[str, ...] = ()


class MVPExecutionMetadata(BaseModel):
    """Safe, secret-free execution and grounding telemetry for MVP Recommendation."""

    model_config = ConfigDict(str_strip_whitespace=True)

    mode: MVPExecutionMode = "demo"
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
    rejected_items: list[MVPRejectedItemRecord] = Field(default_factory=list)
    grounding_issues: list[GroundingValidationIssue] = Field(default_factory=list)
    digest_truncation_notes: list[str] = Field(default_factory=list)
    error_code: str | None = Field(default=None, max_length=96)
    error_message: str | None = Field(default=None, max_length=500)
    prioritization_methodology: str = MVP_PRIORITIZATION_METHODOLOGY

    @model_validator(mode="after")
    def _validate_rejected_count(self) -> MVPExecutionMetadata:
        if self.rejected_items and self.rejected_items_count != len(self.rejected_items):
            raise ValueError("rejected_items_count must match len(rejected_items).")
        return self


class MVPRecommendationResponse(MVPRecommendationOutput):
    """Complete Phase 2 MVP Recommendation response extending `MVPRecommendationOutput`."""

    execution_status: MVPExecutionStatus = "succeeded"

    problem_solution: ProblemSolutionDefinition | None = None
    early_adopter_profile: EarlyAdopterProfile | None = None

    core_features: list[MVPFeatureSpec] = Field(default_factory=list)  # type: ignore[assignment]
    prioritized_roadmap: list[PrioritizedFeatureEntry] = Field(default_factory=list)
    mvp_scope: MVPScopePlan | None = None
    validation_experiments: list[MVPValidationExperiment] = Field(  # type: ignore[assignment]
        default_factory=list
    )
    success_metrics: list[MVPSuccessMetric] = Field(default_factory=list)  # type: ignore[assignment]
    dependencies: list[MVPDependencyItem] = Field(default_factory=list)  # type: ignore[assignment]
    execution_metadata: MVPExecutionMetadata = Field(
        default_factory=MVPExecutionMetadata
    )

    @property
    def must_have_features(self) -> tuple[MVPFeatureSpec, ...]:  # type: ignore[override]
        return tuple(f for f in self.core_features if f.priority == "must_have")

    @property
    def should_have_features(self) -> tuple[MVPFeatureSpec, ...]:
        return tuple(f for f in self.core_features if f.priority == "should_have")

    @property
    def could_have_features(self) -> tuple[MVPFeatureSpec, ...]:
        return tuple(f for f in self.core_features if f.priority == "could_have")

    @property
    def deferred_features(self) -> tuple[MVPFeatureSpec, ...]:
        return tuple(f for f in self.core_features if f.priority == "deferred")

    @property
    def optional_features(self) -> tuple[MVPFeatureSpec, ...]:  # type: ignore[override]
        return tuple(
            f
            for f in self.core_features
            if f.priority in ("should_have", "could_have", "deferred")
        )

    @model_validator(mode="after")
    def _validate_mvp_response_invariants(self) -> MVPRecommendationResponse:
        # 1. Unique feature_ids and valid non-cyclic dependencies.
        features_by_id: dict[str, MVPFeatureSpec] = {}
        for feat in self.core_features:
            if feat.feature_id in features_by_id:
                raise ValueError(f"Duplicate feature_id detected: {feat.feature_id!r}.")
            features_by_id[feat.feature_id] = feat

        for feat in self.core_features:
            for dep_id in feat.depends_on_feature_ids:
                if dep_id not in features_by_id:
                    raise ValueError(
                        f"Feature {feat.feature_id!r} references unknown dependency "
                        f"{dep_id!r}."
                    )

        # Cycle check via DFS.
        visiting: set[str] = set()
        visited: set[str] = set()

        def _dfs(fid: str) -> None:
            if fid in visiting:
                raise ValueError(f"Cyclic feature dependency detected involving {fid!r}.")
            if fid in visited:
                return
            visiting.add(fid)
            for dep in features_by_id[fid].depends_on_feature_ids:
                _dfs(dep)
            visiting.remove(fid)
            visited.add(fid)

        for fid in features_by_id:
            _dfs(fid)

        # 2. Prioritized roadmap integrity.
        seen_roadmap: set[str] = set()
        for expected_rank, entry in enumerate(self.prioritized_roadmap, start=1):
            if entry.rank != expected_rank:
                raise ValueError(
                    f"prioritized_roadmap ranks must be contiguous starting at 1; "
                    f"expected {expected_rank}, got {entry.rank}."
                )
            if entry.feature_id in seen_roadmap:
                raise ValueError(
                    f"Duplicate feature_id in prioritized_roadmap: {entry.feature_id!r}."
                )
            if entry.feature_id not in features_by_id:
                raise ValueError(
                    f"prioritized_roadmap references unknown feature_id: {entry.feature_id!r}."
                )
            seen_roadmap.add(entry.feature_id)

        # 3. Unique experiment_ids, metric_ids, dependency_ids, and metric->experiment links.
        exp_ids: set[str] = set()
        for exp in self.validation_experiments:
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

        dep_ids: set[str] = set()
        for dep in self.dependencies:
            if dep.dependency_id in dep_ids:
                raise ValueError(
                    f"Duplicate dependency_id detected: {dep.dependency_id!r}."
                )
            dep_ids.add(dep.dependency_id)

        # 4. Execution status vs analysis status consistency.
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


class _LLMProposedProblemSolution(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    problem_statement: str = Field(..., min_length=1, max_length=2000)
    target_user_segment: str = Field(..., min_length=1, max_length=500)
    existing_alternatives: list[str] = Field(default_factory=list)
    proposed_solution: str = Field(..., min_length=1, max_length=2000)
    solution_rationale: str = Field(..., min_length=1, max_length=2000)
    validation_status: Literal["unvalidated", "partially_evidenced"] = "unvalidated"
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    validation_method: str | None = Field(default=None, max_length=1000)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"


class _LLMProposedEarlyAdopter(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    segment_name: str = Field(..., min_length=1, max_length=250)
    user_characteristics: list[str] = Field(default_factory=list)
    unmet_need: str = Field(..., min_length=1, max_length=1500)
    why_target_first: str = Field(..., min_length=1, max_length=1500)
    adoption_barriers: list[str] = Field(default_factory=list)
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    validation_method: str | None = Field(default=None, max_length=1000)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"


class _LLMProposedFeature(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    feature_id: str = Field(..., min_length=1, max_length=96)
    name: str = Field(..., min_length=1, max_length=200)
    description: str = Field(..., min_length=1, max_length=1500)
    user_problem_addressed: str = Field(..., min_length=1, max_length=1000)
    priority: MVPFeaturePriority
    rationale: str = Field(..., min_length=1, max_length=1500)
    value_proposition_necessity: ValuePropNecessity = "supporting"
    hypothesis_test_importance: HypothesisTestImportance = "secondary"
    implementation_complexity: ImplementationComplexity = "unknown"
    depends_on_feature_ids: list[str] = Field(default_factory=list)
    technical_or_operational_dependencies: list[str] = Field(default_factory=list)
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"
    limitations: list[str] = Field(default_factory=list)

    @field_validator("priority", mode="before")
    @classmethod
    def _normalize_optional_alias(cls, value: object) -> object:
        if isinstance(value, str) and value.strip().lower() == "optional":
            return "could_have"
        return value


class _LLMProposedScope(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    mvp_objective: str = Field(..., min_length=1, max_length=1000)
    core_user_journey: list[str] = Field(default_factory=list)
    in_scope: list[str] = Field(default_factory=list)
    out_of_scope: list[str] = Field(default_factory=list)
    minimum_implementation_boundaries: list[str] = Field(default_factory=list)
    critical_dependencies: list[str] = Field(default_factory=list)
    explicit_non_goals: list[str] = Field(default_factory=list)
    scope_rationale: str | None = Field(default=None, max_length=1500)
    epistemic_type: StrategicEpistemicType = "strategic_recommendation"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"


class _LLMProposedExperiment(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    experiment_id: str = Field(..., min_length=1, max_length=96)
    name: str = Field(..., min_length=1, max_length=200)
    experiment_type: ExperimentMethodType
    hypothesis_tested: str = Field(..., min_length=1, max_length=1000)
    what_is_tested: str = Field(..., min_length=1, max_length=1000)
    method: str = Field(..., min_length=1, max_length=1500)
    target_audience: str | None = Field(default=None, max_length=500)
    required_resources: list[str] = Field(default_factory=list)
    success_criteria: str = Field(..., min_length=1, max_length=1000)
    failure_criteria: str = Field(..., min_length=1, max_length=1000)
    primary_metric_name: str = Field(..., min_length=1, max_length=200)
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
    category: MetricCategory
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


class _LLMProposedDependency(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    dependency_id: str = Field(..., min_length=1, max_length=96)
    category: DependencyCategory
    title: str = Field(..., min_length=1, max_length=250)
    statement: str = Field(..., min_length=1, max_length=2000)
    criticality: DependencyCriticality = "unknown"
    mitigation_or_workaround: str | None = Field(default=None, max_length=1000)
    epistemic_type: StrategicEpistemicType = "assumption_or_hypothesis"
    evidence_refs: StrategicEvidenceRef = Field(default_factory=StrategicEvidenceRef)
    reasoning_basis: str | None = Field(default=None, max_length=1500)
    supporting_assumptions: list[str] = Field(default_factory=list)
    validation_method: str | None = Field(default=None, max_length=1000)
    missing_information_needed: str | None = Field(default=None, max_length=1000)
    uncertainty_note: str | None = Field(default=None, max_length=1000)
    confidence: EvidenceConfidence = "low"
    limitations: list[str] = Field(default_factory=list)


class MVPRecommendationLLMOutput(BaseModel):
    """Structured JSON schema requested from `LLMFallbackService` before grounding."""

    model_config = ConfigDict(str_strip_whitespace=True)

    status: StrategicAnalysisStatus = "partial"
    summary: str | None = Field(default=None, max_length=3000)
    confidence: EvidenceConfidence = "low"
    problem_solution: _LLMProposedProblemSolution | None = None
    early_adopter_profile: _LLMProposedEarlyAdopter | None = None
    core_features: list[_LLMProposedFeature] = Field(default_factory=list)
    mvp_scope: _LLMProposedScope | None = None
    validation_experiments: list[_LLMProposedExperiment] = Field(default_factory=list)
    success_metrics: list[_LLMProposedMetric] = Field(default_factory=list)
    dependencies: list[_LLMProposedDependency] = Field(default_factory=list)
    assumptions: list[StrategicAssumption] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    available_research_domains: list[ResearchDomain] = Field(default_factory=list)
    missing_research_domains: list[ResearchDomain] = Field(default_factory=list)


__all__ = [
    "MVP_PRIORITIZATION_METHODOLOGY",
    "DependencyCategory",
    "DependencyCriticality",
    "EarlyAdopterProfile",
    "EvidenceConfidence",
    "ExperimentMethodType",
    "HypothesisTestImportance",
    "ImplementationComplexity",
    "MVPDependencyItem",
    "MVPExecutionMetadata",
    "MVPExecutionMode",
    "MVPExecutionStatus",
    "MVPFeaturePriority",
    "MVPFeatureSpec",
    "MVPRecommendationLLMOutput",
    "MVPRecommendationResponse",
    "MVPRejectedItemRecord",
    "MVPScopePlan",
    "MVPSuccessMetric",
    "MVPValidationExperiment",
    "MetricCategory",
    "PrioritizedFeatureEntry",
    "ProblemSolutionDefinition",
    "StrategicAnalysisStatus",
    "StrategicAssumption",
    "StrategicEpistemicType",
    "StrategicEvidenceRef",
    "TargetBasis",
    "ValuePropNecessity",
]
