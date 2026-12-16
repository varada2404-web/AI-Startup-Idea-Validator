"""Typed future-state and research-aggregation contracts for LangGraph orchestration.

This module defines Pydantic v2 models used in `OrchestrationGraphState`:

- `SharedInputContext`: normalized shared startup context produced before
  Phase 1 research. Unknown fields remain `None` rather than fabricated.
- `AggregatedResearchBundle` and supporting provenance, claim, numeric-fact,
  conflict, and execution-summary models populated deterministically at
  `research_join` by `app.graph.aggregator.aggregate_research_outputs`.
- Provisional Phase 2 strategic outputs (`ProvisionalSWOTOutput`,
  `ProvisionalMVPOutput`, `ProvisionalGTMOutput`), `ProvisionalStartupAdvisorOutput`,
  and `ProvisionalValidationReport`: forward-compatible, explicitly provisional
  contracts until each respective agent is implemented in later steps.

None of these contracts alter `OrchestrationResponse` or existing public API schemas.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.agents.market_analysis.schemas import (
    EvidenceReliability,
    ExtractedNumericFact,
    NumericMetricType,
)
from app.agents.orchestrator.schemas import AgentStatus
from app.agents.swot_risk.schemas import RiskItem

ContextSource = Literal["user", "heuristic", "llm", "demo"]
EvidenceSufficiencyLevel = Literal["unknown", "insufficient", "partial", "sufficient"]
ResearchAgentId = Literal["agent1", "agent2", "agent3"]
ResearchDomain = Literal["idea_research", "market_analysis", "competitor_analysis"]
DomainCoverage = Literal["full", "partial", "sources_only", "missing"]

ClaimEpistemicType = Literal[
    "source_attributed",
    "extracted_fact",
    "derived_estimate",
    "inference",
    "analytical_synthesis",
]
ClaimCategory = Literal[
    "market_size",
    "market_growth",
    "customer_segment",
    "customer_pain_point",
    "demand_signal",
    "market_trend",
    "industry_opportunity",
    "geographic_opportunity",
    "competitor_identity",
    "competitor_offering",
    "competitor_strength",
    "competitor_weakness",
    "competitor_official_website",
    "competitor_classification",
    "market_gap",
]
ConflictType = Literal[
    "numeric_divergence",
    "reported_discrepancy",
    "non_comparable_scope",
    "categorical_contradiction",
]
ConflictResolutionStatus = Literal["unresolved", "non_comparable"]


def _normalize_optional_str(value: str | None) -> str | None:
    """Strip whitespace and convert blank strings to None so unknowns stay None."""
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _validate_optional_finite(value: float | None) -> float | None:
    """Reject booleans, NaN, and +/-infinity on numeric metadata fields."""
    if value is None:
        return None
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError("Numeric values must be finite numbers.")
    return float(value)


def _floats_agree(left: float | None, right: float | None) -> bool:
    if left is None or right is None:
        return left is right
    return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-12)


class SharedInputContext(BaseModel):
    """Normalized startup context shared across research and strategic phases.

    Unknown fields must remain `None`; callers must never manufacture values.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    normalized_idea: str = Field(..., min_length=1, max_length=4000)
    problem_statement: str | None = Field(default=None, max_length=2000)
    target_geography: str = Field(..., min_length=1, max_length=120)
    target_customer: str | None = Field(default=None, max_length=300)
    industry_hypothesis: str | None = Field(default=None, max_length=160)
    business_model_hypothesis: str | None = Field(default=None, max_length=160)
    context_source: ContextSource = "user"

    @field_validator("normalized_idea", "target_geography")
    @classmethod
    def _reject_blank_required_fields(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must contain non-whitespace characters.")
        return cleaned

    @field_validator(
        "problem_statement",
        "target_customer",
        "industry_hypothesis",
        "business_model_hypothesis",
    )
    @classmethod
    def _normalize_unknowns(cls, value: str | None) -> str | None:
        return _normalize_optional_str(value)


class AgentExecutionSummary(BaseModel):
    """Per-agent execution, schema validity, and evidence availability summary.

    Explicitly separates execution outcome (`execution_status`), output presence
    (`has_output`), schema validity (`output_valid`), and evidence usability
    (`has_usable_evidence`).
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    agent: ResearchAgentId
    execution_status: AgentStatus
    has_output: bool
    output_valid: bool
    has_usable_evidence: bool
    agent_quality_status: str | None = Field(default=None, max_length=64)
    source_count: int = Field(default=0, ge=0)
    claim_count: int = Field(default=0, ge=0)
    numeric_fact_count: int = Field(default=0, ge=0)
    limitations: list[str] = Field(default_factory=list)
    error_codes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_usability_consistency(self) -> AgentExecutionSummary:
        if self.output_valid and not self.has_output:
            raise ValueError("output_valid cannot be True when has_output is False.")
        if self.has_usable_evidence and not self.output_valid:
            raise ValueError("has_usable_evidence cannot be True when output_valid is False.")
        if self.has_usable_evidence and self.source_count == 0 and self.claim_count == 0:
            raise ValueError("has_usable_evidence requires at least one source or claim.")
        return self


class SourceOriginRef(BaseModel):
    """Exact agent-specific origin record merged into a canonical source."""

    model_config = ConfigDict(str_strip_whitespace=True)

    agent: ResearchAgentId
    original_source_id: str = Field(..., min_length=1, max_length=128)
    original_url: str = Field(..., min_length=1, max_length=2048)
    queries: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)


class SourceSnippetRecord(BaseModel):
    """Verbatim retrieved excerpt retained without rewriting or merging."""

    model_config = ConfigDict(str_strip_whitespace=True)

    agent: ResearchAgentId
    original_source_id: str = Field(..., min_length=1, max_length=128)
    text: str = Field(..., min_length=1)
    is_truncated: bool = False


class CanonicalSourceRecord(BaseModel):
    """Canonical source entry linking back to all preserved agent origins and snippets."""

    model_config = ConfigDict(str_strip_whitespace=True)

    canonical_source_id: str = Field(..., min_length=1, max_length=64)
    canonical_url: str = Field(..., min_length=1, max_length=2048)
    url: str = Field(..., min_length=1, max_length=2048)
    title: str | None = Field(default=None, max_length=500)
    domain: str | None = Field(default=None, max_length=255)
    publisher: str | None = Field(default=None, max_length=200)
    published_date: str | None = Field(default=None, max_length=64)
    reliability: EvidenceReliability | None = None
    snippets: list[SourceSnippetRecord] = Field(default_factory=list)
    origins: list[SourceOriginRef] = Field(default_factory=list)
    duplicate_count: int = Field(default=0, ge=0)
    contributing_agents: list[str] = Field(default_factory=list)
    original_source_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_origin_accounting(self) -> CanonicalSourceRecord:
        if self.origins:
            expected_dups = max(0, len(self.origins) - 1)
            if self.duplicate_count != expected_dups:
                raise ValueError("duplicate_count must equal max(0, len(origins) - 1).")
            expected_ids = [f"{o.agent}:{o.original_source_id}" for o in self.origins]
            if self.original_source_ids and self.original_source_ids != expected_ids:
                raise ValueError(
                    "original_source_ids must match namespaced origins in order."
                )
            expected_agents = list(dict.fromkeys(o.agent for o in self.origins))
            if self.contributing_agents and self.contributing_agents != expected_agents:
                raise ValueError(
                    "contributing_agents must match unique origin agents in order."
                )
        return self


class CanonicalExcerptRef(BaseModel):
    """Verbatim source excerpt reference bound to both canonical and original provenance."""

    model_config = ConfigDict(str_strip_whitespace=True)

    canonical_source_id: str = Field(..., min_length=1, max_length=64)
    agent: ResearchAgentId
    original_source_id: str = Field(..., min_length=1, max_length=128)
    original_url: str = Field(..., min_length=1, max_length=2048)
    source_title: str | None = Field(default=None, max_length=500)
    excerpt: str = Field(..., min_length=1)


class CanonicalClaim(BaseModel):
    """Normalized research claim preserving exact epistemic grounding and provenance."""

    model_config = ConfigDict(str_strip_whitespace=True)

    claim_id: str = Field(..., min_length=1, max_length=64)
    text: str = Field(..., min_length=1, max_length=4000)
    category: ClaimCategory
    epistemic_type: ClaimEpistemicType
    originating_agents: list[ResearchAgentId] = Field(..., min_length=1)
    subject: str | None = Field(default=None, max_length=200)
    metric_type: NumericMetricType | None = None
    canonical_source_ids: list[str] = Field(default_factory=list)
    original_source_ids: list[str] = Field(default_factory=list)
    supporting_excerpts: list[CanonicalExcerptRef] = Field(default_factory=list)
    inference_basis: str | None = Field(default=None, max_length=1000)
    assumptions: list[str] = Field(default_factory=list)
    calculation: str | None = Field(default=None, max_length=1000)
    geography: str | None = Field(default=None, max_length=120)
    reporting_period: str | None = Field(default=None, max_length=64)
    numeric_value: float | None = None
    normalized_numeric_value: float | None = None
    unit: str | None = Field(default=None, max_length=64)
    currency: str | None = Field(default=None, max_length=16)

    @field_validator("numeric_value", "normalized_numeric_value")
    @classmethod
    def _validate_numeric_fields(cls, value: float | None) -> float | None:
        return _validate_optional_finite(value)

    @model_validator(mode="after")
    def _validate_epistemic_grounding(self) -> CanonicalClaim:
        if self.epistemic_type == "source_attributed":
            if not self.canonical_source_ids or not self.supporting_excerpts:
                raise ValueError(
                    "source_attributed claims require canonical_source_ids and supporting_excerpts."
                )
            if any(ref.excerpt != self.text for ref in self.supporting_excerpts):
                raise ValueError(
                    "source_attributed claim text must match each supporting excerpt verbatim."
                )
        elif self.epistemic_type == "extracted_fact":
            if not self.canonical_source_ids or not self.supporting_excerpts:
                raise ValueError(
                    "extracted_fact claims require canonical_source_ids and supporting_excerpts."
                )
        elif self.epistemic_type == "inference":
            if not self.canonical_source_ids or not self.supporting_excerpts:
                raise ValueError(
                    "inference claims require canonical_source_ids and supporting_excerpts."
                )
            if not (self.inference_basis or "").strip():
                raise ValueError("inference claims require a non-empty inference_basis.")
        elif self.epistemic_type == "analytical_synthesis":
            if not self.canonical_source_ids:
                raise ValueError("analytical_synthesis claims require canonical_source_ids.")
        elif self.epistemic_type == "derived_estimate":
            if self.numeric_value is not None and not self.canonical_source_ids:
                raise ValueError(
                    "populated derived_estimate claims require canonical_source_ids."
                )
        return self


class AggregatedNumericFact(BaseModel):
    """Numeric fact paired with canonical/original provenance and linked claim ID."""

    model_config = ConfigDict(str_strip_whitespace=True)

    canonical_source_id: str | None = Field(default=None, max_length=64)
    original_source_id: str | None = Field(default=None, max_length=128)
    originating_agent: str | None = Field(default=None, max_length=64)
    claim_id: str | None = Field(default=None, max_length=64)
    fact: ExtractedNumericFact


class ConflictingClaimPosition(BaseModel):
    """Single side of a numeric divergence or non-comparable scope record."""

    model_config = ConfigDict(str_strip_whitespace=True)

    claim_id: str | None = Field(default=None, max_length=64)
    agent: ResearchAgentId
    canonical_source_ids: list[str] = Field(default_factory=list)
    value: float | None = None
    normalized_value: float | None = None
    unit: str | None = Field(default=None, max_length=64)
    currency: str | None = Field(default=None, max_length=16)
    geography: str | None = Field(default=None, max_length=120)
    reporting_period: str | None = Field(default=None, max_length=64)
    excerpt: str | None = Field(default=None, max_length=1000)

    @field_validator("value", "normalized_value")
    @classmethod
    def _validate_position_numbers(cls, value: float | None) -> float | None:
        return _validate_optional_finite(value)


class ConflictingEvidenceRecord(BaseModel):
    """Explicit record of conflicting research claims or non-comparable scope estimates."""

    model_config = ConfigDict(str_strip_whitespace=True)

    conflict_id: str = Field(default="cnf_legacy", min_length=1, max_length=64)
    conflict_type: ConflictType = "reported_discrepancy"
    topic: str = Field(..., min_length=1, max_length=200)
    description: str = Field(..., min_length=1, max_length=1000)
    positions: list[ConflictingClaimPosition] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    agents_involved: list[str] = Field(default_factory=list)
    resolution_status: ConflictResolutionStatus = "unresolved"

    @model_validator(mode="after")
    def _validate_conflict_rules(self) -> ConflictingEvidenceRecord:
        if self.conflict_type == "non_comparable_scope":
            if self.resolution_status != "non_comparable":
                raise ValueError(
                    "non_comparable_scope conflicts must have resolution_status='non_comparable'."
                )
        elif self.conflict_type == "numeric_divergence":
            if self.resolution_status != "unresolved":
                raise ValueError(
                    "numeric_divergence conflicts must have resolution_status='unresolved'."
                )
            if len(self.positions) < 2:
                raise ValueError("numeric_divergence requires at least two positions.")
            distinct_sources = {
                sid for pos in self.positions for sid in pos.canonical_source_ids
            }
            if len(distinct_sources) < 2:
                raise ValueError(
                    "numeric_divergence requires at least two distinct canonical sources."
                )
            if any(not pos.geography or not pos.reporting_period for pos in self.positions):
                raise ValueError(
                    "numeric_divergence positions require explicit geography and reporting_period."
                )
        return self


class EvidenceQualitySummary(BaseModel):
    """High-level summary of evidence sufficiency, distinct from execution status."""

    model_config = ConfigDict(str_strip_whitespace=True)

    overall_sufficiency: EvidenceSufficiencyLevel = "unknown"
    total_canonical_sources: int = Field(default=0, ge=0)
    agent_evidence_notes: dict[str, str] = Field(default_factory=dict)


class AggregationSummary(BaseModel):
    """Execution partition, domain coverage, and usability summary for Phase 2."""

    model_config = ConfigDict(str_strip_whitespace=True)

    succeeded_agents: list[ResearchAgentId] = Field(default_factory=list)
    partial_agents: list[ResearchAgentId] = Field(default_factory=list)
    failed_agents: list[ResearchAgentId] = Field(default_factory=list)
    domain_coverage: dict[ResearchDomain, DomainCoverage] = Field(default_factory=dict)
    available_domains: list[ResearchDomain] = Field(default_factory=list)
    missing_domains: list[ResearchDomain] = Field(default_factory=list)
    total_canonical_sources: int = Field(default=0, ge=0)
    duplicate_sources_merged: int = Field(default=0, ge=0)
    total_claims: int = Field(default=0, ge=0)
    unresolved_conflicts_count: int = Field(default=0, ge=0)
    evidence_limitations: list[str] = Field(default_factory=list)
    usable_for_strategic_analysis: bool = False


class AggregatedResearchBundle(BaseModel):
    """Deterministic, provenance-preserving consolidation of Phase 1 research outputs."""

    model_config = ConfigDict(str_strip_whitespace=True)

    execution_summaries: list[AgentExecutionSummary] = Field(default_factory=list)
    canonical_sources: list[CanonicalSourceRecord] = Field(default_factory=list)
    original_source_ids: dict[str, list[str]] = Field(default_factory=dict)
    canonical_source_id_by_origin: dict[str, str] = Field(default_factory=dict)
    claims: list[CanonicalClaim] = Field(default_factory=list)
    numeric_facts: list[AggregatedNumericFact] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    research_gaps: list[str] = Field(default_factory=list)
    conflicting_evidence: list[ConflictingEvidenceRecord] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    evidence_quality_summary: EvidenceQualitySummary = Field(
        default_factory=EvidenceQualitySummary
    )
    research_statuses: dict[str, AgentStatus] = Field(default_factory=dict)
    summary: AggregationSummary = Field(default_factory=AggregationSummary)

    @model_validator(mode="after")
    def _validate_bundle_referential_integrity(self) -> AggregatedResearchBundle:
        source_by_id: dict[str, CanonicalSourceRecord] = {}
        for src in self.canonical_sources:
            if src.canonical_source_id in source_by_id:
                raise ValueError(f"Duplicate canonical_source_id: {src.canonical_source_id}")
            source_by_id[src.canonical_source_id] = src

        for origin_key, csrc_id in self.canonical_source_id_by_origin.items():
            if csrc_id not in source_by_id:
                raise ValueError(
                    f"canonical_source_id_by_origin[{origin_key!r}] references unknown "
                    f"source {csrc_id}."
                )

        if self.canonical_source_id_by_origin:
            for src in self.canonical_sources:
                for origin in src.origins:
                    origin_key = f"{origin.agent}:{origin.original_source_id}"
                    mapped = self.canonical_source_id_by_origin.get(origin_key)
                    if mapped != src.canonical_source_id:
                        raise ValueError(
                            f"Origin {origin_key!r} is not consistently mapped to "
                            f"{src.canonical_source_id}."
                        )

        claim_by_id: dict[str, CanonicalClaim] = {}
        for claim in self.claims:
            if claim.claim_id in claim_by_id:
                raise ValueError(f"Duplicate claim_id: {claim.claim_id}")
            claim_by_id[claim.claim_id] = claim
            for sid in claim.canonical_source_ids:
                if sid not in source_by_id:
                    raise ValueError(f"Claim {claim.claim_id} references unknown source {sid}.")
            for ref in claim.supporting_excerpts:
                if ref.canonical_source_id not in source_by_id:
                    raise ValueError(
                        f"Claim excerpt references unknown source {ref.canonical_source_id}."
                    )
                src = source_by_id[ref.canonical_source_id]
                if src.origins:
                    matching_origin = next(
                        (
                            o
                            for o in src.origins
                            if o.agent == ref.agent
                            and o.original_source_id == ref.original_source_id
                        ),
                        None,
                    )
                    if matching_origin is None:
                        raise ValueError(
                            f"Excerpt origin ({ref.agent}:{ref.original_source_id}) not found on "
                            f"source {ref.canonical_source_id}."
                        )
                    if matching_origin.original_url != ref.original_url:
                        raise ValueError(
                            f"Excerpt original_url does not match origin "
                            f"({ref.agent}:{ref.original_source_id})."
                        )

        for nf in self.numeric_facts:
            if nf.canonical_source_id and nf.canonical_source_id not in source_by_id:
                raise ValueError(
                    f"Numeric fact references unknown source {nf.canonical_source_id}."
                )
            if nf.claim_id is not None:
                linked = claim_by_id.get(nf.claim_id)
                if linked is None:
                    raise ValueError(f"Numeric fact references unknown claim {nf.claim_id}.")
                if linked.epistemic_type != "extracted_fact":
                    raise ValueError(
                        f"Numeric fact {nf.claim_id} must link to an extracted_fact claim."
                    )
                expected_period = nf.fact.forecast_period or (
                    str(nf.fact.year) if nf.fact.year is not None else None
                )
                if (
                    linked.metric_type != nf.fact.metric_type
                    or not _floats_agree(linked.numeric_value, nf.fact.value)
                    or not _floats_agree(
                        linked.normalized_numeric_value, nf.fact.normalized_value
                    )
                    or linked.unit != nf.fact.unit
                    or linked.currency != nf.fact.currency
                    or linked.geography != nf.fact.geography
                    or linked.reporting_period != expected_period
                    or linked.text != nf.fact.raw_excerpt
                ):
                    raise ValueError(
                        f"Numeric fact fields disagree with linked claim {nf.claim_id}."
                    )
            elif self.execution_summaries:
                raise ValueError(
                    "Aggregated numeric_facts require a linked extracted_fact claim_id."
                )

        for conflict in self.conflicting_evidence:
            for sid in conflict.source_ids:
                if sid not in source_by_id:
                    raise ValueError(
                        f"Conflict {conflict.conflict_id} references unknown source {sid}."
                    )
            for pos in conflict.positions:
                for sid in pos.canonical_source_ids:
                    if sid not in source_by_id:
                        raise ValueError(
                            f"Conflict position references unknown source {sid}."
                        )
                if pos.claim_id is not None:
                    linked_claim = claim_by_id.get(pos.claim_id)
                    if linked_claim is None:
                        raise ValueError(
                            f"Conflict {conflict.conflict_id} references unknown claim "
                            f"{pos.claim_id}."
                        )
                    if (
                        not _floats_agree(pos.value, linked_claim.numeric_value)
                        or not _floats_agree(
                            pos.normalized_value, linked_claim.normalized_numeric_value
                        )
                        or pos.unit != linked_claim.unit
                        or pos.currency != linked_claim.currency
                        or pos.geography != linked_claim.geography
                        or pos.reporting_period != linked_claim.reporting_period
                    ):
                        raise ValueError(
                            f"Conflict position disagrees with linked claim {pos.claim_id}."
                        )

        if self.execution_summaries:
            summary_agents = [s.agent for s in self.execution_summaries]
            if len(summary_agents) != 3 or set(summary_agents) != {"agent1", "agent2", "agent3"}:
                raise ValueError(
                    "execution_summaries must contain agent1, agent2, and agent3 exactly once."
                )
            partition = (
                list(self.summary.succeeded_agents)
                + list(self.summary.partial_agents)
                + list(self.summary.failed_agents)
            )
            if len(partition) != 3 or set(partition) != {"agent1", "agent2", "agent3"}:
                raise ValueError(
                    "succeeded_agents, partial_agents, and failed_agents must form an exact "
                    "disjoint partition of agent1, agent2, and agent3."
                )
            all_domains = {"idea_research", "market_analysis", "competitor_analysis"}
            if set(self.summary.domain_coverage.keys()) != all_domains:
                raise ValueError("summary.domain_coverage must include all three research domains.")
            avail_set = set(self.summary.available_domains)
            miss_set = set(self.summary.missing_domains)
            if (
                len(avail_set) != len(self.summary.available_domains)
                or len(miss_set) != len(self.summary.missing_domains)
                or not avail_set.isdisjoint(miss_set)
                or (avail_set | miss_set) != all_domains
            ):
                raise ValueError(
                    "summary.available_domains and summary.missing_domains must partition "
                    "the three research domains."
                )
            for domain, cov in self.summary.domain_coverage.items():
                if cov == "missing" and domain not in miss_set:
                    raise ValueError(f"Missing domain {domain!r} must be in missing_domains.")
                if cov != "missing" and domain not in avail_set:
                    raise ValueError(f"Available domain {domain!r} must be in available_domains.")
            if self.summary.total_canonical_sources != len(self.canonical_sources):
                raise ValueError(
                    "summary.total_canonical_sources must equal len(canonical_sources)."
                )
            if self.summary.total_claims != len(self.claims):
                raise ValueError("summary.total_claims must equal len(claims).")
            unresolved = sum(
                1 for c in self.conflicting_evidence if c.resolution_status == "unresolved"
            )
            if self.summary.unresolved_conflicts_count != unresolved:
                raise ValueError(
                    "summary.unresolved_conflicts_count must equal count of unresolved conflicts."
                )

        return self


# ---------------------------------------------------------------------------
# PROVISIONAL Phase 2 Strategic Analysis, Advisor & Validation Report Contracts
# These schemas are intentionally minimal forward-compatible placeholders and
# may evolve when each respective agent is designed and implemented.
# ---------------------------------------------------------------------------


class ProvisionalSWOTOutput(BaseModel):
    """PROVISIONAL contract for Phase 2 SWOT & Risk Analysis output.

    Aligned with existing `SWOTReport` fields while reserving provenance and
    limitation slots for evidence-backed strategic analysis.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    idea: str = Field(default="", max_length=4000)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    opportunities: list[str] = Field(default_factory=list)
    threats: list[str] = Field(default_factory=list)
    risks: list[RiskItem] = Field(default_factory=list)
    summary: str = Field(default="")
    evidence_ids: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class ProvisionalMVPOutput(BaseModel):
    """PROVISIONAL contract for Phase 2 MVP Recommendation output."""

    model_config = ConfigDict(str_strip_whitespace=True)

    summary: str = Field(default="")
    core_features: list[str] = Field(default_factory=list)
    excluded_scope: list[str] = Field(default_factory=list)
    validation_experiments: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class ProvisionalGTMOutput(BaseModel):
    """PROVISIONAL contract for Phase 2 Go-to-Market Strategy output."""

    model_config = ConfigDict(str_strip_whitespace=True)

    summary: str = Field(default="")
    target_segments: list[str] = Field(default_factory=list)
    acquisition_channels: list[str] = Field(default_factory=list)
    positioning_notes: list[str] = Field(default_factory=list)
    launch_milestones: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class ProvisionalStartupAdvisorOutput(BaseModel):
    """PROVISIONAL contract for Startup Advisor synthesis output."""

    model_config = ConfigDict(str_strip_whitespace=True)

    executive_guidance: str = Field(default="")
    prioritized_actions: list[str] = Field(default_factory=list)
    key_risks_to_resolve: list[str] = Field(default_factory=list)
    go_no_go_considerations: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class ProvisionalValidationReport(BaseModel):
    """PROVISIONAL contract for the consolidated final Validation Report."""

    model_config = ConfigDict(str_strip_whitespace=True)

    run_id: str | None = Field(default=None, max_length=128)
    executive_summary: str = Field(default="")
    sections: dict[str, str] = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    agent_statuses: dict[str, AgentStatus] = Field(default_factory=dict)
