"""Deterministic evidence-grounding and validation utilities for Phase 2 strategic agents.

All utilities in this module are pure, deterministic, and LLM-free:
- Never call an LLM or external search provider.
- Never mutate `Phase2ResearchInput`, `AggregatedResearchBundle`, or strategic outputs.
- Enforce referential integrity against `AggregatedResearchBundle`, epistemic
  classification invariants, provenance consistency, and partial/no-evidence
  honesty without applying arbitrary minimum source counts.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.agents.market_analysis.schemas import EvidenceReliability
from app.agents.orchestrator.schemas import AgentStatus, StartupSubmission
from app.graph.context import prepare_shared_input_context
from app.graph.contracts import (
    AggregatedResearchBundle,
    CanonicalClaim,
    CanonicalSourceRecord,
    ResearchAgentId,
    ResearchDomain,
    SharedInputContext,
)
from app.graph.phase2_contracts import (
    GTMStrategyOutput,
    MVPRecommendationOutput,
    Phase2ReadinessLevel,
    Phase2ResearchInput,
    Phase2ResearchReadiness,
    StrategicAgentType,
    StrategicEpistemicType,
    StrategicEvidenceRef,
    StrategicOutputUnion,
    SWOTRiskOutput,
)

OutputModelT = TypeVar(
    "OutputModelT",
    SWOTRiskOutput,
    MVPRecommendationOutput,
    GTMStrategyOutput,
)

IssueSeverity = Literal["error", "warning"]

_VALID_EPISTEMIC_TYPES: frozenset[str] = frozenset(
    {
        "evidence_backed",
        "analytical_inference",
        "strategic_recommendation",
        "assumption_or_hypothesis",
        "insufficient_evidence",
    }
)
_ORIGIN_KEY_RE = re.compile(r"^agent[123]:\S+$")
_INTERNAL_WHITESPACE_RE = re.compile(r"\s")
_LOW_RELIABILITY_LEVELS = frozenset(
    {
        EvidenceReliability.UNVERIFIED,
        EvidenceReliability.CUSTOMER_SIGNAL,
    }
)


class GroundingValidationIssue(BaseModel):
    """Structured deterministic validation error or warning for a strategic output."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    severity: IssueSeverity
    code: str = Field(..., min_length=1, max_length=96)
    path: str = Field(..., min_length=1, max_length=256)
    message: str = Field(..., min_length=1, max_length=1000)
    invalid_ids: tuple[str, ...] = ()


class ResolvedEvidenceProvenance(BaseModel):
    """Read-only lookup result resolving strategic IDs against `AggregatedResearchBundle`."""

    model_config = ConfigDict(frozen=True)

    canonical_sources: tuple[CanonicalSourceRecord, ...] = ()
    claims: tuple[CanonicalClaim, ...] = ()
    contributing_agents: tuple[str, ...] = ()
    unknown_canonical_source_ids: tuple[str, ...] = ()
    unknown_claim_ids: tuple[str, ...] = ()
    unknown_original_source_ids: tuple[str, ...] = ()


class GroundingValidationReport(BaseModel):
    """Deterministic validation outcome for a Phase 2 strategic agent output."""

    model_config = ConfigDict(frozen=True)

    is_valid: bool
    agent_type: StrategicAgentType
    issues: tuple[GroundingValidationIssue, ...] = ()
    referenced_canonical_source_ids: tuple[str, ...] = ()
    referenced_claim_ids: tuple[str, ...] = ()
    referenced_original_source_ids: tuple[str, ...] = ()
    unknown_canonical_source_ids: tuple[str, ...] = ()
    unknown_claim_ids: tuple[str, ...] = ()
    unknown_original_source_ids: tuple[str, ...] = ()
    epistemic_counts: dict[StrategicEpistemicType, int] = Field(default_factory=dict)
    total_items_checked: int = Field(default=0, ge=0)
    preserved_limitations_count: int = Field(default=0, ge=0)

    @property
    def errors(self) -> tuple[GroundingValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "error")

    @property
    def warnings(self) -> tuple[GroundingValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "warning")


# ---------------------------------------------------------------------------
# Phase 2 Readiness & Shared Input Construction
# ---------------------------------------------------------------------------


def _dedupe_preserve_order(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in values:
        cleaned = raw.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            ordered.append(cleaned)
    return tuple(ordered)


def _infer_agent_type(
    model_or_cls: StrategicOutputUnion | type[StrategicOutputUnion],
) -> StrategicAgentType:
    target = model_or_cls if isinstance(model_or_cls, type) else type(model_or_cls)
    if issubclass(target, SWOTRiskOutput):
        return "swot_risk"
    if issubclass(target, MVPRecommendationOutput):
        return "mvp_recommendation"
    if issubclass(target, GTMStrategyOutput):
        return "gtm_strategy"
    raise TypeError(f"Unsupported strategic output type: {target!r}.")


def assess_phase2_research_readiness(
    bundle: AggregatedResearchBundle,
) -> Phase2ResearchReadiness:
    """Assess Phase 1 research readiness without applying arbitrary source-count thresholds.

    Separates:
    - Execution success (`succeeded_agents`, `partial_agents`, `failed_agents`)
    - Output validity (`valid_output_agents`)
    - Evidence availability (`usable_evidence_agents`, `domain_coverage`)
    - Evidence quality (`overall_evidence_sufficiency`, low/unrated reliability counts)
    - Strategic usability (`usable_for_strategic_analysis`, `can_run_strategic_analysis`)
    """
    summary = bundle.summary
    summaries = bundle.execution_summaries

    valid_output_agents: tuple[ResearchAgentId, ...] = tuple(
        s.agent for s in summaries if s.output_valid
    )
    usable_evidence_agents: tuple[ResearchAgentId, ...] = tuple(
        s.agent for s in summaries if s.has_usable_evidence
    )
    failed_with_partial: tuple[ResearchAgentId, ...] = tuple(
        s.agent
        for s in summaries
        if s.execution_status != AgentStatus.SUCCEEDED and s.has_usable_evidence
    )

    low_rel = sum(
        1 for src in bundle.canonical_sources if src.reliability in _LOW_RELIABILITY_LEVELS
    )
    unrated_rel = sum(
        1 for src in bundle.canonical_sources if src.reliability is None
    )

    # Determine usability conservatively: preserve first, evaluate second.
    if summaries:
        usable = summary.usable_for_strategic_analysis
    else:
        # Backward-compatible fallback for manually constructed minimal bundles
        # without execution_summaries.
        usable = bool(
            summary.usable_for_strategic_analysis
            or bundle.canonical_sources
            or bundle.claims
        )

    total_sources = len(bundle.canonical_sources)
    total_claims = len(bundle.claims)
    overall_sufficiency = bundle.evidence_quality_summary.overall_sufficiency
    all_low_or_unrated = total_sources > 0 and (low_rel + unrated_rel == total_sources)

    readiness_level: Phase2ReadinessLevel
    if not usable:
        readiness_level = "no_usable_evidence"
    elif summary.missing_domains or summary.failed_agents:
        readiness_level = "partial_coverage"
    elif (
        overall_sufficiency in ("insufficient", "partial", "unknown")
        or total_claims == 0
        or all_low_or_unrated
        or summary.unresolved_conflicts_count > 0
    ):
        readiness_level = "limited_evidence"
    else:
        readiness_level = "full_coverage"

    required_limitations: list[str] = list(bundle.limitations)
    if not usable:
        required_limitations.append(
            "No usable Phase 1 research evidence is available; strategic conclusions "
            "must not be fabricated."
        )
    if summary.missing_domains:
        missing_str = ", ".join(summary.missing_domains)
        required_limitations.append(
            f"Missing Phase 1 research coverage for domain(s): {missing_str}."
        )
    if failed_with_partial:
        agents_str = ", ".join(failed_with_partial)
        required_limitations.append(
            f"Partial evidence preserved from non-succeeding research agent(s): {agents_str}."
        )
    if summary.unresolved_conflicts_count > 0:
        required_limitations.append(
            f"{summary.unresolved_conflicts_count} unresolved numeric research conflict(s) "
            "require cautious interpretation."
        )
    if usable and low_rel > 0 and low_rel == total_sources:
        required_limitations.append(
            "All retained sources carry low or unverified reliability classifications."
        )

    return Phase2ResearchReadiness(
        readiness_level=readiness_level,
        can_run_strategic_analysis=usable,
        overall_evidence_sufficiency=overall_sufficiency,
        usable_for_strategic_analysis=usable,
        succeeded_agents=tuple(summary.succeeded_agents),
        partial_agents=tuple(summary.partial_agents),
        failed_agents=tuple(summary.failed_agents),
        failed_agents_with_partial_evidence=failed_with_partial,
        valid_output_agents=valid_output_agents,
        usable_evidence_agents=usable_evidence_agents,
        domain_coverage=dict(summary.domain_coverage),
        available_domains=tuple(summary.available_domains),
        missing_domains=tuple(summary.missing_domains),
        total_canonical_sources=total_sources,
        total_claims=total_claims,
        total_numeric_facts=len(bundle.numeric_facts),
        unresolved_conflicts_count=summary.unresolved_conflicts_count,
        low_reliability_source_count=low_rel,
        unrated_reliability_source_count=unrated_rel,
        required_limitations=_dedupe_preserve_order(required_limitations),
    )


def build_phase2_research_input(
    *,
    submission: StartupSubmission,
    aggregated_research: AggregatedResearchBundle,
    shared_context: SharedInputContext | None = None,
) -> Phase2ResearchInput:
    """Construct an immutable `Phase2ResearchInput` without mutating or copying evidence."""
    resolved_context = (
        shared_context
        if shared_context is not None
        else prepare_shared_input_context(submission)
    )
    readiness = assess_phase2_research_readiness(aggregated_research)
    return Phase2ResearchInput(
        submission=submission,
        shared_context=resolved_context,
        aggregated_research=aggregated_research,
        readiness=readiness,
    )


# ---------------------------------------------------------------------------
# Provenance Lookup & Reference Validation
# ---------------------------------------------------------------------------


def _extract_bundle_and_readiness(
    research_input: Phase2ResearchInput | AggregatedResearchBundle,
) -> tuple[AggregatedResearchBundle, Phase2ResearchReadiness]:
    if isinstance(research_input, Phase2ResearchInput):
        return research_input.aggregated_research, research_input.readiness
    if isinstance(research_input, AggregatedResearchBundle):
        return research_input, assess_phase2_research_readiness(research_input)
    raise TypeError(
        "research_input must be a Phase2ResearchInput or AggregatedResearchBundle."
    )


def _index_bundle(
    bundle: AggregatedResearchBundle,
) -> tuple[dict[str, CanonicalSourceRecord], dict[str, CanonicalClaim], dict[str, str]]:
    sources_by_id = {src.canonical_source_id: src for src in bundle.canonical_sources}
    claims_by_id = {claim.claim_id: claim for claim in bundle.claims}
    origin_map = dict(bundle.canonical_source_id_by_origin)
    if not origin_map:
        for src in bundle.canonical_sources:
            for origin in src.origins:
                origin_map[f"{origin.agent}:{origin.original_source_id}"] = (
                    src.canonical_source_id
                )
            for orig_key in src.original_source_ids:
                origin_map.setdefault(orig_key, src.canonical_source_id)
    return sources_by_id, claims_by_id, origin_map


def resolve_evidence_provenance(
    refs: StrategicEvidenceRef,
    research_input: Phase2ResearchInput | AggregatedResearchBundle,
) -> ResolvedEvidenceProvenance:
    """Resolve strategic evidence IDs to Phase 1 records without mutating inputs."""
    bundle, _ = _extract_bundle_and_readiness(research_input)
    sources_by_id, claims_by_id, origin_map = _index_bundle(bundle)

    matched_source_ids: list[str] = []
    seen_sources: set[str] = set()
    unknown_sources: list[str] = []

    for sid in refs.canonical_source_ids:
        if sid in sources_by_id:
            if sid not in seen_sources:
                seen_sources.add(sid)
                matched_source_ids.append(sid)
        else:
            unknown_sources.append(sid)

    matched_claims: list[CanonicalClaim] = []
    unknown_claims: list[str] = []
    for cid in refs.claim_ids:
        claim = claims_by_id.get(cid)
        if claim is not None:
            matched_claims.append(claim)
            for sid in claim.canonical_source_ids:
                if sid in sources_by_id and sid not in seen_sources:
                    seen_sources.add(sid)
                    matched_source_ids.append(sid)
        else:
            unknown_claims.append(cid)

    unknown_origins: list[str] = []
    for orig in refs.original_source_ids:
        mapped = origin_map.get(orig)
        if mapped is None or mapped not in sources_by_id:
            unknown_origins.append(orig)
        elif mapped not in seen_sources:
            seen_sources.add(mapped)
            matched_source_ids.append(mapped)

    matched_sources = tuple(sources_by_id[sid] for sid in matched_source_ids)
    agents: list[str] = []
    seen_agents: set[str] = set()
    for src in matched_sources:
        for agent in src.contributing_agents:
            if agent not in seen_agents:
                seen_agents.add(agent)
                agents.append(agent)
    for claim in matched_claims:
        for agent in claim.originating_agents:
            if agent not in seen_agents:
                seen_agents.add(agent)
                agents.append(agent)

    return ResolvedEvidenceProvenance(
        canonical_sources=matched_sources,
        claims=tuple(matched_claims),
        contributing_agents=tuple(agents),
        unknown_canonical_source_ids=tuple(sorted(set(unknown_sources))),
        unknown_claim_ids=tuple(sorted(set(unknown_claims))),
        unknown_original_source_ids=tuple(sorted(set(unknown_origins))),
    )


def _is_malformed_id(value: object) -> bool:
    if not isinstance(value, str):
        return True
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 160:
        return True
    return bool(_INTERNAL_WHITESPACE_RE.search(cleaned))


def validate_evidence_refs(
    refs: StrategicEvidenceRef,
    research_input: Phase2ResearchInput | AggregatedResearchBundle,
    *,
    path: str = "evidence_refs",
    epistemic_type: StrategicEpistemicType | None = None,
) -> list[GroundingValidationIssue]:
    """Validate evidence reference IDs, provenance consistency, and epistemic compatibility."""
    bundle, _ = _extract_bundle_and_readiness(research_input)
    sources_by_id, claims_by_id, origin_map = _index_bundle(bundle)
    return _validate_evidence_refs_indexed(
        refs=refs,
        sources_by_id=sources_by_id,
        claims_by_id=claims_by_id,
        origin_map=origin_map,
        path=path,
        epistemic_type=epistemic_type,
    )


def _validate_evidence_refs_indexed(
    *,
    refs: object,
    sources_by_id: dict[str, CanonicalSourceRecord],
    claims_by_id: dict[str, CanonicalClaim],
    origin_map: dict[str, str],
    path: str,
    epistemic_type: str | None,
) -> list[GroundingValidationIssue]:
    issues: list[GroundingValidationIssue] = []
    if not isinstance(refs, StrategicEvidenceRef):
        issues.append(
            GroundingValidationIssue(
                severity="error",
                code="malformed_evidence_reference",
                path=path,
                message="evidence_refs must be a valid StrategicEvidenceRef instance.",
            )
        )
        return issues

    malformed_csrc = [sid for sid in refs.canonical_source_ids if _is_malformed_id(sid)]
    malformed_claims = [cid for cid in refs.claim_ids if _is_malformed_id(cid)]
    malformed_orig = [
        oid
        for oid in refs.original_source_ids
        if _is_malformed_id(oid) or not _ORIGIN_KEY_RE.match(oid)
    ]
    if malformed_csrc:
        issues.append(
            GroundingValidationIssue(
                severity="error",
                code="malformed_evidence_reference",
                path=f"{path}.canonical_source_ids",
                message="One or more canonical_source_ids are malformed.",
                invalid_ids=tuple(str(x) for x in malformed_csrc),
            )
        )
    if malformed_claims:
        issues.append(
            GroundingValidationIssue(
                severity="error",
                code="malformed_evidence_reference",
                path=f"{path}.claim_ids",
                message="One or more claim_ids are malformed.",
                invalid_ids=tuple(str(x) for x in malformed_claims),
            )
        )
    if malformed_orig:
        issues.append(
            GroundingValidationIssue(
                severity="error",
                code="malformed_evidence_reference",
                path=f"{path}.original_source_ids",
                message=(
                    "original_source_ids must use namespaced 'agent1:<id>', "
                    "'agent2:<id>', or 'agent3:<id>' identifiers."
                ),
                invalid_ids=tuple(str(x) for x in malformed_orig),
            )
        )

    unknown_csrc = sorted(
        {
            sid
            for sid in refs.canonical_source_ids
            if not _is_malformed_id(sid) and sid not in sources_by_id
        }
    )
    if unknown_csrc:
        issues.append(
            GroundingValidationIssue(
                severity="error",
                code="unknown_canonical_source_id",
                path=f"{path}.canonical_source_ids",
                message=(
                    "Referenced canonical_source_id(s) do not exist in aggregated_research."
                ),
                invalid_ids=tuple(unknown_csrc),
            )
        )

    unknown_claims = sorted(
        {
            cid
            for cid in refs.claim_ids
            if not _is_malformed_id(cid) and cid not in claims_by_id
        }
    )
    if unknown_claims:
        issues.append(
            GroundingValidationIssue(
                severity="error",
                code="unknown_claim_id",
                path=f"{path}.claim_ids",
                message="Referenced claim_id(s) do not exist in aggregated_research.",
                invalid_ids=tuple(unknown_claims),
            )
        )

    valid_orig = [
        oid
        for oid in refs.original_source_ids
        if not _is_malformed_id(oid) and _ORIGIN_KEY_RE.match(oid)
    ]
    unknown_orig = sorted({oid for oid in valid_orig if oid not in origin_map})
    if unknown_orig:
        issues.append(
            GroundingValidationIssue(
                severity="error",
                code="unknown_original_source_id",
                path=f"{path}.original_source_ids",
                message=(
                    "Referenced original_source_id(s) do not exist in aggregated_research."
                ),
                invalid_ids=tuple(unknown_orig),
            )
        )

    # Provenance consistency: when both original_source_ids and canonical_source_ids
    # are supplied, each known original source must map to a cited canonical source.
    if refs.canonical_source_ids and valid_orig:
        cited_csrc_set = set(refs.canonical_source_ids)
        mismatched_orig = sorted(
            {
                oid
                for oid in valid_orig
                if oid in origin_map and origin_map[oid] not in cited_csrc_set
            }
        )
        if mismatched_orig:
            issues.append(
                GroundingValidationIssue(
                    severity="error",
                    code="inconsistent_origin_provenance",
                    path=f"{path}.original_source_ids",
                    message=(
                        "Referenced original_source_id(s) do not map to the cited "
                        "canonical_source_ids."
                    ),
                    invalid_ids=tuple(mismatched_orig),
                )
            )

    # Epistemic compatibility: prevent upgrading Phase 1 inferences into direct
    # evidence_backed facts when no canonical source or direct fact/quote is cited.
    if epistemic_type == "evidence_backed":
        valid_csrc = [sid for sid in refs.canonical_source_ids if sid in sources_by_id]
        valid_claims = [claims_by_id[cid] for cid in refs.claim_ids if cid in claims_by_id]
        if not valid_csrc and valid_claims:
            claim_types = {c.epistemic_type for c in valid_claims}
            if claim_types == {"inference"}:
                issues.append(
                    GroundingValidationIssue(
                        severity="error",
                        code="epistemic_upgrade_violation",
                        path=path,
                        message=(
                            "An evidence_backed finding cannot rely solely on Phase 1 "
                            "inference claims without direct source or fact attribution; "
                            "classify it as analytical_inference instead."
                        ),
                        invalid_ids=tuple(sorted(c.claim_id for c in valid_claims)),
                    )
                )
            elif claim_types.issubset({"derived_estimate", "analytical_synthesis"}):
                issues.append(
                    GroundingValidationIssue(
                        severity="warning",
                        code="derived_or_synthesis_cited_as_direct_evidence",
                        path=path,
                        message=(
                            "evidence_backed finding cites only derived_estimate or "
                            "analytical_synthesis claims; verify direct source provenance "
                            "or classify as analytical_inference."
                        ),
                        invalid_ids=tuple(sorted(c.claim_id for c in valid_claims)),
                    )
                )

    return issues


# ---------------------------------------------------------------------------
# Item-Level & Full-Output Deterministic Validation
# ---------------------------------------------------------------------------


def _validate_grounded_item(
    *,
    item: object,
    path: str,
    sources_by_id: dict[str, CanonicalSourceRecord],
    claims_by_id: dict[str, CanonicalClaim],
    origin_map: dict[str, str],
    usable_evidence: bool,
    epistemic_counts: dict[StrategicEpistemicType, int],
    all_csrc: set[str],
    all_claims: set[str],
    all_orig: set[str],
    unknown_csrc: set[str],
    unknown_claims: set[str],
    unknown_orig: set[str],
) -> list[GroundingValidationIssue]:
    issues: list[GroundingValidationIssue] = []

    epistemic_type = getattr(item, "epistemic_type", None)
    refs = getattr(item, "evidence_refs", None)
    reasoning_basis = getattr(item, "reasoning_basis", None)
    supporting_assumptions = getattr(item, "supporting_assumptions", []) or []
    missing_info_needed = getattr(item, "missing_information_needed", None)
    uncertainty_note = getattr(item, "uncertainty_note", None)
    confidence = getattr(item, "confidence", None)

    if epistemic_type not in _VALID_EPISTEMIC_TYPES:
        issues.append(
            GroundingValidationIssue(
                severity="error",
                code="invalid_epistemic_type",
                path=f"{path}.epistemic_type",
                message=f"Unsupported epistemic_type: {epistemic_type!r}.",
            )
        )
        return issues

    typed_epistemic: StrategicEpistemicType = epistemic_type  # type: ignore[assignment]
    epistemic_counts[typed_epistemic] = epistemic_counts.get(typed_epistemic, 0) + 1

    # Re-enforce epistemic invariants deterministically (protects against model_construct bypass).
    has_evidence = isinstance(refs, StrategicEvidenceRef) and refs.has_any_reference
    has_assumptions = bool(
        isinstance(supporting_assumptions, list)
        and any(isinstance(a, str) and a.strip() for a in supporting_assumptions)
    )

    if typed_epistemic == "evidence_backed":
        if not has_evidence:
            issues.append(
                GroundingValidationIssue(
                    severity="error",
                    code="missing_evidence_reference",
                    path=f"{path}.evidence_refs",
                    message=(
                        "evidence_backed finding requires at least one canonical_source_id "
                        "or claim_id."
                    ),
                )
            )
        if confidence == "insufficient":
            issues.append(
                GroundingValidationIssue(
                    severity="error",
                    code="inconsistent_confidence",
                    path=f"{path}.confidence",
                    message="evidence_backed finding cannot have confidence='insufficient'.",
                )
            )
    elif typed_epistemic == "analytical_inference":
        if not has_evidence:
            issues.append(
                GroundingValidationIssue(
                    severity="error",
                    code="missing_evidence_reference",
                    path=f"{path}.evidence_refs",
                    message=(
                        "analytical_inference requires at least one supporting "
                        "canonical_source_id or claim_id."
                    ),
                )
            )
        if not isinstance(reasoning_basis, str) or not reasoning_basis.strip():
            issues.append(
                GroundingValidationIssue(
                    severity="error",
                    code="missing_reasoning_basis",
                    path=f"{path}.reasoning_basis",
                    message="analytical_inference requires a non-empty reasoning_basis.",
                )
            )
        if confidence == "insufficient":
            issues.append(
                GroundingValidationIssue(
                    severity="error",
                    code="inconsistent_confidence",
                    path=f"{path}.confidence",
                    message=(
                        "analytical_inference cannot have confidence='insufficient'."
                    ),
                )
            )
    elif typed_epistemic == "strategic_recommendation":
        if not has_evidence and not has_assumptions:
            issues.append(
                GroundingValidationIssue(
                    severity="error",
                    code="ungrounded_recommendation",
                    path=path,
                    message=(
                        "strategic_recommendation requires supporting evidence_refs or "
                        "explicit supporting_assumptions."
                    ),
                )
            )
        if not has_evidence:
            if confidence == "high":
                issues.append(
                    GroundingValidationIssue(
                        severity="error",
                        code="overconfident_assumption_recommendation",
                        path=f"{path}.confidence",
                        message=(
                            "Assumption-only strategic_recommendation cannot claim "
                            "confidence='high'."
                        ),
                    )
                )
            if not isinstance(uncertainty_note, str) or not uncertainty_note.strip():
                issues.append(
                    GroundingValidationIssue(
                        severity="error",
                        code="missing_uncertainty_note",
                        path=f"{path}.uncertainty_note",
                        message=(
                            "Assumption-only strategic_recommendation requires a non-empty "
                            "uncertainty_note."
                        ),
                    )
                )
    elif typed_epistemic == "assumption_or_hypothesis":
        if confidence == "high":
            issues.append(
                GroundingValidationIssue(
                    severity="error",
                    code="overconfident_assumption",
                    path=f"{path}.confidence",
                    message="Unvalidated assumption_or_hypothesis cannot claim confidence='high'.",
                )
            )
    elif typed_epistemic == "insufficient_evidence":
        if not isinstance(missing_info_needed, str) or not missing_info_needed.strip():
            issues.append(
                GroundingValidationIssue(
                    severity="error",
                    code="missing_gap_explanation",
                    path=f"{path}.missing_information_needed",
                    message=(
                        "insufficient_evidence requires a non-empty "
                        "missing_information_needed explanation."
                    ),
                )
            )
        if confidence != "insufficient":
            issues.append(
                GroundingValidationIssue(
                    severity="error",
                    code="inconsistent_confidence",
                    path=f"{path}.confidence",
                    message="insufficient_evidence must have confidence='insufficient'.",
                )
            )

    if not usable_evidence and typed_epistemic in (
        "evidence_backed",
        "analytical_inference",
    ):
        issues.append(
            GroundingValidationIssue(
                severity="error",
                code="fabricated_analysis_without_evidence",
                path=path,
                message=(
                    f"{typed_epistemic} item is invalid when Phase 1 produced no usable "
                    "research evidence."
                ),
            )
        )

    if isinstance(refs, StrategicEvidenceRef):
        all_csrc.update(refs.canonical_source_ids)
        all_claims.update(refs.claim_ids)
        all_orig.update(refs.original_source_ids)

    ref_issues = _validate_evidence_refs_indexed(
        refs=refs,
        sources_by_id=sources_by_id,
        claims_by_id=claims_by_id,
        origin_map=origin_map,
        path=f"{path}.evidence_refs",
        epistemic_type=typed_epistemic,
    )
    for issue in ref_issues:
        if issue.code == "unknown_canonical_source_id":
            unknown_csrc.update(issue.invalid_ids)
        elif issue.code == "unknown_claim_id":
            unknown_claims.update(issue.invalid_ids)
        elif issue.code == "unknown_original_source_id":
            unknown_orig.update(issue.invalid_ids)
    issues.extend(ref_issues)
    return issues


def validate_strategic_finding(
    finding: object,
    research_input: Phase2ResearchInput | AggregatedResearchBundle,
    *,
    path: str = "finding",
) -> list[GroundingValidationIssue]:
    """Validate a single `StrategicFinding` (or grounded item) against `aggregated_research`."""
    bundle, readiness = _extract_bundle_and_readiness(research_input)
    sources_by_id, claims_by_id, origin_map = _index_bundle(bundle)
    return _validate_grounded_item(
        item=finding,
        path=path,
        sources_by_id=sources_by_id,
        claims_by_id=claims_by_id,
        origin_map=origin_map,
        usable_evidence=readiness.usable_for_strategic_analysis,
        epistemic_counts={},
        all_csrc=set(),
        all_claims=set(),
        all_orig=set(),
        unknown_csrc=set(),
        unknown_claims=set(),
        unknown_orig=set(),
    )


def _iter_grounded_items(output: StrategicOutputUnion) -> Iterable[tuple[str, object]]:
    """Yield `(path, grounded_item)` pairs in fixed deterministic order."""
    if isinstance(output, SWOTRiskOutput):
        for field_name in ("strengths", "weaknesses", "opportunities", "threats"):
            for idx, item in enumerate(getattr(output, field_name)):
                yield f"{field_name}[{idx}]", item
        for risk_field in (
            "technical_risks",
            "market_risks",
            "financial_risks",
            "operational_risks",
            "regulatory_risks",
        ):
            for idx, risk in enumerate(getattr(output, risk_field)):
                risk_path = f"{risk_field}[{idx}]"
                yield risk_path, risk
                for m_idx, mitigation in enumerate(risk.mitigation_recommendations):
                    yield f"{risk_path}.mitigation_recommendations[{m_idx}]", mitigation
    elif isinstance(output, MVPRecommendationOutput):
        if output.problem_addressed is not None:
            yield "problem_addressed", output.problem_addressed
        if output.proposed_initial_solution is not None:
            yield "proposed_initial_solution", output.proposed_initial_solution
        for idx, item in enumerate(output.target_early_adopters):
            yield f"target_early_adopters[{idx}]", item
        for idx, feature in enumerate(output.core_features):
            yield f"core_features[{idx}]", feature
        if output.mvp_scope is not None:
            yield "mvp_scope", output.mvp_scope
        for idx, exp in enumerate(output.validation_experiments):
            yield f"validation_experiments[{idx}]", exp
        for idx, metric in enumerate(output.success_metrics):
            yield f"success_metrics[{idx}]", metric
        for idx, dep in enumerate(output.dependencies):
            yield f"dependencies[{idx}]", dep
    elif isinstance(output, GTMStrategyOutput):
        for idx, item in enumerate(output.target_customer_profile):
            yield f"target_customer_profile[{idx}]", item
        for idx, item in enumerate(output.early_adopter_characteristics):
            yield f"early_adopter_characteristics[{idx}]", item
        if output.positioning is not None:
            yield "positioning", output.positioning
        for idx, item in enumerate(output.differentiation):
            yield f"differentiation[{idx}]", item
        for idx, channel in enumerate(output.acquisition_channels):
            yield f"acquisition_channels[{idx}]", channel
        for idx, pricing in enumerate(output.pricing_hypotheses):
            yield f"pricing_hypotheses[{idx}]", pricing
        for idx, step in enumerate(output.launch_strategy):
            yield f"launch_strategy[{idx}]", step
        for idx, exp in enumerate(output.customer_validation_strategy):
            yield f"customer_validation_strategy[{idx}]", exp
        for idx, item in enumerate(output.retention_considerations):
            yield f"retention_considerations[{idx}]", item
        for idx, metric in enumerate(output.success_metrics):
            yield f"success_metrics[{idx}]", metric


def collect_output_evidence_refs(output: StrategicOutputUnion) -> StrategicEvidenceRef:
    """Collect deduplicated, deterministically sorted evidence refs across an output."""
    csrc_ids: set[str] = set(output.evidence_refs.canonical_source_ids)
    claim_ids: set[str] = set(output.evidence_refs.claim_ids)
    orig_ids: set[str] = set(output.evidence_refs.original_source_ids)

    for _, item in _iter_grounded_items(output):
        refs = getattr(item, "evidence_refs", None)
        if isinstance(refs, StrategicEvidenceRef):
            csrc_ids.update(refs.canonical_source_ids)
            claim_ids.update(refs.claim_ids)
            orig_ids.update(refs.original_source_ids)

    for assumption in output.assumptions:
        refs = assumption.related_evidence_refs
        csrc_ids.update(refs.canonical_source_ids)
        claim_ids.update(refs.claim_ids)
        orig_ids.update(refs.original_source_ids)

    return StrategicEvidenceRef(
        canonical_source_ids=sorted(csrc_ids),
        claim_ids=sorted(claim_ids),
        original_source_ids=sorted(orig_ids),
    )


def validate_strategic_output(
    output: StrategicOutputUnion,
    research_input: Phase2ResearchInput | AggregatedResearchBundle,
) -> GroundingValidationReport:
    """Deterministically validate a Phase 2 strategic output against Phase 1 research.

    Checks:
    - All top-level, item-level, mitigation-level, and assumption-level evidence IDs
      exist in `aggregated_research` and preserve origin-to-canonical provenance.
    - All epistemic classifications satisfy strict grounding invariants.
    - No Phase 1 inference is upgraded to `evidence_backed`.
    - No completed/evidence-backed analysis is fabricated when Phase 1 produced no
      usable research evidence.
    - Domain availability claims do not contradict Phase 1 `domain_coverage`.
    - Partial coverage, missing domains, or conflicts are surfaced as limitations.
    """
    if not isinstance(
        output, (SWOTRiskOutput, MVPRecommendationOutput, GTMStrategyOutput)
    ):
        raise TypeError(
            "output must be a SWOTRiskOutput, MVPRecommendationOutput, or GTMStrategyOutput."
        )

    agent_type = _infer_agent_type(output)
    bundle, readiness = _extract_bundle_and_readiness(research_input)
    sources_by_id, claims_by_id, origin_map = _index_bundle(bundle)

    issues: list[GroundingValidationIssue] = []
    epistemic_counts: dict[StrategicEpistemicType, int] = {
        "evidence_backed": 0,
        "analytical_inference": 0,
        "strategic_recommendation": 0,
        "assumption_or_hypothesis": 0,
        "insufficient_evidence": 0,
    }
    all_csrc: set[str] = set()
    all_claims: set[str] = set()
    all_orig: set[str] = set()
    unknown_csrc: set[str] = set()
    unknown_claims: set[str] = set()
    unknown_orig: set[str] = set()

    # 1. Validate envelope-level no-usable-evidence & domain-coverage honesty.
    if not readiness.usable_for_strategic_analysis and output.status == "completed":
        issues.append(
            GroundingValidationIssue(
                severity="error",
                code="fabricated_analysis_without_evidence",
                path="status",
                message=(
                    "Strategic output cannot report status='completed' when Phase 1 "
                    "produced no usable research evidence; use 'insufficient_evidence' "
                    "or 'unavailable'."
                ),
            )
        )

    missing_domain_set = set(readiness.missing_domains)
    claimed_missing = sorted(
        d for d in output.available_research_domains if d in missing_domain_set
    )
    if claimed_missing:
        issues.append(
            GroundingValidationIssue(
                severity="error",
                code="claimed_missing_domain_as_available",
                path="available_research_domains",
                message=(
                    "Output marks domain(s) as available even though aggregated_research "
                    "reports them as missing."
                ),
                invalid_ids=tuple(claimed_missing),
            )
        )

    # 2. Validate top-level evidence_refs.
    if isinstance(output.evidence_refs, StrategicEvidenceRef):
        all_csrc.update(output.evidence_refs.canonical_source_ids)
        all_claims.update(output.evidence_refs.claim_ids)
        all_orig.update(output.evidence_refs.original_source_ids)
    top_ref_issues = _validate_evidence_refs_indexed(
        refs=output.evidence_refs,
        sources_by_id=sources_by_id,
        claims_by_id=claims_by_id,
        origin_map=origin_map,
        path="evidence_refs",
        epistemic_type=None,
    )
    for issue in top_ref_issues:
        if issue.code == "unknown_canonical_source_id":
            unknown_csrc.update(issue.invalid_ids)
        elif issue.code == "unknown_claim_id":
            unknown_claims.update(issue.invalid_ids)
        elif issue.code == "unknown_original_source_id":
            unknown_orig.update(issue.invalid_ids)
    issues.extend(top_ref_issues)

    # 3. Validate all grounded strategic items in deterministic order.
    total_items_checked = 0
    for item_path, item in _iter_grounded_items(output):
        total_items_checked += 1
        item_issues = _validate_grounded_item(
            item=item,
            path=item_path,
            sources_by_id=sources_by_id,
            claims_by_id=claims_by_id,
            origin_map=origin_map,
            usable_evidence=readiness.usable_for_strategic_analysis,
            epistemic_counts=epistemic_counts,
            all_csrc=all_csrc,
            all_claims=all_claims,
            all_orig=all_orig,
            unknown_csrc=unknown_csrc,
            unknown_claims=unknown_claims,
            unknown_orig=unknown_orig,
        )
        issues.extend(item_issues)

    # 4. Validate explicit assumptions' related evidence references and count them.
    for idx, assumption in enumerate(output.assumptions):
        total_items_checked += 1
        epistemic_counts["assumption_or_hypothesis"] += 1
        rel_refs = assumption.related_evidence_refs
        all_csrc.update(rel_refs.canonical_source_ids)
        all_claims.update(rel_refs.claim_ids)
        all_orig.update(rel_refs.original_source_ids)
        a_issues = _validate_evidence_refs_indexed(
            refs=rel_refs,
            sources_by_id=sources_by_id,
            claims_by_id=claims_by_id,
            origin_map=origin_map,
            path=f"assumptions[{idx}].related_evidence_refs",
            epistemic_type="assumption_or_hypothesis",
        )
        for issue in a_issues:
            if issue.code == "unknown_canonical_source_id":
                unknown_csrc.update(issue.invalid_ids)
            elif issue.code == "unknown_claim_id":
                unknown_claims.update(issue.invalid_ids)
            elif issue.code == "unknown_original_source_id":
                unknown_orig.update(issue.invalid_ids)
        issues.extend(a_issues)

    # 5. Warn if research limitations/missing domains exist but output recorded none.
    needs_limitation_notice = bool(
        readiness.missing_domains
        or readiness.failed_agents
        or readiness.unresolved_conflicts_count > 0
        or readiness.readiness_level in ("limited_evidence", "no_usable_evidence")
    )
    if (
        needs_limitation_notice
        and not output.limitations
        and not output.missing_information
        and not output.missing_research_domains
    ):
        issues.append(
            GroundingValidationIssue(
                severity="warning",
                code="missing_coverage_limitations",
                path="limitations",
                message=(
                    "Phase 1 research has partial coverage, conflicts, or limited "
                    "evidence, but the strategic output recorded no limitations or "
                    "missing information."
                ),
            )
        )

    has_errors = any(issue.severity == "error" for issue in issues)
    return GroundingValidationReport(
        is_valid=not has_errors,
        agent_type=agent_type,
        issues=tuple(issues),
        referenced_canonical_source_ids=tuple(sorted(all_csrc)),
        referenced_claim_ids=tuple(sorted(all_claims)),
        referenced_original_source_ids=tuple(sorted(all_orig)),
        unknown_canonical_source_ids=tuple(sorted(unknown_csrc)),
        unknown_claim_ids=tuple(sorted(unknown_claims)),
        unknown_original_source_ids=tuple(sorted(unknown_orig)),
        epistemic_counts=epistemic_counts,
        total_items_checked=total_items_checked,
        preserved_limitations_count=len(output.limitations),
    )


def validate_raw_strategic_output(
    raw_output: object,
    expected_model: type[OutputModelT],
    research_input: Phase2ResearchInput | AggregatedResearchBundle,
) -> tuple[OutputModelT | None, GroundingValidationReport]:
    """Validate an untrusted dict or model instance into a typed output plus grounding report.

    Converts schema-validation errors and wrong-type inputs into a structured
    `GroundingValidationReport(is_valid=False)` rather than raising unhandled
    exceptions, supporting safe partial-failure handling in Phase 2 nodes.
    """
    agent_type = _infer_agent_type(expected_model)

    if isinstance(raw_output, expected_model):
        try:
            validated = expected_model.model_validate(raw_output.model_dump())
        except ValidationError as exc:
            return None, _report_from_validation_error(agent_type, exc)
        return validated, validate_strategic_output(validated, research_input)

    if isinstance(raw_output, dict):
        try:
            validated = expected_model.model_validate(raw_output)
        except ValidationError as exc:
            return None, _report_from_validation_error(agent_type, exc)
        return validated, validate_strategic_output(validated, research_input)

    return None, GroundingValidationReport(
        is_valid=False,
        agent_type=agent_type,
        issues=(
            GroundingValidationIssue(
                severity="error",
                code="malformed_output",
                path="$",
                message=(
                    f"Expected {expected_model.__name__} or mapping, got "
                    f"{type(raw_output).__name__}."
                ),
            ),
        ),
        epistemic_counts={
            "evidence_backed": 0,
            "analytical_inference": 0,
            "strategic_recommendation": 0,
            "assumption_or_hypothesis": 0,
            "insufficient_evidence": 0,
        },
        total_items_checked=0,
        preserved_limitations_count=0,
    )


def _report_from_validation_error(
    agent_type: StrategicAgentType,
    exc: ValidationError,
) -> GroundingValidationReport:
    issues: list[GroundingValidationIssue] = []
    for err in exc.errors():
        loc_parts = [str(part) for part in err.get("loc", ())]
        err_path = ".".join(loc_parts) if loc_parts else "$"
        err_msg = str(err.get("msg", "Schema validation failed."))
        issues.append(
            GroundingValidationIssue(
                severity="error",
                code="malformed_output",
                path=err_path,
                message=err_msg,
            )
        )
    return GroundingValidationReport(
        is_valid=False,
        agent_type=agent_type,
        issues=tuple(issues),
        epistemic_counts={
            "evidence_backed": 0,
            "analytical_inference": 0,
            "strategic_recommendation": 0,
            "assumption_or_hypothesis": 0,
            "insufficient_evidence": 0,
        },
        total_items_checked=0,
        preserved_limitations_count=0,
    )


__all__ = [
    "GroundingValidationIssue",
    "GroundingValidationReport",
    "IssueSeverity",
    "ResolvedEvidenceProvenance",
    "assess_phase2_research_readiness",
    "build_phase2_research_input",
    "collect_output_evidence_refs",
    "resolve_evidence_provenance",
    "validate_evidence_refs",
    "validate_raw_strategic_output",
    "validate_strategic_finding",
    "validate_strategic_output",
]
