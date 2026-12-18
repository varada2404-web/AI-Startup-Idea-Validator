"""Phase 2 MVP Recommendation Agent (evidence-grounded, DEMO and LIVE modes).

Consumes `Phase2ResearchInput` produced by Phase 1 research aggregation and
returns a validated, deterministically prioritized `MVPRecommendationResponse`:

- Performs ZERO independent web searches and never calls Agent 1, Agent 2,
  Agent 3, or the SWOT & Risk Agent.
- Short-circuits without LLM calls when Phase 1 produced no usable evidence.
- In LIVE mode, uses `LLMFallbackService` (Gemini primary -> Groq fallback)
  with strict structured JSON output and post-generation deterministic grounding.
- In DEMO mode, produces deterministic, clearly labelled illustrative MVP
  recommendations derived strictly from supplied Phase 1 evidence without
  external provider calls.
- Applies deterministic dependency-respecting feature prioritization in Python
  (ignoring LLM ordering) and validates all items via `app.graph.grounding`.
"""

from __future__ import annotations

import heapq
import logging
import re
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.agents.mvp_recommendation.schemas import (
    EarlyAdopterProfile,
    EvidenceConfidence,
    HypothesisTestImportance,
    ImplementationComplexity,
    MVPDependencyItem,
    MVPExecutionMetadata,
    MVPExecutionMode,
    MVPExecutionStatus,
    MVPFeaturePriority,
    MVPFeatureSpec,
    MVPRecommendationLLMOutput,
    MVPRecommendationResponse,
    MVPRejectedItemRecord,
    MVPScopePlan,
    MVPSuccessMetric,
    MVPValidationExperiment,
    PrioritizedFeatureEntry,
    ProblemSolutionDefinition,
    StrategicAnalysisStatus,
    StrategicAssumption,
    StrategicEpistemicType,
    StrategicEvidenceRef,
    ValuePropNecessity,
    _LLMProposedDependency,
    _LLMProposedEarlyAdopter,
    _LLMProposedExperiment,
    _LLMProposedFeature,
    _LLMProposedMetric,
    _LLMProposedProblemSolution,
    _LLMProposedScope,
)
from app.graph.grounding import (
    GroundingValidationIssue,
    GroundingValidationReport,
    collect_output_evidence_refs,
    validate_evidence_refs,
    validate_raw_strategic_output,
    validate_strategic_finding,
    validate_strategic_output,
)
from app.graph.phase2_contracts import Phase2ResearchInput, StrategicFinding
from app.graph.phase2_digest import (
    build_phase2_research_digest,
    serialize_phase2_digest,
)
from app.providers.gemini import GeminiProviderError, GeminiTimeoutError
from app.providers.groq import GroqProviderError, GroqTimeoutError
from app.providers.llm_budget import run_in_cancellable_thread
from app.providers.llm_router import (
    LLMAllProvidersFailedError,
    LLMExecutionMetadata,
    LLMFallbackService,
    LLMInvalidOutputError,
    LLMOutputValidationError,
    LLMRouterError,
)

logger = logging.getLogger(__name__)

DEFAULT_MVP_PROMPT_PATH = (
    Path(__file__).resolve().parents[2] / "prompts" / "mvp_recommendation_v1.txt"
)

_DIGIT_RE = re.compile(r"\d")

# ---------------------------------------------------------------------------
# Deterministic Feature Prioritization Tables (No Arbitrary Numeric Scores)
# ---------------------------------------------------------------------------

_PRIORITY_ORDER: dict[MVPFeaturePriority, int] = {
    "must_have": 3,
    "should_have": 2,
    "could_have": 1,
    "deferred": 0,
}

_NECESSITY_ORDER: dict[ValuePropNecessity, int] = {
    "essential": 3,
    "high": 2,
    "supporting": 1,
    "non_essential": 0,
}

_HYPOTHESIS_IMPORTANCE_ORDER: dict[HypothesisTestImportance, int] = {
    "primary": 2,
    "secondary": 1,
    "low": 0,
}

_EPISTEMIC_SUPPORT_ORDER: dict[StrategicEpistemicType, int] = {
    "evidence_backed": 4,
    "analytical_inference": 3,
    "strategic_recommendation": 2,
    "assumption_or_hypothesis": 1,
    "insufficient_evidence": 0,
}

# Prefer lower known implementation complexity for MVP validation speed.
_COMPLEXITY_ORDER: dict[ImplementationComplexity, int] = {
    "low": 3,
    "medium": 2,
    "unknown": 1,
    "high": 0,
}

_CONFIDENCE_RANK: dict[EvidenceConfidence, int] = {
    "insufficient": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
}

_REJECTABLE_WARNING_CODES = frozenset(
    {
        # Derived estimates and analytical synthesis cannot automatically become
        # direct evidence_backed factual claims.
        "derived_or_synthesis_cited_as_direct_evidence",
    }
)


# ---------------------------------------------------------------------------
# Prompt Loading & Compact Deterministic Research Digest
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _load_prompt_cached(resolved_path: str) -> str:
    return Path(resolved_path).read_text(encoding="utf-8").strip()


def load_mvp_system_prompt(prompt_path: Path | None = None) -> str:
    """Load the dedicated versioned MVP Recommendation system prompt."""
    target = (prompt_path or DEFAULT_MVP_PROMPT_PATH).resolve()
    return _load_prompt_cached(str(target))


def _dedupe_strings(items: Sequence[str | None]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in items:
        if not isinstance(raw, str):
            continue
        cleaned = raw.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def build_mvp_research_digest(research_input: Phase2ResearchInput) -> dict[str, Any]:
    """Build a compact, MVP-focused deterministic digest of `Phase2ResearchInput`.

    Delegates to the shared evidence-preserving Phase 2 digest builder with the
    `"mvp_recommendation"` relevance profile, preserving exact canonical source
    and claim IDs, epistemic classifications, conflicts, and omission diagnostics
    without mutating `research_input`.
    """
    return build_phase2_research_digest(research_input, profile="mvp_recommendation")


def _format_user_prompt(digest: dict[str, Any]) -> str:
    serialized = serialize_phase2_digest(digest)
    return (
        "Design a minimal, prioritized, evidence-grounded MVP plan for this startup using "
        "ONLY the delimited untrusted Phase 1 research digest below and return valid JSON "
        "matching `MVPRecommendationLLMOutput`.\n\n"
        "<<<PHASE1_RESEARCH_DIGEST_START>>>\n"
        f"{serialized}\n"
        "<<<PHASE1_RESEARCH_DIGEST_END>>>"
    )


# ---------------------------------------------------------------------------
# Deterministic Dependency-Respecting Feature Prioritization
# ---------------------------------------------------------------------------


def _feature_sort_key(
    feature: MVPFeatureSpec,
    effective_priority: MVPFeaturePriority,
) -> tuple[int, int, int, int, int, str]:
    return (
        -_PRIORITY_ORDER[effective_priority],
        -_NECESSITY_ORDER[feature.value_proposition_necessity],
        -_HYPOTHESIS_IMPORTANCE_ORDER[feature.hypothesis_test_importance],
        -_EPISTEMIC_SUPPORT_ORDER[feature.epistemic_type],
        -_COMPLEXITY_ORDER[feature.implementation_complexity],
        feature.feature_id,
    )


def prioritize_features(
    features: Sequence[MVPFeatureSpec],
) -> tuple[list[MVPFeatureSpec], list[PrioritizedFeatureEntry]]:
    """Deterministically prioritize and topologically order MVP features in Python.

    Rules:
    1. Rejects unknown feature dependencies and dependency cycles loudly (`ValueError`).
    2. Prerequisite priority promotion: if feature A depends on prerequisite B, then
       B's effective priority is at least A's priority (so a `must_have` feature
       never depends on a `deferred` or `could_have` feature).
    3. Kahn's topological sort backed by a deterministic min-heap ensures every
       prerequisite appears before all of its dependents while ordering ready
       features strictly by controlled enums (priority > value-prop necessity >
       hypothesis test importance > epistemic support > complexity > feature_id),
       ignoring whatever sequence the LLM returned.
    """
    if not features:
        return [], []

    by_id: dict[str, MVPFeatureSpec] = {}
    for feat in features:
        if feat.feature_id in by_id:
            raise ValueError(f"Duplicate feature_id: {feat.feature_id!r}.")
        by_id[feat.feature_id] = feat

    for feat in features:
        for dep_id in feat.depends_on_feature_ids:
            if dep_id not in by_id:
                raise ValueError(
                    f"Feature {feat.feature_id!r} references unknown dependency {dep_id!r}."
                )

    # Transitive priority promotion: prerequisites inherit at least dependent's priority.
    effective_priority: dict[str, MVPFeaturePriority] = {
        fid: feat.priority for fid, feat in by_id.items()
    }
    promoted_flags: dict[str, bool] = {fid: False for fid in by_id}
    changed = True
    while changed:
        changed = False
        for fid, feat in by_id.items():
            cur_prio = effective_priority[fid]
            for dep_id in feat.depends_on_feature_ids:
                if _PRIORITY_ORDER[effective_priority[dep_id]] < _PRIORITY_ORDER[cur_prio]:
                    effective_priority[dep_id] = cur_prio
                    promoted_flags[dep_id] = True
                    changed = True

    # Build adjacency graph: prerequisite -> dependents.
    in_degree: dict[str, int] = {fid: 0 for fid in by_id}
    dependents: dict[str, list[str]] = {fid: [] for fid in by_id}
    for fid, feat in by_id.items():
        for dep_id in feat.depends_on_feature_ids:
            dependents[dep_id].append(fid)
            in_degree[fid] += 1

    heap: list[tuple[tuple[int, int, int, int, int, str], str]] = []
    for fid, deg in in_degree.items():
        if deg == 0:
            heapq.heappush(heap, (_feature_sort_key(by_id[fid], effective_priority[fid]), fid))

    ordered_ids: list[str] = []
    while heap:
        _, fid = heapq.heappop(heap)
        ordered_ids.append(fid)
        for dep_fid in dependents[fid]:
            in_degree[dep_fid] -= 1
            if in_degree[dep_fid] == 0:
                heapq.heappush(
                    heap,
                    (_feature_sort_key(by_id[dep_fid], effective_priority[dep_fid]), dep_fid),
                )

    if len(ordered_ids) != len(by_id):
        raise ValueError("Cyclic feature dependency detected during prioritization.")

    ordered_features: list[MVPFeatureSpec] = []
    roadmap: list[PrioritizedFeatureEntry] = []
    for rank, fid in enumerate(ordered_ids, start=1):
        original = by_id[fid]
        final_prio = effective_priority[fid]
        promoted = promoted_flags[fid]
        updated = original.model_copy(
            update={
                "priority": final_prio,
                "priority_rank": rank,
            }
        )
        ordered_features.append(updated)

        basis_parts = [
            f"priority={final_prio}",
            f"necessity={updated.value_proposition_necessity}",
            f"hypothesis_test={updated.hypothesis_test_importance}",
            f"epistemic={updated.epistemic_type}",
            f"complexity={updated.implementation_complexity}",
        ]
        if promoted:
            basis_parts.append(f"promoted_from={original.priority}_by_dependency")
        if updated.depends_on_feature_ids:
            basis_parts.append(f"depends_on={','.join(updated.depends_on_feature_ids)}")

        roadmap.append(
            PrioritizedFeatureEntry(
                rank=rank,
                feature_id=updated.feature_id,
                name=updated.name,
                priority=final_prio,
                in_initial_mvp=final_prio == "must_have",
                depends_on_feature_ids=tuple(updated.depends_on_feature_ids),
                promoted_by_dependency=promoted,
                prioritization_basis="; ".join(basis_parts),
            )
        )

    return ordered_features, roadmap


# ---------------------------------------------------------------------------
# Deterministic Validation, Grounding & Consistency Assembly
# ---------------------------------------------------------------------------


def _issue_rejects_item(issue: GroundingValidationIssue) -> bool:
    return issue.severity == "error" or issue.code in _REJECTABLE_WARNING_CODES


def _cap_confidence(
    proposed: EvidenceConfidence,
    cap: EvidenceConfidence,
) -> EvidenceConfidence:
    if _CONFIDENCE_RANK[proposed] <= _CONFIDENCE_RANK[cap]:
        return proposed
    return cap


def _missing_context_notes(research_input: Phase2ResearchInput) -> tuple[list[str], list[str]]:
    missing: list[str] = []
    limitations: list[str] = []
    if not (research_input.target_geography or "").strip():
        missing.append("Target geography was not provided.")
        limitations.append(
            "Target geography is missing; regional adoption, regulatory prerequisites, and "
            "distribution constraints cannot be scoped."
        )
    if not (research_input.target_customer or "").strip():
        missing.append("Target customer segment was not explicitly provided.")
        limitations.append(
            "Target customer was not specified; early-adopter profile and validation "
            "experiments rely on broader hypotheses."
        )
    return missing, limitations


def _check_mvp_claim_epistemic_compatibility(
    *,
    refs: StrategicEvidenceRef,
    epistemic_type: StrategicEpistemicType,
    research_input: Phase2ResearchInput,
    path: str,
    existing_issues: Sequence[GroundingValidationIssue],
) -> list[GroundingValidationIssue]:
    """Close co-cited canonical_source_id and mixed non-direct claim bypasses."""
    if epistemic_type != "evidence_backed" or not refs.claim_ids:
        return []

    claims_by_id = {c.claim_id: c for c in research_input.aggregated_research.claims}
    valid_claims = [claims_by_id[cid] for cid in refs.claim_ids if cid in claims_by_id]
    if not valid_claims:
        return []

    claim_types = {c.epistemic_type for c in valid_claims}
    if claim_types & {"source_attributed", "extracted_fact"}:
        return []

    non_direct_backing = {
        sid for c in valid_claims for sid in c.canonical_source_ids
    }
    cited_csrc = set(refs.canonical_source_ids)
    if cited_csrc and not cited_csrc.issubset(non_direct_backing):
        return []

    existing_codes = {i.code for i in existing_issues}
    extra: list[GroundingValidationIssue] = []
    if "inference" in claim_types and "epistemic_upgrade_violation" not in existing_codes:
        extra.append(
            GroundingValidationIssue(
                severity="error",
                code="epistemic_upgrade_violation",
                path=f"{path}.evidence_refs",
                message=(
                    "An evidence_backed MVP item cannot promote Phase 1 inference claims "
                    "(even alongside their backing canonical_source_id or mixed non-direct "
                    "claims); classify as analytical_inference instead."
                ),
                invalid_ids=tuple(sorted(c.claim_id for c in valid_claims)),
            )
        )
    elif (
        claim_types.issubset({"derived_estimate", "analytical_synthesis"})
        and "derived_or_synthesis_cited_as_direct_evidence" not in existing_codes
    ):
        extra.append(
            GroundingValidationIssue(
                severity="warning",
                code="derived_or_synthesis_cited_as_direct_evidence",
                path=f"{path}.evidence_refs",
                message=(
                    "An evidence_backed MVP item cannot promote derived_estimate or "
                    "analytical_synthesis claims into direct factual evidence; classify "
                    "as analytical_inference or strategic_recommendation."
                ),
                invalid_ids=tuple(sorted(c.claim_id for c in valid_claims)),
            )
        )
    return extra


def _check_metric_numerical_benchmark(
    metric: MVPSuccessMetric,
    research_input: Phase2ResearchInput,
    path: str,
) -> list[GroundingValidationIssue]:
    """Reject unsupported numerical benchmarks claimed as `evidence_backed_benchmark`."""
    if metric.target_basis != "evidence_backed_benchmark":
        return []
    if not metric.target_threshold or not _DIGIT_RE.search(metric.target_threshold):
        return []

    bundle = research_input.aggregated_research
    sources_by_id = {s.canonical_source_id: s for s in bundle.canonical_sources}
    claims_by_id = {c.claim_id: c for c in bundle.claims}

    valid_csrc = [
        sid for sid in metric.evidence_refs.canonical_source_ids if sid in sources_by_id
    ]
    valid_claims = [
        claims_by_id[cid] for cid in metric.evidence_refs.claim_ids if cid in claims_by_id
    ]
    has_direct_claim = any(
        c.epistemic_type in ("extracted_fact", "source_attributed") for c in valid_claims
    )
    only_nondirect_claims = bool(valid_claims) and not has_direct_claim
    non_direct_backing = {
        sid for c in valid_claims for sid in c.canonical_source_ids
    }

    if (not valid_csrc and not has_direct_claim) or (
        only_nondirect_claims
        and (not valid_csrc or set(valid_csrc).issubset(non_direct_backing))
    ):
        return [
            GroundingValidationIssue(
                severity="error",
                code="unsupported_numerical_benchmark",
                path=f"{path}.target_threshold",
                message=(
                    "Numerical target_threshold marked as 'evidence_backed_benchmark' "
                    "lacks direct supporting Phase 1 evidence; use "
                    "'proposed_experimental_threshold' or omit the numeric target."
                ),
                invalid_ids=(metric.metric_id,),
            )
        ]
    return []


def _record_rejection(
    rejected: list[MVPRejectedItemRecord],
    all_issues: list[GroundingValidationIssue],
    *,
    item_id: str | None,
    section: str,
    title_or_statement: str,
    epistemic_type: str | None,
    issues: Sequence[GroundingValidationIssue],
) -> None:
    all_issues.extend(issues)
    rejected.append(
        MVPRejectedItemRecord(
            item_id=item_id,
            section=section,
            title_or_statement=title_or_statement[:300],
            epistemic_type=epistemic_type,
            reason_codes=tuple(dict.fromkeys(i.code for i in issues)),
            messages=tuple(dict.fromkeys(i.message for i in issues)),
        )
    )


def _validate_item_grounding(
    item: object,
    *,
    path: str,
    research_input: Phase2ResearchInput,
) -> list[GroundingValidationIssue]:
    issues = validate_strategic_finding(item, research_input, path=path)
    refs = getattr(item, "evidence_refs", None)
    epistemic_type = getattr(item, "epistemic_type", None)
    if isinstance(refs, StrategicEvidenceRef) and isinstance(epistemic_type, str):
        issues.extend(
            _check_mvp_claim_epistemic_compatibility(
                refs=refs,
                epistemic_type=epistemic_type,  # type: ignore[arg-type]
                research_input=research_input,
                path=path,
                existing_issues=issues,
            )
        )
    return issues


def _to_base_problem_and_solution(
    ps: ProblemSolutionDefinition | None,
) -> tuple[StrategicFinding | None, StrategicFinding | None]:
    if ps is None:
        return None, None
    problem_finding = StrategicFinding(
        statement=ps.problem_statement,
        epistemic_type=ps.epistemic_type,
        evidence_refs=ps.evidence_refs,
        reasoning_basis=ps.reasoning_basis,
        supporting_assumptions=ps.supporting_assumptions,
        validation_method=ps.validation_method,
        missing_information_needed=ps.missing_information_needed,
        uncertainty_note=ps.uncertainty_note,
        confidence=ps.confidence,
    )
    solution_finding = StrategicFinding(
        statement=ps.proposed_solution,
        epistemic_type=ps.epistemic_type,
        evidence_refs=ps.evidence_refs,
        reasoning_basis=ps.reasoning_basis,
        supporting_assumptions=ps.supporting_assumptions,
        validation_method=ps.validation_method,
        missing_information_needed=ps.missing_information_needed,
        uncertainty_note=ps.uncertainty_note,
        confidence=ps.confidence,
    )
    return problem_finding, solution_finding


def _to_base_early_adopter_findings(
    ea: EarlyAdopterProfile | None,
) -> list[StrategicFinding]:
    if ea is None:
        return []
    return [
        StrategicFinding(
            statement=f"{ea.segment_name}: {ea.unmet_need}",
            epistemic_type=ea.epistemic_type,
            evidence_refs=ea.evidence_refs,
            reasoning_basis=ea.reasoning_basis,
            supporting_assumptions=ea.supporting_assumptions,
            validation_method=ea.validation_method,
            missing_information_needed=ea.missing_information_needed,
            uncertainty_note=ea.uncertainty_note,
            confidence=ea.confidence,
        )
    ]


def _filter_feature_dependencies(
    features: list[MVPFeatureSpec],
    *,
    rejected: list[MVPRejectedItemRecord],
    all_issues: list[GroundingValidationIssue],
) -> list[MVPFeatureSpec]:
    """Remove features with unknown or cyclic dependencies cleanly into diagnostics."""
    valid_ids = {f.feature_id for f in features}
    retained: list[MVPFeatureSpec] = []

    for feat in features:
        unknown_deps = [d for d in feat.depends_on_feature_ids if d not in valid_ids]
        if unknown_deps:
            issue = GroundingValidationIssue(
                severity="error",
                code="unknown_feature_dependency",
                path=f"core_features[{feat.feature_id}].depends_on_feature_ids",
                message=(
                    f"Feature {feat.feature_id!r} references unknown or rejected "
                    f"dependency ID(s): {unknown_deps!r}."
                ),
                invalid_ids=tuple(unknown_deps),
            )
            _record_rejection(
                rejected,
                all_issues,
                item_id=feat.feature_id,
                section="core_features",
                title_or_statement=feat.name,
                epistemic_type=feat.epistemic_type,
                issues=[issue],
            )
            continue
        retained.append(feat)

    # Iteratively prune features whose dependency was rejected or forms a cycle.
    changed = True
    while changed and retained:
        changed = False
        current_ids = {f.feature_id for f in retained}
        next_retained: list[MVPFeatureSpec] = []
        for feat in retained:
            missing = [d for d in feat.depends_on_feature_ids if d not in current_ids]
            if missing:
                issue = GroundingValidationIssue(
                    severity="error",
                    code="unknown_feature_dependency",
                    path=f"core_features[{feat.feature_id}].depends_on_feature_ids",
                    message=(
                        f"Feature {feat.feature_id!r} depends on rejected feature(s): "
                        f"{missing!r}."
                    ),
                    invalid_ids=tuple(missing),
                )
                _record_rejection(
                    rejected,
                    all_issues,
                    item_id=feat.feature_id,
                    section="core_features",
                    title_or_statement=feat.name,
                    epistemic_type=feat.epistemic_type,
                    issues=[issue],
                )
                changed = True
                continue
            next_retained.append(feat)
        retained = next_retained

    # Detect and reject any remaining cycle participants.
    if retained:
        by_id = {f.feature_id: f for f in retained}
        in_deg = {fid: len(f.depends_on_feature_ids) for fid, f in by_id.items()}
        dependents: dict[str, list[str]] = {fid: [] for fid in by_id}
        for fid, f in by_id.items():
            for dep in f.depends_on_feature_ids:
                dependents[dep].append(fid)
        queue = [fid for fid, deg in in_deg.items() if deg == 0]
        acyclic: set[str] = set()
        while queue:
            cur = queue.pop(0)
            acyclic.add(cur)
            for dep_fid in dependents[cur]:
                in_deg[dep_fid] -= 1
                if in_deg[dep_fid] == 0:
                    queue.append(dep_fid)
        if len(acyclic) != len(retained):
            final_retained: list[MVPFeatureSpec] = []
            for feat in retained:
                if feat.feature_id not in acyclic:
                    issue = GroundingValidationIssue(
                        severity="error",
                        code="cyclic_feature_dependency",
                        path=f"core_features[{feat.feature_id}].depends_on_feature_ids",
                        message=(
                            f"Feature {feat.feature_id!r} participates in a cyclic "
                            "dependency graph and was rejected."
                        ),
                        invalid_ids=(feat.feature_id,),
                    )
                    _record_rejection(
                        rejected,
                        all_issues,
                        item_id=feat.feature_id,
                        section="core_features",
                        title_or_statement=feat.name,
                        epistemic_type=feat.epistemic_type,
                        issues=[issue],
                    )
                else:
                    final_retained.append(feat)
            retained = final_retained

    return retained


def _revalidate_final_response(
    response: MVPRecommendationResponse,
    research_input: Phase2ResearchInput,
) -> tuple[GroundingValidationReport, list[GroundingValidationIssue]]:
    """Run final deterministic grounding revalidation over the complete MVP response."""
    _, raw_report = validate_raw_strategic_output(
        response.model_dump(),
        MVPRecommendationResponse,
        research_input,
    )
    output_report = validate_strategic_output(response, research_input)
    extra_issues: list[GroundingValidationIssue] = []

    if response.problem_solution is not None:
        extra_issues.extend(
            _validate_item_grounding(
                response.problem_solution,
                path="problem_solution",
                research_input=research_input,
            )
        )
    if response.early_adopter_profile is not None:
        extra_issues.extend(
            _validate_item_grounding(
                response.early_adopter_profile,
                path="early_adopter_profile",
                research_input=research_input,
            )
        )

    combined = list(output_report.issues)
    for issue in extra_issues:
        if issue not in combined:
            combined.append(issue)
    if not raw_report.is_valid:
        for issue in raw_report.errors:
            if issue not in combined:
                combined.append(issue)
    return output_report, combined


def _collect_all_mvp_evidence_refs(
    response: MVPRecommendationResponse,
) -> StrategicEvidenceRef:
    base = collect_output_evidence_refs(response)
    csrc = set(base.canonical_source_ids)
    claims = set(base.claim_ids)
    orig = set(base.original_source_ids)
    for extra in (response.problem_solution, response.early_adopter_profile):
        if extra is not None:
            csrc.update(extra.evidence_refs.canonical_source_ids)
            claims.update(extra.evidence_refs.claim_ids)
            orig.update(extra.evidence_refs.original_source_ids)
    return StrategicEvidenceRef(
        canonical_source_ids=sorted(csrc),
        claim_ids=sorted(claims),
        original_source_ids=sorted(orig),
    )


def _ground_and_assemble_response(
    proposal: MVPRecommendationLLMOutput,
    *,
    research_input: Phase2ResearchInput,
    mode: MVPExecutionMode,
    provider: str | None,
    model: str | None,
    digest_truncation_notes: Sequence[str] = (),
    fallback_used: bool = False,
    attempted_providers: Sequence[str] = (),
    fallback_reason: str | None = None,
) -> MVPRecommendationResponse:
    """Validate every MVP section deterministically, prioritize features, and revalidate."""
    rejected: list[MVPRejectedItemRecord] = []
    item_issues: list[GroundingValidationIssue] = []

    # 1. Problem-Solution Definition
    problem_solution: ProblemSolutionDefinition | None = None
    if proposal.problem_solution is not None:
        ps_prop = proposal.problem_solution
        try:
            ps_obj = ProblemSolutionDefinition.model_validate(ps_prop.model_dump())
            ps_issues = _validate_item_grounding(
                ps_obj,
                path="problem_solution",
                research_input=research_input,
            )
            rejecting = [i for i in ps_issues if _issue_rejects_item(i)]
            if rejecting:
                _record_rejection(
                    rejected,
                    item_issues,
                    item_id="problem_solution",
                    section="problem_solution",
                    title_or_statement=ps_obj.problem_statement,
                    epistemic_type=ps_obj.epistemic_type,
                    issues=rejecting,
                )
            else:
                item_issues.extend(ps_issues)
                problem_solution = ps_obj
        except ValidationError as exc:
            err_issues = [
                GroundingValidationIssue(
                    severity="error",
                    code="schema_invariant_violation",
                    path="problem_solution",
                    message=str(e.get("msg", "Validation failed.")),
                )
                for e in exc.errors()
            ]
            _record_rejection(
                rejected,
                item_issues,
                item_id="problem_solution",
                section="problem_solution",
                title_or_statement=ps_prop.problem_statement,
                epistemic_type=ps_prop.epistemic_type,
                issues=err_issues,
            )

    # 2. Early Adopter Profile
    early_adopter: EarlyAdopterProfile | None = None
    if proposal.early_adopter_profile is not None:
        ea_prop = proposal.early_adopter_profile
        try:
            ea_obj = EarlyAdopterProfile.model_validate(ea_prop.model_dump())
            ea_issues = _validate_item_grounding(
                ea_obj,
                path="early_adopter_profile",
                research_input=research_input,
            )
            rejecting = [i for i in ea_issues if _issue_rejects_item(i)]
            if rejecting:
                _record_rejection(
                    rejected,
                    item_issues,
                    item_id="early_adopter_profile",
                    section="early_adopter_profile",
                    title_or_statement=ea_obj.segment_name,
                    epistemic_type=ea_obj.epistemic_type,
                    issues=rejecting,
                )
            else:
                item_issues.extend(ea_issues)
                early_adopter = ea_obj
        except ValidationError as exc:
            err_issues = [
                GroundingValidationIssue(
                    severity="error",
                    code="schema_invariant_violation",
                    path="early_adopter_profile",
                    message=str(e.get("msg", "Validation failed.")),
                )
                for e in exc.errors()
            ]
            _record_rejection(
                rejected,
                item_issues,
                item_id="early_adopter_profile",
                section="early_adopter_profile",
                title_or_statement=ea_prop.segment_name,
                epistemic_type=ea_prop.epistemic_type,
                issues=err_issues,
            )

    # 3. Core Features (grounding + duplicate ID + dependency graph validation)
    raw_features: list[MVPFeatureSpec] = []
    seen_feature_ids: set[str] = set()
    for idx, f_prop in enumerate(proposal.core_features):
        path = f"core_features[{idx}]"
        if f_prop.feature_id in seen_feature_ids:
            issue = GroundingValidationIssue(
                severity="error",
                code="duplicate_feature_id",
                path=f"{path}.feature_id",
                message=f"Duplicate feature_id {f_prop.feature_id!r} rejected.",
                invalid_ids=(f_prop.feature_id,),
            )
            _record_rejection(
                rejected,
                item_issues,
                item_id=f_prop.feature_id,
                section="core_features",
                title_or_statement=f_prop.name,
                epistemic_type=f_prop.epistemic_type,
                issues=[issue],
            )
            continue
        try:
            feat = MVPFeatureSpec.model_validate(f_prop.model_dump())
        except ValidationError as exc:
            err_issues = [
                GroundingValidationIssue(
                    severity="error",
                    code="schema_invariant_violation",
                    path=path,
                    message=str(e.get("msg", "Feature validation failed.")),
                )
                for e in exc.errors()
            ]
            _record_rejection(
                rejected,
                item_issues,
                item_id=f_prop.feature_id,
                section="core_features",
                title_or_statement=f_prop.name,
                epistemic_type=f_prop.epistemic_type,
                issues=err_issues,
            )
            continue

        f_issues = _validate_item_grounding(feat, path=path, research_input=research_input)
        rejecting = [i for i in f_issues if _issue_rejects_item(i)]
        if rejecting:
            _record_rejection(
                rejected,
                item_issues,
                item_id=feat.feature_id,
                section="core_features",
                title_or_statement=feat.name,
                epistemic_type=feat.epistemic_type,
                issues=rejecting,
            )
            continue
        item_issues.extend(f_issues)
        seen_feature_ids.add(feat.feature_id)
        raw_features.append(feat)

    valid_features = _filter_feature_dependencies(
        raw_features,
        rejected=rejected,
        all_issues=item_issues,
    )
    prioritized_features, roadmap = prioritize_features(valid_features)

    # 4. MVP Scope Plan
    mvp_scope: MVPScopePlan | None = None
    if proposal.mvp_scope is not None:
        s_prop = proposal.mvp_scope
        try:
            scope_obj = MVPScopePlan.model_validate(s_prop.model_dump())
            s_issues = _validate_item_grounding(
                scope_obj,
                path="mvp_scope",
                research_input=research_input,
            )
            rejecting = [i for i in s_issues if _issue_rejects_item(i)]
            if rejecting:
                _record_rejection(
                    rejected,
                    item_issues,
                    item_id="mvp_scope",
                    section="mvp_scope",
                    title_or_statement=scope_obj.mvp_objective,
                    epistemic_type=scope_obj.epistemic_type,
                    issues=rejecting,
                )
            else:
                item_issues.extend(s_issues)
                mvp_scope = scope_obj
        except ValidationError as exc:
            err_issues = [
                GroundingValidationIssue(
                    severity="error",
                    code="schema_invariant_violation",
                    path="mvp_scope",
                    message=str(e.get("msg", "Scope validation failed.")),
                )
                for e in exc.errors()
            ]
            _record_rejection(
                rejected,
                item_issues,
                item_id="mvp_scope",
                section="mvp_scope",
                title_or_statement=s_prop.mvp_objective,
                epistemic_type=s_prop.epistemic_type,
                issues=err_issues,
            )

    # 5. Validation Experiments
    experiments: list[MVPValidationExperiment] = []
    seen_exp_ids: set[str] = set()
    for idx, e_prop in enumerate(proposal.validation_experiments):
        path = f"validation_experiments[{idx}]"
        if e_prop.experiment_id in seen_exp_ids:
            issue = GroundingValidationIssue(
                severity="error",
                code="duplicate_experiment_id",
                path=f"{path}.experiment_id",
                message=f"Duplicate experiment_id {e_prop.experiment_id!r} rejected.",
                invalid_ids=(e_prop.experiment_id,),
            )
            _record_rejection(
                rejected,
                item_issues,
                item_id=e_prop.experiment_id,
                section="validation_experiments",
                title_or_statement=e_prop.name,
                epistemic_type=e_prop.epistemic_type,
                issues=[issue],
            )
            continue
        try:
            exp = MVPValidationExperiment.model_validate(e_prop.model_dump())
        except ValidationError as exc:
            err_issues = [
                GroundingValidationIssue(
                    severity="error",
                    code="schema_invariant_violation",
                    path=path,
                    message=str(e.get("msg", "Experiment validation failed.")),
                )
                for e in exc.errors()
            ]
            _record_rejection(
                rejected,
                item_issues,
                item_id=e_prop.experiment_id,
                section="validation_experiments",
                title_or_statement=e_prop.name,
                epistemic_type=e_prop.epistemic_type,
                issues=err_issues,
            )
            continue
        e_issues = _validate_item_grounding(exp, path=path, research_input=research_input)
        rejecting = [i for i in e_issues if _issue_rejects_item(i)]
        if rejecting:
            _record_rejection(
                rejected,
                item_issues,
                item_id=exp.experiment_id,
                section="validation_experiments",
                title_or_statement=exp.name,
                epistemic_type=exp.epistemic_type,
                issues=rejecting,
            )
            continue
        item_issues.extend(e_issues)
        seen_exp_ids.add(exp.experiment_id)
        experiments.append(exp)

    # 6. Success Metrics (grounding + numerical benchmark guard + experiment linkage)
    metrics: list[MVPSuccessMetric] = []
    seen_metric_ids: set[str] = set()
    for idx, m_prop in enumerate(proposal.success_metrics):
        path = f"success_metrics[{idx}]"
        if m_prop.metric_id in seen_metric_ids:
            issue = GroundingValidationIssue(
                severity="error",
                code="duplicate_metric_id",
                path=f"{path}.metric_id",
                message=f"Duplicate metric_id {m_prop.metric_id!r} rejected.",
                invalid_ids=(m_prop.metric_id,),
            )
            _record_rejection(
                rejected,
                item_issues,
                item_id=m_prop.metric_id,
                section="success_metrics",
                title_or_statement=m_prop.name,
                epistemic_type=m_prop.epistemic_type,
                issues=[issue],
            )
            continue
        try:
            met = MVPSuccessMetric.model_validate(m_prop.model_dump())
        except ValidationError as exc:
            err_issues = [
                GroundingValidationIssue(
                    severity="error",
                    code="schema_invariant_violation",
                    path=path,
                    message=str(e.get("msg", "Metric validation failed.")),
                )
                for e in exc.errors()
            ]
            _record_rejection(
                rejected,
                item_issues,
                item_id=m_prop.metric_id,
                section="success_metrics",
                title_or_statement=m_prop.name,
                epistemic_type=m_prop.epistemic_type,
                issues=err_issues,
            )
            continue

        m_issues = _validate_item_grounding(met, path=path, research_input=research_input)
        m_issues.extend(_check_metric_numerical_benchmark(met, research_input, path))
        if (
            met.related_experiment_id is not None
            and met.related_experiment_id not in seen_exp_ids
        ):
            m_issues.append(
                GroundingValidationIssue(
                    severity="error",
                    code="unknown_related_experiment_id",
                    path=f"{path}.related_experiment_id",
                    message=(
                        f"Metric {met.metric_id!r} references unknown or rejected "
                        f"experiment_id {met.related_experiment_id!r}."
                    ),
                    invalid_ids=(met.related_experiment_id,),
                )
            )
        rejecting = [i for i in m_issues if _issue_rejects_item(i)]
        if rejecting:
            _record_rejection(
                rejected,
                item_issues,
                item_id=met.metric_id,
                section="success_metrics",
                title_or_statement=met.name,
                epistemic_type=met.epistemic_type,
                issues=rejecting,
            )
            continue
        item_issues.extend(m_issues)
        seen_metric_ids.add(met.metric_id)
        metrics.append(met)

    # 7. Dependencies
    dependencies: list[MVPDependencyItem] = []
    seen_dep_ids: set[str] = set()
    for idx, d_prop in enumerate(proposal.dependencies):
        path = f"dependencies[{idx}]"
        if d_prop.dependency_id in seen_dep_ids:
            issue = GroundingValidationIssue(
                severity="error",
                code="duplicate_dependency_id",
                path=f"{path}.dependency_id",
                message=f"Duplicate dependency_id {d_prop.dependency_id!r} rejected.",
                invalid_ids=(d_prop.dependency_id,),
            )
            _record_rejection(
                rejected,
                item_issues,
                item_id=d_prop.dependency_id,
                section="dependencies",
                title_or_statement=d_prop.title,
                epistemic_type=d_prop.epistemic_type,
                issues=[issue],
            )
            continue
        try:
            dep = MVPDependencyItem.model_validate(d_prop.model_dump())
        except ValidationError as exc:
            err_issues = [
                GroundingValidationIssue(
                    severity="error",
                    code="schema_invariant_violation",
                    path=path,
                    message=str(e.get("msg", "Dependency validation failed.")),
                )
                for e in exc.errors()
            ]
            _record_rejection(
                rejected,
                item_issues,
                item_id=d_prop.dependency_id,
                section="dependencies",
                title_or_statement=d_prop.title,
                epistemic_type=d_prop.epistemic_type,
                issues=err_issues,
            )
            continue
        d_issues = _validate_item_grounding(dep, path=path, research_input=research_input)
        rejecting = [i for i in d_issues if _issue_rejects_item(i)]
        if rejecting:
            _record_rejection(
                rejected,
                item_issues,
                item_id=dep.dependency_id,
                section="dependencies",
                title_or_statement=dep.title,
                epistemic_type=dep.epistemic_type,
                issues=rejecting,
            )
            continue
        item_issues.extend(d_issues)
        seen_dep_ids.add(dep.dependency_id)
        dependencies.append(dep)

    # 8. Assumptions (validate related refs + carry forward Phase 1 assumptions)
    assumptions: list[StrategicAssumption] = []
    seen_assumption_keys: set[str] = set()
    for idx, assumption in enumerate(proposal.assumptions):
        key = assumption.statement.strip().casefold()
        if key in seen_assumption_keys:
            continue
        ref_issues = validate_evidence_refs(
            assumption.related_evidence_refs,
            research_input,
            path=f"assumptions[{idx}].related_evidence_refs",
            epistemic_type="assumption_or_hypothesis",
        )
        if any(i.severity == "error" for i in ref_issues):
            _record_rejection(
                rejected,
                item_issues,
                item_id=f"assumption:{idx}",
                section="assumptions",
                title_or_statement=assumption.statement,
                epistemic_type="assumption_or_hypothesis",
                issues=ref_issues,
            )
            continue
        item_issues.extend(ref_issues)
        seen_assumption_keys.add(key)
        assumptions.append(assumption)

    for p1_assumption in research_input.aggregated_research.assumptions:
        cleaned = p1_assumption.strip()
        if cleaned and cleaned.casefold() not in seen_assumption_keys:
            seen_assumption_keys.add(cleaned.casefold())
            assumptions.append(
                StrategicAssumption(
                    statement=cleaned,
                    rationale="Carried forward from Phase 1 research assumptions.",
                )
            )

    ctx_missing, ctx_limitations = _missing_context_notes(research_input)
    missing_information = _dedupe_strings(
        [
            *proposal.missing_information,
            *research_input.missing_information,
            *research_input.research_gaps,
            *ctx_missing,
        ]
    )
    limitations = _dedupe_strings(
        [
            *proposal.limitations,
            *research_input.readiness.required_limitations,
            *ctx_limitations,
        ]
    )
    if rejected:
        limitations = _dedupe_strings(
            [
                *limitations,
                (
                    f"{len(rejected)} proposed MVP recommendation item(s) failed "
                    "deterministic grounding or rule validation and were excluded; see "
                    "execution_metadata.rejected_items."
                ),
            ]
        )

    retained_count = (
        (1 if problem_solution is not None else 0)
        + (1 if early_adopter is not None else 0)
        + len(prioritized_features)
        + (1 if mvp_scope is not None else 0)
        + len(experiments)
        + len(metrics)
        + len(dependencies)
    )
    proposed_count = (
        (1 if proposal.problem_solution is not None else 0)
        + (1 if proposal.early_adopter_profile is not None else 0)
        + len(proposal.core_features)
        + (1 if proposal.mvp_scope is not None else 0)
        + len(proposal.validation_experiments)
        + len(proposal.success_metrics)
        + len(proposal.dependencies)
    )

    if proposed_count > 0 and retained_count == 0 and rejected:
        return MVPRecommendationResponse(
            execution_status="failed",
            status="unavailable",
            summary=None,
            confidence="insufficient",
            assumptions=assumptions,
            missing_information=missing_information,
            limitations=_dedupe_strings(
                [
                    *limitations,
                    "All proposed MVP recommendation items failed deterministic grounding.",
                ]
            ),
            available_research_domains=list(research_input.available_domains),
            missing_research_domains=list(research_input.missing_domains),
            execution_metadata=MVPExecutionMetadata(
                mode=mode,
                provider=provider,
                model=model,
                fallback_used=fallback_used,
                attempted_providers=list(attempted_providers),
                fallback_reason=fallback_reason,
                grounding_passed=False,
                grounding_error_count=sum(
                    1 for i in item_issues if _issue_rejects_item(i)
                ),
                grounding_warning_count=sum(
                    1 for i in item_issues if not _issue_rejects_item(i)
                ),
                rejected_items_count=len(rejected),
                rejected_items=rejected,
                grounding_issues=item_issues,
                digest_truncation_notes=list(digest_truncation_notes),
                error_code="grounding_validation_failed",
                error_message=(
                    "All proposed MVP items failed deterministic grounding validation."
                ),
            ),
        )

    readiness = research_input.readiness
    analysis_status: StrategicAnalysisStatus = proposal.status
    execution_status: MVPExecutionStatus = "succeeded"
    confidence: EvidenceConfidence = proposal.confidence

    if retained_count == 0:
        analysis_status = "insufficient_evidence"
        execution_status = "insufficient_evidence"
        confidence = "insufficient"
        if not limitations and not missing_information:
            limitations.append(
                "Available Phase 1 research did not support grounded MVP recommendations."
            )
    else:
        if rejected:
            execution_status = "partial"
            analysis_status = "partial"
            confidence = _cap_confidence(confidence, "low")
        elif readiness.readiness_level in ("partial_coverage", "limited_evidence"):
            if analysis_status == "completed":
                analysis_status = "partial"
            confidence = _cap_confidence(confidence, "medium")
            if readiness.readiness_level == "limited_evidence":
                confidence = _cap_confidence(confidence, "low")
        elif analysis_status in ("insufficient_evidence", "unavailable"):
            execution_status = "insufficient_evidence"
            confidence = "insufficient"

        if analysis_status in ("completed", "partial") and confidence == "insufficient":
            confidence = "low"

    prob_finding, sol_finding = _to_base_problem_and_solution(problem_solution)
    ea_findings = _to_base_early_adopter_findings(early_adopter)

    draft = MVPRecommendationResponse(
        execution_status=execution_status,
        status=analysis_status,
        summary=proposal.summary,
        confidence=confidence,
        problem_solution=problem_solution,
        early_adopter_profile=early_adopter,
        problem_addressed=prob_finding,
        proposed_initial_solution=sol_finding,
        target_early_adopters=ea_findings,
        core_features=prioritized_features,
        prioritized_roadmap=roadmap,
        mvp_scope=mvp_scope,
        validation_experiments=experiments,
        success_metrics=metrics,
        dependencies=dependencies,
        assumptions=assumptions,
        missing_information=missing_information,
        limitations=limitations,
        available_research_domains=list(research_input.available_domains),
        missing_research_domains=list(research_input.missing_domains),
        execution_metadata=MVPExecutionMetadata(
            mode=mode,
            provider=provider,
            model=model,
            fallback_used=fallback_used,
            attempted_providers=list(attempted_providers),
            fallback_reason=fallback_reason,
            rejected_items_count=len(rejected),
            rejected_items=rejected,
            digest_truncation_notes=list(digest_truncation_notes),
        ),
    )

    candidate = draft.model_copy(
        update={"evidence_refs": _collect_all_mvp_evidence_refs(draft)}
    )

    final_report, final_issues = _revalidate_final_response(candidate, research_input)
    all_diagnostics = [*item_issues, *[i for i in final_issues if i not in item_issues]]
    final_errors = [i for i in final_issues if _issue_rejects_item(i)]
    grounding_ok = final_report.is_valid and not final_errors and not rejected

    final_meta = candidate.execution_metadata.model_copy(
        update={
            "grounding_passed": grounding_ok,
            "grounding_error_count": sum(
                1 for i in all_diagnostics if _issue_rejects_item(i)
            ),
            "grounding_warning_count": sum(
                1 for i in all_diagnostics if not _issue_rejects_item(i)
            ),
            "grounding_issues": all_diagnostics,
        }
    )

    if final_errors:
        return candidate.model_copy(
            update={
                "execution_status": "failed",
                "status": "unavailable",
                "confidence": "insufficient",
                "execution_metadata": final_meta.model_copy(
                    update={
                        "grounding_passed": False,
                        "error_code": "grounding_validation_failed",
                        "error_message": (
                            "Final deterministic grounding revalidation detected errors."
                        ),
                    }
                ),
            }
        )

    return candidate.model_copy(update={"execution_metadata": final_meta})


# ---------------------------------------------------------------------------
# Deterministic DEMO Mode Proposal Builder (Illustrative, Grounded, No Live Calls)
# ---------------------------------------------------------------------------


def _generate_demo_proposal(research_input: Phase2ResearchInput) -> MVPRecommendationLLMOutput:
    """Build deterministic, clearly labelled illustrative MVP recommendations in DEMO mode.

    Uses only supplied Phase 1 evidence and explicit assumptions; never invents
    customer demographics, validated demand, or evidence-backed financial benchmarks.
    """
    bundle = research_input.aggregated_research
    readiness = research_input.readiness
    idea = research_input.normalized_idea
    geo = (research_input.target_geography or "").strip()
    customer = (research_input.target_customer or "").strip()

    # Locate grounded Phase 1 signals without upgrading inferences or syntheses.
    competitor_claims = [
        c
        for c in bundle.claims
        if c.epistemic_type == "source_attributed"
        and c.category in ("competitor_identity", "competitor_offering")
    ]
    pain_or_gap_claims = [
        c
        for c in bundle.claims
        if c.category in ("customer_pain_point", "market_gap", "competitor_weakness")
    ]
    first_source = bundle.canonical_sources[0] if bundle.canonical_sources else None
    primary_source_refs = (
        StrategicEvidenceRef(canonical_source_ids=[first_source.canonical_source_id])
        if first_source is not None
        else StrategicEvidenceRef()
    )

    existing_alternatives = _dedupe_strings(
        [
            f"{c.subject} ({c.text[:140]})" if c.subject else c.text[:140]
            for c in competitor_claims[:3]
        ]
    )

    ps_refs = (
        StrategicEvidenceRef(
            canonical_source_ids=list(pain_or_gap_claims[0].canonical_source_ids),
            claim_ids=[pain_or_gap_claims[0].claim_id],
        )
        if pain_or_gap_claims
        else primary_source_refs
    )
    target_user_label = customer or "Unspecified initial customer segment (requires definition)"

    problem_solution = _LLMProposedProblemSolution(
        problem_statement=(
            pain_or_gap_claims[0].text
            if pain_or_gap_claims
            else f"Unvalidated problem hypothesis derived from startup submission: {idea}"
        ),
        target_user_segment=target_user_label,
        existing_alternatives=existing_alternatives,
        proposed_solution=(
            f"Narrow single-workflow MVP addressing the core need in '{idea}' without "
            "full production-scale automation."
        ),
        solution_rationale=(
            "Illustrative DEMO scoping: start with the smallest testable workflow to "
            "validate core user value before investing in secondary modules."
        ),
        validation_status="partially_evidenced" if pain_or_gap_claims else "unvalidated",
        epistemic_type="strategic_recommendation",
        evidence_refs=ps_refs,
        supporting_assumptions=[
            "Target users experience the submitted problem frequently enough to test a "
            "minimal workflow."
        ],
        unresolved_questions=_dedupe_strings(
            [
                *bundle.missing_information[:3],
                "What exact workflow friction makes users switch from current alternatives?",
            ]
        ),
        uncertainty_note=(
            "Illustrative DEMO recommendation; problem severity and solution fit require "
            "direct customer validation."
        ),
        confidence="low",
    )

    early_adopter = _LLMProposedEarlyAdopter(
        segment_name=customer or "Narrowest accessible early-adopter cohort (TBD)",
        user_characteristics=(
            [f"Explicitly targeted by founder submission: {customer}"]
            if customer
            else ["No customer characteristics supplied; avoid guessing demographics."]
        ),
        unmet_need=(
            pain_or_gap_claims[0].text
            if pain_or_gap_claims
            else f"Core unmet need hypothesized in '{idea}'."
        ),
        why_target_first=(
            "Starting with the explicitly stated customer cohort (or a single local cohort "
            "once defined) minimizes onboarding complexity during initial MVP validation."
        ),
        adoption_barriers=_dedupe_strings(
            [
                (
                    f"Switching friction from existing alternatives "
                    f"({competitor_claims[0].subject})."
                    if competitor_claims and competitor_claims[0].subject
                    else None
                ),
                "Unverified willingness to adopt a new workflow or share operational data.",
            ]
        ),
        epistemic_type="strategic_recommendation",
        evidence_refs=ps_refs,
        supporting_assumptions=[
            "Early adopters are reachable directly for hands-on pilot onboarding."
        ],
        validation_method="Conduct structured workflow audits with 10-15 target participants.",
        uncertainty_note=(
            "Illustrative DEMO profile; buyer persona attributes are not yet validated."
        ),
        confidence="low",
    )

    # Features: minimal must_have foundation + core workflow + should_have + could_have + deferred.
    features: list[_LLMProposedFeature] = [
        _LLMProposedFeature(
            feature_id="feat_1",
            name="Minimal user input & data capture",
            description=(
                "Lightweight onboarding and input capture required to run the core MVP "
                "workflow for one primary use case."
            ),
            user_problem_addressed="Enables users to supply minimal context without heavy setup.",
            priority="must_have",
            rationale="Prerequisite capability required before the core value output can run.",
            value_proposition_necessity="essential",
            hypothesis_test_importance="primary",
            implementation_complexity="low",
            depends_on_feature_ids=[],
            technical_or_operational_dependencies=[
                "Basic structured input form or manual CSV/template ingestion."
            ],
            epistemic_type="strategic_recommendation",
            evidence_refs=primary_source_refs,
            supporting_assumptions=[
                "Early adopters can provide minimal workflow inputs during a pilot."
            ],
            uncertainty_note="Illustrative DEMO MVP feature pending user workflow verification.",
            confidence="low",
        ),
        _LLMProposedFeature(
            feature_id="feat_2",
            name="Core value-proposition workflow output",
            description=(
                f"Deliver the single primary outcome promised by '{idea}' for a narrow "
                "pilot scope so users can evaluate real utility."
            ),
            user_problem_addressed=(
                "Directly tests whether the proposed solution solves the core pain."
            ),
            priority="must_have",
            rationale="Essential to validate the startup's primary value hypothesis.",
            value_proposition_necessity="essential",
            hypothesis_test_importance="primary",
            implementation_complexity="medium",
            depends_on_feature_ids=["feat_1"],
            epistemic_type="strategic_recommendation",
            evidence_refs=ps_refs,
            supporting_assumptions=[
                "Delivering this single core workflow is sufficient to test repeat usage."
            ],
            uncertainty_note="Illustrative DEMO MVP feature; exact UX depends on user discovery.",
            confidence="low",
        ),
        _LLMProposedFeature(
            feature_id="feat_3",
            name="Feedback & usage instrumentation",
            description=(
                "Simple event logging and qualitative feedback prompt tied to each core "
                "workflow run."
            ),
            user_problem_addressed="Captures objective validation signals during the pilot.",
            priority="should_have",
            rationale="Helpful for measuring retention and diagnosing drop-offs after core launch.",
            value_proposition_necessity="supporting",
            hypothesis_test_importance="secondary",
            implementation_complexity="low",
            depends_on_feature_ids=["feat_2"],
            epistemic_type="strategic_recommendation",
            supporting_assumptions=[
                "Instrumenting core runs enables objective go/no-go evaluation."
            ],
            uncertainty_note=(
                "Illustrative DEMO recommendation; lightweight manual tracking can substitute."
            ),
            confidence="low",
        ),
        _LLMProposedFeature(
            feature_id="feat_4",
            name="Export & lightweight workflow handoff",
            description=(
                "Simple export of MVP outputs so users can act on them inside existing tools."
            ),
            user_problem_addressed="Reduces friction with incumbent workflows.",
            priority="could_have",
            rationale="Optional convenience once core output accuracy is validated.",
            value_proposition_necessity="supporting",
            hypothesis_test_importance="low",
            implementation_complexity="low",
            depends_on_feature_ids=["feat_2"],
            epistemic_type="assumption_or_hypothesis",
            uncertainty_note="Optional enhancement; defer if manual handoff works in pilot.",
            confidence="low",
        ),
        _LLMProposedFeature(
            feature_id="feat_5",
            name="Full enterprise automation, billing suite, and multi-tenant admin",
            description=(
                "Comprehensive production-scale integrations, automated billing, role "
                "hierarchies, and multi-region infrastructure."
            ),
            user_problem_addressed="Scaling concerns irrelevant to initial value validation.",
            priority="deferred",
            rationale="Intentionally excluded to keep the MVP small and fast to validate.",
            value_proposition_necessity="non_essential",
            hypothesis_test_importance="low",
            implementation_complexity="high",
            depends_on_feature_ids=["feat_2"],
            epistemic_type="strategic_recommendation",
            supporting_assumptions=[
                "Building full-scale infrastructure before validating demand increases waste."
            ],
            uncertainty_note="Deferred until core pilot hypotheses pass validation criteria.",
            confidence="low",
        ),
    ]

    mvp_scope = _LLMProposedScope(
        mvp_objective=(
            f"Validate whether {target_user_label} achieve measurable value from one "
            "narrow core workflow before building a full product."
        ),
        core_user_journey=[
            "User provides minimal workflow input (feat_1).",
            "System generates or delivers the single core value output (feat_2).",
            "User acts on the output and confirms whether it resolved their immediate need.",
        ],
        in_scope=[
            "Single primary workflow (feat_1 + feat_2)",
            "Manual or assisted onboarding for initial pilot participants",
        ],
        out_of_scope=[
            "Full enterprise automation and billing suite (feat_5)",
            "Broad multi-segment customization",
        ],
        minimum_implementation_boundaries=[
            "Limit initial release to one primary workflow and a bounded pilot cohort.",
            "Prefer manual/concierge steps behind the scenes where full automation is unvalidated.",
        ],
        critical_dependencies=[
            "Access to real early-adopter participants willing to run the pilot workflow."
        ],
        explicit_non_goals=[
            "Feature parity with established incumbents during initial validation",
            "Automated multi-region scaling",
        ],
        scope_rationale="Keeps initial build focused on testing one core value hypothesis.",
        epistemic_type="strategic_recommendation",
        evidence_refs=primary_source_refs,
        supporting_assumptions=[
            "One narrow workflow can cleanly test core willingness to use and retain."
        ],
        uncertainty_note="Illustrative DEMO scope; refine after initial customer interviews.",
        confidence="low",
    )

    experiments = [
        _LLMProposedExperiment(
            experiment_id="exp_1",
            name="Concierge / guided pilot test of core workflow",
            experiment_type="pilot_program",
            hypothesis_tested=(
                "Target early adopters will actively complete the core workflow and report "
                "actionable value over a short pilot period."
            ),
            what_is_tested="Core problem-solution fit and repeat workflow engagement.",
            method=(
                "Onboard a small cohort of target users to run the minimal workflow "
                "(feat_1 + feat_2) on real tasks and observe completion and repeat use."
            ),
            target_audience=target_user_label,
            required_resources=[
                "Minimal working prototype or concierge workflow",
                "Founder time for direct onboarding and observation",
            ],
            success_criteria=(
                "Proposed experimental threshold: majority of active pilot participants "
                "complete the core workflow repeatedly and request continued access."
            ),
            failure_criteria=(
                "Participants abandon setup or fail to act on outputs despite hands-on "
                "onboarding support."
            ),
            primary_metric_name="Core workflow repeat completion rate",
            epistemic_type="strategic_recommendation",
            evidence_refs=ps_refs,
            supporting_assumptions=[
                "Direct pilot observation surfaces adoption friction faster than surveys alone."
            ],
            uncertainty_note=(
                "Illustrative DEMO experiment; cohort size and duration require founder tuning."
            ),
            confidence="low",
        )
    ]

    metrics = [
        _LLMProposedMetric(
            metric_id="met_1",
            name="Core workflow repeat completion rate",
            category="retention",
            definition=(
                "Share of onboarded pilot users who complete the core workflow more than "
                "once within the pilot window."
            ),
            why_it_matters="Measures genuine recurring utility rather than one-time curiosity.",
            measurement_method="Track completed workflow runs per unique pilot participant.",
            related_experiment_id="exp_1",
            target_threshold=(
                "Proposed experimental threshold: >= 40% repeat completion "
                "(requires founder validation)"
            ),
            target_basis="proposed_experimental_threshold",
            epistemic_type="assumption_or_hypothesis",
            uncertainty_note=(
                "No retrieved industry benchmark; threshold is an illustrative hypothesis."
            ),
            confidence="low",
        ),
        _LLMProposedMetric(
            metric_id="met_2",
            name="Problem-solution validation confirmation",
            category="customer_validation",
            definition=(
                "Proportion of pilot participants confirming the MVP output resolved or "
                "meaningfully reduced the targeted problem."
            ),
            why_it_matters="Directly tests whether the MVP addresses an acute user need.",
            measurement_method="Structured post-workflow feedback log paired with usage records.",
            related_experiment_id="exp_1",
            target_threshold=None,
            target_basis="not_set",
            epistemic_type="strategic_recommendation",
            supporting_assumptions=[
                "Pairing qualitative confirmation with usage prevents false-positive survey bias."
            ],
            uncertainty_note="Illustrative DEMO metric without verified numeric target.",
            confidence="low",
        ),
    ]

    dependencies: list[_LLMProposedDependency] = [
        _LLMProposedDependency(
            dependency_id="dep_1",
            category="customer_acquisition_access",
            title="Direct access to initial early-adopter pilot cohort",
            statement=(
                "Executing MVP validation depends on reaching real participants matching "
                f"{target_user_label}."
            ),
            criticality="blocking",
            mitigation_or_workaround=(
                "Recruit design partners directly through warm outreach or local communities "
                "before writing production code."
            ),
            epistemic_type="assumption_or_hypothesis",
            validation_method="Confirm at least 5-10 committed pilot participants pre-build.",
            confidence="low",
        ),
        _LLMProposedDependency(
            dependency_id="dep_2",
            category="regulatory_prerequisites",
            title="Unverified regulatory and data-handling prerequisites",
            statement=(
                "Phase 1 research did not retrieve specific legal or regulatory compliance "
                f"requirements for this MVP in {geo or 'the target geography'}."
            ),
            criticality="unknown",
            epistemic_type="insufficient_evidence",
            missing_information_needed=(
                f"Applicable licensing, privacy, and compliance rules in "
                f"{geo or 'the target geography'}."
            ),
            confidence="insufficient",
        ),
    ]

    demo_limitations = _dedupe_strings(
        [
            "DEMO mode produces deterministic illustrative MVP recommendations and is not "
            "an AI-synthesized live strategy.",
            *readiness.required_limitations,
        ]
    )

    return MVPRecommendationLLMOutput(
        status="partial",
        summary=(
            f"Deterministic DEMO illustrative MVP recommendation for '{idea}' grounded "
            f"in {len(bundle.canonical_sources)} canonical source(s) and "
            f"{len(bundle.claims)} claim(s)."
        ),
        confidence="low",
        problem_solution=problem_solution,
        early_adopter_profile=early_adopter,
        core_features=features,
        mvp_scope=mvp_scope,
        validation_experiments=experiments,
        success_metrics=metrics,
        dependencies=dependencies,
        assumptions=[
            StrategicAssumption(
                statement=a,
                rationale="Carried forward from Phase 1 research assumptions.",
            )
            for a in bundle.assumptions
        ],
        missing_information=list(bundle.missing_information),
        limitations=demo_limitations,
        available_research_domains=list(research_input.available_domains),
        missing_research_domains=list(research_input.missing_domains),
    )


# ---------------------------------------------------------------------------
# Controlled Short-Circuit & Failure Responses
# ---------------------------------------------------------------------------


def _insufficient_evidence_response(
    research_input: Phase2ResearchInput,
    *,
    mode: MVPExecutionMode,
) -> MVPRecommendationResponse:
    """Short-circuit response when Phase 1 produced no usable evidence (zero LLM calls)."""
    ctx_missing, ctx_limitations = _missing_context_notes(research_input)
    missing_info = _dedupe_strings(
        [
            "No usable Phase 1 research evidence (sources or claims) was available.",
            *research_input.missing_information,
            *research_input.research_gaps,
            *ctx_missing,
        ]
    )
    limitations = _dedupe_strings(
        [
            *research_input.readiness.required_limitations,
            *ctx_limitations,
            "Short-circuited MVP recommendation without invoking an LLM because "
            "no usable Phase 1 evidence exists.",
        ]
    )
    response = MVPRecommendationResponse(
        execution_status="insufficient_evidence",
        status="insufficient_evidence",
        summary=None,
        confidence="insufficient",
        assumptions=[
            StrategicAssumption(
                statement=a,
                rationale="Carried forward from Phase 1 research assumptions.",
            )
            for a in research_input.aggregated_research.assumptions
        ],
        missing_information=missing_info,
        limitations=limitations,
        available_research_domains=list(research_input.available_domains),
        missing_research_domains=list(research_input.missing_domains),
        execution_metadata=MVPExecutionMetadata(
            mode=mode,
            provider=None,
            model=None,
            short_circuited=True,
            short_circuit_reason="no_usable_research_evidence",
            grounding_passed=True,
        ),
    )
    report, issues = _revalidate_final_response(response, research_input)
    return response.model_copy(
        update={
            "execution_metadata": response.execution_metadata.model_copy(
                update={
                    "grounding_passed": report.is_valid
                    and not any(_issue_rejects_item(i) for i in issues),
                    "grounding_error_count": sum(
                        1 for i in issues if _issue_rejects_item(i)
                    ),
                    "grounding_warning_count": sum(
                        1 for i in issues if not _issue_rejects_item(i)
                    ),
                    "grounding_issues": issues,
                }
            )
        }
    )


def _failure_response(
    *,
    mode: MVPExecutionMode,
    error_code: str,
    error_message: str,
    research_input: Phase2ResearchInput | None = None,
    attempted_providers: Sequence[str] = (),
    fallback_reason: str | None = None,
) -> MVPRecommendationResponse:
    limitations: list[str] = [error_message]
    missing_info: list[str] = []
    avail_domains = []
    miss_domains = []
    assumptions: list[StrategicAssumption] = []

    if research_input is not None:
        ctx_missing, ctx_limitations = _missing_context_notes(research_input)
        limitations = _dedupe_strings(
            [error_message, *research_input.readiness.required_limitations, *ctx_limitations]
        )
        missing_info = _dedupe_strings(
            [*research_input.missing_information, *research_input.research_gaps, *ctx_missing]
        )
        avail_domains = list(research_input.available_domains)
        miss_domains = list(research_input.missing_domains)
        assumptions = [
            StrategicAssumption(
                statement=a,
                rationale="Carried forward from Phase 1 research assumptions.",
            )
            for a in research_input.aggregated_research.assumptions
        ]

    return MVPRecommendationResponse(
        execution_status="failed",
        status="unavailable",
        summary=None,
        confidence="insufficient",
        assumptions=assumptions,
        missing_information=missing_info,
        limitations=limitations,
        available_research_domains=avail_domains,
        missing_research_domains=miss_domains,
        execution_metadata=MVPExecutionMetadata(
            mode=mode,
            provider=None,
            model=None,
            fallback_used=len(attempted_providers) > 1,
            attempted_providers=list(attempted_providers),
            fallback_reason=fallback_reason,
            grounding_passed=False,
            error_code=error_code,
            error_message=error_message,
        ),
    )


def _classify_llm_exception(
    exc: Exception,
) -> tuple[str, str, list[str], str | None]:
    """Map LLM router and provider exceptions to safe, secret-free error codes."""
    if isinstance(exc, LLMAllProvidersFailedError):
        attempted = [a.get("provider", "unknown") for a in exc.attempts]
        error_types = [a.get("error_type", "provider_error") for a in exc.attempts]
        fallback_reason = error_types[0] if error_types else None
        if error_types and all(et == "timeout" for et in error_types):
            return (
                "llm_timeout",
                "MVP Recommendation LLM analysis timed out across all configured providers.",
                attempted,
                fallback_reason,
            )
        if error_types and all(et in ("invalid_output", "validation_error") for et in error_types):
            return (
                "invalid_llm_output",
                "LLM providers returned invalid structured MVP Recommendation output.",
                attempted,
                fallback_reason,
            )
        return (
            "llm_provider_failed",
            "All configured LLM providers failed during MVP Recommendation analysis.",
            attempted,
            fallback_reason,
        )

    if isinstance(exc, (LLMInvalidOutputError, LLMOutputValidationError)):
        attempted = [a.get("provider", "unknown") for a in exc.attempts]
        fallback_reason = (
            exc.attempts[0].get("error_type") if len(exc.attempts) > 1 else None
        )
        return (
            "invalid_llm_output",
            "LLM returned malformed or schema-invalid MVP Recommendation output.",
            attempted,
            fallback_reason,
        )

    if isinstance(exc, (GeminiTimeoutError, GroqTimeoutError, TimeoutError)):
        provider_name = (
            "gemini"
            if isinstance(exc, GeminiTimeoutError)
            else ("groq" if isinstance(exc, GroqTimeoutError) else "llm")
        )
        return (
            "llm_timeout",
            "MVP Recommendation LLM request timed out before completion.",
            [provider_name],
            None,
        )

    if isinstance(exc, (GeminiProviderError, GroqProviderError, LLMRouterError)):
        provider_name = (
            "gemini"
            if isinstance(exc, GeminiProviderError)
            else ("groq" if isinstance(exc, GroqProviderError) else "llm")
        )
        return (
            "llm_provider_failed",
            "LLM provider request failed during MVP Recommendation analysis.",
            [provider_name],
            None,
        )

    return (
        "unexpected_error",
        "An unexpected error occurred during MVP Recommendation analysis.",
        [],
        None,
    )


# ---------------------------------------------------------------------------
# Phase 2 MVP Recommendation Agent
# ---------------------------------------------------------------------------


class MVPRecommendationAgent:
    """Evidence-grounded Phase 2 MVP Recommendation Agent.

    Consumes `Phase2ResearchInput` only. Performs zero independent web searches
    and never invokes Phase 1 research agents or the SWOT & Risk Agent.
    """

    def __init__(
        self,
        *,
        mode: MVPExecutionMode = "demo",
        llm_service: LLMFallbackService | None = None,
        prompt_path: Path | None = None,
        temperature: float = 0.2,
    ) -> None:
        if mode not in ("demo", "live"):
            raise ValueError(f"Unsupported MVPRecommendationAgent mode: {mode!r}.")
        self._mode: MVPExecutionMode = mode
        self._llm_service = llm_service
        self._prompt_path = prompt_path
        self._temperature = temperature

    @property
    def mode(self) -> MVPExecutionMode:
        return self._mode

    def _get_llm_service(self) -> LLMFallbackService:
        if self._llm_service is None:
            self._llm_service = LLMFallbackService()
        return self._llm_service

    def run(
        self,
        research_input: Phase2ResearchInput | None,
    ) -> MVPRecommendationResponse:
        """Execute MVP Recommendation analysis synchronously from `Phase2ResearchInput`."""
        if not isinstance(research_input, Phase2ResearchInput):
            return _failure_response(
                mode=self._mode,
                error_code="invalid_research_input",
                error_message=(
                    "MVP Recommendation analysis requires a valid Phase2ResearchInput."
                ),
            )

        if not research_input.readiness.can_run_strategic_analysis:
            return _insufficient_evidence_response(
                research_input,
                mode=self._mode,
            )

        try:
            if self._mode == "demo":
                proposal = _generate_demo_proposal(research_input)
                return _ground_and_assemble_response(
                    proposal,
                    research_input=research_input,
                    mode="demo",
                    provider="demo",
                    model="deterministic-mvp-v1",
                    attempted_providers=["demo"],
                )

            digest = build_mvp_research_digest(research_input)
            truncation_notes = list(digest.get("digest_truncation_notes", []))
            system_prompt = load_mvp_system_prompt(self._prompt_path)
            user_prompt = _format_user_prompt(digest)

            llm_service = self._get_llm_service()
            gen_result = llm_service.generate_structured(
                prompt=user_prompt,
                system_instruction=system_prompt,
                response_schema=MVPRecommendationLLMOutput,
                temperature=self._temperature,
            )
            llm_meta: LLMExecutionMetadata = gen_result.metadata
            return _ground_and_assemble_response(
                gen_result.data,
                research_input=research_input,
                mode="live",
                provider=llm_meta.provider,
                model=llm_meta.model,
                digest_truncation_notes=truncation_notes,
                fallback_used=llm_meta.fallback_used,
                attempted_providers=llm_meta.attempted_providers,
                fallback_reason=llm_meta.fallback_reason,
            )
        except (
            LLMRouterError,
            GeminiProviderError,
            GroqProviderError,
            TimeoutError,
            ValidationError,
        ) as exc:
            error_code, error_message, attempted, fallback_reason = (
                _classify_llm_exception(exc)
            )
            if isinstance(exc, ValidationError):
                error_code = "invalid_llm_output"
                error_message = (
                    "Structured MVP Recommendation response failed Pydantic validation."
                )
            logger.warning(
                "MVPRecommendationAgent execution failed with %s (mode=%s, attempted=%s)",
                error_code,
                self._mode,
                attempted,
            )
            return _failure_response(
                mode=self._mode,
                error_code=error_code,
                error_message=error_message,
                research_input=research_input,
                attempted_providers=attempted,
                fallback_reason=fallback_reason,
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                "Unexpected error in MVPRecommendationAgent (mode=%s)", self._mode
            )
            return _failure_response(
                mode=self._mode,
                error_code="unexpected_error",
                error_message=(
                    "An unexpected error occurred during MVP Recommendation analysis."
                ),
                research_input=research_input,
            )

    async def arun(
        self,
        research_input: Phase2ResearchInput | None,
    ) -> MVPRecommendationResponse:
        """Async wrapper executing `run()` off the event loop with cooperative cancellation."""
        return await run_in_cancellable_thread(self.run, research_input)


__all__ = [
    "DEFAULT_MVP_PROMPT_PATH",
    "MVPRecommendationAgent",
    "build_mvp_research_digest",
    "load_mvp_system_prompt",
    "prioritize_features",
]
