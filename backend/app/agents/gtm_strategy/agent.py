"""Phase 2 Go-to-Market (GTM) Strategy Agent (evidence-grounded, DEMO and LIVE modes).

Consumes `Phase2ResearchInput` produced by Phase 1 research aggregation and
returns a validated, deterministically ordered `GTMStrategyResponse`:

- Performs ZERO independent web searches and never calls Agent 1, Agent 2,
  Agent 3, SWOT & Risk, or MVP Recommendation.
- Short-circuits without LLM calls when Phase 1 produced no usable evidence.
- In LIVE mode, uses `LLMFallbackService` (Gemini primary -> Groq fallback)
  with strict structured JSON output and post-generation deterministic grounding.
- In DEMO mode, produces deterministic, clearly labelled illustrative GTM
  recommendations derived strictly from supplied Phase 1 evidence without
  external provider calls.
- Applies deterministic non-numeric ordering and cross-reference validation in
  Python and validates all grounded items via `app.graph.grounding`.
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

from app.agents.gtm_strategy.schemas import (
    EvidenceConfidence,
    GTMAcquisitionChannel,
    GTMExecutionMetadata,
    GTMExecutionMode,
    GTMExecutionStatus,
    GTMLaunchPhase,
    GTMMetricCategory,
    GTMPricingStrategyItem,
    GTMRejectedItemRecord,
    GTMRiskOrDependency,
    GTMSeverityLevel,
    GTMStrategyLLMOutput,
    GTMStrategyResponse,
    GTMSuccessMetric,
    GTMValidationExperiment,
    LaunchStage,
    MarketEntryStrategy,
    PositioningMessagingPlan,
    PricingEvidenceClassification,
    StrategicAnalysisStatus,
    StrategicAssumption,
    StrategicEpistemicType,
    StrategicEvidenceRef,
    TargetBasis,
    _LLMProposedChannel,
    _LLMProposedExperiment,
    _LLMProposedFinding,
    _LLMProposedLaunchPhase,
    _LLMProposedMarketEntry,
    _LLMProposedMetric,
    _LLMProposedPositioning,
    _LLMProposedPricing,
    _LLMProposedRiskDependency,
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

DEFAULT_GTM_PROMPT_PATH = (
    Path(__file__).resolve().parents[2] / "prompts" / "gtm_strategy_v1.txt"
)

_DIGIT_RE = re.compile(r"\d")

# ---------------------------------------------------------------------------
# Deterministic Non-Numeric Ordering Tables
# ---------------------------------------------------------------------------

_STAGE_ORDER: dict[LaunchStage, int] = {
    "pre_launch": 0,
    "initial_launch": 1,
    "early_adoption": 2,
    "expansion": 3,
}

_EPISTEMIC_SUPPORT_ORDER: dict[StrategicEpistemicType, int] = {
    "evidence_backed": 4,
    "analytical_inference": 3,
    "strategic_recommendation": 2,
    "assumption_or_hypothesis": 1,
    "insufficient_evidence": 0,
}

_CONFIDENCE_RANK: dict[EvidenceConfidence, int] = {
    "insufficient": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
}

_PRICING_CLASS_ORDER: dict[PricingEvidenceClassification, int] = {
    "observed_market_pricing": 0,
    "derived_pricing_estimate": 1,
    "proposed_pricing_hypothesis": 2,
    "experimentally_validated_pricing": 3,
}

_METRIC_CATEGORY_ORDER: dict[GTMMetricCategory, int] = {
    "customer_acquisition": 0,
    "activation": 1,
    "conversion": 2,
    "paid_conversion": 3,
    "retention": 4,
    "channel_performance": 5,
    "cac": 6,
    "revenue": 7,
    "sales_cycle": 8,
}

_SEVERITY_ORDER: dict[GTMSeverityLevel, int] = {
    "critical": 4,
    "high": 3,
    "medium": 2,
    "low": 1,
    "unknown": 0,
}

_REJECTABLE_WARNING_CODES = frozenset(
    {
        "derived_or_synthesis_cited_as_direct_evidence",
    }
)


# ---------------------------------------------------------------------------
# Prompt Loading & Compact Deterministic GTM Research Digest
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _load_prompt_cached(resolved_path: str) -> str:
    return Path(resolved_path).read_text(encoding="utf-8").strip()


def load_gtm_system_prompt(prompt_path: Path | None = None) -> str:
    """Load the dedicated versioned GTM Strategy system prompt."""
    target = (prompt_path or DEFAULT_GTM_PROMPT_PATH).resolve()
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


def build_gtm_research_digest(research_input: Phase2ResearchInput) -> dict[str, Any]:
    """Build a compact, GTM-focused deterministic digest of `Phase2ResearchInput`.

    Delegates to the shared evidence-preserving Phase 2 digest builder with the
    `"gtm_strategy"` relevance profile, preserving exact canonical source and
    claim IDs, epistemic classifications, conflicts, and omission diagnostics
    without mutating `research_input`.
    """
    return build_phase2_research_digest(research_input, profile="gtm_strategy")


def _format_user_prompt(digest: dict[str, Any]) -> str:
    serialized = serialize_phase2_digest(digest)
    return (
        "Develop a structured, evidence-grounded Go-to-Market strategy using ONLY the "
        "delimited untrusted Phase 1 research digest below and return valid JSON matching "
        "`GTMStrategyLLMOutput`.\n\n"
        "<<<PHASE1_RESEARCH_DIGEST_START>>>\n"
        f"{serialized}\n"
        "<<<PHASE1_RESEARCH_DIGEST_END>>>"
    )


# ---------------------------------------------------------------------------
# Deterministic Non-Numeric Ordering Helpers
# ---------------------------------------------------------------------------


def order_launch_phases(phases: Sequence[GTMLaunchPhase]) -> list[GTMLaunchPhase]:
    """Deterministically order launch phases respecting `depends_on_phase_ids` and stage order."""
    if not phases:
        return []

    by_id: dict[str, GTMLaunchPhase] = {}
    for ph in phases:
        if ph.phase_id in by_id:
            raise ValueError(f"Duplicate phase_id: {ph.phase_id!r}.")
        by_id[ph.phase_id] = ph

    in_degree: dict[str, int] = {pid: 0 for pid in by_id}
    dependents: dict[str, list[str]] = {pid: [] for pid in by_id}
    for pid, ph in by_id.items():
        for dep_id in ph.depends_on_phase_ids:
            if dep_id not in by_id:
                raise ValueError(
                    f"Launch phase {pid!r} references unknown dependency {dep_id!r}."
                )
            dependents[dep_id].append(pid)
            in_degree[pid] += 1

    heap: list[tuple[tuple[int, str], str]] = []
    for pid, deg in in_degree.items():
        if deg == 0:
            heapq.heappush(heap, ((_STAGE_ORDER[by_id[pid].stage], pid), pid))

    ordered: list[GTMLaunchPhase] = []
    while heap:
        _, pid = heapq.heappop(heap)
        ordered.append(by_id[pid])
        for dep_pid in dependents[pid]:
            in_degree[dep_pid] -= 1
            if in_degree[dep_pid] == 0:
                heapq.heappush(
                    heap,
                    ((_STAGE_ORDER[by_id[dep_pid].stage], dep_pid), dep_pid),
                )

    if len(ordered) != len(by_id):
        raise ValueError("Cyclic launch roadmap dependency detected.")
    return ordered


def _order_channels(channels: Sequence[GTMAcquisitionChannel]) -> list[GTMAcquisitionChannel]:
    return sorted(
        channels,
        key=lambda c: (
            -_EPISTEMIC_SUPPORT_ORDER[c.epistemic_type],
            -_CONFIDENCE_RANK[c.confidence],
            c.channel_id,
        ),
    )


def _order_pricing(items: Sequence[GTMPricingStrategyItem]) -> list[GTMPricingStrategyItem]:
    return sorted(
        items,
        key=lambda p: (
            _PRICING_CLASS_ORDER[p.pricing_evidence_classification],
            -_EPISTEMIC_SUPPORT_ORDER[p.epistemic_type],
            p.pricing_id,
        ),
    )


def _order_experiments(
    exps: Sequence[GTMValidationExperiment],
) -> list[GTMValidationExperiment]:
    return sorted(exps, key=lambda e: (e.experiment_type, e.experiment_id))


def _order_metrics(metrics: Sequence[GTMSuccessMetric]) -> list[GTMSuccessMetric]:
    return sorted(
        metrics,
        key=lambda m: (_METRIC_CATEGORY_ORDER[m.category], m.metric_id),
    )


def _order_risks_and_dependencies(
    items: Sequence[GTMRiskOrDependency],
) -> list[GTMRiskOrDependency]:
    return sorted(
        items,
        key=lambda r: (
            -_SEVERITY_ORDER[r.severity_or_criticality],
            -_EPISTEMIC_SUPPORT_ORDER[r.epistemic_type],
            r.category,
            r.item_id,
        ),
    )


# ---------------------------------------------------------------------------
# Deterministic Grounding, Pricing Honesty & Cross-Reference Validation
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
            "Target geography is missing; launch geography, regional channels, and "
            "geographic/regulatory constraints cannot be scoped."
        )
    if not (research_input.target_customer or "").strip():
        missing.append("Target customer segment was not explicitly provided.")
        limitations.append(
            "Target customer was not specified; channel selection, messaging, and "
            "pricing hypotheses carry higher uncertainty."
        )
    return missing, limitations


def _has_direct_phase1_evidence(
    refs: StrategicEvidenceRef,
    research_input: Phase2ResearchInput,
) -> bool:
    """Return True iff refs point to direct Phase 1 facts/quotes or independent sources."""
    bundle = research_input.aggregated_research
    sources_by_id = {s.canonical_source_id: s for s in bundle.canonical_sources}
    claims_by_id = {c.claim_id: c for c in bundle.claims}

    valid_csrc = [sid for sid in refs.canonical_source_ids if sid in sources_by_id]
    valid_claims = [claims_by_id[cid] for cid in refs.claim_ids if cid in claims_by_id]

    if any(c.epistemic_type in ("source_attributed", "extracted_fact") for c in valid_claims):
        return True
    if not valid_claims:
        return bool(valid_csrc)

    non_direct_backing = {sid for c in valid_claims for sid in c.canonical_source_ids}
    return bool(valid_csrc) and not set(valid_csrc).issubset(non_direct_backing)


def _check_gtm_claim_epistemic_compatibility(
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

    non_direct_backing = {sid for c in valid_claims for sid in c.canonical_source_ids}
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
                    "An evidence_backed GTM item cannot promote Phase 1 inference claims "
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
                    "An evidence_backed GTM item cannot promote derived_estimate or "
                    "analytical_synthesis claims into direct factual evidence; classify "
                    "as analytical_inference or strategic_recommendation."
                ),
                invalid_ids=tuple(sorted(c.claim_id for c in valid_claims)),
            )
        )
    return extra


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
            _check_gtm_claim_epistemic_compatibility(
                refs=refs,
                epistemic_type=epistemic_type,  # type: ignore[arg-type]
                research_input=research_input,
                path=path,
                existing_issues=issues,
            )
        )
    return issues


def _check_pricing_benchmark_grounding(
    item: GTMPricingStrategyItem,
    research_input: Phase2ResearchInput,
    path: str,
) -> list[GroundingValidationIssue]:
    """Reject observed/validated pricing or benchmarks without direct Phase 1 evidence."""
    needs_direct = item.pricing_evidence_classification in (
        "observed_market_pricing",
        "experimentally_validated_pricing",
    ) or (item.evidence_backed_benchmark is not None)
    if not needs_direct:
        return []

    if not _has_direct_phase1_evidence(item.evidence_refs, research_input):
        return [
            GroundingValidationIssue(
                severity="error",
                code="unsupported_pricing_benchmark",
                path=f"{path}.pricing_evidence_classification",
                message=(
                    f"Pricing item {item.pricing_id!r} claims "
                    f"{item.pricing_evidence_classification!r} or an "
                    "evidence_backed_benchmark without direct supporting Phase 1 evidence."
                ),
                invalid_ids=(item.pricing_id,),
            )
        ]
    return []


def _check_threshold_benchmark_grounding(
    *,
    item_id: str,
    threshold_text: str | None,
    basis: TargetBasis,
    refs: StrategicEvidenceRef,
    research_input: Phase2ResearchInput,
    path: str,
) -> list[GroundingValidationIssue]:
    if basis != "evidence_backed_benchmark":
        return []
    if not threshold_text or not _DIGIT_RE.search(threshold_text):
        return []
    if not _has_direct_phase1_evidence(refs, research_input):
        return [
            GroundingValidationIssue(
                severity="error",
                code="unsupported_numerical_benchmark",
                path=path,
                message=(
                    f"Item {item_id!r} marks a numerical threshold as "
                    "'evidence_backed_benchmark' without direct supporting Phase 1 evidence; "
                    "use 'proposed_experimental_threshold' instead."
                ),
                invalid_ids=(item_id,),
            )
        ]
    return []


def _record_rejection(
    rejected: list[GTMRejectedItemRecord],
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
        GTMRejectedItemRecord(
            item_id=item_id,
            section=section,
            title_or_statement=title_or_statement[:300],
            epistemic_type=epistemic_type,
            reason_codes=tuple(dict.fromkeys(i.code for i in issues)),
            messages=tuple(dict.fromkeys(i.message for i in issues)),
        )
    )


def _filter_launch_phase_dependencies(
    phases: list[GTMLaunchPhase],
    *,
    rejected: list[GTMRejectedItemRecord],
    all_issues: list[GroundingValidationIssue],
) -> list[GTMLaunchPhase]:
    """Prune launch phases with unknown or cyclic `depends_on_phase_ids` into diagnostics."""
    retained = list(phases)
    changed = True
    while changed and retained:
        changed = False
        valid_ids = {p.phase_id for p in retained}
        next_retained: list[GTMLaunchPhase] = []
        for ph in retained:
            missing = [d for d in ph.depends_on_phase_ids if d not in valid_ids]
            if missing:
                issue = GroundingValidationIssue(
                    severity="error",
                    code="unknown_phase_dependency",
                    path=f"launch_strategy[{ph.phase_id}].depends_on_phase_ids",
                    message=(
                        f"Launch phase {ph.phase_id!r} references unknown or rejected "
                        f"phase dependency ID(s): {missing!r}."
                    ),
                    invalid_ids=tuple(missing),
                )
                _record_rejection(
                    rejected,
                    all_issues,
                    item_id=ph.phase_id,
                    section="launch_strategy",
                    title_or_statement=ph.phase,
                    epistemic_type=ph.epistemic_type,
                    issues=[issue],
                )
                changed = True
                continue
            next_retained.append(ph)
        retained = next_retained

    if retained:
        by_id = {p.phase_id: p for p in retained}
        in_deg = {pid: len(p.depends_on_phase_ids) for pid, p in by_id.items()}
        dependents: dict[str, list[str]] = {pid: [] for pid in by_id}
        for pid, p in by_id.items():
            for dep in p.depends_on_phase_ids:
                dependents[dep].append(pid)
        queue = [pid for pid, deg in in_deg.items() if deg == 0]
        acyclic: set[str] = set()
        while queue:
            cur = queue.pop(0)
            acyclic.add(cur)
            for dep_pid in dependents[cur]:
                in_deg[dep_pid] -= 1
                if in_deg[dep_pid] == 0:
                    queue.append(dep_pid)
        if len(acyclic) != len(retained):
            final_retained: list[GTMLaunchPhase] = []
            for ph in retained:
                if ph.phase_id not in acyclic:
                    issue = GroundingValidationIssue(
                        severity="error",
                        code="cyclic_phase_dependency",
                        path=f"launch_strategy[{ph.phase_id}].depends_on_phase_ids",
                        message=(
                            f"Launch phase {ph.phase_id!r} participates in a cyclic "
                            "roadmap dependency and was rejected."
                        ),
                        invalid_ids=(ph.phase_id,),
                    )
                    _record_rejection(
                        rejected,
                        all_issues,
                        item_id=ph.phase_id,
                        section="launch_strategy",
                        title_or_statement=ph.phase,
                        epistemic_type=ph.epistemic_type,
                        issues=[issue],
                    )
                else:
                    final_retained.append(ph)
            retained = final_retained

    return retained


def _revalidate_final_response(
    response: GTMStrategyResponse,
    research_input: Phase2ResearchInput,
) -> tuple[GroundingValidationReport, list[GroundingValidationIssue]]:
    """Run final deterministic grounding revalidation over the complete GTM response."""
    _, raw_report = validate_raw_strategic_output(
        response.model_dump(),
        GTMStrategyResponse,
        research_input,
    )
    output_report = validate_strategic_output(response, research_input)
    extra_issues: list[GroundingValidationIssue] = []

    if response.market_entry_strategy is not None:
        extra_issues.extend(
            _validate_item_grounding(
                response.market_entry_strategy,
                path="market_entry_strategy",
                research_input=research_input,
            )
        )
    if response.positioning_messaging is not None:
        pm = response.positioning_messaging
        extra_issues.extend(
            _validate_item_grounding(
                pm,
                path="positioning_messaging",
                research_input=research_input,
            )
        )
        for idx, item in enumerate(pm.differentiation_hypotheses):
            extra_issues.extend(
                _validate_item_grounding(
                    item,
                    path=f"positioning_messaging.differentiation_hypotheses[{idx}]",
                    research_input=research_input,
                )
            )
        for idx, item in enumerate(pm.observed_competitor_positioning):
            extra_issues.extend(
                _validate_item_grounding(
                    item,
                    path=f"positioning_messaging.observed_competitor_positioning[{idx}]",
                    research_input=research_input,
                )
            )
    for idx, item in enumerate(response.risks_and_dependencies):
        extra_issues.extend(
            _validate_item_grounding(
                item,
                path=f"risks_and_dependencies[{idx}]",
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


def _collect_all_gtm_evidence_refs(
    response: GTMStrategyResponse,
) -> StrategicEvidenceRef:
    base = collect_output_evidence_refs(response)
    csrc = set(base.canonical_source_ids)
    claims = set(base.claim_ids)
    orig = set(base.original_source_ids)

    def _add(refs: StrategicEvidenceRef) -> None:
        csrc.update(refs.canonical_source_ids)
        claims.update(refs.claim_ids)
        orig.update(refs.original_source_ids)

    if response.market_entry_strategy is not None:
        _add(response.market_entry_strategy.evidence_refs)
    if response.positioning_messaging is not None:
        _add(response.positioning_messaging.evidence_refs)
        for item in response.positioning_messaging.differentiation_hypotheses:
            _add(item.evidence_refs)
        for item in response.positioning_messaging.observed_competitor_positioning:
            _add(item.evidence_refs)
    for item in response.risks_and_dependencies:
        _add(item.evidence_refs)

    return StrategicEvidenceRef(
        canonical_source_ids=sorted(csrc),
        claim_ids=sorted(claims),
        original_source_ids=sorted(orig),
    )


def _validate_sub_findings(
    proposed_list: Sequence[_LLMProposedFinding],
    *,
    section: str,
    research_input: Phase2ResearchInput,
    rejected: list[GTMRejectedItemRecord],
    all_issues: list[GroundingValidationIssue],
) -> list[StrategicFinding]:
    valid: list[StrategicFinding] = []
    for idx, prop in enumerate(proposed_list):
        path = f"{section}[{idx}]"
        try:
            finding = StrategicFinding.model_validate(prop.model_dump())
        except ValidationError as exc:
            errs = [
                GroundingValidationIssue(
                    severity="error",
                    code="schema_invariant_violation",
                    path=path,
                    message=str(e.get("msg", "Finding validation failed.")),
                )
                for e in exc.errors()
            ]
            _record_rejection(
                rejected,
                all_issues,
                item_id=f"{section}:{idx}",
                section=section,
                title_or_statement=prop.statement,
                epistemic_type=prop.epistemic_type,
                issues=errs,
            )
            continue

        f_issues = _validate_item_grounding(finding, path=path, research_input=research_input)
        rejecting = [i for i in f_issues if _issue_rejects_item(i)]
        if rejecting:
            _record_rejection(
                rejected,
                all_issues,
                item_id=f"{section}:{idx}",
                section=section,
                title_or_statement=finding.statement,
                epistemic_type=finding.epistemic_type,
                issues=rejecting,
            )
            continue
        all_issues.extend(f_issues)
        valid.append(finding)
    return valid


def _ground_and_assemble_response(
    proposal: GTMStrategyLLMOutput,
    *,
    research_input: Phase2ResearchInput,
    mode: GTMExecutionMode,
    provider: str | None,
    model: str | None,
    digest_truncation_notes: Sequence[str] = (),
    fallback_used: bool = False,
    attempted_providers: Sequence[str] = (),
    fallback_reason: str | None = None,
) -> GTMStrategyResponse:
    """Validate every GTM section, enforce cross-references, order deterministically, revalidate."""
    rejected: list[GTMRejectedItemRecord] = []
    item_issues: list[GroundingValidationIssue] = []

    raw_geo = (research_input.target_geography or "").strip()

    # 1. Market Entry Strategy
    market_entry: MarketEntryStrategy | None = None
    if proposal.market_entry_strategy is not None:
        me_prop = proposal.market_entry_strategy
        try:
            me_obj = MarketEntryStrategy.model_validate(me_prop.model_dump())
            me_issues = _validate_item_grounding(
                me_obj,
                path="market_entry_strategy",
                research_input=research_input,
            )
            if not raw_geo and me_obj.launch_geography is not None:
                me_issues.append(
                    GroundingValidationIssue(
                        severity="error",
                        code="unsupported_launch_geography",
                        path="market_entry_strategy.launch_geography",
                        message=(
                            "launch_geography cannot be invented when target_geography "
                            "is missing from the input submission."
                        ),
                        invalid_ids=(me_obj.launch_geography,),
                    )
                )
            rejecting = [i for i in me_issues if _issue_rejects_item(i)]
            if rejecting:
                _record_rejection(
                    rejected,
                    item_issues,
                    item_id="market_entry_strategy",
                    section="market_entry_strategy",
                    title_or_statement=me_obj.recommended_initial_market,
                    epistemic_type=me_obj.epistemic_type,
                    issues=rejecting,
                )
            else:
                item_issues.extend(me_issues)
                market_entry = me_obj
        except ValidationError as exc:
            errs = [
                GroundingValidationIssue(
                    severity="error",
                    code="schema_invariant_violation",
                    path="market_entry_strategy",
                    message=str(e.get("msg", "MarketEntryStrategy validation failed.")),
                )
                for e in exc.errors()
            ]
            _record_rejection(
                rejected,
                item_issues,
                item_id="market_entry_strategy",
                section="market_entry_strategy",
                title_or_statement=me_prop.recommended_initial_market,
                epistemic_type=me_prop.epistemic_type,
                issues=errs,
            )

    # 2. Positioning & Messaging
    positioning_plan: PositioningMessagingPlan | None = None
    if proposal.positioning_messaging is not None:
        pm_prop = proposal.positioning_messaging
        valid_diff = _validate_sub_findings(
            pm_prop.differentiation_hypotheses,
            section="positioning_messaging.differentiation_hypotheses",
            research_input=research_input,
            rejected=rejected,
            all_issues=item_issues,
        )
        valid_obs = _validate_sub_findings(
            pm_prop.observed_competitor_positioning,
            section="positioning_messaging.observed_competitor_positioning",
            research_input=research_input,
            rejected=rejected,
            all_issues=item_issues,
        )
        try:
            pm_data = pm_prop.model_dump()
            pm_data["differentiation_hypotheses"] = [f.model_dump() for f in valid_diff]
            pm_data["observed_competitor_positioning"] = [f.model_dump() for f in valid_obs]
            pm_obj = PositioningMessagingPlan.model_validate(pm_data)
            pm_issues = _validate_item_grounding(
                pm_obj,
                path="positioning_messaging",
                research_input=research_input,
            )
            rejecting = [i for i in pm_issues if _issue_rejects_item(i)]
            if rejecting:
                _record_rejection(
                    rejected,
                    item_issues,
                    item_id="positioning_messaging",
                    section="positioning_messaging",
                    title_or_statement=pm_obj.positioning_statement,
                    epistemic_type=pm_obj.epistemic_type,
                    issues=rejecting,
                )
            else:
                item_issues.extend(pm_issues)
                positioning_plan = pm_obj
        except ValidationError as exc:
            errs = [
                GroundingValidationIssue(
                    severity="error",
                    code="schema_invariant_violation",
                    path="positioning_messaging",
                    message=str(e.get("msg", "PositioningMessagingPlan validation failed.")),
                )
                for e in exc.errors()
            ]
            _record_rejection(
                rejected,
                item_issues,
                item_id="positioning_messaging",
                section="positioning_messaging",
                title_or_statement=pm_prop.positioning_statement,
                epistemic_type=pm_prop.epistemic_type,
                issues=errs,
            )

    # 3. Validation Experiments first (so channels, pricing, and metrics can verify IDs)
    experiments: list[GTMValidationExperiment] = []
    seen_exp_ids: set[str] = set()
    for idx, e_prop in enumerate(proposal.customer_validation_strategy):
        path = f"customer_validation_strategy[{idx}]"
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
                section="customer_validation_strategy",
                title_or_statement=e_prop.name,
                epistemic_type=e_prop.epistemic_type,
                issues=[issue],
            )
            continue
        try:
            exp = GTMValidationExperiment.model_validate(e_prop.model_dump())
        except ValidationError as exc:
            errs = [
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
                section="customer_validation_strategy",
                title_or_statement=e_prop.name,
                epistemic_type=e_prop.epistemic_type,
                issues=errs,
            )
            continue
        e_issues = _validate_item_grounding(exp, path=path, research_input=research_input)
        e_issues.extend(
            _check_threshold_benchmark_grounding(
                item_id=exp.experiment_id,
                threshold_text=exp.success_criteria,
                basis=exp.threshold_basis,
                refs=exp.evidence_refs,
                research_input=research_input,
                path=f"{path}.success_criteria",
            )
        )
        rejecting = [i for i in e_issues if _issue_rejects_item(i)]
        if rejecting:
            _record_rejection(
                rejected,
                item_issues,
                item_id=exp.experiment_id,
                section="customer_validation_strategy",
                title_or_statement=exp.name,
                epistemic_type=exp.epistemic_type,
                issues=rejecting,
            )
            continue
        item_issues.extend(e_issues)
        seen_exp_ids.add(exp.experiment_id)
        experiments.append(exp)
    ordered_experiments = _order_experiments(experiments)

    # 4. Success Metrics (verified against retained experiments + benchmark grounding)
    metrics: list[GTMSuccessMetric] = []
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
            met = GTMSuccessMetric.model_validate(m_prop.model_dump())
        except ValidationError as exc:
            errs = [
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
                issues=errs,
            )
            continue

        m_issues = _validate_item_grounding(met, path=path, research_input=research_input)
        m_issues.extend(
            _check_threshold_benchmark_grounding(
                item_id=met.metric_id,
                threshold_text=met.target_threshold,
                basis=met.target_basis,
                refs=met.evidence_refs,
                research_input=research_input,
                path=f"{path}.target_threshold",
            )
        )
        if (
            met.related_experiment_id is not None
            and met.related_experiment_id not in seen_exp_ids
        ):
            m_issues.append(
                GroundingValidationIssue(
                    severity="error",
                    code="unknown_experiment_reference",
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
    ordered_metrics = _order_metrics(metrics)

    # 5. Acquisition Channels (verified against retained experiments)
    channels: list[GTMAcquisitionChannel] = []
    seen_channel_ids: set[str] = set()
    for idx, c_prop in enumerate(proposal.acquisition_channels):
        path = f"acquisition_channels[{idx}]"
        if c_prop.channel_id in seen_channel_ids:
            issue = GroundingValidationIssue(
                severity="error",
                code="duplicate_channel_id",
                path=f"{path}.channel_id",
                message=f"Duplicate channel_id {c_prop.channel_id!r} rejected.",
                invalid_ids=(c_prop.channel_id,),
            )
            _record_rejection(
                rejected,
                item_issues,
                item_id=c_prop.channel_id,
                section="acquisition_channels",
                title_or_statement=c_prop.channel,
                epistemic_type=c_prop.epistemic_type,
                issues=[issue],
            )
            continue
        try:
            chn = GTMAcquisitionChannel.model_validate(c_prop.model_dump())
        except ValidationError as exc:
            errs = [
                GroundingValidationIssue(
                    severity="error",
                    code="schema_invariant_violation",
                    path=path,
                    message=str(e.get("msg", "Channel validation failed.")),
                )
                for e in exc.errors()
            ]
            _record_rejection(
                rejected,
                item_issues,
                item_id=c_prop.channel_id,
                section="acquisition_channels",
                title_or_statement=c_prop.channel,
                epistemic_type=c_prop.epistemic_type,
                issues=errs,
            )
            continue

        c_issues = _validate_item_grounding(chn, path=path, research_input=research_input)
        bad_exp_refs = [eid for eid in chn.related_experiment_ids if eid not in seen_exp_ids]
        if bad_exp_refs:
            c_issues.append(
                GroundingValidationIssue(
                    severity="error",
                    code="unknown_experiment_reference",
                    path=f"{path}.related_experiment_ids",
                    message=(
                        f"Channel {chn.channel_id!r} references unknown or rejected "
                        f"experiment_id(s): {bad_exp_refs!r}."
                    ),
                    invalid_ids=tuple(bad_exp_refs),
                )
            )
        rejecting = [i for i in c_issues if _issue_rejects_item(i)]
        if rejecting:
            _record_rejection(
                rejected,
                item_issues,
                item_id=chn.channel_id,
                section="acquisition_channels",
                title_or_statement=chn.channel,
                epistemic_type=chn.epistemic_type,
                issues=rejecting,
            )
            continue
        item_issues.extend(c_issues)
        seen_channel_ids.add(chn.channel_id)
        channels.append(chn)
    ordered_channels = _order_channels(channels)

    # 6. Pricing & Monetization (pricing classification + benchmark grounding + exp refs)
    pricing_items: list[GTMPricingStrategyItem] = []
    seen_pricing_ids: set[str] = set()
    for idx, p_prop in enumerate(proposal.pricing_hypotheses):
        path = f"pricing_hypotheses[{idx}]"
        if p_prop.pricing_id in seen_pricing_ids:
            issue = GroundingValidationIssue(
                severity="error",
                code="duplicate_pricing_id",
                path=f"{path}.pricing_id",
                message=f"Duplicate pricing_id {p_prop.pricing_id!r} rejected.",
                invalid_ids=(p_prop.pricing_id,),
            )
            _record_rejection(
                rejected,
                item_issues,
                item_id=p_prop.pricing_id,
                section="pricing_hypotheses",
                title_or_statement=p_prop.pricing_model,
                epistemic_type=p_prop.epistemic_type,
                issues=[issue],
            )
            continue
        try:
            prc = GTMPricingStrategyItem.model_validate(p_prop.model_dump())
        except ValidationError as exc:
            errs = [
                GroundingValidationIssue(
                    severity="error",
                    code="schema_invariant_violation",
                    path=path,
                    message=str(e.get("msg", "Pricing item validation failed.")),
                )
                for e in exc.errors()
            ]
            _record_rejection(
                rejected,
                item_issues,
                item_id=p_prop.pricing_id,
                section="pricing_hypotheses",
                title_or_statement=p_prop.pricing_model,
                epistemic_type=p_prop.epistemic_type,
                issues=errs,
            )
            continue

        p_issues = _validate_item_grounding(prc, path=path, research_input=research_input)
        p_issues.extend(_check_pricing_benchmark_grounding(prc, research_input, path))
        bad_exp_refs = [eid for eid in prc.related_experiment_ids if eid not in seen_exp_ids]
        if bad_exp_refs:
            p_issues.append(
                GroundingValidationIssue(
                    severity="error",
                    code="unknown_experiment_reference",
                    path=f"{path}.related_experiment_ids",
                    message=(
                        f"Pricing item {prc.pricing_id!r} references unknown or rejected "
                        f"experiment_id(s): {bad_exp_refs!r}."
                    ),
                    invalid_ids=tuple(bad_exp_refs),
                )
            )
        rejecting = [i for i in p_issues if _issue_rejects_item(i)]
        if rejecting:
            _record_rejection(
                rejected,
                item_issues,
                item_id=prc.pricing_id,
                section="pricing_hypotheses",
                title_or_statement=prc.pricing_model,
                epistemic_type=prc.epistemic_type,
                issues=rejecting,
            )
            continue
        item_issues.extend(p_issues)
        seen_pricing_ids.add(prc.pricing_id)
        pricing_items.append(prc)
    ordered_pricing = _order_pricing(pricing_items)

    # 7. Launch Roadmap (contradiction check + metric refs + acyclic dependency ordering)
    raw_phases: list[GTMLaunchPhase] = []
    seen_phase_ids: set[str] = set()
    for idx, l_prop in enumerate(proposal.launch_strategy):
        path = f"launch_strategy[{idx}]"
        if l_prop.phase_id in seen_phase_ids:
            issue = GroundingValidationIssue(
                severity="error",
                code="duplicate_phase_id",
                path=f"{path}.phase_id",
                message=f"Duplicate phase_id {l_prop.phase_id!r} rejected.",
                invalid_ids=(l_prop.phase_id,),
            )
            _record_rejection(
                rejected,
                item_issues,
                item_id=l_prop.phase_id,
                section="launch_strategy",
                title_or_statement=l_prop.phase,
                epistemic_type=l_prop.epistemic_type,
                issues=[issue],
            )
            continue
        try:
            ph = GTMLaunchPhase.model_validate(l_prop.model_dump())
        except ValidationError as exc:
            errs = [
                GroundingValidationIssue(
                    severity="error",
                    code="schema_invariant_violation",
                    path=path,
                    message=str(e.get("msg", "Launch phase validation failed.")),
                )
                for e in exc.errors()
            ]
            _record_rejection(
                rejected,
                item_issues,
                item_id=l_prop.phase_id,
                section="launch_strategy",
                title_or_statement=l_prop.phase,
                epistemic_type=l_prop.epistemic_type,
                issues=errs,
            )
            continue

        l_issues = _validate_item_grounding(ph, path=path, research_input=research_input)
        bad_met_refs = [mid for mid in ph.relevant_metric_ids if mid not in seen_metric_ids]
        if bad_met_refs:
            l_issues.append(
                GroundingValidationIssue(
                    severity="error",
                    code="unknown_metric_reference",
                    path=f"{path}.relevant_metric_ids",
                    message=(
                        f"Launch phase {ph.phase_id!r} references unknown or rejected "
                        f"metric_id(s): {bad_met_refs!r}."
                    ),
                    invalid_ids=tuple(bad_met_refs),
                )
            )
        rejecting = [i for i in l_issues if _issue_rejects_item(i)]
        if rejecting:
            _record_rejection(
                rejected,
                item_issues,
                item_id=ph.phase_id,
                section="launch_strategy",
                title_or_statement=ph.phase,
                epistemic_type=ph.epistemic_type,
                issues=rejecting,
            )
            continue
        item_issues.extend(l_issues)
        seen_phase_ids.add(ph.phase_id)
        raw_phases.append(ph)

    valid_phases = _filter_launch_phase_dependencies(
        raw_phases,
        rejected=rejected,
        all_issues=item_issues,
    )
    ordered_phases = order_launch_phases(valid_phases)

    # 8. Retention Considerations & Risks/Dependencies
    retention_items = _validate_sub_findings(
        proposal.retention_considerations,
        section="retention_considerations",
        research_input=research_input,
        rejected=rejected,
        all_issues=item_issues,
    )

    risks_deps: list[GTMRiskOrDependency] = []
    seen_risk_ids: set[str] = set()
    for idx, r_prop in enumerate(proposal.risks_and_dependencies):
        path = f"risks_and_dependencies[{idx}]"
        if r_prop.item_id in seen_risk_ids:
            issue = GroundingValidationIssue(
                severity="error",
                code="duplicate_item_id",
                path=f"{path}.item_id",
                message=f"Duplicate item_id {r_prop.item_id!r} rejected.",
                invalid_ids=(r_prop.item_id,),
            )
            _record_rejection(
                rejected,
                item_issues,
                item_id=r_prop.item_id,
                section="risks_and_dependencies",
                title_or_statement=r_prop.title,
                epistemic_type=r_prop.epistemic_type,
                issues=[issue],
            )
            continue
        try:
            rd = GTMRiskOrDependency.model_validate(r_prop.model_dump())
        except ValidationError as exc:
            errs = [
                GroundingValidationIssue(
                    severity="error",
                    code="schema_invariant_violation",
                    path=path,
                    message=str(e.get("msg", "Risk/dependency validation failed.")),
                )
                for e in exc.errors()
            ]
            _record_rejection(
                rejected,
                item_issues,
                item_id=r_prop.item_id,
                section="risks_and_dependencies",
                title_or_statement=r_prop.title,
                epistemic_type=r_prop.epistemic_type,
                issues=errs,
            )
            continue
        r_issues = _validate_item_grounding(rd, path=path, research_input=research_input)
        rejecting = [i for i in r_issues if _issue_rejects_item(i)]
        if rejecting:
            _record_rejection(
                rejected,
                item_issues,
                item_id=rd.item_id,
                section="risks_and_dependencies",
                title_or_statement=rd.title,
                epistemic_type=rd.epistemic_type,
                issues=rejecting,
            )
            continue
        item_issues.extend(r_issues)
        seen_risk_ids.add(rd.item_id)
        risks_deps.append(rd)
    ordered_risks_deps = _order_risks_and_dependencies(risks_deps)

    # 9. Assumptions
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
            (
                "Deterministic provenance validation verifies ID resolution and epistemic "
                "structure, not full semantic entailment."
            ),
        ]
    )
    if rejected:
        limitations = _dedupe_strings(
            [
                *limitations,
                (
                    f"{len(rejected)} proposed GTM item(s) failed deterministic grounding "
                    "or consistency validation and were excluded; see "
                    "execution_metadata.rejected_items."
                ),
            ]
        )

    retained_count = (
        (1 if market_entry is not None else 0)
        + (1 if positioning_plan is not None else 0)
        + len(ordered_channels)
        + len(ordered_pricing)
        + len(ordered_phases)
        + len(ordered_experiments)
        + len(ordered_metrics)
        + len(retention_items)
        + len(ordered_risks_deps)
    )
    proposed_count = (
        (1 if proposal.market_entry_strategy is not None else 0)
        + (1 if proposal.positioning_messaging is not None else 0)
        + len(proposal.acquisition_channels)
        + len(proposal.pricing_hypotheses)
        + len(proposal.launch_strategy)
        + len(proposal.customer_validation_strategy)
        + len(proposal.success_metrics)
        + len(proposal.retention_considerations)
        + len(proposal.risks_and_dependencies)
    )

    if proposed_count > 0 and retained_count == 0 and rejected:
        return GTMStrategyResponse(
            execution_status="failed",
            status="unavailable",
            summary=None,
            confidence="insufficient",
            assumptions=assumptions,
            missing_information=missing_information,
            limitations=_dedupe_strings(
                [
                    *limitations,
                    "All proposed GTM strategy items failed deterministic grounding.",
                ]
            ),
            available_research_domains=list(research_input.available_domains),
            missing_research_domains=list(research_input.missing_domains),
            execution_metadata=GTMExecutionMetadata(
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
                    "All proposed GTM items failed deterministic grounding validation."
                ),
            ),
        )

    readiness = research_input.readiness
    analysis_status: StrategicAnalysisStatus = proposal.status
    execution_status: GTMExecutionStatus = "succeeded"
    confidence: EvidenceConfidence = proposal.confidence

    if retained_count == 0:
        analysis_status = "insufficient_evidence"
        execution_status = "insufficient_evidence"
        confidence = "insufficient"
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

    # Sync base GTMStrategyOutput summary fields cleanly from structured plans.
    base_customer_profile: list[StrategicFinding] = []
    if market_entry is not None and market_entry.initial_customer_segment:
        base_customer_profile.append(
            StrategicFinding(
                statement=(
                    f"{market_entry.initial_customer_segment} — "
                    f"{market_entry.recommended_initial_market}"
                ),
                epistemic_type=market_entry.epistemic_type,
                evidence_refs=market_entry.evidence_refs,
                reasoning_basis=market_entry.reasoning_basis,
                supporting_assumptions=market_entry.supporting_assumptions,
                validation_method=market_entry.validation_method,
                missing_information_needed=market_entry.missing_information_needed,
                uncertainty_note=market_entry.uncertainty_note,
                confidence=market_entry.confidence,
            )
        )
    base_positioning: StrategicFinding | None = None
    base_differentiation: list[StrategicFinding] = []
    if positioning_plan is not None:
        base_positioning = StrategicFinding(
            statement=positioning_plan.positioning_statement,
            epistemic_type=positioning_plan.epistemic_type,
            evidence_refs=positioning_plan.evidence_refs,
            reasoning_basis=positioning_plan.reasoning_basis,
            supporting_assumptions=positioning_plan.supporting_assumptions,
            validation_method=positioning_plan.validation_method,
            missing_information_needed=positioning_plan.missing_information_needed,
            uncertainty_note=positioning_plan.uncertainty_note,
            confidence=positioning_plan.confidence,
        )
        base_differentiation = list(positioning_plan.differentiation_hypotheses)

    draft = GTMStrategyResponse(
        execution_status=execution_status,
        status=analysis_status,
        summary=proposal.summary,
        confidence=confidence,
        market_entry_strategy=market_entry,
        positioning_messaging=positioning_plan,
        target_customer_profile=base_customer_profile,
        positioning=base_positioning,
        differentiation=base_differentiation,
        acquisition_channels=ordered_channels,
        pricing_hypotheses=ordered_pricing,
        launch_strategy=ordered_phases,
        customer_validation_strategy=ordered_experiments,
        retention_considerations=retention_items,
        success_metrics=ordered_metrics,
        risks_and_dependencies=ordered_risks_deps,
        assumptions=assumptions,
        missing_information=missing_information,
        limitations=limitations,
        available_research_domains=list(research_input.available_domains),
        missing_research_domains=list(research_input.missing_domains),
        execution_metadata=GTMExecutionMetadata(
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
        update={"evidence_refs": _collect_all_gtm_evidence_refs(draft)}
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


def _generate_demo_proposal(research_input: Phase2ResearchInput) -> GTMStrategyLLMOutput:
    """Build deterministic, clearly labelled illustrative GTM strategy in DEMO mode."""
    bundle = research_input.aggregated_research
    readiness = research_input.readiness
    idea = research_input.normalized_idea
    geo = (research_input.target_geography or "").strip() or None
    customer = (research_input.target_customer or "").strip() or None

    first_src = bundle.canonical_sources[0] if bundle.canonical_sources else None
    src_refs = (
        StrategicEvidenceRef(canonical_source_ids=[first_src.canonical_source_id])
        if first_src is not None
        else StrategicEvidenceRef()
    )
    competitor_claims = [
        c
        for c in bundle.claims
        if c.epistemic_type == "source_attributed"
        and c.category in ("competitor_identity", "competitor_offering")
    ]
    gap_claims = [
        c
        for c in bundle.claims
        if c.category in ("market_gap", "competitor_weakness", "customer_pain_point")
    ]

    market_entry = _LLMProposedMarketEntry(
        recommended_initial_market=(
            f"Narrow initial beachhead for '{idea}'"
            + (f" in {geo}" if geo else " (target geography unspecified)")
        ),
        launch_geography=geo,
        initial_customer_segment=customer,
        market_entry_approach=(
            "Direct founder-led beachhead entry with a small pilot cohort before scaling "
            "broad paid acquisition."
        ),
        entry_rationale=(
            "Illustrative DEMO wedge: validates messaging, onboarding, and willingness to "
            "pay directly before committing capital to unproven channels."
        ),
        unresolved_assumptions=[
            "Direct outreach can reach initial design-partner buyers without heavy ad spend."
        ],
        epistemic_type="strategic_recommendation",
        evidence_refs=src_refs,
        supporting_assumptions=[
            "Founder-led pilot sales surface positioning objections faster than paid ads."
        ],
        uncertainty_note=(
            "Illustrative DEMO market-entry recommendation; actual buyer access is unverified."
        ),
        confidence="low",
    )

    observed_comp_positioning: list[_LLMProposedFinding] = []
    for comp_claim in competitor_claims[:2]:
        observed_comp_positioning.append(
            _LLMProposedFinding(
                statement=comp_claim.text,
                epistemic_type="evidence_backed",
                evidence_refs=StrategicEvidenceRef(
                    canonical_source_ids=list(comp_claim.canonical_source_ids),
                    claim_ids=[comp_claim.claim_id],
                ),
                confidence="medium",
            )
        )

    diff_hypotheses: list[_LLMProposedFinding] = []
    if gap_claims:
        g0 = gap_claims[0]
        diff_hypotheses.append(
            _LLMProposedFinding(
                statement=f"Differentiation hypothesis targeting gap: {g0.text}",
                epistemic_type="analytical_inference",
                evidence_refs=StrategicEvidenceRef(
                    canonical_source_ids=list(g0.canonical_source_ids),
                    claim_ids=[g0.claim_id],
                ),
                reasoning_basis=(
                    g0.inference_basis
                    or f"Derived from Phase 1 {g0.epistemic_type} claim {g0.claim_id}."
                ),
                confidence="low",
            )
        )
    else:
        diff_hypotheses.append(
            _LLMProposedFinding(
                statement=(
                    f"Proposed differentiation around focused workflow execution for '{idea}'."
                ),
                epistemic_type="assumption_or_hypothesis",
                validation_method="Test positioning statements in 10 buyer discovery calls.",
                confidence="low",
            )
        )

    positioning = _LLMProposedPositioning(
        core_value_proposition=(
            f"Focused, low-friction solution addressing the core user problem in '{idea}'."
        ),
        customer_problem_addressed=(
            gap_claims[0].text
            if gap_claims
            else f"Unvalidated problem hypothesis stated in '{idea}'."
        ),
        positioning_statement=(
            f"For {customer or 'early-adopter buyers (TBD)'}, a lightweight solution that "
            "addresses the core workflow gap without heavy switching costs."
        ),
        differentiation_hypotheses=diff_hypotheses,
        observed_competitor_positioning=observed_comp_positioning,
        messaging_themes=[
            "Fast time-to-value with minimal workflow disruption",
            "Transparent pilot onboarding focused on measurable outcomes",
        ],
        epistemic_type="strategic_recommendation",
        evidence_refs=src_refs,
        supporting_assumptions=[
            "Buyers value narrow problem relief over broad incumbent feature suites."
        ],
        uncertainty_note="Illustrative DEMO positioning; requires live message testing.",
        confidence="low",
    )

    experiments = [
        _LLMProposedExperiment(
            experiment_id="gtm_exp_1",
            name="Direct outreach & positioning resonance test",
            experiment_type="outbound_outreach_test",
            hypothesis_tested=(
                "Targeted outreach highlighting the core value proposition will generate "
                "qualified pilot conversations."
            ),
            method=(
                "Run structured direct outreach to a bounded batch of candidate buyers and "
                "measure qualified demo/pilot conversion."
            ),
            target_audience=customer or "Candidate early adopters (segment TBD)",
            required_resources=["Founder outreach script", "Lightweight demo walkthrough"],
            success_criteria=(
                "Proposed experimental threshold: >= 15% qualified response/pilot interest "
                "(requires founder calibration)."
            ),
            failure_criteria=(
                "Consistently low reply rate or repeated feedback that current workarounds "
                "are sufficient."
            ),
            primary_metric_name="Qualified outreach-to-pilot conversion rate",
            threshold_basis="proposed_experimental_threshold",
            related_gtm_components=["positioning", "acquisition_channel"],
            epistemic_type="strategic_recommendation",
            evidence_refs=src_refs,
            supporting_assumptions=["Candidate buyers can be reached directly for outreach."],
            uncertainty_note="Illustrative DEMO experiment without verified channel benchmarks.",
            confidence="low",
        ),
        _LLMProposedExperiment(
            experiment_id="gtm_exp_2",
            name="Structured willingness-to-pay & pricing sensitivity test",
            experiment_type="pricing_willingness_test",
            hypothesis_tested=(
                "Pilot participants will commit to a recurring paid tier after experiencing "
                "core workflow value."
            ),
            method=(
                "Present 2-3 clear packaging options to active pilot users and track concrete "
                "paid commitment or letter-of-intent conversion."
            ),
            target_audience=customer or "Active pilot participants (segment TBD)",
            required_resources=["Simple pricing one-pager", "Pilot cohort"],
            success_criteria=(
                "Proposed experimental threshold: >= 30% of satisfied pilot users accept "
                "a paid conversion offer (requires founder validation)."
            ),
            failure_criteria="Users refuse paid commitment even after successful pilot usage.",
            primary_metric_name="Pilot-to-paid conversion rate",
            threshold_basis="proposed_experimental_threshold",
            related_gtm_components=["pricing"],
            epistemic_type="assumption_or_hypothesis",
            uncertainty_note="No verified pricing benchmarks were retrieved in Phase 1.",
            confidence="low",
        ),
    ]

    metrics = [
        _LLMProposedMetric(
            metric_id="gtm_met_1",
            name="Qualified outreach-to-pilot conversion rate",
            category="conversion",
            definition="Share of contacted target prospects agreeing to a hands-on pilot.",
            why_it_matters="Tests whether channel targeting and core positioning resonate.",
            measurement_method="Track contacted prospects vs started pilots in a simple CRM.",
            related_experiment_id="gtm_exp_1",
            target_threshold="Proposed experimental threshold: >= 15% (requires validation)",
            target_basis="proposed_experimental_threshold",
            epistemic_type="assumption_or_hypothesis",
            uncertainty_note="No retrieved channel benchmark; threshold is an initial hypothesis.",
            confidence="low",
        ),
        _LLMProposedMetric(
            metric_id="gtm_met_2",
            name="Pilot-to-paid conversion rate",
            category="paid_conversion",
            definition="Share of active pilot users converting into paying customers.",
            why_it_matters="Validates monetization viability beyond free trial interest.",
            measurement_method="Count paying conversions divided by completed pilots.",
            related_experiment_id="gtm_exp_2",
            target_threshold=None,
            target_basis="not_set",
            epistemic_type="strategic_recommendation",
            supporting_assumptions=[
                "Paid conversion is the strongest signal of willingness to pay."
            ],
            uncertainty_note="No justified benchmark yet; establish baseline during pilot.",
            confidence="low",
        ),
    ]

    channels = [
        _LLMProposedChannel(
            channel_id="chn_1",
            channel="Founder-led direct outreach & community demos",
            rationale=(
                "Allows direct qualitative learning on positioning and adoption barriers "
                "before spending on unvalidated paid acquisition channels."
            ),
            expected_fit="High learning efficiency for initial beachhead validation (hypothesis).",
            target_customer_reach=customer or "Initial target cohort once explicitly defined",
            channel_dependencies=["Curated prospect list", "Founder time for live demos"],
            related_experiment_ids=["gtm_exp_1"],
            channel_risks=["Does not scale linearly without repeatable referral or partner loops."],
            epistemic_type="strategic_recommendation",
            evidence_refs=src_refs,
            supporting_assumptions=["Decision-makers respond to direct problem-focused outreach."],
            uncertainty_note="Illustrative DEMO channel hypothesis; CAC and reply rate unverified.",
            confidence="low",
        )
    ]

    pricing = [
        _LLMProposedPricing(
            pricing_id="prc_1",
            revenue_model="Recurring subscription (proposed hypothesis)",
            pricing_model="Simple entry tier + usage/value upgrade tier",
            price_point_hypothesis="Unset — determine via willingness-to-pay experiment",
            rationale=(
                "Low-friction entry tier minimizes adoption resistance while testing "
                "ongoing willingness to pay."
            ),
            pricing_evidence_classification="proposed_pricing_hypothesis",
            pricing_structure_alternatives=[
                "Flat monthly subscription",
                "Freemium entry with paid core automation tier",
            ],
            monetization_assumptions=[
                "Customers prefer predictable recurring pricing over large upfront fees."
            ],
            related_experiment_ids=["gtm_exp_2"],
            evidence_backed_benchmark=None,
            epistemic_type="assumption_or_hypothesis",
            validation_method="Execute gtm_exp_2 pricing willingness test with pilot users.",
            uncertainty_note="No verified market pricing benchmark retrieved in Phase 1.",
            confidence="low",
        )
    ]

    phases = [
        _LLMProposedLaunchPhase(
            phase_id="phase_1",
            stage="pre_launch",
            phase="Pre-Launch Discovery & Pilot Recruitment",
            objective="Validate messaging resonance and recruit initial design partners.",
            actions=[
                "Finalize beachhead prospect list.",
                "Run direct positioning outreach experiment (gtm_exp_1).",
            ],
            depends_on_phase_ids=[],
            dependencies=["Defined target customer cohort and demo artifact"],
            deliverables=["Validated positioning script", "Committed pilot cohort"],
            completion_criteria=["Target pilot cohort recruited and onboarded"],
            excluded_activities=["Broad paid advertising campaigns"],
            relevant_metric_ids=["gtm_met_1"],
            epistemic_type="strategic_recommendation",
            evidence_refs=src_refs,
            supporting_assumptions=["Pre-launch discovery avoids wasted launch spend."],
            uncertainty_note="Illustrative DEMO phase; timeline depends on prospect access.",
            confidence="low",
        ),
        _LLMProposedLaunchPhase(
            phase_id="phase_2",
            stage="initial_launch",
            phase="Controlled Pilot Launch & Pricing Test",
            objective="Deliver core value to pilot users and test paid conversion.",
            actions=[
                "Onboard pilot cohort with hands-on support.",
                "Execute willingness-to-pay test (gtm_exp_2).",
            ],
            depends_on_phase_ids=["phase_1"],
            dependencies=["Working minimal MVP"],
            deliverables=["Pilot usage telemetry", "Paid conversion learnings"],
            completion_criteria=["Repeat usage and initial paid conversion validated"],
            excluded_activities=["Multi-region expansion before unit economics validation"],
            relevant_metric_ids=["gtm_met_2"],
            epistemic_type="strategic_recommendation",
            evidence_refs=src_refs,
            supporting_assumptions=["Pilot success should gate broader channel investment."],
            uncertainty_note="Illustrative DEMO phase; no fixed launch dates assumed.",
            confidence="low",
        ),
    ]

    risks_deps: list[_LLMProposedRiskDependency] = [
        _LLMProposedRiskDependency(
            item_id="gtm_risk_1",
            category="pricing_monetization",
            title="Unverified customer willingness to pay",
            statement=(
                "Phase 1 research did not establish verified pricing benchmarks or "
                "confirmed willingness to pay for this startup."
            ),
            severity_or_criticality="high",
            mitigation="Run gtm_exp_2 willingness-to-pay validation prior to scaling.",
            epistemic_type="insufficient_evidence",
            missing_information_needed="Verified competitor pricing tiers and buyer budget data.",
            confidence="insufficient",
        )
    ]
    if competitor_claims:
        c0 = competitor_claims[0]
        risks_deps.append(
            _LLMProposedRiskDependency(
                item_id="gtm_risk_2",
                category="competitive_positioning",
                title=f"Competitive overlap with {c0.subject or 'existing incumbent'}",
                statement=(
                    f"Retrieved evidence shows {c0.subject or 'an existing provider'} "
                    f"already serves a related need: {c0.text}"
                ),
                severity_or_criticality="high",
                mitigation="Lead with narrow workflow differentiation rather than feature parity.",
                epistemic_type="analytical_inference",
                evidence_refs=StrategicEvidenceRef(
                    canonical_source_ids=list(c0.canonical_source_ids),
                    claim_ids=[c0.claim_id],
                ),
                reasoning_basis=f"Inferred from competitor claim {c0.claim_id}.",
                confidence="low",
            )
        )

    demo_limitations = _dedupe_strings(
        [
            "DEMO mode produces deterministic illustrative GTM recommendations and is not "
            "an AI-synthesized live strategy.",
            *readiness.required_limitations,
        ]
    )

    return GTMStrategyLLMOutput(
        status="partial",
        summary=(
            f"Deterministic DEMO illustrative GTM strategy for '{idea}' grounded in "
            f"{len(bundle.canonical_sources)} canonical source(s) and "
            f"{len(bundle.claims)} claim(s)."
        ),
        confidence="low",
        market_entry_strategy=market_entry,
        positioning_messaging=positioning,
        acquisition_channels=channels,
        pricing_hypotheses=pricing,
        launch_strategy=phases,
        customer_validation_strategy=experiments,
        retention_considerations=[
            _LLMProposedFinding(
                statement=(
                    "Monitor repeat core-workflow completion during pilot before scaling "
                    "top-of-funnel acquisition."
                ),
                epistemic_type="strategic_recommendation",
                supporting_assumptions=[
                    "Early retention is required to make paid acquisition sustainable."
                ],
                uncertainty_note="Illustrative DEMO retention guideline; baseline unmeasured.",
                confidence="low",
            )
        ],
        success_metrics=metrics,
        risks_and_dependencies=risks_deps,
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
    mode: GTMExecutionMode,
) -> GTMStrategyResponse:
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
            "Short-circuited GTM strategy generation without invoking an LLM because "
            "no usable Phase 1 evidence exists.",
        ]
    )
    response = GTMStrategyResponse(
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
        execution_metadata=GTMExecutionMetadata(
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
    mode: GTMExecutionMode,
    error_code: str,
    error_message: str,
    research_input: Phase2ResearchInput | None = None,
    attempted_providers: Sequence[str] = (),
    fallback_reason: str | None = None,
) -> GTMStrategyResponse:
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

    return GTMStrategyResponse(
        execution_status="failed",
        status="unavailable",
        summary=None,
        confidence="insufficient",
        assumptions=assumptions,
        missing_information=missing_info,
        limitations=limitations,
        available_research_domains=avail_domains,
        missing_research_domains=miss_domains,
        execution_metadata=GTMExecutionMetadata(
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
                "GTM Strategy LLM analysis timed out across all configured providers.",
                attempted,
                fallback_reason,
            )
        if error_types and all(et in ("invalid_output", "validation_error") for et in error_types):
            return (
                "invalid_llm_output",
                "LLM providers returned invalid structured GTM Strategy output.",
                attempted,
                fallback_reason,
            )
        return (
            "llm_provider_failed",
            "All configured LLM providers failed during GTM Strategy analysis.",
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
            "LLM returned malformed or schema-invalid GTM Strategy output.",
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
            "GTM Strategy LLM request timed out before completion.",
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
            "LLM provider request failed during GTM Strategy analysis.",
            [provider_name],
            None,
        )

    return (
        "unexpected_error",
        "An unexpected error occurred during GTM Strategy analysis.",
        [],
        None,
    )


# ---------------------------------------------------------------------------
# Phase 2 GTM Strategy Agent
# ---------------------------------------------------------------------------


class GTMStrategyAgent:
    """Evidence-grounded Phase 2 Go-to-Market Strategy Agent.

    Consumes `Phase2ResearchInput` only. Performs zero independent web searches
    and never invokes Phase 1 research agents, SWOT & Risk, or MVP Recommendation.
    """

    def __init__(
        self,
        *,
        mode: GTMExecutionMode = "demo",
        llm_service: LLMFallbackService | None = None,
        prompt_path: Path | None = None,
        temperature: float = 0.2,
    ) -> None:
        if mode not in ("demo", "live"):
            raise ValueError(f"Unsupported GTMStrategyAgent mode: {mode!r}.")
        self._mode: GTMExecutionMode = mode
        self._llm_service = llm_service
        self._prompt_path = prompt_path
        self._temperature = temperature

    @property
    def mode(self) -> GTMExecutionMode:
        return self._mode

    def _get_llm_service(self) -> LLMFallbackService:
        if self._llm_service is None:
            self._llm_service = LLMFallbackService()
        return self._llm_service

    def run(
        self,
        research_input: Phase2ResearchInput | None,
    ) -> GTMStrategyResponse:
        """Execute GTM Strategy analysis synchronously from `Phase2ResearchInput`."""
        if not isinstance(research_input, Phase2ResearchInput):
            return _failure_response(
                mode=self._mode,
                error_code="invalid_research_input",
                error_message=(
                    "GTM Strategy analysis requires a valid Phase2ResearchInput."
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
                    model="deterministic-gtm-v1",
                    attempted_providers=["demo"],
                )

            digest = build_gtm_research_digest(research_input)
            truncation_notes = list(digest.get("digest_truncation_notes", []))
            system_prompt = load_gtm_system_prompt(self._prompt_path)
            user_prompt = _format_user_prompt(digest)

            llm_service = self._get_llm_service()
            gen_result = llm_service.generate_structured(
                prompt=user_prompt,
                system_instruction=system_prompt,
                response_schema=GTMStrategyLLMOutput,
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
                    "Structured GTM Strategy response failed Pydantic validation."
                )
            logger.warning(
                "GTMStrategyAgent execution failed with %s (mode=%s, attempted=%s)",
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
                "Unexpected error in GTMStrategyAgent (mode=%s)", self._mode
            )
            return _failure_response(
                mode=self._mode,
                error_code="unexpected_error",
                error_message=(
                    "An unexpected error occurred during GTM Strategy analysis."
                ),
                research_input=research_input,
            )

    async def arun(
        self,
        research_input: Phase2ResearchInput | None,
    ) -> GTMStrategyResponse:
        """Async wrapper executing `run()` off the event loop with cooperative cancellation."""
        return await run_in_cancellable_thread(self.run, research_input)


__all__ = [
    "DEFAULT_GTM_PROMPT_PATH",
    "GTMStrategyAgent",
    "build_gtm_research_digest",
    "load_gtm_system_prompt",
    "order_launch_phases",
]
