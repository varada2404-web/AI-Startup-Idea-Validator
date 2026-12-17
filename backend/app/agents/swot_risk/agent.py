"""Phase 2 SWOT & Risk Analysis Agent (evidence-grounded, DEMO and LIVE modes).

Consumes `Phase2ResearchInput` produced by Phase 1 research aggregation and
generates a validated `SWOTRiskAnalysisResponse`:

- Performs ZERO independent web searches and never calls Agent 1, Agent 2, or Agent 3.
- Short-circuits without LLM calls when Phase 1 produced no usable evidence.
- In LIVE mode, uses `LLMFallbackService` (Gemini primary -> Groq fallback) with
  strict structured JSON output and post-generation deterministic grounding.
- In DEMO mode, deterministically builds grounded findings strictly from the
  supplied Phase 1 sources, claims, conflicts, and assumptions without live calls.
- Applies deterministic, non-numeric risk prioritization in Python and validates
  all findings, risks, mitigations, observations, and evidence references via
  `app.graph.grounding`.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.agents.swot_risk._phase2_schemas import (
    EvidenceConfidence,
    PrioritizedRiskEntry,
    RejectedFindingRecord,
    RiskCategory,
    RiskImpact,
    RiskLevel,
    RiskLikelihood,
    RiskMitigation,
    RiskPriorityTier,
    StrategicAnalysisStatus,
    StrategicAssumption,
    StrategicEpistemicType,
    StrategicEvidenceRef,
    SWOTExecutionMetadata,
    SWOTExecutionMode,
    SWOTExecutionStatus,
    SWOTFinding,
    SWOTRiskAnalysisResponse,
    SWOTRiskAssessment,
    SWOTRiskLLMOutput,
    _LLMProposedFinding,
    _LLMProposedMitigation,
    _LLMProposedRisk,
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
from app.graph.phase2_contracts import Phase2ResearchInput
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

DEFAULT_SWOT_PROMPT_PATH = (
    Path(__file__).resolve().parents[2] / "prompts" / "swot_risk_v1.txt"
)

# ---------------------------------------------------------------------------
# Deterministic Risk Prioritization Tables (No Arbitrary Numeric Scores)
# ---------------------------------------------------------------------------

_TIER_ORDER: dict[RiskPriorityTier, int] = {
    "critical": 4,
    "high": 3,
    "medium": 2,
    "low": 1,
    "unassessed": 0,
}

_SEVERITY_ORDER: dict[RiskLevel, int] = {
    "critical": 4,
    "high": 3,
    "medium": 2,
    "low": 1,
    "unknown": 0,
}

_IMPACT_ORDER: dict[RiskImpact, int] = {
    "critical": 4,
    "high": 3,
    "medium": 2,
    "low": 1,
    "unknown": 0,
}

_LIKELIHOOD_ORDER: dict[RiskLikelihood, int] = {
    "high": 3,
    "medium": 2,
    "low": 1,
    "unknown": 0,
}

_EPISTEMIC_SUPPORT_ORDER: dict[StrategicEpistemicType, int] = {
    "evidence_backed": 4,
    "analytical_inference": 3,
    "strategic_recommendation": 2,
    "assumption_or_hypothesis": 1,
    "insufficient_evidence": 0,
}

_CATEGORY_TIEBREAKER_ORDER: dict[RiskCategory, int] = {
    "market": 0,
    "technical": 1,
    "financial": 2,
    "operational": 3,
    "regulatory": 4,
}

_CONFIDENCE_RANK: dict[EvidenceConfidence, int] = {
    "insufficient": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
}

_REJECTABLE_WARNING_CODES = frozenset(
    {
        # Task 4 Rule 7: Derived estimates and analytical synthesis must not
        # automatically become direct evidence_backed factual claims.
        "derived_or_synthesis_cited_as_direct_evidence",
    }
)


# ---------------------------------------------------------------------------
# Prompt Loading & Compact Deterministic Research Digest
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _load_prompt_cached(resolved_path: str) -> str:
    return Path(resolved_path).read_text(encoding="utf-8").strip()


def load_swot_system_prompt(prompt_path: Path | None = None) -> str:
    """Load the dedicated SWOT & Risk system prompt from disk."""
    target = (prompt_path or DEFAULT_SWOT_PROMPT_PATH).resolve()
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


def build_swot_research_digest(research_input: Phase2ResearchInput) -> dict[str, Any]:
    """Build a compact, SWOT-focused deterministic digest of `Phase2ResearchInput`.

    Delegates to the shared evidence-preserving Phase 2 digest builder with the
    `"swot_risk"` relevance profile, aligning sources to selected claims and
    preserving all conflict records, canonical IDs, epistemic classifications,
    and omission diagnostics without mutating `research_input`.
    """
    return build_phase2_research_digest(research_input, profile="swot_risk")


def _format_user_prompt(digest: dict[str, Any]) -> str:
    serialized = serialize_phase2_digest(digest)
    return (
        "Analyze the startup idea using ONLY the delimited untrusted Phase 1 research "
        "digest below and return valid JSON matching `SWOTRiskLLMOutput`.\n\n"
        "<<<PHASE1_RESEARCH_DIGEST_START>>>\n"
        f"{serialized}\n"
        "<<<PHASE1_RESEARCH_DIGEST_END>>>"
    )


# ---------------------------------------------------------------------------
# Deterministic Risk Prioritization (Transparent, Non-Numeric)
# ---------------------------------------------------------------------------


def classify_risk_priority_tier(risk: SWOTRiskAssessment) -> RiskPriorityTier:
    """Assign a deterministic priority tier from separate severity, impact, and likelihood.

    Methodology (no arbitrary numerical risk scores):
    - `unassessed`: `epistemic_type == 'insufficient_evidence'` or both severity and
      impact are `'unknown'`.
    - `critical`: (`severity == 'critical'` or `impact == 'critical'`) with
      `likelihood in ('high', 'medium')`, OR both `severity == 'critical'` and
      `impact == 'critical'`.
    - `high`: `severity == 'critical'` or `impact == 'critical'`, OR
      (`severity == 'high'` and `likelihood in ('high', 'medium')`), OR
      (`impact == 'high'` and `likelihood == 'high'`).
    - `medium`: `severity == 'high'` or `impact == 'high'`, OR
      (`severity == 'medium'` and `likelihood in ('high', 'medium')`), OR
      (`impact == 'medium'` and `likelihood == 'high'`).
    - `low`: all remaining assessed combinations.
    """
    if risk.epistemic_type == "insufficient_evidence" or (
        risk.severity == "unknown" and risk.impact == "unknown"
    ):
        return "unassessed"

    if (
        (risk.severity == "critical" or risk.impact == "critical")
        and risk.likelihood in ("high", "medium")
    ) or (risk.severity == "critical" and risk.impact == "critical"):
        return "critical"

    if (
        risk.severity == "critical"
        or risk.impact == "critical"
        or (risk.severity == "high" and risk.likelihood in ("high", "medium"))
        or (risk.impact == "high" and risk.likelihood == "high")
    ):
        return "high"

    if (
        risk.severity == "high"
        or risk.impact == "high"
        or (risk.severity == "medium" and risk.likelihood in ("high", "medium"))
        or (risk.impact == "medium" and risk.likelihood == "high")
    ):
        return "medium"

    return "low"


def prioritize_risks(
    risks: Sequence[SWOTRiskAssessment],
) -> list[PrioritizedRiskEntry]:
    """Deterministically order risks using controlled enums (ignoring input/LLM order)."""
    scored: list[tuple[tuple[int, ...], str, RiskPriorityTier, SWOTRiskAssessment]] = []
    for risk in risks:
        tier = classify_risk_priority_tier(risk)
        sort_key = (
            -_TIER_ORDER[tier],
            -_SEVERITY_ORDER[risk.severity],
            -_IMPACT_ORDER[risk.impact],
            -_LIKELIHOOD_ORDER[risk.likelihood],
            -_EPISTEMIC_SUPPORT_ORDER[risk.epistemic_type],
            _CATEGORY_TIEBREAKER_ORDER[risk.category],
        )
        scored.append((sort_key, risk.risk_id, tier, risk))

    scored.sort(key=lambda item: (item[0], item[1]))

    entries: list[PrioritizedRiskEntry] = []
    for rank, (_, _, tier, risk) in enumerate(scored, start=1):
        basis = (
            f"tier={tier} (severity={risk.severity}, impact={risk.impact}, "
            f"likelihood={risk.likelihood}, epistemic={risk.epistemic_type})"
        )
        entries.append(
            PrioritizedRiskEntry(
                rank=rank,
                risk_id=risk.risk_id,
                title=risk.title,
                category=risk.category,
                severity=risk.severity,
                likelihood=risk.likelihood,
                impact=risk.impact,
                priority_tier=tier,
                prioritization_basis=basis,
            )
        )
    return entries


# ---------------------------------------------------------------------------
# Deterministic Validation & Grounding Assembly
# ---------------------------------------------------------------------------


def _issue_rejects_item(issue: GroundingValidationIssue) -> bool:
    return issue.severity == "error" or issue.code in _REJECTABLE_WARNING_CODES


def _check_swot_claim_epistemic_compatibility(
    *,
    refs: StrategicEvidenceRef,
    epistemic_type: StrategicEpistemicType,
    research_input: Phase2ResearchInput,
    path: str,
    existing_issues: Sequence[GroundingValidationIssue],
) -> list[GroundingValidationIssue]:
    """Close epistemic-upgrade bypasses when non-direct claims are co-cited or mixed.

    `grounding.validate_evidence_refs` checks non-direct claims only when
    `canonical_source_ids` is empty and claims are homogeneous. In SWOT outputs,
    an LLM often copies both a non-direct claim's `claim_id` and its backing
    `canonical_source_id`, or mixes an `inference` claim with a `derived_estimate`
    claim. Reject those promotions consistently here.
    """
    if epistemic_type != "evidence_backed" or not refs.claim_ids:
        return []

    claims_by_id = {c.claim_id: c for c in research_input.aggregated_research.claims}
    valid_claims = [claims_by_id[cid] for cid in refs.claim_ids if cid in claims_by_id]
    if not valid_claims:
        return []

    claim_types = {c.epistemic_type for c in valid_claims}
    # If any direct source_attributed or extracted_fact claim is cited, allow.
    if claim_types & {"source_attributed", "extracted_fact"}:
        return []

    # Only allow co-cited canonical sources if they introduce an independent source
    # beyond the backing sources of the non-direct claims themselves.
    non_direct_backing_sources = {
        sid for c in valid_claims for sid in c.canonical_source_ids
    }
    cited_csrc = set(refs.canonical_source_ids)
    if cited_csrc and not cited_csrc.issubset(non_direct_backing_sources):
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
                    "An evidence_backed finding cannot promote Phase 1 inference claims "
                    "(even when co-citing their backing canonical_source_id or mixing "
                    "non-direct claims); classify as analytical_inference instead."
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
                    "An evidence_backed finding cannot promote derived_estimate or "
                    "analytical_synthesis claims into direct evidence (even when co-citing "
                    "their backing canonical_source_id); classify as analytical_inference."
                ),
                invalid_ids=tuple(sorted(c.claim_id for c in valid_claims)),
            )
        )
    return extra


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
            "Target geography is missing; geographic market and regulatory exposure "
            "cannot be scoped."
        )
    if not (research_input.target_customer or "").strip():
        missing.append("Target customer segment was not explicitly provided.")
        limitations.append(
            "Target customer was not specified; customer-specific SWOT findings carry "
            "higher uncertainty."
        )
    return missing, limitations


def _validate_and_convert_finding(
    proposed: _LLMProposedFinding,
    *,
    section: str,
    index: int,
    research_input: Phase2ResearchInput,
    seen_finding_ids: set[str],
    rejected: list[RejectedFindingRecord],
    all_issues: list[GroundingValidationIssue],
) -> SWOTFinding | None:
    path = f"{section}[{index}]"
    title_or_stmt = (proposed.title or proposed.statement)[:300]

    if proposed.finding_id in seen_finding_ids:
        issue = GroundingValidationIssue(
            severity="error",
            code="duplicate_finding_id",
            path=f"{path}.finding_id",
            message=f"Duplicate finding_id {proposed.finding_id!r} rejected.",
            invalid_ids=(proposed.finding_id,),
        )
        all_issues.append(issue)
        rejected.append(
            RejectedFindingRecord(
                item_id=proposed.finding_id,
                section=section,
                title_or_statement=title_or_stmt,
                epistemic_type=proposed.epistemic_type,
                reason_codes=(issue.code,),
                messages=(issue.message,),
            )
        )
        return None

    try:
        finding = SWOTFinding(
            finding_id=proposed.finding_id,
            title=proposed.title,
            statement=proposed.statement,
            epistemic_type=proposed.epistemic_type,
            evidence_refs=proposed.evidence_refs,
            reasoning_basis=proposed.reasoning_basis,
            supporting_assumptions=proposed.supporting_assumptions,
            validation_method=proposed.validation_method,
            missing_information_needed=proposed.missing_information_needed,
            uncertainty_note=proposed.uncertainty_note,
            confidence=proposed.confidence,
            limitations=proposed.limitations,
        )
    except ValidationError as exc:
        msgs = tuple(str(e.get("msg", "Schema validation failed.")) for e in exc.errors())
        for msg in msgs:
            all_issues.append(
                GroundingValidationIssue(
                    severity="error",
                    code="schema_invariant_violation",
                    path=path,
                    message=msg,
                )
            )
        rejected.append(
            RejectedFindingRecord(
                item_id=proposed.finding_id,
                section=section,
                title_or_statement=title_or_stmt,
                epistemic_type=proposed.epistemic_type,
                reason_codes=("schema_invariant_violation",),
                messages=msgs,
            )
        )
        return None

    issues = validate_strategic_finding(finding, research_input, path=path)
    issues.extend(
        _check_swot_claim_epistemic_compatibility(
            refs=finding.evidence_refs,
            epistemic_type=finding.epistemic_type,
            research_input=research_input,
            path=path,
            existing_issues=issues,
        )
    )
    all_issues.extend(issues)
    rejecting = [i for i in issues if _issue_rejects_item(i)]
    if rejecting:
        rejected.append(
            RejectedFindingRecord(
                item_id=finding.finding_id,
                section=section,
                title_or_statement=title_or_stmt,
                epistemic_type=finding.epistemic_type,
                reason_codes=tuple(dict.fromkeys(i.code for i in rejecting)),
                messages=tuple(dict.fromkeys(i.message for i in rejecting)),
            )
        )
        return None

    seen_finding_ids.add(finding.finding_id)
    return finding


def _validate_and_convert_mitigations(
    proposed_list: Sequence[_LLMProposedMitigation],
    *,
    risk_id: str,
    risk_path: str,
    research_input: Phase2ResearchInput,
    rejected: list[RejectedFindingRecord],
    all_issues: list[GroundingValidationIssue],
) -> list[RiskMitigation]:
    valid_mitigations: list[RiskMitigation] = []
    for m_idx, prop_m in enumerate(proposed_list):
        m_path = f"{risk_path}.mitigation_recommendations[{m_idx}]"
        try:
            mitigation = RiskMitigation(
                action=prop_m.action,
                epistemic_type=prop_m.epistemic_type,
                evidence_refs=prop_m.evidence_refs,
                reasoning_basis=prop_m.reasoning_basis,
                supporting_assumptions=prop_m.supporting_assumptions,
                validation_method=prop_m.validation_method,
                missing_information_needed=prop_m.missing_information_needed,
                uncertainty_note=prop_m.uncertainty_note,
                confidence=prop_m.confidence,
            )
        except ValidationError as exc:
            msgs = tuple(str(e.get("msg", "Mitigation validation failed.")) for e in exc.errors())
            for msg in msgs:
                all_issues.append(
                    GroundingValidationIssue(
                        severity="error",
                        code="schema_invariant_violation",
                        path=m_path,
                        message=msg,
                    )
                )
            rejected.append(
                RejectedFindingRecord(
                    item_id=f"{risk_id}:mitigation:{m_idx}",
                    section=f"{risk_path}.mitigation_recommendations",
                    title_or_statement=prop_m.action[:300],
                    epistemic_type=prop_m.epistemic_type,
                    reason_codes=("schema_invariant_violation",),
                    messages=msgs,
                )
            )
            continue

        m_issues = validate_strategic_finding(mitigation, research_input, path=m_path)
        m_issues.extend(
            _check_swot_claim_epistemic_compatibility(
                refs=mitigation.evidence_refs,
                epistemic_type=mitigation.epistemic_type,
                research_input=research_input,
                path=m_path,
                existing_issues=m_issues,
            )
        )
        all_issues.extend(m_issues)
        rejecting = [i for i in m_issues if _issue_rejects_item(i)]
        if rejecting:
            rejected.append(
                RejectedFindingRecord(
                    item_id=f"{risk_id}:mitigation:{m_idx}",
                    section=f"{risk_path}.mitigation_recommendations",
                    title_or_statement=mitigation.action[:300],
                    epistemic_type=mitigation.epistemic_type,
                    reason_codes=tuple(dict.fromkeys(i.code for i in rejecting)),
                    messages=tuple(dict.fromkeys(i.message for i in rejecting)),
                )
            )
            continue

        valid_mitigations.append(mitigation)
    return valid_mitigations


def _validate_and_convert_risk(
    proposed: _LLMProposedRisk,
    *,
    expected_category: RiskCategory,
    section: str,
    index: int,
    research_input: Phase2ResearchInput,
    seen_risk_ids: set[str],
    rejected: list[RejectedFindingRecord],
    all_issues: list[GroundingValidationIssue],
) -> SWOTRiskAssessment | None:
    path = f"{section}[{index}]"
    title_or_stmt = (proposed.title or proposed.description)[:300]

    if proposed.category != expected_category:
        issue = GroundingValidationIssue(
            severity="error",
            code="mismatched_risk_category",
            path=f"{path}.category",
            message=(
                f"Risk {proposed.risk_id!r} in {section} has category={proposed.category!r}, "
                f"expected {expected_category!r}."
            ),
            invalid_ids=(proposed.risk_id,),
        )
        all_issues.append(issue)
        rejected.append(
            RejectedFindingRecord(
                item_id=proposed.risk_id,
                section=section,
                title_or_statement=title_or_stmt,
                epistemic_type=proposed.epistemic_type,
                reason_codes=(issue.code,),
                messages=(issue.message,),
            )
        )
        return None

    if proposed.risk_id in seen_risk_ids:
        issue = GroundingValidationIssue(
            severity="error",
            code="duplicate_risk_id",
            path=f"{path}.risk_id",
            message=f"Duplicate risk_id {proposed.risk_id!r} rejected.",
            invalid_ids=(proposed.risk_id,),
        )
        all_issues.append(issue)
        rejected.append(
            RejectedFindingRecord(
                item_id=proposed.risk_id,
                section=section,
                title_or_statement=title_or_stmt,
                epistemic_type=proposed.epistemic_type,
                reason_codes=(issue.code,),
                messages=(issue.message,),
            )
        )
        return None

    valid_mitigations = _validate_and_convert_mitigations(
        proposed.mitigation_recommendations,
        risk_id=proposed.risk_id,
        risk_path=path,
        research_input=research_input,
        rejected=rejected,
        all_issues=all_issues,
    )

    try:
        risk = SWOTRiskAssessment(
            risk_id=proposed.risk_id,
            title=proposed.title,
            category=expected_category,
            description=proposed.description,
            epistemic_type=proposed.epistemic_type,
            severity=proposed.severity,
            likelihood=proposed.likelihood,
            impact=proposed.impact,
            potential_impact=proposed.potential_impact,
            mitigation_recommendations=valid_mitigations,
            residual_risk=proposed.residual_risk,
            residual_uncertainty=proposed.residual_uncertainty,
            evidence_refs=proposed.evidence_refs,
            reasoning_basis=proposed.reasoning_basis,
            supporting_assumptions=proposed.supporting_assumptions,
            validation_method=proposed.validation_method,
            missing_information_needed=proposed.missing_information_needed,
            uncertainty_note=proposed.uncertainty_note,
            confidence=proposed.confidence,
            limitations=proposed.limitations,
        )
    except ValidationError as exc:
        msgs = tuple(str(e.get("msg", "Risk validation failed.")) for e in exc.errors())
        for msg in msgs:
            all_issues.append(
                GroundingValidationIssue(
                    severity="error",
                    code="schema_invariant_violation",
                    path=path,
                    message=msg,
                )
            )
        rejected.append(
            RejectedFindingRecord(
                item_id=proposed.risk_id,
                section=section,
                title_or_statement=title_or_stmt,
                epistemic_type=proposed.epistemic_type,
                reason_codes=("schema_invariant_violation",),
                messages=msgs,
            )
        )
        return None

    issues = validate_strategic_finding(risk, research_input, path=path)
    issues.extend(
        _check_swot_claim_epistemic_compatibility(
            refs=risk.evidence_refs,
            epistemic_type=risk.epistemic_type,
            research_input=research_input,
            path=path,
            existing_issues=issues,
        )
    )
    all_issues.extend(issues)
    rejecting = [i for i in issues if _issue_rejects_item(i)]
    if rejecting:
        rejected.append(
            RejectedFindingRecord(
                item_id=risk.risk_id,
                section=section,
                title_or_statement=title_or_stmt,
                epistemic_type=risk.epistemic_type,
                reason_codes=tuple(dict.fromkeys(i.code for i in rejecting)),
                messages=tuple(dict.fromkeys(i.message for i in rejecting)),
            )
        )
        return None

    seen_risk_ids.add(risk.risk_id)
    return risk


def _validate_assumptions(
    proposed_assumptions: Sequence[StrategicAssumption],
    *,
    research_input: Phase2ResearchInput,
    rejected: list[RejectedFindingRecord],
    all_issues: list[GroundingValidationIssue],
) -> list[StrategicAssumption]:
    valid: list[StrategicAssumption] = []
    seen_statements: set[str] = set()
    for idx, assumption in enumerate(proposed_assumptions):
        key = assumption.statement.strip().casefold()
        if key in seen_statements:
            continue
        ref_issues = validate_evidence_refs(
            assumption.related_evidence_refs,
            research_input,
            path=f"assumptions[{idx}].related_evidence_refs",
            epistemic_type="assumption_or_hypothesis",
        )
        all_issues.extend(ref_issues)
        if any(i.severity == "error" for i in ref_issues):
            rejected.append(
                RejectedFindingRecord(
                    item_id=f"assumption:{idx}",
                    section="assumptions",
                    title_or_statement=assumption.statement[:300],
                    epistemic_type="assumption_or_hypothesis",
                    reason_codes=tuple(dict.fromkeys(i.code for i in ref_issues)),
                    messages=tuple(dict.fromkeys(i.message for i in ref_issues)),
                )
            )
            continue
        seen_statements.add(key)
        valid.append(assumption)
    return valid


def _revalidate_final_response(
    response: SWOTRiskAnalysisResponse,
    research_input: Phase2ResearchInput,
) -> tuple[GroundingValidationReport, list[GroundingValidationIssue]]:
    """Run final deterministic grounding validation over the complete response."""
    _, raw_report = validate_raw_strategic_output(
        response.model_dump(),
        SWOTRiskAnalysisResponse,
        research_input,
    )
    output_report = validate_strategic_output(response, research_input)
    extra_issues: list[GroundingValidationIssue] = []
    for idx, obs in enumerate(response.key_strategic_observations):
        extra_issues.extend(
            validate_strategic_finding(
                obs,
                research_input,
                path=f"key_strategic_observations[{idx}]",
            )
        )
    combined_issues = list(output_report.issues) + extra_issues
    if not raw_report.is_valid:
        for issue in raw_report.errors:
            if issue not in combined_issues:
                combined_issues.append(issue)
    return output_report, combined_issues


def _collect_all_response_evidence_refs(
    response: SWOTRiskAnalysisResponse,
) -> StrategicEvidenceRef:
    base = collect_output_evidence_refs(response)
    csrc_ids = set(base.canonical_source_ids)
    claim_ids = set(base.claim_ids)
    orig_ids = set(base.original_source_ids)
    for obs in response.key_strategic_observations:
        csrc_ids.update(obs.evidence_refs.canonical_source_ids)
        claim_ids.update(obs.evidence_refs.claim_ids)
        orig_ids.update(obs.evidence_refs.original_source_ids)
    return StrategicEvidenceRef(
        canonical_source_ids=sorted(csrc_ids),
        claim_ids=sorted(claim_ids),
        original_source_ids=sorted(orig_ids),
    )


def _ground_and_assemble_response(
    proposal: SWOTRiskLLMOutput,
    *,
    research_input: Phase2ResearchInput,
    mode: SWOTExecutionMode,
    provider: str | None,
    model: str | None,
    digest_truncation_notes: Sequence[str] = (),
    fallback_used: bool = False,
    attempted_providers: Sequence[str] = (),
    fallback_reason: str | None = None,
) -> SWOTRiskAnalysisResponse:
    """Validate proposed SWOT/Risk items item-by-item, prioritize risks, and revalidate."""
    seen_finding_ids: set[str] = set()
    seen_risk_ids: set[str] = set()
    rejected: list[RejectedFindingRecord] = []
    item_issues: list[GroundingValidationIssue] = []

    strengths = [
        f
        for idx, prop in enumerate(proposal.strengths)
        if (
            f := _validate_and_convert_finding(
                prop,
                section="strengths",
                index=idx,
                research_input=research_input,
                seen_finding_ids=seen_finding_ids,
                rejected=rejected,
                all_issues=item_issues,
            )
        )
        is not None
    ]
    weaknesses = [
        f
        for idx, prop in enumerate(proposal.weaknesses)
        if (
            f := _validate_and_convert_finding(
                prop,
                section="weaknesses",
                index=idx,
                research_input=research_input,
                seen_finding_ids=seen_finding_ids,
                rejected=rejected,
                all_issues=item_issues,
            )
        )
        is not None
    ]
    opportunities = [
        f
        for idx, prop in enumerate(proposal.opportunities)
        if (
            f := _validate_and_convert_finding(
                prop,
                section="opportunities",
                index=idx,
                research_input=research_input,
                seen_finding_ids=seen_finding_ids,
                rejected=rejected,
                all_issues=item_issues,
            )
        )
        is not None
    ]
    threats = [
        f
        for idx, prop in enumerate(proposal.threats)
        if (
            f := _validate_and_convert_finding(
                prop,
                section="threats",
                index=idx,
                research_input=research_input,
                seen_finding_ids=seen_finding_ids,
                rejected=rejected,
                all_issues=item_issues,
            )
        )
        is not None
    ]
    key_observations = [
        f
        for idx, prop in enumerate(proposal.key_strategic_observations)
        if (
            f := _validate_and_convert_finding(
                prop,
                section="key_strategic_observations",
                index=idx,
                research_input=research_input,
                seen_finding_ids=seen_finding_ids,
                rejected=rejected,
                all_issues=item_issues,
            )
        )
        is not None
    ]

    technical_risks = [
        r
        for idx, prop in enumerate(proposal.technical_risks)
        if (
            r := _validate_and_convert_risk(
                prop,
                expected_category="technical",
                section="technical_risks",
                index=idx,
                research_input=research_input,
                seen_risk_ids=seen_risk_ids,
                rejected=rejected,
                all_issues=item_issues,
            )
        )
        is not None
    ]
    market_risks = [
        r
        for idx, prop in enumerate(proposal.market_risks)
        if (
            r := _validate_and_convert_risk(
                prop,
                expected_category="market",
                section="market_risks",
                index=idx,
                research_input=research_input,
                seen_risk_ids=seen_risk_ids,
                rejected=rejected,
                all_issues=item_issues,
            )
        )
        is not None
    ]
    financial_risks = [
        r
        for idx, prop in enumerate(proposal.financial_risks)
        if (
            r := _validate_and_convert_risk(
                prop,
                expected_category="financial",
                section="financial_risks",
                index=idx,
                research_input=research_input,
                seen_risk_ids=seen_risk_ids,
                rejected=rejected,
                all_issues=item_issues,
            )
        )
        is not None
    ]
    operational_risks = [
        r
        for idx, prop in enumerate(proposal.operational_risks)
        if (
            r := _validate_and_convert_risk(
                prop,
                expected_category="operational",
                section="operational_risks",
                index=idx,
                research_input=research_input,
                seen_risk_ids=seen_risk_ids,
                rejected=rejected,
                all_issues=item_issues,
            )
        )
        is not None
    ]
    regulatory_risks = [
        r
        for idx, prop in enumerate(proposal.regulatory_risks)
        if (
            r := _validate_and_convert_risk(
                prop,
                expected_category="regulatory",
                section="regulatory_risks",
                index=idx,
                research_input=research_input,
                seen_risk_ids=seen_risk_ids,
                rejected=rejected,
                all_issues=item_issues,
            )
        )
        is not None
    ]

    assumptions = _validate_assumptions(
        proposal.assumptions,
        research_input=research_input,
        rejected=rejected,
        all_issues=item_issues,
    )
    # Preserve Phase 1 assumptions transparently if not already represented.
    existing_assumption_keys = {a.statement.casefold() for a in assumptions}
    for p1_assumption in research_input.aggregated_research.assumptions:
        cleaned = p1_assumption.strip()
        if cleaned and cleaned.casefold() not in existing_assumption_keys:
            existing_assumption_keys.add(cleaned.casefold())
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
            *digest_truncation_notes,
        ]
    )

    if rejected:
        limitations = _dedupe_strings(
            [
                *limitations,
                (
                    f"{len(rejected)} proposed SWOT/Risk item(s) failed deterministic "
                    "evidence grounding and were excluded; see "
                    "execution_metadata.rejected_findings."
                ),
            ]
        )

    all_risks = [
        *technical_risks,
        *market_risks,
        *financial_risks,
        *operational_risks,
        *regulatory_risks,
    ]
    retained_count = (
        len(strengths)
        + len(weaknesses)
        + len(opportunities)
        + len(threats)
        + len(key_observations)
        + len(all_risks)
    )
    proposed_count = (
        len(proposal.strengths)
        + len(proposal.weaknesses)
        + len(proposal.opportunities)
        + len(proposal.threats)
        + len(proposal.key_strategic_observations)
        + len(proposal.technical_risks)
        + len(proposal.market_risks)
        + len(proposal.financial_risks)
        + len(proposal.operational_risks)
        + len(proposal.regulatory_risks)
    )

    # Rule 8: If every proposed item was rejected by grounding, fail transparently!
    if proposed_count > 0 and retained_count == 0 and rejected:
        return SWOTRiskAnalysisResponse(
            execution_status="failed",
            status="unavailable",
            summary=None,
            confidence="insufficient",
            assumptions=assumptions,
            missing_information=missing_information,
            limitations=_dedupe_strings(
                [
                    *limitations,
                    "All proposed SWOT & Risk findings failed deterministic evidence grounding.",
                ]
            ),
            available_research_domains=list(research_input.available_domains),
            missing_research_domains=list(research_input.missing_domains),
            execution_metadata=SWOTExecutionMetadata(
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
                rejected_findings_count=len(rejected),
                rejected_findings=rejected,
                grounding_issues=item_issues,
                error_code="grounding_validation_failed",
                error_message=(
                    "All proposed findings failed deterministic evidence-grounding validation."
                ),
            ),
        )

    readiness = research_input.readiness
    analysis_status: StrategicAnalysisStatus = proposal.status
    execution_status: SWOTExecutionStatus = "succeeded"
    confidence: EvidenceConfidence = proposal.confidence

    if retained_count == 0:
        analysis_status = "insufficient_evidence"
        execution_status = "insufficient_evidence"
        confidence = "insufficient"
        if not limitations and not missing_information:
            limitations.append(
                "Available research did not support grounded SWOT or Risk findings."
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

    prioritized = prioritize_risks(all_risks)

    draft = SWOTRiskAnalysisResponse(
        execution_status=execution_status,
        status=analysis_status,
        summary=proposal.summary,
        confidence=confidence,
        strengths=strengths,
        weaknesses=weaknesses,
        opportunities=opportunities,
        threats=threats,
        technical_risks=technical_risks,
        market_risks=market_risks,
        financial_risks=financial_risks,
        operational_risks=operational_risks,
        regulatory_risks=regulatory_risks,
        prioritized_risks=prioritized,
        key_strategic_observations=key_observations,
        assumptions=assumptions,
        missing_information=missing_information,
        limitations=limitations,
        available_research_domains=list(research_input.available_domains),
        missing_research_domains=list(research_input.missing_domains),
        execution_metadata=SWOTExecutionMetadata(
            mode=mode,
            provider=provider,
            model=model,
            fallback_used=fallback_used,
            attempted_providers=list(attempted_providers),
            fallback_reason=fallback_reason,
            rejected_findings_count=len(rejected),
            rejected_findings=rejected,
        ),
    )

    aggregated_refs = _collect_all_response_evidence_refs(draft)
    candidate = draft.model_copy(update={"evidence_refs": aggregated_refs})

    # Rule 10: Revalidate the final structured output before returning.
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
# Deterministic DEMO Mode Proposal Builder (No Fabrication, No Live Calls)
# ---------------------------------------------------------------------------


def _generate_demo_proposal(research_input: Phase2ResearchInput) -> SWOTRiskLLMOutput:
    """Build strictly research-grounded SWOT & Risk proposals without external calls.

    Never fabricates companies, regulations, market figures, or customer quotes.
    Leaves unsupported SWOT quadrants empty and records explicit
    `insufficient_evidence` entries for uncovered risk categories.
    """
    bundle = research_input.aggregated_research
    readiness = research_input.readiness

    strengths: list[_LLMProposedFinding] = []
    weaknesses: list[_LLMProposedFinding] = []
    opportunities: list[_LLMProposedFinding] = []
    threats: list[_LLMProposedFinding] = []
    observations: list[_LLMProposedFinding] = []

    technical_risks: list[_LLMProposedRisk] = []
    market_risks: list[_LLMProposedRisk] = []
    financial_risks: list[_LLMProposedRisk] = []
    operational_risks: list[_LLMProposedRisk] = []
    regulatory_risks: list[_LLMProposedRisk] = []

    s_idx = w_idx = o_idx = t_idx = obs_idx = 0
    mkt_r_idx = 0

    # 1. Process Phase 1 claims strictly respecting their epistemic class.
    for claim in bundle.claims:
        refs = StrategicEvidenceRef(
            canonical_source_ids=list(claim.canonical_source_ids),
            claim_ids=[claim.claim_id],
        )

        if claim.epistemic_type == "extracted_fact" and claim.category in (
            "market_size",
            "market_growth",
        ):
            o_idx += 1
            opportunities.append(
                _LLMProposedFinding(
                    finding_id=f"swot_o{o_idx}",
                    title=f"Extracted {claim.category.replace('_', ' ')} signal",
                    statement=claim.text,
                    epistemic_type="evidence_backed",
                    evidence_refs=refs,
                    confidence="medium",
                )
            )
        elif claim.epistemic_type in ("derived_estimate", "analytical_synthesis"):
            # Never promote derived_estimate or analytical_synthesis to evidence_backed.
            if claim.category in (
                "market_size",
                "market_growth",
                "market_trend",
                "demand_signal",
                "industry_opportunity",
                "geographic_opportunity",
            ):
                o_idx += 1
                basis = (
                    f"Derived from Phase 1 {claim.epistemic_type} claim {claim.claim_id}"
                    + (f" ({claim.calculation})" if claim.calculation else "")
                    + "."
                )
                opportunities.append(
                    _LLMProposedFinding(
                        finding_id=f"swot_o{o_idx}",
                        title=f"Market opportunity indicator ({claim.category.replace('_', ' ')})",
                        statement=claim.text,
                        epistemic_type="analytical_inference",
                        evidence_refs=refs,
                        reasoning_basis=basis,
                        confidence="low",
                    )
                )
            elif claim.category in ("customer_pain_point", "customer_segment"):
                s_idx += 1
                strengths.append(
                    _LLMProposedFinding(
                        finding_id=f"swot_s{s_idx}",
                        title=f"Problem-customer alignment ({claim.category.replace('_', ' ')})",
                        statement=claim.text,
                        epistemic_type="analytical_inference",
                        evidence_refs=refs,
                        reasoning_basis=(
                            f"Derived from Phase 1 {claim.epistemic_type} claim "
                            f"{claim.claim_id} relevant to the submitted startup concept."
                        ),
                        confidence="low",
                    )
                )
        elif claim.epistemic_type == "source_attributed" and claim.category in (
            "competitor_identity",
            "competitor_offering",
            "competitor_strength",
        ):
            t_idx += 1
            subject_label = claim.subject or "Identified incumbent"
            threats.append(
                _LLMProposedFinding(
                    finding_id=f"swot_t{t_idx}",
                    title=f"Existing competitor presence: {subject_label}",
                    statement=claim.text,
                    epistemic_type="evidence_backed",
                    evidence_refs=refs,
                    confidence="medium",
                )
            )
            if claim.category == "competitor_offering" and mkt_r_idx < 2:
                mkt_r_idx += 1
                market_risks.append(
                    _LLMProposedRisk(
                        risk_id=f"risk_mkt_{mkt_r_idx}",
                        title=f"Incumbent overlap with {subject_label}",
                        category="market",
                        description=(
                            f"Retrieved competitor evidence shows {subject_label} already "
                            f"addresses an overlapping need: {claim.text}"
                        ),
                        epistemic_type="analytical_inference",
                        severity="high",
                        likelihood="medium",
                        impact="high",
                        potential_impact=(
                            "Higher customer acquisition friction and switching resistance."
                        ),
                        mitigation_recommendations=[
                            _LLMProposedMitigation(
                                action=(
                                    f"Validate specific workflow gaps against {subject_label} "
                                    "before committing to broad feature parity."
                                ),
                                epistemic_type="strategic_recommendation",
                                evidence_refs=refs,
                                supporting_assumptions=[
                                    "Target customers experience unmet workflow friction "
                                    "with incumbent tools."
                                ],
                                confidence="low",
                            )
                        ],
                        residual_risk="medium",
                        residual_uncertainty=(
                            "Actual switching costs and incumbent retention rates are "
                            "not verified in Phase 1 research."
                        ),
                        evidence_refs=refs,
                        reasoning_basis=(
                            f"Inferred from source-attributed competitor offering claim "
                            f"{claim.claim_id}."
                        ),
                        confidence="low",
                    )
                )
        elif claim.epistemic_type == "inference" and claim.category in (
            "competitor_weakness",
            "market_gap",
        ):
            o_idx += 1
            opportunities.append(
                _LLMProposedFinding(
                    finding_id=f"swot_o{o_idx}",
                    title=f"Potential differentiation gap ({claim.subject or 'market'})",
                    statement=claim.text,
                    epistemic_type="analytical_inference",
                    evidence_refs=refs,
                    reasoning_basis=(
                        claim.inference_basis
                        or f"Built on Phase 1 inference claim {claim.claim_id}."
                    ),
                    confidence="low",
                )
            )

    # 2. Fallback to raw canonical sources ONLY when claims were absent (e.g. sources_only).
    if not (strengths or weaknesses or opportunities or threats) and bundle.canonical_sources:
        first_src = bundle.canonical_sources[0]
        src_refs = StrategicEvidenceRef(canonical_source_ids=[first_src.canonical_source_id])
        snippet_preview = (
            first_src.snippets[0].text
            if first_src.snippets
            else (first_src.title or first_src.url)
        )
        obs_idx += 1
        observations.append(
            _LLMProposedFinding(
                finding_id=f"swot_obs{obs_idx}",
                title="Preliminary source signal requires deeper structured claims",
                statement=(
                    f"Phase 1 retrieved source {first_src.canonical_source_id} "
                    f"({first_src.title or first_src.domain or 'untitled'}) without "
                    f"structured extracted claims: {snippet_preview[:240]}"
                ),
                epistemic_type="analytical_inference",
                evidence_refs=src_refs,
                reasoning_basis=(
                    "Only raw source metadata/snippets were available in aggregated_research; "
                    "no structured market or competitor claims were extracted."
                ),
                confidence="low",
                limitations=[
                    "Raw source snippets alone do not establish verified market demand "
                    "or competitive positioning."
                ],
            )
        )

    # 3. Surface unresolved evidence conflicts as an explicit market risk.
    for conflict in bundle.conflicting_evidence:
        if conflict.resolution_status != "unresolved":
            continue
        c_refs = StrategicEvidenceRef(
            canonical_source_ids=list(conflict.source_ids),
            claim_ids=[p.claim_id for p in conflict.positions if p.claim_id],
        )
        if not c_refs.has_any_reference:
            continue
        mkt_r_idx += 1
        market_risks.append(
            _LLMProposedRisk(
                risk_id=f"risk_mkt_{mkt_r_idx}",
                title=f"Unresolved market evidence conflict: {conflict.topic}",
                category="market",
                description=conflict.description,
                epistemic_type="analytical_inference",
                severity="medium",
                likelihood="medium",
                impact="medium",
                potential_impact=(
                    "Market sizing and investment decisions could rely on inconsistent estimates."
                ),
                mitigation_recommendations=[
                    _LLMProposedMitigation(
                        action=(
                            "Reconcile conflicting market estimates against primary industry "
                            "filings and bottom-up customer interviews before finalizing targets."
                        ),
                        epistemic_type="strategic_recommendation",
                        evidence_refs=c_refs,
                        supporting_assumptions=[
                            "Bottom-up customer data can disambiguate conflicting top-down reports."
                        ],
                        confidence="low",
                    )
                ],
                residual_risk="medium",
                residual_uncertainty=(
                    "Underlying methodology differences between conflicting sources remain "
                    "unresolved."
                ),
                evidence_refs=c_refs,
                reasoning_basis=(
                    f"Derived from unresolved Phase 1 conflict {conflict.conflict_id}."
                ),
                confidence="low",
            )
        )

    # 4. Record honest insufficient_evidence markers for uncovered risk categories
    #    rather than fabricating regulatory, financial, technical, or operational risks.
    if not technical_risks:
        technical_risks.append(
            _LLMProposedRisk(
                risk_id="risk_tech_1",
                title="Technical feasibility evidence unavailable",
                category="technical",
                description=(
                    "Phase 1 research did not retrieve technical architecture benchmarks "
                    "or implementation feasibility evidence for this startup idea."
                ),
                epistemic_type="insufficient_evidence",
                severity="unknown",
                likelihood="unknown",
                impact="unknown",
                missing_information_needed=(
                    "Technical feasibility assessment, data availability, and integration "
                    "requirements for the proposed solution."
                ),
                confidence="insufficient",
            )
        )
    if not financial_risks:
        financial_risks.append(
            _LLMProposedRisk(
                risk_id="risk_fin_1",
                title="Unit economics and willingness-to-pay evidence unavailable",
                category="financial",
                description=(
                    "Phase 1 research does not establish customer willingness to pay, "
                    "acquisition cost, or unit economics for this startup idea."
                ),
                epistemic_type="insufficient_evidence",
                severity="unknown",
                likelihood="unknown",
                impact="unknown",
                missing_information_needed=(
                    "Pricing benchmarks, customer acquisition cost estimates, and "
                    "willingness-to-pay validation data."
                ),
                confidence="insufficient",
            )
        )
    if not operational_risks:
        operational_risks.append(
            _LLMProposedRisk(
                risk_id="risk_ops_1",
                title="Operational delivery and onboarding evidence unavailable",
                category="operational",
                description=(
                    "Phase 1 research does not contain operational fulfillment, support, "
                    "or partner-dependency evidence for this startup concept."
                ),
                epistemic_type="insufficient_evidence",
                severity="unknown",
                likelihood="unknown",
                impact="unknown",
                missing_information_needed=(
                    "Onboarding workflow, support capacity, and operational dependency data."
                ),
                confidence="insufficient",
            )
        )
    if not regulatory_risks:
        geo_label = (research_input.target_geography or "").strip() or "the target geography"
        regulatory_risks.append(
            _LLMProposedRisk(
                risk_id="risk_reg_1",
                title="Regulatory and legal compliance exposure unverified",
                category="regulatory",
                description=(
                    f"Phase 1 research did not retrieve specific regulatory or legal "
                    f"compliance sources governing this startup in {geo_label}."
                ),
                epistemic_type="insufficient_evidence",
                severity="unknown",
                likelihood="unknown",
                impact="unknown",
                missing_information_needed=(
                    f"Applicable licensing, data-protection, and sector regulations in {geo_label}."
                ),
                confidence="insufficient",
            )
        )

    # 5. Surface missing domain coverage as a transparent observation when partial.
    if readiness.missing_domains:
        obs_idx += 1
        missing_str = ", ".join(readiness.missing_domains)
        observations.append(
            _LLMProposedFinding(
                finding_id=f"swot_obs{obs_idx}",
                title="Incomplete Phase 1 research domain coverage",
                statement=(
                    f"SWOT & Risk analysis was constrained because Phase 1 research lacked "
                    f"usable coverage for: {missing_str}."
                ),
                epistemic_type="insufficient_evidence",
                missing_information_needed=(
                    f"Completed Phase 1 research outputs covering: {missing_str}."
                ),
                confidence="insufficient",
            )
        )

    # Record unvalidated Phase 1 assumptions explicitly as weaknesses/hypotheses only when present.
    if bundle.assumptions and not weaknesses:
        w_idx += 1
        weaknesses.append(
            _LLMProposedFinding(
                finding_id=f"swot_w{w_idx}",
                title="Unvalidated core founder assumptions",
                statement=(
                    f"The concept currently relies on unvalidated assumption(s) from Phase 1: "
                    f"{bundle.assumptions[0]}"
                ),
                epistemic_type="assumption_or_hypothesis",
                validation_method=(
                    "Test this assumption directly via structured target-customer interviews "
                    "or a lightweight pilot before full buildout."
                ),
                confidence="low",
            )
        )

    has_direct = any(
        f.epistemic_type == "evidence_backed"
        for f in (*strengths, *weaknesses, *opportunities, *threats)
    )
    summary_parts = [
        f"Deterministic DEMO SWOT & Risk synthesis for '{research_input.normalized_idea}'",
        (
            f"using {len(bundle.canonical_sources)} canonical source(s) and "
            f"{len(bundle.claims)} claim(s)."
        ),
    ]
    if readiness.missing_domains:
        summary_parts.append(
            f"Missing research domains: {', '.join(readiness.missing_domains)}."
        )

    demo_confidence: EvidenceConfidence = (
        "medium"
        if (has_direct and readiness.readiness_level == "full_coverage")
        else "low"
    )
    return SWOTRiskLLMOutput(
        status="partial" if readiness.readiness_level != "full_coverage" else "completed",
        summary=" ".join(summary_parts),
        confidence=demo_confidence,
        strengths=strengths,
        weaknesses=weaknesses,
        opportunities=opportunities,
        threats=threats,
        technical_risks=technical_risks,
        market_risks=market_risks,
        financial_risks=financial_risks,
        operational_risks=operational_risks,
        regulatory_risks=regulatory_risks,
        key_strategic_observations=observations,
        assumptions=[
            StrategicAssumption(
                statement=a,
                rationale="Carried forward from Phase 1 research assumptions.",
            )
            for a in bundle.assumptions
        ],
        missing_information=list(bundle.missing_information),
        limitations=list(readiness.required_limitations),
        available_research_domains=list(research_input.available_domains),
        missing_research_domains=list(research_input.missing_domains),
    )


# ---------------------------------------------------------------------------
# Controlled Short-Circuit & Failure Responses
# ---------------------------------------------------------------------------


def _insufficient_evidence_response(
    research_input: Phase2ResearchInput,
    *,
    mode: SWOTExecutionMode,
) -> SWOTRiskAnalysisResponse:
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
            "Short-circuited SWOT & Risk analysis without invoking an LLM because "
            "no usable Phase 1 evidence exists.",
        ]
    )
    response = SWOTRiskAnalysisResponse(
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
        execution_metadata=SWOTExecutionMetadata(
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
                    and not any(i.severity == "error" for i in issues),
                    "grounding_error_count": sum(
                        1 for i in issues if i.severity == "error"
                    ),
                    "grounding_warning_count": sum(
                        1 for i in issues if i.severity == "warning"
                    ),
                    "grounding_issues": issues,
                }
            )
        }
    )


def _failure_response(
    *,
    mode: SWOTExecutionMode,
    error_code: str,
    error_message: str,
    research_input: Phase2ResearchInput | None = None,
    attempted_providers: Sequence[str] = (),
    fallback_reason: str | None = None,
) -> SWOTRiskAnalysisResponse:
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

    return SWOTRiskAnalysisResponse(
        execution_status="failed",
        status="unavailable",
        summary=None,
        confidence="insufficient",
        assumptions=assumptions,
        missing_information=missing_info,
        limitations=limitations,
        available_research_domains=avail_domains,
        missing_research_domains=miss_domains,
        execution_metadata=SWOTExecutionMetadata(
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
    """Map LLM router / provider exceptions to safe, secret-free error codes."""
    if isinstance(exc, LLMAllProvidersFailedError):
        attempted = [a.get("provider", "unknown") for a in exc.attempts]
        error_types = [a.get("error_type", "provider_error") for a in exc.attempts]
        fallback_reason = error_types[0] if error_types else None
        if error_types and all(et == "timeout" for et in error_types):
            return (
                "llm_timeout",
                "SWOT & Risk LLM analysis timed out across all configured providers.",
                attempted,
                fallback_reason,
            )
        if error_types and all(et in ("invalid_output", "validation_error") for et in error_types):
            return (
                "invalid_llm_output",
                "LLM providers returned invalid structured SWOT & Risk output.",
                attempted,
                fallback_reason,
            )
        return (
            "llm_provider_failed",
            "All configured LLM providers failed during SWOT & Risk analysis.",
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
            "LLM returned malformed or schema-invalid SWOT & Risk output.",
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
            "SWOT & Risk LLM request timed out before completion.",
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
            "LLM provider request failed during SWOT & Risk analysis.",
            [provider_name],
            None,
        )

    return (
        "unexpected_error",
        "An unexpected error occurred during SWOT & Risk analysis.",
        [],
        None,
    )


# ---------------------------------------------------------------------------
# Phase 2 SWOT & Risk Analysis Agent
# ---------------------------------------------------------------------------


class SWOTRiskAgent:
    """Evidence-grounded Phase 2 SWOT & Risk Analysis Agent.

    Consumes `Phase2ResearchInput` only. Performs zero independent web searches
    and never invokes Phase 1 research agents.
    """

    def __init__(
        self,
        *,
        mode: SWOTExecutionMode = "demo",
        llm_service: LLMFallbackService | None = None,
        prompt_path: Path | None = None,
        temperature: float = 0.2,
    ) -> None:
        if mode not in ("demo", "live"):
            raise ValueError(f"Unsupported SWOTRiskAgent mode: {mode!r}.")
        self._mode: SWOTExecutionMode = mode
        self._llm_service = llm_service
        self._prompt_path = prompt_path
        self._temperature = temperature

    @property
    def mode(self) -> SWOTExecutionMode:
        return self._mode

    def _get_llm_service(self) -> LLMFallbackService:
        if self._llm_service is None:
            self._llm_service = LLMFallbackService()
        return self._llm_service

    def run(
        self,
        research_input: Phase2ResearchInput | None,
    ) -> SWOTRiskAnalysisResponse:
        """Execute SWOT & Risk analysis synchronously from `Phase2ResearchInput`."""
        if not isinstance(research_input, Phase2ResearchInput):
            return _failure_response(
                mode=self._mode,
                error_code="invalid_research_input",
                error_message=(
                    "SWOT & Risk analysis requires a valid Phase2ResearchInput."
                ),
            )

        # Short-circuit cleanly when Phase 1 produced no usable evidence (no LLM calls).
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
                    model="deterministic-swot-v1",
                    attempted_providers=["demo"],
                )

            digest = build_swot_research_digest(research_input)
            truncation_notes = list(digest.get("digest_truncation_notes", []))
            system_prompt = load_swot_system_prompt(self._prompt_path)
            user_prompt = _format_user_prompt(digest)

            llm_service = self._get_llm_service()
            gen_result = llm_service.generate_structured(
                prompt=user_prompt,
                system_instruction=system_prompt,
                response_schema=SWOTRiskLLMOutput,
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
                    "Structured SWOT & Risk response failed Pydantic validation."
                )
            logger.warning(
                "SWOTRiskAgent execution failed with %s (mode=%s, attempted=%s)",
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
            logger.exception("Unexpected error in SWOTRiskAgent (mode=%s)", self._mode)
            return _failure_response(
                mode=self._mode,
                error_code="unexpected_error",
                error_message="An unexpected error occurred during SWOT & Risk analysis.",
                research_input=research_input,
            )

    async def arun(
        self,
        research_input: Phase2ResearchInput | None,
    ) -> SWOTRiskAnalysisResponse:
        """Async wrapper executing `run()` off the event loop with cooperative cancellation."""
        return await run_in_cancellable_thread(self.run, research_input)


__all__ = [
    "DEFAULT_SWOT_PROMPT_PATH",
    "SWOTRiskAgent",
    "build_swot_research_digest",
    "classify_risk_priority_tier",
    "load_swot_system_prompt",
    "prioritize_risks",
]
