"""Deterministic provenance preservation, reference verification, and confidence auditing.

Reuses `AggregatedResearchBundle` and `app.graph.grounding.resolve_evidence_provenance`
read-only without re-implementing Phase 1 aggregation, fabricating canonical IDs,
rewriting source excerpts, upgrading inferences to facts, or averaging confidence scales.
"""

from __future__ import annotations

from collections import Counter

from app.agents.competitor_analysis.schemas import CompetitorReport
from app.agents.final_evaluation.schemas import (
    AgentConfidenceEntry,
    EvidenceConfidenceAssessment,
    ProvenanceReferenceAnomaly,
    QualitativeConfidenceAssessment,
    QualitativeConfidenceLevel,
    RejectedStrategicFindingSummary,
    SectionAvailability,
)
from app.agents.gtm_strategy.schemas import GTMStrategyResponse
from app.agents.market_analysis.schemas import MarketAnalysisResponse
from app.agents.mvp_recommendation.schemas import MVPRecommendationResponse
from app.agents.swot_risk._phase2_schemas import SWOTRiskAnalysisResponse
from app.graph.contracts import AggregatedResearchBundle
from app.graph.grounding import resolve_evidence_provenance
from app.graph.phase2_contracts import StrategicEvidenceRef
from app.schemas.agent1 import Agent1RunResponse


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def _iter_strategic_evidence_refs(
    output: SWOTRiskAnalysisResponse | MVPRecommendationResponse | GTMStrategyResponse,
) -> list[tuple[str, StrategicEvidenceRef]]:
    """Collect every (path, StrategicEvidenceRef) pair from a concrete strategic response."""
    collected: list[tuple[str, StrategicEvidenceRef]] = []
    top_refs = getattr(output, "evidence_refs", None)
    if isinstance(top_refs, StrategicEvidenceRef):
        collected.append(("evidence_refs", top_refs))

    if isinstance(output, SWOTRiskAnalysisResponse):
        collections = (
            ("strengths", output.strengths),
            ("weaknesses", output.weaknesses),
            ("opportunities", output.opportunities),
            ("threats", output.threats),
            ("key_strategic_observations", output.key_strategic_observations),
            ("technical_risks", output.technical_risks),
            ("market_risks", output.market_risks),
            ("financial_risks", output.financial_risks),
            ("operational_risks", output.operational_risks),
            ("regulatory_risks", output.regulatory_risks),
        )
        for name, items in collections:
            for idx, item in enumerate(items):
                refs = getattr(item, "evidence_refs", None)
                if isinstance(refs, StrategicEvidenceRef):
                    collected.append((f"{name}[{idx}].evidence_refs", refs))
    elif isinstance(output, MVPRecommendationResponse):
        for attr in ("problem_solution", "early_adopter_profile", "mvp_scope"):
            obj = getattr(output, attr, None)
            refs = getattr(obj, "evidence_refs", None) if obj is not None else None
            if isinstance(refs, StrategicEvidenceRef):
                collected.append((f"{attr}.evidence_refs", refs))
        for name, items in (
            ("core_features", output.core_features),
            ("validation_experiments", output.validation_experiments),
            ("success_metrics", output.success_metrics),
            ("dependencies", output.dependencies),
        ):
            for idx, item in enumerate(items):
                refs = getattr(item, "evidence_refs", None)
                if isinstance(refs, StrategicEvidenceRef):
                    collected.append((f"{name}[{idx}].evidence_refs", refs))
    elif isinstance(output, GTMStrategyResponse):
        for attr in ("market_entry_strategy", "positioning_messaging"):
            obj = getattr(output, attr, None)
            refs = getattr(obj, "evidence_refs", None) if obj is not None else None
            if isinstance(refs, StrategicEvidenceRef):
                collected.append((f"{attr}.evidence_refs", refs))
        if output.positioning_messaging is not None:
            pos = output.positioning_messaging
            for sub_name, sub_items in (
                ("differentiation_hypotheses", pos.differentiation_hypotheses),
                ("observed_competitor_positioning", pos.observed_competitor_positioning),
            ):
                for idx, item in enumerate(sub_items):
                    refs = getattr(item, "evidence_refs", None)
                    if isinstance(refs, StrategicEvidenceRef):
                        collected.append(
                            (f"positioning_messaging.{sub_name}[{idx}].evidence_refs", refs)
                        )
        for name, items in (
            ("acquisition_channels", output.acquisition_channels),
            ("pricing_hypotheses", output.pricing_hypotheses),
            ("launch_strategy", output.launch_strategy),
            ("customer_validation_strategy", output.customer_validation_strategy),
            ("retention_considerations", output.retention_considerations),
            ("success_metrics", output.success_metrics),
            ("risks_and_dependencies", output.risks_and_dependencies),
        ):
            for idx, item in enumerate(items):
                refs = getattr(item, "evidence_refs", None)
                if isinstance(refs, StrategicEvidenceRef):
                    collected.append((f"{name}[{idx}].evidence_refs", refs))

    return collected


def audit_strategic_references(
    *,
    agent_name: str,
    output: SWOTRiskAnalysisResponse | MVPRecommendationResponse | GTMStrategyResponse | None,
    bundle: AggregatedResearchBundle | None,
) -> tuple[list[str], list[ProvenanceReferenceAnomaly]]:
    """Verify strategic evidence references against `AggregatedResearchBundle`.

    Returns:
        - `verified_canonical_ids`: deduplicated, sorted canonical source IDs that
          exist in `bundle` (never fabricating IDs or accepting unknown IDs).
        - `anomalies`: deterministic list of unknown or unresolvable references.
    """
    if output is None:
        return [], []

    ref_pairs = _iter_strategic_evidence_refs(output)
    verified_csrc_ids: list[str] = []
    anomalies: list[ProvenanceReferenceAnomaly] = []
    seen_anomalies: set[tuple[str, str, str]] = set()

    if bundle is None:
        for path, refs in ref_pairs:
            for csrc_id in refs.canonical_source_ids:
                key = ("canonical_source_id", csrc_id, path)
                if key not in seen_anomalies:
                    seen_anomalies.add(key)
                    anomalies.append(
                        ProvenanceReferenceAnomaly(
                            agent=agent_name,
                            reference_type="canonical_source_id",
                            reference_id=csrc_id,
                            path=path,
                            reason=(
                                "No AggregatedResearchBundle is available to verify this "
                                "reference."
                            ),
                        )
                    )
            for claim_id in refs.claim_ids:
                key = ("claim_id", claim_id, path)
                if key not in seen_anomalies:
                    seen_anomalies.add(key)
                    anomalies.append(
                        ProvenanceReferenceAnomaly(
                            agent=agent_name,
                            reference_type="claim_id",
                            reference_id=claim_id,
                            path=path,
                            reason=(
                                "No AggregatedResearchBundle is available to verify this "
                                "claim ID."
                            ),
                        )
                    )
        return [], anomalies

    for path, refs in ref_pairs:
        resolved = resolve_evidence_provenance(refs, bundle)
        for src in resolved.canonical_sources:
            verified_csrc_ids.append(src.canonical_source_id)
        for claim in resolved.claims:
            verified_csrc_ids.extend(claim.canonical_source_ids)

        for unknown_src in resolved.unknown_canonical_source_ids:
            key = ("canonical_source_id", unknown_src, path)
            if key not in seen_anomalies:
                seen_anomalies.add(key)
                anomalies.append(
                    ProvenanceReferenceAnomaly(
                        agent=agent_name,
                        reference_type="canonical_source_id",
                        reference_id=unknown_src,
                        path=path,
                        reason=(
                            "Referenced canonical_source_id does not exist in "
                            "AggregatedResearchBundle."
                        ),
                    )
                )
        for unknown_claim in resolved.unknown_claim_ids:
            key = ("claim_id", unknown_claim, path)
            if key not in seen_anomalies:
                seen_anomalies.add(key)
                anomalies.append(
                    ProvenanceReferenceAnomaly(
                        agent=agent_name,
                        reference_type="claim_id",
                        reference_id=unknown_claim,
                        path=path,
                        reason="Referenced claim_id does not exist in AggregatedResearchBundle.",
                    )
                )
        for unknown_orig in resolved.unknown_original_source_ids:
            key = ("original_source_id", unknown_orig, path)
            if key not in seen_anomalies:
                seen_anomalies.add(key)
                anomalies.append(
                    ProvenanceReferenceAnomaly(
                        agent=agent_name,
                        reference_type="original_source_id",
                        reference_id=unknown_orig,
                        path=path,
                        reason=(
                            "Referenced original_source_id does not map to any canonical source."
                        ),
                    )
                )

    return _dedupe_preserve_order(verified_csrc_ids), anomalies


def collect_rejected_strategic_findings(
    *,
    swot_output: SWOTRiskAnalysisResponse | None,
    mvp_output: MVPRecommendationResponse | None,
    gtm_output: GTMStrategyResponse | None,
) -> list[RejectedStrategicFindingSummary]:
    """Preserve rejected grounding diagnostics from SWOT, MVP, and GTM metadata."""
    summaries: list[RejectedStrategicFindingSummary] = []

    if swot_output is not None and swot_output.execution_metadata is not None:
        for rec in swot_output.execution_metadata.rejected_findings:
            summaries.append(
                RejectedStrategicFindingSummary(
                    agent="swot_risk",
                    item_id=rec.item_id,
                    section=rec.section,
                    title_or_statement=rec.title_or_statement,
                    reason_codes=tuple(rec.reason_codes),
                )
            )

    if mvp_output is not None and mvp_output.execution_metadata is not None:
        for rec in mvp_output.execution_metadata.rejected_items:
            summaries.append(
                RejectedStrategicFindingSummary(
                    agent="mvp_recommendation",
                    item_id=rec.item_id,
                    section=rec.section,
                    title_or_statement=rec.title_or_statement,
                    reason_codes=tuple(rec.reason_codes),
                )
            )

    if gtm_output is not None and gtm_output.execution_metadata is not None:
        for rec in gtm_output.execution_metadata.rejected_items:
            summaries.append(
                RejectedStrategicFindingSummary(
                    agent="gtm_strategy",
                    item_id=rec.item_id,
                    section=rec.section,
                    title_or_statement=rec.title_or_statement,
                    reason_codes=tuple(rec.reason_codes),
                )
            )

    return summaries


def build_per_agent_confidence(
    *,
    agent1_output: Agent1RunResponse | None,
    agent1_availability: SectionAvailability,
    agent2_output: MarketAnalysisResponse | None,
    agent2_availability: SectionAvailability,
    agent3_output: CompetitorReport | None,
    agent3_availability: SectionAvailability,
    swot_output: SWOTRiskAnalysisResponse | None,
    swot_availability: SectionAvailability,
    mvp_output: MVPRecommendationResponse | None,
    mvp_availability: SectionAvailability,
    gtm_output: GTMStrategyResponse | None,
    gtm_availability: SectionAvailability,
) -> list[AgentConfidenceEntry]:
    """Preserve each agent's native confidence indicator verbatim (never averaged)."""
    a1_meta = getattr(agent1_output, "execution_metadata", None) if agent1_output else None
    a1_completeness = getattr(a1_meta, "average_metadata_completeness", None)
    a1_value = (
        f"{a1_completeness:.2f}"
        if isinstance(a1_completeness, (int, float)) and not isinstance(a1_completeness, bool)
        else None
    )

    a2_conf = getattr(agent2_output, "overall_confidence", None) if agent2_output else None
    a3_ev_status = getattr(agent3_output, "evidence_status", None) if agent3_output else None

    swot_conf = getattr(swot_output, "confidence", None) if swot_output else None
    mvp_conf = getattr(mvp_output, "confidence", None) if mvp_output else None
    gtm_conf = getattr(gtm_output, "confidence", None) if gtm_output else None

    return [
        AgentConfidenceEntry(
            agent="agent1",
            native_metric_name="average_metadata_completeness",
            native_value=a1_value,
            scale_description=(
                "0.00-1.00 metadata presence score across packaged sources "
                "(measures metadata presence only, not factual accuracy)."
            ),
            availability=agent1_availability,
        ),
        AgentConfidenceEntry(
            agent="agent2",
            native_metric_name="overall_confidence",
            native_value=str(a2_conf.value if hasattr(a2_conf, "value") else a2_conf)
            if a2_conf is not None
            else None,
            scale_description="ConfidenceLevel enum: low | medium | high.",
            availability=agent2_availability,
        ),
        AgentConfidenceEntry(
            agent="agent3",
            native_metric_name="evidence_status",
            native_value=str(a3_ev_status) if a3_ev_status is not None else None,
            scale_description=(
                "EvidenceStatus literal: source_attributed | partial | degraded | insufficient."
            ),
            availability=agent3_availability,
        ),
        AgentConfidenceEntry(
            agent="swot_risk",
            native_metric_name="confidence",
            native_value=str(swot_conf) if swot_conf is not None else None,
            scale_description="EvidenceConfidence literal: high | medium | low | insufficient.",
            availability=swot_availability,
        ),
        AgentConfidenceEntry(
            agent="mvp_recommendation",
            native_metric_name="confidence",
            native_value=str(mvp_conf) if mvp_conf is not None else None,
            scale_description="EvidenceConfidence literal: high | medium | low | insufficient.",
            availability=mvp_availability,
        ),
        AgentConfidenceEntry(
            agent="gtm_strategy",
            native_metric_name="confidence",
            native_value=str(gtm_conf) if gtm_conf is not None else None,
            scale_description="EvidenceConfidence literal: high | medium | low | insufficient.",
            availability=gtm_availability,
        ),
    ]


def build_qualitative_confidence(
    *,
    bundle: AggregatedResearchBundle | None,
    anomalies: list[ProvenanceReferenceAnomaly],
    rejected_findings: list[RejectedStrategicFindingSummary],
    available_agent_count: int,
    failed_agent_count: int,
    insufficient_agent_count: int = 0,
) -> QualitativeConfidenceAssessment:
    """Compute a transparent qualitative confidence assessment without numeric averaging."""
    limitations: list[str] = []

    if bundle is None or not bundle.canonical_sources:
        limitations.append("No canonical web-research sources are present in the evaluation.")
        if failed_agent_count > 0:
            limitations.append(
                f"{failed_agent_count} agent(s) failed or timed out during workflow execution."
            )
        level: QualitativeConfidenceLevel = (
            "unavailable"
            if (available_agent_count == 0 and insufficient_agent_count == 0)
            else "insufficient"
        )
        return QualitativeConfidenceAssessment(
            level=level,
            rationale=(
                "Evidence is insufficient or unavailable to establish a reliable evaluation; "
                "all missing sections and failed agents are disclosed explicitly."
            ),
            key_limitations=limitations,
        )

    sufficiency = bundle.evidence_quality_summary.overall_sufficiency
    if bundle.conflicting_evidence:
        limitations.append(
            f"{len(bundle.conflicting_evidence)} unresolved evidence conflict(s) exist across "
            "retrieved research sources."
        )
    if failed_agent_count > 0:
        limitations.append(
            f"{failed_agent_count} agent(s) did not complete successfully, limiting "
            "cross-domain coverage."
        )
    if anomalies:
        limitations.append(
            f"{len(anomalies)} strategic evidence reference(s) could not be resolved against "
            "AggregatedResearchBundle and were excluded from verified citations."
        )
    if rejected_findings:
        limitations.append(
            f"{len(rejected_findings)} strategic finding(s) were rejected by Phase 2 grounding "
            "checks and remain surfaced in diagnostics."
        )
    for lim in bundle.limitations:
        limitations.append(lim)

    deduped_limitations = _dedupe_preserve_order(limitations)

    if sufficiency == "insufficient":
        return QualitativeConfidenceAssessment(
            level="insufficient",
            rationale=(
                "Aggregated Phase 1 research reports insufficient evidence coverage; strategic "
                "conclusions cannot be treated as validated."
            ),
            key_limitations=deduped_limitations,
        )

    if (
        sufficiency in ("sufficient", "strong")
        and failed_agent_count == 0
        and not anomalies
        and len(bundle.canonical_sources) >= 2
    ):
        return QualitativeConfidenceAssessment(
            level="moderate_with_caveats",
            rationale=(
                "Multiple canonical research sources and all six agents contributed outputs, "
                "subject to standard secondary-research caveats and strategic assumptions."
            ),
            key_limitations=deduped_limitations,
        )

    return QualitativeConfidenceAssessment(
        level="low_with_gaps",
        rationale=(
            "Usable research evidence is present, but partial agent coverage, secondary-source "
            "limitations, or unresolved strategic assumptions warrant founder validation."
        ),
        key_limitations=deduped_limitations,
    )


def build_evidence_confidence_assessment(
    *,
    bundle: AggregatedResearchBundle | None,
    agent1_output: Agent1RunResponse | None,
    agent1_availability: SectionAvailability,
    agent2_output: MarketAnalysisResponse | None,
    agent2_availability: SectionAvailability,
    agent3_output: CompetitorReport | None,
    agent3_availability: SectionAvailability,
    swot_output: SWOTRiskAnalysisResponse | None,
    swot_availability: SectionAvailability,
    mvp_output: MVPRecommendationResponse | None,
    mvp_availability: SectionAvailability,
    gtm_output: GTMStrategyResponse | None,
    gtm_availability: SectionAvailability,
    anomalies: list[ProvenanceReferenceAnomaly],
    available_agent_count: int,
    failed_agent_count: int,
    insufficient_agent_count: int = 0,
) -> EvidenceConfidenceAssessment:
    """Assemble Section 10 preserving canonical provenance and individual confidence metrics."""
    canonical_sources = list(bundle.canonical_sources) if bundle is not None else []
    origin_mappings = dict(bundle.canonical_source_id_by_origin) if bundle is not None else {}
    canonical_claims = list(bundle.claims) if bundle is not None else []
    numeric_facts = list(bundle.numeric_facts) if bundle is not None else []
    unresolved_conflicts = list(bundle.conflicting_evidence) if bundle is not None else []

    epistemic_counter: Counter[str] = Counter(claim.epistemic_type for claim in canonical_claims)
    epistemic_distribution = dict(sorted(epistemic_counter.items()))

    agent_attribution: dict[str, list[str]] = {"agent1": [], "agent2": [], "agent3": []}
    for src in canonical_sources:
        for agent_id in src.contributing_agents:
            agent_attribution.setdefault(agent_id, []).append(src.canonical_source_id)
    agent_attribution = {
        key: _dedupe_preserve_order(vals) for key, vals in sorted(agent_attribution.items())
    }

    rejected_findings = collect_rejected_strategic_findings(
        swot_output=swot_output,
        mvp_output=mvp_output,
        gtm_output=gtm_output,
    )
    per_agent_confidence = build_per_agent_confidence(
        agent1_output=agent1_output,
        agent1_availability=agent1_availability,
        agent2_output=agent2_output,
        agent2_availability=agent2_availability,
        agent3_output=agent3_output,
        agent3_availability=agent3_availability,
        swot_output=swot_output,
        swot_availability=swot_availability,
        mvp_output=mvp_output,
        mvp_availability=mvp_availability,
        gtm_output=gtm_output,
        gtm_availability=gtm_availability,
    )
    qualitative_confidence = build_qualitative_confidence(
        bundle=bundle,
        anomalies=anomalies,
        rejected_findings=rejected_findings,
        available_agent_count=available_agent_count,
        failed_agent_count=failed_agent_count,
        insufficient_agent_count=insufficient_agent_count,
    )

    coverage_limitations: list[str] = []
    if bundle is not None:
        coverage_limitations.extend(bundle.limitations)
        coverage_limitations.extend(bundle.missing_information)
        coverage_limitations.extend(bundle.research_gaps)
    else:
        coverage_limitations.append("Aggregated research bundle was not available.")

    return EvidenceConfidenceAssessment(
        canonical_sources=canonical_sources,
        original_source_id_mappings=origin_mappings,
        canonical_claims=canonical_claims,
        numeric_facts=numeric_facts,
        epistemic_distribution=epistemic_distribution,
        agent_source_attribution=agent_attribution,
        unresolved_evidence_conflicts=unresolved_conflicts,
        unknown_or_invalid_references=list(anomalies),
        rejected_strategic_findings=rejected_findings,
        per_agent_confidence=per_agent_confidence,
        qualitative_confidence=qualitative_confidence,
        evidence_coverage_limitations=_dedupe_preserve_order(coverage_limitations),
    )


def canonical_sources_for_phase1_agent(
    bundle: AggregatedResearchBundle | None,
    agent_id: str,
) -> list[str]:
    """Return deduplicated canonical source IDs attributed to a Phase 1 agent."""
    if bundle is None:
        return []
    return _dedupe_preserve_order(
        [
            src.canonical_source_id
            for src in bundle.canonical_sources
            if agent_id in src.contributing_agents
        ]
    )


__all__ = [
    "audit_strategic_references",
    "build_evidence_confidence_assessment",
    "build_per_agent_confidence",
    "build_qualitative_confidence",
    "canonical_sources_for_phase1_agent",
    "collect_rejected_strategic_findings",
]
