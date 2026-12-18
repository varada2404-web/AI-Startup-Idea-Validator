"""Deterministic, LLM-free FinalEvaluationComposer combining all six agent outputs.

Consumes the actual completed two-phase `OrchestrationGraphState` and produces one
structured, provenance-preserving `FinalEvaluationResponse` without invoking agents,
recalculating market sizing, mutating recommendations, averaging confidence scales,
or fabricating missing information.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, TypeVar

from app.agents.competitor_analysis.schemas import CompetitorReport, CompetitorSearchStatus
from app.agents.final_evaluation.consistency import detect_cross_agent_consistency
from app.agents.final_evaluation.provenance import (
    audit_strategic_references,
    build_evidence_confidence_assessment,
    canonical_sources_for_phase1_agent,
)
from app.agents.final_evaluation.schemas import (
    AgentExecutionRecord,
    CompetitiveAssessment,
    ComposerError,
    ComposerExecutionStatus,
    EvaluationCompleteness,
    EvaluationMetadata,
    ExecutionLimitationReport,
    ExecutiveSummary,
    FinalEvaluationResponse,
    GTMStrategySection,
    IdeaResearchAssessment,
    MarketAssessment,
    MVPRecommendationSection,
    OverallWorkflowStatus,
    ProvenanceReferenceAnomaly,
    SectionAvailability,
    SWOTRiskAssessmentSection,
)
from app.agents.gtm_strategy.schemas import GTMStrategyResponse
from app.agents.market_analysis.schemas import MarketAnalysisResponse, MarketAnalysisStatus
from app.agents.mvp_recommendation.schemas import MVPRecommendationResponse
from app.agents.orchestrator.schemas import (
    AgentError,
    AgentStatus,
    OrchestrationStatus,
    StartupSubmission,
)
from app.agents.swot_risk._phase2_schemas import SWOTRiskAnalysisResponse
from app.graph.contracts import AggregatedResearchBundle
from app.graph.routing import (
    NODE_AGENT1,
    NODE_AGENT2,
    NODE_AGENT3,
    NODE_GTM,
    NODE_MVP,
    NODE_SWOT,
)
from app.graph.state import StrategicStatus
from app.schemas.agent1 import Agent1OverallStatus, Agent1RunResponse

ModelT = TypeVar("ModelT")


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def _coerce_agent_status(raw: object) -> AgentStatus:
    if isinstance(raw, AgentStatus):
        return raw
    if isinstance(raw, str):
        try:
            return AgentStatus(raw)
        except ValueError:
            return AgentStatus.FAILED
    return AgentStatus.WAITING


def _coerce_errors(raw: object) -> list[AgentError]:
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, AgentError)]


def _validate_output(
    *,
    raw: object,
    expected_cls: type[ModelT],
    agent_label: str,
    composer_errors: list[ComposerError],
    malformed_list: list[str],
) -> tuple[ModelT | None, bool]:
    """Validate that a state output matches its expected concrete Pydantic model."""
    if raw is None:
        return None, False
    if isinstance(raw, expected_cls):
        return raw, False
    malformed_list.append(
        f"{agent_label}: expected {expected_cls.__name__}, received {type(raw).__name__}."
    )
    composer_errors.append(
        ComposerError(
            code="malformed_agent_output",
            message=(
                f"Ignored malformed output for {agent_label} "
                f"(expected {expected_cls.__name__}, got {type(raw).__name__})."
            ),
            section=agent_label,
        )
    )
    return None, True


def _resolve_phase1_availability(
    status: AgentStatus,
    output: object,
    malformed: bool,
    *,
    is_partial: bool = False,
    is_insufficient: bool = False,
) -> SectionAvailability:
    if malformed:
        return "malformed"
    if output is None:
        if status == AgentStatus.FAILED:
            return "failed"
        return "unavailable"
    if status == AgentStatus.FAILED:
        return "failed"
    if is_insufficient:
        return "insufficient_evidence"
    if is_partial:
        return "partial"
    if status == AgentStatus.SUCCEEDED:
        return "available"
    return "unavailable"


def _resolve_phase2_availability(
    status: AgentStatus,
    output: SWOTRiskAnalysisResponse | MVPRecommendationResponse | GTMStrategyResponse | None,
    malformed: bool,
) -> SectionAvailability:
    if malformed:
        return "malformed"
    if output is None:
        if status == AgentStatus.FAILED:
            return "failed"
        return "unavailable"
    exec_status = output.execution_status
    if exec_status == "insufficient_evidence" or status == AgentStatus.SKIPPED:
        return "insufficient_evidence"
    if exec_status == "failed" or status == AgentStatus.FAILED:
        return "failed"
    if exec_status == "partial" or output.status == "partial":
        return "partial"
    if exec_status == "succeeded":
        return "available"
    return "unavailable"


def _build_idea_research_section(
    *,
    status: AgentStatus,
    output: Agent1RunResponse | None,
    malformed: bool,
    bundle: AggregatedResearchBundle | None,
) -> IdeaResearchAssessment:
    if output is None:
        availability = _resolve_phase1_availability(status, None, malformed)
        limitations = (
            ["Agent 1 output was malformed and ignored."]
            if malformed
            else ["Idea Research (Agent 1) output is unavailable."]
        )
        return IdeaResearchAssessment(
            availability=availability,
            execution_status=status,
            coverage_and_limitations=limitations,
        )

    meta = getattr(output, "execution_metadata", None)
    overall = getattr(meta, "overall_status", None)
    is_partial = overall == Agent1OverallStatus.PARTIAL_SUCCESS
    is_insufficient = overall == Agent1OverallStatus.NO_SOURCES
    availability = _resolve_phase1_availability(
        status,
        output,
        malformed=False,
        is_partial=is_partial,
        is_insufficient=is_insufficient,
    )

    findings: list[str] = []
    ev_pkg = getattr(output, "evidence_package", None)
    categories = getattr(ev_pkg, "categories", None) or []
    for cat_bundle in categories:
        cat_name = getattr(cat_bundle, "category", None)
        items = getattr(cat_bundle, "items", None) or getattr(cat_bundle, "evidence", None) or []
        for item in items:
            title = getattr(item, "title", None) or ""
            snippet = getattr(item, "snippet", None) or getattr(item, "content", None) or ""
            cat_label = cat_name.value if hasattr(cat_name, "value") else cat_name
            label = f"[{cat_label}] " if cat_name else ""
            if title and snippet:
                findings.append(f"{label}{title}: {snippet[:240]}")
            elif title:
                findings.append(f"{label}{title}")

    uncovered_raw = getattr(meta, "uncovered_categories", None) or []
    uncovered = [
        c.value if hasattr(c, "value") else str(c) for c in uncovered_raw
    ]
    limitations: list[str] = []
    if uncovered:
        limitations.append(f"Uncovered research categories: {', '.join(uncovered)}.")
    if is_insufficient:
        limitations.append("Agent 1 retrieved no usable web sources.")
    for err in getattr(meta, "errors", None) or []:
        msg = getattr(err, "message", None)
        if msg:
            limitations.append(str(msg))
    brief = getattr(output, "idea_brief", None)
    if brief is not None:
        limitations.extend(getattr(brief, "missing_information", None) or [])

    return IdeaResearchAssessment(
        availability=availability,
        execution_status=status,
        interpreted_idea=brief,
        research_findings=_dedupe(findings),
        canonical_source_ids=canonical_sources_for_phase1_agent(bundle, "agent1"),
        uncovered_categories=_dedupe(uncovered),
        coverage_and_limitations=_dedupe(limitations),
        raw_output=output,
    )


def _build_market_section(
    *,
    status: AgentStatus,
    output: MarketAnalysisResponse | None,
    malformed: bool,
    bundle: AggregatedResearchBundle | None,
) -> MarketAssessment:
    if output is None:
        availability = _resolve_phase1_availability(status, None, malformed)
        limitations = (
            ["Agent 2 output was malformed and ignored."]
            if malformed
            else ["Market Analysis (Agent 2) output is unavailable."]
        )
        return MarketAssessment(
            availability=availability,
            execution_status=status,
            assumptions_and_limitations=limitations,
        )

    is_partial = output.status == MarketAnalysisStatus.PARTIAL
    availability = _resolve_phase1_availability(
        status,
        output,
        malformed=False,
        is_partial=is_partial,
        is_insufficient=output.status == MarketAnalysisStatus.FAILED,
    )

    market_size = getattr(output, "market_size", None)
    market_growth = getattr(output, "market_growth", None)
    customer_analysis = getattr(output, "customer_analysis", None)

    assumptions_and_limitations: list[str] = []
    if market_size is not None:
        for est_label, est in (
            ("TAM", market_size.tam),
            ("SAM", market_size.sam),
            ("SOM", market_size.som),
        ):
            for assumption in est.assumptions:
                assumptions_and_limitations.append(f"{est_label} assumption: {assumption}")
            if est.unavailable_reason:
                assumptions_and_limitations.append(
                    f"{est_label} unavailable: {est.unavailable_reason}"
                )
        assumptions_and_limitations.extend(market_size.discrepancies)
    if market_growth is not None:
        assumptions_and_limitations.extend(market_growth.discrepancies)
    assumptions_and_limitations.extend(getattr(output, "limitations", None) or [])

    return MarketAssessment(
        availability=availability,
        execution_status=status,
        market_definition=getattr(output, "market_overview", None),
        market_size_currency=market_size.currency if market_size is not None else None,
        tam=market_size.tam if market_size is not None else None,
        sam=market_size.sam if market_size is not None else None,
        som=market_size.som if market_size is not None else None,
        market_size_discrepancies=list(market_size.discrepancies) if market_size else [],
        growth_findings=market_growth,
        customer_segments=list(customer_analysis.primary_segments) if customer_analysis else [],
        pain_points=list(customer_analysis.pain_points) if customer_analysis else [],
        demand_signals=list(customer_analysis.demand_signals) if customer_analysis else [],
        market_opportunities=list(getattr(output, "industry_opportunities", None) or []),
        geographic_opportunities=list(getattr(output, "geographic_opportunities", None) or []),
        assumptions_and_limitations=_dedupe(assumptions_and_limitations),
        agent_confidence=getattr(output, "overall_confidence", None),
        canonical_source_ids=canonical_sources_for_phase1_agent(bundle, "agent2"),
        raw_output=output,
    )


def _build_competitive_section(
    *,
    status: AgentStatus,
    output: CompetitorReport | None,
    malformed: bool,
    bundle: AggregatedResearchBundle | None,
) -> CompetitiveAssessment:
    if output is None:
        availability = _resolve_phase1_availability(status, None, malformed)
        limitations = (
            ["Agent 3 output was malformed and ignored."]
            if malformed
            else ["Competitor Analysis (Agent 3) output is unavailable."]
        )
        return CompetitiveAssessment(
            availability=availability,
            execution_status=status,
            search_and_evidence_limitations=limitations,
        )

    is_insufficient = output.evidence_status == "insufficient"
    is_partial = output.evidence_status in ("partial", "degraded") or (
        output.search_status == CompetitorSearchStatus.PARTIAL
    )
    availability = _resolve_phase1_availability(
        status,
        output,
        malformed=False,
        is_partial=is_partial,
        is_insufficient=is_insufficient,
    )

    classification_notes: list[str] = []
    offerings_map: dict[str, list[str]] = {}
    for comp in output.competitors:
        basis = comp.classification_basis or "Analytical inference only."
        classification_notes.append(
            f"{comp.name} ({comp.competitor_type}): {basis}"
        )
        offerings_map[comp.name] = list(comp.offerings)

    limitations: list[str] = list(output.errors)
    if output.evidence_status in ("degraded", "insufficient"):
        limitations.append(f"Competitor evidence status is '{output.evidence_status}'.")
    if output.search_status in (CompetitorSearchStatus.PARTIAL, CompetitorSearchStatus.FAILED):
        limitations.append(f"Competitor search status is '{output.search_status.value}'.")
    if output.unsupported_claims_count > 0:
        limitations.append(
            f"{output.unsupported_claims_count} unsupported competitor claim(s) were filtered."
        )

    return CompetitiveAssessment(
        availability=availability,
        execution_status=status,
        search_status=output.search_status,
        evidence_status=output.evidence_status,
        competitors=list(output.competitors),
        classification_notes=_dedupe(classification_notes),
        evidence_backed_offerings=offerings_map,
        competitive_positioning_summary=output.summary or None,
        market_gaps=list(output.gap_analysis),
        market_gap_claims=list(output.market_gap_claims),
        unavailable_information=list(output.unavailable_information),
        search_and_evidence_limitations=_dedupe(limitations),
        unsupported_claims_count=output.unsupported_claims_count,
        canonical_source_ids=canonical_sources_for_phase1_agent(bundle, "agent3"),
        raw_output=output,
    )


def _build_swot_section(
    *,
    status: AgentStatus,
    output: SWOTRiskAnalysisResponse | None,
    malformed: bool,
    verified_refs: list[str],
) -> SWOTRiskAssessmentSection:
    availability = _resolve_phase2_availability(status, output, malformed)
    if output is None:
        limitations = (
            ["SWOT & Risk output was malformed and ignored."]
            if malformed
            else ["SWOT & Risk Analysis output is unavailable."]
        )
        return SWOTRiskAssessmentSection(
            availability=availability,
            execution_status=status,
            limitations=limitations,
        )

    return SWOTRiskAssessmentSection(
        availability=availability,
        execution_status=status,
        analysis_status=output.status,
        summary=output.summary,
        strengths=list(output.strengths),
        weaknesses=list(output.weaknesses),
        opportunities=list(output.opportunities),
        threats=list(output.threats),
        technical_risks=list(output.technical_risks),
        market_risks=list(output.market_risks),
        financial_risks=list(output.financial_risks),
        operational_risks=list(output.operational_risks),
        regulatory_risks=list(output.regulatory_risks),
        prioritized_risks=list(output.prioritized_risks),
        key_strategic_observations=list(output.key_strategic_observations),
        evidence_references=verified_refs,
        missing_information=list(output.missing_information),
        limitations=list(output.limitations),
        agent_confidence=output.confidence,
        raw_output=output,
    )


def _build_mvp_section(
    *,
    status: AgentStatus,
    output: MVPRecommendationResponse | None,
    malformed: bool,
    verified_refs: list[str],
) -> MVPRecommendationSection:
    availability = _resolve_phase2_availability(status, output, malformed)
    if output is None:
        limitations = (
            ["MVP Recommendation output was malformed and ignored."]
            if malformed
            else ["MVP Recommendation output is unavailable."]
        )
        return MVPRecommendationSection(
            availability=availability,
            execution_status=status,
            limitations=limitations,
        )

    return MVPRecommendationSection(
        availability=availability,
        execution_status=status,
        analysis_status=output.status,
        summary=output.summary,
        problem_solution=output.problem_solution,
        early_adopter_profile=output.early_adopter_profile,
        mvp_scope=output.mvp_scope,
        # Preserve exact concrete MVPFeatureSpec list (including `could_have`) without reordering.
        prioritized_features=list(output.core_features),
        prioritized_roadmap=list(output.prioritized_roadmap),
        deferred_features=list(output.deferred_features),
        dependencies=list(output.dependencies),
        experiments=list(output.validation_experiments),
        success_metrics=list(output.success_metrics),
        assumptions=list(output.assumptions),
        evidence_references=verified_refs,
        missing_information=list(output.missing_information),
        limitations=list(output.limitations),
        agent_confidence=output.confidence,
        raw_output=output,
    )


def _build_gtm_section(
    *,
    status: AgentStatus,
    output: GTMStrategyResponse | None,
    malformed: bool,
    verified_refs: list[str],
) -> GTMStrategySection:
    availability = _resolve_phase2_availability(status, output, malformed)
    if output is None:
        limitations = (
            ["GTM Strategy output was malformed and ignored."]
            if malformed
            else ["Go-to-Market Strategy output is unavailable."]
        )
        return GTMStrategySection(
            availability=availability,
            execution_status=status,
            limitations=limitations,
        )

    verified_benchmarks: list[str] = []
    unverified_hypotheses: list[str] = []
    for item in output.pricing_hypotheses:
        label = (
            f"{item.pricing_id}: {item.revenue_model} / {item.pricing_model}"
            + (f" ({item.price_point_hypothesis})" if item.price_point_hypothesis else "")
        )
        if (
            item.pricing_evidence_classification
            in ("observed_market_pricing", "experimentally_validated_pricing")
            and item.evidence_backed_benchmark
        ):
            verified_benchmarks.append(f"{label} — benchmark: {item.evidence_backed_benchmark}")
        else:
            unverified_hypotheses.append(label)

    return GTMStrategySection(
        availability=availability,
        execution_status=status,
        analysis_status=output.status,
        summary=output.summary,
        market_entry_strategy=output.market_entry_strategy,
        positioning_messaging=output.positioning_messaging,
        acquisition_channels=list(output.acquisition_channels),
        pricing_hypotheses=list(output.pricing_hypotheses),
        verified_pricing_benchmarks=_dedupe(verified_benchmarks),
        unverified_pricing_hypotheses=_dedupe(unverified_hypotheses),
        launch_phases=list(output.launch_strategy),
        experiments=list(output.customer_validation_strategy),
        success_metrics=list(output.success_metrics),
        risks_and_dependencies=list(output.risks_and_dependencies),
        assumptions=list(output.assumptions),
        evidence_references=verified_refs,
        missing_information=list(output.missing_information),
        limitations=list(output.limitations),
        agent_confidence=output.confidence,
        raw_output=output,
    )


def _build_executive_summary(
    *,
    idea: str,
    target_geography: str | None,
    idea_section: IdeaResearchAssessment,
    market_section: MarketAssessment,
    comp_section: CompetitiveAssessment,
    swot_section: SWOTRiskAssessmentSection,
    mvp_section: MVPRecommendationSection,
    gtm_section: GTMStrategySection,
    consistency_issue_count: int,
) -> ExecutiveSummary:
    """Build an honest, non-predictive summary separating supported findings from strategy."""
    supported_findings: list[str] = []
    strategic_interpretations: list[str] = []
    uncertainties: list[str] = []

    # Startup proposal
    if idea_section.interpreted_idea is not None:
        brief = idea_section.interpreted_idea
        proposal = (
            f"{brief.solution} (targeting {brief.industry}; model: {brief.business_model})."
        )
        problem = brief.problem
    else:
        proposal = idea
        problem = (
            "Customer problem could not be independently structured because Agent 1 was "
            "unavailable."
        )

    # Market opportunity
    if market_section.market_definition is not None:
        m_def = market_section.market_definition
        geos = ", ".join(m_def.target_geography) or (target_geography or "unspecified geography")
        tam_note = (
            f"TAM estimate: {market_section.tam.value} {market_section.tam.unit} "
            f"{market_section.tam.currency or market_section.market_size_currency or ''} "
            f"({market_section.tam.method.value}, provisional)."
            if market_section.tam is not None and market_section.tam.value is not None
            else "Verified TAM/SAM/SOM sizing is unavailable."
        )
        market_opp = f"{m_def.industry} / {m_def.sub_industry} in {geos}. {tam_note}"
        supported_findings.append(
            f"Market scope researched: {m_def.industry} ({m_def.sub_industry}) in {geos}."
        )
    else:
        market_opp = (
            "Market opportunity could not be assessed because Market Analysis was unavailable."
        )
        uncertainties.append("Market sizing and demand signals are unavailable.")

    # Competitive context
    if comp_section.raw_output is not None:
        count = len(comp_section.competitors)
        if count > 0:
            names = ", ".join(c.name for c in comp_section.competitors[:4])
            comp_ctx = (
                f"{count} competitor candidate(s) identified with source-attributed identity "
                f"evidence ({names}); classifications remain analytical inferences."
            )
            supported_findings.append(
                f"Competitor Analysis identified {count} source-attributed competitor profile(s)."
            )
        else:
            comp_ctx = (
                comp_section.competitive_positioning_summary
                or "No source-attributed competitor profiles were confirmed from evidence."
            )
            uncertainties.append("Direct competitive landscape remains unconfirmed.")
    else:
        comp_ctx = (
            "Competitive landscape could not be assessed because Competitor Analysis was "
            "unavailable."
        )
        uncertainties.append("Competitor intelligence is unavailable.")

    # Strategic direction
    direction_parts: list[str] = []
    if swot_section.summary:
        direction_parts.append(f"SWOT/Risk: {swot_section.summary}")
        strategic_interpretations.append(f"SWOT & Risk interpretation: {swot_section.summary}")
    if mvp_section.summary:
        direction_parts.append(f"MVP: {mvp_section.summary}")
        strategic_interpretations.append(f"MVP recommendation: {mvp_section.summary}")
    if gtm_section.summary:
        direction_parts.append(f"GTM: {gtm_section.summary}")
        strategic_interpretations.append(f"GTM strategy: {gtm_section.summary}")

    if direction_parts:
        strategic_direction = " ".join(direction_parts)[:2000]
    elif all(
        sec.availability == "insufficient_evidence"
        for sec in (swot_section, mvp_section, gtm_section)
    ):
        strategic_direction = (
            "Strategic analysis (SWOT, MVP, GTM) did not generate recommendations because "
            "Phase 1 research evidence was insufficient."
        )
        uncertainties.append(
            "Insufficient research evidence prevented Phase 2 strategic synthesis."
        )
    else:
        strategic_direction = (
            "Strategic direction is incomplete or unavailable due to missing or failed "
            "Phase 2 outputs."
        )
        uncertainties.append("One or more Phase 2 strategic analyses are unavailable.")

    # Key uncertainties
    for lim in market_section.assumptions_and_limitations[:2]:
        uncertainties.append(lim)
    for missing in swot_section.missing_information[:2]:
        uncertainties.append(missing)
    for missing in mvp_section.missing_information[:2]:
        uncertainties.append(missing)
    for missing in gtm_section.missing_information[:2]:
        uncertainties.append(missing)
    if consistency_issue_count > 0:
        uncertainties.append(
            f"{consistency_issue_count} cross-agent consistency/dependency issue(s) require review."
        )

    return ExecutiveSummary(
        startup_proposal=proposal[:2000],
        market_opportunity=market_opp[:2000],
        main_customer_problem=problem[:2000],
        competitive_context=comp_ctx[:2000],
        strategic_direction=strategic_direction,
        key_uncertainties=_dedupe(uncertainties),
        supported_findings=_dedupe(supported_findings),
        strategic_interpretations=_dedupe(strategic_interpretations),
    )


def _compute_workflow_and_completeness(
    *,
    availabilities: tuple[SectionAvailability, ...],
    phase2_status: StrategicStatus,
) -> tuple[OverallWorkflowStatus, EvaluationCompleteness]:
    """Deterministically derive overall workflow status and completeness."""
    full_count = sum(1 for a in availabilities if a == "available")
    usable_count = sum(1 for a in availabilities if a in ("available", "partial"))
    insufficient_count = sum(1 for a in availabilities if a == "insufficient_evidence")
    failed_count = sum(1 for a in availabilities if a in ("failed", "malformed"))

    if full_count == 6:
        return "succeeded", "complete"

    if usable_count == 0:
        if insufficient_count > 0 and (
            failed_count == 0 or phase2_status == StrategicStatus.INSUFFICIENT_EVIDENCE
        ):
            return "insufficient_evidence", "insufficient"
        return "failed", "failed"

    if usable_count >= 4:
        return "partial", "partial"
    return "partial", "limited"


class FinalEvaluationComposer:
    """Deterministic composer producing `FinalEvaluationResponse` from two-phase graph state."""

    COMPOSER_VERSION = "1.0.0"

    def compose(
        self,
        graph_state: Mapping[str, Any],
        *,
        generated_at: datetime | None = None,
    ) -> FinalEvaluationResponse:
        """Compose a complete, provenance-preserving evaluation from compiled graph state.

        Never invokes any agent, LLM, or search provider. Safe against partial,
        failed, insufficient, or malformed agent outputs.
        """
        if not isinstance(graph_state, Mapping):
            raise TypeError("graph_state must be a mapping representing OrchestrationGraphState.")

        composer_errors: list[ComposerError] = []
        malformed_outputs: list[str] = []

        # 1. Extract submission/input metadata without inventing missing fields.
        raw_sub = graph_state.get("submission")
        submission = raw_sub if isinstance(raw_sub, StartupSubmission) else None
        run_id = (
            submission.run_id
            if submission is not None
            else str(graph_state.get("run_id") or "unknown-run")
        )
        idea = (
            submission.idea
            if submission is not None
            else str(graph_state.get("idea") or "Startup idea unavailable")
        )
        target_geography = (
            submission.target_geography
            if submission is not None
            else (
                str(graph_state["target_geography"])
                if graph_state.get("target_geography")
                else None
            )
        )
        target_customer = (
            submission.target_customer
            if submission is not None
            else (
                str(graph_state["target_customer"])
                if graph_state.get("target_customer")
                else None
            )
        )

        # 2. Validate AggregatedResearchBundle and all six concrete agent outputs.
        raw_bundle = graph_state.get("aggregated_research")
        bundle: AggregatedResearchBundle | None = None
        if isinstance(raw_bundle, AggregatedResearchBundle):
            bundle = raw_bundle
        elif raw_bundle is not None:
            malformed_outputs.append(
                "aggregated_research: expected AggregatedResearchBundle, "
                f"got {type(raw_bundle).__name__}."
            )
            composer_errors.append(
                ComposerError(
                    code="malformed_aggregated_research",
                    message="Ignored malformed aggregated_research object in graph state.",
                    section="evidence_and_confidence",
                )
            )

        a1_out, a1_mal = _validate_output(
            raw=graph_state.get("agent1_output"),
            expected_cls=Agent1RunResponse,
            agent_label="agent1",
            composer_errors=composer_errors,
            malformed_list=malformed_outputs,
        )
        a2_out, a2_mal = _validate_output(
            raw=graph_state.get("agent2_output"),
            expected_cls=MarketAnalysisResponse,
            agent_label="agent2",
            composer_errors=composer_errors,
            malformed_list=malformed_outputs,
        )
        a3_out, a3_mal = _validate_output(
            raw=graph_state.get("agent3_output"),
            expected_cls=CompetitorReport,
            agent_label="agent3",
            composer_errors=composer_errors,
            malformed_list=malformed_outputs,
        )
        swot_out, swot_mal = _validate_output(
            raw=graph_state.get("swot_output"),
            expected_cls=SWOTRiskAnalysisResponse,
            agent_label="swot_risk",
            composer_errors=composer_errors,
            malformed_list=malformed_outputs,
        )
        mvp_out, mvp_mal = _validate_output(
            raw=graph_state.get("mvp_output"),
            expected_cls=MVPRecommendationResponse,
            agent_label="mvp_recommendation",
            composer_errors=composer_errors,
            malformed_list=malformed_outputs,
        )
        gtm_out, gtm_mal = _validate_output(
            raw=graph_state.get("gtm_output"),
            expected_cls=GTMStrategyResponse,
            agent_label="gtm_strategy",
            composer_errors=composer_errors,
            malformed_list=malformed_outputs,
        )

        a1_status = _coerce_agent_status(graph_state.get("agent1_status"))
        a2_status = _coerce_agent_status(graph_state.get("agent2_status"))
        a3_status = _coerce_agent_status(graph_state.get("agent3_status"))
        swot_status = _coerce_agent_status(graph_state.get("swot_status"))
        mvp_status = _coerce_agent_status(graph_state.get("mvp_status"))
        gtm_status = _coerce_agent_status(graph_state.get("gtm_status"))

        # 3. Audit strategic evidence references against AggregatedResearchBundle.
        swot_refs, swot_anomalies = audit_strategic_references(
            agent_name="swot_risk", output=swot_out, bundle=bundle
        )
        mvp_refs, mvp_anomalies = audit_strategic_references(
            agent_name="mvp_recommendation", output=mvp_out, bundle=bundle
        )
        gtm_refs, gtm_anomalies = audit_strategic_references(
            agent_name="gtm_strategy", output=gtm_out, bundle=bundle
        )
        all_anomalies: list[ProvenanceReferenceAnomaly] = [
            *swot_anomalies,
            *mvp_anomalies,
            *gtm_anomalies,
        ]

        # 4. Build sections 3–8 (lossless preservation of all six agents).
        idea_section = _build_idea_research_section(
            status=a1_status, output=a1_out, malformed=a1_mal, bundle=bundle
        )
        market_section = _build_market_section(
            status=a2_status, output=a2_out, malformed=a2_mal, bundle=bundle
        )
        comp_section = _build_competitive_section(
            status=a3_status, output=a3_out, malformed=a3_mal, bundle=bundle
        )
        swot_section = _build_swot_section(
            status=swot_status, output=swot_out, malformed=swot_mal, verified_refs=swot_refs
        )
        mvp_section = _build_mvp_section(
            status=mvp_status, output=mvp_out, malformed=mvp_mal, verified_refs=mvp_refs
        )
        gtm_section = _build_gtm_section(
            status=gtm_status, output=gtm_out, malformed=gtm_mal, verified_refs=gtm_refs
        )

        # 5. Build section 9: Cross-agent consistency assessment.
        consistency = detect_cross_agent_consistency(
            market=a2_out,
            competitor=a3_out,
            swot=swot_out,
            mvp=mvp_out,
            gtm=gtm_out,
            bundle=bundle,
        )

        # 6. Compute statuses and completeness deterministically.
        raw_p1_status = graph_state.get("overall_status")
        phase1_status = (
            raw_p1_status if isinstance(raw_p1_status, OrchestrationStatus) else None
        )
        raw_p2_status = graph_state.get("strategic_status")
        phase2_status = (
            raw_p2_status
            if isinstance(raw_p2_status, StrategicStatus)
            else StrategicStatus.NOT_STARTED
        )

        availabilities = (
            idea_section.availability,
            market_section.availability,
            comp_section.availability,
            swot_section.availability,
            mvp_section.availability,
            gtm_section.availability,
        )
        overall_workflow_status, completeness = _compute_workflow_and_completeness(
            availabilities=availabilities,
            phase2_status=phase2_status,
        )
        usable_agents = sum(1 for a in availabilities if a in ("available", "partial"))
        failed_agents_count = sum(1 for a in availabilities if a in ("failed", "malformed"))
        insufficient_agents_count = sum(
            1 for a in availabilities if a == "insufficient_evidence"
        )

        # 7. Build section 10: Evidence & confidence assessment.
        evidence_confidence = build_evidence_confidence_assessment(
            bundle=bundle,
            agent1_output=a1_out,
            agent1_availability=idea_section.availability,
            agent2_output=a2_out,
            agent2_availability=market_section.availability,
            agent3_output=a3_out,
            agent3_availability=comp_section.availability,
            swot_output=swot_out,
            swot_availability=swot_section.availability,
            mvp_output=mvp_out,
            mvp_availability=mvp_section.availability,
            gtm_output=gtm_out,
            gtm_availability=gtm_section.availability,
            anomalies=all_anomalies,
            available_agent_count=usable_agents,
            failed_agent_count=failed_agents_count,
            insufficient_agent_count=insufficient_agents_count,
        )

        # 8. Build section 11: Execution & limitation report.
        node_timings = (
            dict(graph_state["node_timings_ms"])
            if isinstance(graph_state.get("node_timings_ms"), Mapping)
            else {}
        )
        node_attempts = (
            dict(graph_state["node_attempts"])
            if isinstance(graph_state.get("node_attempts"), Mapping)
            else {}
        )
        node_retries = (
            dict(graph_state["node_retries"])
            if isinstance(graph_state.get("node_retries"), Mapping)
            else {}
        )
        budget_exhausted = (
            list(graph_state["budget_exhausted_nodes"])
            if isinstance(graph_state.get("budget_exhausted_nodes"), list)
            else []
        )

        agent_specs = (
            (
                "agent1",
                NODE_AGENT1,
                "phase1_research",
                a1_status,
                idea_section.availability,
                _coerce_errors(graph_state.get("agent1_errors")),
                idea_section.coverage_and_limitations,
            ),
            (
                "agent2",
                NODE_AGENT2,
                "phase1_research",
                a2_status,
                market_section.availability,
                _coerce_errors(graph_state.get("agent2_errors")),
                market_section.assumptions_and_limitations,
            ),
            (
                "agent3",
                NODE_AGENT3,
                "phase1_research",
                a3_status,
                comp_section.availability,
                _coerce_errors(graph_state.get("agent3_errors")),
                comp_section.search_and_evidence_limitations,
            ),
            (
                "swot_risk",
                NODE_SWOT,
                "phase2_strategic",
                swot_status,
                swot_section.availability,
                _coerce_errors(graph_state.get("swot_errors")),
                swot_section.limitations,
            ),
            (
                "mvp_recommendation",
                NODE_MVP,
                "phase2_strategic",
                mvp_status,
                mvp_section.availability,
                _coerce_errors(graph_state.get("mvp_errors")),
                mvp_section.limitations,
            ),
            (
                "gtm_strategy",
                NODE_GTM,
                "phase2_strategic",
                gtm_status,
                gtm_section.availability,
                _coerce_errors(graph_state.get("gtm_errors")),
                gtm_section.limitations,
            ),
        )

        agent_records: list[AgentExecutionRecord] = []
        skipped_agents: list[str] = []
        insufficient_agents: list[str] = []
        partial_agents: list[str] = []
        failed_agents: list[str] = []
        exec_limitations: list[str] = []

        for label, node_key, phase, st, avail, errs, lims in agent_specs:
            retry_rec = node_retries.get(node_key)
            retries_val = (
                int(retry_rec.get("retries", 0))
                if isinstance(retry_rec, Mapping)
                and isinstance(retry_rec.get("retries"), int)
                else 0
            )
            attempts_val = (
                int(node_attempts[node_key])
                if isinstance(node_attempts.get(node_key), int)
                else 0
            )
            timing_val = (
                int(node_timings[node_key])
                if isinstance(node_timings.get(node_key), int)
                else None
            )
            agent_records.append(
                AgentExecutionRecord(
                    agent=label,
                    phase=phase,  # type: ignore[arg-type]
                    status=st,
                    availability=avail,
                    attempts=attempts_val,
                    retries=retries_val,
                    timing_ms=timing_val,
                    errors=errs,
                    limitations=list(lims),
                )
            )
            if st == AgentStatus.SKIPPED:
                skipped_agents.append(label)
            if avail == "insufficient_evidence":
                insufficient_agents.append(label)
            if avail == "partial":
                partial_agents.append(label)
            if avail in ("failed", "malformed"):
                failed_agents.append(label)
            if avail == "unavailable" and st != AgentStatus.SKIPPED:
                malformed_outputs.append(f"{label}: output missing from graph state.")
            for err in errs:
                exec_limitations.append(f"{label} ({err.code}): {err.message}")

        if budget_exhausted:
            exec_limitations.append(
                f"Workflow deadline/budget exhausted at node(s): {', '.join(budget_exhausted)}."
            )

        composer_status: ComposerExecutionStatus = (
            "partial" if composer_errors else "succeeded"
        )

        execution_report = ExecutionLimitationReport(
            agent_records=agent_records,
            timed_out_or_budget_exhausted_nodes=budget_exhausted,
            skipped_agents=skipped_agents,
            insufficient_evidence_agents=insufficient_agents,
            partial_agents=partial_agents,
            failed_agents=failed_agents,
            malformed_or_missing_outputs=_dedupe(malformed_outputs),
            provider_and_execution_limitations=_dedupe(exec_limitations),
            composer_errors=composer_errors,
            node_timings_ms=node_timings,
            node_attempts=node_attempts,
            node_retries=node_retries,
        )

        # 9. Build section 2: Executive summary.
        executive_summary = _build_executive_summary(
            idea=idea,
            target_geography=target_geography,
            idea_section=idea_section,
            market_section=market_section,
            comp_section=comp_section,
            swot_section=swot_section,
            mvp_section=mvp_section,
            gtm_section=gtm_section,
            consistency_issue_count=len(consistency.issues),
        )

        # 10. Build section 1: Evaluation metadata.
        metadata = EvaluationMetadata(
            evaluation_id=f"eval:{run_id}",
            run_id=run_id,
            idea=idea,
            target_geography=target_geography,
            target_customer=target_customer,
            generated_at=generated_at if generated_at is not None else datetime.now(UTC),
            overall_workflow_status=overall_workflow_status,
            phase1_status=phase1_status,
            phase2_status=phase2_status,
            completeness=completeness,
            composer_status=composer_status,
            composer_version=self.COMPOSER_VERSION,
        )

        return FinalEvaluationResponse(
            metadata=metadata,
            executive_summary=executive_summary,
            idea_research=idea_section,
            market_assessment=market_section,
            competitive_assessment=comp_section,
            swot_risk_assessment=swot_section,
            mvp_recommendation=mvp_section,
            gtm_strategy=gtm_section,
            cross_agent_consistency=consistency,
            evidence_and_confidence=evidence_confidence,
            execution_and_limitations=execution_report,
        )


__all__ = ["FinalEvaluationComposer"]
