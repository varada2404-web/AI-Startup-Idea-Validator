"""Step 5 offline tests — Final Output Architecture and Report Composition.

Covers all 12 required scenarios deterministically with zero live API calls:
1. All six agents succeed
2. One Phase 1 agent fails
3. One Phase 2 agent fails
4. Multiple agents fail
5. Insufficient evidence
6. Evidence provenance integrity (canonical IDs, mappings, unknown IDs, excerpts, epistemic types)
7. Cross-agent consistency & contradiction detection (all 6 categories + negative/undetermined)
8. Confidence preservation (heterogeneous native scales, no averaged numeric score)
9. Concrete response model preservation (including MVP `could_have` and un-recalculated TAM/SAM/SOM)
10. Repeated deterministic composition
11. Malformed or missing agent outputs + composer failure isolation
12. Full compiled `two_phase` LangGraph integration (including real DEMO strategic agents)
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from app.agents.competitor_analysis.schemas import (
    CompetitorProfile,
    CompetitorReport,
    CompetitorSearchStatus,
    EvidenceClaim,
    EvidenceSource,
    SourceExcerpt,
    SourceOccurrence,
)
from app.agents.final_evaluation import (
    ComposerError,
    FinalEvaluationComposer,
    FinalEvaluationResponse,
    detect_cross_agent_consistency,
)
from app.agents.gtm_strategy.schemas import (
    GTMAcquisitionChannel,
    GTMExecutionMetadata,
    GTMLaunchPhase,
    GTMPricingStrategyItem,
    GTMRiskOrDependency,
    GTMStrategyResponse,
    MarketEntryStrategy,
)
from app.agents.market_analysis.schemas import (
    ConfidenceLevel,
    CustomerAnalysis,
    CustomerSegment,
    EvidenceReliability,
    EvidenceType,
    ExtractedNumericFact,
    GeographicOpportunity,
    IndustryOpportunity,
    MarketAnalysisExecutionMetadata,
    MarketAnalysisResponse,
    MarketAnalysisStatus,
    MarketEvidenceItem,
    MarketGrowth,
    MarketOverview,
    MarketSizeBreakdown,
    MarketSizeEstimate,
    MarketSizingMethod,
    NumericMetricType,
)
from app.agents.mvp_recommendation.schemas import (
    EarlyAdopterProfile,
    MVPDependencyItem,
    MVPExecutionMetadata,
    MVPFeatureSpec,
    MVPRecommendationResponse,
    MVPScopePlan,
    ProblemSolutionDefinition,
)
from app.agents.orchestrator.schemas import (
    AgentError,
    AgentName,
    AgentStatus,
    OrchestrationStatus,
    StartupSubmission,
)
from app.agents.swot_risk._phase2_schemas import (
    RejectedFindingRecord,
    SWOTExecutionMetadata,
    SWOTFinding,
    SWOTRiskAnalysisResponse,
    SWOTRiskAssessment,
)
from app.graph.aggregator import aggregate_research_outputs
from app.graph.builder import build_two_phase_graph
from app.graph.context import prepare_shared_input_context
from app.graph.phase2_contracts import StrategicEvidenceRef
from app.graph.routing import (
    NODE_AGENT1,
    NODE_AGENT2,
    NODE_AGENT3,
    NODE_FINAL_EVALUATION,
    NODE_GTM,
    NODE_MVP,
    NODE_SWOT,
)
from app.graph.state import OrchestrationGraphState, StrategicStatus, create_initial_state
from app.schemas.agent1 import (
    Agent1ExecutionMetadata,
    Agent1OverallStatus,
    Agent1RunResponse,
)
from app.schemas.evidence import EvidencePackage
from app.schemas.idea import IdeaBrief

# ---------------------------------------------------------------------------
# Deterministic Offline Fixtures
# ---------------------------------------------------------------------------

_FIXED_TS = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)


def _submission(
    run_id: str = "run-step5-001",
    *,
    target_geography: str = "India",
    target_customer: str | None = "Independent retail shop owners",
) -> StartupSubmission:
    return StartupSubmission(
        run_id=run_id,
        idea="AI-assisted inventory forecasting app for independent retail shops in India.",
        target_geography=target_geography,
        target_customer=target_customer,
    )


def _agent1_output(
    overall_status: Agent1OverallStatus = Agent1OverallStatus.SUCCESS,
) -> Agent1RunResponse:
    return Agent1RunResponse.model_construct(
        idea_brief=IdeaBrief(
            problem="Stockouts reduce independent shop revenue.",
            solution="Mobile AI demand forecasting and reorder alerts.",
            target_customers=["Independent retail shop owners"],
            industry="Retail technology",
            business_model="B2B SaaS",
            target_geography="India",
            missing_information=["Store-level churn benchmarks"],
            assumptions=["Shopkeepers use Android smartphones."],
        ),
        evidence_package=EvidencePackage.model_construct(
            total_sources_received=0,
            unique_sources=0,
            duplicate_sources=0,
            total_categories=0,
            categories=[],
        ),
        execution_metadata=Agent1ExecutionMetadata(
            idea_analysis_provider="demo",
            idea_analysis_model="demo-model",
            idea_analysis_fallback_used=False,
            query_planning_provider="demo",
            query_planning_model="demo-model",
            query_planning_fallback_used=False,
            total_queries=2,
            successful_queries=2,
            failed_queries=0,
            total_sources_retrieved=2,
            unique_sources_count=2,
            packaged_unique_sources=2,
            duplicate_sources_merged=0,
            average_metadata_completeness=0.85,
            overall_status=overall_status,
        ),
    )


def _agent2_output(
    *,
    status_val: MarketAnalysisStatus = MarketAnalysisStatus.COMPLETED,
    target_geos: list[str] | None = None,
    with_spending_fact: bool = False,
    confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM,
) -> MarketAnalysisResponse:
    geos = target_geos or ["India"]
    numeric_facts = (
        [
            ExtractedNumericFact(
                metric_type=NumericMetricType.SPENDING_OR_ARPU,
                value=120.0,
                unit="USD",
                currency="USD",
                geography=geos[0],
                raw_excerpt="Average retail billing software spend is $120/year.",
            )
        ]
        if with_spending_fact
        else []
    )
    ev_item = MarketEvidenceItem(
        source_id="SRC001",
        title="India Retail Tech Study",
        url="https://example.com/india-retail-market",
        claim="Independent retail stores in India are digitizing billing and inventory.",
        numeric_facts=numeric_facts,
        geography=geos[0],
        evidence_type=EvidenceType.INDUSTRY_ESTIMATE,
        reliability=EvidenceReliability.INDUSTRY_REPORT,
        reliability_note="Secondary industry report retrieved via web search.",
    )
    return MarketAnalysisResponse(
        status=status_val,
        idea_id="run-step5-001",
        market_overview=MarketOverview(
            industry="Retail technology",
            sub_industry="Inventory software",
            business_model="B2B SaaS",
            target_geography=geos,
            target_customer_segments=["Independent retail shop owners"],
        ),
        market_size=MarketSizeBreakdown(
            currency="USD",
            tam=MarketSizeEstimate(
                value=5.0,
                unit="billion",
                currency="USD",
                method=MarketSizingMethod.TOP_DOWN,
                year=2025,
                geography=geos[0],
                assumptions=["Derived from industry estimate."],
                calculation="5.0 billion USD top-down",
                source_ids=["SRC001"],
            ),
            sam=MarketSizeEstimate(
                value=1.2,
                unit="billion",
                currency="USD",
                method=MarketSizingMethod.TOP_DOWN,
                year=2025,
                geography=geos[0],
                assumptions=["Serviceable urban segment assumption."],
                calculation="1.2 billion USD",
                source_ids=["SRC001"],
            ),
            som=MarketSizeEstimate(
                value=None,
                method=MarketSizingMethod.UNAVAILABLE,
                geography=geos[0],
                unavailable_reason="No validated market capture assumption available.",
            ),
        ),
        market_growth=MarketGrowth(cagr=14.5, forecast_period="2025-2030", source_ids=["SRC001"]),
        customer_analysis=CustomerAnalysis(
            primary_segments=[
                CustomerSegment(
                    name="Independent retail shop owners",
                    description="Small neighborhood grocery and general retail stores.",
                    geography=geos[0],
                    source_ids=["SRC001"],
                )
            ]
        ),
        industry_opportunities=[
            IndustryOpportunity(
                title="Mobile inventory forecasting for independent retail shops",
                description="Automating reorder points for neighborhood retail stores.",
                source_ids=["SRC001"],
            )
        ],
        geographic_opportunities=[
            GeographicOpportunity(
                geography=geos[0],
                rationale="Rapid smartphone and UPI adoption among small retailers.",
                source_ids=["SRC001"],
            )
        ],
        evidence=[ev_item],
        limitations=["Secondary sources require primary customer validation."],
        overall_confidence=confidence,
        execution_metadata=MarketAnalysisExecutionMetadata(
            queries_planned=3,
            queries_executed=3,
            successful_queries=3,
            failed_queries=0,
            raw_results_count=3,
            deduplicated_results_count=1,
            evidence_items_count=1,
        ),
    )


def _agent3_output(
    *,
    with_competitor: bool = True,
    competitor_type: str = "direct",
    with_source: bool = True,
    evidence_status: str = "partial",
) -> CompetitorReport:
    exact_excerpt = (
        "KiranaPro provides mobile billing and inventory forecasting for independent retail shops."
    )
    src = EvidenceSource(
        source_id="src_1",
        url="https://example.com/kiranapro-review",
        title="KiranaPro Retail Software Review",
        query="retail inventory software india",
        category="direct_competitors",
        text=exact_excerpt,
        occurrences=[
            SourceOccurrence(
                query="retail inventory software india",
                category="direct_competitors",
            )
        ],
    )
    sources = [src] if with_source else []
    competitors: list[CompetitorProfile] = []
    if with_source and with_competitor:
        excerpt_obj = SourceExcerpt(
            source_id="src_1",
            excerpt=exact_excerpt,
            source_url=src.url,
            source_title=src.title,
        )
        claims = [
            EvidenceClaim(
                field="competitor_identity",
                text=exact_excerpt,
                claim_type="source_attributed",
                source_ids=["src_1"],
                source_excerpts=[excerpt_obj],
            ),
            EvidenceClaim(
                field="offering",
                text=exact_excerpt,
                claim_type="source_attributed",
                source_ids=["src_1"],
                source_excerpts=[excerpt_obj],
            ),
        ]
        competitors.append(
            CompetitorProfile(
                name="KiranaPro",
                url=src.url,
                competitor_type=competitor_type,  # type: ignore[arg-type]
                classification_basis=(
                    "Analytical inference: KiranaPro targets overlapping retail inventory tools."
                ),
                domain="example.com",
                source_urls=[src.url],
                offerings=[f'Source excerpt [src_1]: "{exact_excerpt}"'],
                source_ids=["src_1"],
                claims=claims,
                evidence_quality="single_source",
                unavailable_fields=["pricing", "market_share"],
            )
        )
    return CompetitorReport(
        idea="AI-assisted inventory forecasting app for independent retail shops in India.",
        competitors=competitors,
        gap_analysis=["Automated low-data demand forecasting remains underserved."],
        summary="KiranaPro serves overlapping retail billing workflows.",
        search_queries_used=["retail inventory software india"],
        sources=sources,
        evidence_status=evidence_status,  # type: ignore[arg-type]
        search_status=CompetitorSearchStatus.SUCCEEDED,
        unavailable_information=["Competitor unit economics unavailable."],
    )


def _swot_output(
    csrc_ids: list[str],
    *,
    exec_status: str = "succeeded",
    include_tech_risk: bool = False,
    include_reg_risk: bool = False,
    include_unknown_ref: bool = False,
    include_rejected: bool = False,
) -> SWOTRiskAnalysisResponse:
    extra_refs = ["csrc_nonexistent_999"] if include_unknown_ref else []
    refs = StrategicEvidenceRef(canonical_source_ids=list(csrc_ids) + extra_refs)
    tech_risks = (
        [
            SWOTRiskAssessment(
                risk_id="risk_tech_ocr",
                category="technical",
                title="Offline OCR invoice scanning accuracy risk",
                description="Low-light receipt OCR accuracy degrades without offline ML tuning.",
                severity="high",
                likelihood="medium",
                impact="high",
                epistemic_type="analytical_inference",
                evidence_refs=refs,
                reasoning_basis="Inferred from retail shop operating conditions.",
                confidence="low",
            )
        ]
        if include_tech_risk
        else []
    )
    reg_risks = (
        [
            SWOTRiskAssessment(
                risk_id="risk_reg_gst",
                category="regulatory",
                title="GST and payment licensing compliance uncertainty",
                description="Expanding into embedded UPI payments requires RBI licensing approval.",
                severity="high",
                likelihood="medium",
                impact="high",
                epistemic_type="analytical_inference",
                evidence_refs=refs,
                reasoning_basis="Inferred from Indian payment compliance scope.",
                confidence="low",
            )
        ]
        if include_reg_risk
        else []
    )
    rejected = (
        [
            RejectedFindingRecord(
                item_id="swot_rej_1",
                section="strengths",
                title_or_statement="Guaranteed 10x market dominance",
                epistemic_type="evidence_backed",
                reason_codes=("missing_evidence_ref",),
                messages=("Rejected unsupported claim.",),
            )
        ]
        if include_rejected
        else []
    )
    status_val = (
        "completed"
        if exec_status == "succeeded"
        else ("insufficient_evidence" if exec_status == "insufficient_evidence" else "unavailable")
    )
    return SWOTRiskAnalysisResponse(
        execution_status=exec_status,  # type: ignore[arg-type]
        status=status_val,  # type: ignore[arg-type]
        summary="Grounded SWOT & Risk summary." if exec_status == "succeeded" else None,
        confidence="medium" if exec_status == "succeeded" else "insufficient",
        strengths=(
            [
                SWOTFinding(
                    finding_id="swot_s1",
                    title="Focused retail workflow wedge",
                    statement="Targets high-frequency stockout pain in independent retail.",
                    epistemic_type="analytical_inference",
                    evidence_refs=refs,
                    reasoning_basis="Inferred from Phase 1 market and competitor signals.",
                    confidence="medium",
                )
            ]
            if exec_status == "succeeded"
            else []
        ),
        technical_risks=tech_risks,
        regulatory_risks=reg_risks,
        missing_information=["Primary churn rate data missing."],
        limitations=["Based on secondary research only."],
        execution_metadata=SWOTExecutionMetadata(
            mode="demo",
            grounding_passed=True,
            rejected_findings_count=len(rejected),
            rejected_findings=rejected,
        ),
    )


def _mvp_output(
    csrc_ids: list[str],
    *,
    exec_status: str = "succeeded",
    early_adopter_segment: str = "Independent retail shop owners",
    include_ocr_feature: bool = False,
) -> MVPRecommendationResponse:
    refs = StrategicEvidenceRef(canonical_source_ids=list(csrc_ids))
    features = []
    if exec_status in ("succeeded", "partial"):
        features.append(
            MVPFeatureSpec(
                feature_id="feat_reorder",
                name="Daily low-stock reorder alerts",
                description="Simple reorder alerts based on daily sales tally.",
                user_problem_addressed="Frequent stockouts",
                priority="must_have",
                rationale="Core value proposition test.",
                epistemic_type="strategic_recommendation",
                evidence_refs=refs,
                reasoning_basis="Directly addresses stockout pain.",
                confidence="low",
            )
        )
        features.append(
            MVPFeatureSpec(
                feature_id="feat_csv_export",
                name="CSV sales ledger export",
                description="Optional offline export for shopkeepers.",
                user_problem_addressed="Manual bookkeeping",
                priority="could_have",
                rationale="Secondary workflow convenience.",
                epistemic_type="assumption_or_hypothesis",
                supporting_assumptions=["Some shopkeepers share spreadsheets with accountants."],
                confidence="low",
            )
        )
        features.append(
            MVPFeatureSpec(
                feature_id="feat_supplier_mkt",
                name="Automated supplier marketplace",
                description="Deferred two-sided wholesale procurement module.",
                user_problem_addressed="Bulk reordering",
                priority="deferred",
                rationale="Out of scope for initial validation.",
                epistemic_type="strategic_recommendation",
                reasoning_basis="Too complex for first release.",
                supporting_assumptions=["Marketplace liquidity requires established store base."],
                uncertainty_note="No primary supplier demand evidence yet.",
                confidence="low",
            )
        )
        if include_ocr_feature:
            features.append(
                MVPFeatureSpec(
                    feature_id="feat_ocr_scan",
                    name="Offline OCR invoice scanner",
                    description="Uses camera OCR model to parse paper distributor bills offline.",
                    user_problem_addressed="Manual stock entry",
                    priority="must_have",
                    rationale="Reduces SKU onboarding friction.",
                    technical_or_operational_dependencies=["Offline OCR ML model accuracy"],
                    epistemic_type="strategic_recommendation",
                    evidence_refs=refs,
                    reasoning_basis="Targets fast bill digitization.",
                    confidence="low",
                )
            )
    status_val = (
        "completed"
        if exec_status == "succeeded"
        else ("insufficient_evidence" if exec_status == "insufficient_evidence" else "unavailable")
    )
    return MVPRecommendationResponse(
        execution_status=exec_status,  # type: ignore[arg-type]
        status=status_val,  # type: ignore[arg-type]
        summary="Lean mobile reorder MVP." if exec_status == "succeeded" else None,
        confidence="low" if exec_status == "succeeded" else "insufficient",
        problem_solution=(
            ProblemSolutionDefinition(
                problem_statement="Stockouts erode daily shop margins.",
                target_user_segment=early_adopter_segment,
                proposed_solution="Lightweight reorder alert app.",
                solution_rationale="Fastest testable wedge.",
                epistemic_type="strategic_recommendation",
                evidence_refs=refs,
                reasoning_basis="Grounded in retail research.",
                confidence="low",
            )
            if exec_status == "succeeded"
            else None
        ),
        early_adopter_profile=(
            EarlyAdopterProfile(
                segment_name=early_adopter_segment,
                unmet_need="Simple inventory forecasting without ERP overhead.",
                why_target_first="High stockout frequency and mobile familiarity.",
                epistemic_type="strategic_recommendation",
                evidence_refs=refs,
                reasoning_basis="Aligned with target customer input.",
                confidence="low",
            )
            if exec_status == "succeeded"
            else None
        ),
        mvp_scope=(
            MVPScopePlan(
                mvp_objective="Validate weekly reorder-alert retention.",
                in_scope=["Daily reorder alerts"],
                out_of_scope=["Wholesale marketplace"],
                epistemic_type="strategic_recommendation",
                reasoning_basis="Keeps initial build lean.",
                supporting_assumptions=["Single-store workflow is testable within 4 weeks."],
                uncertainty_note="Scope boundaries require early-adopter validation.",
                confidence="low",
            )
            if exec_status == "succeeded"
            else None
        ),
        core_features=features,
        dependencies=(
            [
                MVPDependencyItem(
                    dependency_id="dep_ocr_1",
                    category="technical_infrastructure",
                    title="Offline OCR model accuracy",
                    statement="Requires accurate offline OCR parsing on budget phones.",
                    epistemic_type="assumption_or_hypothesis",
                    supporting_assumptions=["Camera quality varies across devices."],
                    confidence="low",
                )
            ]
            if include_ocr_feature
            else []
        ),
        execution_metadata=MVPExecutionMetadata(mode="demo", grounding_passed=True),
        missing_information=(
            ["No usable Phase 1 research evidence available."]
            if exec_status == "insufficient_evidence"
            else []
        ),
    )


def _gtm_output(
    csrc_ids: list[str],
    *,
    exec_status: str = "succeeded",
    launch_geography: str | None = "India",
    initial_segment: str | None = "Independent retail shop owners",
    regulatory_launch: bool = False,
    benchmarked_pricing: bool = False,
) -> GTMStrategyResponse:
    refs = StrategicEvidenceRef(canonical_source_ids=list(csrc_ids))
    status_val = (
        "completed"
        if exec_status == "succeeded"
        else ("insufficient_evidence" if exec_status == "insufficient_evidence" else "unavailable")
    )
    pricing_items = []
    if exec_status == "succeeded":
        if benchmarked_pricing:
            pricing_items.append(
                GTMPricingStrategyItem(
                    pricing_id="prc_bench_1",
                    revenue_model="B2B SaaS subscription",
                    pricing_model="Annual tier",
                    price_point_hypothesis="$120/year",
                    rationale="Anchored to observed market software spend benchmark.",
                    pricing_evidence_classification="observed_market_pricing",
                    evidence_backed_benchmark="Observed $120/year retail billing spend.",
                    epistemic_type="evidence_backed",
                    evidence_refs=refs,
                    confidence="medium",
                )
            )
        else:
            pricing_items.append(
                GTMPricingStrategyItem(
                    pricing_id="prc_hyp_1",
                    revenue_model="B2B SaaS subscription",
                    pricing_model="Monthly freemium",
                    price_point_hypothesis="INR 499/month (unvalidated hypothesis)",
                    rationale=(
                        "Initial founder pricing hypothesis requiring willingness-to-pay test."
                    ),
                    pricing_evidence_classification="proposed_pricing_hypothesis",
                    epistemic_type="assumption_or_hypothesis",
                    supporting_assumptions=["Small retailers can budget INR 499/month."],
                    confidence="low",
                )
            )

    launch_phases = (
        [
            GTMLaunchPhase(
                phase_id="phase_reg_expand",
                stage="expansion",
                phase="Regulated payment expansion",
                objective="Expand into embedded UPI payment collection pending RBI approval.",
                actions=["Complete RBI licensing and KYC compliance approval."],
                dependencies=["Regulatory approval and licensing"],
                epistemic_type="strategic_recommendation",
                reasoning_basis="Required before payment monetization.",
                supporting_assumptions=["RBI payment approval is needed for embedded UPI."],
                uncertainty_note="Regulatory approval timeline is uncertain.",
                confidence="low",
            )
        ]
        if regulatory_launch
        else []
    )
    gtm_risks = (
        [
            GTMRiskOrDependency(
                item_id="gtm_reg_1",
                category="regulatory_geographic",
                title="Payment compliance approval dependency",
                statement="Payment expansion requires statutory compliance approval.",
                epistemic_type="assumption_or_hypothesis",
                supporting_assumptions=["Approval timelines may take 6+ months."],
                confidence="low",
            )
        ]
        if regulatory_launch
        else []
    )

    return GTMStrategyResponse(
        execution_status=exec_status,  # type: ignore[arg-type]
        status=status_val,  # type: ignore[arg-type]
        summary="Direct local retail pilot GTM." if exec_status == "succeeded" else None,
        confidence="low" if exec_status == "succeeded" else "insufficient",
        market_entry_strategy=(
            MarketEntryStrategy(
                recommended_initial_market="Urban independent retail stores",
                launch_geography=launch_geography,
                initial_customer_segment=initial_segment,
                market_entry_approach=(
                    "Direct neighborhood pilot with regulated payment expansion"
                    if regulatory_launch
                    else "Direct neighborhood retail pilot"
                ),
                entry_rationale="Fastest feedback loop with target shopkeepers.",
                epistemic_type="strategic_recommendation",
                evidence_refs=refs,
                reasoning_basis="Grounded in Phase 1 research.",
                confidence="low",
            )
            if exec_status == "succeeded"
            else None
        ),
        acquisition_channels=(
            [
                GTMAcquisitionChannel(
                    channel_id="chn_field",
                    channel="Local distributor referrals",
                    rationale="High trust channel for neighborhood shops.",
                    target_customer_reach="Independent retail shop owners",
                    epistemic_type="strategic_recommendation",
                    reasoning_basis="Matches local merchant buying behavior.",
                    supporting_assumptions=["Distributors are willing to refer software tools."],
                    uncertainty_note="Channel conversion rate is unvalidated.",
                    confidence="low",
                )
            ]
            if exec_status == "succeeded"
            else []
        ),
        pricing_hypotheses=pricing_items,
        launch_strategy=launch_phases,
        risks_and_dependencies=gtm_risks,
        missing_information=(
            ["No usable Phase 1 research evidence available."]
            if exec_status == "insufficient_evidence"
            else []
        ),
        execution_metadata=GTMExecutionMetadata(mode="demo", grounding_passed=True),
    )


def _build_complete_state(
    *,
    a1: Any = "default",
    a2: Any = "default",
    a3: Any = "default",
    swot: Any = "default",
    mvp: Any = "default",
    gtm: Any = "default",
    a1_status: AgentStatus = AgentStatus.SUCCEEDED,
    a2_status: AgentStatus = AgentStatus.SUCCEEDED,
    a3_status: AgentStatus = AgentStatus.SUCCEEDED,
    swot_status: AgentStatus = AgentStatus.SUCCEEDED,
    mvp_status: AgentStatus = AgentStatus.SUCCEEDED,
    gtm_status: AgentStatus = AgentStatus.SUCCEEDED,
    overall_status: OrchestrationStatus = OrchestrationStatus.SUCCEEDED,
    strategic_status: StrategicStatus = StrategicStatus.SUCCEEDED,
    target_customer: str | None = "Independent retail shop owners",
) -> OrchestrationGraphState:
    sub = _submission(target_customer=target_customer)
    state = create_initial_state(sub, now=100.0)
    state["shared_context"] = prepare_shared_input_context(sub)

    a1_val = _agent1_output() if a1 == "default" else a1
    a2_val = _agent2_output() if a2 == "default" else a2
    a3_val = _agent3_output() if a3 == "default" else a3

    state["agent1_status"] = a1_status
    state["agent1_output"] = a1_val
    state["agent2_status"] = a2_status
    state["agent2_output"] = a2_val
    state["agent3_status"] = a3_status
    state["agent3_output"] = a3_val

    bundle = aggregate_research_outputs(
        shared_context=state["shared_context"],
        agent1_status=a1_status,
        agent1_output=a1_val if isinstance(a1_val, Agent1RunResponse) else None,
        agent2_status=a2_status,
        agent2_output=a2_val if isinstance(a2_val, MarketAnalysisResponse) else None,
        agent3_status=a3_status,
        agent3_output=a3_val if isinstance(a3_val, CompetitorReport) else None,
    )
    state["aggregated_research"] = bundle
    csrc_ids = [s.canonical_source_id for s in bundle.canonical_sources]

    state["swot_status"] = swot_status
    state["swot_output"] = _swot_output(csrc_ids) if swot == "default" else swot
    state["mvp_status"] = mvp_status
    state["mvp_output"] = _mvp_output(csrc_ids) if mvp == "default" else mvp
    state["gtm_status"] = gtm_status
    state["gtm_output"] = _gtm_output(csrc_ids) if gtm == "default" else gtm

    state["overall_status"] = overall_status
    state["strategic_status"] = strategic_status
    state["node_attempts"] = {
        NODE_AGENT1: 1,
        NODE_AGENT2: 1,
        NODE_AGENT3: 1,
        NODE_SWOT: 1,
        NODE_MVP: 1,
        NODE_GTM: 1,
    }
    state["node_timings_ms"] = {
        NODE_AGENT1: 12,
        NODE_AGENT2: 18,
        NODE_AGENT3: 24,
        NODE_SWOT: 15,
        NODE_MVP: 14,
        NODE_GTM: 16,
    }
    return state


# ---------------------------------------------------------------------------
# Scenarios 1–6 & 8–11: FinalEvaluationComposer Core Validation
# ---------------------------------------------------------------------------


class TestFinalEvaluationComposerScenarios:
    def test_scenario_1_all_six_agents_succeed(self):
        state = _build_complete_state(
            a3=_agent3_output(with_competitor=True, evidence_status="partial"),
            target_customer=None,  # Verify missing optional customer is NEVER invented
        )
        # Use full non-partial statuses across all 6 for `complete` check
        a3_full = _agent3_output(with_competitor=False, evidence_status="source_attributed")
        state = _build_complete_state(a3=a3_full, target_customer=None)

        result = FinalEvaluationComposer().compose(state, generated_at=_FIXED_TS)

        assert isinstance(result, FinalEvaluationResponse)
        assert result.metadata.evaluation_id == "eval:run-step5-001"
        assert result.metadata.target_customer is None
        assert result.metadata.overall_workflow_status == "succeeded"
        assert result.metadata.completeness == "complete"
        assert result.metadata.phase1_status == OrchestrationStatus.SUCCEEDED
        assert result.metadata.phase2_status == StrategicStatus.SUCCEEDED
        assert result.metadata.composer_status == "succeeded"

        # All 6 sections populated
        assert result.idea_research.availability == "available"
        assert result.market_assessment.availability == "available"
        assert result.competitive_assessment.availability == "available"
        assert result.swot_risk_assessment.availability == "available"
        assert result.mvp_recommendation.availability == "available"
        assert result.gtm_strategy.availability == "available"
        assert len(result.execution_and_limitations.agent_records) == 6
        assert "does not predict startup success" in result.executive_summary.epistemic_note

    def test_scenario_2_one_phase1_agent_fails_others_and_strategic_survive(self):
        state = _build_complete_state(
            a1=None,
            a1_status=AgentStatus.FAILED,
            overall_status=OrchestrationStatus.PARTIAL,
        )
        state["agent1_errors"] = [
            AgentError(agent=AgentName.AGENT1, code="timeout", message="Agent 1 timed out.")
        ]

        result = FinalEvaluationComposer().compose(state, generated_at=_FIXED_TS)

        assert result.metadata.overall_workflow_status == "partial"
        assert result.metadata.completeness == "partial"
        assert result.idea_research.availability == "failed"
        assert result.market_assessment.availability == "available"
        assert result.competitive_assessment.raw_output is not None
        assert result.swot_risk_assessment.availability == "available"
        assert result.mvp_recommendation.availability == "available"
        assert result.gtm_strategy.availability == "available"
        assert "agent1" in result.execution_and_limitations.failed_agents

    def test_scenario_3_one_phase2_agent_fails_siblings_remain(self):
        state = _build_complete_state(
            swot=None,
            swot_status=AgentStatus.FAILED,
            strategic_status=StrategicStatus.PARTIAL,
        )
        state["swot_errors"] = [
            AgentError(
                agent=AgentName.SWOT_RISK,
                code="llm_provider_failed",
                message="SWOT & Risk Analysis could not reach the AI provider.",
            )
        ]

        result = FinalEvaluationComposer().compose(state, generated_at=_FIXED_TS)

        assert result.metadata.overall_workflow_status == "partial"
        assert result.swot_risk_assessment.availability == "failed"
        assert result.mvp_recommendation.availability == "available"
        assert result.gtm_strategy.availability == "available"
        assert result.market_assessment.raw_output is not None
        assert "swot_risk" in result.execution_and_limitations.failed_agents

    def test_scenario_4_multiple_agents_fail_reports_limited_and_failed(self):
        # 4a: 4 fail, 2 succeed -> limited
        state_limited = _build_complete_state(
            a1=None,
            a1_status=AgentStatus.FAILED,
            a3=None,
            a3_status=AgentStatus.FAILED,
            swot=None,
            swot_status=AgentStatus.FAILED,
            gtm=None,
            gtm_status=AgentStatus.FAILED,
            overall_status=OrchestrationStatus.PARTIAL,
            strategic_status=StrategicStatus.PARTIAL,
        )
        res_limited = FinalEvaluationComposer().compose(state_limited, generated_at=_FIXED_TS)
        assert res_limited.metadata.overall_workflow_status == "partial"
        assert res_limited.metadata.completeness == "limited"
        assert len(res_limited.execution_and_limitations.failed_agents) == 4
        assert res_limited.market_assessment.availability == "available"
        assert res_limited.mvp_recommendation.availability == "available"

        # 4b: All 6 fail -> failed
        state_all_fail = _build_complete_state(
            a1=None,
            a1_status=AgentStatus.FAILED,
            a2=None,
            a2_status=AgentStatus.FAILED,
            a3=None,
            a3_status=AgentStatus.FAILED,
            swot=None,
            swot_status=AgentStatus.FAILED,
            mvp=None,
            mvp_status=AgentStatus.FAILED,
            gtm=None,
            gtm_status=AgentStatus.FAILED,
            overall_status=OrchestrationStatus.FAILED,
            strategic_status=StrategicStatus.FAILED,
        )
        res_fail = FinalEvaluationComposer().compose(state_all_fail, generated_at=_FIXED_TS)
        assert res_fail.metadata.overall_workflow_status == "failed"
        assert res_fail.metadata.completeness == "failed"
        assert res_fail.evidence_and_confidence.qualitative_confidence.level == "unavailable"

    def test_scenario_5_insufficient_evidence_explicitly_represented(self):
        state = _build_complete_state(
            a1=_agent1_output(Agent1OverallStatus.NO_SOURCES),
            a2=None,
            a2_status=AgentStatus.FAILED,
            a3=_agent3_output(with_source=False, evidence_status="insufficient"),
            swot=_swot_output([], exec_status="insufficient_evidence"),
            swot_status=AgentStatus.SKIPPED,
            mvp=_mvp_output([], exec_status="insufficient_evidence"),
            mvp_status=AgentStatus.SKIPPED,
            gtm=_gtm_output([], exec_status="insufficient_evidence"),
            gtm_status=AgentStatus.SKIPPED,
            overall_status=OrchestrationStatus.PARTIAL,
            strategic_status=StrategicStatus.INSUFFICIENT_EVIDENCE,
        )

        result = FinalEvaluationComposer().compose(state, generated_at=_FIXED_TS)

        assert result.metadata.overall_workflow_status == "insufficient_evidence"
        assert result.metadata.completeness == "insufficient"
        assert result.swot_risk_assessment.availability == "insufficient_evidence"
        assert result.mvp_recommendation.availability == "insufficient_evidence"
        assert result.gtm_strategy.availability == "insufficient_evidence"
        assert result.swot_risk_assessment.strengths == []
        assert result.mvp_recommendation.prioritized_features == []
        assert result.gtm_strategy.pricing_hypotheses == []
        assert result.evidence_and_confidence.qualitative_confidence.level == "insufficient"
        assert set(result.execution_and_limitations.skipped_agents) == {
            "swot_risk",
            "mvp_recommendation",
            "gtm_strategy",
        }

    def test_scenario_6_evidence_provenance_and_unknown_id_rejection(self):
        base = _build_complete_state()
        bundle = base["aggregated_research"]
        csrc_ids = [s.canonical_source_id for s in bundle.canonical_sources]
        base["swot_output"] = _swot_output(
            csrc_ids, include_unknown_ref=True, include_rejected=True
        )

        result = FinalEvaluationComposer().compose(base, generated_at=_FIXED_TS)
        ev = result.evidence_and_confidence

        # Canonical source IDs & origin mappings preserved verbatim
        assert [s.canonical_source_id for s in ev.canonical_sources] == csrc_ids
        assert ev.original_source_id_mappings == bundle.canonical_source_id_by_origin

        # Excerpts never rewritten
        assert [s.snippets for s in ev.canonical_sources] == [
            s.snippets for s in bundle.canonical_sources
        ]

        # Unknown ID rejected from SWOT verified evidence_references AND surfaced in anomalies
        assert "csrc_nonexistent_999" not in result.swot_risk_assessment.evidence_references
        assert any(
            a.reference_id == "csrc_nonexistent_999" and a.agent == "swot_risk"
            for a in ev.unknown_or_invalid_references
        )

        # Rejected strategic findings preserved transparently
        assert len(ev.rejected_strategic_findings) == 1
        assert ev.rejected_strategic_findings[0].item_id == "swot_rej_1"

        # Epistemic types preserved without upgrading inference -> source_attributed
        for composed_claim, orig_claim in zip(ev.canonical_claims, bundle.claims, strict=True):
            assert composed_claim.epistemic_type == orig_claim.epistemic_type

    def test_scenario_8_confidence_preservation_and_no_averaged_score(self):
        state = _build_complete_state(a2=_agent2_output(confidence=ConfidenceLevel.HIGH))
        result = FinalEvaluationComposer().compose(state, generated_at=_FIXED_TS)

        conf_by_agent = {
            e.agent: e for e in result.evidence_and_confidence.per_agent_confidence
        }
        assert conf_by_agent["agent1"].native_metric_name == "average_metadata_completeness"
        assert conf_by_agent["agent1"].native_value == "0.85"
        assert conf_by_agent["agent2"].native_metric_name == "overall_confidence"
        assert conf_by_agent["agent2"].native_value == "high"
        assert conf_by_agent["agent3"].native_metric_name == "evidence_status"
        assert conf_by_agent["agent3"].native_value == "partial"
        assert conf_by_agent["swot_risk"].native_value == "medium"
        assert conf_by_agent["mvp_recommendation"].native_value == "low"
        assert conf_by_agent["gtm_strategy"].native_value == "low"

        # Qualitative confidence contains NO numeric aggregate score field
        qual_dump = result.evidence_and_confidence.qualitative_confidence.model_dump()
        assert "numeric_score" not in qual_dump
        assert "average_confidence" not in qual_dump
        assert "without numerical averaging" in qual_dump["aggregation_note"]

    def test_scenario_9_concrete_response_preservation_mvp_could_have_and_market_sizing(self):
        state = _build_complete_state()
        orig_tam = state["agent2_output"].market_size.tam.value
        orig_sam = state["agent2_output"].market_size.sam.value

        result = FinalEvaluationComposer().compose(state, generated_at=_FIXED_TS)

        # Concrete raw outputs preserved by exact class
        assert isinstance(result.idea_research.raw_output, Agent1RunResponse)
        assert isinstance(result.market_assessment.raw_output, MarketAnalysisResponse)
        assert isinstance(result.competitive_assessment.raw_output, CompetitorReport)
        assert isinstance(result.swot_risk_assessment.raw_output, SWOTRiskAnalysisResponse)
        assert isinstance(result.mvp_recommendation.raw_output, MVPRecommendationResponse)
        assert isinstance(result.gtm_strategy.raw_output, GTMStrategyResponse)

        # MVP `could_have` priority and ordering preserved untouched
        priorities = [f.priority for f in result.mvp_recommendation.prioritized_features]
        assert priorities == ["must_have", "could_have", "deferred"]
        assert [f.feature_id for f in result.mvp_recommendation.deferred_features] == [
            "feat_supplier_mkt"
        ]

        # TAM/SAM/SOM never recalculated
        assert result.market_assessment.tam.value == orig_tam
        assert result.market_assessment.sam.value == orig_sam
        assert result.market_assessment.som.value is None

    def test_scenario_10_repeated_composition_is_deterministic(self):
        state = _build_complete_state()
        composer = FinalEvaluationComposer()

        first = composer.compose(state, generated_at=_FIXED_TS)
        second = composer.compose(state, generated_at=_FIXED_TS)

        assert first.model_dump(mode="json") == second.model_dump(mode="json")

    def test_scenario_11_malformed_and_missing_agent_outputs_handled_safely(self):
        state = _build_complete_state(
            a2={"not": "a MarketAnalysisResponse"},
            swot="corrupted string payload",
            gtm=None,
            gtm_status=AgentStatus.WAITING,
        )
        state["aggregated_research"] = "invalid_bundle_type"

        result = FinalEvaluationComposer().compose(state, generated_at=_FIXED_TS)

        assert result.metadata.composer_status == "partial"
        assert result.market_assessment.availability == "malformed"
        assert result.swot_risk_assessment.availability == "malformed"
        assert result.gtm_strategy.availability == "unavailable"
        # Valid siblings survived untouched!
        assert result.idea_research.availability == "available"
        assert result.mvp_recommendation.availability == "available"
        assert len(result.execution_and_limitations.composer_errors) == 3
        assert all(
            isinstance(err, ComposerError)
            for err in result.execution_and_limitations.composer_errors
        )


# ---------------------------------------------------------------------------
# Scenario 7: Cross-Agent Consistency & Contradiction Detection (Positive + Negative)
# ---------------------------------------------------------------------------


class TestCrossAgentConsistencyDetection:
    def test_scenario_7_all_six_comparison_categories_positive_cases(self):
        a2 = _agent2_output(target_geos=["India"], with_spending_fact=False)
        a3 = _agent3_output(with_competitor=True, competitor_type="direct")
        bundle = aggregate_research_outputs(
            agent1_status=AgentStatus.FAILED,
            agent1_output=None,
            agent2_status=AgentStatus.SUCCEEDED,
            agent2_output=a2,
            agent3_status=AgentStatus.SUCCEEDED,
            agent3_output=a3,
        )
        csrc_ids = [s.canonical_source_id for s in bundle.canonical_sources]

        swot = _swot_output(csrc_ids, include_tech_risk=True, include_reg_risk=True)
        mvp = _mvp_output(
            csrc_ids,
            early_adopter_segment="Independent kirana retail shops",
            include_ocr_feature=True,
        )
        gtm = _gtm_output(
            csrc_ids,
            launch_geography="Germany",  # Mismatch vs India!
            initial_segment="Enterprise hospital pharmacy chains",  # Mismatch vs kirana retail!
            regulatory_launch=True,
            benchmarked_pricing=False,
        )

        assessment = detect_cross_agent_consistency(
            market=a2, competitor=a3, swot=swot, mvp=mvp, gtm=gtm, bundle=bundle
        )

        by_cat = {issue.category: issue for issue in assessment.issues}
        assert set(by_cat.keys()) == {
            "market_vs_competitor",
            "market_vs_gtm",
            "swot_vs_mvp",
            "swot_vs_gtm",
            "mvp_vs_gtm",
            "market_vs_pricing",
        }
        # Conservative classifications verified:
        assert by_cat["market_vs_competitor"].classification == "potential_conflict"
        assert by_cat["market_vs_gtm"].classification == "strategic_misalignment"
        assert by_cat["swot_vs_mvp"].classification == "dependency_risk"
        assert by_cat["swot_vs_gtm"].classification == "dependency_risk"
        assert by_cat["mvp_vs_gtm"].classification == "strategic_misalignment"
        assert by_cat["market_vs_pricing"].classification == "evidence_gap"

    def test_scenario_7_negative_cases_and_undetermined_comparisons(self):
        # Aligned US/United States geography, aligned segment, indirect competitor only,
        # benchmarked pricing, no conflicting tech/reg dependencies -> ZERO false issues!
        a2 = _agent2_output(target_geos=["United States"], with_spending_fact=True)
        a3 = _agent3_output(with_competitor=True, competitor_type="indirect")
        bundle = aggregate_research_outputs(
            agent1_status=AgentStatus.FAILED,
            agent1_output=None,
            agent2_status=AgentStatus.SUCCEEDED,
            agent2_output=a2,
            agent3_status=AgentStatus.SUCCEEDED,
            agent3_output=a3,
        )
        csrc_ids = [s.canonical_source_id for s in bundle.canonical_sources]

        swot = _swot_output(csrc_ids, include_tech_risk=False, include_reg_risk=False)
        mvp = _mvp_output(
            csrc_ids,
            early_adopter_segment="Independent retail shop owners",
            include_ocr_feature=False,
        )
        gtm = _gtm_output(
            csrc_ids,
            launch_geography="US",  # Alias matches United States!
            initial_segment="Small independent retail shops",  # Overlaps retail + shop!
            regulatory_launch=False,
            benchmarked_pricing=True,
        )

        aligned = detect_cross_agent_consistency(
            market=a2, competitor=a3, swot=swot, mvp=mvp, gtm=gtm, bundle=bundle
        )
        assert aligned.issues == []
        assert len(aligned.comparisons_performed) == 6

        # Missing outputs -> explicitly recorded in undetermined_comparisons (never fabricated)
        undetermined = detect_cross_agent_consistency(
            market=None, competitor=None, swot=None, mvp=None, gtm=None, bundle=None
        )
        assert undetermined.issues == []
        assert len(undetermined.undetermined_comparisons) == 6


# ---------------------------------------------------------------------------
# Scenario 12: Full Compiled Two-Phase Graph Integration + Composer Failure Isolation
# ---------------------------------------------------------------------------


class _SyncStub:
    def __init__(self, result: Any) -> None:
        self._result = result

    def run(self, _arg: Any, **_kwargs: Any) -> Any:
        return self._result


class _AsyncStub3:
    def __init__(self, result: Any) -> None:
        self._result = result

    async def run(self, _idea: str, **_kwargs: Any) -> Any:
        return self._result


class TestCompiledTwoPhaseGraphFinalEvaluationIntegration:
    @pytest.mark.asyncio
    async def test_scenario_12_compiled_two_phase_graph_populates_final_evaluation_in_demo_mode(
        self,
    ):
        """Invoke actual compiled two_phase graph with real DEMO strategic agents."""
        graph = build_two_phase_graph(
            agent1_runner=_SyncStub(_agent1_output()),
            agent2_agent=_SyncStub(_agent2_output()),
            agent3_agent=_AsyncStub3(_agent3_output(with_competitor=True)),
            strategic_mode="demo",
        )

        final_state = await graph.ainvoke(create_initial_state(_submission("run-sc12-graph")))

        assert final_state["overall_status"] == OrchestrationStatus.SUCCEEDED
        assert final_state["strategic_status"] in (
            StrategicStatus.SUCCEEDED,
            StrategicStatus.PARTIAL,
        )
        assert final_state["final_evaluation_status"] == AgentStatus.SUCCEEDED
        assert final_state["final_evaluation_errors"] == []
        assert NODE_FINAL_EVALUATION in final_state["node_timings_ms"]

        final_eval = final_state["final_evaluation"]
        assert isinstance(final_eval, FinalEvaluationResponse)
        assert final_eval.metadata.run_id == "run-sc12-graph"
        assert final_eval.idea_research.raw_output is final_state["agent1_output"]
        assert final_eval.market_assessment.raw_output is final_state["agent2_output"]
        assert final_eval.competitive_assessment.raw_output is final_state["agent3_output"]
        assert final_eval.swot_risk_assessment.raw_output is final_state["swot_output"]
        assert final_eval.mvp_recommendation.raw_output is final_state["mvp_output"]
        assert final_eval.gtm_strategy.raw_output is final_state["gtm_output"]
        assert len(final_eval.evidence_and_confidence.canonical_sources) >= 2

    @pytest.mark.asyncio
    async def test_scenario_12_composer_failure_preserves_all_six_agent_outputs(self):
        """A composer crash must never erase successful agent results and is distinguishable."""

        class _ExplodingComposer:
            def compose(self, _state: Any) -> Any:
                raise RuntimeError("simulated composer failure")

        graph = build_two_phase_graph(
            agent1_runner=_SyncStub(_agent1_output()),
            agent2_agent=_SyncStub(_agent2_output()),
            agent3_agent=_AsyncStub3(_agent3_output(with_competitor=True)),
            strategic_mode="demo",
            final_evaluation_composer=_ExplodingComposer(),
        )

        final_state = await graph.ainvoke(create_initial_state(_submission("run-sc12-err")))

        # All 6 agent outputs and Phase 1 / Phase 2 statuses remain completely intact!
        assert final_state["overall_status"] == OrchestrationStatus.SUCCEEDED
        assert final_state["agent1_output"] is not None
        assert final_state["agent2_output"] is not None
        assert final_state["agent3_output"] is not None
        assert final_state["swot_output"] is not None
        assert final_state["mvp_output"] is not None
        assert final_state["gtm_output"] is not None

        # Composer failure is cleanly isolated and distinguishable via ComposerError.
        assert final_state["final_evaluation"] is None
        assert final_state["final_evaluation_status"] == AgentStatus.FAILED
        assert len(final_state["final_evaluation_errors"]) == 1
        err = final_state["final_evaluation_errors"][0]
        assert isinstance(err, ComposerError)
        assert err.code == "composer_execution_failed"
        assert "simulated composer failure" not in err.message
