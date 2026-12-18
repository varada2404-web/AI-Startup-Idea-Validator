"""Focused tests for Step 4A + 4B Phase 2 shared contracts and grounding framework."""

from __future__ import annotations

import copy

import pytest
from pydantic import ValidationError

from app.agents.competitor_analysis.schemas import (
    CompetitorProfile,
    CompetitorReport,
    CompetitorSearchStatus,
    EvidenceClaim,
    EvidenceSource,
    SourceExcerpt,
    SourceOccurrence,
)
from app.agents.market_analysis.schemas import (
    ConfidenceLevel,
    CustomerAnalysis,
    EvidenceReliability,
    EvidenceType,
    ExtractedNumericFact,
    MarketAnalysisExecutionMetadata,
    MarketAnalysisResponse,
    MarketAnalysisStatus,
    MarketEvidenceItem,
    MarketGrowth,
    MarketOverview,
    MarketQueryCategory,
    MarketSizeBreakdown,
    MarketSizeEstimate,
    MarketSizingMethod,
    MarketTrend,
    NumericMetricType,
)
from app.agents.orchestrator.schemas import AgentStatus, StartupSubmission
from app.graph.aggregator import aggregate_research_outputs
from app.graph.contracts import AggregatedResearchBundle
from app.graph.grounding import (
    assess_phase2_research_readiness,
    build_phase2_research_input,
    collect_output_evidence_refs,
    resolve_evidence_provenance,
    validate_evidence_refs,
    validate_raw_strategic_output,
    validate_strategic_finding,
    validate_strategic_output,
)
from app.graph.phase2_contracts import (
    AcquisitionChannelPlan,
    GTMStrategyOutput,
    LaunchPhaseStep,
    MVPFeatureItem,
    MVPRecommendationOutput,
    MVPScopeDefinition,
    PricingHypothesis,
    RiskMitigation,
    StrategicAssumption,
    StrategicEvidenceRef,
    StrategicFinding,
    StrategicMetric,
    StrategicRiskItem,
    SWOTRiskOutput,
    ValidationExperiment,
)
from app.schemas.agent1 import (
    Agent1ExecutionMetadata,
    Agent1OverallStatus,
    Agent1RunResponse,
)
from app.schemas.evidence import (
    CategoryCoverageStatus,
    EvidenceCategoryGroup,
    EvidencePackage,
    MetadataQualitySummary,
    PackagedEvidence,
)
from app.schemas.idea import IdeaBrief
from app.schemas.research import ResearchCategory

# ---------------------------------------------------------------------------
# Realistic Phase 1 Fixture Builders
# ---------------------------------------------------------------------------


def _submission() -> StartupSubmission:
    return StartupSubmission(
        run_id="run-phase2-foundation-001",
        idea="AI-assisted inventory forecasting app for independent retail shops in India.",
        target_geography="India",
        target_customer="Independent retail shop owners",
    )


def _agent1_output(
    *,
    url: str = "https://research.example/india-retail-digitization",
    evidence_id: str = "ev_a1_0001",
    overall_status: Agent1OverallStatus = Agent1OverallStatus.SUCCESS,
    include_item: bool = True,
) -> Agent1RunResponse:
    items = (
        [
            PackagedEvidence(
                evidence_id=evidence_id,
                title="India Retail Digitization Study",
                url=url,
                domain="research.example",
                content_snippet="Independent retail shops increasingly adopt mobile billing apps.",
                research_category=ResearchCategory.MARKET_RESEARCH,
                originating_queries=["india retail digitization"],
                matched_categories=[ResearchCategory.MARKET_RESEARCH],
                metadata_completeness=0.8,
            )
        ]
        if include_item
        else []
    )
    groups: list[EvidenceCategoryGroup] = []
    for cat in ResearchCategory:
        cat_items = [it for it in items if it.research_category == cat]
        groups.append(
            EvidenceCategoryGroup(
                category=cat,
                evidence_items=cat_items,
                total_evidence=len(cat_items),
                unique_domains=sorted({it.domain for it in cat_items if it.domain}),
                coverage_status=(
                    CategoryCoverageStatus.LIMITED if cat_items else CategoryCoverageStatus.NONE
                ),
            )
        )
    pkg = EvidencePackage(
        total_sources_received=len(items),
        unique_sources=len(items),
        duplicate_sources=0,
        total_categories=len(groups),
        categories=groups,
        metadata_quality_summary=MetadataQualitySummary(
            average_completeness=0.8 if items else 0.0,
            complete_metadata_count=len(items),
            partial_metadata_count=0,
            minimal_metadata_count=0,
            missing_field_counts={},
        ),
        uncovered_categories=[g.category for g in groups if g.total_evidence == 0],
        packaging_errors=[],
    )
    meta = Agent1ExecutionMetadata(
        idea_analysis_provider="demo",
        idea_analysis_model="demo",
        idea_analysis_fallback_used=False,
        query_planning_provider="demo",
        query_planning_model="demo",
        query_planning_fallback_used=False,
        total_queries=1,
        successful_queries=1,
        failed_queries=0,
        total_sources_retrieved=len(items),
        unique_sources_count=len(items),
        packaged_unique_sources=len(items),
        duplicate_sources_merged=0,
        uncovered_categories=pkg.uncovered_categories,
        average_metadata_completeness=0.8 if items else 0.0,
        overall_status=overall_status,
    )
    idea_brief = IdeaBrief(
        problem="Manual stock tracking causes frequent stockouts.",
        solution="Automated reorder reminders based on sales trends.",
        target_customers=["Independent retail shop owners"],
        industry="Retail technology",
        business_model="B2B SaaS",
        target_geography="India",
        assumptions=["Shop owners track sales on Android smartphones."],
        missing_information=["Store owner willingness to pay"],
    )
    return Agent1RunResponse.model_construct(
        idea_brief=idea_brief,
        evidence_package=pkg,
        execution_metadata=meta,
    )


def _agent2_output(
    *,
    status: MarketAnalysisStatus = MarketAnalysisStatus.COMPLETED,
    reliability: EvidenceReliability = EvidenceReliability.INDUSTRY_REPORT,
    include_numeric: bool = True,
    url: str = "https://ibef.org/industry/retail-india",
) -> MarketAnalysisResponse:
    facts: list[ExtractedNumericFact] = []
    if include_numeric:
        facts.append(
            ExtractedNumericFact(
                metric_type=NumericMetricType.MARKET_SIZE,
                value=4.0,
                normalized_value=4_000_000_000.0,
                unit="billion",
                currency="USD",
                geography="India",
                year=2025,
                raw_excerpt="India retail software market reached $4.0 billion in 2025.",
            )
        )
    ev = MarketEvidenceItem(
        source_id="SRC001",
        title="Indian Retail Software Report",
        url=url,
        publisher="IBEF",
        published_date="2025-02-01",
        claim="India retail software market reached $4.0 billion in 2025.",
        numeric_facts=facts,
        currency="USD" if facts else None,
        unit="billion" if facts else None,
        geography="India",
        reporting_period="2025",
        evidence_type=(
            EvidenceType.INDUSTRY_ESTIMATE
            if facts
            else EvidenceType.QUALITATIVE_FINDING
        ),
        reliability=reliability,
        reliability_note="Retrieved industry estimate.",
        matched_queries=["India retail software market size 2025"],
        matched_categories=[MarketQueryCategory.TARGET_COUNTRY_MARKET_SIZE],
    )
    tam = (
        MarketSizeEstimate(
            value=4.0,
            unit="billion",
            currency="USD",
            method=MarketSizingMethod.TOP_DOWN,
            year=2025,
            geography="India",
            assumptions=["Derived from India 2025 retail software estimate."],
            calculation="TAM = $4.0 billion",
            source_ids=["SRC001"],
        )
        if include_numeric
        else MarketSizeEstimate(
            value=None,
            method=MarketSizingMethod.UNAVAILABLE,
            geography="India",
            unavailable_reason="No numeric sizing inputs retrieved.",
        )
    )
    unavailable = MarketSizeEstimate(
        value=None,
        method=MarketSizingMethod.UNAVAILABLE,
        geography="India",
        unavailable_reason="Insufficient SAM/SOM inputs.",
    )
    return MarketAnalysisResponse(
        status=status,
        market_overview=MarketOverview(
            industry="Retail technology",
            sub_industry="Inventory software",
            business_model="B2B SaaS",
            target_geography=["India"],
            target_customer_segments=["Independent retail shops"],
        ),
        market_size=MarketSizeBreakdown(
            currency="USD",
            tam=tam,
            sam=unavailable,
            som=unavailable,
        ),
        market_growth=MarketGrowth(
            trends=[
                MarketTrend(
                    trend="Mobile ERP adoption",
                    description="Small retailers are moving from notebooks to mobile billing.",
                    source_ids=["SRC001"],
                )
            ]
        ),
        customer_analysis=CustomerAnalysis(),
        evidence=[ev],
        limitations=[] if status == MarketAnalysisStatus.COMPLETED else ["Partial sizing only."],
        overall_confidence=ConfidenceLevel.MEDIUM if include_numeric else ConfidenceLevel.LOW,
        execution_metadata=MarketAnalysisExecutionMetadata(
            queries_planned=1,
            queries_executed=1,
            successful_queries=1,
            failed_queries=0,
            raw_results_count=1,
            deduplicated_results_count=1,
            evidence_items_count=1,
            search_degraded=False,
            llm_degraded=False,
        ),
    )


def _agent3_output() -> CompetitorReport:
    product_url = "https://vyaparapp.in/product"
    excerpt_text = (
        "Vyapar provides billing and inventory management software for small businesses in India."
    )
    src = EvidenceSource(
        source_id="src_vyapar_001",
        url=product_url,
        title="Vyapar product overview",
        query="retail inventory competitors India",
        category="direct_competitors",
        text=excerpt_text,
        occurrences=[
            SourceOccurrence(
                query="retail inventory competitors India",
                category="direct_competitors",
            )
        ],
    )
    ex = SourceExcerpt(
        source_id="src_vyapar_001",
        excerpt=excerpt_text,
        source_url=product_url,
        source_title="Vyapar product overview",
    )
    id_claim = EvidenceClaim(
        field="competitor_identity",
        text=excerpt_text,
        claim_type="source_attributed",
        source_ids=["src_vyapar_001"],
        source_excerpts=[ex],
    )
    off_claim = EvidenceClaim(
        field="offering",
        text=excerpt_text,
        claim_type="source_attributed",
        source_ids=["src_vyapar_001"],
        source_excerpts=[ex],
    )
    inf_claim = EvidenceClaim(
        field="weakness",
        text="May lack AI demand forecasting tailored to micro-retailers.",
        claim_type="inference",
        source_ids=["src_vyapar_001"],
        source_excerpts=[ex],
        inference_basis="Excerpt highlights billing/inventory without AI demand forecasting.",
    )
    profile = CompetitorProfile(
        name="Vyapar",
        url=product_url,
        official_url=None,
        competitor_type="direct",
        classification_basis=(
            "Analytical inference: Both target inventory tracking for Indian SMBs."
        ),
        domain="vyaparapp.in",
        description="",
        source_urls=[product_url],
        offerings=[f'Source excerpt [src_vyapar_001]: "{excerpt_text}"'],
        strengths=[],
        weaknesses=[],
        source_ids=["src_vyapar_001"],
        claims=[id_claim, off_claim, inf_claim],
        evidence_quality="single_source",
    )
    return CompetitorReport(
        idea="Inventory forecasting app for retail shops",
        competitors=[profile],
        summary="Vyapar is a direct inventory software competitor.",
        search_queries_used=["retail inventory competitors India"],
        sources=[src],
        evidence_status="partial",
        search_status=CompetitorSearchStatus.SUCCEEDED,
    )


def _full_bundle() -> AggregatedResearchBundle:
    return aggregate_research_outputs(
        agent1_status=AgentStatus.SUCCEEDED,
        agent1_output=_agent1_output(),
        agent2_status=AgentStatus.SUCCEEDED,
        agent2_output=_agent2_output(),
        agent3_status=AgentStatus.SUCCEEDED,
        agent3_output=_agent3_output(),
    )


# ---------------------------------------------------------------------------
# 1. Valid & Invalid Evidence Reference Tests
# ---------------------------------------------------------------------------


def test_valid_evidence_references_and_provenance_resolution():
    bundle = _full_bundle()
    research_input = build_phase2_research_input(
        submission=_submission(),
        aggregated_research=bundle,
    )

    a2_csrc = bundle.canonical_source_id_by_origin["agent2:SRC001"]
    a3_csrc = bundle.canonical_source_id_by_origin["agent3:src_vyapar_001"]
    extracted_claim = next(c for c in bundle.claims if c.epistemic_type == "extracted_fact")
    attributed_claim = next(c for c in bundle.claims if c.epistemic_type == "source_attributed")

    refs = StrategicEvidenceRef(
        canonical_source_ids=[a2_csrc, a3_csrc],
        claim_ids=[extracted_claim.claim_id, attributed_claim.claim_id],
        original_source_ids=["agent2:SRC001", "agent3:src_vyapar_001"],
    )
    issues = validate_evidence_refs(refs, research_input, epistemic_type="evidence_backed")
    assert issues == []

    resolved = resolve_evidence_provenance(refs, research_input)
    assert len(resolved.canonical_sources) == 2
    assert len(resolved.claims) == 2
    assert set(resolved.contributing_agents) == {"agent2", "agent3"}
    assert resolved.unknown_canonical_source_ids == ()
    assert resolved.unknown_claim_ids == ()
    assert resolved.unknown_original_source_ids == ()


def test_invalid_malformed_and_mismatched_evidence_references_are_detected():
    bundle = _full_bundle()
    research_input = build_phase2_research_input(
        submission=_submission(),
        aggregated_research=bundle,
    )
    a1_csrc = bundle.canonical_source_id_by_origin["agent1:ev_a1_0001"]

    # Schema rejects blank or whitespace-containing IDs.
    with pytest.raises(ValidationError):
        StrategicEvidenceRef(canonical_source_ids=["   "])
    with pytest.raises(ValidationError):
        StrategicEvidenceRef(claim_ids=["clm bad id"])

    # Unknown canonical source, unknown claim, unknown origin, and malformed unnamespaced origin.
    bad_refs = StrategicEvidenceRef(
        canonical_source_ids=["csrc_does_not_exist"],
        claim_ids=["clm_does_not_exist"],
        original_source_ids=["SRC001", "agent2:SRC999"],
    )
    issues = validate_evidence_refs(bad_refs, research_input)
    codes = {i.code for i in issues}
    assert codes == {
        "unknown_canonical_source_id",
        "unknown_claim_id",
        "malformed_evidence_reference",
        "unknown_original_source_id",
    }

    # Provenance mismatch: citing Agent 1 canonical source alongside Agent 2 original source ID.
    mismatched_refs = StrategicEvidenceRef(
        canonical_source_ids=[a1_csrc],
        original_source_ids=["agent2:SRC001"],
    )
    mismatch_issues = validate_evidence_refs(mismatched_refs, research_input)
    assert any(i.code == "inconsistent_origin_provenance" for i in mismatch_issues)


# ---------------------------------------------------------------------------
# 2. Epistemic Grounding Invariants (Evidence-Backed, Inference, Recommendation,
#    Assumption, Insufficient Evidence)
# ---------------------------------------------------------------------------


def test_evidence_backed_finding_invariants_and_epistemic_upgrade_guard():
    bundle = _full_bundle()
    research_input = build_phase2_research_input(
        submission=_submission(),
        aggregated_research=bundle,
    )

    # Missing evidence_refs rejected by schema.
    with pytest.raises(ValidationError):
        StrategicFinding(
            statement="Market is worth $4B.",
            epistemic_type="evidence_backed",
            confidence="medium",
        )

    # Confidence='insufficient' rejected for evidence_backed.
    a2_csrc = bundle.canonical_source_id_by_origin["agent2:SRC001"]
    with pytest.raises(ValidationError):
        StrategicFinding(
            statement="Market is worth $4B.",
            epistemic_type="evidence_backed",
            evidence_refs=StrategicEvidenceRef(canonical_source_ids=[a2_csrc]),
            confidence="insufficient",
        )

    # Epistemic upgrade violation: citing ONLY a Phase 1 inference claim as evidence_backed!
    inference_claim = next(c for c in bundle.claims if c.epistemic_type == "inference")
    upgraded_finding = StrategicFinding(
        statement="Vyapar lacks AI demand forecasting.",
        epistemic_type="evidence_backed",
        evidence_refs=StrategicEvidenceRef(claim_ids=[inference_claim.claim_id]),
        confidence="medium",
    )
    issues = validate_strategic_finding(upgraded_finding, research_input)
    assert any(
        i.severity == "error" and i.code == "epistemic_upgrade_violation" for i in issues
    )

    # Citing ONLY derived_estimate as evidence_backed emits a warning (not error).
    derived_claim = next(c for c in bundle.claims if c.epistemic_type == "derived_estimate")
    derived_finding = StrategicFinding(
        statement="Top-down TAM estimate is $4.0 billion.",
        epistemic_type="evidence_backed",
        evidence_refs=StrategicEvidenceRef(claim_ids=[derived_claim.claim_id]),
        confidence="medium",
    )
    derived_issues = validate_strategic_finding(derived_finding, research_input)
    assert any(
        i.severity == "warning" and i.code == "derived_or_synthesis_cited_as_direct_evidence"
        for i in derived_issues
    )
    assert not any(i.severity == "error" for i in derived_issues)


def test_analytical_inference_recommendation_assumption_and_insufficient_invariants():
    bundle = _full_bundle()
    research_input = build_phase2_research_input(
        submission=_submission(),
        aggregated_research=bundle,
    )
    a3_csrc = bundle.canonical_source_id_by_origin["agent3:src_vyapar_001"]
    inference_claim = next(c for c in bundle.claims if c.epistemic_type == "inference")

    # Analytical inference requires BOTH evidence_refs and reasoning_basis.
    with pytest.raises(ValidationError):
        StrategicFinding(
            statement="Forecasting could differentiate against Vyapar.",
            epistemic_type="analytical_inference",
            evidence_refs=StrategicEvidenceRef(canonical_source_ids=[a3_csrc]),
            confidence="medium",
        )
    with pytest.raises(ValidationError):
        StrategicFinding(
            statement="Forecasting could differentiate against Vyapar.",
            epistemic_type="analytical_inference",
            reasoning_basis="No evidence attached.",
            confidence="medium",
        )
    valid_inference = StrategicFinding(
        statement="AI forecasting may differentiate from billing-first incumbents.",
        epistemic_type="analytical_inference",
        evidence_refs=StrategicEvidenceRef(
            canonical_source_ids=[a3_csrc],
            claim_ids=[inference_claim.claim_id],
        ),
        reasoning_basis="Retrieved Vyapar product evidence highlights billing/inventory only.",
        confidence="low",
    )
    assert validate_strategic_finding(valid_inference, research_input) == []

    # Recommendation requires evidence OR supporting_assumptions; assumption-only requires
    # uncertainty_note and forbids confidence='high'.
    with pytest.raises(ValidationError):
        StrategicFinding(
            statement="Launch WhatsApp reorder alerts first.",
            epistemic_type="strategic_recommendation",
            confidence="low",
        )
    with pytest.raises(ValidationError):
        StrategicFinding(
            statement="Launch WhatsApp reorder alerts first.",
            epistemic_type="strategic_recommendation",
            supporting_assumptions=["Shop owners check WhatsApp daily."],
            confidence="low",
            # Missing uncertainty_note!
        )
    with pytest.raises(ValidationError):
        StrategicFinding(
            statement="Launch WhatsApp reorder alerts first.",
            epistemic_type="strategic_recommendation",
            supporting_assumptions=["Shop owners check WhatsApp daily."],
            uncertainty_note="Unvalidated channel assumption.",
            confidence="high",
        )
    valid_assumption_rec = StrategicFinding(
        statement="Pilot WhatsApp reorder alerts with 20 local shops.",
        epistemic_type="strategic_recommendation",
        supporting_assumptions=["Shop owners check WhatsApp daily."],
        uncertainty_note="Not yet supported by retrieved channel adoption data.",
        confidence="low",
    )
    assert validate_strategic_finding(valid_assumption_rec, research_input) == []

    # Assumption cannot claim confidence='high'.
    with pytest.raises(ValidationError):
        StrategicFinding(
            statement="Shop owners will pay INR 499/month.",
            epistemic_type="assumption_or_hypothesis",
            confidence="high",
        )

    # Insufficient evidence requires missing_information_needed and confidence='insufficient'.
    with pytest.raises(ValidationError):
        StrategicFinding(
            statement="Regulatory compliance costs cannot be determined.",
            epistemic_type="insufficient_evidence",
            confidence="insufficient",
        )
    with pytest.raises(ValidationError):
        StrategicFinding(
            statement="Regulatory compliance costs cannot be determined.",
            epistemic_type="insufficient_evidence",
            missing_information_needed="Need DPDP Act compliance assessment for SMB SaaS.",
            confidence="low",
        )
    valid_gap = StrategicFinding(
        statement="Regulatory compliance costs cannot be determined from current research.",
        epistemic_type="insufficient_evidence",
        missing_information_needed="Need DPDP Act compliance guidance for retail SaaS.",
        confidence="insufficient",
    )
    assert validate_strategic_finding(valid_gap, research_input) == []


# ---------------------------------------------------------------------------
# 3. SWOT, MVP, and GTM Output Contracts & Full Validation
# ---------------------------------------------------------------------------


def test_swot_mvp_and_gtm_outputs_validate_cleanly_and_enforce_schema_rules():
    bundle = _full_bundle()
    research_input = build_phase2_research_input(
        submission=_submission(),
        aggregated_research=bundle,
    )
    a1_csrc = bundle.canonical_source_id_by_origin["agent1:ev_a1_0001"]
    a2_csrc = bundle.canonical_source_id_by_origin["agent2:SRC001"]
    a3_csrc = bundle.canonical_source_id_by_origin["agent3:src_vyapar_001"]
    fact_claim = next(c for c in bundle.claims if c.epistemic_type == "extracted_fact")
    a3_claim = next(c for c in bundle.claims if c.epistemic_type == "source_attributed")

    # SWOT rejects mismatched risk category inside categorized list.
    with pytest.raises(ValidationError):
        SWOTRiskOutput(
            technical_risks=[
                StrategicRiskItem(
                    title="Incumbent competition",
                    category="market",
                    description="Vyapar already serves small retail shops.",
                    epistemic_type="evidence_backed",
                    evidence_refs=StrategicEvidenceRef(canonical_source_ids=[a3_csrc]),
                    confidence="medium",
                )
            ]
        )

    swot = SWOTRiskOutput(
        status="partial",
        summary="Cautious SWOT synthesis across available Phase 1 research.",
        confidence="medium",
        evidence_refs=StrategicEvidenceRef(canonical_source_ids=[a1_csrc, a2_csrc, a3_csrc]),
        strengths=[
            StrategicFinding(
                statement="Addresses manual stockout pain using mobile-first workflows.",
                epistemic_type="analytical_inference",
                evidence_refs=StrategicEvidenceRef(canonical_source_ids=[a1_csrc]),
                reasoning_basis="Agent 1 evidence indicates increasing mobile billing adoption.",
                confidence="low",
            )
        ],
        opportunities=[
            StrategicFinding(
                statement="India retail software market reached $4.0 billion in 2025.",
                epistemic_type="evidence_backed",
                evidence_refs=StrategicEvidenceRef(
                    canonical_source_ids=[a2_csrc],
                    claim_ids=[fact_claim.claim_id],
                ),
                confidence="medium",
            )
        ],
        threats=[
            StrategicFinding(
                statement="Vyapar already provides billing and inventory software in India.",
                epistemic_type="evidence_backed",
                evidence_refs=StrategicEvidenceRef(
                    canonical_source_ids=[a3_csrc],
                    claim_ids=[a3_claim.claim_id],
                ),
                confidence="medium",
            )
        ],
        market_risks=[
            StrategicRiskItem(
                title="Switching friction from incumbent billing tools",
                category="market",
                description="Shops using Vyapar may resist adopting a separate forecasting app.",
                epistemic_type="analytical_inference",
                severity="high",
                likelihood="medium",
                potential_impact="Slower customer acquisition and higher onboarding cost.",
                evidence_refs=StrategicEvidenceRef(canonical_source_ids=[a3_csrc]),
                reasoning_basis="Vyapar already bundles billing and inventory tracking.",
                mitigation_recommendations=[
                    RiskMitigation(
                        action="Support CSV/invoice import from existing billing tools.",
                        epistemic_type="strategic_recommendation",
                        evidence_refs=StrategicEvidenceRef(canonical_source_ids=[a3_csrc]),
                        supporting_assumptions=["Shops export bills or invoices monthly."],
                        confidence="low",
                    )
                ],
                confidence="low",
            )
        ],
        regulatory_risks=[
            StrategicRiskItem(
                title="Data privacy compliance scope unknown",
                category="regulatory",
                description="Insufficient retrieved research on local SMB SaaS compliance duties.",
                epistemic_type="insufficient_evidence",
                severity="unknown",
                likelihood="unknown",
                missing_information_needed="DPDP Act obligations for retail POS data.",
                confidence="insufficient",
            )
        ],
        assumptions=[
            StrategicAssumption(
                statement="Retailers can share daily SKU-level sales logs.",
                validation_method="Interview 15 shop owners and inspect existing ledgers.",
            )
        ],
        limitations=["Competitor evidence is currently limited to one retrieved source."],
        available_research_domains=[
            "idea_research",
            "market_analysis",
            "competitor_analysis",
        ],
    )
    assert len(swot.all_risks) == 2
    swot_report = validate_strategic_output(swot, research_input)
    assert swot_report.is_valid is True
    assert swot_report.errors == ()
    assert swot_report.epistemic_counts["evidence_backed"] == 2
    assert swot_report.epistemic_counts["analytical_inference"] == 2
    assert swot_report.epistemic_counts["strategic_recommendation"] == 1
    assert swot_report.epistemic_counts["insufficient_evidence"] == 1
    assert swot_report.epistemic_counts["assumption_or_hypothesis"] == 1

    mvp = MVPRecommendationOutput(
        status="partial",
        summary="Focused reorder-alert MVP with validation experiments.",
        confidence="low",
        problem_addressed=StrategicFinding(
            statement="Small retailers rely on manual inventory tracking alongside mobile billing.",
            epistemic_type="analytical_inference",
            evidence_refs=StrategicEvidenceRef(canonical_source_ids=[a1_csrc]),
            reasoning_basis=(
                "Agent 1 evidence shows rising mobile billing adoption among small shops."
            ),
            confidence="low",
        ),
        proposed_initial_solution=StrategicFinding(
            statement="Lightweight daily stock-alert companion rather than a full ERP.",
            epistemic_type="strategic_recommendation",
            evidence_refs=StrategicEvidenceRef(canonical_source_ids=[a3_csrc]),
            supporting_assumptions=["Shop owners prefer narrow add-ons over full ERP migration."],
            confidence="low",
        ),
        core_features=[
            MVPFeatureItem(
                name="Low-stock reorder alerts",
                description="Alert shop owner when top SKUs fall below rolling threshold.",
                priority="must_have",
                priority_rank=1,
                epistemic_type="strategic_recommendation",
                evidence_refs=StrategicEvidenceRef(canonical_source_ids=[a1_csrc]),
                supporting_assumptions=["Top 20% of SKUs drive most stockout revenue loss."],
                confidence="low",
            ),
            MVPFeatureItem(
                name="Supplier auto-PO dispatch",
                description="Automated purchase orders to distributors.",
                priority="optional",
                priority_rank=2,
                epistemic_type="assumption_or_hypothesis",
                uncertainty_note="Defer until distributor workflow is validated.",
                confidence="low",
            ),
        ],
        mvp_scope=MVPScopeDefinition(
            in_scope=["Daily SKU import", "Reorder threshold alerts"],
            out_of_scope=["Full GST accounting", "Multi-warehouse ERP"],
            epistemic_type="strategic_recommendation",
            evidence_refs=StrategicEvidenceRef(canonical_source_ids=[a3_csrc]),
            supporting_assumptions=["Incumbents already cover GST billing."],
            confidence="low",
        ),
        validation_experiments=[
            ValidationExperiment(
                name="Concierge reorder alert pilot",
                hypothesis_tested="Shop owners act on weekly reorder alerts.",
                method="Run manual WhatsApp reorder alerts for 10 shops over 4 weeks.",
                success_criteria="At least 6 of 10 shops reorder based on alerts twice.",
                epistemic_type="strategic_recommendation",
                supporting_assumptions=["Owners will share weekly stock counts."],
                uncertainty_note="Pilot thresholds are hypotheses pending field data.",
                confidence="low",
            )
        ],
        success_metrics=[
            StrategicMetric(
                name="Weekly active alert engagement",
                definition="Share of pilot shops acting on reorder alerts weekly.",
                target_threshold=">= 50% weekly engagement (hypothesis)",
                epistemic_type="assumption_or_hypothesis",
                confidence="low",
            )
        ],
        limitations=["Customer willingness to pay is unverified."],
    )
    assert len(mvp.must_have_features) == 1
    assert len(mvp.optional_features) == 1
    mvp_report = validate_strategic_output(mvp, research_input)
    assert mvp_report.is_valid is True
    assert mvp_report.errors == ()

    gtm = GTMStrategyOutput(
        status="partial",
        summary="Hypothesis-driven local GTM plan grounded in available retail evidence.",
        confidence="low",
        target_customer_profile=[
            StrategicFinding(
                statement="Independent retail shops adopting mobile billing in India.",
                epistemic_type="evidence_backed",
                evidence_refs=StrategicEvidenceRef(canonical_source_ids=[a1_csrc]),
                confidence="medium",
            )
        ],
        positioning=StrategicFinding(
            statement="AI stockout-prevention add-on for shops already using basic billing tools.",
            epistemic_type="strategic_recommendation",
            evidence_refs=StrategicEvidenceRef(canonical_source_ids=[a3_csrc]),
            supporting_assumptions=["Shops resist ripping out existing billing software."],
            confidence="low",
        ),
        acquisition_channels=[
            AcquisitionChannelPlan(
                channel="Local retail merchant associations",
                rationale="Direct field demos in dense retail clusters.",
                epistemic_type="strategic_recommendation",
                supporting_assumptions=["Merchant trust transfers via local peer referrals."],
                uncertainty_note="No retrieved CAC data for field sales in target cities.",
                confidence="low",
            )
        ],
        pricing_hypotheses=[
            PricingHypothesis(
                pricing_model="Freemium + monthly SaaS tier",
                price_point_hypothesis="INR 299-499/month (unvalidated hypothesis)",
                rationale="Low entry friction for independent shop owners.",
                validation_method="Willingness-to-pay interviews and landing-page smoke test.",
                confidence="low",
            )
        ],
        launch_strategy=[
            LaunchPhaseStep(
                phase="Phase 1: Single-city design partner cohort",
                objective="Validate reorder accuracy with 15 shops.",
                actions=["Recruit 15 shops", "Measure stockout reduction over 30 days"],
                epistemic_type="strategic_recommendation",
                supporting_assumptions=["Single-city onboarding reduces support overhead."],
                uncertainty_note="Cohort size and duration are initial planning hypotheses.",
                confidence="low",
            )
        ],
        limitations=["No verified acquisition cost or pricing benchmarks in Phase 1 research."],
    )
    gtm_report = validate_strategic_output(gtm, research_input)
    assert gtm_report.is_valid is True
    assert gtm_report.errors == ()

    collected = collect_output_evidence_refs(swot)
    assert collected.canonical_source_ids == sorted([a1_csrc, a2_csrc, a3_csrc])
    assert set(collected.claim_ids) == {fact_claim.claim_id, a3_claim.claim_id}


# ---------------------------------------------------------------------------
# 4. Partial Research, Missing Domains, Sparse Evidence, and Empty Evidence
# ---------------------------------------------------------------------------


def test_partial_research_missing_domains_and_failed_agent_partial_evidence():
    # Scenario: Agent 1 SUCCEEDED, Agent 2 FAILED *but retained a valid partial MarketAnalysis*,
    # Agent 3 FAILED with no output (missing competitor_analysis domain).
    bundle = aggregate_research_outputs(
        agent1_status=AgentStatus.SUCCEEDED,
        agent1_output=_agent1_output(),
        agent2_status=AgentStatus.FAILED,
        agent2_output=_agent2_output(
            status=MarketAnalysisStatus.FAILED,
            include_numeric=False,
        ),
        agent3_status=AgentStatus.FAILED,
        agent3_output=None,
    )
    research_input = build_phase2_research_input(
        submission=_submission(),
        aggregated_research=bundle,
    )
    readiness = research_input.readiness

    # Execution status vs output validity vs evidence usability stay strictly separate!
    assert readiness.readiness_level == "partial_coverage"
    assert readiness.can_run_strategic_analysis is True
    assert "agent2" in readiness.failed_agents
    assert "agent2" in readiness.valid_output_agents
    assert "agent2" in readiness.usable_evidence_agents
    assert readiness.failed_agents_with_partial_evidence == ("agent2",)
    assert readiness.missing_domains == ("competitor_analysis",)
    assert "market_analysis" in readiness.available_domains

    # Claiming a missing domain as available must fail validation.
    dishonest_output = SWOTRiskOutput(
        status="partial",
        available_research_domains=["idea_research", "competitor_analysis"],
        limitations=["Partial run."],
    )
    dishonest_report = validate_strategic_output(dishonest_output, research_input)
    assert dishonest_report.is_valid is False
    assert any(
        i.code == "claimed_missing_domain_as_available"
        and i.invalid_ids == ("competitor_analysis",)
        for i in dishonest_report.errors
    )

    # Omitting limitations when domains are missing emits a warning.
    silent_output = SWOTRiskOutput(
        status="partial",
        available_research_domains=["idea_research"],
    )
    silent_report = validate_strategic_output(silent_output, research_input)
    assert silent_report.is_valid is True
    assert any(
        i.severity == "warning" and i.code == "missing_coverage_limitations"
        for i in silent_report.warnings
    )


def test_sparse_low_reliability_evidence_remains_usable_with_explicit_limitations():
    # Unique startup idea with only 1 unverified source from Agent 2, Agent 1/3 empty.
    bundle = aggregate_research_outputs(
        agent1_status=AgentStatus.SUCCEEDED,
        agent1_output=_agent1_output(
            overall_status=Agent1OverallStatus.NO_SOURCES,
            include_item=False,
        ),
        agent2_status=AgentStatus.SUCCEEDED,
        agent2_output=_agent2_output(
            status=MarketAnalysisStatus.PARTIAL,
            reliability=EvidenceReliability.UNVERIFIED,
            include_numeric=False,
        ),
        agent3_status=AgentStatus.SUCCEEDED,
        agent3_output=CompetitorReport(
            idea="Niche idea",
            competitors=[],
            summary="No direct competitors found.",
            search_queries_used=["niche query"],
            sources=[],
            evidence_status="insufficient",
            search_status=CompetitorSearchStatus.SUCCEEDED,
        ),
    )
    readiness = assess_phase2_research_readiness(bundle)
    # Preserve first: 1 unverified source is STILL usable (no arbitrary minimum source cutoff).
    assert readiness.can_run_strategic_analysis is True
    assert readiness.usable_for_strategic_analysis is True
    assert readiness.low_reliability_source_count == 1
    assert any("low or unverified reliability" in lim for lim in readiness.required_limitations)


def test_empty_evidence_all_failed_rejects_fabricated_analysis_and_allows_unavailable():
    bundle = aggregate_research_outputs(
        agent1_status=AgentStatus.FAILED,
        agent1_output=None,
        agent2_status=AgentStatus.FAILED,
        agent2_output=None,
        agent3_status=AgentStatus.FAILED,
        agent3_output=None,
    )
    research_input = build_phase2_research_input(
        submission=_submission(),
        aggregated_research=bundle,
    )
    assert research_input.readiness.readiness_level == "no_usable_evidence"
    assert research_input.readiness.can_run_strategic_analysis is False

    # Fabricating status='completed' without evidence must fail validation.
    fabricated = GTMStrategyOutput(
        status="completed",
        confidence="low",
        limitations=["All agents failed."],
    )
    fab_report = validate_strategic_output(fabricated, research_input)
    assert fab_report.is_valid is False
    assert any(i.code == "fabricated_analysis_without_evidence" for i in fab_report.errors)

    # Honest unavailable / insufficient_evidence output passes cleanly.
    honest_unavailable = GTMStrategyOutput(
        status="unavailable",
        summary=None,
        confidence="insufficient",
        missing_information=[
            "No Phase 1 idea, market, or competitor research succeeded."
        ],
        limitations=list(research_input.readiness.required_limitations),
        missing_research_domains=[
            "idea_research",
            "market_analysis",
            "competitor_analysis",
        ],
    )
    ok_report = validate_strategic_output(honest_unavailable, research_input)
    assert ok_report.is_valid is True
    assert ok_report.errors == ()

    # Schema also rejects status='unavailable' if confidence != 'insufficient' or limitations empty.
    with pytest.raises(ValidationError):
        GTMStrategyOutput(
            status="unavailable",
            confidence="low",
            limitations=["No research available."],
        )
    with pytest.raises(ValidationError):
        GTMStrategyOutput(
            status="insufficient_evidence",
            confidence="insufficient",
        )


# ---------------------------------------------------------------------------
# 5. Malformed Outputs, Determinism, and Zero Mutation of Shared Inputs
# ---------------------------------------------------------------------------


def test_malformed_strategic_output_and_model_construct_bypass_handled_safely():
    bundle = _full_bundle()
    research_input = build_phase2_research_input(
        submission=_submission(),
        aggregated_research=bundle,
    )

    # Non-mapping/wrong type returns structured invalid report without raising.
    parsed, report_wrong_type = validate_raw_strategic_output(
        "not-a-valid-swot",
        SWOTRiskOutput,
        research_input,
    )
    assert parsed is None
    assert report_wrong_type.is_valid is False
    assert report_wrong_type.errors[0].code == "malformed_output"

    # Malformed dict with invalid epistemic finding returns structured errors.
    parsed_dict, report_bad_dict = validate_raw_strategic_output(
        {
            "status": "completed",
            "strengths": [
                {
                    "statement": "Unsupported claim",
                    "epistemic_type": "evidence_backed",
                    "confidence": "high",
                }
            ],
        },
        SWOTRiskOutput,
        research_input,
    )
    assert parsed_dict is None
    assert report_bad_dict.is_valid is False
    assert any(i.code == "malformed_output" for i in report_bad_dict.errors)

    # Even if an object bypasses Pydantic via model_construct, deterministic validator catches it.
    bypassed_finding = StrategicFinding.model_construct(
        statement="Bypassed inference without reasoning or refs",
        epistemic_type="analytical_inference",
        evidence_refs=StrategicEvidenceRef(),
        reasoning_basis=None,
        supporting_assumptions=[],
        validation_method=None,
        missing_information_needed=None,
        uncertainty_note=None,
        confidence="insufficient",
    )
    bypassed_swot = SWOTRiskOutput.model_construct(
        status="completed",
        summary="Bypassed",
        confidence="low",
        evidence_refs=StrategicEvidenceRef(),
        assumptions=[],
        missing_information=[],
        limitations=["Test"],
        available_research_domains=[],
        missing_research_domains=[],
        strengths=[bypassed_finding],
        weaknesses=[],
        opportunities=[],
        threats=[],
        technical_risks=[],
        market_risks=[],
        financial_risks=[],
        operational_risks=[],
        regulatory_risks=[],
    )
    bypass_report = validate_strategic_output(bypassed_swot, research_input)
    assert bypass_report.is_valid is False
    bypass_codes = {e.code for e in bypass_report.errors}
    assert {
        "missing_evidence_reference",
        "missing_reasoning_basis",
        "inconsistent_confidence",
    }.issubset(bypass_codes)


def test_deterministic_validation_and_zero_mutation_of_shared_input():
    submission = _submission()
    bundle = _full_bundle()
    sub_snapshot = copy.deepcopy(submission.model_dump(mode="json"))
    bundle_snapshot = copy.deepcopy(bundle.model_dump(mode="json"))

    input_1 = build_phase2_research_input(
        submission=submission,
        aggregated_research=bundle,
    )
    input_2 = build_phase2_research_input(
        submission=submission,
        aggregated_research=bundle,
    )

    # Shared reference (no large-payload duplication) and immutability.
    assert input_1.aggregated_research is bundle
    assert input_1.model_dump(mode="json") == input_2.model_dump(mode="json")
    with pytest.raises(ValidationError):
        input_1.submission = submission  # type: ignore[misc]

    a2_csrc = bundle.canonical_source_id_by_origin["agent2:SRC001"]
    output = MVPRecommendationOutput(
        status="partial",
        confidence="low",
        problem_addressed=StrategicFinding(
            statement="Retail software market reached $4.0B in 2025.",
            epistemic_type="evidence_backed",
            evidence_refs=StrategicEvidenceRef(canonical_source_ids=[a2_csrc]),
            confidence="medium",
        ),
        limitations=["Partial evidence."],
    )
    output_snapshot = copy.deepcopy(output.model_dump(mode="json"))

    report_1 = validate_strategic_output(output, input_1)
    report_2 = validate_strategic_output(output, input_2)

    assert report_1.model_dump(mode="json") == report_2.model_dump(mode="json")
    assert submission.model_dump(mode="json") == sub_snapshot
    assert bundle.model_dump(mode="json") == bundle_snapshot
    assert output.model_dump(mode="json") == output_snapshot
