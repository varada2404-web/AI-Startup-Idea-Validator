"""Comprehensive offline tests for the Phase 2 Go-to-Market (GTM) Strategy Agent.

Covers:
- Schema validation & invariants (market entry, positioning, channels, pricing honesty,
  launch phases, experiments, metrics, risks/dependencies, unique IDs, cross-references)
- Public package exports
- DEMO determinism and zero external provider calls
- LIVE structured generation via `LLMFallbackService` (Gemini primary -> Groq fallback)
- No usable evidence short-circuit (zero LLM calls)
- Partial upstream research, missing geography/customer, and conflicting pricing evidence
- Strict evidence grounding (unknown source/claim IDs, co-cited epistemic upgrade guards,
  pricing benchmark grounding, numerical threshold grounding, rejected-item diagnostics)
- Deterministic non-numeric ordering and topological launch roadmap validation
- Controlled error handling and isolation from web search / sibling agents
"""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, ValidationError

import app.agents.gtm_strategy as gtm_pkg
from app.agents.competitor_analysis.schemas import (
    CompetitorProfile,
    CompetitorReport,
    CompetitorSearchStatus,
    EvidenceClaim,
    EvidenceSource,
    SourceExcerpt,
    SourceOccurrence,
)
from app.agents.gtm_strategy import (
    DEFAULT_GTM_PROMPT_PATH,
    GTM_ORDERING_METHODOLOGY,
    GTMAcquisitionChannel,
    GTMLaunchPhase,
    GTMPricingStrategyItem,
    GTMRiskOrDependency,
    GTMStrategyAgent,
    GTMStrategyLLMOutput,
    GTMStrategyResponse,
    GTMSuccessMetric,
    GTMValidationExperiment,
    MarketEntryStrategy,
    PositioningMessagingPlan,
    StrategicEvidenceRef,
    build_gtm_research_digest,
    load_gtm_system_prompt,
    order_launch_phases,
)
from app.agents.market_analysis.schemas import (
    ConfidenceLevel,
    CustomerAnalysis,
    CustomerPainPoint,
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
from app.graph.contracts import SharedInputContext
from app.graph.grounding import build_phase2_research_input, validate_raw_strategic_output
from app.graph.phase2_contracts import GTMStrategyOutput, Phase2ResearchInput
from app.providers.gemini import GeminiTimeoutError, GeminiUnavailableError
from app.providers.groq import GroqTimeoutError, GroqUnavailableError
from app.providers.llm_router import LLMFallbackService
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
# Phase 1 Research Fixture Builders
# ---------------------------------------------------------------------------


def _submission(
    *,
    target_geography: str = "India",
    target_customer: str | None = "Independent retail shop owners",
) -> StartupSubmission:
    return StartupSubmission(
        run_id="run-gtm-4e-001",
        idea="AI-assisted inventory forecasting app for independent retail shops in India.",
        target_geography=target_geography,
        target_customer=target_customer,
    )


def _agent1_output() -> Agent1RunResponse:
    item = PackagedEvidence(
        evidence_id="ev_a1_0001",
        title="India Retail Digitization Study",
        url="https://research.example/india-retail-digitization",
        domain="research.example",
        content_snippet="Independent retail shops increasingly adopt mobile billing apps.",
        research_category=ResearchCategory.MARKET_RESEARCH,
        originating_queries=["india retail digitization"],
        matched_categories=[ResearchCategory.MARKET_RESEARCH],
        metadata_completeness=0.85,
    )
    groups: list[EvidenceCategoryGroup] = []
    for cat in ResearchCategory:
        cat_items = [item] if item.research_category == cat else []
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
        total_sources_received=1,
        unique_sources=1,
        duplicate_sources=0,
        total_categories=len(groups),
        categories=groups,
        metadata_quality_summary=MetadataQualitySummary(
            average_completeness=0.85,
            complete_metadata_count=1,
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
        total_sources_retrieved=1,
        unique_sources_count=1,
        packaged_unique_sources=1,
        duplicate_sources_merged=0,
        uncovered_categories=pkg.uncovered_categories,
        average_metadata_completeness=0.85,
        overall_status=Agent1OverallStatus.SUCCESS,
    )
    brief = IdeaBrief(
        problem="Manual stock tracking causes frequent stockouts.",
        solution="Automated reorder reminders based on sales trends.",
        target_customers=["Independent retail shop owners"],
        industry="Retail technology",
        business_model="B2B SaaS",
        target_geography="India",
        assumptions=["Shop owners track daily sales on Android phones."],
        missing_information=["Store owner willingness to pay"],
    )
    return Agent1RunResponse.model_construct(
        idea_brief=brief,
        evidence_package=pkg,
        execution_metadata=meta,
    )


def _agent2_output(
    *,
    status: MarketAnalysisStatus = MarketAnalysisStatus.COMPLETED,
    include_pricing_fact: bool = False,
    include_pricing_conflict: bool = False,
) -> MarketAnalysisResponse:
    fact1 = ExtractedNumericFact(
        metric_type=NumericMetricType.MARKET_SIZE,
        value=4.0,
        normalized_value=4_000_000_000.0,
        unit="billion",
        currency="USD",
        geography="India",
        year=2025,
        raw_excerpt="India retail software market reached $4.0 billion in 2025.",
    )
    ev1 = MarketEvidenceItem(
        source_id="SRC001",
        title="IBEF Retail Software Report",
        url="https://ibef.org/industry/retail-india",
        publisher="IBEF",
        published_date="2025-02-01",
        claim="India retail software market reached $4.0 billion in 2025.",
        numeric_facts=[fact1],
        currency="USD",
        unit="billion",
        geography="India",
        reporting_period="2025",
        evidence_type=EvidenceType.INDUSTRY_ESTIMATE,
        reliability=EvidenceReliability.INDUSTRY_REPORT,
        reliability_note="Industry report.",
        matched_queries=["India retail software market size 2025"],
        matched_categories=[MarketQueryCategory.TARGET_COUNTRY_MARKET_SIZE],
    )
    evidence_items = [ev1]

    if include_pricing_fact or include_pricing_conflict:
        arpu1 = ExtractedNumericFact(
            metric_type=NumericMetricType.SPENDING_OR_ARPU,
            value=15.0,
            normalized_value=15.0,
            unit="USD/month",
            currency="USD",
            geography="India",
            year=2025,
            raw_excerpt="Average SMB retail billing SaaS ARPU in India is $15/month in 2025.",
        )
        ev_arpu1 = MarketEvidenceItem(
            source_id="SRC002",
            title="India SMB SaaS Pricing Survey 2025",
            url="https://pricing.example/india-smb-saas-2025",
            publisher="SaaSBenchmarks",
            published_date="2025-03-01",
            claim="Average SMB retail billing SaaS ARPU in India is $15/month in 2025.",
            numeric_facts=[arpu1],
            currency="USD",
            unit="USD/month",
            geography="India",
            reporting_period="2025",
            evidence_type=EvidenceType.INDUSTRY_ESTIMATE,
            reliability=EvidenceReliability.INDUSTRY_REPORT,
            reliability_note="Industry pricing survey.",
            matched_queries=["India retail SaaS pricing ARPU 2025"],
            matched_categories=[MarketQueryCategory.CUSTOMER_SEGMENTS],
        )
        evidence_items.append(ev_arpu1)

    if include_pricing_conflict:
        arpu2 = ExtractedNumericFact(
            metric_type=NumericMetricType.SPENDING_OR_ARPU,
            value=45.0,
            normalized_value=45.0,
            unit="USD/month",
            currency="USD",
            geography="India",
            year=2025,
            raw_excerpt="Average SMB retail billing SaaS ARPU in India is $45/month in 2025.",
        )
        ev_arpu2 = MarketEvidenceItem(
            source_id="SRC003",
            title="Alternative Retail SaaS ARPU Report 2025",
            url="https://altpricing.example/india-smb-saas-2025",
            publisher="AltMarketBench",
            published_date="2025-03-15",
            claim="Average SMB retail billing SaaS ARPU in India is $45/month in 2025.",
            numeric_facts=[arpu2],
            currency="USD",
            unit="USD/month",
            geography="India",
            reporting_period="2025",
            evidence_type=EvidenceType.INDUSTRY_ESTIMATE,
            reliability=EvidenceReliability.SECONDARY_RESEARCH,
            reliability_note="Secondary pricing benchmark.",
            matched_queries=["India retail SaaS pricing ARPU 2025"],
            matched_categories=[MarketQueryCategory.CUSTOMER_SEGMENTS],
        )
        evidence_items.append(ev_arpu2)

    tam = MarketSizeEstimate(
        value=4.0,
        unit="billion",
        currency="USD",
        method=MarketSizingMethod.TOP_DOWN,
        year=2025,
        geography="India",
        assumptions=["Derived from IBEF 2025 report."],
        calculation="TAM = $4.0 billion",
        source_ids=["SRC001"],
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
                    description="Small retailers are shifting from paper ledgers to mobile apps.",
                    source_ids=["SRC001"],
                )
            ]
        ),
        customer_analysis=CustomerAnalysis(
            pain_points=[
                CustomerPainPoint(
                    pain_point="Manual stock tracking",
                    evidence_summary="Manual stock notebooks lead to unplanned stockouts.",
                    source_ids=["SRC001"],
                )
            ]
        ),
        evidence=evidence_items,
        limitations=[] if status == MarketAnalysisStatus.COMPLETED else ["Partial sizing."],
        overall_confidence=ConfidenceLevel.MEDIUM,
        execution_metadata=MarketAnalysisExecutionMetadata(
            queries_planned=1,
            queries_executed=1,
            successful_queries=1,
            failed_queries=0,
            raw_results_count=len(evidence_items),
            deduplicated_results_count=len(evidence_items),
            evidence_items_count=len(evidence_items),
            search_degraded=False,
            llm_degraded=False,
        ),
    )


def _agent3_output() -> CompetitorReport:
    url = "https://vyaparapp.in/product"
    excerpt = (
        "Vyapar provides billing and inventory management software for small businesses in India."
    )
    src = EvidenceSource(
        source_id="src_vyapar_001",
        url=url,
        title="Vyapar product overview",
        query="retail inventory competitors India",
        category="direct_competitors",
        text=excerpt,
        occurrences=[
            SourceOccurrence(
                query="retail inventory competitors India",
                category="direct_competitors",
            )
        ],
    )
    ex = SourceExcerpt(
        source_id="src_vyapar_001",
        excerpt=excerpt,
        source_url=url,
        source_title="Vyapar product overview",
    )
    id_claim = EvidenceClaim(
        field="competitor_identity",
        text=excerpt,
        claim_type="source_attributed",
        source_ids=["src_vyapar_001"],
        source_excerpts=[ex],
    )
    off_claim = EvidenceClaim(
        field="offering",
        text=excerpt,
        claim_type="source_attributed",
        source_ids=["src_vyapar_001"],
        source_excerpts=[ex],
    )
    gap_claim = EvidenceClaim(
        field="market_gap",
        text="Incumbents focus on GST billing rather than predictive reorder workflows.",
        claim_type="inference",
        source_ids=["src_vyapar_001"],
        source_excerpts=[ex],
        inference_basis="Inferred from Vyapar billing-focused product overview.",
    )
    comp = CompetitorProfile(
        name="Vyapar",
        url=url,
        official_url=None,
        competitor_type="direct",
        classification_basis=(
            "Analytical inference: Both target inventory management for Indian small shops."
        ),
        domain="vyaparapp.in",
        description="",
        source_urls=[url],
        offerings=[f'Source excerpt [src_vyapar_001]: "{excerpt}"'],
        strengths=[],
        weaknesses=[],
        source_ids=["src_vyapar_001"],
        claims=[id_claim, off_claim, gap_claim],
        evidence_quality="single_source",
    )
    return CompetitorReport(
        idea="AI-assisted inventory forecasting app for independent retail shops in India.",
        competitors=[comp],
        summary="Vyapar is a direct competitor serving small retail shops in India.",
        search_queries_used=["retail inventory competitors India"],
        sources=[src],
        evidence_status="partial",
        search_status=CompetitorSearchStatus.SUCCEEDED,
    )


def _full_research_input(
    *,
    target_geography: str = "India",
    target_customer: str | None = "Independent retail shop owners",
    include_pricing_fact: bool = False,
    include_pricing_conflict: bool = False,
) -> Phase2ResearchInput:
    if not target_geography:
        sub = StartupSubmission.model_construct(
            run_id="run-gtm-4e-001",
            idea="AI-assisted inventory forecasting app for independent retail shops in India.",
            target_geography="",
            target_customer=target_customer,
        )
        shared = SharedInputContext.model_construct(
            original_idea=sub.idea,
            normalized_idea=sub.idea,
            target_geography="",
            target_customer=target_customer,
            problem_statement="Manual stock tracking causes stockouts",
            industry_hypothesis="Retail technology",
            business_model_hypothesis="B2B SaaS",
            context_source="user_input",
        )
    else:
        sub = _submission(
            target_geography=target_geography,
            target_customer=target_customer,
        )
        shared = SharedInputContext(
            original_idea=sub.idea,
            normalized_idea=sub.idea,
            target_geography=target_geography,
            target_customer=target_customer,
            problem_statement="Manual stock tracking causes stockouts",
            industry_hypothesis="Retail technology",
            business_model_hypothesis="B2B SaaS",
        )
    bundle = aggregate_research_outputs(
        agent1_status=AgentStatus.SUCCEEDED,
        agent1_output=_agent1_output(),
        agent2_status=AgentStatus.SUCCEEDED,
        agent2_output=_agent2_output(
            include_pricing_fact=include_pricing_fact,
            include_pricing_conflict=include_pricing_conflict,
        ),
        agent3_status=AgentStatus.SUCCEEDED,
        agent3_output=_agent3_output(),
    )
    return build_phase2_research_input(
        submission=sub,
        aggregated_research=bundle,
        shared_context=shared,
    )


class _StubProvider:
    """Minimal LLMFallbackService-compatible provider stub for offline tests."""

    def __init__(
        self,
        provider_name: str,
        model: str,
        *,
        response_json: str | None = None,
        error: Exception | None = None,
    ) -> None:
        self.provider_name = provider_name
        self._model = model
        self._response_json = response_json
        self._error = error
        self.calls: list[dict[str, Any]] = []

    def get_model(self) -> str:
        return self._model

    def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
    ) -> str:
        self.calls.append(
            {
                "prompt": prompt,
                "system_instruction": system_instruction,
                "response_schema": response_schema,
                "temperature": temperature,
            }
        )
        if self._error is not None:
            raise self._error
        assert self._response_json is not None
        return self._response_json


def _valid_llm_payload(research_input: Phase2ResearchInput) -> dict[str, Any]:
    bundle = research_input.aggregated_research
    src_id = bundle.canonical_sources[0].canonical_source_id
    comp_claim = next(
        c
        for c in bundle.claims
        if c.epistemic_type == "source_attributed" and c.category == "competitor_offering"
    )
    gap_claim = next(c for c in bundle.claims if c.epistemic_type == "inference")
    arpu_claim = next(
        (
            c
            for c in bundle.claims
            if c.epistemic_type == "extracted_fact" and c.unit == "USD/month"
        ),
        None,
    )
    geo = (research_input.target_geography or "").strip() or None
    customer = (research_input.target_customer or "").strip() or None

    pricing_items: list[dict[str, Any]] = [
        {
            "pricing_id": "prc_hyp_1",
            "revenue_model": "Monthly SaaS subscription",
            "pricing_model": "Tiered monthly subscription",
            "price_point_hypothesis": "Proposed range to test in pilot ($10-$20/month)",
            "rationale": "Simple recurring tier aligns with SMB cash-flow expectations.",
            "pricing_evidence_classification": "proposed_pricing_hypothesis",
            "pricing_structure_alternatives": ["Annual discounted plan"],
            "monetization_assumptions": ["Shops prefer low monthly outlay."],
            "related_experiment_ids": ["gtm_exp_2"],
            "evidence_backed_benchmark": None,
            "epistemic_type": "assumption_or_hypothesis",
            "validation_method": "Run gtm_exp_2 willingness-to-pay test.",
            "uncertainty_note": "Willingness to pay not yet validated directly.",
            "confidence": "low",
        }
    ]
    if arpu_claim is not None:
        pricing_items.append(
            {
                "pricing_id": "prc_obs_1",
                "revenue_model": "SMB retail billing SaaS benchmark",
                "pricing_model": "Observed market ARPU benchmark",
                "price_point_hypothesis": None,
                "rationale": "Directly observed SMB retail SaaS ARPU benchmark from Phase 1.",
                "pricing_evidence_classification": "observed_market_pricing",
                "pricing_structure_alternatives": [],
                "monetization_assumptions": [],
                "related_experiment_ids": ["gtm_exp_2"],
                "evidence_backed_benchmark": "$15/month observed SMB SaaS ARPU (India, 2025)",
                "epistemic_type": "evidence_backed",
                "evidence_refs": {
                    "canonical_source_ids": list(arpu_claim.canonical_source_ids),
                    "claim_ids": [arpu_claim.claim_id],
                },
                "confidence": "medium",
            }
        )

    return {
        "status": "completed",
        "summary": "Evidence-grounded beachhead GTM plan for independent retail shops.",
        "confidence": "medium",
        "market_entry_strategy": {
            "recommended_initial_market": "Independent retail shops using mobile billing",
            "launch_geography": geo,
            "initial_customer_segment": customer,
            "market_entry_approach": "Direct founder-led beachhead rollout in one retail cluster.",
            "entry_rationale": "Minimizes CAC while validating reorder workflow value.",
            "unresolved_assumptions": ["Shop owners will share daily sales exports."],
            "epistemic_type": "strategic_recommendation",
            "evidence_refs": {"canonical_source_ids": [src_id]},
            "supporting_assumptions": ["Mobile billing adoption lowers onboarding friction."],
            "uncertainty_note": "Buyer conversion speed is not yet measured.",
            "confidence": "medium",
        },
        "positioning_messaging": {
            "core_value_proposition": "Prevent stockouts with automated reorder alerts.",
            "customer_problem_addressed": "Manual stock notebooks cause missed reorders.",
            "positioning_statement": (
                "For independent retailers, an automated reorder assistant that works "
                "alongside existing billing tools."
            ),
            "differentiation_hypotheses": [
                {
                    "statement": "Focus on predictive reorder alerts rather than GST accounting.",
                    "epistemic_type": "analytical_inference",
                    "evidence_refs": {
                        "canonical_source_ids": list(gap_claim.canonical_source_ids),
                        "claim_ids": [gap_claim.claim_id],
                    },
                    "reasoning_basis": "Synthesized from Phase 1 competitor gap inference.",
                    "confidence": "low",
                }
            ],
            "observed_competitor_positioning": [
                {
                    "statement": comp_claim.text,
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {
                        "canonical_source_ids": list(comp_claim.canonical_source_ids),
                        "claim_ids": [comp_claim.claim_id],
                    },
                    "confidence": "medium",
                }
            ],
            "messaging_themes": ["Zero stockout surprises", "5-minute daily reorder list"],
            "epistemic_type": "strategic_recommendation",
            "evidence_refs": {"canonical_source_ids": [src_id]},
            "supporting_assumptions": ["Retailers feel stockout pain weekly."],
            "confidence": "medium",
        },
        "acquisition_channels": [
            {
                "channel_id": "chn_partner",
                "channel": "Local distributor & POS reseller referrals",
                "rationale": "Distributors already visit independent retailers weekly.",
                "expected_fit": "Medium fit hypothesis after direct pilot proof.",
                "target_customer_reach": "Retailers served by regional FMCG distributors",
                "channel_dependencies": ["Initial pilot case studies"],
                "related_experiment_ids": ["gtm_exp_1"],
                "channel_risks": ["Commission negotiation delays"],
                "epistemic_type": "assumption_or_hypothesis",
                "validation_method": "Test referral pitch with 5 regional distributors.",
                "confidence": "low",
            },
            {
                "channel_id": "chn_direct",
                "channel": "In-person & WhatsApp founder-led outreach",
                "rationale": "Direct demos provide rapid qualitative objection feedback.",
                "expected_fit": "Strongest early learning channel for beachhead shops.",
                "target_customer_reach": "Independent retail owners in one local market",
                "channel_dependencies": ["Founder field time", "Working demo"],
                "related_experiment_ids": ["gtm_exp_1"],
                "channel_risks": ["High founder time per onboarded store"],
                "epistemic_type": "strategic_recommendation",
                "evidence_refs": {"canonical_source_ids": [src_id]},
                "supporting_assumptions": ["Owners respond better to live demos than ads."],
                "confidence": "medium",
            },
        ],
        "pricing_hypotheses": pricing_items,
        "launch_strategy": [
            {
                "phase_id": "phase_2",
                "stage": "initial_launch",
                "phase": "Controlled Pilot Launch",
                "objective": "Validate repeat reorder usage and paid conversion.",
                "actions": ["Onboard pilot shops", "Run gtm_exp_2 pricing test"],
                "depends_on_phase_ids": ["phase_1"],
                "dependencies": ["Minimal working reorder alerts"],
                "deliverables": ["Pilot usage metrics"],
                "completion_criteria": ["Pilot shops complete weekly reorders"],
                "excluded_activities": ["National paid ad campaigns"],
                "relevant_metric_ids": ["gtm_met_2"],
                "epistemic_type": "strategic_recommendation",
                "evidence_refs": {"canonical_source_ids": [src_id]},
                "supporting_assumptions": ["Pilot feedback guides pricing packaging."],
                "confidence": "low",
            },
            {
                "phase_id": "phase_1",
                "stage": "pre_launch",
                "phase": "Pre-Launch Outreach & Recruitment",
                "objective": "Recruit first pilot cohort via direct outreach.",
                "actions": ["Contact local retailers", "Run gtm_exp_1 outreach test"],
                "depends_on_phase_ids": [],
                "dependencies": ["Short product walkthrough"],
                "deliverables": ["Committed pilot roster"],
                "completion_criteria": ["First cohort onboarded"],
                "excluded_activities": ["Broad paid advertising"],
                "relevant_metric_ids": ["gtm_met_1"],
                "epistemic_type": "strategic_recommendation",
                "evidence_refs": {"canonical_source_ids": [src_id]},
                "supporting_assumptions": ["Direct discovery surfaces real buyer objections."],
                "confidence": "medium",
            },
        ],
        "customer_validation_strategy": [
            {
                "experiment_id": "gtm_exp_2",
                "name": "Willingness-to-pay pricing test",
                "experiment_type": "pricing_willingness_test",
                "hypothesis_tested": "Active pilot stores will convert to a paid monthly plan.",
                "method": "Present tiered paid plan after 2 weeks of pilot usage.",
                "target_audience": "Active pilot shop owners",
                "required_resources": ["Pricing one-pager"],
                "success_criteria": "Proposed experimental threshold: >= 25% convert to paid.",
                "failure_criteria": "Stores refuse paid renewal after pilot.",
                "primary_metric_name": "Pilot-to-paid conversion rate",
                "threshold_basis": "proposed_experimental_threshold",
                "related_gtm_components": ["pricing"],
                "epistemic_type": "assumption_or_hypothesis",
                "validation_method": "Track signed paid renewals.",
                "uncertainty_note": "No verified conversion benchmark exists.",
                "confidence": "low",
            },
            {
                "experiment_id": "gtm_exp_1",
                "name": "Direct outreach smoke test",
                "experiment_type": "outbound_outreach_test",
                "hypothesis_tested": "Stockout positioning generates qualified pilot demos.",
                "method": "Reach out to 30 independent retail shops with demo offer.",
                "target_audience": "Independent retail shop owners",
                "required_resources": ["Outreach script", "Demo deck"],
                "success_criteria": "Proposed experimental threshold: >= 20% book a pilot demo.",
                "failure_criteria": "Owners report paper ledgers are sufficient.",
                "primary_metric_name": "Outreach-to-pilot conversion",
                "threshold_basis": "proposed_experimental_threshold",
                "related_gtm_components": ["positioning", "acquisition_channel"],
                "epistemic_type": "strategic_recommendation",
                "evidence_refs": {"canonical_source_ids": [src_id]},
                "supporting_assumptions": ["Direct outreach reaches store decision-makers."],
                "confidence": "low",
            },
        ],
        "retention_considerations": [
            {
                "statement": "Track weekly reorder completion to validate ongoing workflow habit.",
                "epistemic_type": "strategic_recommendation",
                "evidence_refs": {"canonical_source_ids": [src_id]},
                "supporting_assumptions": ["Weekly habit drives low monthly churn."],
                "confidence": "low",
            }
        ],
        "success_metrics": [
            {
                "metric_id": "gtm_met_2",
                "name": "Pilot-to-paid conversion rate",
                "category": "paid_conversion",
                "definition": "Percent of pilot stores converting to a paid plan.",
                "why_it_matters": "Proves willingness to pay.",
                "measurement_method": "Count paid subscriptions divided by pilot stores.",
                "related_experiment_id": "gtm_exp_2",
                "target_threshold": None,
                "target_basis": "not_set",
                "epistemic_type": "strategic_recommendation",
                "supporting_assumptions": ["Paid conversion validates monetization."],
                "uncertainty_note": "No verified pilot-to-paid baseline retrieved yet.",
                "confidence": "low",
            },
            {
                "metric_id": "gtm_met_1",
                "name": "Outreach-to-pilot conversion",
                "category": "customer_acquisition",
                "definition": "Percent of contacted retailers scheduling a pilot.",
                "why_it_matters": "Validates channel reach and message clarity.",
                "measurement_method": "CRM outreach funnel count.",
                "related_experiment_id": "gtm_exp_1",
                "target_threshold": "Proposed experimental threshold: >= 20%",
                "target_basis": "proposed_experimental_threshold",
                "epistemic_type": "assumption_or_hypothesis",
                "uncertainty_note": "Experimental target requiring founder calibration.",
                "confidence": "low",
            },
        ],
        "risks_and_dependencies": [
            {
                "item_id": "gtm_risk_2",
                "category": "channel_dependency",
                "title": "High founder field sales effort",
                "statement": "Direct in-person onboarding may constrain early growth rate.",
                "severity_or_criticality": "medium",
                "mitigation": "Document repeatable onboarding checklist for distributor partners.",
                "epistemic_type": "assumption_or_hypothesis",
                "uncertainty_note": "Onboarding duration per store is unmeasured.",
                "confidence": "low",
            },
            {
                "item_id": "gtm_risk_1",
                "category": "competitive_positioning",
                "title": "Incumbent billing suite overlap",
                "statement": "Vyapar already serves small Indian retailers with billing software.",
                "severity_or_criticality": "high",
                "mitigation": "Position as a complementary reorder tool rather than billing swap.",
                "epistemic_type": "evidence_backed",
                "evidence_refs": {
                    "canonical_source_ids": list(comp_claim.canonical_source_ids),
                    "claim_ids": [comp_claim.claim_id],
                },
                "confidence": "medium",
            },
        ],
        "assumptions": [
            {
                "statement": "Store owners will test a lightweight reorder tool without ERP swap.",
                "rationale": "Low switching cost accelerates pilot onboarding.",
            }
        ],
        "missing_information": ["Verified customer acquisition cost for local outreach"],
        "limitations": ["Channel conversion rates are untested prior to pilot execution."],
        "available_research_domains": ["idea_research", "market_analysis", "competitor_analysis"],
        "missing_research_domains": [],
    }


# ---------------------------------------------------------------------------
# 1. Public Exports & Schema Validation Tests
# ---------------------------------------------------------------------------


class TestGTMSchemasAndExports:
    def test_public_exports_all_importable(self):
        for symbol in gtm_pkg.__all__:
            assert hasattr(gtm_pkg, symbol), f"Missing exported symbol: {symbol}"
        assert "Deterministic non-numeric ordering" in GTM_ORDERING_METHODOLOGY

    def test_valid_response_extends_phase2_contract(self):
        exp = GTMValidationExperiment(
            experiment_id="exp_1",
            name="Smoke test",
            experiment_type="channel_smoke_test",
            hypothesis_tested="Buyers click on stockout landing page.",
            method="Run targeted message test.",
            target_audience="Independent retailers",
            success_criteria="Proposed threshold: >= 10% sign-up rate.",
            failure_criteria="< 2% sign-up rate.",
            primary_metric_name="Sign-up rate",
            threshold_basis="proposed_experimental_threshold",
            epistemic_type="assumption_or_hypothesis",
            confidence="low",
        )
        met = GTMSuccessMetric(
            metric_id="met_1",
            name="Sign-up rate",
            category="conversion",
            definition="Sign-ups divided by unique visits.",
            why_it_matters="Measures early message resonance.",
            measurement_method="Landing page analytics",
            related_experiment_id="exp_1",
            target_threshold="Proposed threshold: >= 10%",
            target_basis="proposed_experimental_threshold",
            epistemic_type="assumption_or_hypothesis",
            confidence="low",
        )
        chn = GTMAcquisitionChannel(
            channel_id="chn_1",
            channel="Direct outreach",
            rationale="Fastest learning channel.",
            expected_fit="High early learning fit.",
            target_customer_reach="Local retailers",
            related_experiment_ids=["exp_1"],
            epistemic_type="strategic_recommendation",
            supporting_assumptions=["Direct contact is feasible."],
            uncertainty_note="Channel CAC and reply rate are unverified.",
            confidence="low",
        )
        prc = GTMPricingStrategyItem(
            pricing_id="prc_1",
            revenue_model="Subscription",
            pricing_model="Flat monthly fee",
            rationale="Predictable SMB spend.",
            pricing_evidence_classification="proposed_pricing_hypothesis",
            related_experiment_ids=["exp_1"],
            epistemic_type="assumption_or_hypothesis",
            confidence="low",
        )
        ph = GTMLaunchPhase(
            phase_id="p1",
            stage="pre_launch",
            phase="Pre-Launch Discovery",
            objective="Validate messaging.",
            actions=["Run smoke test"],
            excluded_activities=["Paid TV ads"],
            relevant_metric_ids=["met_1"],
            epistemic_type="strategic_recommendation",
            supporting_assumptions=["Discovery precedes spend."],
            uncertainty_note="Pre-launch conversion speed is unverified.",
            confidence="low",
        )
        resp = GTMStrategyResponse(
            execution_status="succeeded",
            status="partial",
            summary="Structured GTM plan.",
            confidence="low",
            market_entry_strategy=MarketEntryStrategy(
                recommended_initial_market="Local retail cluster",
                launch_geography=None,
                initial_customer_segment=None,
                market_entry_approach="Direct pilot",
                entry_rationale="Low upfront cost.",
                epistemic_type="strategic_recommendation",
                supporting_assumptions=["Pilot is feasible."],
                uncertainty_note="Target geography and segment not yet specified.",
                confidence="low",
            ),
            positioning_messaging=PositioningMessagingPlan(
                core_value_proposition="Automated reorder reminders",
                customer_problem_addressed="Manual stockouts",
                positioning_statement="Simple reorder alerts for small shops.",
                epistemic_type="strategic_recommendation",
                supporting_assumptions=["Buyers care about stockouts."],
                uncertainty_note="Messaging has not been tested with buyers yet.",
                confidence="low",
            ),
            acquisition_channels=[chn],
            pricing_hypotheses=[prc],
            launch_strategy=[ph],
            customer_validation_strategy=[exp],
            success_metrics=[met],
            risks_and_dependencies=[
                GTMRiskOrDependency(
                    item_id="r1",
                    category="customer_adoption",
                    title="Behavior change risk",
                    statement="Owners may stick to paper notebooks.",
                    severity_or_criticality="high",
                    epistemic_type="assumption_or_hypothesis",
                    confidence="low",
                )
            ],
        )
        assert isinstance(resp, GTMStrategyOutput)
        assert resp.market_entry_strategy is not None
        assert resp.market_entry_strategy.launch_geography is None

    def test_schema_rejects_missing_required_fields_and_invalid_enums(self):
        with pytest.raises(ValidationError):
            GTMLaunchPhase(  # type: ignore[call-arg]
                phase_id="p1",
                stage="invalid_stage",  # type: ignore[arg-type]
                phase="Bad Stage",
                objective="Obj",
            )
        with pytest.raises(ValidationError):
            GTMSuccessMetric(  # type: ignore[call-arg]
                metric_id="m1",
                name="CAC",
                category="not_a_category",  # type: ignore[arg-type]
                definition="Def",
                why_it_matters="Matters",
                measurement_method="Track",
            )
        with pytest.raises(ValidationError):
            GTMRiskOrDependency(  # type: ignore[call-arg]
                item_id="r1",
                category="bad_category",  # type: ignore[arg-type]
                title="Title",
                statement="Stmt",
            )

    def test_pricing_honesty_invariants_enforced(self):
        # proposed_pricing_hypothesis cannot claim high confidence
        with pytest.raises(ValidationError, match="confidence='high'"):
            GTMPricingStrategyItem(
                pricing_id="p1",
                revenue_model="SaaS",
                pricing_model="Monthly",
                rationale="Hypothesis",
                pricing_evidence_classification="proposed_pricing_hypothesis",
                epistemic_type="assumption_or_hypothesis",
                confidence="high",
            )
        # proposed_pricing_hypothesis cannot attach evidence_backed_benchmark
        with pytest.raises(ValidationError, match="evidence_backed_benchmark"):
            GTMPricingStrategyItem(
                pricing_id="p2",
                revenue_model="SaaS",
                pricing_model="Monthly",
                rationale="Hypothesis",
                pricing_evidence_classification="proposed_pricing_hypothesis",
                evidence_backed_benchmark="$29/mo",
                evidence_refs=StrategicEvidenceRef(canonical_source_ids=["csrc_1"]),
                epistemic_type="assumption_or_hypothesis",
                confidence="low",
            )
        # observed_market_pricing requires evidence_backed + refs
        with pytest.raises(ValidationError, match="evidence_backed"):
            GTMPricingStrategyItem(
                pricing_id="p3",
                revenue_model="SaaS",
                pricing_model="Monthly",
                rationale="Observed",
                pricing_evidence_classification="observed_market_pricing",
                evidence_refs=StrategicEvidenceRef(canonical_source_ids=["csrc_1"]),
                epistemic_type="analytical_inference",
                reasoning_basis="Inferred",
                confidence="medium",
            )
        # derived_pricing_estimate cannot claim evidence_backed
        with pytest.raises(ValidationError, match="derived_pricing_estimate"):
            GTMPricingStrategyItem(
                pricing_id="p4",
                revenue_model="SaaS",
                pricing_model="Monthly",
                rationale="Derived",
                pricing_evidence_classification="derived_pricing_estimate",
                evidence_refs=StrategicEvidenceRef(canonical_source_ids=["csrc_1"]),
                epistemic_type="evidence_backed",
                confidence="medium",
            )

    def test_threshold_honesty_and_phase_invariants_enforced(self):
        # Numerical experiment threshold with not_set fails
        with pytest.raises(ValidationError, match="threshold_basis"):
            GTMValidationExperiment(
                experiment_id="e1",
                name="Test",
                experiment_type="landing_page_conversion_test",
                hypothesis_tested="H",
                method="M",
                target_audience="A",
                success_criteria=">= 15% convert",
                failure_criteria="Fail",
                primary_metric_name="Conv",
                threshold_basis="not_set",
                epistemic_type="assumption_or_hypothesis",
            )
        # Numerical metric target without target_basis fails
        with pytest.raises(ValidationError, match="target_basis"):
            GTMSuccessMetric(
                metric_id="m1",
                name="Conv",
                category="conversion",
                definition="Def",
                why_it_matters="Why",
                measurement_method="CRM",
                target_threshold=">= 12%",
                target_basis="not_set",
                epistemic_type="assumption_or_hypothesis",
            )
        # Contradictory launch phase actions vs excluded_activities fails
        with pytest.raises(ValidationError, match="contradictory"):
            GTMLaunchPhase(
                phase_id="p1",
                stage="pre_launch",
                phase="Phase 1",
                objective="Obj",
                actions=["Run paid social ads"],
                excluded_activities=["run paid social ads"],
                epistemic_type="assumption_or_hypothesis",
            )
        # Self-dependency fails
        with pytest.raises(ValidationError, match="depend on itself"):
            GTMLaunchPhase(
                phase_id="p1",
                stage="pre_launch",
                phase="Phase 1",
                objective="Obj",
                depends_on_phase_ids=["p1"],
                epistemic_type="assumption_or_hypothesis",
            )
        # Duplicate IDs and failed+completed status rejected on GTMStrategyResponse
        with pytest.raises(ValidationError, match="status='completed'"):
            GTMStrategyResponse(execution_status="failed", status="completed")


# ---------------------------------------------------------------------------
# 2. Deterministic Roadmap Ordering & Dependency Validation Tests
# ---------------------------------------------------------------------------


class TestGTMRoadmapAndOrdering:
    def test_order_launch_phases_topological_and_stage_deterministic(self):
        p_exp = GTMLaunchPhase(
            phase_id="p_expand",
            stage="expansion",
            phase="Regional Expansion",
            objective="Expand",
            depends_on_phase_ids=["p_adopt"],
            epistemic_type="assumption_or_hypothesis",
        )
        p_adopt = GTMLaunchPhase(
            phase_id="p_adopt",
            stage="early_adoption",
            phase="Early Adoption",
            objective="Grow",
            depends_on_phase_ids=["p_init"],
            epistemic_type="assumption_or_hypothesis",
        )
        p_init = GTMLaunchPhase(
            phase_id="p_init",
            stage="initial_launch",
            phase="Initial Pilot",
            objective="Pilot",
            depends_on_phase_ids=["p_pre"],
            epistemic_type="assumption_or_hypothesis",
        )
        p_pre = GTMLaunchPhase(
            phase_id="p_pre",
            stage="pre_launch",
            phase="Pre-Launch",
            objective="Prepare",
            depends_on_phase_ids=[],
            epistemic_type="assumption_or_hypothesis",
        )
        ord_a = order_launch_phases([p_exp, p_init, p_adopt, p_pre])
        ord_b = order_launch_phases([p_pre, p_adopt, p_exp, p_init])
        assert [p.phase_id for p in ord_a] == ["p_pre", "p_init", "p_adopt", "p_expand"]
        assert [p.phase_id for p in ord_a] == [p.phase_id for p in ord_b]

    def test_cyclic_unknown_and_contradictory_roadmap_phases_rejected_transparently(self):
        research_input = _full_research_input()
        payload = _valid_llm_payload(research_input)
        payload["launch_strategy"].extend(
            [
                {
                    "phase_id": "p_cyc_a",
                    "stage": "early_adoption",
                    "phase": "Cycle A",
                    "objective": "Cycle test A",
                    "depends_on_phase_ids": ["p_cyc_b"],
                    "epistemic_type": "assumption_or_hypothesis",
                },
                {
                    "phase_id": "p_cyc_b",
                    "stage": "early_adoption",
                    "phase": "Cycle B",
                    "objective": "Cycle test B",
                    "depends_on_phase_ids": ["p_cyc_a"],
                    "epistemic_type": "assumption_or_hypothesis",
                },
                {
                    "phase_id": "p_ghost_dep",
                    "stage": "expansion",
                    "phase": "Ghost Dep",
                    "objective": "Unknown dep test",
                    "depends_on_phase_ids": ["phase_nonexistent"],
                    "epistemic_type": "assumption_or_hypothesis",
                },
                {
                    "phase_id": "p_bad_met",
                    "stage": "expansion",
                    "phase": "Bad Metric Ref",
                    "objective": "Unknown metric test",
                    "relevant_metric_ids": ["met_nonexistent"],
                    "epistemic_type": "assumption_or_hypothesis",
                },
                {
                    "phase_id": "p_conflict_act",
                    "stage": "expansion",
                    "phase": "Contradictory Actions",
                    "objective": "Overlap test",
                    "actions": ["Launch paid ads"],
                    "excluded_activities": ["Launch paid ads"],
                    "epistemic_type": "assumption_or_hypothesis",
                },
            ]
        )
        gemini = _StubProvider("gemini", "gemini-2.5-flash", response_json=json.dumps(payload))
        resp = GTMStrategyAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, enable_fallback=False),
        ).run(research_input)

        assert [p.phase_id for p in resp.launch_strategy] == ["phase_1", "phase_2"]
        rejected_by_id = {r.item_id: r for r in resp.execution_metadata.rejected_items}
        assert "cyclic_phase_dependency" in rejected_by_id["p_cyc_a"].reason_codes
        assert "cyclic_phase_dependency" in rejected_by_id["p_cyc_b"].reason_codes
        assert "unknown_phase_dependency" in rejected_by_id["p_ghost_dep"].reason_codes
        assert "unknown_metric_reference" in rejected_by_id["p_bad_met"].reason_codes
        assert "schema_invariant_violation" in rejected_by_id["p_conflict_act"].reason_codes


# ---------------------------------------------------------------------------
# 3. Agent Execution Tests (DEMO, LIVE, Fallback, Partial, Missing, Conflicts)
# ---------------------------------------------------------------------------


class TestGTMStrategyAgentExecution:
    def test_prompt_loads_and_digest_preserves_ids(self):
        prompt = load_gtm_system_prompt(DEFAULT_GTM_PROMPT_PATH)
        assert "canonical_source_id" in prompt
        assert "observed_market_pricing" in prompt
        assert "proposed_pricing_hypothesis" in prompt
        assert "proposed_experimental_threshold" in prompt

        research_input = _full_research_input(include_pricing_fact=True)
        digest = build_gtm_research_digest(research_input)
        assert digest["startup_context"]["target_geography"] == "India"
        assert digest["startup_context"]["target_customer"] == "Independent retail shop owners"
        assert len(digest["canonical_sources"]) == len(
            research_input.aggregated_research.canonical_sources
        )
        assert len(digest["claims"]) == len(research_input.aggregated_research.claims)
        assert digest["research_coverage"]["usable_for_strategic_analysis"] is True

    def test_demo_mode_deterministic_grounded_and_never_calls_injected_llm(self):
        research_input = _full_research_input()
        mock_llm = MagicMock()
        agent = GTMStrategyAgent(mode="demo", llm_service=mock_llm)

        resp1 = agent.run(research_input)
        resp2 = agent.run(research_input)

        assert resp1.model_dump(mode="json") == resp2.model_dump(mode="json")
        mock_llm.generate_structured.assert_not_called()
        assert resp1.execution_status == "succeeded"
        assert resp1.execution_metadata.mode == "demo"
        assert resp1.execution_metadata.provider == "demo"
        assert resp1.execution_metadata.grounding_passed is True
        assert resp1.execution_metadata.rejected_items_count == 0
        assert len(resp1.acquisition_channels) >= 1
        assert len(resp1.pricing_hypotheses) >= 1
        assert len(resp1.launch_strategy) == 2
        assert any("illustrative GTM recommendations" in lim for lim in resp1.limitations)

    @pytest.mark.asyncio
    async def test_arun_matches_sync_run(self):
        research_input = _full_research_input()
        agent = GTMStrategyAgent(mode="demo")
        assert (await agent.arun(research_input)).model_dump(mode="json") == agent.run(
            research_input
        ).model_dump(mode="json")

    def test_live_mode_gemini_success_syncs_base_fields_and_orders_deterministically(self):
        research_input = _full_research_input(include_pricing_fact=True)
        payload = _valid_llm_payload(research_input)
        shuffled = copy.deepcopy(payload)
        shuffled["acquisition_channels"].reverse()
        shuffled["pricing_hypotheses"].reverse()
        shuffled["launch_strategy"].reverse()
        shuffled["customer_validation_strategy"].reverse()
        shuffled["success_metrics"].reverse()
        shuffled["risks_and_dependencies"].reverse()

        gemini_a = _StubProvider("gemini", "gemini-2.5-flash", response_json=json.dumps(payload))
        gemini_b = _StubProvider("gemini", "gemini-2.5-flash", response_json=json.dumps(shuffled))
        groq = _StubProvider("groq", "llama-3.3-70b", response_json="{}")

        resp_a = GTMStrategyAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini_a, fallback_provider=groq),
        ).run(research_input)
        resp_b = GTMStrategyAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini_b, fallback_provider=groq),
        ).run(research_input)

        assert resp_a.model_dump(mode="json") == resp_b.model_dump(mode="json")
        assert len(gemini_a.calls) == 1
        assert len(groq.calls) == 0
        assert gemini_a.calls[0]["response_schema"] is GTMStrategyLLMOutput
        assert resp_a.execution_status == "succeeded"
        assert resp_a.execution_metadata.provider == "gemini"
        assert resp_a.execution_metadata.grounding_passed is True
        # Deterministic ordering verified across every section
        assert [c.channel_id for c in resp_a.acquisition_channels] == ["chn_direct", "chn_partner"]
        assert [p.pricing_id for p in resp_a.pricing_hypotheses] == ["prc_obs_1", "prc_hyp_1"]
        assert [ph.phase_id for ph in resp_a.launch_strategy] == ["phase_1", "phase_2"]
        assert [e.experiment_id for e in resp_a.customer_validation_strategy] == [
            "gtm_exp_1",
            "gtm_exp_2",
        ]
        assert [m.metric_id for m in resp_a.success_metrics] == ["gtm_met_1", "gtm_met_2"]
        assert [r.item_id for r in resp_a.risks_and_dependencies] == ["gtm_risk_1", "gtm_risk_2"]
        # Base GTMStrategyOutput summary fields synced cleanly
        assert resp_a.positioning is not None
        assert len(resp_a.differentiation) == 1
        assert len(resp_a.target_customer_profile) == 1

    def test_live_mode_gemini_failure_and_timeout_trigger_groq_fallback(self):
        research_input = _full_research_input()
        payload = _valid_llm_payload(research_input)

        for err, expected_reason in (
            (GeminiUnavailableError("503"), "unavailable"),
            (GeminiTimeoutError("timeout"), "timeout"),
        ):
            gemini = _StubProvider("gemini", "gemini-2.5-flash", error=err)
            groq = _StubProvider("groq", "llama-3.3-70b", response_json=json.dumps(payload))
            resp = GTMStrategyAgent(
                mode="live",
                llm_service=LLMFallbackService(primary_provider=gemini, fallback_provider=groq),
            ).run(research_input)

            assert resp.execution_status == "succeeded"
            assert resp.execution_metadata.provider == "groq"
            assert resp.execution_metadata.fallback_used is True
            assert resp.execution_metadata.attempted_providers == ["gemini", "groq"]
            assert resp.execution_metadata.fallback_reason == expected_reason
            assert resp.execution_metadata.grounding_passed is True

    def test_no_usable_evidence_short_circuits_with_zero_llm_calls(self):
        empty_bundle = aggregate_research_outputs(
            agent1_status=AgentStatus.FAILED,
            agent1_output=None,
            agent2_status=AgentStatus.FAILED,
            agent2_output=None,
            agent3_status=AgentStatus.FAILED,
            agent3_output=None,
        )
        research_input = build_phase2_research_input(
            submission=_submission(),
            aggregated_research=empty_bundle,
        )
        gemini = _StubProvider("gemini", "g", response_json="{}")
        groq = _StubProvider("groq", "q", response_json="{}")
        resp = GTMStrategyAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, fallback_provider=groq),
        ).run(research_input)

        assert len(gemini.calls) == 0
        assert len(groq.calls) == 0
        assert resp.execution_status == "insufficient_evidence"
        assert resp.status == "insufficient_evidence"
        assert resp.execution_metadata.short_circuited is True
        assert resp.execution_metadata.short_circuit_reason == "no_usable_research_evidence"
        assert resp.execution_metadata.grounding_passed is True

    def test_partial_upstream_research_preserves_coverage_and_overrides_dishonest_domains(self):
        bundle = aggregate_research_outputs(
            agent1_status=AgentStatus.SUCCEEDED,
            agent1_output=_agent1_output(),
            agent2_status=AgentStatus.FAILED,
            agent2_output=_agent2_output(status=MarketAnalysisStatus.PARTIAL),
            agent3_status=AgentStatus.FAILED,
            agent3_output=None,
        )
        research_input = build_phase2_research_input(
            submission=_submission(),
            aggregated_research=bundle,
        )
        src_id = bundle.canonical_sources[0].canonical_source_id
        payload = {
            "status": "completed",
            "summary": "Partial GTM plan.",
            "confidence": "high",
            "market_entry_strategy": {
                "recommended_initial_market": "Local retail shops",
                "launch_geography": "India",
                "initial_customer_segment": "Independent retail shop owners",
                "market_entry_approach": "Direct pilot",
                "entry_rationale": "Grounded in available Phase 1 sources.",
                "epistemic_type": "strategic_recommendation",
                "evidence_refs": {"canonical_source_ids": [src_id]},
                "supporting_assumptions": ["Pilot is achievable."],
                "confidence": "low",
            },
            "available_research_domains": [
                "idea_research",
                "market_analysis",
                "competitor_analysis",
            ],
            "missing_research_domains": [],
        }
        gemini = _StubProvider("gemini", "g", response_json=json.dumps(payload))
        resp = GTMStrategyAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, enable_fallback=False),
        ).run(research_input)

        assert resp.execution_status == "succeeded"
        assert resp.status == "partial"
        assert resp.confidence == "medium"
        assert "competitor_analysis" in resp.missing_research_domains
        assert "competitor_analysis" not in resp.available_research_domains
        assert any("competitor_analysis" in lim for lim in resp.limitations)

    def test_missing_geography_and_customer_disclosed_and_fabricated_geography_rejected(self):
        research_input = _full_research_input(target_geography="", target_customer=None)
        digest = build_gtm_research_digest(research_input)
        assert digest["startup_context"]["target_geography"] == "unspecified"
        assert digest["startup_context"]["target_customer"] == "unspecified"

        demo_resp = GTMStrategyAgent(mode="demo").run(research_input)
        assert demo_resp.market_entry_strategy is not None
        assert demo_resp.market_entry_strategy.launch_geography is None
        assert demo_resp.market_entry_strategy.initial_customer_segment is None
        assert any("Target geography was not provided" in m for m in demo_resp.missing_information)
        assert any("Target customer segment" in m for m in demo_resp.missing_information)

        # LIVE LLM fabricating launch_geography when input geography is missing is rejected
        payload = _valid_llm_payload(research_input)
        payload["market_entry_strategy"]["launch_geography"] = "United States"
        gemini = _StubProvider("gemini", "g", response_json=json.dumps(payload))
        live_resp = GTMStrategyAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, enable_fallback=False),
        ).run(research_input)

        assert live_resp.market_entry_strategy is None
        rejected_by_id = {r.item_id: r for r in live_resp.execution_metadata.rejected_items}
        assert "unsupported_launch_geography" in (
            rejected_by_id["market_entry_strategy"].reason_codes
        )

    def test_conflicting_pricing_evidence_preserved_and_blocks_high_confidence(self):
        research_input = _full_research_input(include_pricing_conflict=True)
        assert research_input.readiness.unresolved_conflicts_count == 1
        digest = build_gtm_research_digest(research_input)
        assert len(digest["conflicting_evidence"]) >= 1
        assert digest["conflicting_evidence"][0]["resolution_status"] == "unresolved"
        assert len(digest["conflicting_evidence"][0]["positions"]) == 2

        payload = _valid_llm_payload(research_input)
        payload["status"] = "completed"
        payload["confidence"] = "high"
        payload["limitations"] = []
        gemini = _StubProvider("gemini", "g", response_json=json.dumps(payload))
        resp = GTMStrategyAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, enable_fallback=False),
        ).run(research_input)

        assert resp.status == "partial"
        assert resp.confidence == "low"
        assert any("unresolved numeric research conflict" in lim for lim in resp.limitations)


# ---------------------------------------------------------------------------
# 4. Grounding, Pricing Benchmarks, Cross-References & Epistemic Guards
# ---------------------------------------------------------------------------


class TestGTMGroundingAndCrossReferences:
    def test_pricing_benchmark_grounding_valid_and_invalid_cases(self):
        research_input = _full_research_input(include_pricing_fact=True)
        bundle = research_input.aggregated_research
        gap_claim = next(c for c in bundle.claims if c.epistemic_type == "inference")

        payload = _valid_llm_payload(research_input)
        # Valid observed_market_pricing (prc_obs_1) is already included; add invalid ones:
        payload["pricing_hypotheses"].extend(
            [
                {
                    "pricing_id": "prc_bad_obs_inference",
                    "revenue_model": "SaaS",
                    "pricing_model": "Fake observed pricing",
                    "rationale": "Cites only an inference claim + its backing source.",
                    "pricing_evidence_classification": "observed_market_pricing",
                    "evidence_backed_benchmark": "$50/month",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {
                        "canonical_source_ids": list(gap_claim.canonical_source_ids),
                        "claim_ids": [gap_claim.claim_id],
                    },
                    "confidence": "medium",
                },
                {
                    "pricing_id": "prc_bad_validated",
                    "revenue_model": "SaaS",
                    "pricing_model": "Fake experimentally validated pricing",
                    "rationale": "Claims validated pricing using inference claim.",
                    "pricing_evidence_classification": "experimentally_validated_pricing",
                    "epistemic_type": "analytical_inference",
                    "reasoning_basis": "Inferred only.",
                    "evidence_refs": {
                        "canonical_source_ids": list(gap_claim.canonical_source_ids),
                        "claim_ids": [gap_claim.claim_id],
                    },
                    "confidence": "medium",
                },
                {
                    "pricing_id": "prc_bad_exp_ref",
                    "revenue_model": "SaaS",
                    "pricing_model": "Bad exp ref pricing",
                    "rationale": "References unknown experiment.",
                    "pricing_evidence_classification": "proposed_pricing_hypothesis",
                    "related_experiment_ids": ["exp_does_not_exist"],
                    "epistemic_type": "assumption_or_hypothesis",
                    "confidence": "low",
                },
            ]
        )
        gemini = _StubProvider("gemini", "g", response_json=json.dumps(payload))
        resp = GTMStrategyAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, enable_fallback=False),
        ).run(research_input)

        kept_pricing_ids = [p.pricing_id for p in resp.pricing_hypotheses]
        assert kept_pricing_ids == ["prc_obs_1", "prc_hyp_1"]
        rejected_by_id = {r.item_id: r for r in resp.execution_metadata.rejected_items}
        assert "unsupported_pricing_benchmark" in (
            rejected_by_id["prc_bad_obs_inference"].reason_codes
        )
        assert "epistemic_upgrade_violation" in (
            rejected_by_id["prc_bad_obs_inference"].reason_codes
        )
        assert "unsupported_pricing_benchmark" in rejected_by_id["prc_bad_validated"].reason_codes
        assert "unknown_experiment_reference" in rejected_by_id["prc_bad_exp_ref"].reason_codes

    def test_channel_experiment_metric_references_and_benchmark_thresholds_validated(self):
        research_input = _full_research_input()
        bundle = research_input.aggregated_research
        gap_claim = next(c for c in bundle.claims if c.epistemic_type == "inference")
        payload = _valid_llm_payload(research_input)

        # Invalid experiment claiming evidence_backed_benchmark with only inference evidence
        payload["customer_validation_strategy"].append(
            {
                "experiment_id": "gtm_exp_bad_bench",
                "name": "Unsupported benchmark experiment",
                "experiment_type": "channel_smoke_test",
                "hypothesis_tested": "H",
                "method": "M",
                "target_audience": "Retailers",
                "success_criteria": ">= 35% click-through rate",
                "failure_criteria": "Low CTR",
                "primary_metric_name": "CTR",
                "threshold_basis": "evidence_backed_benchmark",
                "epistemic_type": "analytical_inference",
                "reasoning_basis": "Inferred",
                "evidence_refs": {
                    "canonical_source_ids": list(gap_claim.canonical_source_ids),
                    "claim_ids": [gap_claim.claim_id],
                },
                "confidence": "low",
            }
        )
        # Metric referencing unknown experiment and metric with unsupported numerical benchmark
        payload["success_metrics"].extend(
            [
                {
                    "metric_id": "gtm_met_bad_exp",
                    "name": "Orphan metric",
                    "category": "cac",
                    "definition": "CAC",
                    "why_it_matters": "Tracks acquisition cost",
                    "measurement_method": "Spend / users",
                    "related_experiment_id": "gtm_exp_bad_bench",
                    "target_threshold": None,
                    "target_basis": "not_set",
                    "epistemic_type": "assumption_or_hypothesis",
                    "confidence": "low",
                },
                {
                    "metric_id": "gtm_met_bad_bench",
                    "name": "Fake benchmark metric",
                    "category": "retention",
                    "definition": "30-day retention",
                    "why_it_matters": "Measures stickiness",
                    "measurement_method": "Cohort log",
                    "related_experiment_id": "gtm_exp_1",
                    "target_threshold": ">= 60% 30-day retention",
                    "target_basis": "evidence_backed_benchmark",
                    "epistemic_type": "analytical_inference",
                    "reasoning_basis": "Inferred",
                    "evidence_refs": {
                        "canonical_source_ids": list(gap_claim.canonical_source_ids),
                        "claim_ids": [gap_claim.claim_id],
                    },
                    "confidence": "low",
                },
            ]
        )
        # Channel referencing unknown experiment
        payload["acquisition_channels"].append(
            {
                "channel_id": "chn_bad_exp",
                "channel": "Paid search ads",
                "rationale": "Capture intent",
                "expected_fit": "Unknown",
                "target_customer_reach": "Searchers",
                "related_experiment_ids": ["gtm_exp_nonexistent"],
                "epistemic_type": "assumption_or_hypothesis",
                "confidence": "low",
            }
        )

        gemini = _StubProvider("gemini", "g", response_json=json.dumps(payload))
        resp = GTMStrategyAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, enable_fallback=False),
        ).run(research_input)

        rejected_by_id = {r.item_id: r for r in resp.execution_metadata.rejected_items}
        assert "unsupported_numerical_benchmark" in (
            rejected_by_id["gtm_exp_bad_bench"].reason_codes
        )
        assert "unknown_experiment_reference" in rejected_by_id["gtm_met_bad_exp"].reason_codes
        assert "unsupported_numerical_benchmark" in (
            rejected_by_id["gtm_met_bad_bench"].reason_codes
        )
        assert "unknown_experiment_reference" in rejected_by_id["chn_bad_exp"].reason_codes

    def test_unknown_ids_epistemic_bypasses_and_all_rejected_failure_mode(self):
        research_input = _full_research_input()
        bundle = research_input.aggregated_research
        gap_claim = next(c for c in bundle.claims if c.epistemic_type == "inference")
        derived_claim = next(c for c in bundle.claims if c.epistemic_type == "derived_estimate")

        # 1. Partial rejection: unknown source/claim IDs + co-cited non-direct bypasses
        payload = _valid_llm_payload(research_input)
        payload["risks_and_dependencies"].extend(
            [
                {
                    "item_id": "r_unknown_id",
                    "category": "operational_dependency",
                    "title": "Fabricated source risk",
                    "statement": "Cites nonexistent source and claim IDs.",
                    "severity_or_criticality": "high",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {
                        "canonical_source_ids": ["csrc_fake_999"],
                        "claim_ids": ["clm_fake_999"],
                    },
                    "confidence": "high",
                },
                {
                    "item_id": "r_cocited_inference",
                    "category": "competitive_positioning",
                    "title": "Co-cited inference upgrade",
                    "statement": "Upgrades Phase 1 inference + its backing source to fact.",
                    "severity_or_criticality": "high",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {
                        "canonical_source_ids": list(gap_claim.canonical_source_ids),
                        "claim_ids": [gap_claim.claim_id],
                    },
                    "confidence": "medium",
                },
                {
                    "item_id": "r_cocited_derived",
                    "category": "pricing_monetization",
                    "title": "Co-cited derived estimate upgrade",
                    "statement": "Upgrades Phase 1 derived_estimate + its backing source to fact.",
                    "severity_or_criticality": "medium",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {
                        "canonical_source_ids": list(derived_claim.canonical_source_ids),
                        "claim_ids": [derived_claim.claim_id],
                    },
                    "confidence": "medium",
                },
                {
                    "item_id": "r_mixed_nondirect",
                    "category": "competitive_positioning",
                    "title": "Mixed inference + derived upgrade",
                    "statement": "Mixes inference and derived_estimate as evidence_backed.",
                    "severity_or_criticality": "medium",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {
                        "canonical_source_ids": list(
                            dict.fromkeys(
                                [
                                    *gap_claim.canonical_source_ids,
                                    *derived_claim.canonical_source_ids,
                                ]
                            )
                        ),
                        "claim_ids": [gap_claim.claim_id, derived_claim.claim_id],
                    },
                    "confidence": "medium",
                },
            ]
        )
        gemini = _StubProvider("gemini", "g", response_json=json.dumps(payload))
        resp = GTMStrategyAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, enable_fallback=False),
        ).run(research_input)

        assert resp.execution_status == "partial"
        assert resp.status == "partial"
        assert resp.execution_metadata.grounding_passed is False
        assert (
            resp.execution_metadata.grounding_error_count
            + resp.execution_metadata.grounding_warning_count
            == len(resp.execution_metadata.grounding_issues)
        )
        rejected_by_id = {r.item_id: r for r in resp.execution_metadata.rejected_items}
        assert "unknown_canonical_source_id" in rejected_by_id["r_unknown_id"].reason_codes
        assert "unknown_claim_id" in rejected_by_id["r_unknown_id"].reason_codes
        assert "epistemic_upgrade_violation" in rejected_by_id["r_cocited_inference"].reason_codes
        assert "derived_or_synthesis_cited_as_direct_evidence" in (
            rejected_by_id["r_cocited_derived"].reason_codes
        )
        assert "epistemic_upgrade_violation" in rejected_by_id["r_mixed_nondirect"].reason_codes

        # 2. All-rejected -> execution_status='failed', error_code='grounding_validation_failed'
        all_bad_payload = {
            "status": "completed",
            "summary": "All items have fabricated IDs.",
            "confidence": "high",
            "acquisition_channels": [
                {
                    "channel_id": "chn_bad",
                    "channel": "Fake channel",
                    "rationale": "Bad ID",
                    "expected_fit": "High",
                    "target_customer_reach": "Everyone",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {"canonical_source_ids": ["csrc_does_not_exist"]},
                    "confidence": "high",
                }
            ],
        }
        resp_all_bad = GTMStrategyAgent(
            mode="live",
            llm_service=LLMFallbackService(
                primary_provider=_StubProvider(
                    "gemini",
                    "g",
                    response_json=json.dumps(all_bad_payload),
                ),
                enable_fallback=False,
            ),
        ).run(research_input)
        assert resp_all_bad.execution_status == "failed"
        assert resp_all_bad.status == "unavailable"
        assert resp_all_bad.execution_metadata.error_code == "grounding_validation_failed"
        assert resp_all_bad.execution_metadata.rejected_items_count == 1


# ---------------------------------------------------------------------------
# 5. Error Handling & Architectural Isolation Tests
# ---------------------------------------------------------------------------


class TestGTMErrorHandlingAndIsolation:
    def test_error_handling_matrix(self):
        research_input = _full_research_input()

        # Invalid/None research_input
        resp_none = GTMStrategyAgent(mode="demo").run(None)
        assert resp_none.execution_status == "failed"
        assert resp_none.execution_metadata.error_code == "invalid_research_input"

        # Invalid mode rejected at init
        with pytest.raises(ValueError, match="Unsupported GTMStrategyAgent mode"):
            GTMStrategyAgent(mode="invalid")  # type: ignore[arg-type]

        # Both providers timeout -> llm_timeout
        resp_to = GTMStrategyAgent(
            mode="live",
            llm_service=LLMFallbackService(
                primary_provider=_StubProvider("gemini", "g", error=GeminiTimeoutError("to")),
                fallback_provider=_StubProvider("groq", "q", error=GroqTimeoutError("to")),
            ),
        ).run(research_input)
        assert resp_to.execution_status == "failed"
        assert resp_to.status == "unavailable"
        assert resp_to.execution_metadata.error_code == "llm_timeout"

        # Single provider timeout -> llm_timeout
        resp_single_to = GTMStrategyAgent(
            mode="live",
            llm_service=LLMFallbackService(
                primary_provider=_StubProvider("gemini", "g", error=GeminiTimeoutError("to")),
                enable_fallback=False,
            ),
        ).run(research_input)
        assert resp_single_to.execution_metadata.error_code == "llm_timeout"

        # Both providers unavailable -> llm_provider_failed
        resp_un = GTMStrategyAgent(
            mode="live",
            llm_service=LLMFallbackService(
                primary_provider=_StubProvider("gemini", "g", error=GeminiUnavailableError("503")),
                fallback_provider=_StubProvider("groq", "q", error=GroqUnavailableError("503")),
            ),
        ).run(research_input)
        assert resp_un.execution_status == "failed"
        assert resp_un.execution_metadata.error_code == "llm_provider_failed"

        # Malformed JSON -> invalid_llm_output
        resp_bad_json = GTMStrategyAgent(
            mode="live",
            llm_service=LLMFallbackService(
                primary_provider=_StubProvider("gemini", "g", response_json="{broken json"),
                fallback_provider=_StubProvider("groq", "q", response_json="still broken"),
            ),
        ).run(research_input)
        assert resp_bad_json.execution_status == "failed"
        assert resp_bad_json.execution_metadata.error_code == "invalid_llm_output"

        # Schema-invalid JSON -> invalid_llm_output
        bad_schema = json.dumps({"launch_strategy": [{"phase_id": "p1", "stage": "bogus"}]})
        resp_bad_schema = GTMStrategyAgent(
            mode="live",
            llm_service=LLMFallbackService(
                primary_provider=_StubProvider("gemini", "g", response_json=bad_schema),
                fallback_provider=_StubProvider("groq", "q", response_json=bad_schema),
            ),
        ).run(research_input)
        assert resp_bad_schema.execution_status == "failed"
        assert resp_bad_schema.execution_metadata.error_code == "invalid_llm_output"

        # Unexpected exception -> unexpected_error
        broken_llm = MagicMock()
        broken_llm.generate_structured.side_effect = RuntimeError("boom")
        resp_unexpected = GTMStrategyAgent(mode="live", llm_service=broken_llm).run(research_input)
        assert resp_unexpected.execution_status == "failed"
        assert resp_unexpected.execution_metadata.error_code == "unexpected_error"

        # validate_raw_strategic_output rejects malformed raw GTM dict
        parsed, report = validate_raw_strategic_output(
            {"execution_status": "failed", "status": "completed"},
            GTMStrategyResponse,
            research_input,
        )
        assert parsed is None
        assert report.is_valid is False

    def test_no_web_search_or_sibling_agent_dependencies(self):
        with pytest.raises(TypeError):
            GTMStrategyAgent(mode="demo", search_provider=MagicMock())  # type: ignore[call-arg]

        agent_path = (
            Path(__file__).resolve().parents[2]
            / "app"
            / "agents"
            / "gtm_strategy"
            / "agent.py"
        )
        tree = ast.parse(agent_path.read_text(encoding="utf-8"))
        imported_modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_modules.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.add(node.module)

        forbidden_fragments = (
            "tavily",
            "providers.search",
            "web_search",
            "market_analysis",
            "competitor_analysis",
            "swot_risk",
            "mvp_recommendation",
        )
        for mod in imported_modules:
            for frag in forbidden_fragments:
                assert frag not in mod, f"GTMStrategyAgent must not import {mod!r}"
