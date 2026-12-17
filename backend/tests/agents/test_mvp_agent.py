"""Comprehensive offline tests for the Phase 2 MVP Recommendation Agent.

Covers:
- Schema invariants (problem-solution, early adopter, features, scope, experiments,
  metrics, dependencies, unique IDs, target-basis honesty)
- DEMO and LIVE execution via `LLMFallbackService` (Gemini primary -> Groq fallback)
- Deterministic dependency-respecting feature prioritization and roadmap ordering
- Strict evidence grounding (source/claim IDs, co-cited epistemic upgrade guards,
  unsupported numerical benchmark rejection, rejected-item diagnostics)
- Partial research, conflicting evidence, missing geography/customer, and error handling
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, ValidationError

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
from app.agents.mvp_recommendation import (
    DEFAULT_MVP_PROMPT_PATH,
    MVP_PRIORITIZATION_METHODOLOGY,
    EarlyAdopterProfile,
    MVPDependencyItem,
    MVPFeatureSpec,
    MVPRecommendationAgent,
    MVPRecommendationLLMOutput,
    MVPRecommendationResponse,
    MVPScopePlan,
    MVPSuccessMetric,
    MVPValidationExperiment,
    ProblemSolutionDefinition,
    StrategicEvidenceRef,
    build_mvp_research_digest,
    load_mvp_system_prompt,
    prioritize_features,
)
from app.agents.orchestrator.schemas import AgentStatus, StartupSubmission
from app.graph.aggregator import aggregate_research_outputs
from app.graph.contracts import SharedInputContext
from app.graph.grounding import build_phase2_research_input, validate_raw_strategic_output
from app.graph.phase2_contracts import MVPRecommendationOutput, Phase2ResearchInput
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
        run_id="run-mvp-4d-001",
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
    include_conflict: bool = False,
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
    if include_conflict:
        fact2 = ExtractedNumericFact(
            metric_type=NumericMetricType.MARKET_SIZE,
            value=10.5,
            normalized_value=10_500_000_000.0,
            unit="billion",
            currency="USD",
            geography="India",
            year=2025,
            raw_excerpt="India retail software market reached $10.5 billion in 2025.",
        )
        ev2 = MarketEvidenceItem(
            source_id="SRC002",
            title="Alternative Retail Tech Outlook",
            url="https://marketoutlook.example/india-retail-2025",
            publisher="MarketOutlook",
            published_date="2025-03-01",
            claim="India retail software market reached $10.5 billion in 2025.",
            numeric_facts=[fact2],
            currency="USD",
            unit="billion",
            geography="India",
            reporting_period="2025",
            evidence_type=EvidenceType.INDUSTRY_ESTIMATE,
            reliability=EvidenceReliability.SECONDARY_RESEARCH,
            reliability_note="Secondary research report.",
            matched_queries=["India retail software market size 2025"],
            matched_categories=[MarketQueryCategory.TARGET_COUNTRY_MARKET_SIZE],
        )
        evidence_items.append(ev2)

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
    inf_claim = EvidenceClaim(
        field="weakness",
        text="May lack AI demand forecasting tailored to micro-retailers.",
        claim_type="inference",
        source_ids=["src_vyapar_001"],
        source_excerpts=[ex],
        inference_basis="Excerpt highlights billing/inventory without AI forecasting.",
    )
    profile = CompetitorProfile(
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
        claims=[id_claim, off_claim, inf_claim],
        evidence_quality="single_source",
    )
    return CompetitorReport(
        idea="AI inventory forecasting app",
        competitors=[profile],
        summary="Vyapar is a direct competitor in India.",
        search_queries_used=["retail inventory competitors India"],
        sources=[src],
        evidence_status="partial",
        search_status=CompetitorSearchStatus.SUCCEEDED,
    )


def _full_research_input(
    *,
    include_conflict: bool = False,
    target_customer: str | None = "Independent retail shop owners",
) -> Phase2ResearchInput:
    bundle = aggregate_research_outputs(
        agent1_status=AgentStatus.SUCCEEDED,
        agent1_output=_agent1_output(),
        agent2_status=AgentStatus.SUCCEEDED,
        agent2_output=_agent2_output(include_conflict=include_conflict),
        agent3_status=AgentStatus.SUCCEEDED,
        agent3_output=_agent3_output(),
    )
    return build_phase2_research_input(
        submission=_submission(target_customer=target_customer),
        aggregated_research=bundle,
    )


class _StubProvider:
    """Deterministic in-memory StructuredLLMProvider stub."""

    def __init__(
        self,
        name: str,
        model: str,
        *,
        response_json: str | None = None,
        error: Exception | None = None,
    ) -> None:
        self.provider_name = name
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
    a1_csrc = bundle.canonical_source_id_by_origin["agent1:ev_a1_0001"]
    a2_csrc = bundle.canonical_source_id_by_origin["agent2:SRC001"]
    a3_csrc = bundle.canonical_source_id_by_origin["agent3:src_vyapar_001"]
    fact_claim = next(c for c in bundle.claims if c.epistemic_type == "extracted_fact")
    a3_claim = next(c for c in bundle.claims if c.epistemic_type == "source_attributed")

    return {
        "status": "partial",
        "summary": "Minimal reorder-alert MVP for independent Indian retail shops.",
        "confidence": "medium",
        "problem_solution": {
            "problem_statement": (
                "Independent retail shops rely on manual stock tracking, causing stockouts."
            ),
            "target_user_segment": "Independent retail shop owners in India",
            "existing_alternatives": [
                "Manual paper notebooks",
                "Vyapar billing and inventory software",
            ],
            "proposed_solution": (
                "Lightweight CSV/billing import with weekly low-stock reorder alerts for top SKUs."
            ),
            "solution_rationale": (
                "Tests whether automated reorder timing reduces stockouts without "
                "forcing ERP migration."
            ),
            "validation_status": "partially_evidenced",
            "epistemic_type": "strategic_recommendation",
            "evidence_refs": {
                "canonical_source_ids": [a1_csrc, a3_csrc],
                "claim_ids": [a3_claim.claim_id],
            },
            "supporting_assumptions": [
                "Shopkeepers can export or share weekly sales logs from mobile billing apps."
            ],
            "unresolved_questions": ["Store owner willingness to pay for add-on alerts"],
            "confidence": "low",
        },
        "early_adopter_profile": {
            "segment_name": "Mobile-billing independent grocery and general stores in India",
            "user_characteristics": [
                "Already use a mobile billing app such as Vyapar for daily invoicing."
            ],
            "unmet_need": "Automated low-stock reorder reminders without manual stock counting.",
            "why_target_first": "Existing digital billing logs remove cold-start data entry.",
            "adoption_barriers": ["Skepticism toward adding a second tool alongside Vyapar."],
            "epistemic_type": "analytical_inference",
            "evidence_refs": {"canonical_source_ids": [a1_csrc, a3_csrc]},
            "reasoning_basis": (
                "Agent 1 notes mobile billing adoption and Agent 3 shows Vyapar "
                "billing/inventory use."
            ),
            "confidence": "low",
        },
        # Intentionally returned in unsorted order so Python prioritization must reorder them!
        "core_features": [
            {
                "feature_id": "feat_erp",
                "name": "Full multi-warehouse GST accounting suite",
                "description": "Complete accounting, tax filing, and multi-warehouse ERP.",
                "user_problem_addressed": "Enterprise finance management outside core MVP.",
                "priority": "deferred",
                "rationale": "Explicitly excluded; incumbents already cover GST billing.",
                "value_proposition_necessity": "non_essential",
                "hypothesis_test_importance": "low",
                "implementation_complexity": "high",
                "depends_on_feature_ids": ["feat_alert"],
                "epistemic_type": "strategic_recommendation",
                "evidence_refs": {"canonical_source_ids": [a3_csrc]},
                "supporting_assumptions": ["Rebuilding GST billing delays core validation."],
                "confidence": "low",
            },
            {
                "feature_id": "feat_alert",
                "name": "Weekly low-stock reorder alert engine",
                "description": "Flags top-20 fast-moving SKUs projected to stock out.",
                "user_problem_addressed": "Prevents unexpected stockouts of top-selling items.",
                "priority": "must_have",
                "rationale": "Core value proposition to validate with early adopters.",
                "value_proposition_necessity": "essential",
                "hypothesis_test_importance": "primary",
                "implementation_complexity": "medium",
                "depends_on_feature_ids": ["feat_import"],
                "epistemic_type": "strategic_recommendation",
                "evidence_refs": {
                    "canonical_source_ids": [a2_csrc],
                    "claim_ids": [fact_claim.claim_id],
                },
                "supporting_assumptions": ["Top-20 SKUs cause most lost-sales stockouts."],
                "confidence": "low",
            },
            {
                "feature_id": "feat_import",
                "name": "Billing CSV / ledger upload",
                "description": "Imports weekly SKU sales summaries from existing billing apps.",
                "user_problem_addressed": "Eliminates manual re-entry of daily store sales.",
                "priority": "must_have",
                "rationale": "Required data prerequisite before reorder alerts can run.",
                "value_proposition_necessity": "essential",
                "hypothesis_test_importance": "primary",
                "implementation_complexity": "low",
                "depends_on_feature_ids": [],
                "epistemic_type": "strategic_recommendation",
                "evidence_refs": {"canonical_source_ids": [a1_csrc, a3_csrc]},
                "supporting_assumptions": ["Billing apps allow CSV/PDF export."],
                "confidence": "low",
            },
            {
                "feature_id": "feat_digest",
                "name": "WhatsApp reorder summary message",
                "description": "Sends weekly low-stock list over WhatsApp.",
                "user_problem_addressed": "Delivers alerts where shopkeepers already communicate.",
                "priority": "should_have",
                "rationale": "Useful delivery channel once forecast accuracy is validated.",
                "value_proposition_necessity": "high",
                "hypothesis_test_importance": "secondary",
                "implementation_complexity": "low",
                "depends_on_feature_ids": ["feat_alert"],
                "epistemic_type": "assumption_or_hypothesis",
                "uncertainty_note": "Assumes shopkeepers prefer WhatsApp over in-app alerts.",
                "confidence": "low",
            },
        ],
        "mvp_scope": {
            "mvp_objective": (
                "Validate whether mobile-billing shopkeepers act on weekly low-stock alerts."
            ),
            "core_user_journey": [
                "Shopkeeper uploads weekly billing summary (feat_import).",
                "MVP computes low-stock reorder list (feat_alert).",
                "Shopkeeper confirms which items were reordered.",
            ],
            "in_scope": ["Weekly CSV upload", "Top-20 SKU reorder alert list"],
            "out_of_scope": ["Full GST accounting", "Automated supplier payments"],
            "minimum_implementation_boundaries": [
                "Single-store scope with up to 15 pilot shops."
            ],
            "critical_dependencies": ["Clean weekly SKU-level sales exports from pilot shops."],
            "explicit_non_goals": ["Replacing Vyapar as the shop's GST billing tool"],
            "scope_rationale": "Validates forecasting value with minimal engineering overhead.",
            "epistemic_type": "strategic_recommendation",
            "evidence_refs": {"canonical_source_ids": [a3_csrc]},
            "supporting_assumptions": ["Companion workflow lowers adoption barrier."],
            "confidence": "low",
        },
        "validation_experiments": [
            {
                "experiment_id": "exp_1",
                "name": "4-week concierge reorder pilot with 15 shops",
                "experiment_type": "concierge_mvp",
                "hypothesis_tested": (
                    "Shopkeepers will share weekly billing exports and reorder based on alerts."
                ),
                "what_is_tested": "Data-sharing willingness and real reorder action rate.",
                "method": (
                    "Collect weekly billing exports from 15 shops and deliver reorder alerts."
                ),
                "target_audience": "Independent retail shop owners already using mobile billing",
                "required_resources": ["CSV parser script", "Founder onboarding support"],
                "success_criteria": (
                    "Proposed threshold: >= 60% of pilot shops act on alerts across 3+ weeks."
                ),
                "failure_criteria": (
                    "Fewer than 25% of shops share weekly exports or trust alert quantities."
                ),
                "primary_metric_name": "Weekly alert-driven reorder rate",
                "epistemic_type": "strategic_recommendation",
                "evidence_refs": {"canonical_source_ids": [a1_csrc]},
                "supporting_assumptions": ["15 local shops can be onboarded directly."],
                "confidence": "low",
            }
        ],
        "success_metrics": [
            {
                "metric_id": "met_1",
                "name": "Weekly alert-driven reorder rate",
                "category": "product_usage",
                "definition": (
                    "Share of weekly reorder alerts converted into actual restock orders."
                ),
                "why_it_matters": "Measures whether forecasts drive real purchasing behavior.",
                "measurement_method": "Weekly pilot check-in comparing alerts vs restock invoices.",
                "related_experiment_id": "exp_1",
                "target_threshold": "Proposed experimental threshold: >= 50% (requires validation)",
                "target_basis": "proposed_experimental_threshold",
                "epistemic_type": "assumption_or_hypothesis",
                "uncertainty_note": "Experimental threshold; no industry benchmark retrieved.",
                "confidence": "low",
            }
        ],
        "dependencies": [
            {
                "dependency_id": "dep_1",
                "category": "data_availability",
                "title": "Consistent SKU naming in store billing exports",
                "statement": "Accurate reorder forecasts depend on consistent SKU sales logs.",
                "criticality": "blocking",
                "mitigation_or_workaround": "Manually normalize top-20 SKUs during pilot.",
                "epistemic_type": "assumption_or_hypothesis",
                "validation_method": "Inspect billing exports from 5 shops before coding.",
                "confidence": "low",
            }
        ],
        "assumptions": [
            {
                "statement": "Shops export SKU-level sales weekly.",
                "validation_method": "Audit 5 shopkeepers' billing software exports.",
            }
        ],
        "missing_information": ["Retailer willingness to pay"],
        "limitations": ["Competitor evidence is limited to one retrieved source."],
        "available_research_domains": [
            "idea_research",
            "market_analysis",
            "competitor_analysis",
        ],
        "missing_research_domains": [],
    }


# ---------------------------------------------------------------------------
# 1. Schema Tests
# ---------------------------------------------------------------------------


class TestMVPSchemas:
    def test_valid_mvp_response_subclasses_phase2_contract(self):
        ps = ProblemSolutionDefinition(
            problem_statement="Manual stock tracking causes stockouts.",
            target_user_segment="Independent retail shops",
            proposed_solution="Weekly low-stock reorder alerts.",
            solution_rationale="Directly reduces manual stock-check effort.",
            epistemic_type="strategic_recommendation",
            evidence_refs=StrategicEvidenceRef(canonical_source_ids=["csrc_1"]),
            confidence="low",
        )
        ea = EarlyAdopterProfile(
            segment_name="Mobile-billing shops",
            unmet_need="Automated reorder reminders.",
            why_target_first="Already have digital sales exports.",
            epistemic_type="assumption_or_hypothesis",
            confidence="low",
        )
        feat = MVPFeatureSpec(
            feature_id="feat_1",
            name="CSV upload",
            description="Import weekly sales.",
            user_problem_addressed="Eliminates manual data entry.",
            priority="optional",  # type: ignore[arg-type]  # Alias normalized to could_have!
            rationale="Alias compatibility test.",
            epistemic_type="assumption_or_hypothesis",
            confidence="low",
        )
        assert feat.priority == "could_have"

        exp = MVPValidationExperiment(
            experiment_id="exp_1",
            name="Concierge pilot",
            experiment_type="concierge_mvp",
            hypothesis_tested="Shops act on alerts.",
            what_is_tested="Reorder adoption.",
            method="Run manual pilot with 10 shops.",
            success_criteria="6/10 shops act on alerts.",
            failure_criteria="Fewer than 2 shops act.",
            primary_metric_name="Reorder action rate",
            epistemic_type="assumption_or_hypothesis",
            confidence="low",
        )
        met = MVPSuccessMetric(
            metric_id="met_1",
            name="Reorder action rate",
            category="product_usage",
            definition="Share of alerts acted upon.",
            why_it_matters="Tests core value.",
            measurement_method="Pilot invoice check.",
            related_experiment_id="exp_1",
            target_threshold=">= 50% (experimental hypothesis)",
            target_basis="proposed_experimental_threshold",
            epistemic_type="assumption_or_hypothesis",
            confidence="low",
        )
        dep = MVPDependencyItem(
            dependency_id="dep_1",
            category="data_availability",
            title="SKU export format",
            statement="Requires readable SKU logs.",
            epistemic_type="assumption_or_hypothesis",
            confidence="low",
        )
        ordered, roadmap = prioritize_features([feat])
        resp = MVPRecommendationResponse(
            execution_status="succeeded",
            status="partial",
            summary="Validated MVP.",
            confidence="low",
            problem_solution=ps,
            early_adopter_profile=ea,
            core_features=ordered,
            prioritized_roadmap=roadmap,
            validation_experiments=[exp],
            success_metrics=[met],
            dependencies=[dep],
        )
        assert isinstance(resp, MVPRecommendationOutput)
        assert len(resp.could_have_features) == 1
        assert resp.execution_metadata.prioritization_methodology == MVP_PRIORITIZATION_METHODOLOGY

    def test_missing_required_fields_and_invalid_enums_rejected(self):
        with pytest.raises(ValidationError):
            MVPFeatureSpec(  # type: ignore[call-arg]
                feature_id="f1",
                name="Incomplete feature",
                priority="must_have",
                # Missing description, user_problem_addressed, rationale
            )
        with pytest.raises(ValidationError):
            MVPFeatureSpec(
                feature_id="f1",
                name="Bad priority",
                description="Desc",
                user_problem_addressed="Problem",
                priority="p0_urgent",  # type: ignore[arg-type]
                rationale="Rationale",
                epistemic_type="assumption_or_hypothesis",
            )
        with pytest.raises(ValidationError):
            MVPFeatureSpec(
                feature_id="f1",
                name="Bad epistemic",
                description="Desc",
                user_problem_addressed="Problem",
                priority="must_have",
                rationale="Rationale",
                epistemic_type="proven_fact",  # type: ignore[arg-type]
            )
        with pytest.raises(ValidationError):
            StrategicEvidenceRef(canonical_source_ids=["   "])
        with pytest.raises(ValidationError):
            StrategicEvidenceRef(claim_ids=["clm invalid space"])

    def test_duplicate_ids_invalid_experiments_scope_overlap_and_metric_honesty_rejected(self):
        f1 = MVPFeatureSpec(
            feature_id="dup_f",
            name="F1",
            description="D1",
            user_problem_addressed="P1",
            priority="must_have",
            rationale="R1",
            epistemic_type="assumption_or_hypothesis",
        )
        f2 = MVPFeatureSpec(
            feature_id="dup_f",
            name="F2",
            description="D2",
            user_problem_addressed="P2",
            priority="deferred",
            rationale="R2",
            epistemic_type="assumption_or_hypothesis",
        )
        with pytest.raises(ValidationError, match="Duplicate feature_id"):
            MVPRecommendationResponse(core_features=[f1, f2])

        # Overlapping in_scope and explicit_non_goals rejected.
        with pytest.raises(ValidationError, match="in_scope"):
            MVPScopePlan(
                mvp_objective="Validate alerts",
                in_scope=["GST Billing"],
                explicit_non_goals=["gst billing"],
                epistemic_type="assumption_or_hypothesis",
            )

        # Invalid experiment type rejected.
        with pytest.raises(ValidationError):
            MVPValidationExperiment(
                experiment_id="exp_bad",
                name="Bad exp",
                experiment_type="focus_group_magic",  # type: ignore[arg-type]
                hypothesis_tested="H",
                what_is_tested="W",
                method="M",
                success_criteria="S",
                failure_criteria="F",
                primary_metric_name="Metric",
                epistemic_type="assumption_or_hypothesis",
            )

        # Metric target_threshold with target_basis='not_set' rejected.
        with pytest.raises(ValidationError, match="target_basis"):
            MVPSuccessMetric(
                metric_id="m1",
                name="Retention",
                category="retention",
                definition="30d retention",
                why_it_matters="Shows repeat use",
                measurement_method="Logs",
                target_threshold=">= 40%",
                target_basis="not_set",
                epistemic_type="assumption_or_hypothesis",
            )

        # evidence_backed_benchmark with zero evidence_refs rejected.
        with pytest.raises(ValidationError, match="evidence_backed_benchmark"):
            MVPSuccessMetric(
                metric_id="m1",
                name="Retention",
                category="retention",
                definition="30d retention",
                why_it_matters="Shows repeat use",
                measurement_method="Logs",
                target_threshold=">= 40%",
                target_basis="evidence_backed_benchmark",
                epistemic_type="assumption_or_hypothesis",
            )

        # Proposed experimental numeric threshold cannot claim confidence='high'.
        with pytest.raises(ValidationError, match="confidence='high'"):
            MVPSuccessMetric(
                metric_id="m1",
                name="Retention",
                category="retention",
                definition="30d retention",
                why_it_matters="Shows repeat use",
                measurement_method="Logs",
                target_threshold=">= 40%",
                target_basis="proposed_experimental_threshold",
                epistemic_type="strategic_recommendation",
                evidence_refs=StrategicEvidenceRef(canonical_source_ids=["csrc_1"]),
                confidence="high",
            )

        # Metric referencing unknown experiment_id rejected by response validator.
        orphan_metric = MVPSuccessMetric(
            metric_id="m_orphan",
            name="Activation",
            category="conversion",
            definition="Activation rate",
            why_it_matters="Shows onboarding works",
            measurement_method="Logs",
            related_experiment_id="exp_missing",
            epistemic_type="assumption_or_hypothesis",
        )
        with pytest.raises(ValidationError, match="unknown experiment_id"):
            MVPRecommendationResponse(success_metrics=[orphan_metric])


# ---------------------------------------------------------------------------
# 2. Deterministic Feature Prioritization & Consistency Tests
# ---------------------------------------------------------------------------


class TestMVPDeterministicLogic:
    def test_feature_prioritization_stable_ordering_and_dependency_promotion(self):
        # f_core (must_have) depends on f_prereq (proposed as deferred!).
        # Python must promote f_prereq to must_have AND place it BEFORE f_core!
        f_deferred = MVPFeatureSpec(
            feature_id="f_deferred",
            name="Enterprise SSO",
            description="SAML SSO",
            user_problem_addressed="Large IT admin control",
            priority="deferred",
            rationale="Out of MVP scope.",
            value_proposition_necessity="non_essential",
            hypothesis_test_importance="low",
            implementation_complexity="high",
            epistemic_type="assumption_or_hypothesis",
        )
        f_should = MVPFeatureSpec(
            feature_id="f_should",
            name="Usage dashboard",
            description="Basic analytics",
            user_problem_addressed="Track pilot engagement",
            priority="should_have",
            rationale="Helpful post-launch.",
            value_proposition_necessity="supporting",
            hypothesis_test_importance="secondary",
            implementation_complexity="low",
            depends_on_feature_ids=["f_core"],
            epistemic_type="assumption_or_hypothesis",
        )
        f_core = MVPFeatureSpec(
            feature_id="f_core",
            name="Reorder alert calculation",
            description="Core algorithm",
            user_problem_addressed="Prevents stockouts",
            priority="must_have",
            rationale="Tests primary value prop.",
            value_proposition_necessity="essential",
            hypothesis_test_importance="primary",
            implementation_complexity="medium",
            depends_on_feature_ids=["f_prereq"],
            epistemic_type="strategic_recommendation",
            evidence_refs=StrategicEvidenceRef(canonical_source_ids=["csrc_1"]),
        )
        f_prereq = MVPFeatureSpec(
            feature_id="f_prereq",
            name="Sales CSV import",
            description="Ingests weekly SKU sales",
            user_problem_addressed="Data input for alerts",
            priority="deferred",  # Mis-prioritized by LLM!
            rationale="Prerequisite data ingestion.",
            value_proposition_necessity="essential",
            hypothesis_test_importance="primary",
            implementation_complexity="low",
            epistemic_type="assumption_or_hypothesis",
        )

        ordered_a, roadmap_a = prioritize_features([f_deferred, f_should, f_core, f_prereq])
        ordered_b, roadmap_b = prioritize_features([f_core, f_prereq, f_deferred, f_should])

        assert [f.feature_id for f in ordered_a] == [f.feature_id for f in ordered_b]
        assert roadmap_a == roadmap_b
        assert [f.feature_id for f in ordered_a] == [
            "f_prereq",
            "f_core",
            "f_should",
            "f_deferred",
        ]
        # f_prereq was promoted to must_have by dependency!
        assert ordered_a[0].priority == "must_have"
        assert roadmap_a[0].promoted_by_dependency is True
        assert roadmap_a[0].in_initial_mvp is True
        assert roadmap_a[3].in_initial_mvp is False

    def test_cyclic_and_unknown_feature_dependencies_rejected_transparently(self):
        research_input = _full_research_input()
        payload = _valid_llm_payload(research_input)
        payload["core_features"].extend(
            [
                {
                    "feature_id": "feat_cyc_a",
                    "name": "Cycle A",
                    "description": "Depends on B",
                    "user_problem_addressed": "Cycle test",
                    "priority": "could_have",
                    "rationale": "Test cycle rejection.",
                    "depends_on_feature_ids": ["feat_cyc_b"],
                    "epistemic_type": "assumption_or_hypothesis",
                },
                {
                    "feature_id": "feat_cyc_b",
                    "name": "Cycle B",
                    "description": "Depends on A",
                    "user_problem_addressed": "Cycle test",
                    "priority": "could_have",
                    "rationale": "Test cycle rejection.",
                    "depends_on_feature_ids": ["feat_cyc_a"],
                    "epistemic_type": "assumption_or_hypothesis",
                },
                {
                    "feature_id": "feat_ghost_dep",
                    "name": "Ghost Dep",
                    "description": "Depends on nonexistent feature",
                    "user_problem_addressed": "Unknown dep test",
                    "priority": "could_have",
                    "rationale": "Test unknown dep rejection.",
                    "depends_on_feature_ids": ["feat_does_not_exist"],
                    "epistemic_type": "assumption_or_hypothesis",
                },
            ]
        )
        gemini = _StubProvider("gemini", "gemini-2.5-flash", response_json=json.dumps(payload))
        resp = MVPRecommendationAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, enable_fallback=False),
        ).run(research_input)

        kept_ids = [f.feature_id for f in resp.core_features]
        assert kept_ids == ["feat_import", "feat_alert", "feat_digest", "feat_erp"]
        rejected_by_id = {r.item_id: r for r in resp.execution_metadata.rejected_items}
        assert "cyclic_feature_dependency" in rejected_by_id["feat_cyc_a"].reason_codes
        assert "cyclic_feature_dependency" in rejected_by_id["feat_cyc_b"].reason_codes
        assert "unknown_feature_dependency" in rejected_by_id["feat_ghost_dep"].reason_codes


# ---------------------------------------------------------------------------
# 3. Agent Execution Tests (DEMO, LIVE, Fallback, Errors, Partial, Conflicts)
# ---------------------------------------------------------------------------


class TestMVPRecommendationAgentExecution:
    def test_prompt_loads_and_digest_is_compact_and_preserves_ids(self):
        prompt = load_mvp_system_prompt(DEFAULT_MVP_PROMPT_PATH)
        assert "canonical_source_id" in prompt
        assert "proposed_experimental_threshold" in prompt
        assert "deferred" in prompt

        research_input = _full_research_input()
        digest = build_mvp_research_digest(research_input)
        assert digest["startup_context"]["target_geography"] == "India"
        assert len(digest["canonical_sources"]) == 3
        assert len(digest["claims"]) == len(research_input.aggregated_research.claims)
        assert digest["research_coverage"]["usable_for_strategic_analysis"] is True

    def test_demo_mode_deterministic_grounded_and_never_calls_injected_llm(self):
        research_input = _full_research_input()
        mock_llm = MagicMock()
        agent = MVPRecommendationAgent(mode="demo", llm_service=mock_llm)

        resp1 = agent.run(research_input)
        resp2 = agent.run(research_input)

        assert resp1.model_dump(mode="json") == resp2.model_dump(mode="json")
        mock_llm.generate_structured.assert_not_called()
        assert resp1.execution_status == "succeeded"
        assert resp1.execution_metadata.mode == "demo"
        assert resp1.execution_metadata.provider == "demo"
        assert resp1.execution_metadata.grounding_passed is True
        assert resp1.execution_metadata.rejected_items_count == 0
        assert len(resp1.must_have_features) == 2
        assert len(resp1.deferred_features) == 1
        assert any("illustrative MVP recommendations" in lim for lim in resp1.limitations)

    @pytest.mark.asyncio
    async def test_arun_matches_sync_run(self):
        research_input = _full_research_input()
        agent = MVPRecommendationAgent(mode="demo")
        assert (await agent.arun(research_input)).model_dump(mode="json") == agent.run(
            research_input
        ).model_dump(mode="json")

    def test_live_mode_gemini_success_and_deterministic_reordering(self):
        research_input = _full_research_input()
        payload = _valid_llm_payload(research_input)
        gemini = _StubProvider("gemini", "gemini-2.5-flash", response_json=json.dumps(payload))
        groq = _StubProvider("groq", "llama-3.3-70b", response_json="{}")
        agent = MVPRecommendationAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, fallback_provider=groq),
        )

        resp1 = agent.run(research_input)
        resp2 = agent.run(research_input)

        assert resp1.model_dump(mode="json") == resp2.model_dump(mode="json")
        assert len(gemini.calls) == 2
        assert len(groq.calls) == 0
        assert gemini.calls[0]["response_schema"] is MVPRecommendationLLMOutput
        assert resp1.execution_status == "succeeded"
        assert resp1.execution_metadata.provider == "gemini"
        assert resp1.execution_metadata.grounding_passed is True
        # Python overrode LLM's feature order: import -> alert -> digest -> deferred erp.
        assert [f.feature_id for f in resp1.core_features] == [
            "feat_import",
            "feat_alert",
            "feat_digest",
            "feat_erp",
        ]
        assert [e.rank for e in resp1.prioritized_roadmap] == [1, 2, 3, 4]
        assert resp1.problem_addressed is not None
        assert resp1.proposed_initial_solution is not None
        assert len(resp1.target_early_adopters) == 1

    def test_live_mode_gemini_failure_and_timeout_trigger_groq_fallback(self):
        research_input = _full_research_input()
        payload = _valid_llm_payload(research_input)

        for err, expected_reason in (
            (GeminiUnavailableError("503"), "unavailable"),
            (GeminiTimeoutError("timeout"), "timeout"),
        ):
            gemini = _StubProvider("gemini", "gemini-2.5-flash", error=err)
            groq = _StubProvider("groq", "llama-3.3-70b", response_json=json.dumps(payload))
            resp = MVPRecommendationAgent(
                mode="live",
                llm_service=LLMFallbackService(primary_provider=gemini, fallback_provider=groq),
            ).run(research_input)

            assert resp.execution_status == "succeeded"
            assert resp.execution_metadata.provider == "groq"
            assert resp.execution_metadata.fallback_used is True
            assert resp.execution_metadata.attempted_providers == ["gemini", "groq"]
            assert resp.execution_metadata.fallback_reason == expected_reason
            assert resp.execution_metadata.grounding_passed is True

    def test_live_mode_provider_failures_timeouts_and_invalid_json_handled(self):
        research_input = _full_research_input()

        # Both timeout -> llm_timeout
        resp_to = MVPRecommendationAgent(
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
        resp_single_to = MVPRecommendationAgent(
            mode="live",
            llm_service=LLMFallbackService(
                primary_provider=_StubProvider("gemini", "g", error=GeminiTimeoutError("to")),
                enable_fallback=False,
            ),
        ).run(research_input)
        assert resp_single_to.execution_metadata.error_code == "llm_timeout"

        # Both unavailable -> llm_provider_failed
        resp_un = MVPRecommendationAgent(
            mode="live",
            llm_service=LLMFallbackService(
                primary_provider=_StubProvider("gemini", "g", error=GeminiUnavailableError("503")),
                fallback_provider=_StubProvider("groq", "q", error=GroqUnavailableError("503")),
            ),
        ).run(research_input)
        assert resp_un.execution_status == "failed"
        assert resp_un.execution_metadata.error_code == "llm_provider_failed"

        # Invalid JSON -> invalid_llm_output
        resp_bad_json = MVPRecommendationAgent(
            mode="live",
            llm_service=LLMFallbackService(
                primary_provider=_StubProvider("gemini", "g", response_json="{broken json"),
                fallback_provider=_StubProvider("groq", "q", response_json="still broken"),
            ),
        ).run(research_input)
        assert resp_bad_json.execution_status == "failed"
        assert resp_bad_json.execution_metadata.error_code == "invalid_llm_output"

        # Schema-invalid JSON -> invalid_llm_output
        bad_schema = json.dumps({"core_features": [{"feature_id": "f1", "priority": "bad"}]})
        resp_bad_schema = MVPRecommendationAgent(
            mode="live",
            llm_service=LLMFallbackService(
                primary_provider=_StubProvider("gemini", "g", response_json=bad_schema),
                fallback_provider=_StubProvider("groq", "q", response_json=bad_schema),
            ),
        ).run(research_input)
        assert resp_bad_schema.execution_status == "failed"
        assert resp_bad_schema.execution_metadata.error_code == "invalid_llm_output"

    def test_no_usable_evidence_short_circuits_without_llm_and_errors_handled(self):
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
        resp = MVPRecommendationAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, fallback_provider=groq),
        ).run(research_input)

        assert len(gemini.calls) == 0
        assert len(groq.calls) == 0
        assert resp.execution_status == "insufficient_evidence"
        assert resp.status == "insufficient_evidence"
        assert resp.confidence == "insufficient"
        assert resp.execution_metadata.short_circuited is True
        assert resp.execution_metadata.short_circuit_reason == "no_usable_research_evidence"
        assert resp.execution_metadata.grounding_passed is True

        # Invalid/missing research input
        resp_none = MVPRecommendationAgent(mode="demo").run(None)
        assert resp_none.execution_status == "failed"
        assert resp_none.execution_metadata.error_code == "invalid_research_input"

        # Unexpected runtime error
        bad_llm = MagicMock()
        bad_llm.generate_structured.side_effect = RuntimeError("boom")
        resp_err = MVPRecommendationAgent(mode="live", llm_service=bad_llm).run(
            _full_research_input()
        )
        assert resp_err.execution_status == "failed"
        assert resp_err.execution_metadata.error_code == "unexpected_error"

    def test_partial_research_missing_context_and_conflicting_evidence(self):
        # Agent 2 FAILED with valid partial output + numeric conflict; Agent 3 FAILED with None;
        # target_customer omitted and geography blank.
        bundle = aggregate_research_outputs(
            agent1_status=AgentStatus.SUCCEEDED,
            agent1_output=_agent1_output(),
            agent2_status=AgentStatus.FAILED,
            agent2_output=_agent2_output(
                status=MarketAnalysisStatus.FAILED,
                include_conflict=True,
            ),
            agent3_status=AgentStatus.FAILED,
            agent3_output=None,
        )
        sub = _submission(target_customer=None)
        blank_geo_ctx = SharedInputContext.model_construct(
            normalized_idea=sub.idea,
            problem_statement=None,
            target_geography="",
            target_customer=None,
            industry_hypothesis=None,
            business_model_hypothesis=None,
            context_source="user",
        )
        research_input = build_phase2_research_input(
            submission=sub,
            aggregated_research=bundle,
            shared_context=blank_geo_ctx,
        )

        digest = build_mvp_research_digest(research_input)
        assert digest["startup_context"]["target_geography"] == "unspecified"
        assert digest["startup_context"]["target_customer"] == "unspecified"
        assert len(digest["conflicting_evidence"]) == 1
        assert digest["conflicting_evidence"][0]["resolution_status"] == "unresolved"

        # LIVE LLM claiming status='completed', confidence='high', and all 3 domains available
        # must be corrected deterministically.
        a1_csrc = bundle.canonical_source_id_by_origin["agent1:ev_a1_0001"]
        payload = {
            "status": "completed",
            "summary": "Partial research MVP.",
            "confidence": "high",
            "core_features": [
                {
                    "feature_id": "feat_1",
                    "name": "Mobile sales import",
                    "description": "Import mobile billing exports.",
                    "user_problem_addressed": "Manual tracking",
                    "priority": "must_have",
                    "rationale": "Minimal first step.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {"canonical_source_ids": [a1_csrc]},
                    "confidence": "medium",
                }
            ],
            "available_research_domains": [
                "idea_research",
                "market_analysis",
                "competitor_analysis",
            ],
            "missing_research_domains": [],
        }
        gemini = _StubProvider("gemini", "gemini-2.5-flash", response_json=json.dumps(payload))
        resp = MVPRecommendationAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, enable_fallback=False),
        ).run(research_input)

        assert resp.execution_status == "succeeded"
        assert resp.status == "partial"
        assert resp.available_research_domains == ["idea_research", "market_analysis"]
        assert resp.missing_research_domains == ["competitor_analysis"]
        assert any("unresolved numeric research conflict" in lim for lim in resp.limitations)
        assert any("Target geography" in m for m in resp.missing_information)
        assert any("Target customer" in m for m in resp.missing_information)
        assert resp.execution_metadata.grounding_passed is True

    def test_no_web_search_phase1_agent_or_swot_dependencies(self):
        with pytest.raises(TypeError):
            MVPRecommendationAgent(search_provider=MagicMock())  # type: ignore[call-arg]

        agent_path = (
            Path(__file__).resolve().parents[2]
            / "app"
            / "agents"
            / "mvp_recommendation"
            / "agent.py"
        )
        tree = ast.parse(agent_path.read_text(encoding="utf-8"))
        imported_modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.add(node.module)

        forbidden_prefixes = (
            "app.providers.tavily",
            "app.providers.search",
            "app.agents.web_search",
            "app.agents.market_analysis",
            "app.agents.competitor_analysis",
            "app.agents.swot_risk",
        )
        for mod in imported_modules:
            assert not mod.startswith(forbidden_prefixes), (
                f"MVPRecommendationAgent must not import {mod}"
            )


# ---------------------------------------------------------------------------
# 4. Grounding & Unsupported Numerical Benchmark Rejection Tests
# ---------------------------------------------------------------------------


class TestMVPGroundingEnforcement:
    def test_unknown_ids_epistemic_upgrades_unsupported_benchmarks_and_orphan_metrics_rejected(
        self,
    ):
        research_input = _full_research_input()
        bundle = research_input.aggregated_research
        a2_csrc = bundle.canonical_source_id_by_origin["agent2:SRC001"]
        a3_csrc = bundle.canonical_source_id_by_origin["agent3:src_vyapar_001"]
        fact_claim = next(c for c in bundle.claims if c.epistemic_type == "extracted_fact")
        inf_claim = next(c for c in bundle.claims if c.epistemic_type == "inference")
        derived_claim = next(c for c in bundle.claims if c.epistemic_type == "derived_estimate")
        synth_claim = next(c for c in bundle.claims if c.epistemic_type == "analytical_synthesis")

        payload = {
            "status": "completed",
            "summary": "Mixed valid and invalid MVP items.",
            "confidence": "high",
            "core_features": [
                # Valid evidence_backed feature citing direct extracted_fact + source
                {
                    "feature_id": "feat_valid",
                    "name": "Retail inventory tracker",
                    "description": "Tracks top SKUs in India retail software market.",
                    "user_problem_addressed": "Stock tracking",
                    "priority": "must_have",
                    "rationale": "Core feature.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {
                        "canonical_source_ids": [a2_csrc],
                        "claim_ids": [fact_claim.claim_id],
                    },
                    "confidence": "medium",
                },
                # Invalid: unknown canonical source ID
                {
                    "feature_id": "feat_bad_src",
                    "name": "Bad source feature",
                    "description": "Cites nonexistent source.",
                    "user_problem_addressed": "None",
                    "priority": "must_have",
                    "rationale": "Bad.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {"canonical_source_ids": ["csrc_fake_999"]},
                    "confidence": "medium",
                },
                # Invalid: unknown claim ID
                {
                    "feature_id": "feat_bad_clm",
                    "name": "Bad claim feature",
                    "description": "Cites nonexistent claim.",
                    "user_problem_addressed": "None",
                    "priority": "should_have",
                    "rationale": "Bad.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {"claim_ids": ["clm_fake_999"]},
                    "confidence": "medium",
                },
                # Invalid: co-cited inference claim upgraded to evidence_backed
                {
                    "feature_id": "feat_upgrade_inf",
                    "name": "Upgraded inference feature",
                    "description": "Promotes Phase 1 inference to direct fact.",
                    "user_problem_addressed": "Forecasting gap",
                    "priority": "must_have",
                    "rationale": "Bad promotion.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {
                        "canonical_source_ids": [a3_csrc],
                        "claim_ids": [inf_claim.claim_id],
                    },
                    "confidence": "medium",
                },
                # Invalid: co-cited derived_estimate promoted to direct evidence_backed
                {
                    "feature_id": "feat_upgrade_derived",
                    "name": "Promoted derived TAM feature",
                    "description": "Promotes derived TAM to direct evidence.",
                    "user_problem_addressed": "Sizing",
                    "priority": "could_have",
                    "rationale": "Bad promotion.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {
                        "canonical_source_ids": [a2_csrc],
                        "claim_ids": [derived_claim.claim_id],
                    },
                    "confidence": "medium",
                },
                # Invalid: co-cited analytical_synthesis promoted to direct evidence_backed
                {
                    "feature_id": "feat_upgrade_synth",
                    "name": "Promoted synthesis feature",
                    "description": "Promotes synthesis claim to direct evidence.",
                    "user_problem_addressed": "Trend",
                    "priority": "could_have",
                    "rationale": "Bad promotion.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {
                        "canonical_source_ids": [a2_csrc],
                        "claim_ids": [synth_claim.claim_id],
                    },
                    "confidence": "medium",
                },
            ],
            "validation_experiments": [],
            "success_metrics": [
                # Invalid: numerical benchmark claiming evidence_backed_benchmark with only
                # non-direct analytical_synthesis claim!
                {
                    "metric_id": "met_fake_bench",
                    "name": "Fake benchmark retention",
                    "category": "retention",
                    "definition": "Monthly retention",
                    "why_it_matters": "Retention",
                    "measurement_method": "Cohort logs",
                    "target_threshold": ">= 85% monthly retention",
                    "target_basis": "evidence_backed_benchmark",
                    "epistemic_type": "analytical_inference",
                    "evidence_refs": {
                        "canonical_source_ids": [a2_csrc],
                        "claim_ids": [synth_claim.claim_id],
                    },
                    "reasoning_basis": "Synthesized trend does not contain an 85% benchmark.",
                    "confidence": "low",
                },
                # Invalid: metric referencing unknown experiment ID
                {
                    "metric_id": "met_orphan_exp",
                    "name": "Orphan metric",
                    "category": "conversion",
                    "definition": "Trial conversion",
                    "why_it_matters": "Conversion",
                    "measurement_method": "CRM",
                    "related_experiment_id": "exp_nonexistent",
                    "epistemic_type": "assumption_or_hypothesis",
                    "confidence": "low",
                },
            ],
            "dependencies": [
                # Invalid: overconfident assumption
                {
                    "dependency_id": "dep_overconfident",
                    "category": "technical_infrastructure",
                    "title": "Overconfident hypothesis",
                    "statement": "Unvalidated cloud assumption.",
                    "epistemic_type": "assumption_or_hypothesis",
                    "confidence": "high",
                }
            ],
        }

        gemini = _StubProvider("gemini", "gemini-2.5-flash", response_json=json.dumps(payload))
        resp = MVPRecommendationAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, enable_fallback=False),
        ).run(research_input)

        assert [f.feature_id for f in resp.core_features] == ["feat_valid"]
        assert resp.success_metrics == []
        assert resp.dependencies == []
        assert resp.execution_status == "partial"
        assert resp.status == "partial"
        assert resp.confidence == "low"
        assert resp.execution_metadata.grounding_passed is False
        assert resp.execution_metadata.rejected_items_count == 8

        rej = {r.item_id: r for r in resp.execution_metadata.rejected_items}
        assert "unknown_canonical_source_id" in rej["feat_bad_src"].reason_codes
        assert "unknown_claim_id" in rej["feat_bad_clm"].reason_codes
        assert "epistemic_upgrade_violation" in rej["feat_upgrade_inf"].reason_codes
        assert (
            "derived_or_synthesis_cited_as_direct_evidence"
            in rej["feat_upgrade_derived"].reason_codes
        )
        assert (
            "derived_or_synthesis_cited_as_direct_evidence"
            in rej["feat_upgrade_synth"].reason_codes
        )
        assert "unsupported_numerical_benchmark" in rej["met_fake_bench"].reason_codes
        assert "unknown_related_experiment_id" in rej["met_orphan_exp"].reason_codes
        assert "schema_invariant_violation" in rej["dep_overconfident"].reason_codes

        meta = resp.execution_metadata
        assert (
            meta.grounding_error_count + meta.grounding_warning_count
            == len(meta.grounding_issues)
        )

    def test_all_proposed_items_rejected_returns_failed_not_empty_success(self):
        research_input = _full_research_input()
        payload = {
            "status": "completed",
            "summary": "All hallucinated.",
            "confidence": "high",
            "core_features": [
                {
                    "feature_id": "feat_fake",
                    "name": "Fake feature",
                    "description": "Cites unknown source.",
                    "user_problem_addressed": "None",
                    "priority": "must_have",
                    "rationale": "Bad.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {"canonical_source_ids": ["csrc_nonexistent"]},
                    "confidence": "high",
                }
            ],
        }
        gemini = _StubProvider("gemini", "gemini-2.5-flash", response_json=json.dumps(payload))
        resp = MVPRecommendationAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, enable_fallback=False),
        ).run(research_input)

        assert resp.execution_status == "failed"
        assert resp.status == "unavailable"
        assert resp.confidence == "insufficient"
        assert resp.execution_metadata.error_code == "grounding_validation_failed"
        assert resp.execution_metadata.rejected_items_count == 1
        assert resp.execution_metadata.grounding_passed is False

    def test_validate_raw_strategic_output_rejects_malformed_mvp_dict(self):
        research_input = _full_research_input()
        parsed, report = validate_raw_strategic_output(
            {"execution_status": "succeeded", "status": "completed", "core_features": "bad"},
            MVPRecommendationResponse,
            research_input,
        )
        assert parsed is None
        assert report.is_valid is False
        assert any(i.code == "malformed_output" for i in report.errors)
