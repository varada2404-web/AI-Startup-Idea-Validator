"""Comprehensive offline tests for the Phase 2 SWOT & Risk Analysis Agent.

Covers:
- Schema invariants (SWOT findings, 5 risk categories, controlled enums, unique IDs)
- DEMO and LIVE execution via `LLMFallbackService` (Gemini primary -> Groq fallback)
- Deterministic risk prioritization without arbitrary numeric scores
- Strict evidence grounding (source/claim IDs, epistemic upgrade guards, rejection diagnostics)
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
from app.agents.swot_risk import (
    DEFAULT_SWOT_PROMPT_PATH,
    PRIORITIZATION_METHODOLOGY,
    PrioritizedRiskEntry,
    RiskItem,
    StrategicEvidenceRef,
    SWOTFinding,
    SWOTReport,
    SWOTRiskAgent,
    SWOTRiskAnalysisResponse,
    SWOTRiskAssessment,
    SWOTRiskLLMOutput,
    build_swot_research_digest,
    classify_risk_priority_tier,
    load_swot_system_prompt,
    prioritize_risks,
)
from app.graph.aggregator import aggregate_research_outputs
from app.graph.contracts import SharedInputContext
from app.graph.grounding import build_phase2_research_input, validate_raw_strategic_output
from app.graph.phase2_contracts import Phase2ResearchInput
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
        run_id="run-swot-4c-001",
        idea="AI-assisted inventory forecasting app for independent retail shops in India.",
        target_geography=target_geography,
        target_customer=target_customer,
    )


def _agent1_output(
    *,
    include_item: bool = True,
    overall_status: Agent1OverallStatus = Agent1OverallStatus.SUCCESS,
) -> Agent1RunResponse:
    items = (
        [
            PackagedEvidence(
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
            average_completeness=0.85 if items else 0.0,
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
        average_metadata_completeness=0.85 if items else 0.0,
        overall_status=overall_status,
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
        customer_analysis=CustomerAnalysis(),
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
    """Deterministic in-memory StructuredLLMProvider stub for LLMFallbackService tests."""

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
    inf_claim = next(c for c in bundle.claims if c.epistemic_type == "inference")

    return {
        "status": "partial",
        "summary": "Grounded SWOT & Risk evaluation for independent Indian retail shops.",
        "confidence": "medium",
        "strengths": [
            {
                "finding_id": "swot_s1",
                "title": "Mobile-first alignment with shopkeeper workflow",
                "statement": (
                    "Targeting mobile-enabled shops aligns with rising mobile billing use."
                ),
                "epistemic_type": "analytical_inference",
                "evidence_refs": {"canonical_source_ids": [a1_csrc]},
                "reasoning_basis": (
                    "Agent 1 study reports independent shops increasingly adopt mobile billing."
                ),
                "confidence": "low",
            }
        ],
        "weaknesses": [
            {
                "finding_id": "swot_w1",
                "title": "Unvalidated retailer willingness to pay",
                "statement": "Pricing power for standalone forecasting is not yet validated.",
                "epistemic_type": "assumption_or_hypothesis",
                "validation_method": "Run 20 structured willingness-to-pay interviews.",
                "confidence": "low",
            }
        ],
        "opportunities": [
            {
                "finding_id": "swot_o1",
                "title": "Sizeable India retail software market",
                "statement": "India retail software market reached $4.0 billion in 2025.",
                "epistemic_type": "evidence_backed",
                "evidence_refs": {
                    "canonical_source_ids": [a2_csrc],
                    "claim_ids": [fact_claim.claim_id],
                },
                "confidence": "medium",
            },
            {
                "finding_id": "swot_o2",
                "title": "Potential AI forecasting differentiation",
                "statement": "Incumbent billing tools may lack micro-retailer AI forecasting.",
                "epistemic_type": "analytical_inference",
                "evidence_refs": {
                    "canonical_source_ids": [a3_csrc],
                    "claim_ids": [inf_claim.claim_id],
                },
                "reasoning_basis": "Built on Phase 1 inference over Vyapar offering excerpt.",
                "confidence": "low",
            },
        ],
        "threats": [
            {
                "finding_id": "swot_t1",
                "title": "Established billing-plus-inventory competitor",
                "statement": (
                    "Vyapar provides billing and inventory management software for small "
                    "businesses in India."
                ),
                "epistemic_type": "evidence_backed",
                "evidence_refs": {
                    "canonical_source_ids": [a3_csrc],
                    "claim_ids": [a3_claim.claim_id],
                },
                "confidence": "medium",
            }
        ],
        "technical_risks": [
            {
                "risk_id": "risk_tech_1",
                "title": "Noisy SKU sales history in micro-retailers",
                "category": "technical",
                "description": "Forecast accuracy could suffer if daily SKU logs are incomplete.",
                "epistemic_type": "assumption_or_hypothesis",
                "severity": "medium",
                "likelihood": "high",
                "impact": "medium",
                "potential_impact": "Inaccurate reorder alerts could erode shopkeeper trust.",
                "mitigation_recommendations": [
                    {
                        "action": "Start with top-20 fast-moving SKUs and human confirmation.",
                        "epistemic_type": "strategic_recommendation",
                        "supporting_assumptions": ["Top 20 SKUs drive most stockout losses."],
                        "uncertainty_note": "Assumes SKU concentration without store log audit.",
                        "confidence": "low",
                    }
                ],
                "residual_risk": "low",
                "residual_uncertainty": "Actual store data cleanliness is unmeasured.",
                "validation_method": "Audit 10 pilot shops' billing exports.",
                "confidence": "low",
            }
        ],
        "market_risks": [
            {
                "risk_id": "risk_mkt_1",
                "title": "Switching friction against Vyapar",
                "category": "market",
                "description": (
                    "Retailers already using Vyapar for billing and inventory may avoid a "
                    "separate app."
                ),
                "epistemic_type": "analytical_inference",
                "severity": "high",
                "likelihood": "high",
                "impact": "high",
                "potential_impact": "Higher CAC and slower early-adopter activation.",
                "mitigation_recommendations": [
                    {
                        "action": "Build zero-friction import from existing billing exports.",
                        "epistemic_type": "strategic_recommendation",
                        "evidence_refs": {"canonical_source_ids": [a3_csrc]},
                        "supporting_assumptions": ["Shops can export billing summaries."],
                        "confidence": "low",
                    }
                ],
                "residual_risk": "medium",
                "residual_uncertainty": "Incumbent retention rate is unavailable.",
                "evidence_refs": {
                    "canonical_source_ids": [a3_csrc],
                    "claim_ids": [a3_claim.claim_id],
                },
                "reasoning_basis": "Vyapar bundles billing and inventory for the same target SMBs.",
                "confidence": "medium",
            }
        ],
        "financial_risks": [
            {
                "risk_id": "risk_fin_1",
                "title": "Unit economics unverified",
                "category": "financial",
                "description": "No retrieved pricing or CAC data in Phase 1 research.",
                "epistemic_type": "insufficient_evidence",
                "severity": "unknown",
                "likelihood": "unknown",
                "impact": "unknown",
                "missing_information_needed": "SMB SaaS ARPU and field-sales CAC benchmarks.",
                "confidence": "insufficient",
            }
        ],
        "operational_risks": [],
        "regulatory_risks": [
            {
                "risk_id": "risk_reg_1",
                "title": "India SMB data-protection obligations unverified",
                "category": "regulatory",
                "description": "No regulatory compliance sources retrieved in Phase 1.",
                "epistemic_type": "insufficient_evidence",
                "severity": "unknown",
                "likelihood": "unknown",
                "impact": "unknown",
                "missing_information_needed": "Legal review of retail transaction data handling.",
                "confidence": "insufficient",
            }
        ],
        "key_strategic_observations": [
            {
                "finding_id": "swot_obs1",
                "title": "Companion integration may beat full ERP replacement",
                "statement": "Positioning as a forecasting add-on reduces switching friction.",
                "epistemic_type": "strategic_recommendation",
                "evidence_refs": {"canonical_source_ids": [a3_csrc]},
                "supporting_assumptions": ["Shops prefer add-ons over migrating billing tools."],
                "confidence": "low",
            }
        ],
        "assumptions": [
            {
                "statement": "Shops will share weekly sales logs for forecasting.",
                "validation_method": "Test with 10 design-partner shops.",
            }
        ],
        "missing_information": ["Retailer willingness to pay"],
        "limitations": ["Competitor analysis relies on a single retrieved source."],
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


class TestSWOTSchemas:
    def test_valid_swot_response_and_legacy_compatibility_exports(self):
        # Legacy models remain importable for untouched Phase 1 contracts.
        legacy_risk = RiskItem(title="Legacy", description="Compat", severity="medium")
        legacy_report = SWOTReport(idea="Compat idea", risks=[legacy_risk])
        assert legacy_report.idea == "Compat idea"

        finding = SWOTFinding(
            finding_id="swot_o1",
            title="Market size fact",
            statement="Market reached $4.0B in 2025.",
            epistemic_type="evidence_backed",
            evidence_refs=StrategicEvidenceRef(canonical_source_ids=["csrc_1"]),
            confidence="medium",
        )
        risk = SWOTRiskAssessment(
            risk_id="risk_mkt_1",
            title="Incumbent overlap",
            category="market",
            description="Existing incumbent covers billing and inventory.",
            epistemic_type="analytical_inference",
            severity="high",
            likelihood="medium",
            impact="high",
            evidence_refs=StrategicEvidenceRef(canonical_source_ids=["csrc_1"]),
            reasoning_basis="Derived from incumbent product excerpt.",
            confidence="low",
        )
        prioritized = prioritize_risks([risk])
        resp = SWOTRiskAnalysisResponse(
            execution_status="succeeded",
            status="completed",
            summary="Validated SWOT.",
            confidence="medium",
            opportunities=[finding],
            market_risks=[risk],
            prioritized_risks=prioritized,
        )
        assert resp.opportunities[0].explanation == "Market reached $4.0B in 2025."
        assert len(resp.prioritized_risks) == 1
        assert resp.execution_metadata.prioritization_methodology == PRIORITIZATION_METHODOLOGY

    def test_invalid_finding_classification_and_missing_required_fields(self):
        with pytest.raises(ValidationError):
            SWOTFinding(
                finding_id="swot_1",
                title="Bad epistemic",
                statement="Test",
                epistemic_type="verified_fact",  # type: ignore[arg-type]
                confidence="low",
            )
        with pytest.raises(ValidationError):
            SWOTFinding(  # type: ignore[call-arg]
                finding_id="swot_1",
                epistemic_type="assumption_or_hypothesis",
                # Missing required title & statement
            )
        with pytest.raises(ValidationError):
            SWOTFinding(
                finding_id="swot_1",
                title="Missing reasoning",
                statement="Analytical inference without basis",
                epistemic_type="analytical_inference",
                evidence_refs=StrategicEvidenceRef(canonical_source_ids=["csrc_1"]),
                confidence="low",
            )
        with pytest.raises(ValidationError):
            SWOTFinding(
                finding_id="swot_1",
                title="Overconfident assumption",
                statement="Unvalidated pricing assumption.",
                epistemic_type="assumption_or_hypothesis",
                confidence="high",
            )

    def test_invalid_risk_category_severity_likelihood_impact_and_mismatched_bucket(self):
        with pytest.raises(ValidationError):
            SWOTRiskAssessment(
                risk_id="r1",
                title="Bad category",
                category="geopolitical",  # type: ignore[arg-type]
                description="Invalid category.",
                epistemic_type="assumption_or_hypothesis",
            )
        with pytest.raises(ValidationError):
            SWOTRiskAssessment(
                risk_id="r1",
                title="Bad severity",
                category="market",
                description="Invalid severity.",
                epistemic_type="assumption_or_hypothesis",
                severity="extreme",  # type: ignore[arg-type]
            )
        with pytest.raises(ValidationError):
            SWOTRiskAssessment(
                risk_id="r1",
                title="Bad likelihood",
                category="market",
                description="Invalid likelihood.",
                epistemic_type="assumption_or_hypothesis",
                likelihood="critical",  # type: ignore[arg-type]
            )
        with pytest.raises(ValidationError):
            SWOTRiskAssessment(
                risk_id="r1",
                title="Bad impact",
                category="market",
                description="Invalid impact.",
                epistemic_type="assumption_or_hypothesis",
                impact="catastrophic",  # type: ignore[arg-type]
            )
        with pytest.raises(ValidationError):
            SWOTRiskAnalysisResponse(
                technical_risks=[
                    SWOTRiskAssessment(
                        risk_id="r1",
                        title="Wrong bucket",
                        category="regulatory",
                        description="Placed in technical_risks.",
                        epistemic_type="assumption_or_hypothesis",
                    )
                ]
            )

    def test_duplicate_ids_and_invalid_prioritized_risk_references_rejected(self):
        f1 = SWOTFinding(
            finding_id="dup_id",
            title="Finding 1",
            statement="Statement 1",
            epistemic_type="assumption_or_hypothesis",
            confidence="low",
        )
        f2 = SWOTFinding(
            finding_id="dup_id",
            title="Finding 2",
            statement="Statement 2",
            epistemic_type="assumption_or_hypothesis",
            confidence="low",
        )
        with pytest.raises(ValidationError, match="Duplicate finding_id"):
            SWOTRiskAnalysisResponse(strengths=[f1], weaknesses=[f2])

        r1 = SWOTRiskAssessment(
            risk_id="dup_r",
            title="Risk 1",
            category="technical",
            description="Desc 1",
            epistemic_type="assumption_or_hypothesis",
        )
        r2 = SWOTRiskAssessment(
            risk_id="dup_r",
            title="Risk 2",
            category="market",
            description="Desc 2",
            epistemic_type="assumption_or_hypothesis",
        )
        with pytest.raises(ValidationError, match="Duplicate risk_id"):
            SWOTRiskAnalysisResponse(technical_risks=[r1], market_risks=[r2])

        with pytest.raises(ValidationError, match="unknown risk_id"):
            SWOTRiskAnalysisResponse(
                technical_risks=[r1],
                prioritized_risks=[
                    PrioritizedRiskEntry(
                        rank=1,
                        risk_id="missing_risk",
                        title="Ghost",
                        category="technical",
                        severity="low",
                        likelihood="low",
                        impact="low",
                        priority_tier="low",
                        prioritization_basis="test",
                    )
                ],
            )

    def test_evidence_reference_id_validation_rejects_blank_or_whitespace(self):
        with pytest.raises(ValidationError):
            StrategicEvidenceRef(canonical_source_ids=["  "])
        with pytest.raises(ValidationError):
            StrategicEvidenceRef(claim_ids=["clm with spaces"])


# ---------------------------------------------------------------------------
# 2. Agent Execution, DEMO/LIVE, Fallback, Error Handling & Prioritization
# ---------------------------------------------------------------------------


class TestSWOTRiskAgentExecution:
    def test_prompt_file_loads_and_digest_preserves_ids_compactly(self):
        prompt = load_swot_system_prompt(DEFAULT_SWOT_PROMPT_PATH)
        assert "canonical_source_id" in prompt
        assert "evidence_backed" in prompt
        assert "regulatory_risks" in prompt

        research_input = _full_research_input()
        digest = build_swot_research_digest(research_input)
        assert digest["startup_context"]["target_geography"] == "India"
        assert len(digest["canonical_sources"]) == 3
        assert len(digest["claims"]) == len(research_input.aggregated_research.claims)
        assert digest["research_coverage"]["usable_for_strategic_analysis"] is True

    def test_demo_mode_is_deterministic_grounded_and_makes_no_live_calls(self):
        research_input = _full_research_input()
        agent = SWOTRiskAgent(mode="demo")
        assert agent._llm_service is None

        resp1 = agent.run(research_input)
        resp2 = agent.run(research_input)

        assert resp1.model_dump(mode="json") == resp2.model_dump(mode="json")
        assert agent._llm_service is None
        assert resp1.execution_status == "succeeded"
        assert resp1.execution_metadata.mode == "demo"
        assert resp1.execution_metadata.provider == "demo"
        assert resp1.execution_metadata.grounding_passed is True
        assert resp1.execution_metadata.rejected_findings_count == 0
        # Has grounded opportunities/threats from real claims and honest insufficient_evidence
        # for uncovered regulatory/financial/technical/operational categories.
        assert any(f.epistemic_type == "evidence_backed" for f in resp1.opportunities)
        assert any(f.epistemic_type == "evidence_backed" for f in resp1.threats)
        assert all(
            r.epistemic_type == "insufficient_evidence" for r in resp1.regulatory_risks
        )
        assert len(resp1.prioritized_risks) == len(resp1.all_risks)

    @pytest.mark.asyncio
    async def test_arun_matches_sync_run(self):
        research_input = _full_research_input()
        agent = SWOTRiskAgent(mode="demo")
        sync_resp = agent.run(research_input)
        async_resp = await agent.arun(research_input)
        assert async_resp.model_dump(mode="json") == sync_resp.model_dump(mode="json")

    def test_live_mode_gemini_success(self):
        research_input = _full_research_input()
        payload = _valid_llm_payload(research_input)
        gemini = _StubProvider(
            "gemini",
            "gemini-2.5-flash",
            response_json=json.dumps(payload),
        )
        groq = _StubProvider("groq", "llama-3.3-70b", response_json="{}")
        llm_service = LLMFallbackService(primary_provider=gemini, fallback_provider=groq)

        agent = SWOTRiskAgent(mode="live", llm_service=llm_service)
        resp = agent.run(research_input)

        assert len(gemini.calls) == 1
        assert len(groq.calls) == 0
        assert gemini.calls[0]["response_schema"] is SWOTRiskLLMOutput
        assert resp.execution_status == "succeeded"
        assert resp.execution_metadata.mode == "live"
        assert resp.execution_metadata.provider == "gemini"
        assert resp.execution_metadata.model == "gemini-2.5-flash"
        assert resp.execution_metadata.fallback_used is False
        assert resp.execution_metadata.grounding_passed is True
        assert resp.execution_metadata.rejected_findings_count == 0
        assert len(resp.prioritized_risks) == 4
        # Market risk (high/high/high) must be ranked #1 deterministically.
        assert resp.prioritized_risks[0].risk_id == "risk_mkt_1"
        assert resp.prioritized_risks[0].priority_tier == "high"

    def test_live_mode_gemini_failure_triggers_groq_fallback(self):
        research_input = _full_research_input()
        payload = _valid_llm_payload(research_input)
        gemini = _StubProvider(
            "gemini",
            "gemini-2.5-flash",
            error=GeminiUnavailableError("503 service unavailable"),
        )
        groq = _StubProvider(
            "groq",
            "llama-3.3-70b",
            response_json=json.dumps(payload),
        )
        llm_service = LLMFallbackService(primary_provider=gemini, fallback_provider=groq)

        agent = SWOTRiskAgent(mode="live", llm_service=llm_service)
        resp = agent.run(research_input)

        assert len(gemini.calls) == 1
        assert len(groq.calls) == 1
        assert resp.execution_status == "succeeded"
        assert resp.execution_metadata.provider == "groq"
        assert resp.execution_metadata.fallback_used is True
        assert resp.execution_metadata.attempted_providers == ["gemini", "groq"]
        assert resp.execution_metadata.fallback_reason == "unavailable"
        assert resp.execution_metadata.grounding_passed is True

    def test_live_mode_both_providers_failing_and_timeout_classification(self):
        research_input = _full_research_input()

        # Both timeout -> llm_timeout
        gemini_to = _StubProvider("gemini", "g", error=GeminiTimeoutError("timed out"))
        groq_to = _StubProvider("groq", "q", error=GroqTimeoutError("timed out"))
        agent_to = SWOTRiskAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini_to, fallback_provider=groq_to),
        )
        resp_to = agent_to.run(research_input)
        assert resp_to.execution_status == "failed"
        assert resp_to.status == "unavailable"
        assert resp_to.confidence == "insufficient"
        assert resp_to.execution_metadata.error_code == "llm_timeout"
        assert resp_to.execution_metadata.attempted_providers == ["gemini", "groq"]

        # Both unavailable -> llm_provider_failed
        gemini_un = _StubProvider("gemini", "g", error=GeminiUnavailableError("down"))
        groq_un = _StubProvider("groq", "q", error=GroqUnavailableError("down"))
        agent_un = SWOTRiskAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini_un, fallback_provider=groq_un),
        )
        resp_un = agent_un.run(research_input)
        assert resp_un.execution_status == "failed"
        assert resp_un.status == "unavailable"
        assert resp_un.execution_metadata.error_code == "llm_provider_failed"

    def test_live_mode_malformed_llm_output_returns_controlled_failure(self):
        research_input = _full_research_input()
        gemini = _StubProvider("gemini", "g", response_json="not valid json {{{")
        groq = _StubProvider("groq", "q", response_json="still not json")
        agent = SWOTRiskAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, fallback_provider=groq),
        )
        resp = agent.run(research_input)
        assert resp.execution_status == "failed"
        assert resp.status == "unavailable"
        assert resp.execution_metadata.error_code == "invalid_llm_output"
        assert resp.execution_metadata.grounding_passed is False

    def test_no_usable_evidence_short_circuits_without_calling_llm(self):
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
        agent = SWOTRiskAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, fallback_provider=groq),
        )
        resp = agent.run(research_input)

        # Must NOT call either provider!
        assert len(gemini.calls) == 0
        assert len(groq.calls) == 0
        assert resp.execution_status == "insufficient_evidence"
        assert resp.status == "insufficient_evidence"
        assert resp.confidence == "insufficient"
        assert resp.execution_metadata.short_circuited is True
        assert resp.execution_metadata.short_circuit_reason == "no_usable_research_evidence"
        assert resp.execution_metadata.grounding_passed is True
        assert resp.all_swot_findings == ()
        assert resp.all_risks == ()

    def test_missing_research_input_and_unexpected_exception_handled_safely(self):
        agent = SWOTRiskAgent(mode="demo")
        resp_none = agent.run(None)
        assert resp_none.execution_status == "failed"
        assert resp_none.status == "unavailable"
        assert resp_none.execution_metadata.error_code == "invalid_research_input"

        # Unexpected runtime error in LLM service
        bad_service = MagicMock()
        bad_service.generate_structured.side_effect = RuntimeError("internal boom")
        live_agent = SWOTRiskAgent(mode="live", llm_service=bad_service)
        resp_err = live_agent.run(_full_research_input())
        assert resp_err.execution_status == "failed"
        assert resp_err.status == "unavailable"
        assert resp_err.execution_metadata.error_code == "unexpected_error"

    def test_partial_research_missing_customer_and_geography_and_conflicting_evidence(self):
        # Partial Phase 1: Agent 2 FAILED with valid partial output + conflicting evidence,
        # Agent 3 FAILED with no output, target_customer omitted, blank geography.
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

        resp = SWOTRiskAgent(mode="demo").run(research_input)
        assert resp.execution_status == "succeeded"
        assert resp.status == "partial"
        assert resp.missing_research_domains == ["competitor_analysis"]
        assert "market_analysis" in resp.available_research_domains
        # Conflicting numeric evidence surfaced as a grounded market risk!
        assert any("conflict" in r.title.lower() for r in resp.market_risks)
        # Missing customer and missing geography explicitly disclosed.
        assert any("Target customer" in m for m in resp.missing_information)
        assert any("Target geography" in m for m in resp.missing_information)
        assert resp.execution_metadata.grounding_passed is True

    def test_risk_prioritization_is_deterministic_and_separates_severity_impact_likelihood(self):
        r_low = SWOTRiskAssessment(
            risk_id="r_low",
            title="Minor ops friction",
            category="operational",
            description="Minor onboarding friction.",
            epistemic_type="assumption_or_hypothesis",
            severity="low",
            likelihood="high",
            impact="low",
        )
        r_crit = SWOTRiskAssessment(
            risk_id="r_crit",
            title="Core regulatory block",
            category="regulatory",
            description="Critical legal barrier.",
            epistemic_type="assumption_or_hypothesis",
            severity="critical",
            likelihood="high",
            impact="critical",
        )
        r_high_low_like = SWOTRiskAssessment(
            risk_id="r_high_low_like",
            title="High severity but low likelihood",
            category="technical",
            description="Severe outage with low likelihood.",
            epistemic_type="assumption_or_hypothesis",
            severity="high",
            likelihood="low",
            impact="high",
        )
        r_high_med_like = SWOTRiskAssessment(
            risk_id="r_high_med_like",
            title="High severity and medium likelihood",
            category="market",
            description="Likely incumbent pressure.",
            epistemic_type="assumption_or_hypothesis",
            severity="high",
            likelihood="medium",
            impact="high",
        )
        r_unassessed = SWOTRiskAssessment(
            risk_id="r_unassessed",
            title="Unknown financial risk",
            category="financial",
            description="No financial evidence.",
            epistemic_type="insufficient_evidence",
            severity="unknown",
            likelihood="unknown",
            impact="unknown",
            missing_information_needed="Need unit economics data.",
            confidence="insufficient",
        )

        # Tier checks demonstrate likelihood and severity are assessed separately.
        assert classify_risk_priority_tier(r_crit) == "critical"
        assert classify_risk_priority_tier(r_high_med_like) == "high"
        assert classify_risk_priority_tier(r_high_low_like) == "medium"
        assert classify_risk_priority_tier(r_low) == "low"
        assert classify_risk_priority_tier(r_unassessed) == "unassessed"

        order_a = prioritize_risks(
            [r_unassessed, r_low, r_high_low_like, r_crit, r_high_med_like]
        )
        order_b = prioritize_risks(
            [r_high_med_like, r_crit, r_low, r_unassessed, r_high_low_like]
        )
        assert order_a == order_b
        assert [e.risk_id for e in order_a] == [
            "r_crit",
            "r_high_med_like",
            "r_high_low_like",
            "r_low",
            "r_unassessed",
        ]

    def test_agent_does_not_accept_search_provider_or_perform_web_search(self):
        with pytest.raises(TypeError):
            SWOTRiskAgent(search_provider=MagicMock())  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# 3. Grounding Enforcement & Rejection Diagnostics Tests
# ---------------------------------------------------------------------------


class TestSWOTGroundingEnforcement:
    def test_unknown_ids_epistemic_upgrade_and_derived_promotion_rejected_transparently(self):
        research_input = _full_research_input()
        bundle = research_input.aggregated_research
        a2_csrc = bundle.canonical_source_id_by_origin["agent2:SRC001"]
        fact_claim = next(c for c in bundle.claims if c.epistemic_type == "extracted_fact")
        inf_claim = next(c for c in bundle.claims if c.epistemic_type == "inference")
        derived_claim = next(c for c in bundle.claims if c.epistemic_type == "derived_estimate")
        synth_claim = next(c for c in bundle.claims if c.epistemic_type == "analytical_synthesis")

        payload = {
            "status": "completed",
            "summary": "Mixed valid and invalid findings.",
            "confidence": "high",
            "strengths": [
                # Invalid: unknown canonical source ID
                {
                    "finding_id": "swot_bad_src",
                    "title": "Hallucinated source",
                    "statement": "Claim with fabricated source ID.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {"canonical_source_ids": ["csrc_fabricated99"]},
                    "confidence": "high",
                },
                # Invalid: unknown claim ID
                {
                    "finding_id": "swot_bad_clm",
                    "title": "Hallucinated claim",
                    "statement": "Claim with fabricated claim ID.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {"claim_ids": ["clm_fabricated9999"]},
                    "confidence": "medium",
                },
            ],
            "opportunities": [
                # Valid evidence_backed finding
                {
                    "finding_id": "swot_valid_o1",
                    "title": "Verified market fact",
                    "statement": "India retail software market reached $4.0 billion in 2025.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {
                        "canonical_source_ids": [a2_csrc],
                        "claim_ids": [fact_claim.claim_id],
                    },
                    "confidence": "medium",
                },
                # Invalid: Phase 1 inference upgraded to evidence_backed
                {
                    "finding_id": "swot_upgrade_inf",
                    "title": "Upgraded inference",
                    "statement": "Vyapar lacks AI forecasting as a verified fact.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {"claim_ids": [inf_claim.claim_id]},
                    "confidence": "medium",
                },
                # Invalid: Phase 1 derived_estimate promoted to direct evidence_backed
                {
                    "finding_id": "swot_upgrade_derived",
                    "title": "Promoted derived TAM",
                    "statement": "Derived TAM treated as direct evidence.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {"claim_ids": [derived_claim.claim_id]},
                    "confidence": "medium",
                },
                # Invalid: Phase 1 analytical_synthesis promoted to direct evidence_backed
                {
                    "finding_id": "swot_upgrade_synth",
                    "title": "Promoted synthesis",
                    "statement": "Analytical synthesis treated as direct fact.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {"claim_ids": [synth_claim.claim_id]},
                    "confidence": "medium",
                },
            ],
            "weaknesses": [
                # Invalid: assumption claiming high confidence
                {
                    "finding_id": "swot_bad_assumption",
                    "title": "Overconfident hypothesis",
                    "statement": "Users will definitely pay monthly.",
                    "epistemic_type": "assumption_or_hypothesis",
                    "confidence": "high",
                }
            ],
            "threats": [],
            "technical_risks": [],
            "market_risks": [],
            "financial_risks": [],
            "operational_risks": [],
            "regulatory_risks": [],
            "key_strategic_observations": [],
            "assumptions": [],
            "missing_information": [],
            "limitations": [],
            "available_research_domains": ["idea_research"],
            "missing_research_domains": [],
        }

        gemini = _StubProvider("gemini", "gemini-2.5-flash", response_json=json.dumps(payload))
        agent = SWOTRiskAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, enable_fallback=False),
        )
        resp = agent.run(research_input)

        # Valid finding preserved; 6 invalid findings rejected transparently (never silently!).
        assert [f.finding_id for f in resp.opportunities] == ["swot_valid_o1"]
        assert resp.execution_status == "partial"
        assert resp.status == "partial"
        assert resp.confidence == "low"
        assert resp.execution_metadata.grounding_passed is False
        assert resp.execution_metadata.rejected_findings_count == 6

        rejected_by_id = {
            r.item_id: r for r in resp.execution_metadata.rejected_findings
        }
        assert "unknown_canonical_source_id" in rejected_by_id["swot_bad_src"].reason_codes
        assert "unknown_claim_id" in rejected_by_id["swot_bad_clm"].reason_codes
        assert "epistemic_upgrade_violation" in rejected_by_id["swot_upgrade_inf"].reason_codes
        assert (
            "derived_or_synthesis_cited_as_direct_evidence"
            in rejected_by_id["swot_upgrade_derived"].reason_codes
        )
        assert (
            "derived_or_synthesis_cited_as_direct_evidence"
            in rejected_by_id["swot_upgrade_synth"].reason_codes
        )
        assert (
            "schema_invariant_violation"
            in rejected_by_id["swot_bad_assumption"].reason_codes
        )
        assert any("failed deterministic evidence grounding" in lim for lim in resp.limitations)

    def test_all_proposed_findings_rejected_returns_failed_not_empty_success(self):
        research_input = _full_research_input()
        payload = {
            "status": "completed",
            "summary": "All hallucinated.",
            "confidence": "high",
            "strengths": [
                {
                    "finding_id": "swot_fake_1",
                    "title": "Fake strength",
                    "statement": "Cites nonexistent source.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {"canonical_source_ids": ["csrc_nonexistent"]},
                    "confidence": "high",
                }
            ],
            "weaknesses": [],
            "opportunities": [],
            "threats": [],
            "technical_risks": [],
            "market_risks": [],
            "financial_risks": [],
            "operational_risks": [],
            "regulatory_risks": [],
            "key_strategic_observations": [],
            "assumptions": [],
            "missing_information": [],
            "limitations": [],
        }
        gemini = _StubProvider("gemini", "gemini-2.5-flash", response_json=json.dumps(payload))
        agent = SWOTRiskAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, enable_fallback=False),
        )
        resp = agent.run(research_input)
        assert resp.execution_status == "failed"
        assert resp.status == "unavailable"
        assert resp.confidence == "insufficient"
        assert resp.execution_metadata.error_code == "grounding_validation_failed"
        assert resp.execution_metadata.rejected_findings_count == 1
        assert resp.execution_metadata.grounding_passed is False

    def test_validate_raw_strategic_output_rejects_invalid_raw_swot_response(self):
        research_input = _full_research_input()
        parsed, report = validate_raw_strategic_output(
            {"execution_status": "succeeded", "status": "completed", "strengths": "invalid"},
            SWOTRiskAnalysisResponse,
            research_input,
        )
        assert parsed is None
        assert report.is_valid is False
        assert any(i.code == "malformed_output" for i in report.errors)

    def test_cocited_canonical_source_and_mixed_nondirect_claims_cannot_bypass_epistemic_guard(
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
            "summary": "Tests co-cited source ID and mixed non-direct claim bypasses.",
            "confidence": "medium",
            "strengths": [],
            "weaknesses": [],
            "opportunities": [
                # Valid direct fact + backing source must still pass cleanly.
                {
                    "finding_id": "swot_ok_direct",
                    "title": "Direct market fact",
                    "statement": "India retail software market reached $4.0 billion in 2025.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {
                        "canonical_source_ids": [a2_csrc],
                        "claim_ids": [fact_claim.claim_id],
                    },
                    "confidence": "medium",
                },
                # Bypass attempt 1: inference claim + its backing canonical_source_id.
                {
                    "finding_id": "swot_cocited_inf",
                    "title": "Co-cited inference bypass",
                    "statement": "Vyapar lacks AI forecasting.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {
                        "canonical_source_ids": [a3_csrc],
                        "claim_ids": [inf_claim.claim_id],
                    },
                    "confidence": "medium",
                },
                # Bypass attempt 2: derived_estimate + its backing canonical_source_id.
                {
                    "finding_id": "swot_cocited_derived",
                    "title": "Co-cited derived estimate bypass",
                    "statement": "Top-down TAM is $4.0 billion.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {
                        "canonical_source_ids": [a2_csrc],
                        "claim_ids": [derived_claim.claim_id],
                    },
                    "confidence": "medium",
                },
                # Bypass attempt 3: analytical_synthesis + its backing canonical_source_id.
                {
                    "finding_id": "swot_cocited_synth",
                    "title": "Co-cited synthesis bypass",
                    "statement": "Small shops shift to mobile apps.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {
                        "canonical_source_ids": [a2_csrc],
                        "claim_ids": [synth_claim.claim_id],
                    },
                    "confidence": "medium",
                },
                # Bypass attempt 4: mixed inference + derived_estimate claims.
                {
                    "finding_id": "swot_mixed_nondirect",
                    "title": "Mixed non-direct claims bypass",
                    "statement": "Mixed inference and derived estimate as direct fact.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {
                        "claim_ids": [inf_claim.claim_id, derived_claim.claim_id],
                    },
                    "confidence": "medium",
                },
            ],
            "threats": [],
            "technical_risks": [],
            "market_risks": [],
            "financial_risks": [],
            "operational_risks": [],
            "regulatory_risks": [],
            "key_strategic_observations": [],
            "assumptions": [],
            "missing_information": [],
            "limitations": [],
        }

        gemini = _StubProvider("gemini", "gemini-2.5-flash", response_json=json.dumps(payload))
        agent = SWOTRiskAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, enable_fallback=False),
        )
        resp = agent.run(research_input)

        assert [f.finding_id for f in resp.opportunities] == ["swot_ok_direct"]
        assert resp.execution_status == "partial"
        assert resp.execution_metadata.rejected_findings_count == 4
        rejected_by_id = {r.item_id: r for r in resp.execution_metadata.rejected_findings}
        assert "epistemic_upgrade_violation" in rejected_by_id["swot_cocited_inf"].reason_codes
        assert (
            "derived_or_synthesis_cited_as_direct_evidence"
            in rejected_by_id["swot_cocited_derived"].reason_codes
        )
        assert (
            "derived_or_synthesis_cited_as_direct_evidence"
            in rejected_by_id["swot_cocited_synth"].reason_codes
        )
        assert (
            "epistemic_upgrade_violation"
            in rejected_by_id["swot_mixed_nondirect"].reason_codes
        )

    def test_unknown_ids_on_risks_mitigations_observations_assumptions_rejected(
        self,
    ):
        research_input = _full_research_input()
        a3_csrc = research_input.aggregated_research.canonical_source_id_by_origin[
            "agent3:src_vyapar_001"
        ]
        payload = {
            "status": "completed",
            "summary": "Bad IDs across risk, mitigation, observation, and assumption.",
            "confidence": "medium",
            "strengths": [],
            "weaknesses": [],
            "opportunities": [],
            "threats": [],
            "technical_risks": [
                {
                    "risk_id": "risk_bad_src",
                    "title": "Risk citing unknown source",
                    "category": "technical",
                    "description": "Cites unknown source ID.",
                    "epistemic_type": "evidence_backed",
                    "severity": "medium",
                    "likelihood": "medium",
                    "impact": "medium",
                    "evidence_refs": {"canonical_source_ids": ["csrc_unknown_risk"]},
                    "confidence": "medium",
                }
            ],
            "market_risks": [
                {
                    "risk_id": "risk_good_with_bad_mitigation",
                    "title": "Valid risk with bad mitigation citation",
                    "category": "market",
                    "description": "Vyapar overlaps on small-shop billing and inventory.",
                    "epistemic_type": "analytical_inference",
                    "severity": "high",
                    "likelihood": "medium",
                    "impact": "high",
                    "evidence_refs": {"canonical_source_ids": [a3_csrc]},
                    "reasoning_basis": "Derived from Vyapar product source.",
                    "mitigation_recommendations": [
                        {
                            "action": "Mitigation citing unknown claim ID.",
                            "epistemic_type": "strategic_recommendation",
                            "evidence_refs": {"claim_ids": ["clm_unknown_mit"]},
                            "confidence": "low",
                        }
                    ],
                    "confidence": "low",
                }
            ],
            "financial_risks": [],
            "operational_risks": [],
            "regulatory_risks": [],
            "key_strategic_observations": [
                {
                    "finding_id": "obs_bad_claim",
                    "title": "Bad observation",
                    "statement": "Cites unknown claim ID.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {"claim_ids": ["clm_unknown_obs"]},
                    "confidence": "medium",
                }
            ],
            "assumptions": [
                {
                    "statement": "Assumption referencing nonexistent source.",
                    "related_evidence_refs": {"canonical_source_ids": ["csrc_unknown_assump"]},
                }
            ],
            "missing_information": [],
            "limitations": [],
        }
        gemini = _StubProvider("gemini", "gemini-2.5-flash", response_json=json.dumps(payload))
        agent = SWOTRiskAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, enable_fallback=False),
        )
        resp = agent.run(research_input)

        # Valid market risk kept (without bad mitigation); 4 invalid items rejected transparently.
        assert resp.technical_risks == []
        assert len(resp.market_risks) == 1
        assert resp.market_risks[0].mitigation_recommendations == []
        assert resp.key_strategic_observations == []
        assert resp.execution_status == "partial"
        assert resp.execution_metadata.rejected_findings_count == 4
        # Diagnostic error + warning counts must match total grounding_issues exactly.
        meta = resp.execution_metadata
        assert (
            meta.grounding_error_count + meta.grounding_warning_count
            == len(meta.grounding_issues)
        )

    def test_conflicting_evidence_not_silently_reconciled_in_digest_or_live_mode(self):
        research_input = _full_research_input(include_conflict=True)
        digest = build_swot_research_digest(research_input)
        assert len(digest["conflicting_evidence"]) == 1
        conflict = digest["conflicting_evidence"][0]
        assert conflict["resolution_status"] == "unresolved"
        position_values = sorted(p["value"] for p in conflict["positions"])
        assert position_values == [4.0, 10.5]

        # Even if LIVE LLM tries to report status='completed', confidence='high', and no
        # limitations, unresolved conflicts must keep status='partial', cap confidence='low',
        # and surface the unresolved conflict limitation.
        payload = _valid_llm_payload(research_input)
        payload["status"] = "completed"
        payload["confidence"] = "high"
        payload["limitations"] = []
        gemini = _StubProvider("gemini", "gemini-2.5-flash", response_json=json.dumps(payload))
        agent = SWOTRiskAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, enable_fallback=False),
        )
        resp = agent.run(research_input)
        assert resp.status == "partial"
        assert resp.confidence == "low"
        assert any("unresolved numeric research conflict" in lim for lim in resp.limitations)

    def test_live_mode_partial_research_overrides_dishonest_domains_and_discloses_missing_context(
        self,
    ):
        bundle = aggregate_research_outputs(
            agent1_status=AgentStatus.SUCCEEDED,
            agent1_output=_agent1_output(),
            agent2_status=AgentStatus.FAILED,
            agent2_output=None,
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
        digest = build_swot_research_digest(research_input)
        assert digest["startup_context"]["target_geography"] == "unspecified"
        assert digest["startup_context"]["target_customer"] == "unspecified"

        a1_csrc = bundle.canonical_source_id_by_origin["agent1:ev_a1_0001"]
        payload = {
            "status": "completed",
            "summary": "Partial research LIVE response.",
            "confidence": "high",
            "strengths": [
                {
                    "finding_id": "swot_s1",
                    "title": "Mobile billing adoption",
                    "statement": "Small shops are adopting mobile billing.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {"canonical_source_ids": [a1_csrc]},
                    "confidence": "medium",
                }
            ],
            "weaknesses": [],
            "opportunities": [],
            "threats": [],
            "technical_risks": [],
            "market_risks": [],
            "financial_risks": [],
            "operational_risks": [],
            "regulatory_risks": [],
            "key_strategic_observations": [],
            "assumptions": [],
            "missing_information": [],
            "limitations": [],
            # Dishonest LLM claims all 3 domains are available!
            "available_research_domains": [
                "idea_research",
                "market_analysis",
                "competitor_analysis",
            ],
            "missing_research_domains": [],
        }
        gemini = _StubProvider("gemini", "gemini-2.5-flash", response_json=json.dumps(payload))
        agent = SWOTRiskAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, enable_fallback=False),
        )
        resp = agent.run(research_input)

        assert resp.execution_status == "succeeded"
        assert resp.status == "partial"
        assert resp.available_research_domains == ["idea_research"]
        assert resp.missing_research_domains == ["market_analysis", "competitor_analysis"]
        assert len(resp.strengths) == 1
        assert any("Target geography" in m for m in resp.missing_information)
        assert any("Target customer" in m for m in resp.missing_information)
        assert resp.execution_metadata.grounding_passed is True

    def test_live_mode_timeout_fallback_single_provider_timeout_and_schema_invalid_json(self):
        research_input = _full_research_input()
        payload = _valid_llm_payload(research_input)

        # 1. GeminiTimeoutError triggers Groq fallback cleanly.
        gemini_to = _StubProvider("gemini", "g", error=GeminiTimeoutError("timeout"))
        groq_ok = _StubProvider("groq", "q", response_json=json.dumps(payload))
        resp_fb = SWOTRiskAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini_to, fallback_provider=groq_ok),
        ).run(research_input)
        assert resp_fb.execution_status == "succeeded"
        assert resp_fb.execution_metadata.provider == "groq"
        assert resp_fb.execution_metadata.fallback_used is True
        assert resp_fb.execution_metadata.fallback_reason == "timeout"

        # 2. Single-provider timeout (fallback disabled) returns controlled llm_timeout.
        resp_single_to = SWOTRiskAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini_to, enable_fallback=False),
        ).run(research_input)
        assert resp_single_to.execution_status == "failed"
        assert resp_single_to.status == "unavailable"
        assert resp_single_to.execution_metadata.error_code == "llm_timeout"

        # 3. Valid JSON that violates SWOTRiskLLMOutput schema -> invalid_llm_output.
        bad_schema_json = json.dumps(
            {
                "status": "completed",
                "market_risks": [
                    {
                        "risk_id": "r1",
                        "title": "Bad enum",
                        "category": "market",
                        "description": "Invalid severity enum.",
                        "epistemic_type": "assumption_or_hypothesis",
                        "severity": "catastrophic",
                    }
                ],
            }
        )
        gemini_bad = _StubProvider("gemini", "g", response_json=bad_schema_json)
        groq_bad = _StubProvider("groq", "q", response_json=bad_schema_json)
        resp_schema = SWOTRiskAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini_bad, fallback_provider=groq_bad),
        ).run(research_input)
        assert resp_schema.execution_status == "failed"
        assert resp_schema.status == "unavailable"
        assert resp_schema.execution_metadata.error_code == "invalid_llm_output"

    def test_demo_mode_never_invokes_injected_llm_and_agent_has_no_search_or_phase1_imports(
        self,
    ):
        research_input = _full_research_input()
        mock_llm = MagicMock()
        demo_agent = SWOTRiskAgent(mode="demo", llm_service=mock_llm)
        resp = demo_agent.run(research_input)
        assert resp.execution_status == "succeeded"
        mock_llm.generate_structured.assert_not_called()

        # Verify structurally via AST that swot_risk/agent.py imports no search providers
        # and no Agent 1/2/3 runners.
        agent_path = (
            Path(__file__).resolve().parents[2]
            / "app"
            / "agents"
            / "swot_risk"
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
        )
        for mod in imported_modules:
            assert not mod.startswith(forbidden_prefixes), (
                f"SWOTRiskAgent must not import search or Phase 1 agent module: {mod}"
            )

    def test_live_mode_overrides_arbitrary_llm_risk_order_deterministically(self):
        research_input = _full_research_input()
        payload = _valid_llm_payload(research_input)
        # Put low/unassessed risks first and critical risk last in the LLM JSON.
        payload["operational_risks"] = [
            {
                "risk_id": "risk_ops_crit",
                "title": "Critical onboarding failure risk",
                "category": "operational",
                "description": "Hypothesized critical fulfillment bottleneck.",
                "epistemic_type": "assumption_or_hypothesis",
                "severity": "critical",
                "likelihood": "high",
                "impact": "critical",
                "confidence": "low",
            }
        ]
        gemini = _StubProvider("gemini", "gemini-2.5-flash", response_json=json.dumps(payload))
        resp = SWOTRiskAgent(
            mode="live",
            llm_service=LLMFallbackService(primary_provider=gemini, enable_fallback=False),
        ).run(research_input)

        assert resp.execution_status == "succeeded"
        # Critical operational risk must be ranked #1 ahead of high market risk #2,
        # medium technical risk #3, and unassessed financial/regulatory risks #4-5.
        assert [e.risk_id for e in resp.prioritized_risks] == [
            "risk_ops_crit",
            "risk_mkt_1",
            "risk_tech_1",
            "risk_fin_1",
            "risk_reg_1",
        ]
        assert [e.priority_tier for e in resp.prioritized_risks] == [
            "critical",
            "high",
            "medium",
            "unassessed",
            "unassessed",
        ]
