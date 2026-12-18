"""Focused offline tests for Step 7A: Phase 2 digest optimization & Gemini schema refinements.

Performs ZERO live network calls. Verifies:
- Option A default budget bounds and strict parameter validation.
- Immutability and identity preservation of shared `Phase2ResearchInput`.
- Agent-specific relevance profiles across SWOT, MVP, and GTM.
- SWOT claim-aligned source selection and truncation-note propagation fixes.
- Mandatory evidence preservation:
  - Numeric facts deduplication vs complete retention with no arbitrary low cap.
  - Complete conflict preservation (all conflict records & all source_ids across omitted positions).
  - Explicit non-silent excerpt markers (`is_truncated=True`) on shortened claims and snippets.
- Compact JSON serialization (no indent=2 whitespace bloat) in SWOT/MVP/GTM user prompts.
- Gemini schema metadata stripping (preserving actual `title`/`description` model fields and
  all validation constraints) and thread-safe `(model, schema)` FSA rejection caching.
- Compact Groq fallback behavior (does not append full Pydantic JSON schema).
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from google.genai import errors as genai_errors
from pydantic import BaseModel, Field

from app.agents.gtm_strategy.agent import (
    _format_user_prompt as gtm_format_user_prompt,
)
from app.agents.gtm_strategy.agent import (
    build_gtm_research_digest,
)
from app.agents.gtm_strategy.schemas import GTMStrategyLLMOutput
from app.agents.market_analysis.schemas import (
    EvidenceReliability,
    ExtractedNumericFact,
    NumericMetricType,
)
from app.agents.mvp_recommendation.agent import (
    _format_user_prompt as mvp_format_user_prompt,
)
from app.agents.mvp_recommendation.agent import (
    build_mvp_research_digest,
)
from app.agents.mvp_recommendation.schemas import MVPRecommendationLLMOutput
from app.agents.orchestrator.schemas import AgentStatus, StartupSubmission
from app.agents.swot_risk._phase2_schemas import SWOTRiskLLMOutput
from app.agents.swot_risk.agent import (
    SWOTRiskAgent,
    build_swot_research_digest,
)
from app.agents.swot_risk.agent import (
    _format_user_prompt as swot_format_user_prompt,
)
from app.graph.context import prepare_shared_input_context
from app.graph.contracts import (
    AgentExecutionSummary,
    AggregatedNumericFact,
    AggregatedResearchBundle,
    AggregationSummary,
    CanonicalClaim,
    CanonicalExcerptRef,
    CanonicalSourceRecord,
    ConflictingClaimPosition,
    ConflictingEvidenceRecord,
    EvidenceQualitySummary,
    SourceOriginRef,
    SourceSnippetRecord,
)
from app.graph.grounding import build_phase2_research_input
from app.graph.phase2_contracts import Phase2ResearchInput
from app.graph.phase2_digest import (
    DEFAULT_MAX_CLAIM_CHARS,
    DEFAULT_MAX_CLAIMS,
    DEFAULT_MAX_DIGEST_CHARS,
    DEFAULT_MAX_POSITIONS_PER_CONFLICT,
    DEFAULT_MAX_SNIPPET_CHARS,
    DEFAULT_MAX_SOURCES,
    DEFAULT_PHASE2_DIGEST_BUDGET,
    Phase2DigestBudget,
    build_phase2_research_digest,
    serialize_phase2_digest,
)
from app.providers.gemini import (
    GeminiProvider,
    GeminiUnavailableError,
    _append_schema_instruction,
    _compact_json_schema,
)
from app.providers.groq import GroqProvider
from app.providers.llm_router import LLMFallbackService

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_source(
    idx: int,
    *,
    agent: str = "agent2",
    snippet_text: str | None = None,
    reliability: EvidenceReliability | None = EvidenceReliability.INDUSTRY_REPORT,
    is_truncated: bool = False,
) -> CanonicalSourceRecord:
    sid = f"csrc_{idx:016x}"
    orig_id = f"SRC{idx:03d}" if agent == "agent2" else f"ev_{agent}_{idx:03d}"
    url = f"https://example{idx}.org/report-{idx}"
    text = snippet_text or f"Evidence snippet {idx} describing market and customer dynamics."
    return CanonicalSourceRecord(
        canonical_source_id=sid,
        canonical_url=url,
        url=url,
        title=f"Report {idx}",
        domain=f"example{idx}.org",
        reliability=reliability,
        snippets=[
            SourceSnippetRecord(
                agent=agent,  # type: ignore[arg-type]
                original_source_id=orig_id,
                text=text,
                is_truncated=is_truncated,
            )
        ],
        origins=[
            SourceOriginRef(
                agent=agent,  # type: ignore[arg-type]
                original_source_id=orig_id,
                original_url=url,
            )
        ],
        duplicate_count=0,
        contributing_agents=[agent],
        original_source_ids=[f"{agent}:{orig_id}"],
    )


def _make_claim(
    idx: int,
    *,
    category: str = "market_size",
    epistemic_type: str = "extracted_fact",
    source_ids: list[str] | None = None,
    text: str | None = None,
    agent: str = "agent2",
    metric_type: NumericMetricType | None = None,
    numeric_value: float | None = None,
    unit: str | None = None,
    currency: str | None = None,
    geography: str | None = None,
    reporting_period: str | None = None,
    normalized_numeric_value: float | None = None,
) -> CanonicalClaim:
    sids = source_ids or ["csrc_0000000000000001"]
    claim_text = text or f"Claim {idx} for category {category}."
    src_num = int(sids[0].split("_")[1], 16)
    orig_id = f"SRC{src_num:03d}" if agent == "agent2" else f"ev_{agent}_{src_num:03d}"
    excerpts = [
        CanonicalExcerptRef(
            canonical_source_id=sids[0],
            agent=agent,  # type: ignore[arg-type]
            original_source_id=orig_id,
            original_url=f"https://example{src_num}.org/report-{src_num}",
            excerpt=claim_text,
        )
    ]
    return CanonicalClaim(
        claim_id=f"clm_{idx:016x}",
        text=claim_text,
        category=category,  # type: ignore[arg-type]
        epistemic_type=epistemic_type,  # type: ignore[arg-type]
        originating_agents=[agent],  # type: ignore[list-item]
        metric_type=metric_type,
        canonical_source_ids=sids,
        original_source_ids=[f"{agent}:{orig_id}"],
        supporting_excerpts=excerpts if epistemic_type != "analytical_synthesis" else [],
        geography=geography,
        reporting_period=reporting_period,
        numeric_value=numeric_value,
        normalized_numeric_value=normalized_numeric_value,
        unit=unit,
        currency=currency,
    )


def _make_research_input(
    *,
    sources: list[CanonicalSourceRecord],
    claims: list[CanonicalClaim],
    numeric_facts: list[AggregatedNumericFact] | None = None,
    conflicts: list[ConflictingEvidenceRecord] | None = None,
    limitations: list[str] | None = None,
) -> Phase2ResearchInput:
    submission = StartupSubmission(
        idea="AI inventory co-pilot for independent grocery stores",
        target_geography="India",
        target_customer="Independent kirana shop owners",
    )
    shared_ctx = prepare_shared_input_context(submission)
    facts = numeric_facts or []
    confs = conflicts or []
    lims = limitations or []
    a1_src = sum(1 for s in sources if "agent1" in s.contributing_agents)
    a2_src = sum(1 for s in sources if "agent2" in s.contributing_agents)
    a3_src = sum(1 for s in sources if "agent3" in s.contributing_agents)
    bundle = AggregatedResearchBundle(
        execution_summaries=[
            AgentExecutionSummary(
                agent="agent1",
                execution_status=AgentStatus.SUCCEEDED,
                has_output=True,
                output_valid=True,
                has_usable_evidence=a1_src > 0,
                source_count=a1_src,
            ),
            AgentExecutionSummary(
                agent="agent2",
                execution_status=AgentStatus.SUCCEEDED,
                has_output=True,
                output_valid=True,
                has_usable_evidence=(a2_src > 0 or len(claims) > 0),
                source_count=a2_src,
                claim_count=len(claims),
                numeric_fact_count=len(facts),
            ),
            AgentExecutionSummary(
                agent="agent3",
                execution_status=AgentStatus.SUCCEEDED,
                has_output=True,
                output_valid=True,
                has_usable_evidence=a3_src > 0,
                source_count=a3_src,
            ),
        ],
        canonical_sources=sources,
        claims=claims,
        numeric_facts=facts,
        conflicting_evidence=confs,
        limitations=lims,
        evidence_quality_summary=EvidenceQualitySummary(
            overall_sufficiency="sufficient",
            total_canonical_sources=len(sources),
        ),
        research_statuses={
            "agent1": AgentStatus.SUCCEEDED,
            "agent2": AgentStatus.SUCCEEDED,
            "agent3": AgentStatus.SUCCEEDED,
        },
        summary=AggregationSummary(
            succeeded_agents=["agent1", "agent2", "agent3"],
            domain_coverage={
                "idea_research": "full",
                "market_analysis": "full",
                "competitor_analysis": "full",
            },
            available_domains=["idea_research", "market_analysis", "competitor_analysis"],
            missing_domains=[],
            total_canonical_sources=len(sources),
            total_claims=len(claims),
            unresolved_conflicts_count=sum(
                1 for c in confs if c.resolution_status == "unresolved"
            ),
            evidence_limitations=lims,
            usable_for_strategic_analysis=True,
        ),
    )
    return build_phase2_research_input(
        submission=submission,
        shared_context=shared_ctx,
        aggregated_research=bundle,
    )


# ---------------------------------------------------------------------------
# 1. Budget Defaults, Validation & Shared Input Immutability
# ---------------------------------------------------------------------------


class TestBudgetAndImmutability:
    def test_option_a_defaults_and_validation(self):
        b = DEFAULT_PHASE2_DIGEST_BUDGET
        assert b.max_digest_chars == 11_000 == DEFAULT_MAX_DIGEST_CHARS
        assert b.max_sources == 12 == DEFAULT_MAX_SOURCES
        assert b.max_claims == 15 == DEFAULT_MAX_CLAIMS
        assert b.max_snippet_chars == 200 == DEFAULT_MAX_SNIPPET_CHARS
        assert b.max_claim_chars == 220 == DEFAULT_MAX_CLAIM_CHARS
        assert b.max_positions_per_conflict == 4 == DEFAULT_MAX_POSITIONS_PER_CONFLICT

        with pytest.raises(ValueError):
            Phase2DigestBudget(max_digest_chars=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            Phase2DigestBudget(max_sources=0)
        with pytest.raises(ValueError):
            Phase2DigestBudget(max_claims=-5)

    def test_shared_phase2_research_input_is_never_mutated_across_all_three_agents(self):
        sources = [_make_source(i, agent="agent1" if i <= 3 else "agent2") for i in range(1, 7)]
        claims = [
            _make_claim(
                1,
                category="customer_pain_point",
                epistemic_type="source_attributed",
                source_ids=[sources[3].canonical_source_id],
                text="A" * 350,
            ),
            _make_claim(
                2,
                category="competitor_weakness",
                epistemic_type="source_attributed",
                source_ids=[sources[4].canonical_source_id],
                text="B" * 350,
            ),
        ]
        research_input = _make_research_input(sources=sources, claims=claims)
        snapshot_before = copy.deepcopy(research_input.model_dump(mode="json"))

        d_swot = build_swot_research_digest(research_input)
        d_mvp = build_mvp_research_digest(research_input)
        d_gtm = build_gtm_research_digest(research_input)

        assert research_input.model_dump(mode="json") == snapshot_before
        assert d_swot["digest_coverage"]["profile"] == "swot_risk"
        assert d_mvp["digest_coverage"]["profile"] == "mvp_recommendation"
        assert d_gtm["digest_coverage"]["profile"] == "gtm_strategy"


# ---------------------------------------------------------------------------
# 2. Agent-Specific Relevance Profiles & SWOT Fixes
# ---------------------------------------------------------------------------


class TestProfilesAndSWOTFixes:
    def test_distinct_relevance_profiles_order_claims_per_agent_focus(self):
        src = _make_source(1)
        claims = [
            _make_claim(1, category="market_size", source_ids=[src.canonical_source_id]),
            _make_claim(2, category="competitor_weakness", source_ids=[src.canonical_source_id]),
            _make_claim(3, category="customer_pain_point", source_ids=[src.canonical_source_id]),
            _make_claim(4, category="customer_segment", source_ids=[src.canonical_source_id]),
        ]
        ri = _make_research_input(sources=[src], claims=claims)

        swot_cats = [c["category"] for c in build_swot_research_digest(ri)["claims"]]
        mvp_cats = [c["category"] for c in build_mvp_research_digest(ri)["claims"]]
        gtm_cats = [c["category"] for c in build_gtm_research_digest(ri)["claims"]]

        assert swot_cats[0] == "competitor_weakness"
        assert mvp_cats[0] == "customer_pain_point"
        assert gtm_cats[0] == "customer_segment"

    def test_category_diversity_prevents_market_size_crowding_out_other_categories(self):
        src = _make_source(1)
        claims = [
            _make_claim(i, category="market_size", source_ids=[src.canonical_source_id])
            for i in range(1, 26)
        ] + [
            _make_claim(26, category="customer_pain_point", source_ids=[src.canonical_source_id]),
            _make_claim(27, category="customer_segment", source_ids=[src.canonical_source_id]),
            _make_claim(28, category="demand_signal", source_ids=[src.canonical_source_id]),
            _make_claim(29, category="competitor_weakness", source_ids=[src.canonical_source_id]),
        ]
        ri = _make_research_input(sources=[src], claims=claims)
        digest = build_swot_research_digest(ri)
        included_cats = {c["category"] for c in digest["claims"]}
        assert {
            "customer_pain_point",
            "customer_segment",
            "demand_signal",
            "competitor_weakness",
            "market_size",
        }.issubset(included_cats)

    def test_swot_claim_aligned_source_selection_eliminates_dangling_refs(self):
        # 20 unreferenced Agent 1 sources appear BEFORE the 3 Agent 2 sources cited by claims.
        a1_sources = [_make_source(i, agent="agent1") for i in range(1, 21)]
        a2_sources = [_make_source(i, agent="agent2") for i in range(21, 24)]
        a3_sources = [_make_source(24, agent="agent3")]
        claims = [
            _make_claim(
                i,
                category="customer_pain_point",
                source_ids=[a2_sources[i].canonical_source_id],
            )
            for i in range(3)
        ]
        ri = _make_research_input(
            sources=[*a1_sources, *a2_sources, *a3_sources],
            claims=claims,
        )
        digest = build_swot_research_digest(ri)
        digest_sids = {s["canonical_source_id"] for s in digest["canonical_sources"]}
        claim_sids = {sid for c in digest["claims"] for sid in c["canonical_source_ids"]}

        # Zero dangling claim -> source references, AND Agent 1 / Agent 3 still represented.
        assert claim_sids.issubset(digest_sids)
        represented_agents = {
            a for s in digest["canonical_sources"] for a in s["contributing_agents"]
        }
        assert {"agent1", "agent2", "agent3"}.issubset(represented_agents)

    def test_swot_live_run_propagates_digest_truncation_notes_into_limitations(self):
        sources = [_make_source(i, agent="agent2") for i in range(1, 20)]
        claims = [
            _make_claim(
                1,
                category="customer_pain_point",
                epistemic_type="source_attributed",
                source_ids=[sources[0].canonical_source_id],
            )
        ]
        ri = _make_research_input(sources=sources, claims=claims)

        payload = {
            "status": "completed",
            "summary": "Grounded SWOT summary.",
            "confidence": "medium",
            "strengths": [
                {
                    "finding_id": "swot_s1",
                    "title": "Validated pain",
                    "statement": "Claim 1 confirms acute customer pain.",
                    "epistemic_type": "evidence_backed",
                    "evidence_refs": {"claim_ids": [claims[0].claim_id]},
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
        }

        class _StubProvider:
            provider_name = "gemini"

            def get_model(self) -> str:
                return "gemini-test"

            def generate_json(self, prompt: str, **kwargs: object) -> str:
                # Confirm compact JSON serialization (no indent=2 formatting).
                assert "\n  " not in prompt
                return json.dumps(payload)

        agent = SWOTRiskAgent(
            mode="live",
            llm_service=LLMFallbackService(
                primary_provider=_StubProvider(),
                enable_fallback=False,
            ),
        )
        resp = agent.run(ri)
        assert resp.execution_status == "succeeded"
        assert any("12/19 canonical sources" in lim for lim in resp.limitations)


# ---------------------------------------------------------------------------
# 3. Mandatory Refinement 1 — Evidence Preservation Rules
# ---------------------------------------------------------------------------


class TestEvidencePreservationRefinements:
    def test_numeric_facts_deduplicate_when_represented_and_have_no_arbitrary_cap_of_6(self):
        src = _make_source(1)
        # 2 high-priority non-numeric claims + 11 numeric claims linked 1-to-1 to numeric facts.
        # With max_claims=3, ONLY 1 numeric claim (c3) is included in `claims` (deduplicated!),
        # leaving 10 unrepresented numeric facts — ALL 10 must be retained (no arbitrary cap of 6!).
        non_num_claims = [
            _make_claim(1, category="customer_segment", source_ids=[src.canonical_source_id]),
            _make_claim(2, category="customer_pain_point", source_ids=[src.canonical_source_id]),
        ]
        num_claims: list[CanonicalClaim] = []
        facts: list[AggregatedNumericFact] = []
        for idx in range(3, 14):  # 11 numeric facts
            fact_obj = ExtractedNumericFact(
                metric_type=NumericMetricType.SPENDING_OR_ARPU,
                value=float(idx * 10),
                unit="usd",
                currency="USD",
                geography="India",
                year=2024,
                raw_excerpt=f"Average merchant spend was USD {idx * 10} in 2024.",
            )
            c = _make_claim(
                idx,
                category="market_size",
                epistemic_type="extracted_fact",
                source_ids=[src.canonical_source_id],
                text=fact_obj.raw_excerpt,
                metric_type=fact_obj.metric_type,
                numeric_value=fact_obj.value,
                normalized_numeric_value=fact_obj.normalized_value,
                unit=fact_obj.unit,
                currency=fact_obj.currency,
                geography=fact_obj.geography,
                reporting_period="2024",
            )
            num_claims.append(c)
            facts.append(
                AggregatedNumericFact(
                    canonical_source_id=src.canonical_source_id,
                    original_source_id="SRC001",
                    originating_agent="agent2",
                    claim_id=c.claim_id,
                    fact=fact_obj,
                )
            )

        ri = _make_research_input(
            sources=[src],
            claims=[*non_num_claims, *num_claims],
            numeric_facts=facts,
        )
        budget = Phase2DigestBudget(max_claims=3, max_digest_chars=11_000)
        digest = build_phase2_research_digest(ri, profile="gtm_strategy", budget=budget)

        nf_cov = digest["digest_coverage"]["numeric_facts"]
        assert nf_cov["total"] == 11
        assert nf_cov["represented_in_included_claims"] == 1
        assert nf_cov["included_additional"] == 10
        assert nf_cov["omitted"] == 0
        included_claim_ids = {c["claim_id"] for c in digest["claims"]}
        retained_nf_claim_ids = {nf["claim_id"] for nf in digest["numeric_facts"]}
        # Zero duplication between claims and numeric_facts, and ALL 10 unrepresented kept!
        assert included_claim_ids.isdisjoint(retained_nf_claim_ids)
        assert len(digest["numeric_facts"]) == 10

    def test_numeric_fact_budget_omissions_are_explicitly_recorded_with_reasons(self):
        src = _make_source(1)
        claims: list[CanonicalClaim] = [
            _make_claim(1, category="customer_segment", source_ids=[src.canonical_source_id])
        ]
        facts: list[AggregatedNumericFact] = []
        for i in range(2, 32):
            fact_obj = ExtractedNumericFact(
                metric_type=NumericMetricType.MARKET_SIZE,
                value=float(i),
                unit="billion",
                currency="USD",
                geography="India",
                year=2024,
                raw_excerpt=f"Estimated market size USD {i} billion in 2024.",
            )
            c = _make_claim(
                i,
                category="market_size",
                epistemic_type="extracted_fact",
                source_ids=[src.canonical_source_id],
                text=fact_obj.raw_excerpt,
                metric_type=fact_obj.metric_type,
                numeric_value=fact_obj.value,
                normalized_numeric_value=fact_obj.normalized_value,
                unit=fact_obj.unit,
                currency=fact_obj.currency,
                geography=fact_obj.geography,
                reporting_period="2024",
            )
            claims.append(c)
            facts.append(
                AggregatedNumericFact(
                    canonical_source_id=src.canonical_source_id,
                    original_source_id="SRC001",
                    originating_agent="agent2",
                    claim_id=c.claim_id,
                    fact=fact_obj,
                )
            )
        ri = _make_research_input(sources=[src], claims=claims, numeric_facts=facts)
        tight = Phase2DigestBudget(max_claims=3, max_digest_chars=3_500)
        digest = build_phase2_research_digest(ri, profile="swot_risk", budget=tight)

        nf_cov = digest["digest_coverage"]["numeric_facts"]
        assert nf_cov["omitted"] > 0
        assert "digest_char_budget_exceeded" in nf_cov["omission_reasons"]
        assert any(
            "Omitted" in note and "numeric fact" in note
            for note in digest["digest_truncation_notes"]
        )

    def test_conflicts_preserve_all_records_total_positions_and_all_source_ids(self):
        sources = [_make_source(i) for i in range(1, 13)]
        claims = [
            _make_claim(
                i,
                category="market_size",
                source_ids=[sources[i - 1].canonical_source_id],
                metric_type=NumericMetricType.MARKET_SIZE,
                numeric_value=float(i * 1.5),
                unit="billion",
                currency="USD",
                geography="India" if i % 2 == 0 else "Global",
                reporting_period=str(2020 + (i % 5)),
            )
            for i in range(1, 13)
        ]
        positions = [
            ConflictingClaimPosition(
                claim_id=claims[i - 1].claim_id,
                agent="agent2",
                canonical_source_ids=[sources[i - 1].canonical_source_id],
                value=float(i * 1.5),
                unit="billion",
                currency="USD",
                geography="India" if i % 2 == 0 else "Global",
                reporting_period=str(2020 + (i % 5)),
            )
            for i in range(1, 13)
        ]
        conflict = ConflictingEvidenceRecord(
            conflict_id="cnf_large_test_01",
            conflict_type="numeric_divergence",
            resolution_status="unresolved",
            topic="market_size:india:USD",
            description="12 competing market size figures retained unresolved.",
            source_ids=[sources[0].canonical_source_id],  # intentionally partial on record
            positions=positions,
        )
        ri = _make_research_input(sources=sources, claims=claims, conflicts=[conflict])
        digest = build_swot_research_digest(ri)

        assert len(digest["conflicting_evidence"]) == 1
        cf = digest["conflicting_evidence"][0]
        assert cf["conflict_id"] == "cnf_large_test_01"
        assert cf["total_positions_count"] == 12
        assert len(cf["positions"]) == 4
        assert cf["omitted_positions_count"] == 8
        assert cf["all_source_ids_preserved"] is True
        assert cf["positions_omission_reason"]

        # Min and max values must be preserved in deterministic representatives.
        pos_values = [p["value"] for p in cf["positions"]]
        assert min(pos_values) == 1.5
        assert max(pos_values) == 18.0

        # ALL 12 canonical source IDs across omitted & retained positions MUST be preserved.
        expected_all_sids = {s.canonical_source_id for s in sources}
        assert set(cf["source_ids"]) == expected_all_sids

    def test_shortened_source_attributed_claims_and_snippets_are_explicitly_marked(self):
        long_snippet = "Verified market report sentence. " * 20
        long_claim = "Direct verbatim quote from industry filing. " * 15
        src = _make_source(1, snippet_text=long_snippet)
        claim = _make_claim(
            1,
            category="demand_signal",
            epistemic_type="source_attributed",
            source_ids=[src.canonical_source_id],
            text=long_claim,
        )
        ri = _make_research_input(sources=[src], claims=[claim])
        digest = build_mvp_research_digest(ri)

        d_src = digest["canonical_sources"][0]
        d_snip = d_src["snippets"][0]
        assert d_snip["is_truncated"] is True
        assert d_snip["original_source_id"] == "SRC001"
        assert len(d_snip["text"]) <= DEFAULT_MAX_SNIPPET_CHARS

        d_claim = digest["claims"][0]
        assert d_claim["is_truncated"] is True
        assert d_claim["epistemic_type"] == "source_attributed"
        assert d_claim["canonical_source_ids"] == [src.canonical_source_id]
        assert d_claim["original_source_ids"] == ["agent2:SRC001"]
        assert len(d_claim["text"]) <= DEFAULT_MAX_CLAIM_CHARS

    def test_user_prompts_use_compact_json_without_indent_bloat(self):
        src = _make_source(1)
        claim = _make_claim(1, source_ids=[src.canonical_source_id])
        ri = _make_research_input(sources=[src], claims=[claim])

        for builder, formatter in (
            (build_swot_research_digest, swot_format_user_prompt),
            (build_mvp_research_digest, mvp_format_user_prompt),
            (build_gtm_research_digest, gtm_format_user_prompt),
        ):
            digest = builder(ri)
            prompt = formatter(digest)
            start = prompt.index("<<<PHASE1_RESEARCH_DIGEST_START>>>\n") + len(
                "<<<PHASE1_RESEARCH_DIGEST_START>>>\n"
            )
            end = prompt.index("\n<<<PHASE1_RESEARCH_DIGEST_END>>>")
            raw_json = prompt[start:end]
            assert "\n" not in raw_json
            assert raw_json == serialize_phase2_digest(digest)
            assert json.loads(raw_json)["startup_context"]["target_geography"] == "India"


# ---------------------------------------------------------------------------
# 4. Gemini Schema Stripping & FSA Rejection Cache + Compact Groq Fallback
# ---------------------------------------------------------------------------


class _ModelWithTitleAndDescriptionFields(BaseModel):
    """Test model that literally has fields named `title` and `description`."""

    title: str = Field(..., min_length=1, max_length=100, description="Actual title field.")
    description: str = Field(..., min_length=5, description="Actual description field.")
    severity: str = Field(..., pattern="^(low|high)$", description="Severity enum.")


class TestGeminiSchemaRefinementsAndGroqCompactness:
    def test_compact_schema_strips_metadata_but_preserves_title_and_description_properties(self):
        compacted = _compact_json_schema(_ModelWithTitleAndDescriptionFields)
        assert "title" not in compacted
        assert "description" not in compacted
        props = compacted["properties"]
        assert isinstance(props, dict)
        # Actual model fields named `title` and `description` MUST remain intact!
        assert "title" in props
        assert "description" in props
        assert props["title"]["minLength"] == 1
        assert props["title"]["maxLength"] == 100
        assert "description" not in props["title"]
        assert "title" not in props["title"]
        assert props["description"]["minLength"] == 5
        assert props["severity"]["pattern"] == "^(low|high)$"
        assert compacted["required"] == ["title", "description", "severity"]

    @pytest.mark.parametrize(
        "schema_cls",
        [SWOTRiskLLMOutput, MVPRecommendationLLMOutput, GTMStrategyLLMOutput],
    )
    def test_phase2_schemas_shrink_by_over_20_percent_and_keep_required_and_title_fields(
        self, schema_cls: type[BaseModel]
    ):
        raw_json = json.dumps(schema_cls.model_json_schema(), separators=(",", ":"))
        compacted_dict = _compact_json_schema(schema_cls)
        compact_json = json.dumps(compacted_dict, separators=(",", ":"))

        assert len(compact_json) < len(raw_json) * 0.80
        # Verify nested $defs keep actual `title`/`description` properties wherever defined.
        raw_defs = schema_cls.model_json_schema().get("$defs", {})
        compact_defs = compacted_dict.get("$defs", {})
        assert set(compact_defs.keys()) == set(raw_defs.keys())
        for def_name, raw_def in raw_defs.items():
            if "properties" in raw_def:
                assert set(compact_defs[def_name]["properties"].keys()) == set(
                    raw_def["properties"].keys()
                )
            if "required" in raw_def:
                assert compact_defs[def_name]["required"] == raw_def["required"]

    def test_gemini_caches_schema_complexity_rejection_and_skips_second_400_roundtrip(self):
        provider = GeminiProvider(api_key="test-key", model="gemini-3.5-flash-lite")
        fake_client = MagicMock()
        captured_configs: list[object] = []

        complexity_err = genai_errors.APIError(
            400,
            {
                "error": {
                    "message": (
                        "The specified schema produces a constraint that has too many states."
                    )
                }
            },
        )
        ok_resp = SimpleNamespace(
            text='{"title":"ok","description":"valid desc","severity":"low"}',
            usage_metadata=SimpleNamespace(
                prompt_token_count=100, candidates_token_count=20, total_tokens=120
            ),
        )

        def _fake_generate_content(*, model: str, contents: str, config: object) -> object:
            captured_configs.append(config)
            if getattr(config, "response_schema", None) is not None:
                raise complexity_err
            return ok_resp

        fake_client.models.generate_content.side_effect = _fake_generate_content

        with patch.object(provider, "_create_client", return_value=fake_client):
            assert not provider.is_schema_complexity_cached(_ModelWithTitleAndDescriptionFields)
            out1 = provider.generate_json(
                "prompt 1",
                system_instruction="sys",
                response_schema=_ModelWithTitleAndDescriptionFields,
            )
            assert json.loads(out1)["title"] == "ok"
            assert provider.is_schema_complexity_cached(_ModelWithTitleAndDescriptionFields)
            assert len(captured_configs) == 2  # 1st attempt (400) + JSON-only retry

            # Second call MUST skip the guaranteed 400 round-trip (only 1 SDK call!).
            out2 = provider.generate_json(
                "prompt 2",
                system_instruction="sys",
                response_schema=_ModelWithTitleAndDescriptionFields,
            )
            assert json.loads(out2)["title"] == "ok"
            assert len(captured_configs) == 3  # Only 1 additional call!
            assert getattr(captured_configs[2], "response_schema", None) is None
            sys_inst = getattr(captured_configs[2], "system_instruction", "")
            assert '"properties":{"title":' in sys_inst
            assert "Actual title field." not in sys_inst

    def test_gemini_does_not_cache_non_complexity_errors_like_503(self):
        provider = GeminiProvider(api_key="test-key", model="gemini-3.5-flash-lite")
        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = genai_errors.APIError(
            503,
            {"error": {"message": "This model is currently experiencing high demand."}},
        )

        with patch.object(provider, "_create_client", return_value=fake_client):
            with pytest.raises(GeminiUnavailableError):
                provider.generate_json(
                    "prompt",
                    system_instruction="sys",
                    response_schema=_ModelWithTitleAndDescriptionFields,
                )

        assert not provider.is_schema_complexity_cached(_ModelWithTitleAndDescriptionFields)

    def test_groq_fallback_keeps_instructions_compact_without_appending_full_schema(self):
        provider = GroqProvider(api_key="test-key", model="openai/gpt-oss-20b")
        fake_client = MagicMock()
        captured_messages: list[list[dict[str, str]]] = []

        def _fake_create(**kwargs: object) -> object:
            captured_messages.append(kwargs["messages"])  # type: ignore[arg-type]
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok":true}'))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        fake_client.chat.completions.create.side_effect = _fake_create

        with patch.object(provider, "_create_client", return_value=fake_client):
            raw = provider.generate_json(
                "user payload",
                system_instruction="Return ONLY valid JSON.",
                response_schema=GTMStrategyLLMOutput,
            )

        assert raw == '{"ok":true}'
        sys_msg = captured_messages[0][0]["content"]
        assert sys_msg == "Return ONLY valid JSON."
        assert "$defs" not in sys_msg
        assert len(_append_schema_instruction("sys", GTMStrategyLLMOutput)) > 15_000
