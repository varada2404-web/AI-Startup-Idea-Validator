"""Shared, deterministic, evidence-preserving Phase 2 research digest builder.

Transforms an immutable `Phase2ResearchInput` into a compact, agent-profiled
dictionary suitable for compact JSON serialization without mutating the shared
research input or `AggregatedResearchBundle`.

Design guarantees:
- Pure and deterministic: zero LLM calls, zero network calls, zero input mutation.
- Exact provenance preservation: canonical source IDs (`csrc_...`), claim IDs
  (`clm_...`), conflict IDs (`cnf_...`), original source references, and epistemic
  types are never altered or fabricated.
- Non-silent excerpting: whenever a claim or source snippet is shortened, the
  serialized record explicitly marks `is_truncated=True` and preserves original
  evidence references so shortened text is never presented as complete source text.
- Non-duplicating numeric facts: numeric facts already completely represented by
  an included claim are deduplicated (not omitted); unrepresented facts are
  retained by relevance with no arbitrary low cap, and any budget-driven omissions
  are recorded explicitly with reasons.
- Complete conflict preservation: every conflict record and every referenced
  `canonical_source_id` across all original positions is preserved; when position
  lists exceed `max_positions_per_conflict`, representative positions are chosen
  deterministically alongside original totals and omission metadata.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from app.agents.market_analysis.schemas import EvidenceReliability, NumericMetricType
from app.graph.contracts import (
    AggregatedNumericFact,
    CanonicalClaim,
    CanonicalSourceRecord,
    ConflictingClaimPosition,
    ConflictingEvidenceRecord,
)
from app.graph.phase2_contracts import Phase2ResearchInput

DigestAgentProfile = Literal["swot_risk", "mvp_recommendation", "gtm_strategy"]

DEFAULT_MAX_DIGEST_CHARS = 11_000
DEFAULT_MAX_SOURCES = 12
DEFAULT_MAX_CLAIMS = 15
DEFAULT_MAX_SNIPPET_CHARS = 200
DEFAULT_MAX_CLAIM_CHARS = 220
DEFAULT_MAX_POSITIONS_PER_CONFLICT = 4
DEFAULT_MAX_SNIPPETS_PER_SOURCE = 1

_MIN_CLAIMS_FLOOR = 6
_MIN_SOURCES_FLOOR = 6

_VALID_PROFILES: frozenset[str] = frozenset(
    {"swot_risk", "mvp_recommendation", "gtm_strategy"}
)

# Direct evidence takes precedence over derived estimates / syntheses within a
# category while keeping exact epistemic_type labels verbatim.
_EPISTEMIC_PRIORITY: dict[str, int] = {
    "source_attributed": 0,
    "extracted_fact": 1,
    "derived_estimate": 2,
    "analytical_synthesis": 3,
    "inference": 4,
}

_RELIABILITY_PRIORITY: dict[EvidenceReliability, int] = {
    EvidenceReliability.OFFICIAL_STATISTICS: 0,
    EvidenceReliability.INDUSTRY_REPORT: 1,
    EvidenceReliability.SECONDARY_RESEARCH: 2,
    EvidenceReliability.CUSTOMER_SIGNAL: 3,
    EvidenceReliability.UNVERIFIED: 4,
}

_CONFLICT_TYPE_PRIORITY: dict[str, int] = {
    "numeric_divergence": 0,
    "reported_discrepancy": 1,
    "non_comparable_scope": 2,
}

# Distinct relevance profiles for the three Phase 2 strategic agents.
_CLAIM_RELEVANCE_BY_PROFILE: dict[DigestAgentProfile, dict[str, int]] = {
    "swot_risk": {
        "competitor_weakness": 0,
        "competitor_strength": 1,
        "market_gap": 2,
        "customer_pain_point": 3,
        "demand_signal": 4,
        "market_trend": 5,
        "competitor_offering": 6,
        "competitor_identity": 7,
        "competitor_classification": 8,
        "market_size": 9,
        "market_growth": 10,
        "customer_segment": 11,
        "industry_opportunity": 12,
        "geographic_opportunity": 13,
    },
    "mvp_recommendation": {
        "customer_pain_point": 0,
        "customer_segment": 1,
        "demand_signal": 2,
        "market_gap": 3,
        "competitor_weakness": 4,
        "competitor_offering": 5,
        "competitor_identity": 6,
        "market_trend": 7,
        "industry_opportunity": 8,
        "geographic_opportunity": 9,
        "market_size": 10,
        "market_growth": 11,
        "competitor_strength": 12,
        "competitor_classification": 13,
    },
    "gtm_strategy": {
        "customer_segment": 0,
        "customer_pain_point": 1,
        "demand_signal": 2,
        "geographic_opportunity": 3,
        "competitor_offering": 4,
        "competitor_identity": 5,
        "competitor_strength": 6,
        "competitor_weakness": 7,
        "market_gap": 8,
        "market_size": 9,
        "market_growth": 10,
        "market_trend": 11,
        "industry_opportunity": 12,
        "competitor_classification": 13,
    },
}

_METRIC_RELEVANCE_BY_PROFILE: dict[DigestAgentProfile, dict[NumericMetricType, int]] = {
    "swot_risk": {
        NumericMetricType.MARKET_SIZE: 0,
        NumericMetricType.CAGR: 1,
        NumericMetricType.HISTORICAL_GROWTH: 2,
        NumericMetricType.MARKET_SHARE: 3,
        NumericMetricType.SPENDING_OR_ARPU: 4,
        NumericMetricType.CUSTOMER_COUNT: 5,
    },
    "mvp_recommendation": {
        NumericMetricType.CUSTOMER_COUNT: 0,
        NumericMetricType.SPENDING_OR_ARPU: 1,
        NumericMetricType.MARKET_SIZE: 2,
        NumericMetricType.CAGR: 3,
        NumericMetricType.HISTORICAL_GROWTH: 4,
        NumericMetricType.MARKET_SHARE: 5,
    },
    "gtm_strategy": {
        NumericMetricType.SPENDING_OR_ARPU: 0,
        NumericMetricType.CUSTOMER_COUNT: 1,
        NumericMetricType.MARKET_SHARE: 2,
        NumericMetricType.MARKET_SIZE: 3,
        NumericMetricType.CAGR: 4,
        NumericMetricType.HISTORICAL_GROWTH: 5,
    },
}


def _validate_positive_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer (>= 1).")
    return value


@dataclass(frozen=True)
class Phase2DigestBudget:
    """Immutable deterministic bounds for Phase 2 research digest construction."""

    max_digest_chars: int = DEFAULT_MAX_DIGEST_CHARS
    max_sources: int = DEFAULT_MAX_SOURCES
    max_claims: int = DEFAULT_MAX_CLAIMS
    max_snippet_chars: int = DEFAULT_MAX_SNIPPET_CHARS
    max_claim_chars: int = DEFAULT_MAX_CLAIM_CHARS
    max_positions_per_conflict: int = DEFAULT_MAX_POSITIONS_PER_CONFLICT
    max_snippets_per_source: int = DEFAULT_MAX_SNIPPETS_PER_SOURCE

    def __post_init__(self) -> None:
        _validate_positive_int(self.max_digest_chars, name="max_digest_chars")
        _validate_positive_int(self.max_sources, name="max_sources")
        _validate_positive_int(self.max_claims, name="max_claims")
        _validate_positive_int(self.max_snippet_chars, name="max_snippet_chars")
        _validate_positive_int(self.max_claim_chars, name="max_claim_chars")
        _validate_positive_int(
            self.max_positions_per_conflict,
            name="max_positions_per_conflict",
        )
        _validate_positive_int(
            self.max_snippets_per_source,
            name="max_snippets_per_source",
        )


DEFAULT_PHASE2_DIGEST_BUDGET = Phase2DigestBudget()


def serialize_phase2_digest(digest: Mapping[str, Any]) -> str:
    """Serialize a Phase 2 digest deterministically as compact JSON (no indent bloat)."""
    return json.dumps(digest, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _truncate_text(text: str, limit: int) -> tuple[str, bool]:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned, False
    if limit <= 3:
        return cleaned[:limit], True
    return cleaned[: limit - 3].rstrip() + "...", True


def _dedupe_preserve_order(items: Sequence[str | None]) -> list[str]:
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


def _normalized_opt_str(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned.casefold() if cleaned else None


def _is_numeric_fact_represented_by_claim(
    nf: AggregatedNumericFact,
    claim: CanonicalClaim,
) -> bool:
    """Return True iff `claim` completely represents `nf`'s relevant information."""
    if not nf.claim_id or claim.claim_id != nf.claim_id:
        return False
    if claim.numeric_value is None:
        return False
    if not math.isclose(claim.numeric_value, nf.fact.value, rel_tol=1e-9, abs_tol=1e-9):
        return False
    if claim.metric_type != nf.fact.metric_type:
        return False
    if _normalized_opt_str(claim.unit) != _normalized_opt_str(nf.fact.unit):
        return False
    if _normalized_opt_str(claim.currency) != _normalized_opt_str(nf.fact.currency):
        return False
    if _normalized_opt_str(claim.geography) != _normalized_opt_str(nf.fact.geography):
        return False
    if (
        nf.canonical_source_id is not None
        and nf.canonical_source_id not in claim.canonical_source_ids
    ):
        return False

    period_text = (claim.reporting_period or "").strip().casefold()
    if nf.fact.forecast_period:
        if nf.fact.forecast_period.strip().casefold() not in period_text:
            return False
    if nf.fact.year is not None:
        if str(nf.fact.year) not in period_text:
            return False
    return True


def _select_claims(
    claims: Sequence[CanonicalClaim],
    *,
    profile: DigestAgentProfile,
    max_claims: int,
) -> tuple[list[CanonicalClaim], list[CanonicalClaim]]:
    """Select claims deterministically with category diversity before backfill."""
    if not claims:
        return [], []

    relevance_map = _CLAIM_RELEVANCE_BY_PROFILE[profile]
    indexed = list(enumerate(claims))

    def _claim_rank(pair: tuple[int, CanonicalClaim]) -> tuple[int, int, int]:
        orig_idx, c = pair
        return (
            relevance_map.get(c.category, 99),
            _EPISTEMIC_PRIORITY.get(c.epistemic_type, 99),
            orig_idx,
        )

    by_category: dict[str, list[tuple[int, CanonicalClaim]]] = {}
    for pair in sorted(indexed, key=_claim_rank):
        by_category.setdefault(pair[1].category, []).append(pair)

    ordered_categories = sorted(
        by_category.keys(),
        key=lambda cat: (relevance_map.get(cat, 99), by_category[cat][0][0]),
    )

    selected_pairs: list[tuple[int, CanonicalClaim]] = []
    selected_indices: set[int] = set()

    # Pass 1: round-robin diversity across categories (up to 2 rounds) so high-volume
    # categories (e.g., 28 market_size claims) cannot crowd out customer/competitor signals.
    for round_idx in range(2):
        for cat in ordered_categories:
            if len(selected_pairs) >= max_claims:
                break
            cat_items = by_category[cat]
            if round_idx < len(cat_items):
                pair = cat_items[round_idx]
                if pair[0] not in selected_indices:
                    selected_indices.add(pair[0])
                    selected_pairs.append(pair)

    # Pass 2: backfill remaining slots by strict profile relevance + epistemic priority.
    if len(selected_pairs) < max_claims:
        for pair in sorted(indexed, key=_claim_rank):
            if len(selected_pairs) >= max_claims:
                break
            if pair[0] not in selected_indices:
                selected_indices.add(pair[0])
                selected_pairs.append(pair)

    selected_pairs.sort(key=_claim_rank)
    selected = [c for _, c in selected_pairs]
    omitted = [c for idx, c in indexed if idx not in selected_indices]
    return selected, omitted


def _all_conflict_source_ids(conflict: ConflictingEvidenceRecord) -> list[str]:
    """Return the complete deduplicated union of conflict + position canonical source IDs."""
    ids: list[str] = list(conflict.source_ids)
    for pos in conflict.positions:
        ids.extend(pos.canonical_source_ids)
    return _dedupe_preserve_order(ids)


def _select_representative_positions(
    positions: Sequence[ConflictingClaimPosition],
    *,
    max_positions: int,
) -> list[ConflictingClaimPosition]:
    """Deterministically select representative conflict positions (min/max/distinct scopes)."""
    if len(positions) <= max_positions:
        return list(positions)

    indexed = list(enumerate(positions))
    chosen_indices: list[int] = []
    chosen_set: set[int] = set()

    def _add(idx: int) -> None:
        if idx not in chosen_set and len(chosen_indices) < max_positions:
            chosen_set.add(idx)
            chosen_indices.append(idx)

    numeric_pairs = [(idx, p) for idx, p in indexed if p.value is not None]
    if numeric_pairs:
        min_idx = min(
            numeric_pairs,
            key=lambda pair: (pair[1].value, pair[1].claim_id or "", pair[0]),
        )[0]
        max_idx = max(
            numeric_pairs,
            key=lambda pair: (pair[1].value, -pair[0], pair[1].claim_id or ""),
        )[0]
        _add(min_idx)
        _add(max_idx)

    seen_scopes: set[tuple[str, str | None, str | None, str | None]] = set()
    for idx in chosen_indices:
        p = positions[idx]
        seen_scopes.add((p.agent, p.geography, p.reporting_period, p.unit))

    for idx, p in indexed:
        if len(chosen_indices) >= max_positions:
            break
        scope = (p.agent, p.geography, p.reporting_period, p.unit)
        if scope not in seen_scopes:
            seen_scopes.add(scope)
            _add(idx)

    for idx, _ in indexed:
        if len(chosen_indices) >= max_positions:
            break
        _add(idx)

    chosen_indices.sort()
    return [positions[i] for i in chosen_indices]


def _serialize_conflict_position(pos: ConflictingClaimPosition) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "agent": pos.agent,
        "canonical_source_ids": list(pos.canonical_source_ids),
    }
    if pos.claim_id is not None:
        entry["claim_id"] = pos.claim_id
    if pos.value is not None:
        entry["value"] = pos.value
    if pos.unit is not None:
        entry["unit"] = pos.unit
    if pos.currency is not None:
        entry["currency"] = pos.currency
    if pos.geography is not None:
        entry["geography"] = pos.geography
    if pos.reporting_period is not None:
        entry["reporting_period"] = pos.reporting_period
    return entry


def _serialize_conflict(
    conflict: ConflictingEvidenceRecord,
    *,
    max_positions_per_conflict: int,
    compact_non_comparable: bool = False,
) -> tuple[dict[str, Any], int]:
    """Serialize a conflict record preserving identity, full source_ids, and omission info."""
    all_source_ids = _all_conflict_source_ids(conflict)
    total_positions = len(conflict.positions)
    effective_limit = (
        min(2, max_positions_per_conflict)
        if (compact_non_comparable and conflict.conflict_type == "non_comparable_scope")
        else max_positions_per_conflict
    )
    selected_positions = _select_representative_positions(
        conflict.positions,
        max_positions=effective_limit,
    )
    omitted_positions = total_positions - len(selected_positions)

    entry: dict[str, Any] = {
        "conflict_id": conflict.conflict_id,
        "conflict_type": conflict.conflict_type,
        "resolution_status": conflict.resolution_status,
        "topic": conflict.topic,
        "description": conflict.description,
        "source_ids": all_source_ids,
        "total_positions_count": total_positions,
        "positions": [_serialize_conflict_position(p) for p in selected_positions],
    }
    if omitted_positions > 0:
        entry["omitted_positions_count"] = omitted_positions
        entry["all_source_ids_preserved"] = True
        entry["positions_omission_reason"] = (
            "representative_min_max_scope_subset;all_source_ids_preserved"
        )
    return entry, omitted_positions


def _serialize_claim(
    claim: CanonicalClaim,
    *,
    max_claim_chars: int,
) -> tuple[dict[str, Any], bool]:
    """Serialize a canonical claim without silently modifying source-attributed text."""
    bounded_text, was_truncated = _truncate_text(claim.text, max_claim_chars)
    entry: dict[str, Any] = {
        "claim_id": claim.claim_id,
        "category": claim.category,
        "epistemic_type": claim.epistemic_type,
        "originating_agents": list(claim.originating_agents),
        "canonical_source_ids": list(claim.canonical_source_ids),
        "text": bounded_text,
    }
    if was_truncated:
        entry["is_truncated"] = True
        if claim.epistemic_type in ("source_attributed", "extracted_fact") and (
            claim.original_source_ids
        ):
            entry["original_source_ids"] = list(claim.original_source_ids)
    if claim.subject and claim.subject.casefold() not in (
        claim.category.casefold(),
        claim.metric_type.value.casefold() if claim.metric_type is not None else "",
    ):
        entry["subject"] = claim.subject
    if claim.metric_type is not None:
        entry["metric_type"] = claim.metric_type.value
    if claim.inference_basis:
        entry["inference_basis"] = claim.inference_basis
    if claim.calculation:
        entry["calculation"] = claim.calculation
    if claim.geography:
        entry["geography"] = claim.geography
    if claim.reporting_period:
        entry["reporting_period"] = claim.reporting_period
    if claim.numeric_value is not None:
        entry["numeric_value"] = claim.numeric_value
        if claim.unit is not None:
            entry["unit"] = claim.unit
        if claim.currency is not None:
            entry["currency"] = claim.currency
    return entry, was_truncated


def _serialize_source(
    src: CanonicalSourceRecord,
    *,
    max_snippet_chars: int,
    max_snippets_per_source: int,
) -> tuple[dict[str, Any], int]:
    """Serialize a canonical source with explicit excerpt markers and original IDs."""
    chosen_snippets = []
    seen_agents: set[str] = set()
    seen_texts: set[str] = set()
    for snip in src.snippets:
        if len(chosen_snippets) >= max_snippets_per_source:
            break
        norm_text = snip.text.strip().casefold()
        if not chosen_snippets:
            chosen_snippets.append(snip)
            seen_agents.add(snip.agent)
            seen_texts.add(norm_text)
        elif snip.agent not in seen_agents and norm_text not in seen_texts:
            chosen_snippets.append(snip)
            seen_agents.add(snip.agent)
            seen_texts.add(norm_text)

    serialized_snippets: list[dict[str, Any]] = []
    for snip in chosen_snippets:
        bounded, was_cut = _truncate_text(snip.text, max_snippet_chars)
        is_trunc = bool(snip.is_truncated or was_cut)
        snip_entry: dict[str, Any] = {
            "agent": snip.agent,
            "original_source_id": snip.original_source_id,
            "text": bounded,
        }
        if is_trunc:
            snip_entry["is_truncated"] = True
        serialized_snippets.append(snip_entry)

    omitted_snippets = max(0, len(src.snippets) - len(serialized_snippets))
    entry: dict[str, Any] = {
        "canonical_source_id": src.canonical_source_id,
        "reliability": src.reliability.value if src.reliability is not None else "unrated",
        "contributing_agents": list(src.contributing_agents),
        "snippets": serialized_snippets,
    }
    if src.title:
        entry["title"] = src.title
    if src.domain:
        entry["domain"] = src.domain
    if src.publisher:
        entry["publisher"] = src.publisher
    if src.published_date:
        entry["published_date"] = src.published_date
    if omitted_snippets > 0:
        entry["omitted_snippets_count"] = omitted_snippets
    return entry, omitted_snippets


def _serialize_numeric_fact(nf: AggregatedNumericFact) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "metric_type": nf.fact.metric_type.value,
        "value": nf.fact.value,
    }
    if nf.claim_id is not None:
        entry["claim_id"] = nf.claim_id
    if nf.canonical_source_id is not None:
        entry["canonical_source_id"] = nf.canonical_source_id
    if nf.original_source_id is not None:
        entry["original_source_id"] = nf.original_source_id
    if nf.fact.unit is not None:
        entry["unit"] = nf.fact.unit
    if nf.fact.currency is not None:
        entry["currency"] = nf.fact.currency
    if nf.fact.geography is not None:
        entry["geography"] = nf.fact.geography
    if nf.fact.year is not None:
        entry["year"] = nf.fact.year
    if nf.fact.forecast_period is not None:
        entry["forecast_period"] = nf.fact.forecast_period
    return entry


def _select_sources(
    all_sources: Sequence[CanonicalSourceRecord],
    *,
    selected_claims: Sequence[CanonicalClaim],
    ordered_conflicts: Sequence[ConflictingEvidenceRecord],
    extra_numeric_facts: Sequence[AggregatedNumericFact],
    max_sources: int,
) -> tuple[list[CanonicalSourceRecord], set[str], set[str]]:
    """Select sources aligned to selected claims, conflicts, and multi-agent coverage."""
    sources_by_id = {s.canonical_source_id: s for s in all_sources}
    source_orig_idx = {s.canonical_source_id: idx for idx, s in enumerate(all_sources)}

    claim_ref_order: list[str] = []
    claim_ref_set: set[str] = set()
    for claim in selected_claims:
        for sid in claim.canonical_source_ids:
            if sid in sources_by_id and sid not in claim_ref_set:
                claim_ref_set.add(sid)
                claim_ref_order.append(sid)

    conflict_ref_order: list[str] = []
    conflict_ref_set: set[str] = set()
    for conflict in ordered_conflicts:
        for sid in _all_conflict_source_ids(conflict):
            if sid in sources_by_id and sid not in conflict_ref_set:
                conflict_ref_set.add(sid)
                conflict_ref_order.append(sid)

    fact_ref_order: list[str] = []
    fact_ref_set: set[str] = set()
    for nf in extra_numeric_facts:
        sid = nf.canonical_source_id
        if sid and sid in sources_by_id and sid not in fact_ref_set:
            fact_ref_set.add(sid)
            fact_ref_order.append(sid)

    selected: list[CanonicalSourceRecord] = []
    selected_ids: set[str] = set()

    def _add_sid(sid: str) -> None:
        if sid in sources_by_id and sid not in selected_ids and len(selected) < max_sources:
            selected_ids.add(sid)
            selected.append(sources_by_id[sid])

    # 1. Sources directly cited by selected claims (eliminates dangling claim references).
    for sid in claim_ref_order:
        _add_sid(sid)

    # 2. Ensure at least one source from each contributing research agent (e.g., Agent 1
    #    and Agent 3 sources remain visible even when all claims originated from Agent 2).
    represented_agents: set[str] = {
        agent for src in selected for agent in src.contributing_agents
    }
    for target_agent in ("agent1", "agent3", "agent2"):
        if len(selected) >= max_sources:
            break
        if target_agent in represented_agents:
            continue
        candidates = [
            s
            for s in all_sources
            if target_agent in s.contributing_agents and s.canonical_source_id not in selected_ids
        ]
        if candidates:
            best = min(
                candidates,
                key=lambda s: (
                    0 if s.canonical_source_id in conflict_ref_set else 1,
                    _RELIABILITY_PRIORITY.get(s.reliability, 99)
                    if s.reliability is not None
                    else 99,
                    0 if s.snippets else 1,
                    source_orig_idx[s.canonical_source_id],
                ),
            )
            _add_sid(best.canonical_source_id)
            represented_agents.update(best.contributing_agents)

    # 3. Sources referenced by conflicts (prioritizing numeric_divergence first).
    for sid in conflict_ref_order:
        _add_sid(sid)

    # 4. Sources referenced by unrepresented numeric facts.
    for sid in fact_ref_order:
        _add_sid(sid)

    # 5. Fill remaining budget across underrepresented agents by reliability.
    if len(selected) < max_sources:
        remaining = [s for s in all_sources if s.canonical_source_id not in selected_ids]
        remaining.sort(
            key=lambda s: (
                _RELIABILITY_PRIORITY.get(s.reliability, 99)
                if s.reliability is not None
                else 99,
                -len(s.contributing_agents),
                0 if s.snippets else 1,
                source_orig_idx[s.canonical_source_id],
            )
        )
        for agent in ("agent1", "agent3", "agent2"):
            for src in remaining:
                if len(selected) >= max_sources:
                    break
                if (
                    agent in src.contributing_agents
                    and src.canonical_source_id not in selected_ids
                ):
                    _add_sid(src.canonical_source_id)
                    break
        for src in remaining:
            if len(selected) >= max_sources:
                break
            _add_sid(src.canonical_source_id)

    return selected, claim_ref_set, conflict_ref_set


def _rank_unrepresented_numeric_facts(
    unrepresented: Sequence[AggregatedNumericFact],
    *,
    profile: DigestAgentProfile,
    conflict_claim_ids: set[str],
    conflict_source_ids: set[str],
) -> list[AggregatedNumericFact]:
    metric_rank = _METRIC_RELEVANCE_BY_PROFILE[profile]
    indexed = list(enumerate(unrepresented))
    indexed.sort(
        key=lambda pair: (
            0
            if (
                (pair[1].claim_id and pair[1].claim_id in conflict_claim_ids)
                or (
                    pair[1].canonical_source_id
                    and pair[1].canonical_source_id in conflict_source_ids
                )
            )
            else 1,
            metric_rank.get(pair[1].fact.metric_type, 99),
            0 if pair[1].canonical_source_id else 1,
            pair[0],
        )
    )
    return [nf for _, nf in indexed]


def _partition_numeric_facts(
    all_facts: Sequence[AggregatedNumericFact],
    *,
    selected_claims: Sequence[CanonicalClaim],
    profile: DigestAgentProfile,
    ordered_conflicts: Sequence[ConflictingEvidenceRecord],
) -> tuple[list[AggregatedNumericFact], int]:
    """Separate numeric facts already represented in selected claims from unrepresented ones."""
    selected_claims_by_id = {c.claim_id: c for c in selected_claims}
    conflict_claim_ids: set[str] = {
        pos.claim_id
        for cf in ordered_conflicts
        for pos in cf.positions
        if pos.claim_id is not None
    }
    conflict_source_ids: set[str] = {
        sid for cf in ordered_conflicts for sid in _all_conflict_source_ids(cf)
    }

    represented_count = 0
    unrepresented: list[AggregatedNumericFact] = []
    for nf in all_facts:
        matching_claim = (
            selected_claims_by_id.get(nf.claim_id) if nf.claim_id is not None else None
        )
        if matching_claim is not None and _is_numeric_fact_represented_by_claim(
            nf, matching_claim
        ):
            represented_count += 1
        else:
            unrepresented.append(nf)

    ranked_unrepresented = _rank_unrepresented_numeric_facts(
        unrepresented,
        profile=profile,
        conflict_claim_ids=conflict_claim_ids,
        conflict_source_ids=conflict_source_ids,
    )
    return ranked_unrepresented, represented_count


def _assemble_digest_dict(
    *,
    research_input: Phase2ResearchInput,
    profile: DigestAgentProfile,
    budget: Phase2DigestBudget,
    selected_sources: Sequence[CanonicalSourceRecord],
    selected_claims: Sequence[CanonicalClaim],
    selected_numeric_facts: Sequence[AggregatedNumericFact],
    deduplicated_numeric_facts_count: int,
    omitted_numeric_facts: Sequence[AggregatedNumericFact],
    numeric_fact_omission_reasons: Sequence[str],
    ordered_conflicts: Sequence[ConflictingEvidenceRecord],
    compact_non_comparable: bool,
    max_snippet_chars: int,
    max_claim_chars: int,
    max_snippets_per_source: int,
    extra_omission_reasons: Sequence[str],
) -> dict[str, Any]:
    bundle = research_input.aggregated_research
    readiness = research_input.readiness

    raw_geo = (research_input.target_geography or "").strip()
    raw_customer = (research_input.target_customer or "").strip() or None

    serialized_sources: list[dict[str, Any]] = []
    omitted_snippets_total = 0
    for src in selected_sources:
        s_entry, s_omitted = _serialize_source(
            src,
            max_snippet_chars=max_snippet_chars,
            max_snippets_per_source=max_snippets_per_source,
        )
        serialized_sources.append(s_entry)
        omitted_snippets_total += s_omitted

    serialized_claims: list[dict[str, Any]] = []
    truncated_claims_count = 0
    for claim in selected_claims:
        c_entry, c_trunc = _serialize_claim(claim, max_claim_chars=max_claim_chars)
        serialized_claims.append(c_entry)
        if c_trunc:
            truncated_claims_count += 1

    serialized_conflicts: list[dict[str, Any]] = []
    compacted_conflicts_count = 0
    omitted_conflict_positions_total = 0
    conflict_descriptions: set[str] = set()
    for conflict in ordered_conflicts:
        cf_entry, omitted_pos = _serialize_conflict(
            conflict,
            max_positions_per_conflict=budget.max_positions_per_conflict,
            compact_non_comparable=compact_non_comparable,
        )
        serialized_conflicts.append(cf_entry)
        conflict_descriptions.add(conflict.description.strip().casefold())
        if omitted_pos > 0:
            compacted_conflicts_count += 1
            omitted_conflict_positions_total += omitted_pos

    serialized_numeric_facts = [_serialize_numeric_fact(nf) for nf in selected_numeric_facts]

    # Deduplicate limitations already stated verbatim inside conflicting_evidence
    # (grounding still injects full readiness.required_limitations into final responses).
    deduped_limitations = [
        lim
        for lim in readiness.required_limitations
        if lim.strip().casefold() not in conflict_descriptions
    ]

    truncation_notes: list[str] = []
    total_sources = len(bundle.canonical_sources)
    total_claims = len(bundle.claims)
    total_facts = len(bundle.numeric_facts)
    total_conflicts = len(bundle.conflicting_evidence)

    if len(selected_sources) < total_sources:
        truncation_notes.append(
            f"Included {len(selected_sources)}/{total_sources} canonical sources "
            "(aligned to selected claims, conflicts, and research agents)."
        )
    if len(selected_claims) < total_claims:
        truncation_notes.append(
            f"Included {len(selected_claims)}/{total_claims} {profile}-relevant claims."
        )
    if omitted_numeric_facts:
        reasons_str = ",".join(_dedupe_preserve_order(numeric_fact_omission_reasons))
        truncation_notes.append(
            f"Omitted {len(omitted_numeric_facts)} unrepresented numeric fact(s) of "
            f"{total_facts} ({deduplicated_numeric_facts_count} represented in claims; "
            f"reason:{reasons_str or 'digest_char_budget_exceeded'})."
        )
    if omitted_conflict_positions_total > 0:
        truncation_notes.append(
            f"Preserved all {total_conflicts} conflicts and source_ids; compacted "
            f"{omitted_conflict_positions_total} positions across "
            f"{compacted_conflicts_count} conflict(s)."
        )
    if truncated_claims_count > 0:
        truncation_notes.append(
            f"Marked {truncated_claims_count} claim(s) as truncated excerpts "
            f"(max {max_claim_chars} chars)."
        )
    if omitted_snippets_total > 0:
        truncation_notes.append(
            f"Omitted {omitted_snippets_total} secondary snippet(s)."
        )
    truncation_notes.extend(_dedupe_preserve_order(extra_omission_reasons))

    included_source_ids = {s.canonical_source_id for s in selected_sources}
    dangling_claim_sources = sorted(
        {
            sid
            for c in selected_claims
            for sid in c.canonical_source_ids
            if sid not in included_source_ids
        }
    )

    digest_coverage: dict[str, Any] = {
        "profile": profile,
        "char_budget_target": budget.max_digest_chars,
        "sources": {
            "total": total_sources,
            "included": len(selected_sources),
            "omitted": total_sources - len(selected_sources),
            "omitted_snippets": omitted_snippets_total,
        },
        "claims": {
            "total": total_claims,
            "included": len(selected_claims),
            "omitted": total_claims - len(selected_claims),
            "truncated_excerpts": truncated_claims_count,
        },
        "numeric_facts": {
            "total": total_facts,
            "represented_in_included_claims": deduplicated_numeric_facts_count,
            "included_additional": len(selected_numeric_facts),
            "omitted": len(omitted_numeric_facts),
        },
        "conflicts": {
            "total": total_conflicts,
            "included": len(serialized_conflicts),
            "all_conflict_records_preserved": len(serialized_conflicts) == total_conflicts,
            "all_conflict_source_ids_preserved": True,
            "compacted_conflicts": compacted_conflicts_count,
            "omitted_positions": omitted_conflict_positions_total,
        },
    }
    if omitted_numeric_facts:
        digest_coverage["numeric_facts"]["omission_reasons"] = _dedupe_preserve_order(
            numeric_fact_omission_reasons
        )
    if dangling_claim_sources:
        digest_coverage["sources"]["claim_cited_sources_outside_digest_count"] = len(
            dangling_claim_sources
        )

    startup_context: dict[str, Any] = {
        "original_idea": research_input.original_idea,
        "normalized_idea": research_input.normalized_idea,
        "target_geography": raw_geo or "unspecified",
        "target_customer": raw_customer or "unspecified",
        "context_source": research_input.shared_context.context_source,
    }
    if research_input.shared_context.problem_statement:
        startup_context["problem_statement"] = research_input.shared_context.problem_statement
    if research_input.shared_context.industry_hypothesis:
        startup_context["industry_hypothesis"] = (
            research_input.shared_context.industry_hypothesis
        )
    if research_input.shared_context.business_model_hypothesis:
        startup_context["business_model_hypothesis"] = (
            research_input.shared_context.business_model_hypothesis
        )

    return {
        "startup_context": startup_context,
        "research_coverage": {
            "readiness_level": readiness.readiness_level,
            "overall_evidence_sufficiency": readiness.overall_evidence_sufficiency,
            "usable_for_strategic_analysis": readiness.usable_for_strategic_analysis,
            "available_domains": list(readiness.available_domains),
            "missing_domains": list(readiness.missing_domains),
            "domain_coverage": dict(readiness.domain_coverage),
            "execution_summaries": [
                {
                    "agent": s.agent,
                    "execution_status": s.execution_status.value,
                    "output_valid": s.output_valid,
                    "has_usable_evidence": s.has_usable_evidence,
                    "agent_quality_status": s.agent_quality_status,
                    "source_count": s.source_count,
                    "claim_count": s.claim_count,
                    "numeric_fact_count": s.numeric_fact_count,
                }
                for s in bundle.execution_summaries
            ],
        },
        "canonical_sources": serialized_sources,
        "claims": serialized_claims,
        "numeric_facts": serialized_numeric_facts,
        "conflicting_evidence": serialized_conflicts,
        "phase1_assumptions": list(bundle.assumptions),
        "missing_information": list(bundle.missing_information),
        "research_gaps": list(bundle.research_gaps),
        "limitations": deduped_limitations,
        "digest_coverage": digest_coverage,
        "digest_truncation_notes": truncation_notes,
    }


def _drop_one_unreferenced_source(
    selected_sources: list[CanonicalSourceRecord],
    claim_ref_sids: set[str],
    *,
    min_sources: int,
) -> bool:
    """Drop one lowest-priority unreferenced source while preserving agent coverage."""
    if len(selected_sources) <= min_sources:
        return False
    removable_idx: int | None = None
    for idx in range(len(selected_sources) - 1, -1, -1):
        cand = selected_sources[idx]
        if cand.canonical_source_id in claim_ref_sids:
            continue
        other_agents = {
            a
            for j, other in enumerate(selected_sources)
            if j != idx
            for a in other.contributing_agents
        }
        if all(a in other_agents for a in cand.contributing_agents):
            removable_idx = idx
            break
    if removable_idx is None:
        for idx in range(len(selected_sources) - 1, -1, -1):
            if selected_sources[idx].canonical_source_id not in claim_ref_sids:
                removable_idx = idx
                break
    if removable_idx is None:
        return False
    selected_sources.pop(removable_idx)
    return True


def build_phase2_research_digest(
    research_input: Phase2ResearchInput,
    *,
    profile: DigestAgentProfile,
    budget: Phase2DigestBudget = DEFAULT_PHASE2_DIGEST_BUDGET,
) -> dict[str, Any]:
    """Build a compact, deterministic, evidence-preserving Phase 2 research digest.

    Never mutates `research_input` or `research_input.aggregated_research`.
    """
    if profile not in _VALID_PROFILES:
        raise ValueError(f"Unsupported Phase 2 digest profile: {profile!r}.")

    bundle = research_input.aggregated_research

    # Preserve ALL conflicts, ordered deterministically (numeric_divergence first).
    ordered_conflicts = [
        cf
        for _, cf in sorted(
            enumerate(bundle.conflicting_evidence),
            key=lambda pair: (_CONFLICT_TYPE_PRIORITY.get(pair[1].conflict_type, 99), pair[0]),
        )
    ]

    selected_claims, _ = _select_claims(
        bundle.claims,
        profile=profile,
        max_claims=budget.max_claims,
    )
    ranked_unrepresented_facts, deduped_facts_count = _partition_numeric_facts(
        bundle.numeric_facts,
        selected_claims=selected_claims,
        profile=profile,
        ordered_conflicts=ordered_conflicts,
    )
    selected_numeric_facts = list(ranked_unrepresented_facts)
    omitted_numeric_facts: list[AggregatedNumericFact] = []
    numeric_omission_reasons: list[str] = []

    selected_sources, claim_ref_sids, _ = _select_sources(
        bundle.canonical_sources,
        selected_claims=selected_claims,
        ordered_conflicts=ordered_conflicts,
        extra_numeric_facts=selected_numeric_facts,
        max_sources=budget.max_sources,
    )

    snippet_chars = budget.max_snippet_chars
    claim_chars = budget.max_claim_chars
    snippets_per_source = budget.max_snippets_per_source
    compact_non_comparable = False
    extra_reasons: list[str] = []

    def _build() -> dict[str, Any]:
        return _assemble_digest_dict(
            research_input=research_input,
            profile=profile,
            budget=budget,
            selected_sources=selected_sources,
            selected_claims=selected_claims,
            selected_numeric_facts=selected_numeric_facts,
            deduplicated_numeric_facts_count=deduped_facts_count,
            omitted_numeric_facts=omitted_numeric_facts,
            numeric_fact_omission_reasons=numeric_omission_reasons,
            ordered_conflicts=ordered_conflicts,
            compact_non_comparable=compact_non_comparable,
            max_snippet_chars=snippet_chars,
            max_claim_chars=claim_chars,
            max_snippets_per_source=snippets_per_source,
            extra_omission_reasons=extra_reasons,
        )

    digest = _build()
    if len(serialize_phase2_digest(digest)) <= budget.max_digest_chars:
        return digest

    # Deterministic, balanced budget-guardrail stages:
    # Never drop conflict records, never drop conflict source_ids, never mutate IDs,
    # and never starve claims/sources below healthy diversity floors.

    # Stage 1: Trim least-relevant unrepresented numeric facts until within budget.
    while selected_numeric_facts and (
        len(serialize_phase2_digest(digest)) > budget.max_digest_chars
    ):
        omitted_numeric_facts.append(selected_numeric_facts.pop())
        if "digest_char_budget_exceeded" not in numeric_omission_reasons:
            numeric_omission_reasons.append("digest_char_budget_exceeded")
        digest = _build()

    # Stage 2: Compact secondary snippets (to 1/source) and non_comparable_scope positions
    # (to min/max 2 representatives, keeping all source_ids and numeric_divergence at max 4).
    if snippets_per_source > 1 and (
        len(serialize_phase2_digest(digest)) > budget.max_digest_chars
    ):
        snippets_per_source = 1
        digest = _build()

    if (
        not compact_non_comparable
        and any(cf.conflict_type == "non_comparable_scope" for cf in ordered_conflicts)
        and len(serialize_phase2_digest(digest)) > budget.max_digest_chars
    ):
        compact_non_comparable = True
        digest = _build()

    # Stage 3: Conservatively tighten excerpt bounds before dropping claims/sources
    # (always marking shortened excerpts explicitly with is_truncated=True).
    for next_snip, next_claim in ((160, 180), (140, 160)):
        if len(serialize_phase2_digest(digest)) <= budget.max_digest_chars:
            break
        if snippet_chars > next_snip or claim_chars > next_claim:
            snippet_chars = min(snippet_chars, next_snip)
            claim_chars = min(claim_chars, next_claim)
            digest = _build()

    # Stage 4: Trim unreferenced bonus sources down to floor while preserving agent coverage.
    min_sources_floor = min(_MIN_SOURCES_FLOOR, len(selected_sources))
    while len(serialize_phase2_digest(digest)) > budget.max_digest_chars:
        if not _drop_one_unreferenced_source(
            selected_sources,
            claim_ref_sids,
            min_sources=min_sources_floor,
        ):
            break
        digest = _build()

    # Stage 5: Balanced paired trimming of excess claims + newly unreferenced sources,
    # respecting healthy evidence floors (never starving claims to 1 while holding excess sources).
    min_claims_floor = min(_MIN_CLAIMS_FLOOR, len(selected_claims))
    while (
        len(selected_claims) > min_claims_floor
        and len(serialize_phase2_digest(digest)) > budget.max_digest_chars
    ):
        cat_counts: dict[str, int] = {}
        for c in selected_claims:
            cat_counts[c.category] = cat_counts.get(c.category, 0) + 1
        drop_idx: int | None = None
        for idx in range(len(selected_claims) - 1, -1, -1):
            if cat_counts[selected_claims[idx].category] > 1:
                drop_idx = idx
                break
        if drop_idx is None:
            drop_idx = len(selected_claims) - 1
        selected_claims.pop(drop_idx)

        all_unrep, deduped_facts_count = _partition_numeric_facts(
            bundle.numeric_facts,
            selected_claims=selected_claims,
            profile=profile,
            ordered_conflicts=ordered_conflicts,
        )
        kept_nf_ids = {id(nf) for nf in selected_numeric_facts}
        selected_numeric_facts = [nf for nf in all_unrep if id(nf) in kept_nf_ids]
        omitted_numeric_facts = [nf for nf in all_unrep if id(nf) not in kept_nf_ids]
        if omitted_numeric_facts and (
            "digest_char_budget_exceeded" not in numeric_omission_reasons
        ):
            numeric_omission_reasons.append("digest_char_budget_exceeded")

        claim_ref_sids = {
            sid for c in selected_claims for sid in c.canonical_source_ids
        }
        # Re-align selected sources so every remaining selected claim's cited source
        # stays present in the digest (eliminating any dangling claim->source refs).
        selected_sources, claim_ref_sids, _ = _select_sources(
            bundle.canonical_sources,
            selected_claims=selected_claims,
            ordered_conflicts=ordered_conflicts,
            extra_numeric_facts=selected_numeric_facts,
            max_sources=max(len(claim_ref_sids), min(len(selected_sources), budget.max_sources)),
        )
        _drop_one_unreferenced_source(
            selected_sources,
            claim_ref_sids,
            min_sources=min_sources_floor,
        )
        digest = _build()

    # Stage 6: One final conservative excerpt tightening pass (120/140 chars) if still over.
    if len(serialize_phase2_digest(digest)) > budget.max_digest_chars and (
        snippet_chars > 120 or claim_chars > 140
    ):
        snippet_chars = min(snippet_chars, 120)
        claim_chars = min(claim_chars, 140)
        digest = _build()

    actual_len = len(serialize_phase2_digest(digest))
    if actual_len > budget.max_digest_chars:
        extra_reasons.append(
            f"Retained minimum evidence/conflict floor ({len(selected_sources)} sources, "
            f"{len(selected_claims)} claims, all {len(ordered_conflicts)} conflicts) at "
            f"{actual_len} chars (above soft target {budget.max_digest_chars})."
        )
        digest = _build()
        digest["digest_coverage"]["budget_floor_applied"] = True
        digest["digest_coverage"]["actual_compact_chars"] = len(
            serialize_phase2_digest(digest)
        )

    return digest


__all__ = [
    "DEFAULT_MAX_CLAIM_CHARS",
    "DEFAULT_MAX_CLAIMS",
    "DEFAULT_MAX_DIGEST_CHARS",
    "DEFAULT_MAX_POSITIONS_PER_CONFLICT",
    "DEFAULT_MAX_SNIPPET_CHARS",
    "DEFAULT_MAX_SNIPPETS_PER_SOURCE",
    "DEFAULT_MAX_SOURCES",
    "DEFAULT_PHASE2_DIGEST_BUDGET",
    "DigestAgentProfile",
    "Phase2DigestBudget",
    "build_phase2_research_digest",
    "serialize_phase2_digest",
]
