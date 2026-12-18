"""Deterministic Phase 1 research aggregation and evidence validation layer.

Core Principle: PRESERVE FIRST. EVALUATE SECOND.

Schema-to-Aggregator Mapping (Phase A verified)
-----------------------------------------------
- **Agent 1 (`Agent1RunResponse`)**:
  - Primary sources: `evidence_package.categories[*].evidence_items` (`PackagedEvidence`),
    deduplicated first by `evidence_id` because multi-category items appear in multiple
    `EvidenceCategoryGroup` lists.
  - Supplementary metadata: `search_report.sources` (`SourceRecord`) is consulted ONLY by
    exact verbatim URL match to fill missing `title`/`content_snippet`/`published_date`
    without double-ingesting raw search rows as independent sources.
  - `IdeaBrief` is an LLM interpretation of user input: assumptions and missing info are
    recorded in `bundle.assumptions` / `bundle.missing_information`, NEVER promoted to
    `source_attributed` claims.
- **Agent 2 (`MarketAnalysisResponse`)**:
  - Sources: `evidence` (`MarketEvidenceItem`, sequential IDs `SRC###`). `item.claim` is
    preserved as a verbatim `SourceSnippetRecord` with `is_truncated=item.claim.endswith("...")`.
  - Extracted numeric facts: `item.numeric_facts` (`ExtractedNumericFact`) are preserved in
    `bundle.numeric_facts` AND projected 1-to-1 into
    `CanonicalClaim(epistemic_type="extracted_fact")` linked via `claim_id`.
  - Derived estimates: `market_size.tam/sam/som` and `market_growth.cagr/historical_growth_rate`
    are mapped to `epistemic_type="derived_estimate"`, distinct from extracted facts.
  - Syntheses: `trends`, `primary_segments`, `pain_points`, `demand_signals`,
    `industry_opportunities`, `geographic_opportunities` are mapped to
    `epistemic_type="analytical_synthesis"` with remapped `canonical_source_ids` and no
    fabricated excerpts.
  - Discrepancies: `market_size.discrepancies` and `market_growth.discrepancies` are preserved
    as `conflict_type="reported_discrepancy"`.
- **Agent 3 (`CompetitorReport`)**:
  - Sources: `sources` (`EvidenceSource`, content-hashed `src_<sha256>`), including sources
    with zero claims.
  - Claims: `competitors[*].claims` and `market_gap_claims` (`EvidenceClaim`) preserve exact
    `source_attributed` text or `inference` + `inference_basis` and exact `CanonicalExcerptRef`.
  - Competitor classifications (`competitor_type` + `classification_basis`) are preserved as
    `epistemic_type="inference"` (`category="competitor_classification"`).
  - `summary` is never promoted to a `source_attributed` claim.

Conservative URL Identity Policy
--------------------------------
Only RFC 3986 syntax-safe normalizations are applied when computing canonical source IDs:
- Trim outer whitespace.
- Lowercase scheme (`HTTP` -> `http`, `HTTPS` -> `https`). HTTP and HTTPS stay distinct.
- Lowercase hostname. `www.` and apex domains stay distinct.
- Drop explicit default ports (`:80` for http, `:443` for https); keep non-default ports.
- Preserve path (trailing slashes, repeated slashes, case), query parameters and order,
  and fragments verbatim.
When identity is uncertain, separate canonical source records are retained.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from urllib.parse import urlsplit, urlunsplit

from pydantic import ValidationError

from app.agents.competitor_analysis.schemas import (
    CompetitorProfile,
    CompetitorReport,
    CompetitorSearchStatus,
    EvidenceClaim,
    EvidenceSource,
)
from app.agents.market_analysis.schemas import (
    EvidenceReliability,
    ExtractedNumericFact,
    MarketAnalysisResponse,
    MarketAnalysisStatus,
    MarketEvidenceItem,
    MarketSizeEstimate,
    NumericMetricType,
)
from app.agents.orchestrator.schemas import AgentError, AgentStatus
from app.graph.contracts import (
    AgentExecutionSummary,
    AggregatedNumericFact,
    AggregatedResearchBundle,
    AggregationSummary,
    CanonicalClaim,
    CanonicalExcerptRef,
    CanonicalSourceRecord,
    ClaimCategory,
    ClaimEpistemicType,
    ConflictingClaimPosition,
    ConflictingEvidenceRecord,
    DomainCoverage,
    EvidenceQualitySummary,
    EvidenceSufficiencyLevel,
    ResearchAgentId,
    ResearchDomain,
    SharedInputContext,
    SourceOriginRef,
    SourceSnippetRecord,
)
from app.schemas.agent1 import Agent1OverallStatus, Agent1RunResponse
from app.schemas.evidence import EvidencePackage, PackagedEvidence
from app.schemas.idea import IdeaBrief
from app.schemas.research import SourceRecord

DEFAULT_MONETARY_DIVERGENCE_RATIO = 1.5
DEFAULT_PERCENT_DIVERGENCE_PP = 3.0

_RELIABILITY_RANK: dict[EvidenceReliability, int] = {
    EvidenceReliability.OFFICIAL_STATISTICS: 5,
    EvidenceReliability.INDUSTRY_REPORT: 4,
    EvidenceReliability.SECONDARY_RESEARCH: 3,
    EvidenceReliability.CUSTOMER_SIGNAL: 2,
    EvidenceReliability.UNVERIFIED: 1,
}

_SCALE_MULTIPLIERS: dict[str, float] = {
    "unit": 1.0,
    "units": 1.0,
    "usd": 1.0,
    "inr": 1.0,
    "eur": 1.0,
    "gbp": 1.0,
    "thousand": 1_000.0,
    "k": 1_000.0,
    "lakh": 100_000.0,
    "lakhs": 100_000.0,
    "million": 1_000_000.0,
    "crore": 10_000_000.0,
    "crores": 10_000_000.0,
    "billion": 1_000_000_000.0,
    "trillion": 1_000_000_000_000.0,
}

_MONETARY_METRIC_TYPES = {
    NumericMetricType.MARKET_SIZE,
    NumericMetricType.SPENDING_OR_ARPU,
}
_COUNT_METRIC_TYPES = {
    NumericMetricType.CUSTOMER_COUNT,
}
_PERCENT_METRIC_TYPES = {
    NumericMetricType.CAGR,
    NumericMetricType.HISTORICAL_GROWTH,
    NumericMetricType.MARKET_SHARE,
}

_AGENT3_FIELD_TO_CATEGORY: dict[str, ClaimCategory] = {
    "competitor_identity": "competitor_identity",
    "official_website": "competitor_official_website",
    "description": "competitor_offering",
    "offering": "competitor_offering",
    "strength": "competitor_strength",
    "weakness": "competitor_weakness",
    "market_gap": "market_gap",
}

_WHITESPACE_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Deterministic Identity & Utility Helpers
# ---------------------------------------------------------------------------


def _clean_opt_str(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _normalize_key_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = _WHITESPACE_RE.sub(" ", value).strip().casefold()
    return cleaned or None


def _normalize_float_for_hash(value: float | None) -> str | None:
    if value is None or isinstance(value, bool) or not math.isfinite(value):
        return None
    val = float(value)
    if val == 0.0:
        val = 0.0  # Normalize -0.0 to 0.0
    return f"{val:.12g}"


def _dedupe_strings(items: Sequence[str | None]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in items:
        cleaned = _clean_opt_str(raw)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def _short_hash(prefix: str, payload: object) -> str:
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def conservative_url_identity(url: str) -> str | None:
    """Compute a conservative, RFC 3986 syntax-only URL identity key.

    Preserves HTTP vs HTTPS, `www.` vs non-`www.`, path slashes and trailing
    slashes, all query parameters and order, and fragments. Only trims outer
    whitespace, lowercases scheme and hostname, and drops explicit default
    ports (:80 on http, :443 on https). Returns None for unsupported or
    malformed URLs.
    """
    if not isinstance(url, str):
        return None
    raw = url.strip()
    if not raw:
        return None
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return None

    scheme = parsed.scheme.lower()
    hostname = parsed.hostname
    if not hostname:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None

    if scheme == "mock":
        if (
            hostname.lower() == "demo.invalid"
            and parsed.path.startswith("/legacy/")
            and parsed.port is None
        ):
            return urlunsplit(
                ("mock", "demo.invalid", parsed.path, parsed.query, parsed.fragment)
            )
        return None

    if scheme not in {"http", "https"}:
        return None

    try:
        port = parsed.port
    except ValueError:
        return None

    host_lower = hostname.lower()
    host_fmt = f"[{host_lower}]" if ":" in host_lower else host_lower
    if port is None or (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        netloc = host_fmt
    else:
        netloc = f"{host_fmt}:{port}"

    return urlunsplit((scheme, netloc, parsed.path, parsed.query, parsed.fragment))


def make_canonical_source_id(identity_url: str) -> str:
    """Generate a deterministic `csrc_<16-hex>` ID from a conservative URL identity."""
    digest = hashlib.sha256(identity_url.encode("utf-8")).hexdigest()[:16]
    return f"csrc_{digest}"


def _extract_display_domain(url: str, explicit_domain: str | None = None) -> str | None:
    cleaned = _clean_opt_str(explicit_domain)
    if cleaned:
        host = cleaned.lower()
        return host[4:] if host.startswith("www.") else host
    try:
        parsed = urlsplit(url.strip())
    except ValueError:
        return None
    host = (parsed.hostname or "").lower().strip()
    if not host:
        return None
    return host[4:] if host.startswith("www.") else host


def make_claim_id(
    *,
    category: ClaimCategory,
    epistemic_type: ClaimEpistemicType,
    subject: str | None,
    text: str,
    inference_basis: str | None,
    metric_type: NumericMetricType | None,
    geography: str | None,
    reporting_period: str | None,
    currency: str | None,
    unit: str | None,
    numeric_value: float | None,
) -> str:
    """Generate a deterministic `clm_<16-hex>` ID from normalized claim content & scope."""
    payload = [
        category,
        epistemic_type,
        _normalize_key_text(subject),
        _normalize_key_text(text),
        _normalize_key_text(inference_basis),
        metric_type.value if metric_type is not None else None,
        _normalize_key_text(geography),
        _clean_opt_str(reporting_period),
        _clean_opt_str(currency).upper() if _clean_opt_str(currency) else None,
        _normalize_key_text(unit),
        _normalize_float_for_hash(numeric_value),
    ]
    return _short_hash("clm", payload)


def _metric_to_claim_category(metric_type: NumericMetricType) -> ClaimCategory:
    if metric_type in {NumericMetricType.CAGR, NumericMetricType.HISTORICAL_GROWTH}:
        return "market_growth"
    if metric_type == NumericMetricType.CUSTOMER_COUNT:
        return "customer_segment"
    return "market_size"


def _to_base_scale(value: float | None, unit: str | None) -> float | None:
    if value is None or unit is None or isinstance(value, bool) or not math.isfinite(value):
        return None
    mult = _SCALE_MULTIPLIERS.get(unit.strip().lower())
    if mult is None:
        return None
    scaled = float(value) * mult
    return scaled if math.isfinite(scaled) else None


# ---------------------------------------------------------------------------
# Defensive Output Validation (Preserves Valid Partial Outputs on Failure)
# ---------------------------------------------------------------------------


def _validate_agent1_output(
    output: object,
) -> tuple[Agent1RunResponse | None, bool, bool, list[str]]:
    if output is None:
        return None, False, False, []
    if isinstance(output, Agent1RunResponse):
        pkg = getattr(output, "evidence_package", None)
        meta = getattr(output, "execution_metadata", None)
        idea_brief = getattr(output, "idea_brief", None)
        if not isinstance(pkg, EvidencePackage) or not isinstance(pkg.categories, list):
            return (
                None,
                True,
                False,
                ["Agent 1 returned malformed evidence_package; excluded from trusted evidence."],
            )
        if meta is None or not hasattr(meta, "overall_status"):
            return (
                None,
                True,
                False,
                ["Agent 1 returned malformed execution_metadata; excluded from trusted evidence."],
            )
        if idea_brief is not None and not isinstance(idea_brief, IdeaBrief):
            return (
                None,
                True,
                False,
                ["Agent 1 returned malformed idea_brief; excluded from trusted evidence."],
            )
        return output, True, True, []
    try:
        validated = Agent1RunResponse.model_validate(output)
        return validated, True, True, []
    except (ValidationError, TypeError, ValueError):
        return (
            None,
            True,
            False,
            ["Agent 1 returned malformed output; excluded from trusted evidence."],
        )


def _validate_agent2_output(
    output: object,
) -> tuple[MarketAnalysisResponse | None, bool, bool, list[str]]:
    if output is None:
        return None, False, False, []
    if isinstance(output, MarketAnalysisResponse):
        status_val = getattr(output, "status", None)
        evidence_val = getattr(output, "evidence", None)
        try:
            MarketAnalysisStatus(status_val)
        except (ValueError, TypeError):
            return (
                None,
                True,
                False,
                ["Agent 2 returned invalid status field; excluded from trusted evidence."],
            )
        if evidence_val is not None and not isinstance(evidence_val, list):
            return (
                None,
                True,
                False,
                ["Agent 2 returned malformed evidence list; excluded from trusted evidence."],
            )
        return output, True, True, []
    try:
        validated = MarketAnalysisResponse.model_validate(output)
        return validated, True, True, []
    except (ValidationError, TypeError, ValueError):
        return (
            None,
            True,
            False,
            ["Agent 2 returned malformed output; excluded from trusted evidence."],
        )


def _validate_agent3_output(
    output: object,
) -> tuple[CompetitorReport | None, bool, bool, list[str]]:
    if output is None:
        return None, False, False, []
    if isinstance(output, CompetitorReport):
        if not isinstance(output.sources, list) or not isinstance(output.competitors, list):
            return (
                None,
                True,
                False,
                ["Agent 3 returned malformed CompetitorReport; excluded from trusted evidence."],
            )
        return output, True, True, []
    try:
        validated = CompetitorReport.model_validate(output)
        return validated, True, True, []
    except (ValidationError, TypeError, ValueError):
        return (
            None,
            True,
            False,
            ["Agent 3 returned malformed output; excluded from trusted evidence."],
        )


# ---------------------------------------------------------------------------
# Source Registry Builder
# ---------------------------------------------------------------------------


@dataclass
class _MutableSourceEntry:
    canonical_source_id: str
    canonical_url: str
    url: str
    title: str | None = None
    domain: str | None = None
    publisher: str | None = None
    published_date: str | None = None
    reliability: EvidenceReliability | None = None
    snippets: list[SourceSnippetRecord] = field(default_factory=list)
    origins: list[SourceOriginRef] = field(default_factory=list)
    _origin_keys: set[tuple[str, str]] = field(default_factory=set)
    _snippet_keys: set[tuple[str, str, str]] = field(default_factory=set)


class _SourceRegistryBuilder:
    """Deterministically merges verified conservative-identity duplicate sources."""

    def __init__(self) -> None:
        self._entries_by_id: dict[str, _MutableSourceEntry] = {}
        self._ordered_ids: list[str] = []
        self._origin_to_csrc: dict[str, str] = {}
        self._origin_details: dict[str, tuple[str, str, str | None]] = {}
        self._original_ids_by_agent: dict[ResearchAgentId, list[str]] = {
            "agent1": [],
            "agent2": [],
            "agent3": [],
        }
        self._seen_original_ids: dict[ResearchAgentId, set[str]] = {
            "agent1": set(),
            "agent2": set(),
            "agent3": set(),
        }
        self.limitations: list[str] = []

    def add_source(
        self,
        *,
        agent: ResearchAgentId,
        original_source_id: str,
        url: str,
        title: str | None,
        domain: str | None,
        publisher: str | None,
        published_date: str | None,
        reliability: EvidenceReliability | None,
        snippet_text: str | None,
        snippet_truncated: bool,
        queries: Sequence[str],
        categories: Sequence[str],
    ) -> str | None:
        cleaned_id = _clean_opt_str(original_source_id)
        cleaned_url = _clean_opt_str(url)
        if not cleaned_id or not cleaned_url:
            self.limitations.append(
                f"Skipped {agent} source record missing source_id or URL."
            )
            return None

        identity_url = conservative_url_identity(cleaned_url)
        if identity_url is None:
            self.limitations.append(
                f"Skipped {agent} source '{cleaned_id}' with unsupported or malformed URL."
            )
            return None

        csrc_id = make_canonical_source_id(identity_url)
        origin_key = f"{agent}:{cleaned_id}"
        cleaned_title = _clean_opt_str(title)
        cleaned_domain = _extract_display_domain(cleaned_url, domain)
        cleaned_publisher = _clean_opt_str(publisher)
        cleaned_date = _clean_opt_str(published_date)
        cleaned_queries = _dedupe_strings(queries)
        cleaned_categories = _dedupe_strings(categories)

        entry = self._entries_by_id.get(csrc_id)
        if entry is None:
            entry = _MutableSourceEntry(
                canonical_source_id=csrc_id,
                canonical_url=identity_url,
                url=cleaned_url,
                title=cleaned_title,
                domain=cleaned_domain,
                publisher=cleaned_publisher,
                published_date=cleaned_date,
                reliability=reliability,
            )
            self._entries_by_id[csrc_id] = entry
            self._ordered_ids.append(csrc_id)
        else:
            if entry.title is None and cleaned_title is not None:
                entry.title = cleaned_title
            if entry.domain is None and cleaned_domain is not None:
                entry.domain = cleaned_domain
            if entry.publisher is None and cleaned_publisher is not None:
                entry.publisher = cleaned_publisher
            if entry.published_date is None and cleaned_date is not None:
                entry.published_date = cleaned_date
            if reliability is not None:
                if entry.reliability is None or (
                    _RELIABILITY_RANK[reliability] > _RELIABILITY_RANK[entry.reliability]
                ):
                    entry.reliability = reliability

        origin_pair = (agent, cleaned_id)
        if origin_pair not in entry._origin_keys:
            entry._origin_keys.add(origin_pair)
            entry.origins.append(
                SourceOriginRef(
                    agent=agent,
                    original_source_id=cleaned_id,
                    original_url=cleaned_url,
                    queries=cleaned_queries,
                    categories=cleaned_categories,
                )
            )
        else:
            # Merge additional retrieval queries/categories on the same agent origin.
            for existing_origin in entry.origins:
                if (
                    existing_origin.agent == agent
                    and existing_origin.original_source_id == cleaned_id
                ):
                    existing_origin.queries = _dedupe_strings(
                        [*existing_origin.queries, *cleaned_queries]
                    )
                    existing_origin.categories = _dedupe_strings(
                        [*existing_origin.categories, *cleaned_categories]
                    )
                    break

        cleaned_snippet = _clean_opt_str(snippet_text)
        if cleaned_snippet is not None:
            snippet_key = (agent, cleaned_id, cleaned_snippet)
            if snippet_key not in entry._snippet_keys:
                entry._snippet_keys.add(snippet_key)
                entry.snippets.append(
                    SourceSnippetRecord(
                        agent=agent,
                        original_source_id=cleaned_id,
                        text=cleaned_snippet,
                        is_truncated=snippet_truncated,
                    )
                )

        if cleaned_id not in self._seen_original_ids[agent]:
            self._seen_original_ids[agent].add(cleaned_id)
            self._original_ids_by_agent[agent].append(cleaned_id)

        self._origin_to_csrc[origin_key] = csrc_id
        self._origin_details[origin_key] = (csrc_id, cleaned_url, cleaned_title)
        return csrc_id

    def resolve_origin(
        self, agent: ResearchAgentId, original_source_id: str
    ) -> tuple[str, str, str | None] | None:
        cleaned = _clean_opt_str(original_source_id)
        if not cleaned:
            return None
        return self._origin_details.get(f"{agent}:{cleaned}")

    def agent_source_count(self, agent: ResearchAgentId) -> int:
        return len(self._original_ids_by_agent[agent])

    def build(
        self,
    ) -> tuple[
        list[CanonicalSourceRecord],
        dict[str, list[str]],
        dict[str, str],
        int,
    ]:
        records: list[CanonicalSourceRecord] = []
        total_dups = 0
        for csrc_id in self._ordered_ids:
            entry = self._entries_by_id[csrc_id]
            dup_count = max(0, len(entry.origins) - 1)
            total_dups += dup_count
            records.append(
                CanonicalSourceRecord(
                    canonical_source_id=entry.canonical_source_id,
                    canonical_url=entry.canonical_url,
                    url=entry.url,
                    title=entry.title,
                    domain=entry.domain,
                    publisher=entry.publisher,
                    published_date=entry.published_date,
                    reliability=entry.reliability,
                    snippets=list(entry.snippets),
                    origins=list(entry.origins),
                    duplicate_count=dup_count,
                    contributing_agents=list(dict.fromkeys(o.agent for o in entry.origins)),
                    original_source_ids=[
                        f"{o.agent}:{o.original_source_id}" for o in entry.origins
                    ],
                )
            )
        original_ids_copy: dict[str, list[str]] = {
            agent: list(ids) for agent, ids in self._original_ids_by_agent.items()
        }
        return records, original_ids_copy, dict(self._origin_to_csrc), total_dups


# ---------------------------------------------------------------------------
# Claim Collector (Exact Deduplication & Epistemic Grounding)
# ---------------------------------------------------------------------------


class _ClaimCollector:
    """Collects and deterministically deduplicates exact-match canonical claims."""

    def __init__(self) -> None:
        self._claims_by_id: dict[str, CanonicalClaim] = {}
        self._ordered_ids: list[str] = []
        self._agent_claim_ids: dict[ResearchAgentId, set[str]] = {
            "agent1": set(),
            "agent2": set(),
            "agent3": set(),
        }

    def add_claim(
        self,
        *,
        originating_agent: ResearchAgentId,
        text: str,
        category: ClaimCategory,
        epistemic_type: ClaimEpistemicType,
        subject: str | None = None,
        metric_type: NumericMetricType | None = None,
        canonical_source_ids: Sequence[str] = (),
        original_source_ids: Sequence[str] = (),
        supporting_excerpts: Sequence[CanonicalExcerptRef] = (),
        inference_basis: str | None = None,
        assumptions: Sequence[str] = (),
        calculation: str | None = None,
        geography: str | None = None,
        reporting_period: str | None = None,
        numeric_value: float | None = None,
        normalized_numeric_value: float | None = None,
        unit: str | None = None,
        currency: str | None = None,
    ) -> CanonicalClaim | None:
        cleaned_text = _clean_opt_str(text)
        if not cleaned_text:
            return None

        csrc_ids = _dedupe_strings(canonical_source_ids)
        orig_ids = _dedupe_strings(original_source_ids)
        excerpts = list(supporting_excerpts)
        cleaned_basis = _clean_opt_str(inference_basis)
        cleaned_subject = _clean_opt_str(subject)
        cleaned_geo = _clean_opt_str(geography)
        cleaned_period = _clean_opt_str(reporting_period)
        cleaned_unit = _clean_opt_str(unit)
        cleaned_currency = _clean_opt_str(currency)
        if cleaned_currency:
            cleaned_currency = cleaned_currency.upper()

        claim_id = make_claim_id(
            category=category,
            epistemic_type=epistemic_type,
            subject=cleaned_subject,
            text=cleaned_text,
            inference_basis=cleaned_basis,
            metric_type=metric_type,
            geography=cleaned_geo,
            reporting_period=cleaned_period,
            currency=cleaned_currency,
            unit=cleaned_unit,
            numeric_value=numeric_value,
        )

        existing = self._claims_by_id.get(claim_id)
        if existing is None:
            claim = CanonicalClaim(
                claim_id=claim_id,
                text=cleaned_text,
                category=category,
                epistemic_type=epistemic_type,
                originating_agents=[originating_agent],
                subject=cleaned_subject,
                metric_type=metric_type,
                canonical_source_ids=csrc_ids,
                original_source_ids=orig_ids,
                supporting_excerpts=excerpts,
                inference_basis=cleaned_basis,
                assumptions=_dedupe_strings(assumptions),
                calculation=_clean_opt_str(calculation),
                geography=cleaned_geo,
                reporting_period=cleaned_period,
                numeric_value=numeric_value,
                normalized_numeric_value=normalized_numeric_value,
                unit=cleaned_unit,
                currency=cleaned_currency,
            )
            self._claims_by_id[claim_id] = claim
            self._ordered_ids.append(claim_id)
            self._agent_claim_ids[originating_agent].add(claim_id)
            return claim

        # Exact-match claim merge: preserve all agents, sources, excerpts, and assumptions.
        merged_agents = list(existing.originating_agents)
        if originating_agent not in merged_agents:
            agent_order = {"agent1": 0, "agent2": 1, "agent3": 2}
            merged_agents.append(originating_agent)
            merged_agents.sort(key=lambda name: agent_order[name])

        merged_csrc = _dedupe_strings([*existing.canonical_source_ids, *csrc_ids])
        merged_orig = _dedupe_strings([*existing.original_source_ids, *orig_ids])
        merged_excerpts = list(existing.supporting_excerpts)
        seen_excerpts = {
            (ref.canonical_source_id, ref.agent, ref.original_source_id, ref.excerpt)
            for ref in merged_excerpts
        }
        for ref in excerpts:
            key = (ref.canonical_source_id, ref.agent, ref.original_source_id, ref.excerpt)
            if key not in seen_excerpts:
                seen_excerpts.add(key)
                merged_excerpts.append(ref)

        updated = existing.model_copy(
            update={
                "originating_agents": merged_agents,
                "canonical_source_ids": merged_csrc,
                "original_source_ids": merged_orig,
                "supporting_excerpts": merged_excerpts,
                "assumptions": _dedupe_strings([*existing.assumptions, *assumptions]),
            }
        )
        self._claims_by_id[claim_id] = updated
        self._agent_claim_ids[originating_agent].add(claim_id)
        return updated

    def agent_claim_count(self, agent: ResearchAgentId) -> int:
        return len(self._agent_claim_ids[agent])

    def build(self) -> list[CanonicalClaim]:
        return [self._claims_by_id[cid] for cid in self._ordered_ids]


# ---------------------------------------------------------------------------
# Per-Agent Ingestion Helpers
# ---------------------------------------------------------------------------


def _ingest_agent1(
    output: Agent1RunResponse,
    registry: _SourceRegistryBuilder,
    assumptions: list[str],
    missing_info: list[str],
    research_gaps: list[str],
    agent_limitations: list[str],
) -> None:
    """Ingest Agent 1 packaged sources once; retain IdeaBrief only as context metadata."""
    # Optional exact-URL supplementary lookup from raw search_report.sources.
    raw_by_url: dict[str, SourceRecord] = {}
    search_report = getattr(output, "search_report", None)
    if search_report is not None and isinstance(getattr(search_report, "sources", None), list):
        for raw_src in search_report.sources:
            if isinstance(raw_src, SourceRecord):
                raw_url = _clean_opt_str(raw_src.url)
                if raw_url and raw_url not in raw_by_url:
                    raw_by_url[raw_url] = raw_src

    # Deduplicate PackagedEvidence by evidence_id because EvidencePackager places
    # multi-category items into every matching EvidenceCategoryGroup.
    seen_evidence_ids: set[str] = set()
    for group in output.evidence_package.categories:
        for item in group.evidence_items:
            if not isinstance(item, PackagedEvidence):
                agent_limitations.append("Skipped malformed Agent 1 evidence item.")
                continue
            if item.evidence_id in seen_evidence_ids:
                continue
            seen_evidence_ids.add(item.evidence_id)

            supp = raw_by_url.get(item.url.strip())
            title = item.title or (supp.title if supp is not None else None)
            snippet = item.content_snippet or (supp.content if supp is not None else None)
            pub_date = item.published_date or (supp.published_date if supp is not None else None)
            categories = [
                cat.value if hasattr(cat, "value") else str(cat)
                for cat in (item.matched_categories or [item.research_category])
            ]
            registry.add_source(
                agent="agent1",
                original_source_id=item.evidence_id,
                url=item.url,
                title=title,
                domain=item.domain,
                publisher=None,
                published_date=pub_date,
                reliability=None,
                snippet_text=snippet,
                snippet_truncated=False,
                queries=list(item.originating_queries),
                categories=categories,
            )

    idea_brief = getattr(output, "idea_brief", None)
    if isinstance(idea_brief, IdeaBrief):
        assumptions.extend(idea_brief.assumptions)
        missing_info.extend(idea_brief.missing_information)

    research_plan = getattr(output, "research_plan", None)
    if research_plan is not None:
        assumptions.extend(getattr(research_plan, "assumptions_to_validate", []) or [])
        research_gaps.extend(getattr(research_plan, "research_gaps", []) or [])

    uncovered = getattr(output.evidence_package, "uncovered_categories", None) or []
    for cat in uncovered:
        label = cat.value if hasattr(cat, "value") else str(cat)
        research_gaps.append(f"No Agent 1 sources retrieved for category '{label}'.")

    packaging_errors = getattr(output.evidence_package, "packaging_errors", None) or []
    for err in packaging_errors:
        msg = _clean_opt_str(getattr(err, "message", None))
        if msg:
            agent_limitations.append(msg)

    meta = getattr(output, "execution_metadata", None)
    if meta is not None:
        overall_val = getattr(meta, "overall_status", None)
        if overall_val == Agent1OverallStatus.NO_SOURCES or str(overall_val) == "no_sources":
            agent_limitations.append("Agent 1 completed with zero retrieved sources.")
        elif (
            overall_val == Agent1OverallStatus.PARTIAL_SUCCESS
            or str(overall_val) == "partial_success"
        ):
            agent_limitations.append("Agent 1 completed with partial search coverage.")


def _ingest_agent2(
    output: MarketAnalysisResponse,
    registry: _SourceRegistryBuilder,
    claims: _ClaimCollector,
    numeric_facts: list[AggregatedNumericFact],
    reported_discrepancies: list[tuple[str, str, list[str]]],
    assumptions: list[str],
    missing_info: list[str],
    agent_limitations: list[str],
) -> None:
    """Ingest Agent 2 sources, extracted numeric facts, derived estimates, and syntheses."""
    evidence_items = getattr(output, "evidence", None) or []
    for item in evidence_items:
        if not isinstance(item, MarketEvidenceItem):
            agent_limitations.append("Skipped malformed Agent 2 evidence item.")
            continue
        is_truncated = bool(item.claim and item.claim.endswith("..."))
        categories = [
            cat.value if hasattr(cat, "value") else str(cat) for cat in item.matched_categories
        ]
        csrc_id = registry.add_source(
            agent="agent2",
            original_source_id=item.source_id,
            url=item.url,
            title=item.title or None,
            domain=None,
            publisher=item.publisher,
            published_date=item.published_date,
            reliability=item.reliability,
            snippet_text=item.claim,
            snippet_truncated=is_truncated,
            queries=list(item.matched_queries),
            categories=categories,
        )
        if csrc_id is None:
            continue

        resolved = registry.resolve_origin("agent2", item.source_id)
        assert resolved is not None
        _, orig_url, orig_title = resolved

        # Project every ExtractedNumericFact 1-to-1 into both numeric_facts and an extracted_fact
        # CanonicalClaim so both representations agree strictly.
        for fact in item.numeric_facts:
            if not isinstance(fact, ExtractedNumericFact):
                continue
            period = fact.forecast_period or (str(fact.year) if fact.year is not None else None)
            excerpt_ref = CanonicalExcerptRef(
                canonical_source_id=csrc_id,
                agent="agent2",
                original_source_id=item.source_id,
                original_url=orig_url,
                source_title=orig_title,
                excerpt=fact.raw_excerpt,
            )
            linked_claim = claims.add_claim(
                originating_agent="agent2",
                text=fact.raw_excerpt,
                category=_metric_to_claim_category(fact.metric_type),
                epistemic_type="extracted_fact",
                subject=fact.metric_type.value,
                metric_type=fact.metric_type,
                canonical_source_ids=[csrc_id],
                original_source_ids=[f"agent2:{item.source_id}"],
                supporting_excerpts=[excerpt_ref],
                geography=fact.geography,
                reporting_period=period,
                numeric_value=fact.value,
                normalized_numeric_value=fact.normalized_value,
                unit=fact.unit,
                currency=fact.currency,
            )
            if linked_claim is not None:
                numeric_facts.append(
                    AggregatedNumericFact(
                        canonical_source_id=csrc_id,
                        original_source_id=item.source_id,
                        originating_agent="agent2",
                        claim_id=linked_claim.claim_id,
                        fact=fact,
                    )
                )

    def _remap_agent2_sources(raw_ids: Sequence[str]) -> tuple[list[str], list[str]]:
        csrcs: list[str] = []
        origs: list[str] = []
        for sid in raw_ids:
            res = registry.resolve_origin("agent2", sid)
            if res is not None:
                csrcs.append(res[0])
                origs.append(f"agent2:{sid.strip()}")
        return _dedupe_strings(csrcs), _dedupe_strings(origs)

    # Derived market sizing estimates (TAM / SAM / SOM).
    market_size = getattr(output, "market_size", None)
    if market_size is not None:
        default_currency = _clean_opt_str(getattr(market_size, "currency", None))
        for label, est_attr in (("TAM", "tam"), ("SAM", "sam"), ("SOM", "som")):
            est: MarketSizeEstimate | None = getattr(market_size, est_attr, None)
            if est is None:
                continue
            assumptions.extend(est.assumptions)
            if est.value is None:
                if est.unavailable_reason:
                    missing_info.append(f"{label} unavailable: {est.unavailable_reason}")
                continue
            csrcs, origs = _remap_agent2_sources(est.source_ids)
            if not csrcs:
                agent_limitations.append(
                    f"Omitted derived {label} estimate claim because no referenced Agent 2 "
                    "source_id resolved to a canonical source."
                )
                continue
            est_currency = _clean_opt_str(est.currency) or default_currency
            est_period = str(est.year) if est.year is not None else None
            summary_text = (
                f"{label} ({est.method.value}) for {est.geography}: "
                f"{est.value} {est.unit or ''}"
                + (f" {est_currency}" if est_currency else "")
            ).strip()
            claims.add_claim(
                originating_agent="agent2",
                text=summary_text,
                category="market_size",
                epistemic_type="derived_estimate",
                subject=label,
                metric_type=NumericMetricType.MARKET_SIZE,
                canonical_source_ids=csrcs,
                original_source_ids=origs,
                assumptions=est.assumptions,
                calculation=est.calculation,
                geography=est.geography,
                reporting_period=est_period,
                numeric_value=est.value,
                normalized_numeric_value=_to_base_scale(est.value, est.unit),
                unit=est.unit,
                currency=est_currency,
            )
        for disc in getattr(market_size, "discrepancies", None) or []:
            cleaned_disc = _clean_opt_str(disc)
            if cleaned_disc:
                tam_csrcs, _ = _remap_agent2_sources(
                    getattr(getattr(market_size, "tam", None), "source_ids", []) or []
                )
                reported_discrepancies.append(
                    ("market_size:reported_discrepancy", cleaned_disc, tam_csrcs)
                )

    # Derived growth metrics + analytical trends.
    market_growth = getattr(output, "market_growth", None)
    if market_growth is not None:
        growth_csrcs, growth_origs = _remap_agent2_sources(market_growth.source_ids)
        if market_growth.cagr is not None and growth_csrcs:
            claims.add_claim(
                originating_agent="agent2",
                text=(
                    f"Projected market CAGR: {market_growth.cagr}%"
                    + (
                        f" ({market_growth.forecast_period})"
                        if market_growth.forecast_period
                        else ""
                    )
                ),
                category="market_growth",
                epistemic_type="derived_estimate",
                subject="CAGR",
                metric_type=NumericMetricType.CAGR,
                canonical_source_ids=growth_csrcs,
                original_source_ids=growth_origs,
                reporting_period=market_growth.forecast_period,
                numeric_value=market_growth.cagr,
                normalized_numeric_value=market_growth.cagr / 100.0,
                unit="percent",
            )
        if market_growth.historical_growth_rate is not None and growth_csrcs:
            claims.add_claim(
                originating_agent="agent2",
                text=(
                    "Historical annual market growth rate: "
                    f"{market_growth.historical_growth_rate}%"
                ),
                category="market_growth",
                epistemic_type="derived_estimate",
                subject="historical_growth_rate",
                metric_type=NumericMetricType.HISTORICAL_GROWTH,
                canonical_source_ids=growth_csrcs,
                original_source_ids=growth_origs,
                numeric_value=market_growth.historical_growth_rate,
                normalized_numeric_value=market_growth.historical_growth_rate / 100.0,
                unit="percent",
            )
        for trend in market_growth.trends:
            csrcs, origs = _remap_agent2_sources(trend.source_ids)
            if csrcs:
                claims.add_claim(
                    originating_agent="agent2",
                    text=f"{trend.trend}: {trend.description}",
                    category="market_trend",
                    epistemic_type="analytical_synthesis",
                    subject=trend.trend,
                    canonical_source_ids=csrcs,
                    original_source_ids=origs,
                )
        for disc in getattr(market_growth, "discrepancies", None) or []:
            cleaned_disc = _clean_opt_str(disc)
            if cleaned_disc:
                reported_discrepancies.append(
                    ("market_growth:reported_discrepancy", cleaned_disc, growth_csrcs)
                )

    # Analytical customer & opportunity syntheses.
    customer_analysis = getattr(output, "customer_analysis", None)
    if customer_analysis is not None:
        for seg in customer_analysis.primary_segments:
            csrcs, origs = _remap_agent2_sources(seg.source_ids)
            if csrcs:
                claims.add_claim(
                    originating_agent="agent2",
                    text=f"{seg.name}: {seg.description}",
                    category="customer_segment",
                    epistemic_type="analytical_synthesis",
                    subject=seg.name,
                    canonical_source_ids=csrcs,
                    original_source_ids=origs,
                    geography=seg.geography,
                )
        for pp in customer_analysis.pain_points:
            csrcs, origs = _remap_agent2_sources(pp.source_ids)
            if csrcs:
                claims.add_claim(
                    originating_agent="agent2",
                    text=f"{pp.pain_point}: {pp.evidence_summary}",
                    category="customer_pain_point",
                    epistemic_type="analytical_synthesis",
                    subject=pp.affected_segment or pp.pain_point,
                    canonical_source_ids=csrcs,
                    original_source_ids=origs,
                )
        for sig in customer_analysis.demand_signals:
            csrcs, origs = _remap_agent2_sources(sig.source_ids)
            if csrcs:
                claims.add_claim(
                    originating_agent="agent2",
                    text=f"{sig.signal}: {sig.evidence_summary}",
                    category="demand_signal",
                    epistemic_type="analytical_synthesis",
                    subject=sig.signal_type,
                    canonical_source_ids=csrcs,
                    original_source_ids=origs,
                )

    for opp in getattr(output, "industry_opportunities", None) or []:
        csrcs, origs = _remap_agent2_sources(opp.source_ids)
        if csrcs:
            claims.add_claim(
                originating_agent="agent2",
                text=f"{opp.title}: {opp.description}",
                category="industry_opportunity",
                epistemic_type="analytical_synthesis",
                subject=opp.title,
                canonical_source_ids=csrcs,
                original_source_ids=origs,
            )

    for geo_opp in getattr(output, "geographic_opportunities", None) or []:
        csrcs, origs = _remap_agent2_sources(geo_opp.source_ids)
        if csrcs:
            claims.add_claim(
                originating_agent="agent2",
                text=f"{geo_opp.geography}: {geo_opp.rationale}",
                category="geographic_opportunity",
                epistemic_type="analytical_synthesis",
                subject=geo_opp.geography,
                canonical_source_ids=csrcs,
                original_source_ids=origs,
                geography=geo_opp.geography,
            )

    agent_limitations.extend(getattr(output, "limitations", None) or [])


def _ingest_agent3(
    output: CompetitorReport,
    registry: _SourceRegistryBuilder,
    claims: _ClaimCollector,
    missing_info: list[str],
    research_gaps: list[str],
    agent_limitations: list[str],
) -> None:
    """Ingest Agent 3 sources (including claim-free sources) and strict provenance claims."""
    for src in output.sources:
        if not isinstance(src, EvidenceSource):
            agent_limitations.append("Skipped malformed Agent 3 source record.")
            continue
        queries = [occ.query for occ in src.occurrences if occ.query] or (
            [src.query] if src.query else []
        )
        categories = [occ.category for occ in src.occurrences if occ.category] or (
            [src.category] if src.category else []
        )
        registry.add_source(
            agent="agent3",
            original_source_id=src.source_id,
            url=src.url,
            title=src.title or None,
            domain=None,
            publisher=None,
            published_date=None,
            reliability=None,
            snippet_text=src.text or None,
            snippet_truncated=False,
            queries=queries,
            categories=categories,
        )

    def _map_agent3_claim(ev_claim: EvidenceClaim, subject: str | None) -> None:
        category = _AGENT3_FIELD_TO_CATEGORY.get(ev_claim.field)
        if category is None:
            return
        epistemic: ClaimEpistemicType = (
            "source_attributed" if ev_claim.claim_type == "source_attributed" else "inference"
        )
        csrcs: list[str] = []
        origs: list[str] = []
        excerpts: list[CanonicalExcerptRef] = []
        for ex in ev_claim.source_excerpts:
            resolved = registry.resolve_origin("agent3", ex.source_id)
            if resolved is None:
                continue
            csrc_id, orig_url, orig_title = resolved
            csrcs.append(csrc_id)
            origs.append(f"agent3:{ex.source_id}")
            excerpts.append(
                CanonicalExcerptRef(
                    canonical_source_id=csrc_id,
                    agent="agent3",
                    original_source_id=ex.source_id,
                    original_url=orig_url,
                    source_title=orig_title,
                    excerpt=ex.excerpt,
                )
            )
        if not csrcs or not excerpts:
            agent_limitations.append(
                f"Omitted Agent 3 {ev_claim.field} claim whose cited sources did not resolve."
            )
            return
        claims.add_claim(
            originating_agent="agent3",
            text=ev_claim.text,
            category=category,
            epistemic_type=epistemic,
            subject=subject,
            canonical_source_ids=csrcs,
            original_source_ids=origs,
            supporting_excerpts=excerpts,
            inference_basis=ev_claim.inference_basis if epistemic == "inference" else None,
        )

    for profile in output.competitors:
        if not isinstance(profile, CompetitorProfile):
            continue
        for ev_claim in profile.claims:
            _map_agent3_claim(ev_claim, subject=profile.name)

        # Preserve analytical competitor_type classification explicitly as an inference.
        if profile.classification_basis and profile.claims:
            identity_excerpts: list[CanonicalExcerptRef] = []
            identity_csrcs: list[str] = []
            identity_origs: list[str] = []
            for ev_claim in profile.claims:
                if ev_claim.field != "competitor_identity":
                    continue
                for ex in ev_claim.source_excerpts:
                    resolved = registry.resolve_origin("agent3", ex.source_id)
                    if resolved is None:
                        continue
                    csrc_id, orig_url, orig_title = resolved
                    identity_csrcs.append(csrc_id)
                    identity_origs.append(f"agent3:{ex.source_id}")
                    identity_excerpts.append(
                        CanonicalExcerptRef(
                            canonical_source_id=csrc_id,
                            agent="agent3",
                            original_source_id=ex.source_id,
                            original_url=orig_url,
                            source_title=orig_title,
                            excerpt=ex.excerpt,
                        )
                    )
            if identity_csrcs and identity_excerpts:
                claims.add_claim(
                    originating_agent="agent3",
                    text=f"{profile.name}: classified as '{profile.competitor_type}' competitor.",
                    category="competitor_classification",
                    epistemic_type="inference",
                    subject=profile.name,
                    canonical_source_ids=identity_csrcs,
                    original_source_ids=identity_origs,
                    supporting_excerpts=identity_excerpts,
                    inference_basis=profile.classification_basis,
                )

    for gap_claim in output.market_gap_claims:
        _map_agent3_claim(gap_claim, subject="market_gap")

    for unavail in output.unavailable_information:
        cleaned = _clean_opt_str(unavail)
        if cleaned:
            missing_info.append(f"Competitor analysis unavailable: {cleaned}")
            research_gaps.append(f"Competitor analysis unavailable: {cleaned}")

    if output.evidence_status == "degraded":
        agent_limitations.append(
            "Agent 3 returned degraded sources-only evidence without validated competitor claims."
        )
    elif output.evidence_status == "insufficient":
        agent_limitations.append(
            "Agent 3 reported insufficient competitor evidence."
        )
    if output.errors:
        agent_limitations.extend(output.errors)


# ---------------------------------------------------------------------------
# Deterministic Conflict & Non-Comparable Scope Detection
# ---------------------------------------------------------------------------


def _position_from_claim(claim: CanonicalClaim) -> ConflictingClaimPosition:
    return ConflictingClaimPosition(
        claim_id=claim.claim_id,
        agent=claim.originating_agents[0],
        canonical_source_ids=list(claim.canonical_source_ids),
        value=claim.numeric_value,
        normalized_value=claim.normalized_numeric_value,
        unit=claim.unit,
        currency=claim.currency,
        geography=claim.geography,
        reporting_period=claim.reporting_period,
        excerpt=claim.text,
    )


def _detect_conflicts(
    claims: list[CanonicalClaim],
    reported_discrepancies: list[tuple[str, str, list[str]]],
    *,
    monetary_divergence_ratio: float,
    percent_divergence_pp: float,
) -> list[ConflictingEvidenceRecord]:
    """Detect comparable numeric divergences, non-comparable scopes, and reported discrepancies."""
    conflicts: list[ConflictingEvidenceRecord] = []
    seen_conflict_ids: set[str] = set()

    extracted_numeric = [
        c
        for c in claims
        if c.epistemic_type == "extracted_fact"
        and c.metric_type is not None
        and c.numeric_value is not None
        and c.canonical_source_ids
    ]

    # Group strictly comparable facts: explicit non-null geography + reporting_period
    # (+ explicit currency for monetary metrics). Unit is excluded because normalized_numeric_value
    # aligns compatible scales (e.g. billion vs million in the same currency).
    comparable_groups: dict[tuple[str, str, str, str | None], list[CanonicalClaim]] = {}
    by_metric: dict[NumericMetricType, list[CanonicalClaim]] = {}
    compared_claim_ids: set[str] = set()

    for claim in extracted_numeric:
        assert claim.metric_type is not None
        by_metric.setdefault(claim.metric_type, []).append(claim)
        norm_geo = _normalize_key_text(claim.geography)
        period = _clean_opt_str(claim.reporting_period)
        curr = _clean_opt_str(claim.currency).upper() if _clean_opt_str(claim.currency) else None

        if not norm_geo or not period:
            continue
        if claim.metric_type in _MONETARY_METRIC_TYPES and not curr:
            continue
        if claim.metric_type in (_MONETARY_METRIC_TYPES | _COUNT_METRIC_TYPES):
            if claim.normalized_numeric_value is None or claim.normalized_numeric_value <= 0:
                continue
        key = (claim.metric_type.value, norm_geo, period, curr)
        comparable_groups.setdefault(key, []).append(claim)

    # 1. Comparable numeric divergences across >= 2 distinct canonical sources.
    for (metric_val, norm_geo, period, curr), group in comparable_groups.items():
        distinct_sources = _dedupe_strings(
            [sid for c in group for sid in c.canonical_source_ids]
        )
        if len(distinct_sources) < 2:
            continue

        metric_enum = NumericMetricType(metric_val)
        divergent = False
        detail = ""
        if metric_enum in (_MONETARY_METRIC_TYPES | _COUNT_METRIC_TYPES):
            norm_vals = [
                c.normalized_numeric_value
                for c in group
                if c.normalized_numeric_value is not None and c.normalized_numeric_value > 0
            ]
            if len(norm_vals) >= 2:
                min_v, max_v = min(norm_vals), max(norm_vals)
                ratio = max_v / min_v
                if ratio >= monetary_divergence_ratio:
                    divergent = True
                    detail = f"diverging by {ratio:.2f}x"
        elif metric_enum in _PERCENT_METRIC_TYPES:
            raw_vals = [c.numeric_value for c in group if c.numeric_value is not None]
            if len(raw_vals) >= 2:
                min_v, max_v = min(raw_vals), max(raw_vals)
                diff = abs(max_v - min_v)
                opposite_sign = min_v < 0.0 < max_v
                if diff >= percent_divergence_pp or opposite_sign:
                    divergent = True
                    detail = f"diverging by {diff:.2f} percentage points"

        if not divergent:
            continue

        positions = [_position_from_claim(c) for c in group]
        compared_claim_ids.update(c.claim_id for c in group)
        topic = (
            f"{metric_val}:{norm_geo}:{period}:{curr}"
            if curr
            else f"{metric_val}:{norm_geo}:{period}"
        )
        agents = _dedupe_strings([a for c in group for a in c.originating_agents])
        cid = _short_hash(
            "cnf", ["numeric_divergence", topic, sorted(c.claim_id for c in group)]
        )
        if cid not in seen_conflict_ids:
            seen_conflict_ids.add(cid)
            conflicts.append(
                ConflictingEvidenceRecord(
                    conflict_id=cid,
                    conflict_type="numeric_divergence",
                    topic=topic,
                    description=(
                        f"{len(distinct_sources)} distinct sources report {topic} figures "
                        f"{detail}; all estimates are retained unresolved."
                    ),
                    positions=positions,
                    source_ids=distinct_sources,
                    agents_involved=agents,
                    resolution_status="unresolved",
                )
            )

    # 2. Informational non-comparable scope records when distinct sources report the same
    # metric_type across incompatible geographies, periods, currencies, or unspecified scopes.
    for metric_enum, metric_claims in by_metric.items():
        distinct_metric_sources = _dedupe_strings(
            [sid for c in metric_claims for sid in c.canonical_source_ids]
        )
        if len(distinct_metric_sources) < 2:
            continue
        scope_signatures = {
            (
                _normalize_key_text(c.geography),
                _clean_opt_str(c.reporting_period),
                _clean_opt_str(c.currency).upper() if _clean_opt_str(c.currency) else None,
            )
            for c in metric_claims
        }
        has_missing_scope = any(
            sig[0] is None
            or sig[1] is None
            or (metric_enum in _MONETARY_METRIC_TYPES and sig[2] is None)
            for sig in scope_signatures
        )
        if len(scope_signatures) <= 1 and not has_missing_scope:
            continue

        non_comp_claims = [c for c in metric_claims if c.claim_id not in compared_claim_ids]
        if not non_comp_claims:
            continue
        positions = [_position_from_claim(c) for c in non_comp_claims]
        sources = _dedupe_strings(
            [sid for c in non_comp_claims for sid in c.canonical_source_ids]
        )
        agents = _dedupe_strings([a for c in non_comp_claims for a in c.originating_agents])
        topic = f"{metric_enum.value}:non_comparable_scopes"
        cid = _short_hash(
            "cnf",
            ["non_comparable_scope", topic, sorted(c.claim_id for c in non_comp_claims)],
        )
        if cid not in seen_conflict_ids:
            seen_conflict_ids.add(cid)
            conflicts.append(
                ConflictingEvidenceRecord(
                    conflict_id=cid,
                    conflict_type="non_comparable_scope",
                    topic=topic,
                    description=(
                        f"Retrieved {metric_enum.value} figures span differing or unspecified "
                        "geographies, reporting periods, or currencies and are retained as "
                        "non-comparable rather than merged or treated as contradictory."
                    ),
                    positions=positions,
                    source_ids=sources,
                    agents_involved=agents,
                    resolution_status="non_comparable",
                )
            )

    # 3. Preserve Agent 2 reported discrepancies verbatim without discarding.
    for topic, description, src_ids in reported_discrepancies:
        cid = _short_hash("cnf", ["reported_discrepancy", topic, description])
        if cid not in seen_conflict_ids:
            seen_conflict_ids.add(cid)
            conflicts.append(
                ConflictingEvidenceRecord(
                    conflict_id=cid,
                    conflict_type="reported_discrepancy",
                    topic=topic,
                    description=description,
                    positions=[],
                    source_ids=_dedupe_strings(src_ids),
                    agents_involved=["agent2"],
                    resolution_status="unresolved",
                )
            )

    return conflicts


# ---------------------------------------------------------------------------
# Summary & Coverage Classification Helpers
# ---------------------------------------------------------------------------


def _classify_agent1_coverage(
    *,
    output: Agent1RunResponse | None,
    execution_status: AgentStatus,
    output_valid: bool,
    source_count: int,
) -> tuple[DomainCoverage, str | None, bool]:
    if not output_valid or output is None:
        return "missing", None, False
    overall = getattr(getattr(output, "execution_metadata", None), "overall_status", None)
    quality = overall.value if hasattr(overall, "value") else (str(overall) if overall else None)
    is_partial_exec = quality == Agent1OverallStatus.PARTIAL_SUCCESS.value
    if source_count <= 0 or quality == Agent1OverallStatus.NO_SOURCES.value:
        return "missing", quality, is_partial_exec
    if execution_status == AgentStatus.SUCCEEDED and quality == Agent1OverallStatus.SUCCESS.value:
        return "full", quality, False
    return "partial", quality, is_partial_exec


def _classify_agent2_coverage(
    *,
    output: MarketAnalysisResponse | None,
    execution_status: AgentStatus,
    output_valid: bool,
    source_count: int,
    claim_count: int,
) -> tuple[DomainCoverage, str | None, bool]:
    if not output_valid or output is None:
        return "missing", None, False
    status_val = output.status.value if hasattr(output.status, "value") else str(output.status)
    meta = getattr(output, "execution_metadata", None)
    is_partial_exec = bool(
        getattr(meta, "search_degraded", False) or getattr(meta, "llm_degraded", False)
    )
    if source_count == 0 and claim_count == 0:
        return "missing", status_val, is_partial_exec
    if (
        execution_status == AgentStatus.SUCCEEDED
        and output.status == MarketAnalysisStatus.COMPLETED
        and not is_partial_exec
    ):
        return "full", status_val, False
    return "partial", status_val, is_partial_exec


def _classify_agent3_coverage(
    *,
    output: CompetitorReport | None,
    execution_status: AgentStatus,
    output_valid: bool,
    source_count: int,
    claim_count: int,
) -> tuple[DomainCoverage, str | None, bool]:
    if not output_valid or output is None:
        return "missing", None, False
    quality = output.evidence_status
    is_partial_exec = output.search_status == CompetitorSearchStatus.PARTIAL
    if source_count == 0 and claim_count == 0:
        return "missing", quality, is_partial_exec
    if claim_count == 0 and source_count > 0:
        return "sources_only", quality, is_partial_exec
    if (
        execution_status == AgentStatus.SUCCEEDED
        and quality == "source_attributed"
        and not is_partial_exec
    ):
        return "full", quality, False
    return "partial", quality, is_partial_exec


def _assign_execution_bucket(
    *,
    agent: ResearchAgentId,
    execution_status: AgentStatus,
    output_valid: bool,
    is_partial_exec: bool,
    succeeded_agents: list[ResearchAgentId],
    partial_agents: list[ResearchAgentId],
    failed_agents: list[ResearchAgentId],
) -> None:
    """Partition agents strictly by execution outcome (never by sparse evidence alone)."""
    if execution_status != AgentStatus.SUCCEEDED or not output_valid:
        failed_agents.append(agent)
    elif is_partial_exec:
        partial_agents.append(agent)
    else:
        succeeded_agents.append(agent)


def _overall_sufficiency(
    *,
    usable_for_strategic_analysis: bool,
    domain_coverage: dict[ResearchDomain, DomainCoverage],
    failed_agents: list[ResearchAgentId],
) -> EvidenceSufficiencyLevel:
    if not usable_for_strategic_analysis:
        return "insufficient"
    if (
        not failed_agents
        and all(cov in {"full", "partial"} for cov in domain_coverage.values())
        and any(cov == "full" for cov in domain_coverage.values())
    ):
        return "sufficient"
    return "partial"


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


def aggregate_research_outputs(
    *,
    shared_context: SharedInputContext | None = None,
    agent1_status: AgentStatus = AgentStatus.FAILED,
    agent1_output: object = None,
    agent1_errors: Sequence[AgentError] = (),
    agent2_status: AgentStatus = AgentStatus.FAILED,
    agent2_output: object = None,
    agent2_errors: Sequence[AgentError] = (),
    agent3_status: AgentStatus = AgentStatus.FAILED,
    agent3_output: object = None,
    agent3_errors: Sequence[AgentError] = (),
    monetary_divergence_ratio: float = DEFAULT_MONETARY_DIVERGENCE_RATIO,
    percent_divergence_pp: float = DEFAULT_PERCENT_DIVERGENCE_PP,
) -> AggregatedResearchBundle:
    """Deterministically aggregate Phase 1 outputs into an `AggregatedResearchBundle`.

    - Zero provider calls, zero LLM calls, zero external side effects.
    - Preserves valid partial evidence even when an agent's execution status is FAILED.
    - Enforces conservative URL identity, exact epistemic grounding, and bundle
      referential integrity.
    """
    del shared_context  # Reserved for future context-aware validation without inventing facts.

    registry = _SourceRegistryBuilder()
    claims = _ClaimCollector()
    numeric_facts: list[AggregatedNumericFact] = []
    reported_discrepancies: list[tuple[str, str, list[str]]] = []
    assumptions: list[str] = []
    missing_info: list[str] = []
    research_gaps: list[str] = []

    a1_lims: list[str] = []
    a2_lims: list[str] = []
    a3_lims: list[str] = []

    # 1. Validate outputs defensively (preserving valid partial outputs even on FAILED execution).
    a1_obj, a1_has_out, a1_valid, a1_val_lims = _validate_agent1_output(agent1_output)
    a2_obj, a2_has_out, a2_valid, a2_val_lims = _validate_agent2_output(agent2_output)
    a3_obj, a3_has_out, a3_valid, a3_val_lims = _validate_agent3_output(agent3_output)
    a1_lims.extend(a1_val_lims)
    a2_lims.extend(a2_val_lims)
    a3_lims.extend(a3_val_lims)

    if agent1_status != AgentStatus.SUCCEEDED:
        a1_lims.append(
            f"Agent 1 execution did not succeed (status: {agent1_status.value})."
        )
    if agent2_status != AgentStatus.SUCCEEDED:
        a2_lims.append(
            f"Agent 2 execution did not succeed (status: {agent2_status.value})."
        )
    if agent3_status != AgentStatus.SUCCEEDED:
        a3_lims.append(
            f"Agent 3 execution did not succeed (status: {agent3_status.value})."
        )

    # 2. Ingest valid outputs in fixed deterministic order: agent1 -> agent2 -> agent3.
    if a1_valid and a1_obj is not None:
        _ingest_agent1(
            a1_obj, registry, assumptions, missing_info, research_gaps, a1_lims
        )
    if a2_valid and a2_obj is not None:
        _ingest_agent2(
            a2_obj,
            registry,
            claims,
            numeric_facts,
            reported_discrepancies,
            assumptions,
            missing_info,
            a2_lims,
        )
    if a3_valid and a3_obj is not None:
        _ingest_agent3(
            a3_obj, registry, claims, missing_info, research_gaps, a3_lims
        )

    # 3. Finalize sources, claims, and conflicts.
    canonical_sources, original_source_ids, origin_map, dups_merged = registry.build()
    canonical_claims = claims.build()
    conflicts = _detect_conflicts(
        canonical_claims,
        reported_discrepancies,
        monetary_divergence_ratio=monetary_divergence_ratio,
        percent_divergence_pp=percent_divergence_pp,
    )

    # 4. Build per-agent execution summaries and domain coverage.
    a1_src_cnt = registry.agent_source_count("agent1")
    a2_src_cnt = registry.agent_source_count("agent2")
    a3_src_cnt = registry.agent_source_count("agent3")

    a1_clm_cnt = claims.agent_claim_count("agent1")
    a2_clm_cnt = claims.agent_claim_count("agent2")
    a3_clm_cnt = claims.agent_claim_count("agent3")

    a1_cov, a1_qual, a1_partial_exec = _classify_agent1_coverage(
        output=a1_obj,
        execution_status=agent1_status,
        output_valid=a1_valid,
        source_count=a1_src_cnt,
    )
    a2_cov, a2_qual, a2_partial_exec = _classify_agent2_coverage(
        output=a2_obj,
        execution_status=agent2_status,
        output_valid=a2_valid,
        source_count=a2_src_cnt,
        claim_count=a2_clm_cnt,
    )
    a3_cov, a3_qual, a3_partial_exec = _classify_agent3_coverage(
        output=a3_obj,
        execution_status=agent3_status,
        output_valid=a3_valid,
        source_count=a3_src_cnt,
        claim_count=a3_clm_cnt,
    )

    execution_summaries = [
        AgentExecutionSummary(
            agent="agent1",
            execution_status=agent1_status,
            has_output=a1_has_out,
            output_valid=a1_valid,
            has_usable_evidence=a1_valid and (a1_src_cnt > 0 or a1_clm_cnt > 0),
            agent_quality_status=a1_qual,
            source_count=a1_src_cnt,
            claim_count=a1_clm_cnt,
            numeric_fact_count=0,
            limitations=_dedupe_strings(a1_lims),
            error_codes=_dedupe_strings([e.code for e in agent1_errors]),
        ),
        AgentExecutionSummary(
            agent="agent2",
            execution_status=agent2_status,
            has_output=a2_has_out,
            output_valid=a2_valid,
            has_usable_evidence=a2_valid and (a2_src_cnt > 0 or a2_clm_cnt > 0),
            agent_quality_status=a2_qual,
            source_count=a2_src_cnt,
            claim_count=a2_clm_cnt,
            numeric_fact_count=len(numeric_facts),
            limitations=_dedupe_strings(a2_lims),
            error_codes=_dedupe_strings([e.code for e in agent2_errors]),
        ),
        AgentExecutionSummary(
            agent="agent3",
            execution_status=agent3_status,
            has_output=a3_has_out,
            output_valid=a3_valid,
            has_usable_evidence=a3_valid and (a3_src_cnt > 0 or a3_clm_cnt > 0),
            agent_quality_status=a3_qual,
            source_count=a3_src_cnt,
            claim_count=a3_clm_cnt,
            numeric_fact_count=0,
            limitations=_dedupe_strings(a3_lims),
            error_codes=_dedupe_strings([e.code for e in agent3_errors]),
        ),
    ]

    succeeded_agents: list[ResearchAgentId] = []
    partial_agents: list[ResearchAgentId] = []
    failed_agents: list[ResearchAgentId] = []
    for agent_id, exec_status, valid, partial_exec in (
        ("agent1", agent1_status, a1_valid, a1_partial_exec),
        ("agent2", agent2_status, a2_valid, a2_partial_exec),
        ("agent3", agent3_status, a3_valid, a3_partial_exec),
    ):
        _assign_execution_bucket(
            agent=agent_id,
            execution_status=exec_status,
            output_valid=valid,
            is_partial_exec=partial_exec,
            succeeded_agents=succeeded_agents,
            partial_agents=partial_agents,
            failed_agents=failed_agents,
        )

    domain_coverage: dict[ResearchDomain, DomainCoverage] = {
        "idea_research": a1_cov,
        "market_analysis": a2_cov,
        "competitor_analysis": a3_cov,
    }
    available_domains: list[ResearchDomain] = [
        domain for domain, cov in domain_coverage.items() if cov != "missing"
    ]
    missing_domains: list[ResearchDomain] = [
        domain for domain, cov in domain_coverage.items() if cov == "missing"
    ]

    all_limitations = _dedupe_strings(
        [*a1_lims, *a2_lims, *a3_lims, *registry.limitations]
    )
    unresolved_count = sum(
        1 for conflict in conflicts if conflict.resolution_status == "unresolved"
    )
    usable = any(s.has_usable_evidence for s in execution_summaries)

    summary = AggregationSummary(
        succeeded_agents=succeeded_agents,
        partial_agents=partial_agents,
        failed_agents=failed_agents,
        domain_coverage=domain_coverage,
        available_domains=available_domains,
        missing_domains=missing_domains,
        total_canonical_sources=len(canonical_sources),
        duplicate_sources_merged=dups_merged,
        total_claims=len(canonical_claims),
        unresolved_conflicts_count=unresolved_count,
        evidence_limitations=all_limitations,
        usable_for_strategic_analysis=usable,
    )

    quality_summary = EvidenceQualitySummary(
        overall_sufficiency=_overall_sufficiency(
            usable_for_strategic_analysis=usable,
            domain_coverage=domain_coverage,
            failed_agents=failed_agents,
        ),
        total_canonical_sources=len(canonical_sources),
        agent_evidence_notes={
            "agent1": a1_qual or agent1_status.value,
            "agent2": a2_qual or agent2_status.value,
            "agent3": a3_qual or agent3_status.value,
        },
    )

    return AggregatedResearchBundle(
        execution_summaries=execution_summaries,
        canonical_sources=canonical_sources,
        original_source_ids=original_source_ids,
        canonical_source_id_by_origin=origin_map,
        claims=canonical_claims,
        numeric_facts=numeric_facts,
        assumptions=_dedupe_strings(assumptions),
        missing_information=_dedupe_strings(missing_info),
        research_gaps=_dedupe_strings(research_gaps),
        conflicting_evidence=conflicts,
        limitations=all_limitations,
        evidence_quality_summary=quality_summary,
        research_statuses={
            "agent1": agent1_status,
            "agent2": agent2_status,
            "agent3": agent3_status,
        },
        summary=summary,
    )


__all__ = [
    "DEFAULT_MONETARY_DIVERGENCE_RATIO",
    "DEFAULT_PERCENT_DIVERGENCE_PP",
    "aggregate_research_outputs",
    "conservative_url_identity",
    "make_canonical_source_id",
    "make_claim_id",
]
