"""Deterministic Python TAM, SAM, SOM, and market growth calculations (zero LLM calls)."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from statistics import median

from app.agents.market_analysis.schemas import (
    ExtractedNumericFact,
    MarketEvidenceItem,
    MarketGrowth,
    MarketSizeBreakdown,
    MarketSizeEstimate,
    MarketSizingMethod,
    NumericMetricType,
)


def _format_monetary_amount(base_value: float, currency: str) -> tuple[float, str]:
    """Scale a non-negative monetary amount into human-readable units."""
    if not math.isfinite(base_value) or base_value < 0:
        raise ValueError("Monetary amount must be finite and non-negative.")

    if base_value >= 1_000_000_000_000.0:
        return round(base_value / 1_000_000_000_000.0, 4), "trillion"
    if base_value >= 1_000_000_000.0:
        return round(base_value / 1_000_000_000.0, 4), "billion"
    if base_value >= 1_000_000.0:
        return round(base_value / 1_000_000.0, 4), "million"
    if base_value >= 1_000.0:
        return round(base_value / 1_000.0, 4), "thousand"
    return round(base_value, 2), currency


def _validate_positive_finite(value: float, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a numeric value.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError(f"{name} must be a positive finite number.")
    return numeric


def _validate_ratio(value: float, name: str) -> float:
    numeric = _validate_positive_finite(value, name)
    if numeric > 1.0:
        raise ValueError(f"{name} must be between 0 and 1 (inclusive).")
    return numeric


@dataclass(frozen=True)
class _SourcedFact:
    source_id: str
    fact: ExtractedNumericFact


def _collect_facts(
    evidence: list[MarketEvidenceItem],
    metric_type: NumericMetricType,
) -> list[_SourcedFact]:
    collected: list[_SourcedFact] = []
    for item in evidence:
        for fact in item.numeric_facts:
            if fact.metric_type == metric_type:
                collected.append(_SourcedFact(source_id=item.source_id, fact=fact))
    return collected


def _select_currency(
    evidence: list[MarketEvidenceItem],
    preferred_currency: str | None,
) -> str:
    monetary_currencies: list[str] = []
    for item in evidence:
        for fact in item.numeric_facts:
            if fact.currency:
                monetary_currencies.append(fact.currency.upper())
    if preferred_currency:
        pref = preferred_currency.strip().upper()
        if not monetary_currencies or pref in monetary_currencies:
            return pref
    if monetary_currencies:
        return Counter(monetary_currencies).most_common(1)[0][0]
    return (preferred_currency or "USD").upper()


def _unavailable_estimate(
    *,
    geography: str,
    currency: str,
    reason: str,
    assumptions: list[str] | None = None,
    source_ids: list[str] | None = None,
) -> MarketSizeEstimate:
    return MarketSizeEstimate(
        value=None,
        unit=None,
        currency=currency,
        method=MarketSizingMethod.UNAVAILABLE,
        year=None,
        geography=geography,
        assumptions=assumptions or [],
        calculation=None,
        unavailable_reason=reason,
        source_ids=source_ids or [],
    )


def _dedupe_ids(ids: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in ids:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _detect_value_discrepancies(
    sourced_facts: list[_SourcedFact],
    *,
    scope_label: str,
    currency: str,
) -> list[str]:
    """Detect when multiple sources disagree significantly (>= 1.5x) on market size."""
    valid = [
        sf
        for sf in sourced_facts
        if sf.fact.normalized_value is not None and sf.fact.normalized_value > 0
    ]
    if len(valid) < 2:
        return []

    values = [sf.fact.normalized_value for sf in valid if sf.fact.normalized_value is not None]
    min_val = min(values)
    max_val = max(values)
    if min_val <= 0 or (max_val / min_val) < 1.5:
        return []

    min_scaled, min_unit = _format_monetary_amount(min_val, currency)
    max_scaled, max_unit = _format_monetary_amount(max_val, currency)
    source_list = ", ".join(_dedupe_ids([sf.source_id for sf in valid]))
    return [
        f"Retrieved {scope_label} market size estimates in {currency} diverge significantly "
        f"(range: {min_scaled} {min_unit} to {max_scaled} {max_unit} across {source_list}); "
        "deterministic median was used as the baseline."
    ]


class MarketSizer:
    """Performs deterministic Python TAM, SAM, SOM, and growth calculations."""

    def calculate_bottom_up(
        self,
        *,
        total_customers: float,
        annual_revenue_per_customer: float,
        currency: str,
        geography: str,
        source_ids: list[str],
        year: int | None = None,
        serviceable_customers: float | None = None,
        serviceable_share: float | None = None,
        obtainable_customers: float | None = None,
        obtainable_share: float | None = None,
        customer_assumption_note: str | None = None,
        pricing_assumption_note: str | None = None,
        sam_source_ids: list[str] | None = None,
        som_source_ids: list[str] | None = None,
    ) -> MarketSizeBreakdown:
        """Compute deterministic bottom-up TAM, SAM, and SOM from explicit numeric inputs."""
        curr = currency.strip().upper()
        total_cust = _validate_positive_finite(total_customers, "total_customers")
        arpu = _validate_positive_finite(
            annual_revenue_per_customer, "annual_revenue_per_customer"
        )

        tam_base = total_cust * arpu
        tam_val, tam_unit = _format_monetary_amount(tam_base, curr)
        tam_assumptions = [
            customer_assumption_note
            or f"Total addressable customer count: {total_cust:,.0f} (sourced).",
            pricing_assumption_note
            or f"Annual revenue per customer: {curr} {arpu:,.2f}.",
        ]
        tam_estimate = MarketSizeEstimate(
            value=tam_val,
            unit=tam_unit,
            currency=curr,
            method=MarketSizingMethod.BOTTOM_UP,
            year=year,
            geography=geography,
            assumptions=tam_assumptions,
            calculation=(
                f"{total_cust:,.0f} customers * {curr} {arpu:,.2f}/year "
                f"= {curr} {tam_base:,.2f} ({tam_val} {tam_unit})"
            ),
            unavailable_reason=None,
            source_ids=_dedupe_ids(source_ids),
        )

        discrepancies: list[str] = []
        sam_base: float | None = None
        sam_estimate: MarketSizeEstimate

        if serviceable_customers is not None:
            serv_cust = _validate_positive_finite(serviceable_customers, "serviceable_customers")
            if serv_cust > total_cust:
                discrepancies.append(
                    f"Provided serviceable_customers ({serv_cust:,.0f}) exceeds total_customers "
                    f"({total_cust:,.0f}); SAM could not be computed consistently."
                )
                sam_estimate = _unavailable_estimate(
                    geography=geography,
                    currency=curr,
                    reason=(
                        "Serviceable customer count exceeds total addressable customer count; "
                        "SAM omitted to preserve SAM <= TAM."
                    ),
                    source_ids=_dedupe_ids(sam_source_ids or source_ids),
                )
            else:
                sam_base = serv_cust * arpu
                sam_val, sam_unit = _format_monetary_amount(sam_base, curr)
                sam_estimate = MarketSizeEstimate(
                    value=sam_val,
                    unit=sam_unit,
                    currency=curr,
                    method=MarketSizingMethod.BOTTOM_UP,
                    year=year,
                    geography=geography,
                    assumptions=[
                        f"Serviceable customer count: {serv_cust:,.0f}.",
                        *tam_assumptions[1:],
                    ],
                    calculation=(
                        f"{serv_cust:,.0f} serviceable customers * {curr} {arpu:,.2f}/year "
                        f"= {curr} {sam_base:,.2f} ({sam_val} {sam_unit})"
                    ),
                    unavailable_reason=None,
                    source_ids=_dedupe_ids(sam_source_ids or source_ids),
                )
        elif serviceable_share is not None:
            share = _validate_ratio(serviceable_share, "serviceable_share")
            sam_base = tam_base * share
            sam_val, sam_unit = _format_monetary_amount(sam_base, curr)
            sam_estimate = MarketSizeEstimate(
                value=sam_val,
                unit=sam_unit,
                currency=curr,
                method=MarketSizingMethod.BOTTOM_UP,
                year=year,
                geography=geography,
                assumptions=[
                    f"Serviceable segment share: {share * 100:.2f}% of TAM.",
                    *tam_assumptions,
                ],
                calculation=(
                    f"{curr} {tam_base:,.2f} * {share:.4f} "
                    f"= {curr} {sam_base:,.2f} ({sam_val} {sam_unit})"
                ),
                unavailable_reason=None,
                source_ids=_dedupe_ids(sam_source_ids or source_ids),
            )
        else:
            sam_estimate = _unavailable_estimate(
                geography=geography,
                currency=curr,
                reason=(
                    "No sourced serviceable customer count or segment share was found to "
                    "narrow TAM into SAM without inventing assumptions."
                ),
                source_ids=_dedupe_ids(source_ids),
            )

        som_estimate: MarketSizeEstimate
        if sam_base is None:
            som_estimate = _unavailable_estimate(
                geography=geography,
                currency=curr,
                reason="SOM cannot be calculated deterministically without a valid SAM.",
            )
        elif obtainable_customers is not None:
            obt_cust = _validate_positive_finite(obtainable_customers, "obtainable_customers")
            som_candidate = obt_cust * arpu
            if som_candidate > sam_base * (1.0 + 1e-6):
                discrepancies.append(
                    f"Computed SOM ({curr} {som_candidate:,.2f}) exceeds SAM "
                    f"({curr} {sam_base:,.2f}); SOM omitted to preserve SOM <= SAM."
                )
                som_estimate = _unavailable_estimate(
                    geography=geography,
                    currency=curr,
                    reason=(
                        "Obtainable customer count implies SOM greater than SAM; "
                        "SOM omitted to preserve SOM <= SAM <= TAM."
                    ),
                    source_ids=_dedupe_ids(som_source_ids or sam_source_ids or source_ids),
                )
            else:
                som_val, som_unit = _format_monetary_amount(som_candidate, curr)
                som_estimate = MarketSizeEstimate(
                    value=som_val,
                    unit=som_unit,
                    currency=curr,
                    method=MarketSizingMethod.BOTTOM_UP,
                    year=year,
                    geography=geography,
                    assumptions=[
                        f"Obtainable customer count: {obt_cust:,.0f}.",
                        *tam_assumptions[1:],
                    ],
                    calculation=(
                        f"{obt_cust:,.0f} obtainable customers * {curr} {arpu:,.2f}/year "
                        f"= {curr} {som_candidate:,.2f} ({som_val} {som_unit})"
                    ),
                    unavailable_reason=None,
                    source_ids=_dedupe_ids(som_source_ids or sam_source_ids or source_ids),
                )
        elif obtainable_share is not None:
            obt_share = _validate_ratio(obtainable_share, "obtainable_share")
            som_base = sam_base * obt_share
            som_val, som_unit = _format_monetary_amount(som_base, curr)
            som_estimate = MarketSizeEstimate(
                value=som_val,
                unit=som_unit,
                currency=curr,
                method=MarketSizingMethod.BOTTOM_UP,
                year=year,
                geography=geography,
                assumptions=[
                    f"Obtainable capture share: {obt_share * 100:.2f}% of SAM.",
                ],
                calculation=(
                    f"{curr} {sam_base:,.2f} * {obt_share:.4f} "
                    f"= {curr} {som_base:,.2f} ({som_val} {som_unit})"
                ),
                unavailable_reason=None,
                source_ids=_dedupe_ids(som_source_ids or sam_source_ids or source_ids),
            )
        else:
            som_estimate = _unavailable_estimate(
                geography=geography,
                currency=curr,
                reason=(
                    "No sourced obtainable customer target or capture share was available to "
                    "compute SOM deterministically."
                ),
                source_ids=_dedupe_ids(sam_source_ids or source_ids),
            )

        return MarketSizeBreakdown(
            currency=curr,
            tam=tam_estimate,
            sam=sam_estimate,
            som=som_estimate,
            discrepancies=discrepancies,
        )

    def calculate_top_down(
        self,
        *,
        tam_baseline_base_units: float,
        currency: str,
        tam_geography: str,
        tam_source_ids: list[str],
        target_geography: str,
        tam_year: int | None = None,
        sam_baseline_base_units: float | None = None,
        sam_share_ratio: float | None = None,
        sam_source_ids: list[str] | None = None,
        sam_year: int | None = None,
        som_share_ratio: float | None = None,
        som_source_ids: list[str] | None = None,
        tam_assumptions: list[str] | None = None,
        sam_assumptions: list[str] | None = None,
        discrepancies: list[str] | None = None,
    ) -> MarketSizeBreakdown:
        """Compute deterministic top-down TAM, SAM, and SOM from sourced market baselines."""
        curr = currency.strip().upper()
        tam_base = _validate_positive_finite(tam_baseline_base_units, "tam_baseline_base_units")
        tam_val, tam_unit = _format_monetary_amount(tam_base, curr)
        recorded_discrepancies = list(discrepancies or [])

        tam_estimate = MarketSizeEstimate(
            value=tam_val,
            unit=tam_unit,
            currency=curr,
            method=MarketSizingMethod.TOP_DOWN,
            year=tam_year,
            geography=tam_geography,
            assumptions=tam_assumptions
            or [f"Published {tam_geography} market size baseline retrieved from cited sources."],
            calculation=(
                f"Baseline from retrieved evidence = {curr} {tam_base:,.2f} "
                f"({tam_val} {tam_unit})"
            ),
            unavailable_reason=None,
            source_ids=_dedupe_ids(tam_source_ids),
        )

        sam_base: float | None = None
        sam_estimate: MarketSizeEstimate

        if sam_baseline_base_units is not None:
            sam_candidate = _validate_positive_finite(
                sam_baseline_base_units, "sam_baseline_base_units"
            )
            if sam_candidate > tam_base * (1.0 + 1e-6):
                sam_c_val, sam_c_unit = _format_monetary_amount(sam_candidate, curr)
                recorded_discrepancies.append(
                    f"Retrieved {target_geography} market size ({sam_c_val} {sam_c_unit} {curr}) "
                    f"exceeds {tam_geography} TAM ({tam_val} {tam_unit} {curr}); "
                    "SAM omitted to preserve SAM <= TAM."
                )
                sam_estimate = _unavailable_estimate(
                    geography=target_geography,
                    currency=curr,
                    reason=(
                        "Retrieved target-geography market estimate exceeds retrieved TAM "
                        "baseline; sources appear inconsistent in scope or definition."
                    ),
                    source_ids=_dedupe_ids(sam_source_ids or []),
                )
            else:
                sam_base = sam_candidate
                sam_val, sam_unit = _format_monetary_amount(sam_base, curr)
                sam_estimate = MarketSizeEstimate(
                    value=sam_val,
                    unit=sam_unit,
                    currency=curr,
                    method=MarketSizingMethod.TOP_DOWN,
                    year=sam_year or tam_year,
                    geography=target_geography,
                    assumptions=sam_assumptions
                    or [
                        f"Published {target_geography} market size baseline retrieved from "
                        "cited sources."
                    ],
                    calculation=(
                        f"{target_geography} baseline from retrieved evidence "
                        f"= {curr} {sam_base:,.2f} ({sam_val} {sam_unit})"
                    ),
                    unavailable_reason=None,
                    source_ids=_dedupe_ids(sam_source_ids or tam_source_ids),
                )
        elif sam_share_ratio is not None:
            ratio = _validate_ratio(sam_share_ratio, "sam_share_ratio")
            sam_base = tam_base * ratio
            sam_val, sam_unit = _format_monetary_amount(sam_base, curr)
            sam_estimate = MarketSizeEstimate(
                value=sam_val,
                unit=sam_unit,
                currency=curr,
                method=MarketSizingMethod.TOP_DOWN,
                year=sam_year or tam_year,
                geography=target_geography,
                assumptions=sam_assumptions
                or [f"Sourced addressable segment share applied to TAM: {ratio * 100:.2f}%."],
                calculation=(
                    f"{curr} {tam_base:,.2f} * {ratio:.4f} "
                    f"= {curr} {sam_base:,.2f} ({sam_val} {sam_unit})"
                ),
                unavailable_reason=None,
                source_ids=_dedupe_ids(sam_source_ids or tam_source_ids),
            )
        else:
            sam_estimate = _unavailable_estimate(
                geography=target_geography,
                currency=curr,
                reason=(
                    f"No separate {target_geography} market size baseline or sourced segment "
                    "share was found in retrieved evidence to compute SAM deterministically."
                ),
                source_ids=_dedupe_ids(tam_source_ids),
            )

        som_estimate: MarketSizeEstimate
        if sam_base is None:
            som_estimate = _unavailable_estimate(
                geography=target_geography,
                currency=curr,
                reason="SOM cannot be calculated deterministically without a valid SAM.",
            )
        elif som_share_ratio is not None:
            obt_ratio = _validate_ratio(som_share_ratio, "som_share_ratio")
            som_base = sam_base * obt_ratio
            som_val, som_unit = _format_monetary_amount(som_base, curr)
            som_estimate = MarketSizeEstimate(
                value=som_val,
                unit=som_unit,
                currency=curr,
                method=MarketSizingMethod.TOP_DOWN,
                year=sam_year or tam_year,
                geography=target_geography,
                assumptions=[
                    f"Explicit obtainable market capture share: {obt_ratio * 100:.2f}% of SAM."
                ],
                calculation=(
                    f"{curr} {sam_base:,.2f} * {obt_ratio:.4f} "
                    f"= {curr} {som_base:,.2f} ({som_val} {som_unit})"
                ),
                unavailable_reason=None,
                source_ids=_dedupe_ids(som_source_ids or sam_source_ids or tam_source_ids),
            )
        else:
            som_estimate = _unavailable_estimate(
                geography=target_geography,
                currency=curr,
                reason=(
                    "No sourced or caller-provided realistic obtainable market share was "
                    "available to compute SOM without inventing capture assumptions."
                ),
                source_ids=_dedupe_ids(sam_source_ids or tam_source_ids),
            )

        return MarketSizeBreakdown(
            currency=curr,
            tam=tam_estimate,
            sam=sam_estimate,
            som=som_estimate,
            discrepancies=recorded_discrepancies,
        )

    def estimate_from_evidence(
        self,
        evidence: list[MarketEvidenceItem],
        *,
        target_geography: str,
        preferred_currency: str | None = None,
        pricing_hint_annual: float | None = None,
    ) -> MarketSizeBreakdown:
        """Select bottom-up or top-down deterministic sizing directly from extracted evidence."""
        currency = _select_currency(evidence, preferred_currency)
        size_facts = [
            sf
            for sf in _collect_facts(evidence, NumericMetricType.MARKET_SIZE)
            if (sf.fact.currency or "").upper() == currency
            and sf.fact.normalized_value is not None
            and sf.fact.normalized_value > 0
        ]
        customer_facts = [
            sf
            for sf in _collect_facts(evidence, NumericMetricType.CUSTOMER_COUNT)
            if sf.fact.normalized_value is not None and sf.fact.normalized_value > 0
        ]
        arpu_facts = [
            sf
            for sf in _collect_facts(evidence, NumericMetricType.SPENDING_OR_ARPU)
            if (sf.fact.currency or "").upper() == currency
            and sf.fact.normalized_value is not None
            and sf.fact.normalized_value > 0
        ]
        share_facts = [
            sf
            for sf in _collect_facts(evidence, NumericMetricType.MARKET_SHARE)
            if sf.fact.normalized_value is not None and 0 < sf.fact.normalized_value <= 1.0
        ]

        # 1. Prefer bottom-up when BOTH sourced customer counts AND ARPU/pricing exist.
        if customer_facts and (arpu_facts or pricing_hint_annual is not None):
            target_lower = target_geography.casefold()
            geo_customers = [
                sf
                for sf in customer_facts
                if sf.fact.geography and sf.fact.geography.casefold() == target_lower
            ]
            chosen_customers = geo_customers or customer_facts
            cust_values = [
                sf.fact.normalized_value
                for sf in chosen_customers
                if sf.fact.normalized_value is not None
            ]
            total_customers = float(median(cust_values))
            cust_source_ids = _dedupe_ids([sf.source_id for sf in chosen_customers])
            cust_years = [sf.fact.year for sf in chosen_customers if sf.fact.year is not None]
            year = max(cust_years) if cust_years else None

            if arpu_facts:
                arpu_values = [
                    sf.fact.normalized_value
                    for sf in arpu_facts
                    if sf.fact.normalized_value is not None
                ]
                arpu = float(median(arpu_values))
                arpu_source_ids = _dedupe_ids([sf.source_id for sf in arpu_facts])
                pricing_note = (
                    f"Annual spending/ARPU per customer: {currency} {arpu:,.2f} "
                    f"(median of sourced figures from {', '.join(arpu_source_ids)})."
                )
            else:
                arpu = float(pricing_hint_annual)  # type: ignore[arg-type]
                arpu_source_ids = []
                pricing_note = (
                    f"Annual revenue per customer: {currency} {arpu:,.2f} "
                    "(user-supplied pricing_hint_annual assumption, not independently sourced)."
                )

            serviceable_share: float | None = None
            sam_source_ids: list[str] = []
            if share_facts:
                serviceable_share = float(
                    median(
                        [
                            sf.fact.normalized_value
                            for sf in share_facts
                            if sf.fact.normalized_value is not None
                        ]
                    )
                )
                sam_source_ids = _dedupe_ids(
                    cust_source_ids + arpu_source_ids + [sf.source_id for sf in share_facts]
                )

            return self.calculate_bottom_up(
                total_customers=total_customers,
                annual_revenue_per_customer=arpu,
                currency=currency,
                geography=target_geography,
                source_ids=_dedupe_ids(cust_source_ids + arpu_source_ids),
                year=year,
                serviceable_share=serviceable_share,
                customer_assumption_note=(
                    f"Target customer count in {target_geography}: {total_customers:,.0f} "
                    f"(from {', '.join(cust_source_ids)})."
                ),
                pricing_assumption_note=pricing_note,
                sam_source_ids=sam_source_ids,
            )

        # 2. Otherwise use top-down when published market size baselines exist.
        if size_facts:
            target_lower = target_geography.casefold()
            global_facts = [
                sf
                for sf in size_facts
                if (sf.fact.geography or "").casefold() == "global"
            ]
            target_facts = [
                sf
                for sf in size_facts
                if (sf.fact.geography or "").casefold() == target_lower
            ]
            unscoped_facts = [sf for sf in size_facts if not sf.fact.geography]

            discrepancies: list[str] = []
            discrepancies.extend(
                _detect_value_discrepancies(global_facts, scope_label="global", currency=currency)
            )
            discrepancies.extend(
                _detect_value_discrepancies(
                    target_facts, scope_label=target_geography, currency=currency
                )
            )
            if not global_facts and not target_facts:
                discrepancies.extend(
                    _detect_value_discrepancies(
                        unscoped_facts, scope_label="retrieved", currency=currency
                    )
                )

            if global_facts:
                tam_pool = global_facts
                tam_geo = "Global"
            elif target_facts:
                tam_pool = target_facts
                tam_geo = target_geography
            else:
                tam_pool = unscoped_facts
                tam_geo = target_geography

            tam_values = [
                sf.fact.normalized_value
                for sf in tam_pool
                if sf.fact.normalized_value is not None
            ]
            tam_base = float(median(tam_values))
            tam_source_ids = _dedupe_ids([sf.source_id for sf in tam_pool])
            tam_years = [sf.fact.year for sf in tam_pool if sf.fact.year is not None]
            tam_year = max(tam_years) if tam_years else None

            sam_base: float | None = None
            sam_share: float | None = None
            sam_source_ids: list[str] = []
            sam_year: int | None = None
            sam_assumptions: list[str] | None = None

            if tam_geo == "Global" and target_facts:
                target_values = [
                    sf.fact.normalized_value
                    for sf in target_facts
                    if sf.fact.normalized_value is not None
                ]
                sam_base = float(median(target_values))
                sam_source_ids = _dedupe_ids([sf.source_id for sf in target_facts])
                target_years = [sf.fact.year for sf in target_facts if sf.fact.year is not None]
                sam_year = max(target_years) if target_years else tam_year
                sam_assumptions = [
                    f"Target-geography ({target_geography}) market baseline from "
                    f"{', '.join(sam_source_ids)}."
                ]
            elif share_facts:
                sam_share = float(
                    median(
                        [
                            sf.fact.normalized_value
                            for sf in share_facts
                            if sf.fact.normalized_value is not None
                        ]
                    )
                )
                sam_source_ids = _dedupe_ids(
                    tam_source_ids + [sf.source_id for sf in share_facts]
                )
                sam_assumptions = [
                    f"Sourced segment/adoption share ({sam_share * 100:.2f}%) from "
                    f"{', '.join(_dedupe_ids([sf.source_id for sf in share_facts]))} "
                    "applied deterministically to TAM."
                ]

            return self.calculate_top_down(
                tam_baseline_base_units=tam_base,
                currency=currency,
                tam_geography=tam_geo,
                tam_source_ids=tam_source_ids,
                target_geography=target_geography,
                tam_year=tam_year,
                sam_baseline_base_units=sam_base,
                sam_share_ratio=sam_share,
                sam_source_ids=sam_source_ids,
                sam_year=sam_year,
                tam_assumptions=[
                    f"Deterministic median of {len(tam_pool)} retrieved {tam_geo} market size "
                    f"figure(s) from {', '.join(tam_source_ids)}."
                ],
                sam_assumptions=sam_assumptions,
                discrepancies=discrepancies,
            )

        # 3. Missing data: explicitly return unavailable estimates with transparent reasons.
        missing_parts: list[str] = []
        if not size_facts:
            missing_parts.append(f"published {currency} market size baselines")
        if not customer_facts:
            missing_parts.append("sourced target customer counts")
        if not arpu_facts and pricing_hint_annual is None:
            missing_parts.append("sourced annual customer spending/ARPU or pricing hint")
        missing_summary = ", ".join(missing_parts)

        return MarketSizeBreakdown(
            currency=currency,
            tam=_unavailable_estimate(
                geography=target_geography,
                currency=currency,
                reason=(
                    f"Insufficient verified quantitative inputs to calculate TAM "
                    f"({missing_summary})."
                ),
            ),
            sam=_unavailable_estimate(
                geography=target_geography,
                currency=currency,
                reason="SAM cannot be computed because TAM baseline inputs are missing.",
            ),
            som=_unavailable_estimate(
                geography=target_geography,
                currency=currency,
                reason="SOM cannot be computed because SAM baseline inputs are missing.",
            ),
            discrepancies=[],
        )

    def extract_growth_metrics(
        self,
        evidence: list[MarketEvidenceItem],
    ) -> MarketGrowth:
        """Deterministically aggregate sourced CAGR and historical growth rates."""
        cagr_facts = _collect_facts(evidence, NumericMetricType.CAGR)
        hist_facts = _collect_facts(evidence, NumericMetricType.HISTORICAL_GROWTH)

        discrepancies: list[str] = []
        cagr_value: float | None = None
        forecast_period: str | None = None
        source_ids: list[str] = []

        if cagr_facts:
            cagr_values = [sf.fact.value for sf in cagr_facts]
            cagr_value = round(float(median(cagr_values)), 2)
            cagr_sources = _dedupe_ids([sf.source_id for sf in cagr_facts])
            source_ids.extend(cagr_sources)
            forecast_period = next(
                (sf.fact.forecast_period for sf in cagr_facts if sf.fact.forecast_period),
                None,
            )
            if len(cagr_values) >= 2 and (max(cagr_values) - min(cagr_values)) >= 5.0:
                discrepancies.append(
                    f"Retrieved CAGR projections vary across sources "
                    f"({min(cagr_values):.1f}% to {max(cagr_values):.1f}% across "
                    f"{', '.join(cagr_sources)}); deterministic median "
                    f"({cagr_value:.2f}%) reported."
                )

        historical_value: float | None = None
        if hist_facts:
            hist_values = [sf.fact.value for sf in hist_facts]
            historical_value = round(float(median(hist_values)), 2)
            source_ids.extend(_dedupe_ids([sf.source_id for sf in hist_facts]))

        return MarketGrowth(
            historical_growth_rate=historical_value,
            cagr=cagr_value,
            forecast_period=forecast_period,
            trends=[],
            source_ids=_dedupe_ids(source_ids),
            discrepancies=discrepancies,
        )
