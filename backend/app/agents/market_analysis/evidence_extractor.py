"""Deterministic extraction of structured evidence and numeric facts from search hits."""

from __future__ import annotations

import math
import re

from app.agents.market_analysis.schemas import (
    EvidenceReliability,
    EvidenceType,
    ExtractedNumericFact,
    MarketEvidenceItem,
    MarketQueryCategory,
    MarketSearchHit,
    MarketSearchReport,
    NumericMetricType,
)

_KNOWN_PUBLISHERS: dict[str, tuple[str, EvidenceReliability]] = {
    "worldbank.org": ("World Bank", EvidenceReliability.OFFICIAL_STATISTICS),
    "data.worldbank.org": ("World Bank", EvidenceReliability.OFFICIAL_STATISTICS),
    "imf.org": ("International Monetary Fund", EvidenceReliability.OFFICIAL_STATISTICS),
    "oecd.org": ("OECD", EvidenceReliability.OFFICIAL_STATISTICS),
    "who.int": ("World Health Organization", EvidenceReliability.OFFICIAL_STATISTICS),
    "un.org": ("United Nations", EvidenceReliability.OFFICIAL_STATISTICS),
    "census.gov": ("U.S. Census Bureau", EvidenceReliability.OFFICIAL_STATISTICS),
    "sba.gov": ("U.S. Small Business Administration", EvidenceReliability.OFFICIAL_STATISTICS),
    "bls.gov": ("U.S. Bureau of Labor Statistics", EvidenceReliability.OFFICIAL_STATISTICS),
    "rbi.org.in": ("Reserve Bank of India", EvidenceReliability.OFFICIAL_STATISTICS),
    "msme.gov.in": ("Ministry of MSME (India)", EvidenceReliability.OFFICIAL_STATISTICS),
    "mospi.gov.in": ("MoSPI (India)", EvidenceReliability.OFFICIAL_STATISTICS),
    "niti.gov.in": ("NITI Aayog", EvidenceReliability.OFFICIAL_STATISTICS),
    "ons.gov.uk": ("UK Office for National Statistics", EvidenceReliability.OFFICIAL_STATISTICS),
    "ec.europa.eu": ("European Commission / Eurostat", EvidenceReliability.OFFICIAL_STATISTICS),
    "statista.com": ("Statista", EvidenceReliability.INDUSTRY_REPORT),
    "grandviewresearch.com": ("Grand View Research", EvidenceReliability.INDUSTRY_REPORT),
    "mckinsey.com": ("McKinsey & Company", EvidenceReliability.INDUSTRY_REPORT),
    "bain.com": ("Bain & Company", EvidenceReliability.INDUSTRY_REPORT),
    "bcg.com": ("Boston Consulting Group", EvidenceReliability.INDUSTRY_REPORT),
    "deloitte.com": ("Deloitte", EvidenceReliability.INDUSTRY_REPORT),
    "pwc.com": ("PwC", EvidenceReliability.INDUSTRY_REPORT),
    "kpmg.com": ("KPMG", EvidenceReliability.INDUSTRY_REPORT),
    "ey.com": ("EY", EvidenceReliability.INDUSTRY_REPORT),
    "gartner.com": ("Gartner", EvidenceReliability.INDUSTRY_REPORT),
    "idc.com": ("IDC", EvidenceReliability.INDUSTRY_REPORT),
    "forrester.com": ("Forrester", EvidenceReliability.INDUSTRY_REPORT),
    "ibef.org": ("India Brand Equity Foundation", EvidenceReliability.INDUSTRY_REPORT),
    "nasscom.in": ("NASSCOM", EvidenceReliability.INDUSTRY_REPORT),
    "imarcgroup.com": ("IMARC Group", EvidenceReliability.INDUSTRY_REPORT),
    "mordorintelligence.com": ("Mordor Intelligence", EvidenceReliability.INDUSTRY_REPORT),
    "fortunebusinessinsights.com": (
        "Fortune Business Insights",
        EvidenceReliability.INDUSTRY_REPORT,
    ),
    "marketsandmarkets.com": ("MarketsandMarkets", EvidenceReliability.INDUSTRY_REPORT),
    "precedenceresearch.com": ("Precedence Research", EvidenceReliability.INDUSTRY_REPORT),
    "reuters.com": ("Reuters", EvidenceReliability.SECONDARY_RESEARCH),
    "bloomberg.com": ("Bloomberg", EvidenceReliability.SECONDARY_RESEARCH),
    "techcrunch.com": ("TechCrunch", EvidenceReliability.SECONDARY_RESEARCH),
    "forbes.com": ("Forbes", EvidenceReliability.SECONDARY_RESEARCH),
    "hbr.org": ("Harvard Business Review", EvidenceReliability.SECONDARY_RESEARCH),
    "economictimes.indiatimes.com": ("The Economic Times", EvidenceReliability.SECONDARY_RESEARCH),
    "livemint.com": ("Mint", EvidenceReliability.SECONDARY_RESEARCH),
    "inc42.com": ("Inc42", EvidenceReliability.SECONDARY_RESEARCH),
    "yourstory.com": ("YourStory", EvidenceReliability.SECONDARY_RESEARCH),
    "cnbc.com": ("CNBC", EvidenceReliability.SECONDARY_RESEARCH),
    "ft.com": ("Financial Times", EvidenceReliability.SECONDARY_RESEARCH),
    "wsj.com": ("The Wall Street Journal", EvidenceReliability.SECONDARY_RESEARCH),
    "reddit.com": ("Reddit", EvidenceReliability.CUSTOMER_SIGNAL),
    "g2.com": ("G2", EvidenceReliability.CUSTOMER_SIGNAL),
    "capterra.com": ("Capterra", EvidenceReliability.CUSTOMER_SIGNAL),
    "trustpilot.com": ("Trustpilot", EvidenceReliability.CUSTOMER_SIGNAL),
    "trustradius.com": ("TrustRadius", EvidenceReliability.CUSTOMER_SIGNAL),
    "quora.com": ("Quora", EvidenceReliability.CUSTOMER_SIGNAL),
    "producthunt.com": ("Product Hunt", EvidenceReliability.CUSTOMER_SIGNAL),
    "news.ycombinator.com": ("Hacker News", EvidenceReliability.CUSTOMER_SIGNAL),
}

_OFFICIAL_DOMAIN_SUFFIXES = (
    ".gov",
    ".gov.in",
    ".gov.uk",
    ".gov.au",
    ".gov.sg",
    ".gov.ca",
    ".gc.ca",
    ".europa.eu",
    ".nic.in",
)

_RELIABILITY_NOTES: dict[EvidenceReliability, str] = {
    EvidenceReliability.OFFICIAL_STATISTICS: (
        "Retrieved from an official or institutional domain via web search; "
        "not independently audited and should be checked against the original publication."
    ),
    EvidenceReliability.INDUSTRY_REPORT: (
        "Retrieved from an industry research or consulting source via web search; "
        "estimates depend on publisher methodology and are not independently verified."
    ),
    EvidenceReliability.SECONDARY_RESEARCH: (
        "Retrieved from secondary business press via web search; "
        "may summarize third-party reports and is not independently verified."
    ),
    EvidenceReliability.CUSTOMER_SIGNAL: (
        "Retrieved from a community or review platform via web search; "
        "represents anecdotal customer sentiment rather than representative statistics."
    ),
    EvidenceReliability.UNVERIFIED: (
        "Retrieved from a general web page via Tavily search; "
        "source provenance and figures are unverified."
    ),
}

_SCALE_MAP: dict[str, tuple[str, float]] = {
    "trillion": ("trillion", 1_000_000_000_000.0),
    "tn": ("trillion", 1_000_000_000_000.0),
    "billion": ("billion", 1_000_000_000.0),
    "bn": ("billion", 1_000_000_000.0),
    "million": ("million", 1_000_000.0),
    "mn": ("million", 1_000_000.0),
    "thousand": ("thousand", 1_000.0),
    "crore": ("crore", 10_000_000.0),
    "crores": ("crore", 10_000_000.0),
    "lakh": ("lakh", 100_000.0),
    "lakhs": ("lakh", 100_000.0),
}

_CURRENCY_SYMBOL_MAP: dict[str, str] = {
    "$": "USD",
    "us$": "USD",
    "usd": "USD",
    "₹": "INR",
    "rs": "INR",
    "rs.": "INR",
    "inr": "INR",
    "€": "EUR",
    "eur": "EUR",
    "£": "GBP",
    "gbp": "GBP",
}

_MARKET_SIZE_PREFIX_RE = re.compile(
    r"(?P<currency>US\$|USD|INR|EUR|GBP|Rs\.?|\$|₹|€|£)\s*"
    r"(?P<value>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?P<scale>trillion|tn|billion|bn|million|mn|thousand|crores?|lakhs?)\b",
    re.IGNORECASE,
)

_MARKET_SIZE_SUFFIX_RE = re.compile(
    r"(?P<value>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?P<scale>trillion|tn|billion|bn|million|mn|crores?|lakhs?)\s*"
    r"(?P<currency>USD|INR|EUR|GBP)\b",
    re.IGNORECASE,
)

_CAGR_RE = re.compile(
    r"(?:cagr|compound\s+annual\s+growth\s+rate)\s*(?:of|at|is|estimated\s+at|projected\s+at)?\s*"
    r"(?P<val1>-?\d+(?:\.\d+)?)\s*%"
    r"|(?P<val2>-?\d+(?:\.\d+)?)\s*%\s*(?:cagr|compound\s+annual\s+growth\s+rate)",
    re.IGNORECASE,
)

_HISTORICAL_GROWTH_RE = re.compile(
    r"(?:grew|grow(?:ing|th)?|expanded|increased)\s*(?:by|at|rate\s+of)?\s*"
    r"(?P<val1>-?\d+(?:\.\d+)?)\s*%"
    r"|(?P<val2>-?\d+(?:\.\d+)?)\s*%\s*(?:yoy|year[- ]over[- ]year|annual\s+growth)",
    re.IGNORECASE,
)

_CUSTOMER_COUNT_RE = re.compile(
    r"\b(?P<value>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?P<scale>million|mn|thousand|crores?|lakhs?|billion|bn)?\s+"
    r"(?:registered\s+|active\s+|independent\s+|small\s+and\s+medium\s+|small\s+)?"
    r"(?P<entity>msmes?|smbs?|smes?|businesses|enterprises|companies|firms|clinics|"
    r"hospitals|doctors|physicians|merchants|retailers|kirana\s+stores|stores|"
    r"restaurants|pharmacies|schools|universities|students|farmers|households|"
    r"fleets|warehouses|customers|users|subscribers)\b",
    re.IGNORECASE,
)

_ARPU_RE = re.compile(
    r"(?:(?:arpu|average\s+annual\s+spend(?:ing)?|annual\s+spend(?:ing)?|"
    r"annual\s+revenue\s+per\s+(?:user|customer|account)|average\s+contract\s+value|acv)\s*"
    r"(?:of|is|at)?\s*)?"
    r"(?P<currency>US\$|USD|INR|EUR|GBP|Rs\.?|\$|₹|€|£)\s*"
    r"(?P<value>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?:(?P<period>per\s+year|/\s*year|annually|per\s+annum|/\s*yr|per\s+month|/\s*month|monthly)"
    r"|\s+per\s+(?:customer|user|clinic|store|business|smb|sme)\s+"
    r"(?P<period2>per\s+year|annually|per\s+month|monthly))",
    re.IGNORECASE,
)

_MARKET_SHARE_RE = re.compile(
    r"(?:market\s+share\s+of|accounts?\s+for|represents?|adoption\s+rate\s+of|"
    r"penetration\s+(?:rate\s+)?of|addressable\s+share\s+of)\s*"
    r"(?P<val1>\d+(?:\.\d+)?)\s*%"
    r"|(?P<val2>\d+(?:\.\d+)?)\s*%\s*(?:market\s+share|of\s+the\s+market|"
    r"adoption\s+rate|addressable)",
    re.IGNORECASE,
)

_FORECAST_RANGE_RE = re.compile(
    r"\b(?P<start>20\d{2})\s*(?:[-–—]|to)\s*(?P<end>20\d{2})\b",
    re.IGNORECASE,
)

_YEAR_RE = re.compile(r"\b(20[0-4]\d|199\d)\b")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _classify_domain(domain: str | None) -> tuple[str | None, EvidenceReliability]:
    """Resolve known publisher and reliability tier without fabricating unknown publishers."""
    if not domain:
        return None, EvidenceReliability.UNVERIFIED

    host = domain.strip().lower()
    if host.startswith("www."):
        host = host[4:]

    # Exact match or parent domain match in known registry.
    for known_domain, (publisher, reliability) in _KNOWN_PUBLISHERS.items():
        if host == known_domain or host.endswith(f".{known_domain}"):
            return publisher, reliability

    if any(host.endswith(suffix) for suffix in _OFFICIAL_DOMAIN_SUFFIXES):
        return None, EvidenceReliability.OFFICIAL_STATISTICS

    return None, EvidenceReliability.UNVERIFIED


def _parse_number(raw: str) -> float | None:
    try:
        value = float(raw.replace(",", "").strip())
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value


def _normalize_currency(raw: str) -> str | None:
    return _CURRENCY_SYMBOL_MAP.get(raw.strip().lower())


def _extract_forecast_and_year(text: str) -> tuple[int | None, str | None]:
    forecast_match = _FORECAST_RANGE_RE.search(text)
    forecast_period: str | None = None
    year: int | None = None
    if forecast_match:
        start = int(forecast_match.group("start"))
        end = int(forecast_match.group("end"))
        if start < end <= 2060:
            forecast_period = f"{start}-{end}"
            year = start
    if year is None:
        years = [int(y) for y in _YEAR_RE.findall(text)]
        if years:
            year = years[0]
    return year, forecast_period


def _detect_geography(text: str, target_geography: str) -> str | None:
    lowered = text.casefold()
    target_lower = target_geography.strip().casefold()
    has_target = bool(target_lower and target_lower in lowered)
    has_global = any(token in lowered for token in ("global", "worldwide", "international"))
    if has_target and not has_global:
        return target_geography
    if has_global and not has_target:
        return "Global"
    if has_target and has_global:
        # Pick whichever appears earlier in the sentence.
        target_pos = lowered.find(target_lower)
        global_pos = min(
            (lowered.find(tok) for tok in ("global", "worldwide") if lowered.find(tok) != -1),
            default=len(lowered),
        )
        return target_geography if target_pos <= global_pos else "Global"
    return None


def _short_excerpt(sentence: str, max_len: int = 220) -> str:
    cleaned = re.sub(r"\s+", " ", sentence).strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def extract_numeric_facts(
    text: str,
    *,
    target_geography: str,
) -> list[ExtractedNumericFact]:
    """Deterministically extract structured numeric market facts from retrieved text."""
    if not text or not text.strip():
        return []

    facts: list[ExtractedNumericFact] = []
    seen_keys: set[tuple[str, float, str, str | None, int | None]] = set()
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]

    def add_fact(fact: ExtractedNumericFact) -> None:
        key = (
            fact.metric_type.value,
            round(fact.value, 6),
            fact.unit,
            fact.currency,
            fact.year,
        )
        if key not in seen_keys:
            seen_keys.add(key)
            facts.append(fact)

    for sentence in sentences:
        year, forecast_period = _extract_forecast_and_year(sentence)
        geography = _detect_geography(sentence, target_geography)
        excerpt = _short_excerpt(sentence)

        # 1. Monetary market size figures (prefix & suffix forms)
        for pattern in (_MARKET_SIZE_PREFIX_RE, _MARKET_SIZE_SUFFIX_RE):
            for match in pattern.finditer(sentence):
                value = _parse_number(match.group("value"))
                currency = _normalize_currency(match.group("currency"))
                scale_info = _SCALE_MAP.get(match.group("scale").strip().lower())
                if value is None or value <= 0 or currency is None or scale_info is None:
                    continue
                unit_name, multiplier = scale_info
                normalized = value * multiplier
                if not math.isfinite(normalized):
                    continue
                nearby_years = list(_YEAR_RE.finditer(sentence))
                fact_year = min(nearby_years, key=lambda year_match: min(
                    abs(year_match.start() - match.end()), abs(match.start() - year_match.end())
                )).group(0) if nearby_years else None
                fact_forecast = (
                    forecast_period
                    if fact_year and forecast_period and fact_year in forecast_period
                    else None
                )
                add_fact(
                    ExtractedNumericFact(
                        metric_type=NumericMetricType.MARKET_SIZE,
                        value=value,
                        normalized_value=normalized,
                        unit=unit_name,
                        currency=currency,
                        geography=geography,
                        year=int(fact_year) if fact_year else None,
                        forecast_period=fact_forecast,
                        raw_excerpt=excerpt,
                    )
                )

        # 2. CAGR figures
        cagr_found_in_sentence = False
        for match in _CAGR_RE.finditer(sentence):
            raw_val = match.group("val1") or match.group("val2")
            if raw_val is None:
                continue
            value = _parse_number(raw_val)
            if value is None or value < -100.0 or value > 500.0:
                continue
            cagr_found_in_sentence = True
            add_fact(
                ExtractedNumericFact(
                    metric_type=NumericMetricType.CAGR,
                    value=value,
                    normalized_value=value,
                    unit="percent",
                    currency=None,
                    geography=geography,
                    year=year,
                    forecast_period=forecast_period,
                    raw_excerpt=excerpt,
                )
            )

        # 3. Historical growth rates (only when sentence is not reporting CAGR)
        if not cagr_found_in_sentence:
            for match in _HISTORICAL_GROWTH_RE.finditer(sentence):
                raw_val = match.group("val1") or match.group("val2")
                if raw_val is None:
                    continue
                value = _parse_number(raw_val)
                if value is None or value < -100.0 or value > 500.0:
                    continue
                add_fact(
                    ExtractedNumericFact(
                        metric_type=NumericMetricType.HISTORICAL_GROWTH,
                        value=value,
                        normalized_value=value,
                        unit="percent",
                        currency=None,
                        geography=geography,
                        year=year,
                        forecast_period=forecast_period,
                        raw_excerpt=excerpt,
                    )
                )

        # 4. Customer / business population counts
        for match in _CUSTOMER_COUNT_RE.finditer(sentence):
            # Skip monetary prefixes immediately before the number (e.g., "$50 million companies")
            prefix = sentence[max(0, match.start() - 4) : match.start()]
            if any(sym in prefix for sym in ("$", "₹", "€", "£")):
                continue
            value = _parse_number(match.group("value"))
            if value is None or value <= 0:
                continue
            raw_scale = (match.group("scale") or "").strip().lower()
            if raw_scale and raw_scale in _SCALE_MAP:
                unit_name, multiplier = _SCALE_MAP[raw_scale]
                normalized = value * multiplier
            else:
                # Ignore tiny standalone counts like "2 businesses" unless scaled or >= 100
                if value < 100:
                    continue
                unit_name = "customers"
                normalized = value
            add_fact(
                ExtractedNumericFact(
                    metric_type=NumericMetricType.CUSTOMER_COUNT,
                    value=value,
                    normalized_value=normalized,
                    unit=unit_name,
                    currency=None,
                    geography=geography,
                    year=year,
                    forecast_period=None,
                    raw_excerpt=excerpt,
                )
            )

        # 5. Annual spending / ARPU
        for match in _ARPU_RE.finditer(sentence):
            value = _parse_number(match.group("value"))
            currency = _normalize_currency(match.group("currency"))
            period = (match.group("period") or match.group("period2") or "").strip().lower()
            if value is None or value <= 0 or currency is None or not period:
                continue
            if "month" in period:
                annualized = value * 12.0
                unit_name = "currency_per_month"
            else:
                annualized = value
                unit_name = "currency_per_year"
            add_fact(
                ExtractedNumericFact(
                    metric_type=NumericMetricType.SPENDING_OR_ARPU,
                    value=value,
                    normalized_value=annualized,
                    unit=unit_name,
                    currency=currency,
                    geography=geography,
                    year=year,
                    forecast_period=None,
                    raw_excerpt=excerpt,
                )
            )

        # 6. Market share / adoption rate percentages
        for match in _MARKET_SHARE_RE.finditer(sentence):
            raw_val = match.group("val1") or match.group("val2")
            if raw_val is None:
                continue
            value = _parse_number(raw_val)
            if value is None or value <= 0 or value > 100:
                continue
            add_fact(
                ExtractedNumericFact(
                    metric_type=NumericMetricType.MARKET_SHARE,
                    value=value,
                    normalized_value=value / 100.0,
                    unit="percent",
                    currency=None,
                    geography=geography,
                    year=year,
                    forecast_period=None,
                    raw_excerpt=excerpt,
                )
            )

    return facts


def _select_evidence_type(
    reliability: EvidenceReliability,
    numeric_facts: list[ExtractedNumericFact],
    categories: list[MarketQueryCategory],
) -> EvidenceType:
    if numeric_facts:
        if reliability == EvidenceReliability.OFFICIAL_STATISTICS:
            return EvidenceType.PUBLISHED_STATISTIC
        has_size_or_cagr = any(
            fact.metric_type in {NumericMetricType.MARKET_SIZE, NumericMetricType.CAGR}
            for fact in numeric_facts
        )
        if has_size_or_cagr:
            return EvidenceType.INDUSTRY_ESTIMATE
        return EvidenceType.PUBLISHED_STATISTIC
    if (
        reliability == EvidenceReliability.CUSTOMER_SIGNAL
        or MarketQueryCategory.CUSTOMER_PAIN_POINTS in categories
    ):
        return EvidenceType.CUSTOMER_FEEDBACK
    return EvidenceType.QUALITATIVE_FINDING


def _build_claim(hit: MarketSearchHit) -> str:
    content = re.sub(r"\s+", " ", (hit.content or "").strip())
    if content:
        return content[:360].rstrip() + ("..." if len(content) > 360 else "")
    title = (hit.title or "").strip()
    if title:
        return title
    return "Retrieved source snippet contained no extractable body text."


class MarketEvidenceExtractor:
    """Converts deduplicated Tavily search results into structured MarketEvidenceItem records."""

    def extract(
        self,
        search_report: MarketSearchReport,
        *,
        target_geography: str,
    ) -> list[MarketEvidenceItem]:
        """Convert search hits into validated, source-ID-indexed MarketEvidenceItem records."""
        items: list[MarketEvidenceItem] = []

        for index, hit in enumerate(search_report.hits, start=1):
            source_id = f"SRC{index:03d}"
            publisher, reliability = _classify_domain(hit.domain)
            combined_text = f"{hit.title}. {hit.content}".strip(". ")
            numeric_facts = extract_numeric_facts(
                combined_text,
                target_geography=target_geography,
            )

            primary_currency = next(
                (fact.currency for fact in numeric_facts if fact.currency),
                None,
            )
            primary_unit = next(
                (fact.unit for fact in numeric_facts if fact.unit),
                None,
            )
            geography = (
                next((fact.geography for fact in numeric_facts if fact.geography), None)
                or _detect_geography(combined_text, target_geography)
            )
            year, forecast_period = _extract_forecast_and_year(combined_text)
            reporting_period = forecast_period or (str(year) if year is not None else None)

            evidence_type = _select_evidence_type(
                reliability,
                numeric_facts,
                hit.matched_categories,
            )

            items.append(
                MarketEvidenceItem(
                    source_id=source_id,
                    title=hit.title,
                    url=hit.url,
                    publisher=publisher,
                    published_date=hit.published_date,
                    claim=_build_claim(hit),
                    numeric_facts=numeric_facts,
                    currency=primary_currency,
                    unit=primary_unit,
                    geography=geography,
                    reporting_period=reporting_period,
                    evidence_type=evidence_type,
                    reliability=reliability,
                    reliability_note=_RELIABILITY_NOTES[reliability],
                    matched_queries=list(hit.matched_queries),
                    matched_categories=list(hit.matched_categories),
                    relevance_score=hit.relevance_score,
                )
            )

        return items
