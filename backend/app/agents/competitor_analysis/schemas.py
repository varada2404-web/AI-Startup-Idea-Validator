"""Public schemas for evidence-grounded competitor analysis."""

import re
from enum import StrEnum
from typing import Literal
from urllib.parse import urlsplit

from pydantic import AnyHttpUrl, BaseModel, Field, TypeAdapter, model_validator

_HTTP_URL_ADAPTER = TypeAdapter(AnyHttpUrl)


class CompetitorSearchStatus(StrEnum):
    """Outcome of Agent 3 search calls, distinct from evidence quality or conclusions."""

    SUCCEEDED = "succeeded"
    PARTIAL = "partial"
    FAILED = "failed"
    UNKNOWN = "unknown"

ClaimField = Literal[
    "competitor_identity",
    "official_website",
    "description",
    "offering",
    "strength",
    "weakness",
    "market_gap",
]
ClaimType = Literal["source_attributed", "inference"]
EvidenceStatus = Literal["source_attributed", "partial", "degraded", "insufficient"]
EvidenceQuality = Literal["single_source", "multiple_sources"]
CompetitorType = Literal["direct", "indirect", "substitute", "unknown"]


class SourceOccurrence(BaseModel):
    """One unique query/category retrieval; occurrence order follows retrieval order."""

    query: str = ""
    category: str = ""


class EvidenceSource(BaseModel):
    """A retrieved search result that can be cited by a stable per-result ID."""

    source_id: str = Field(min_length=1)
    url: str = Field(min_length=1)
    title: str = ""
    query: str = Field(
        default="",
        description="Legacy first-seen query; occurrences is the authoritative record.",
    )
    category: str = Field(
        default="",
        description="Legacy first-seen category; occurrences is the authoritative record.",
    )
    text: str = ""
    occurrences: list[SourceOccurrence] = Field(default_factory=list)


class SourceExcerpt(BaseModel):
    """Exact source text returned with the ID of the retrieved result it came from."""

    source_id: str = Field(min_length=1)
    excerpt: str = Field(min_length=1)
    source_url: str | None = None
    source_title: str | None = None


class EvidenceClaim(BaseModel):
    """A verbatim source attribution or an explicitly labeled analysis inference."""

    field: ClaimField
    text: str
    claim_type: ClaimType
    source_ids: list[str] = Field(min_length=1)
    source_excerpts: list[SourceExcerpt] = Field(min_length=1)
    inference_basis: str | None = None

    @model_validator(mode="after")
    def validate_source_representation(self) -> "EvidenceClaim":
        excerpt_ids = list(dict.fromkeys(item.source_id for item in self.source_excerpts))
        if excerpt_ids != self.source_ids:
            raise ValueError("source_ids must match the cited source excerpts.")
        if self.claim_type == "source_attributed" and any(
            item.excerpt != self.text for item in self.source_excerpts
        ):
            raise ValueError("Source-attributed claim text must equal each exact excerpt.")
        if self.claim_type == "inference" and not (self.inference_basis or "").strip():
            raise ValueError("Inference claims require an explicit evidence basis.")
        return self


class CompetitorProfile(BaseModel):
    """A competitor candidate with evidence URLs and separately supported official URL."""

    name: str
    url: str = Field(
        description=(
            "Legacy representative evidence URL selected from valid identity sources by "
            "lexically smallest source_id, then normalized URL and exact excerpt."
        )
    )
    official_url: str | None = Field(
        default=None,
        description=(
            "Source-attributed URL claim only; it is not independent proof of publisher "
            "ownership. Omit when source identity is ambiguous."
        ),
    )
    competitor_type: CompetitorType = Field(
        default="unknown",
        description="Analytical classification, not an independently verified fact.",
    )
    classification_basis: str | None = Field(
        default=None,
        description="Analytical inference basis; must be explicitly labeled as such.",
    )
    domain: str = Field(
        default="",
        description=(
            "Normalized host of the canonical identity evidence source (smallest source_id, "
            "then normalized URL and excerpt); this is an evidence-source domain, not the "
            "competitor's official domain."
        ),
    )
    description: str = ""
    source_urls: list[str] = Field(
        default_factory=list,
        description="URLs of retrieved evidence records supporting this profile.",
    )
    offerings: list[str] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    claims: list[EvidenceClaim] = Field(default_factory=list)
    evidence_quality: EvidenceQuality | None = None
    unavailable_fields: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_profile_provenance(self) -> "CompetitorProfile":
        if not _classification_basis_is_valid(self.competitor_type, self.classification_basis):
            self.competitor_type = "unknown"
            self.classification_basis = (
                "Analytical inference: The relationship could not be established from the "
                "available evidence."
            )

        claims_by_field: dict[str, list[EvidenceClaim]] = {}
        for claim in self.claims:
            claims_by_field.setdefault(claim.field, []).append(claim)
        expected_source_ids = list(
            dict.fromkeys(source_id for claim in self.claims for source_id in claim.source_ids)
        )
        if self.source_ids != expected_source_ids:
            raise ValueError("Profile source_ids must refer exactly to its provenance claims.")

        identity_claims = claims_by_field.get("competitor_identity", [])
        if not identity_claims or any(
            claim.claim_type != "source_attributed" for claim in identity_claims
        ):
            raise ValueError(
                "Every competitor profile requires source-attributed identity evidence."
            )
        for claim in identity_claims:
            for excerpt in claim.source_excerpts:
                if not _has_affirmative_identity_evidence(excerpt.excerpt, self.name):
                    raise ValueError(
                        "Competitor identity evidence must affirmatively associate "
                        "the named company."
                    )
                if not excerpt.source_url:
                    raise ValueError("Identity evidence requires its source URL metadata.")
                if _normalize_http_url(excerpt.source_url) is None:
                    raise ValueError("Identity evidence requires a valid HTTP(S) source URL.")

        identity_excerpt = _canonical_identity_excerpt(identity_claims, self.name)
        representative_url = identity_excerpt.source_url
        derived_domain = _evidence_domain(representative_url or "")
        if derived_domain is None:
            raise ValueError("A valid representative identity source URL is required.")
        if self.url != representative_url:
            raise ValueError(
                "The legacy profile URL must be its representative identity source URL."
            )
        if self.domain != derived_domain:
            raise ValueError("domain must match the representative evidence-source URL.")

        offering_claims = [
            claim
            for claim in claims_by_field.get("offering", [])
            if claim.claim_type == "source_attributed"
        ]
        if not offering_claims:
            raise ValueError("A competitor profile requires source-attributed offering evidence.")
        for claim in offering_claims:
            if any(
                not _has_affirmative_offering_evidence(excerpt.excerpt, self.name)
                for excerpt in claim.source_excerpts
            ):
                raise ValueError(
                    "Offering evidence must affirmatively associate the offering "
                    "with the competitor."
                )

        for field_name, claim_field in (
            ("description", "description"),
            ("offerings", "offering"),
            ("strengths", "strength"),
            ("weaknesses", "weakness"),
        ):
            source_claims = [
                claim
                for claim in claims_by_field.get(claim_field, [])
                if claim.claim_type == "source_attributed"
            ]
            expected_values = [
                f'Source excerpt [{", ".join(claim.source_ids)}]: "{claim.text}"'
                for claim in source_claims
            ]
            actual_value = getattr(self, field_name)
            expected_value = (
                "; ".join(expected_values) if field_name == "description" else expected_values
            )
            if actual_value != expected_value:
                raise ValueError(f"{field_name} must be populated only from attributed claims.")

        if self.official_url is not None:
            official_claims = [
                claim
                for claim in claims_by_field.get("official_website", [])
                if claim.claim_type == "source_attributed"
            ]
            if not official_claims:
                raise ValueError(
                    "official_url requires a source-attributed official_website claim."
                )
            if not any(
                excerpt.source_url is not None
                and bool((excerpt.source_title or "").strip())
                and _normalize_http_url(excerpt.source_url)
                == _normalize_http_url(self.official_url)
                and not _looks_like_third_party_metadata(
                    excerpt.source_url, excerpt.source_title or ""
                )
                and _is_explicit_official_ownership(
                    self.name, self.official_url, excerpt.excerpt
                )
                for claim in official_claims
                for excerpt in claim.source_excerpts
            ):
                raise ValueError(
                    "official_url requires an exact, unambiguous affirmative ownership excerpt."
                )
            profile_source_texts = [
                excerpt.excerpt
                for claim in self.claims
                for excerpt in claim.source_excerpts
            ]
            if _official_url_has_conflict(self.name, self.official_url, profile_source_texts):
                raise ValueError("official_url conflicts with other cited profile evidence.")
        return self


class CompetitorReport(BaseModel):
    """Full output with explicit evidence state and retrievable source references."""

    idea: str
    competitors: list[CompetitorProfile] = Field(default_factory=list)
    gap_analysis: list[str] = Field(default_factory=list)
    market_gap_claims: list[EvidenceClaim] = Field(default_factory=list)
    summary: str = ""
    search_queries_used: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    sources: list[EvidenceSource] = Field(default_factory=list)
    evidence_status: EvidenceStatus = "insufficient"
    # Additive default keeps existing callers and stored response fixtures valid,
    # while keeping search execution outcome separate from evidence_status.
    search_status: CompetitorSearchStatus = CompetitorSearchStatus.UNKNOWN
    unavailable_information: list[str] = Field(default_factory=list)
    unsupported_claims_count: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_report_sources(self) -> "CompetitorReport":
        if self.evidence_status == "source_attributed" and self.competitors:
            raise ValueError(
                "Reports containing analytical competitor classifications cannot be "
                "labeled source_attributed."
            )
        source_map = {source.source_id: source for source in self.sources}
        if len(source_map) != len(self.sources):
            raise ValueError("Report source IDs must be unique.")
        for profile in self.competitors:
            if any(source_id not in source_map for source_id in profile.source_ids):
                raise ValueError("Profile source IDs must exist in the report sources.")
            referenced_sources = {source_map[source_id].url for source_id in profile.source_ids}
            if not set(profile.source_urls).issubset(referenced_sources):
                raise ValueError("Profile source URLs must refer to its cited sources.")
            if profile.url not in referenced_sources:
                raise ValueError("The legacy profile URL must refer to a cited evidence source.")
            for claim in profile.claims:
                for citation in claim.source_excerpts:
                    source = source_map.get(citation.source_id)
                    if source is None or citation.excerpt != source.text:
                        raise ValueError("Claim excerpts must match an existing report source.")
                    if citation.source_url is not None and citation.source_url != source.url:
                        raise ValueError("Excerpt source URLs must match their report source.")
                    if citation.source_title is not None and citation.source_title != source.title:
                        raise ValueError("Excerpt source titles must match their report source.")
            identity_claims = [
                claim for claim in profile.claims if claim.field == "competitor_identity"
            ]
            representative_excerpt = _canonical_identity_excerpt(
                identity_claims, profile.name, source_map
            )
            representative_source = source_map.get(representative_excerpt.source_id)
            if representative_source is None:
                raise ValueError("Canonical identity source ID must resolve to a report source.")
            if profile.url != representative_source.url:
                raise ValueError("Profile URL must match the canonical identity evidence source.")
            if profile.domain != _evidence_domain(representative_source.url):
                raise ValueError(
                    "Profile domain must match the canonical identity evidence source."
                )
            for claim in profile.claims:
                if claim.field == "offering" and claim.claim_type == "source_attributed":
                    for citation in claim.source_excerpts:
                        if not _has_affirmative_offering_evidence(citation.excerpt, profile.name):
                            raise ValueError(
                                "Offering excerpts must associate the offering with the competitor."
                            )
            if profile.official_url is not None:
                normalized_official_url = _normalize_http_url(profile.official_url)
                if not any(
                    claim.field == "official_website"
                    and claim.claim_type == "source_attributed"
                    and len(claim.source_ids) == 1
                    and (source := source_map.get(claim.source_ids[0])) is not None
                    and _normalize_http_url(source.url) == normalized_official_url
                    and not _looks_like_third_party_metadata(source.url, source.title)
                    and _is_explicit_official_ownership(
                        profile.name, profile.official_url, claim.text
                    )
                    for claim in profile.claims
                ):
                    raise ValueError(
                        "official_url must be supported by an affirmative excerpt from "
                        "the retrieved record at that exact URL."
                    )
                if _official_url_has_conflict(
                    profile.name,
                    profile.official_url,
                    [source.text for source in self.sources],
                ):
                    raise ValueError("official_url conflicts with another retrieved source.")
        for claim in self.market_gap_claims:
            for citation in claim.source_excerpts:
                source = source_map.get(citation.source_id)
                if source is None or citation.excerpt != source.text:
                    raise ValueError("Claim excerpts must match an existing report source.")
        return self


def _normalize_http_url(value: str) -> tuple[str, str, int | None, str, str, str] | None:
    """Normalize only URL components needed for safe official URL equality checks."""
    try:
        if any(char.isspace() for char in value):
            return None
        _HTTP_URL_ADAPTER.validate_python(value)
        parsed = urlsplit(value.strip())
        scheme = parsed.scheme.casefold()
        hostname = parsed.hostname
        if (
            scheme not in {"http", "https"}
            or not hostname
            or parsed.username is not None
            or parsed.password is not None
        ):
            return None
        port = parsed.port
        if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
            port = None
        path = parsed.path[:-1] if parsed.path.endswith("/") else parsed.path
        return (
            scheme,
            hostname.casefold().rstrip("."),
            port,
            path,
            parsed.query,
            parsed.fragment,
        )
    except (TypeError, ValueError):
        return None


def _evidence_domain(value: str) -> str | None:
    """Return the normalized host used by the representative evidence source."""
    if _normalize_http_url(value) is None:
        return None
    hostname = urlsplit(value).hostname
    return hostname.casefold().removeprefix("www.") if hostname else None


def _contains_exact_name(text: str, name: str) -> bool:
    """Match the full competitor name as a phrase, without fuzzy/similarity matching."""
    normalized_name = " ".join(name.split())
    if not normalized_name:
        return False
    name_pattern = re.escape(normalized_name).replace(r"\ ", r"\s+")
    return re.search(rf"(?<!\w){name_pattern}(?!\w)", text, flags=re.IGNORECASE) is not None


def _remove_quoted_spans(text: str) -> str:
    """Remove quoted text so it cannot serve as affirmative identity evidence."""
    return re.sub(
        r"“[^”]*”|‘[^’]*’|\"[^\"]*\"|'[^']*'",
        " ",
        text,
    )


def _affirmative_entity_patterns(name: str) -> tuple[str, ...]:
    escaped = re.escape(" ".join(name.split())).replace(r"\ ", r"\s+")
    subject = rf"(?:^|[.!?;:]\s*){escaped}\s+"
    role = (
        r"(?:(?:an?|the)\s+)?(?:[\w-]+\s+){0,3}"
        r"(?:company|business|provider|manufacturer|vendor|supplier|platform|startup|"
        r"brand|corporation|organization|firm)\b"
    )
    actions = (
        r"(?:provides|offers|manufactures|makes|builds|designs|creates|"
        r"develops|produces|operates|sells|supplies)"
    )
    # Match a product-kind head noun, not arbitrary objects of an action verb.
    # Attribution/quotation connectors are excluded so e.g. "provides a quote
    # about Beta software" cannot associate Beta's software with the subject.
    product = (
        r"(?:(?:an?|the)\s+)?"
        r"(?!(?:quote|quotation|comment|statement|example|reference|mention|"
        r"article|report|claim|description)\b)"
        r"(?:(?!\b(?:about|regarding|concerning|quoting|mentioning|describing)\b)"
        r"[\w-]+\s+){0,5}"
        r"(?:software|platform|product|service|solution|system|tool|application|"
        r"feature|capability|forecasting|analytics)\b"
    )
    return (
        subject + rf"(?:is|was)\s+{role}",
        subject + rf"{actions}\s+{product}",
        subject + rf"(?:is|was)\s+{role}\s+that\s+{actions}\s+{product}",
        subject + r"(?:'s|’s)\s+(?:[\w-]+\s+){0,3}"
        r"(?:product|platform|software|service|solution|system|tool|application)\b",
        subject + r"(?:owns|operates|manufactures|develops)\s+(?:the\s+)?"
        r"(?:product|platform|software|service|solution|system|tool|application)\b",
        subject + r"(?:is|was)\s+(?:the\s+)?(?:owner|manufacturer|provider)\s+of\b",
    )


def _has_affirmative_identity_evidence(text: str, name: str) -> bool:
    """Accept narrow affirmative entity assertions; unknown formulations fail closed.

    The pattern set is intentionally small and deterministic. It is not a general
    natural-language entailment check and can omit legitimate but differently worded
    company descriptions.
    """
    if not _contains_exact_name(text, name):
        return False
    unquoted = _remove_quoted_spans(text)
    if not _contains_exact_name(unquoted, name):
        return False
    if _has_conflicting_possessive_product_attribution(unquoted, name):
        return False
    escaped = re.escape(" ".join(name.split())).replace(r"\ ", r"\s+")
    if re.search(
        rf"(?:^|[.!?;:]\s*){escaped}\s+(?:(?:is|was|are|were)\s+(?:not|never)|"
        r"isn't|wasn't|aren't|weren't|does\s+not|did\s+not|doesn't|didn't)\b",
        unquoted,
        flags=re.IGNORECASE,
    ):
        return False
    return any(
        re.search(pattern, unquoted, flags=re.IGNORECASE)
        for pattern in _affirmative_entity_patterns(name)
    )


def _has_conflicting_possessive_product_attribution(text: str, name: str) -> bool:
    """Reject explicit ownership/provider relationships assigning a product elsewhere.

    This is a narrow relationship check, not general contradiction or entailment
    detection. It handles both passive assertions about the candidate's product and
    active assertions that another named entity owns or supplies it.
    """
    escaped = re.escape(" ".join(name.split())).replace(r"\ ", r"\s+")
    product = (
        rf"(?i:{escaped})(?:'s|’s)\s+(?:[\w-]+\s+){{0,4}}"
        r"(?:software|platform|product|service|solution|system|tool|application|"
        r"feature|capability|forecasting|analytics)\b"
    )
    other = r"(?:the\s+)?(?P<other>[A-Za-z][\w&.'-]*(?:\s+[A-Za-z][\w&.'-]*){0,2})"
    passive_patterns = (
        product + rf"\s+belongs\s+to\s+{other}\b",
        product
        + r"\s+(?:is|was|are|were)\s+(?:(?:actually|instead|primarily)\s+)?"
        + r"(?:made|manufactured|developed|built|provided|supplied|owned|operated|"
        + rf"sold|created|produced|designed)\s+by\s+{other}\b",
        product
        + r"\s+(?:is|was|are|were)\s+(?:(?:actually|instead|primarily)\s+)?"
        + rf"(?:licensed)\s+(?:from|by)\s+{other}\b",
        product + rf"\s+(?:is|was|are|were)\s+(?:(?:actually|instead)\s+)?{other}'s\b",
        product + rf"\s+(?:comes|came)\s+from\s+{other}\b",
    )
    active_pattern = (
        rf"(?:^|[.!?;:]\s*){other}\s+"
        r"(?:owns|manufactures|develops|makes|builds|provides|supplies|operates|"
        r"sells|creates|produces|designs|licenses)\s+(?:the\s+)?"
        + product
    )
    normalized_name = re.sub(r"[^a-z0-9]+", " ", name.casefold()).strip()
    for pattern in (*passive_patterns, active_pattern):
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            normalized_other = re.sub(
                r"[^a-z0-9]+", " ", match.group("other").casefold()
            ).strip()
            if normalized_other != normalized_name:
                return True
    return False


def _has_affirmative_offering_evidence(text: str, name: str) -> bool:
    """Require the candidate itself to be the explicit subject of an offering assertion."""
    if not _has_affirmative_identity_evidence(text, name):
        return False
    unquoted = _remove_quoted_spans(text)
    escaped = re.escape(" ".join(name.split())).replace(r"\ ", r"\s+")
    if re.search(
        rf"(?:^|[.!?;:]\s*){escaped}\s+(?:provides|offers|manufactures|makes|builds|"
        r"designs|creates|develops|produces|operates|sells|supplies)\s+(?:no|not|never|none)\b",
        unquoted,
        flags=re.IGNORECASE,
    ):
        return False
    return any(
        re.search(pattern, unquoted, flags=re.IGNORECASE)
        for pattern in (
            _affirmative_entity_patterns(name)[1],
            _affirmative_entity_patterns(name)[2],
            _affirmative_entity_patterns(name)[3],
            _affirmative_entity_patterns(name)[4],
        )
    )


def _canonical_identity_excerpt(
    identity_claims: list[EvidenceClaim], name: str,
    source_map: dict[str, EvidenceSource] | None = None,
) -> SourceExcerpt:
    """Select by (source_id, normalized URL, exact excerpt), independent of input order."""
    candidates = [
        excerpt
        for claim in identity_claims
        if claim.claim_type == "source_attributed"
        for excerpt in claim.source_excerpts
        if _has_affirmative_identity_evidence(excerpt.excerpt, name)
        and excerpt.source_url
        and _normalize_http_url(excerpt.source_url) is not None
        and (
            source_map is None
            or (
                (source := source_map.get(excerpt.source_id)) is not None
                and source.text == excerpt.excerpt
                and source.url == excerpt.source_url
                and (excerpt.source_title is None or source.title == excerpt.source_title)
            )
        )
    ]
    if not candidates:
        raise ValueError("No valid affirmative identity evidence is available.")
    return min(
        candidates,
        key=lambda item: (
            item.source_id,
            repr(_normalize_http_url(item.source_url or "")),
            item.excerpt,
        ),
    )


def _classification_basis_is_valid(competitor_type: str, basis: str | None) -> bool:
    prefix = "Analytical inference:"
    if not basis or not basis.startswith(prefix):
        return False
    reasoning = basis[len(prefix) :].strip()
    normalized = re.sub(r"[^a-z0-9]+", " ", reasoning.casefold()).strip()
    if len(reasoning) < 20 or len(normalized.split()) < 3:
        return False
    placeholders = {
        "unknown",
        "unclear",
        "not enough information",
        "insufficient information",
        "insufficient evidence",
        "cannot determine",
        "unable to determine",
    }
    if normalized in placeholders:
        return False
    unclear_phrases = (
        "relationship is unclear",
        "relationship remains unclear",
        "relationship cannot be determined",
        "unable to determine the relationship",
        "cannot determine the relationship",
        "not enough information to determine",
        "insufficient evidence to determine",
        "relationship remains unknown",
        "relationship cannot be established",
        "cannot establish the relationship",
        "evidence does not clarify the relationship",
        "available evidence does not clarify the relationship",
        "cannot determine whether",
        "not enough evidence to distinguish",
    )
    if competitor_type != "unknown" and any(
        phrase in normalized for phrase in unclear_phrases
    ):
        return False
    if competitor_type != "unknown":
        uncertainty_patterns = (
            r"\bno\s+(?:clear\s+)?(?:basis|evidence|information|way)\s+to\s+"
            r"(?:tell|determine|establish|assess|decide|classify|know|identify|judge)\b",
            r"\b(?:cannot|can't|unable\s+to|not\s+able\s+to)\s+"
            r"(?:tell|determine|establish|assess|decide|classify|know|identify|say|judge)\b",
            r"\b(?:insufficient|not\s+enough)\s+(?:evidence|information|data)\s+"
            r"to\s+(?:tell|determine|establish|assess|decide|classify|identify|judge)\b",
            r"\b(?:unclear|uncertain|not\s+clear)\s+(?:whether|if)\b",
            r"\btoo\s+(?:limited|weak|sparse|incomplete)\s+"
            r"(?:to\s+(?:tell|determine|classify|judge)|evidence\s+to\s+classify)\b",
            r"\b(?:insufficient|not\s+enough|inadequate|limited)\b"
            r"(?:\s+\w+){0,10}\s+(?:to\s+)?(?:establish|determine|decide|assess|tell)\s+"
            r"(?:whether|if)\b(?:\s+\w+){0,8}\s+"
            r"(?:compete|competes|competition|competitor|competitors|relationship)\b",
            r"\b(?:cannot|can't|unable\s+to|not\s+able\s+to)\s+"
            r"(?:establish|determine|decide|assess|tell)\s+(?:whether|if)\b",
        )
        if any(re.search(pattern, normalized) for pattern in uncertainty_patterns):
            return False
        if re.fullmatch(
            r"(?:this|it) is (?:a )?(?:valid|reasonable|relevant) classification "
            r"based on (?:the )?(?:available evidence|available information)",
            normalized,
        ):
            return False
    return True


def _explicit_official_urls(
    name: str, excerpt: str
) -> set[tuple[str, str, int | None, str, str, str]]:
    company = re.escape(" ".join(name.split()))
    captured_url = r"(?P<url>https?://\S+?)"
    patterns = (
        rf"{company}(?:'s|’s) official website is {captured_url}[.!]?",
        rf"{company} official website is {captured_url}[.!]?",
        rf"official website of {company} is {captured_url}[.!]?",
    )
    urls = set()
    for pattern in patterns:
        match = re.fullmatch(pattern, excerpt.strip(), flags=re.IGNORECASE)
        if match:
            normalized = _normalize_http_url(match.group("url").rstrip(".,!?"))
            if normalized is not None:
                urls.add(normalized)
    return urls


def _is_explicit_official_ownership(name: str, url: str, excerpt: str) -> bool:
    """Recognize only narrow, full-snippet affirmative ownership statements."""
    normalized_url = _normalize_http_url(url)
    return bool(
        name.strip()
        and normalized_url is not None
        and normalized_url in _explicit_official_urls(name, excerpt)
    )


def _explicitly_denies_official_url(name: str, url: str, excerpt: str) -> bool:
    company = re.escape(" ".join(name.split()))
    captured_url = r"(?P<url>https?://\S+?)"
    patterns = (
        rf"{company} does not own(?: or control)? {captured_url}[.!]?",
        rf"{company} does not control {captured_url}[.!]?",
        rf"{captured_url} is not owned(?: or controlled)? by {company}[.!]?",
        rf"{captured_url} does not belong to {company}[.!]?",
        (
            rf"(?:the )?(?:url|link|website) {captured_url} "
            rf"is not owned(?: or controlled)? by {company}[.!]?"
        ),
    )
    normalized_url = _normalize_http_url(url)
    if normalized_url is None:
        return False
    for pattern in patterns:
        match = re.fullmatch(pattern, excerpt.strip(), flags=re.IGNORECASE)
        if match and _normalize_http_url(match.group("url").rstrip(".,!?")) == normalized_url:
            return True
    return False


def _official_url_has_conflict(name: str, url: str, excerpts: list[str]) -> bool:
    normalized_url = _normalize_http_url(url)
    if normalized_url is None:
        return True
    for excerpt in excerpts:
        if _explicitly_denies_official_url(name, url, excerpt):
            return True
        if any(
            asserted_url != normalized_url
            for asserted_url in _explicit_official_urls(name, excerpt)
        ):
            return True
    return False


def _looks_like_third_party_metadata(url: str, title: str) -> bool:
    """Refuse sources visibly identified as editorial, review, or directory pages."""
    parts = urlsplit(url)
    searchable = f"{title} {parts.hostname or ''} {parts.path}".casefold()
    tokens = re.sub(r"[^a-z0-9]+", " ", searchable).split()
    return any(
        token in tokens
        for token in (
            "review",
            "reviews",
            "directory",
            "article",
            "editorial",
            "comparison",
            "compare",
            "blog",
        )
    )
