# Agent 1 API contract

This document records the request and response models used by `POST /api/v1/agent1/run`. Field names below come from the Pydantic schemas in `backend/app/schemas/`.

## Request JSON

```json
{
  "idea": "string (minimum 20 characters)",
  "target_geography": "string (minimum 2 characters)"
}
```

Both fields are required strings. `target_customer` is not part of this request schema and clients should omit it. The schema does not explicitly forbid extra fields, so Pydantic may ignore an extra field rather than reject the request.

## Response JSON

The response has five top-level fields:

```json
{
  "idea_brief": {},
  "research_plan": {},
  "search_report": {},
  "evidence_package": {},
  "execution_metadata": {}
}
```

### `idea_brief` (`IdeaBrief`)

`problem: string`, `solution: string`, `target_customers: string[]`, `industry: string`, `business_model: string | null`, `target_geography: string`, `missing_information: string[]`, and `assumptions: string[]`.

### `research_plan` (`ResearchQueryPlan`)

`target_geography: string`, `industry: string`, `queries: ResearchQuery[]`, `research_gaps: string[]`, and `assumptions_to_validate: string[]`. Each query contains `category`, `query`, `rationale`, and `priority`. Categories are `market_research`, `competitor_research`, `customer_pain_points`, `pricing_and_business_models`, and `industry_trends`; priority is `high`, `medium`, or `low`.

### `search_report` (`SearchExecutionReport`)

Contains integer counters `total_queries`, `successful_queries`, `failed_queries`, `total_results_retrieved`, and `unique_sources_count`, plus `sources: SourceRecord[]` and `errors: SearchQueryError[]`.

Each source has `title`, `url`, `content`, `query`, `category`, `matched_queries`, `matched_categories`, `relevance_score: number | null`, `published_date: string | null`, and `domain: string | null`. Each search error has `query`, `category`, `error_type`, and `message`.

### `evidence_package` (`EvidencePackage`)

Contains `total_sources_received`, `unique_sources`, `duplicate_sources`, `total_categories`, `categories: EvidenceCategoryGroup[]`, `metadata_quality_summary: MetadataQualitySummary`, `uncovered_categories`, and `packaging_errors: PackagingError[]`.

Each category group has `category`, `evidence_items: PackagedEvidence[]`, `total_evidence`, `unique_domains`, and `coverage_status` (`none`, `limited`, `moderate`, or `broad`). Each packaged item has `evidence_id`, nullable `title`, `url`, nullable `domain`, nullable `content_snippet`, `research_category`, `originating_queries`, `matched_categories`, nullable `relevance_score`, nullable `published_date`, `metadata_completeness`, and `missing_metadata`.

The metadata summary has `average_completeness`, `complete_metadata_count`, `partial_metadata_count`, `minimal_metadata_count`, and `missing_field_counts`. Packaging errors contain nullable `url`, `error_type`, and `message`.

### `execution_metadata` (`Agent1ExecutionMetadata`)

Contains `idea_analysis_provider`, `idea_analysis_model`, `idea_analysis_fallback_used`, `query_planning_provider`, `query_planning_model`, `query_planning_fallback_used`, `total_queries`, `successful_queries`, `failed_queries`, `total_sources_retrieved`, `unique_sources_count`, `packaged_unique_sources`, `duplicate_sources_merged`, `uncovered_categories`, `average_metadata_completeness`, `overall_status` (`success`, `partial_success`, or `no_sources`), and `errors: Agent1ExecutionError[]`.

Each execution error contains `stage`, `error_type`, `message`, nullable `query`, and nullable `category`.

Optional/nullable values may be serialized as `null`; list fields may be empty. Evidence coverage and metadata completeness measure volume and metadata presence, respectively. This deterministic package does not label items as supporting or contradicting a claim.
