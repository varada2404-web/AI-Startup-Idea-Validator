# PitchCheck.ai — Backend API Contract

This document defines the exact HTTP API contract exposed by the PitchCheck backend (`backend/app/main.py` and `backend/app/api/routes.py`) for frontend integration. Every field, type, constraint, and enum value is derived directly from the live Pydantic schemas.

---

## 1. Operational Modes & Error Envelope Conventions

### Modes (`VALIDATOR_MODE`)
- **`demo`** (default): Zero external network calls or provider client instantiation. Deterministic local placeholders are clearly marked as simulated. Legacy `/api/search` and `/api/search/single` return HTTP `503` in DEMO mode.
- **`live`**: Requires `GEMINI_API_KEY`, `TAVILY_API_KEY`, and `GEMINI_MODEL` (optional `GROQ_API_KEY` / `GROQ_MODEL` fallback for Agents 1 & 2). Enforces:
  - **Unified process-wide workflow admission control** (`max_active_live_runs`, default `1`, max `8`) shared between `POST /api/v1/orchestrator/run` and `POST /api/v1/validations` (HTTP `429 live_run_limit`, checked before constructing per-request providers on `/api/v1/orchestrator/run`, released automatically on completion, error, timeout, or cancellation).
  - **Process-wide provider concurrency caps** (`max_concurrent_provider_calls`, default `4`, range `1..4`):
    - Synchronous Tavily calls (Agent 1, Agent 2, `/api/v1/ideas/search`, and legacy `/api/search*`) are bounded by an app-scoped `threading.BoundedSemaphore` (`sync_provider_semaphore`).
    - Asynchronous Tavily calls (Agent 3 on `/api/v1/orchestrator/run` and `/api/v1/competitors`, plus M1 `/api/v1/validations`) are bounded by an app-scoped `asyncio.Semaphore` (`provider_semaphore`).
  - **Token limits**: `gemini_max_output_tokens` (default `2048`, range `256..8192`) for M1 idea understanding, and `competitor_analysis_max_output_tokens` (default `8192`, range `1024..16384`) for Agent 3 verbatim-excerpt JSON output.

### Error Response Formats
- **Orchestrator & M1/M2 Routes** (`/api/v1/orchestrator/run`, `/api/v1/competitors`, `/api/v1/validations`, `/api/v1/validations/{run_id}`):
  ```json
  {
    "error": {
      "code": "invalid_request | live_run_limit | orchestration_request_failed | competitor_search_failed | run_not_found | http_error",
      "message": "Human-readable safe message (never contains raw secrets or stack traces)",
      "stage": "request | api"
    }
  }
  ```
- **Agent 1 & Agent 2 Standalone Routes** (`/api/v1/agent1/run`, `/api/v1/agent2/market-analysis`, `/api/v1/ideas/*`, `/api/search*`):
  Standard FastAPI `{"detail": ...}` envelope (validation errors return a list of Pydantic error objects; application errors return a string or structured `{error, message, ...}` object).

---

## 2. Health & Static Frontend Endpoints

### `GET /`
- **Content negotiation**:
  - `Accept: text/html` → serves `frontend/index.html` (`200 OK`, `text/html`).
  - Otherwise → `200 OK` JSON (`HealthResponse`):
    ```json
    { "message": "AI Startup Idea Validator API is running" }
    ```

### `GET /api/v1/health`
Frontend uses this to determine DEMO vs LIVE status (`healthModeLabel()`).

**Response (`200 OK`):**
```json
{
  "status": "ok",
  "mode": "DEMO",
  "live_research": false,
  "live_providers_enabled": false,
  "message": "AI Startup Idea Validator API is running",
  "agent1_endpoint": "/api/v1/agent1/run"
}
```
- `mode`: `"DEMO"` or `"LIVE"`
- `live_research`: `boolean`
- `live_providers_enabled`: `boolean`

---

## 3. Primary Frontend Orchestration Endpoint

### `POST /api/v1/orchestrator/run`
Executes the hybrid LangGraph multi-agent workflow:
`START → Agent 1 (Idea Research) → Agent 2 (Market Analysis) → Agent 3 (Competitor Analysis) → aggregate → END`

Internal bounded search concurrency (`min(3, max_concurrent_provider_calls)`) runs inside Agent 1 and Agent 3 with deterministic ordered reduction; Agent 2 runs sequentially.

#### Request Schema (`StartupSubmission`)
| Field | Type | Required | Constraints |
|---|---|---|---|
| `idea` | `string` | Yes | `min_length=20`, `max_length=4000`, stripped |
| `target_geography` | `string` | Yes | `min_length=2`, `max_length=120`, stripped |
| `target_customer` | `string \| null` | No | `max_length=300`, default `null` |
| `run_id` | `string` | No | `min_length=1`, `max_length=128`, auto UUIDv4 if omitted |

#### Response Schema (`200 OK` — `OrchestrationResponse`)
Agent-level failures are represented inside the typed `200 OK` `OrchestrationResponse` so upstream outputs are preserved for the UI.

| Field | Type | Description |
|---|---|---|
| `run_id` | `string` | Run identifier echoed from submission |
| `submission` | `StartupSubmission` | Original user input retained verbatim |
| `agent1` | `AgentResult[Agent1RunResponse]` | Agent 1 lifecycle status, typed output, sanitized errors |
| `agent2` | `AgentResult[MarketAnalysisResponse]` | Agent 2 lifecycle status, typed output, sanitized errors |
| `agent3` | `AgentResult[CompetitorReport]` | Agent 3 lifecycle status, typed output, sanitized errors |
| `overall_status` | `"succeeded" \| "partial" \| "failed"` | Aggregate workflow execution outcome |

#### Execution Status vs Evidence Status (Strictly Separate)
- **`AgentResult.status` (`AgentStatus`)**: `"idle" | "waiting" | "running" | "succeeded" | "failed" | "skipped"` (exact 6 lifecycle states).
  - `overall_status = "succeeded"` iff all 3 agents have `status == "succeeded"`.
  - `overall_status = "failed"` when Agent 1 did not succeed (`agent2.status == "skipped"`, `agent3.status == "skipped"`).
  - `overall_status = "partial"` when Agent 1 succeeded, and either Agent 2 failed (`agent3.status == "skipped"`) or Agent 3 failed (Agent 1 & Agent 2 outputs preserved).
- **Evidence quality is inside each agent's `output`**, NOT in `AgentResult.status`:
  - Agent 1: `output.execution_metadata.overall_status` (`"success" | "partial_success" | "no_sources"`).
  - Agent 2: `output.status` (`"completed" | "partial" | "failed"`), `output.overall_confidence` (`"low" | "medium" | "high"`), `output.limitations`. (`MarketAnalysisStatus.PARTIAL` maps to `agent2.status == "succeeded"` and proceeds to Agent 3; `MarketAnalysisStatus.FAILED` maps to `agent2.status == "failed"` and skips Agent 3.)
  - Agent 3: `output.search_status` (`"succeeded" | "partial" | "failed" | "unknown"`), `output.evidence_status` (`"source_attributed" | "partial" | "degraded" | "insufficient"`), `output.unavailable_information`, `output.unsupported_claims_count`.

#### `AgentError` Shape (Sanitized)
```json
{
  "agent": "agent1 | agent2 | agent3",
  "code": "timeout | agent_execution_failed | upstream_dependency_failed",
  "message": "Sanitized human-readable message",
  "occurred_at": "2026-12-14T18:00:00Z"
}
```

#### Representative `OrchestrationResponse` (Success / Partial / Failure)

**Success (`overall_status: "succeeded"`):**
```json
{
  "run_id": "550e8400-e29b-41d4-a716-446655440000",
  "submission": {
    "run_id": "550e8400-e29b-41d4-a716-446655440000",
    "idea": "A mobile app that forecasts inventory for independent retail shops.",
    "target_geography": "India",
    "target_customer": "Independent shop owners"
  },
  "agent1": {
    "status": "succeeded",
    "output": {
      "idea_brief": { "...": "IdeaBrief" },
      "research_plan": { "...": "ResearchQueryPlan" },
      "search_report": { "...": "SearchExecutionReport" },
      "evidence_package": { "...": "EvidencePackage" },
      "execution_metadata": { "overall_status": "success", "...": "..." }
    },
    "errors": []
  },
  "agent2": {
    "status": "succeeded",
    "output": {
      "agent": "market_analysis",
      "status": "completed",
      "idea_id": "550e8400-e29b-41d4-a716-446655440000",
      "market_overview": { "...": "MarketOverview" },
      "market_size": { "...": "MarketSizeBreakdown (tam/sam/som)" },
      "market_growth": { "...": "MarketGrowth" },
      "customer_analysis": { "...": "CustomerAnalysis" },
      "industry_opportunities": [],
      "geographic_opportunities": [],
      "evidence": [],
      "limitations": [],
      "overall_confidence": "medium",
      "execution_metadata": { "...": "MarketAnalysisExecutionMetadata" }
    },
    "errors": []
  },
  "agent3": {
    "status": "succeeded",
    "output": {
      "idea": "A mobile app that forecasts inventory for independent retail shops.",
      "competitors": [],
      "gap_analysis": [],
      "market_gap_claims": [],
      "summary": "...",
      "search_queries_used": ["..."],
      "errors": [],
      "sources": [],
      "evidence_status": "partial",
      "search_status": "succeeded",
      "unavailable_information": [],
      "unsupported_claims_count": 0
    },
    "errors": []
  },
  "overall_status": "succeeded"
}
```

**Partial (`overall_status: "partial"` — e.g., Agent 2 failed, Agent 3 skipped):**
- `agent1.status == "succeeded"` (output preserved)
- `agent2.status == "failed"` (`output` is `null` on exception or the typed `MarketAnalysisResponse` with `status == "failed"`)
- `agent3.status == "skipped"`, `agent3.output == null`, `agent3.errors == [{"agent": "agent3", "code": "upstream_dependency_failed", "message": "Agent 3 was skipped because Agent 2 did not complete.", "occurred_at": "..."}]`

**Failure (`overall_status: "failed"` — Agent 1 failed):**
- `agent1.status == "failed"`, `agent1.output == null`, `agent1.errors == [{"agent": "agent1", "code": "timeout | agent_execution_failed", ...}]`
- `agent2.status == "skipped"`, `agent3.status == "skipped"`

#### HTTP Error Responses on `POST /api/v1/orchestrator/run`
- `422 Unprocessable Entity`: Invalid `StartupSubmission` (`error.code = "invalid_request"`).
- `429 Too Many Requests`: Unified process-wide LIVE concurrency limit (`max_active_live_runs`, shared with `/api/v1/validations`) reached (`error.code = "live_run_limit"`). Checked before per-request provider construction.
- `500 Internal Server Error`: Unexpected non-agent request failure (`error.code = "orchestration_request_failed"`).

#### Timeout & Retry Policy (LangGraph)
- **Overall workflow deadline**: `300s` (`agent1`: `120s`, `agent2`: `120s`, `agent3`: `90s`, `min_node_budget`: `5s`). Each node's timeout is bounded by remaining workflow budget.
- **Retries**: DEMO mode runs `0 / 0 / 0` retries. LIVE mode runs `1 / 0 / 0` retries (Agent 1 gets 1 bounded retry for transient sync Tavily failures; Agent 2 degrades internally; Agent 3 retries remain `0` while `tavily_max_retries > 0`). Auth/config/validation/unknown errors and timed-out sync workers are never retried.

---

## 4. Standalone Agent Endpoints

Standalone single-agent endpoints do **not** consume the multi-agent workflow `max_active_live_runs` slot, so single-agent probes can run independently; in LIVE mode all of them respect `VALIDATOR_MODE`, sanitize errors, and enforce process-wide `max_concurrent_provider_calls` semaphore bounds (`sync_provider_semaphore` for Agents 1 & 2; `provider_semaphore` for Agent 3).

### Agent 1 — `POST /api/v1/agent1/run`
Runs Agent 1 independently (`IdeaAnalyzer → QueryPlanner → SearchExecutor(max_concurrent_searches=1) → EvidencePackager`).

- **Request (`StartupIdeaInput`)**:
  - `idea` (`string`, required, `min_length=20`)
  - `target_geography` (`string`, required, `min_length=2`)
- **Response (`200 OK` — `Agent1RunResponse`)**:
  - `idea_brief` (`IdeaBrief`): `problem`, `solution`, `target_customers`, `industry`, `business_model`, `target_geography`, `missing_information`, `assumptions`
  - `research_plan` (`ResearchQueryPlan`): `target_geography`, `industry`, `queries` (10–15 across 5 `ResearchCategory` values), `research_gaps`, `assumptions_to_validate`
  - `search_report` (`SearchExecutionReport`): `total_queries`, `successful_queries`, `failed_queries`, `total_results_retrieved`, `unique_sources_count`, `sources` (`SourceRecord[]`), `errors` (`SearchQueryError[]`)
  - `evidence_package` (`EvidencePackage`): `total_sources_received`, `unique_sources`, `duplicate_sources`, `total_categories`, `categories` (`EvidenceCategoryGroup[]`), `metadata_quality_summary`, `uncovered_categories`, `packaging_errors`
  - `execution_metadata` (`Agent1ExecutionMetadata`): provider/model/fallback flags for idea analysis & query planning, query/source counts, `overall_status` (`"success" | "partial_success" | "no_sources"`), `errors`
- **HTTP Errors**: `422` (validation), `502` (`llm_auth_failed`, `invalid_llm_output`, `llm_schema_validation_failed`, `search_auth_failed`), `503` (`llm_not_configured`, `llm_unavailable`, `search_not_configured`, `search_unavailable`, `all_llm_providers_failed`, `web_search_failed`), `504` (`llm_timeout`, `web_search_failed` when all timed out), `500`.

### Agent 2 — `POST /api/v1/agent2/market-analysis`
Runs Agent 2 independently (`MarketQueryPlanner → MarketSearchExecutor → MarketEvidenceExtractor → MarketSizer → MarketEvidenceAnalyzer`).

- **Request (`MarketAnalysisRequest`)**:
  - Required: `idea` (`20..4000`), `target_geography` (`2..120`)
  - Optional: `idea_id` (`<=128`), `target_customer` (`<=300`), `industry_hint` (`<=160`), `business_model_hint` (`<=160`), `pricing_hint_annual` (`>0`, finite), `currency` (`3..10`, uppercased), `max_results_per_query` (`1..5`, default `3`), `max_queries` (`3..12`, default `10`), `search_depth` (`"basic" | "advanced"`, default `"basic"`)
- **Response (`200 OK` — `MarketAnalysisResponse`)**:
  - Response headers when an LLM call occurred: `X-LLM-Provider`, `X-LLM-Model`, `X-LLM-Fallback-Used`.
  - Body: `agent` (`"market_analysis"`), `status` (`"completed" | "partial" | "failed"`), `idea_id`, `market_overview`, `market_size` (`currency`, `tam`, `sam`, `som`, `discrepancies` — `som <= sam <= tam` enforced; missing baselines return `value: null`, `method: "unavailable"`, `unavailable_reason`), `market_growth`, `customer_analysis`, `industry_opportunities`, `geographic_opportunities`, `evidence` (`MarketEvidenceItem[]` with `SRC###` IDs), `limitations`, `overall_confidence` (`"low" | "medium" | "high"`), `execution_metadata`.
- **HTTP Errors**: `422` (validation), `500` (unexpected internal error; provider failures degrade gracefully inside `200 OK` response).

### Agent 3 — `POST /api/v1/competitors`
Runs Agent 3 (`CompetitorDiscoveryAgent`) standalone.

- **Request (`CompetitorRequest`)**:
  - `idea` (`string`, required, `min_length=10`, `max_length=1000`)
- **Response (`200 OK` — `CompetitorReport`)**:
  - `idea`, `competitors` (`CompetitorProfile[]` — every profile requires source-attributed identity & offering excerpts; `official_url` requires unambiguous explicit ownership excerpt without third-party conflict; `competitor_type` is `"direct" | "indirect" | "substitute" | "unknown"` with `"Analytical inference: ..."` basis), `gap_analysis`, `market_gap_claims`, `summary`, `search_queries_used`, `errors`, `sources` (`EvidenceSource[]` with stable `source_id` and `occurrences`), `evidence_status` (`"source_attributed" | "partial" | "degraded" | "insufficient"`), `search_status` (`"succeeded" | "partial" | "failed" | "unknown"`), `unavailable_information`, `unsupported_claims_count`.
- **HTTP Errors**: `422` (`invalid_request`), `503` (`competitor_search_failed`, sanitized message).

---

## 5. Additional Backend Endpoints (Sub-Stage, M1 Async Pipeline, Legacy)

| Method & Path | Request Schema | Response Schema | Purpose |
|---|---|---|---|
| `POST /api/v1/ideas` | `StartupIdeaInput` | `StartupIdeaResponse` | Validate/echo startup idea |
| `POST /api/v1/ideas/analyze` | `StartupIdeaInput` | `IdeaBrief` | Agent 1 Step 1 standalone (`X-LLM-*` headers) |
| `POST /api/v1/ideas/plan-research` | `StartupIdeaInput` | `ResearchPlanResponse` | Agent 1 Steps 1–2 standalone (`X-LLM-*` headers) |
| `POST /api/v1/ideas/search` | `ResearchQueryPlan` | `SearchExecutionReport` | Agent 1 Step 3 standalone |
| `POST /api/v1/ideas/package-evidence` | `SearchExecutionReport` | `EvidencePackage` | Agent 1 Step 4 standalone |
| `POST /api/v1/validations` | `ValidationRequest` | `ValidationAccepted` (`202`) | Legacy M1 async SQLite pipeline (enforces `max_active_live_runs`) |
| `GET /api/v1/validations/{run_id}` | — | `ValidationRun` | Poll M1 async pipeline state (`404` if unknown) |
| `POST /api/search` *(deprecated)* | `SearchRequest` | `{"status":"success","data":{...}}` | Legacy `TavilySearchAgent` endpoint — **disabled (HTTP `503`) in DEMO mode**; semaphore-bounded in LIVE mode |
| `POST /api/search/single` *(deprecated)* | `SingleSearchRequest` | `{"status":"success","query":"...","results":[...]}` | Legacy single-query Tavily endpoint — **disabled (HTTP `503`) in DEMO mode**; semaphore-bounded in LIVE mode |
| `GET /api/health` | — | `{"status":"ok","agent":"TavilySearchAgent"}` | Legacy search router health |

*(Note: `SWOTRiskAgent` in `backend/app/agents/swot_risk/` is not exposed via an HTTP endpoint and is not wired into the orchestrator.)*
