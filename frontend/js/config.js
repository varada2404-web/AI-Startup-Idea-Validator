/**
 * Centralized frontend configuration for PitchCheck (Agent 1).
 * Uses same-origin requests when served by FastAPI; can be overridden via window.PITCHCHECK_API_BASE.
 */

export const API_BASE = (
  typeof window !== "undefined" && window.PITCHCHECK_API_BASE
    ? String(window.PITCHCHECK_API_BASE)
    : window.location.origin
).replace(/\/+$/, "");

export const ENDPOINTS = Object.freeze({
  health: `${API_BASE}/api/v1/health`,
  agent1Run: `${API_BASE}/api/v1/agent1/run`,
});

export const REQUEST_TIMEOUT_MS = 120_000;

export const MIN_IDEA_LENGTH = 20;
export const MIN_GEOGRAPHY_LENGTH = 2;

export const CATEGORY_LABELS = Object.freeze({
  market_research: "Market Research",
  competitor_research: "Competitor Research",
  customer_pain_points: "Customer Pain Points",
  pricing_and_business_models: "Pricing & Business Models",
  industry_trends: "Industry Trends",
});

export const PIPELINE_STEPS = Object.freeze([
  {
    id: "idea_analysis",
    label: "Idea Understanding",
    detail: "Extracts problem, solution, customers, industry, business model, assumptions, and gaps via Gemini (Groq fallback).",
  },
  {
    id: "query_planning",
    label: "Research Query Planning",
    detail: "Generates 2–3 targeted search queries per category across five research dimensions.",
  },
  {
    id: "web_search",
    label: "Tavily Web Search",
    detail: "Executes planned queries sequentially, retrieves live web snippets, and preserves URL provenance.",
  },
  {
    id: "evidence_packaging",
    label: "Deterministic Evidence Packaging",
    detail: "Deduplicates canonical URLs, groups sources across all five categories, and scores metadata presence.",
  },
]);
