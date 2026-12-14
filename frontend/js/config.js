/** Runtime configuration shared by the PitchCheck browser client. */

export function resolveApiBase({ configuredBase, origin, hostname } = {}) {
  const candidate = typeof configuredBase === "string" ? configuredBase.trim() : "";
  if (candidate) {
    try {
      const parsed = new URL(candidate);
      if (
        !["http:", "https:"].includes(parsed.protocol) || parsed.username || parsed.password ||
        parsed.pathname !== "/" || parsed.search || parsed.hash
      ) {
        return null;
      }
      return parsed.origin.replace(/\/+$/, "");
    } catch {
      return null;
    }
  }

  if (["localhost", "127.0.0.1", "::1", "[::1]"].includes(hostname)) {
    try {
      return new URL(origin).origin;
    } catch {
      return null;
    }
  }
  return null;
}

const browserWindow = typeof window === "undefined" ? null : window;
export const API_BASE = resolveApiBase({
  configuredBase: browserWindow?.PITCHCHECK_API_BASE,
  origin: browserWindow?.location?.origin,
  hostname: browserWindow?.location?.hostname,
});
export const API_CONFIGURATION_ERROR = browserWindow?.PITCHCHECK_API_CONFIG_ERROR ||
  (!API_BASE ? "Set PITCHCHECK_API_BASE to the backend origin before using the hosted frontend." : null);

const endpoint = (path) => API_BASE ? `${API_BASE}${path}` : null;
export const ENDPOINTS = Object.freeze({
  health: endpoint("/api/v1/health"),
  agent1Run: endpoint("/api/v1/agent1/run"),
  agent2MarketAnalysis: endpoint("/api/v1/agent2/market-analysis"),
  orchestratorRun: endpoint("/api/v1/orchestrator/run"),
});

export const REQUEST_TIMEOUT_MS = 120_000;
export const AGENT2_TIMEOUT_MS = 150_000;
export const ORCHESTRATOR_TIMEOUT_MS = 420_000;

export const MIN_IDEA_LENGTH = 20;
export const MAX_IDEA_LENGTH = 4000;
export const MIN_GEOGRAPHY_LENGTH = 2;
export const MAX_GEOGRAPHY_LENGTH = 120;
export const MAX_TARGET_CUSTOMER_LENGTH = 300;
export const MAX_HINT_LENGTH = 160;

export const AGENT_STATUS_LABELS = Object.freeze({
  not_started: "Waiting",
  running: "Running",
  completed: "Completed",
  partial: "Partially Completed",
  failed: "Failed",
});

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
    label: "Idea Overview",
    detail: "Clarifies the problem, solution, target customer, assumptions, and missing details.",
  },
  {
    id: "query_planning",
    label: "Research Planning",
    detail: "Builds targeted research questions across market, competitors, pain points, pricing, and trends.",
  },
  {
    id: "web_search",
    label: "Web Research",
    detail: "Searches public web sources and captures clickable URL provenance.",
  },
  {
    id: "evidence_packaging",
    label: "Evidence Organization",
    detail: "Deduplicates sources, groups findings by topic, and checks metadata completeness.",
  },
]);

export const AGENT2_PIPELINE_STEPS = Object.freeze([
  {
    id: "market_identification",
    label: "Market Framing",
    detail: "Identifies industry vertical, business model, target geography, and customer segments.",
  },
  {
    id: "market_query_planning",
    label: "Market Query Design",
    detail: "Plans focused queries across market size, CAGR, customer demand, trends, and official statistics.",
  },
  {
    id: "independent_search",
    label: "Independent Web Research",
    detail: "Retrieves and deduplicates public market research sources independently.",
  },
  {
    id: "deterministic_sizing",
    label: "TAM / SAM / SOM Sizing",
    detail: "Extracts numeric facts and computes transparent bottom-up or top-down estimates.",
  },
  {
    id: "evidence_synthesis",
    label: "Opportunity Synthesis",
    detail: "Summarizes customer demand, trends, opportunities, and limitations with cited source IDs.",
  },
]);

export const RELIABILITY_LABELS = Object.freeze({
  official_statistics: "Official Statistics",
  industry_report: "Industry Report",
  secondary_research: "Secondary Research",
  customer_signal: "Customer Signal",
  unverified: "Unverified Web Source",
});

export const METHOD_LABELS = Object.freeze({
  bottom_up: "Calculated Estimate (Bottom-Up)",
  top_down: "Sourced Baseline (Top-Down)",
  unavailable: "Insufficient Evidence",
});
