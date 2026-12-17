/** Shared frontend endpoints, labels, and backend-aligned form limits. */

const configuredBase = typeof window !== "undefined" ? window.PITCHCHECK_API_BASE : null;
const localHosts = new Set(["localhost", "127.0.0.1", "::1", "[::1]"]);
export function resolveApiBase({ configuredBase: base, hostname = "", origin = "" } = {}) {
  const candidate = typeof base === "string" && base.trim()
    ? base.trim()
    : localHosts.has(hostname) ? origin : "";
  if (!candidate) return null;
  try {
    const parsed = new URL(candidate);
    if (!["http:", "https:"].includes(parsed.protocol) || parsed.username || parsed.password ||
      parsed.pathname !== "/" || parsed.search || parsed.hash) return null;
    return parsed.origin;
  } catch {
    return null;
  }
}

const resolvedBase = typeof window !== "undefined"
  ? resolveApiBase({ configuredBase, hostname: window.location.hostname, origin: window.location.origin })
  : null;
export const API_CONFIGURATION_ERROR = typeof window !== "undefined" && window.PITCHCHECK_API_CONFIG_ERROR
  ? String(window.PITCHCHECK_API_CONFIG_ERROR)
  : typeof window !== "undefined" && !resolvedBase
    ? "Backend URL is not configured or invalid. Set PITCHCHECK_API_BASE in the frontend deployment environment."
    : "";

export const API_BASE = resolvedBase || "";
const endpoint = (path) => API_BASE ? `${API_BASE}${path}` : null;

export const ENDPOINTS = Object.freeze({
  health: endpoint("/api/v1/health"),
  agent1Run: endpoint("/api/v1/agent1/run"),
  agent2MarketAnalysis: endpoint("/api/v1/agent2/market-analysis"),
  orchestratorRun: endpoint("/api/v1/orchestrator/run"),
  evaluations: endpoint("/api/v2/evaluations"),
});

export const REQUEST_TIMEOUT_MS = 120_000;
export const AGENT2_TIMEOUT_MS = 150_000;
export const ORCHESTRATOR_TIMEOUT_MS = 240_000;
export const EVALUATION_TIMEOUT_MS = 330_000;

export const MIN_IDEA_LENGTH = 20;
export const MAX_IDEA_LENGTH = 4000;
export const MIN_GEOGRAPHY_LENGTH = 2;
export const MAX_GEOGRAPHY_LENGTH = 120;
export const MAX_TARGET_CUSTOMER_LENGTH = 300;
export const MAX_HINT_LENGTH = 160;

export const AGENT_STATUS_LABELS = Object.freeze({
  not_started: "Not Started",
  idle: "Waiting",
  waiting: "Waiting",
  running: "Running",
  succeeded: "Succeeded",
  completed: "Succeeded",
  partial: "Partial",
  failed: "Failed",
  skipped: "Skipped",
});

export const CATEGORY_LABELS = Object.freeze({
  market_research: "Market Research",
  competitor_research: "Competitor Research",
  customer_pain_points: "Customer Pain Points",
  pricing_and_business_models: "Pricing & Business Models",
  industry_trends: "Industry Trends",
});

export const PIPELINE_STEPS = Object.freeze([
  { id: "idea_analysis", label: "Idea Overview", detail: "Clarifies the problem, solution, target customer, assumptions, and missing details." },
  { id: "query_planning", label: "Research Planning", detail: "Builds targeted research questions across the idea's key dimensions." },
  { id: "web_search", label: "Web Research", detail: "Searches public web sources and captures clickable URL provenance." },
  { id: "evidence_packaging", label: "Evidence Organization", detail: "Deduplicates sources, groups findings, and checks metadata completeness." },
]);

export const AGENT2_PIPELINE_STEPS = Object.freeze([
  { id: "market_identification", label: "Market Framing", detail: "Identifies industry, business model, geography, and customer segments." },
  { id: "market_query_planning", label: "Market Query Design", detail: "Plans focused queries across market size, demand, growth, and trends." },
  { id: "independent_search", label: "Independent Web Research", detail: "Retrieves and deduplicates public market research sources." },
  { id: "deterministic_sizing", label: "TAM / SAM / SOM Sizing", detail: "Extracts numeric facts and computes transparent estimates." },
  { id: "evidence_synthesis", label: "Opportunity Synthesis", detail: "Summarizes demand, trends, opportunities, and limitations with cited sources." },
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

export const TWO_PHASE_STATUS_LABELS = Object.freeze({
  not_started: "Not Started", idle: "Waiting", waiting: "Waiting", running: "Running",
  succeeded: "Succeeded", completed: "Succeeded", partial: "Partial", failed: "Failed",
  skipped: "Skipped", cancelled: "Cancelled", insufficient_evidence: "Insufficient Evidence",
  available: "Available", unavailable: "Unavailable", malformed: "Malformed",
});

export const EPISTEMIC_LABELS = Object.freeze({
  source_attributed: "Source-Attributed",
  extracted_fact: "Source-Attributed Fact",
  derived_estimate: "Derived Estimate",
  inference: "Analytical Inference",
  analytical_synthesis: "Analytical Synthesis",
  assumption_or_hypothesis: "Unverified Assumption / Hypothesis",
  insufficient_evidence: "Insufficient Evidence",
  observed_market_pricing: "Observed Market Pricing Benchmark",
  derived_pricing_estimate: "Derived Pricing Estimate",
  proposed_pricing_hypothesis: "Unverified Pricing Hypothesis",
  experimentally_validated_pricing: "Experimentally Validated Pricing",
  evidence_backed_benchmark: "Evidence-Backed Benchmark",
  proposed_experimental_threshold: "Proposed Experimental Threshold",
  not_set: "Not Set",
});

export const PHASE1_AGENTS = Object.freeze([
  { key: "agent1", number: "01", title: "Startup Idea Research", defaultDetail: "Clarifies the proposal and organizes research evidence." },
  { key: "agent2", number: "02", title: "Market Analysis", defaultDetail: "Evaluates market size, growth, demand, and opportunity." },
  { key: "agent3", number: "03", title: "Competitor Analysis", defaultDetail: "Profiles competitors, alternatives, and evidence limitations." },
]);

export const PHASE2_AGENTS = Object.freeze([
  { key: "swot_risk", number: "04", title: "SWOT & Risk Analysis", defaultDetail: "Synthesizes SWOT findings and priority risks." },
  { key: "mvp_recommendation", number: "05", title: "MVP Recommendations", defaultDetail: "Defines scope, experiments, dependencies, and metrics." },
  { key: "gtm_strategy", number: "06", title: "Go-to-Market Strategy", defaultDetail: "Structures positioning, channels, pricing, and launch." },
]);
