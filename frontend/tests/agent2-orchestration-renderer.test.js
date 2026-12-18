import test from "node:test";
import assert from "node:assert/strict";

class TestElement {
  constructor(tag) { this.tagName = tag; this.children = []; this.className = ""; this._text = ""; this.style = {}; }
  append(...nodes) { for (const node of nodes) this.children.push(typeof node === "string" ? { textContent: node } : node); }
  replaceChildren(...nodes) { this.children = []; this._text = ""; this.append(...nodes); }
  setAttribute(name, value) { this[name] = String(value); }
  get childElementCount() { return this.children.filter((child) => child instanceof TestElement).length; }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map((child) => child.textContent).join(""); }
}

function findAll(root, predicate) {
  const matches = [];
  const visit = (node) => {
    if (!(node instanceof TestElement)) return;
    if (predicate(node)) matches.push(node);
    node.children.forEach(visit);
  };
  visit(root);
  return matches;
}

function makeEvidence() {
  return {
    source_id: "SRC001", title: "Retail technology market report", url: "https://research.example/market",
    publisher: "Market Research Group", published_date: "2025-03-01",
    claim: "The retail inventory software market was valued at USD 12 billion in 2024.",
    numeric_facts: [{ metric_type: "market_size", value: 12, normalized_value: 12_000_000_000, unit: "billion", currency: "USD", geography: "Global", year: 2024, forecast_period: null, raw_excerpt: "The retail inventory software market was valued at USD 12 billion in 2024." }],
    currency: "USD", unit: "billion", geography: "Global", reporting_period: "2024",
    evidence_type: "published_statistic", reliability: "industry_report",
    reliability_note: "A retrieved industry report excerpt; not independently audited.",
    matched_queries: ["retail inventory software market size"],
    matched_categories: ["global_market_size"], relevance_score: 0.91,
  };
}

function completeReport() {
  return {
    agent: "market_analysis", status: "completed", idea_id: "run-123",
    market_overview: {
      industry: "Retail technology", sub_industry: "Inventory software", business_model: "B2B SaaS",
      target_geography: ["India", "Global"], target_customer_segments: ["Independent retailers"],
    },
    market_size: {
      currency: "USD",
      tam: { value: 100, unit: "billion", currency: "USD", method: "top_down", year: 2025, geography: "Global", assumptions: ["Market definition follows the cited report."], calculation: "Published global market baseline: USD 100 billion.", unavailable_reason: null, source_ids: ["SRC001"] },
      sam: { value: 10, unit: "billion", currency: "USD", method: "bottom_up", year: 2025, geography: "India", assumptions: ["Assumes the stated retailer segment is serviceable."], calculation: "100 million retailers × USD 100 annual spend.", unavailable_reason: null, source_ids: ["SRC001"] },
      som: { value: null, unit: null, currency: "USD", method: "unavailable", year: null, geography: "India", assumptions: [], calculation: null, unavailable_reason: "No sourced customer count supports a defensible obtainable share.", source_ids: ["SRC404"] },
      discrepancies: ["Retrieved reports use different market definitions."],
    },
    market_growth: {
      historical_growth_rate: 4.5, cagr: 8.2, forecast_period: "2025-2030",
      trends: [{ trend: "Cloud adoption", description: "Retailers are adopting cloud-based inventory tools.", source_ids: ["SRC001"] }],
      source_ids: ["SRC001"], discrepancies: ["Forecast sources report differing CAGR ranges."],
    },
    customer_analysis: {
      primary_segments: [{ name: "Independent retailers", description: "Small storefront retailers with limited stock visibility.", geography: "India", estimated_size_note: "No reliable count in retrieved evidence.", source_ids: ["SRC001"] }],
      pain_points: [{ pain_point: "Stockouts and overstock", affected_segment: "Independent retailers", evidence_summary: "Retail operators report difficulty balancing inventory.", source_ids: ["SRC001"] }],
      demand_signals: [{ signal: "Search interest in stock automation", signal_type: "search_demand", evidence_summary: "Retrieved sources describe rising demand for automated stock tracking.", source_ids: ["SRC001"] }],
    },
    industry_opportunities: [{ title: "Small retailer workflow gap", description: "A simpler inventory workflow may address underserved smaller retailers.", category: "underserved_niche", source_ids: ["SRC001"] }],
    geographic_opportunities: [{ geography: "India", rationale: "Sources describe expanding digital retail infrastructure.", maturity_signal: "Developing", source_ids: ["SRC001"] }],
    evidence: [makeEvidence()], limitations: ["Market estimates vary by source definition."], overall_confidence: "medium",
    execution_metadata: {
      queries_planned: 8, queries_executed: 8, successful_queries: 7, failed_queries: 1,
      raw_results_count: 20, deduplicated_results_count: 12, evidence_items_count: 12,
      llm_calls: {}, llm_degraded: false, search_degraded: true,
    },
  };
}

const { renderOrchestrationResults } = await import("../js/render_orchestration.js");

function renderReport(output, { executionStatus = "succeeded", agentOutput = output } = {}) {
  const nodes = new Map([
    ["#orchestration-results", new TestElement("div")],
    ["#orchestration-overall-status", new TestElement("span")],
    ["#orchestration-run-id", new TestElement("code")],
    ["#orchestration-notice", new TestElement("p")],
  ]);
  globalThis.document = {
    querySelector: (selector) => nodes.get(selector) || null,
    createElement: (tag) => new TestElement(tag),
  };
  renderOrchestrationResults({
    run_id: "run-123", overall_status: "succeeded",
    agent1: { status: "succeeded", output: {} },
    agent2: { status: executionStatus, output: agentOutput, errors: [] },
    agent3: { status: "skipped", output: null, errors: [] },
  });
  const root = nodes.get("#orchestration-results");
  const agent2 = findAll(root, (node) => node.className === "orchestration-agent-result")
    .find((section) => section.textContent.includes("Market Opportunity"));
  return { root, agent2, nodes: Object.fromEntries(nodes) };
}

test("renders TAM, SAM and SOM methods, values, years, geography, assumptions and calculations", () => {
  const { agent2 } = renderReport(completeReport());
  const text = agent2.textContent;
  for (const label of ["TAM", "SAM", "SOM", "Top Down", "Bottom Up", "2025", "Global", "India", "Assumptions", "100 million retailers × USD 100 annual spend."]) {
    assert.ok(text.includes(label), `expected market sizing output to include ${label}`);
  }
  assert.match(text, /USD 100 billion/);
  assert.match(text, /USD 10 billion/);
  assert.match(text, /Relative scale · available estimates only/);
});

test("missing estimates remain unavailable and never render as zero", () => {
  const report = completeReport();
  report.market_size.som.value = 0;
  const { agent2 } = renderReport(report);
  const text = agent2.textContent;
  assert.match(text, /SOM.*Unavailable|Unavailable.*SOM/);
  assert.match(text, /No sourced customer count supports a defensible obtainable share/);
  assert.doesNotMatch(text, /SOM[^.]*USD 0(?:\.0+)?\b/);
});

test("resolves estimate and intelligence source IDs to evidence cards", () => {
  const { root, agent2 } = renderReport(completeReport());
  const sourceLinks = findAll(agent2, (node) => node.tagName === "a" && node.className === "source-ref-chip");
  assert.ok(sourceLinks.length > 0);
  assert.ok(sourceLinks.every((link) => link.href === "#orchestration-agent2-source-SRC001"));
  assert.ok(findAll(root, (node) => node.id === "orchestration-agent2-source-SRC001").length === 1);

  const report = completeReport();
  report.market_size.tam.source_ids = ["SRC404"];
  const unresolved = renderReport(report).agent2;
  assert.match(unresolved.textContent, /SRC404 · unresolved/);
});

test("renders growth metrics, trends, source discrepancies and unavailable growth", () => {
  const report = completeReport();
  report.status = "partial";
  report.market_growth.cagr = null;
  report.market_growth.forecast_period = null;
  const { agent2 } = renderReport(report);
  const text = agent2.textContent;
  assert.match(text, /Historical annual growth/);
  assert.match(text, /4.5%/);
  assert.match(text, /Projected CAGR/);
  assert.match(text, /No sourced CAGR was available/);
  assert.match(text, /Cloud adoption/);
  assert.match(text, /Forecast sources report differing CAGR ranges/);
  assert.match(text, /Market analysis statusPartial/);
  assert.match(text, /No sourced CAGR was available/);
});

test("renders customer segments, pain points, demand and both opportunity types", () => {
  const { agent2 } = renderReport(completeReport());
  const text = agent2.textContent;
  for (const label of ["Independent retailers", "Stockouts and overstock", "Search interest in stock automation", "Small retailer workflow gap", "India", "Developing"]) {
    assert.ok(text.includes(label), `expected market intelligence to include ${label}`);
  }
});

test("keeps report execution status separate from market report status and limitations", () => {
  const report = completeReport();
  report.status = "partial";
  report.execution_metadata.search_degraded = true;
  const { agent2 } = renderReport(report, { executionStatus: "succeeded" });
  assert.match(agent2.textContent, /Market Opportunity.*Completed/);
  assert.match(agent2.textContent, /Market analysis statusPartial/);
  assert.match(agent2.textContent, /Limited research coverage: web search/);
  assert.match(agent2.textContent, /Market estimates vary by source definition/);

  const failed = renderReport(null, { executionStatus: "failed", agentOutput: null }).agent2;
  assert.match(failed.textContent, /Market Opportunity.*Unavailable/);
  assert.match(failed.textContent, /This section could not be generated for this run/);

  const missing = renderReport(null, { executionStatus: "succeeded", agentOutput: null }).agent2;
  assert.match(missing.textContent, /Market analysis finished, but no market report was returned/);
});

test("missing optional sections render safely and external evidence links are protected", () => {
  const report = completeReport();
  report.market_size.tam = undefined;
  report.market_growth.trends = undefined;
  report.customer_analysis = { primary_segments: [], pain_points: [], demand_signals: [] };
  report.industry_opportunities = undefined;
  report.geographic_opportunities = undefined;
  report.market_size.sam.source_ids = ["MISSING"];
  const { root, agent2 } = renderReport(report);
  assert.match(agent2.textContent, /MISSING · unresolved/);
  assert.doesNotMatch(agent2.textContent, /undefined|null/);
  const external = findAll(root, (node) => node.tagName === "a" && node.target === "_blank");
  assert.ok(external.length > 0);
  assert.ok(external.every((link) => link.rel === "noopener noreferrer"));
});
