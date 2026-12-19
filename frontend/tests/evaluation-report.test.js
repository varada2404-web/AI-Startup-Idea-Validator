import test from "node:test";
import assert from "node:assert/strict";
import { renderFinalEvaluationReport } from "../js/render_report.js";

class ReportNode {
  constructor(tagName) {
    this.tagName = tagName.toLowerCase();
    this.children = [];
    this.attributes = {};
    this.listeners = new Map();
    this.className = "";
    this.hidden = false;
    this.style = {};
    this._text = "";
  }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = [...nodes]; this._text = ""; }
  get childElementCount() { return this.children.length; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  addEventListener(type, callback) {
    const list = this.listeners.get(type) || [];
    list.push(callback);
    this.listeners.set(type, list);
  }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map((node) => node.textContent || "").join(""); }
}

function nodesWithId(node, id, output = []) {
  if (node.id === id) output.push(node);
  for (const child of node.children || []) nodesWithId(child, id, output);
  return output;
}

function flatten(node, output = []) {
  output.push(node);
  for (const child of node.children || []) flatten(child, output);
  return output;
}

function makeResponse() {
  const section = { availability: "partial", execution_status: "succeeded" };
  return {
    metadata: {
      evaluation_id: "evaluation-1", run_id: "run-1", idea: "Clinic workflow software",
      target_geography: "India", target_customer: null, generated_at: "2026-01-01T00:00:00Z",
      overall_workflow_status: "partial", phase1_status: "partial", phase2_status: "partial",
      completeness: "partial", composer_status: "partial", composer_version: "1.0.0",
    },
    executive_summary: {
      startup_proposal: "Clinic software", market_opportunity: "Unknown", main_customer_problem: "Manual work",
      competitive_context: "Evidence limited", strategic_direction: "Validate with clinics",
      key_uncertainties: ["Willingness to pay"], supported_findings: ["A supported finding"],
      strategic_interpretations: ["An analytical interpretation"], epistemic_note: "No predictive success score is produced.",
    },
    idea_research: { ...section, interpreted_idea: null, research_findings: [], canonical_source_ids: [], coverage_and_limitations: [], uncovered_categories: [] },
    market_assessment: { ...section, market_definition: null, market_size: { tam: null, sam: null, som: null }, market_growth: null, customer_segments: [], pain_points: [], demand_signals: [], industry_opportunities: [], geographic_opportunities: [], discrepancies: [], limitations: [], source_ids: [] },
    competitive_assessment: { ...section, competitors: [], classification_notes: [], evidence_backed_offerings: [], position_summary: null, market_gaps: [], market_gap_claims: [], unavailable_information: [], limitations: [], unsupported_claim_count: 0, canonical_source_ids: [] },
    swot_risk_assessment: { ...section, analysis_status: "partial", summary: null,
      strengths: [{ finding_id: "finding-1", title: "Attributed finding", statement: "An evidence-backed strategic finding.",
        epistemic_type: "evidence_backed", evidence_refs: { canonical_source_ids: ["canonical-1", "canonical-2"],
          original_source_ids: ["agent2:market-1", "agent1:idea-1"], claim_ids: ["claim-1", "claim-2"] },
        reasoning_basis: "Mapped from report provenance", supporting_assumptions: [], validation_method: null,
        missing_information_needed: null, uncertainty_note: "Coverage remains limited", confidence: "medium", limitations: [] }],
      weaknesses: [], opportunities: [], threats: [], technical_risks: [], market_risks: [], financial_risks: [],
      operational_risks: [], regulatory_risks: [], prioritized_risks: [], key_strategic_observations: [],
      evidence_references: [], missing_information: [], limitations: [] },
    mvp_recommendation: { ...section, analysis_status: "insufficient_evidence", summary: null, problem_solution: null, early_adopter: null, scope: null, prioritized_features: [], prioritized_roadmap: [], deferred_features: [], dependencies: [], experiments: [], success_metrics: [], assumptions: [], evidence_references: [], limitations: [] },
    gtm_strategy: { ...section, summary: null, market_entry: null, positioning: null, acquisition_channels: [], pricing_hypotheses: [], verified_pricing_benchmarks: [], unverified_pricing_hypotheses: [], launch_phases: [], experiments: [], success_metrics: [], risks_and_dependencies: [], assumptions: [], evidence_references: [], limitations: [] },
    cross_agent_consistency: { issues: [], comparisons_performed: [], undetermined_comparisons: [], limitations: [] },
    evidence_and_confidence: {
      canonical_sources: [{
        canonical_source_id: "canonical-1", canonical_url: "https://research.example/reports/market?year=2026#summary",
        url: "https://research.example/reports/market?year=2026#summary", title: "Market report", domain: "research.example",
        publisher: "Research Example", published_date: "2026-03-01", reliability: "secondary_research",
        snippets: [{ agent: "agent2", original_source_id: "market-1", text: "Clinics report scheduling delays.", is_truncated: false }],
        origins: [{ agent: "agent2", original_source_id: "market-1", original_url: "https://research.example/reports/market?year=2026#summary", queries: ["clinic scheduling"], categories: ["demand"] }],
        duplicate_count: 0, contributing_agents: ["agent2"], original_source_ids: ["agent2:market-1"],
      }, {
        canonical_source_id: "canonical-2", canonical_url: "https://stats.example/clinic-counts",
        url: "https://stats.example/clinic-counts", title: "Clinic counts", domain: "stats.example",
        publisher: "Stats Example", published_date: "2026-02-01", reliability: "official_statistics",
        snippets: [{ agent: "agent1", original_source_id: "idea-1", text: "The report identifies clinics in the target region.", is_truncated: false }],
        origins: [{ agent: "agent1", original_source_id: "idea-1", original_url: "https://stats.example/clinic-counts", queries: ["clinic counts India"], categories: ["market context"] }],
        duplicate_count: 0, contributing_agents: ["agent1"], original_source_ids: ["agent1:idea-1"],
      }],
      original_source_id_mappings: { "agent2:market-1": "canonical-1", "agent1:idea-1": "canonical-2" },
      canonical_claims: [{
        claim_id: "claim-1", text: "Clinics report scheduling delays.", category: "customer_pain_point",
        epistemic_type: "source_attributed", originating_agents: ["agent2"], subject: "Clinics",
        metric_type: null, canonical_source_ids: ["canonical-1"], original_source_ids: ["agent2:market-1"],
        supporting_excerpts: [{ canonical_source_id: "canonical-1", agent: "agent2", original_source_id: "market-1",
          original_url: "https://research.example/reports/market?year=2026#summary", source_title: "Market report",
          excerpt: "Clinics report scheduling delays." }], inference_basis: null, assumptions: [], calculation: null,
        geography: "India", reporting_period: "2026", numeric_value: null, normalized_numeric_value: null, unit: null, currency: null,
      }, {
        claim_id: "claim-2", text: "The report identifies clinics in the target region.", category: "customer_segment",
        epistemic_type: "source_attributed", originating_agents: ["agent1"], subject: "Clinics",
        metric_type: null, canonical_source_ids: ["canonical-2"], original_source_ids: ["agent1:idea-1"],
        supporting_excerpts: [{ canonical_source_id: "canonical-2", agent: "agent1", original_source_id: "idea-1",
          original_url: "https://stats.example/clinic-counts", source_title: "Clinic counts",
          excerpt: "The report identifies clinics in the target region." }], inference_basis: null, assumptions: [], calculation: null,
        geography: "India", reporting_period: null, numeric_value: null, normalized_numeric_value: null, unit: null, currency: null,
      }],
      numeric_facts: [{ canonical_source_id: "canonical-1", original_source_id: "agent2:market-1",
        originating_agent: "agent2", claim_id: null,
        fact: { metric_type: "market_size", value: 24, normalized_value: 24, unit: "million",
          currency: "USD", geography: "India", year: 2026, forecast_period: "2026-2030",
          raw_excerpt: "Market size reported as USD 24 million." } },
      { canonical_source_id: "canonical-2", original_source_id: "agent1:idea-1",
        originating_agent: "agent1", claim_id: "claim-2",
        fact: { metric_type: "customer_count", value: 120, normalized_value: 120, unit: "clinics",
          currency: null, geography: "India", year: 2026, forecast_period: null,
          raw_excerpt: "The report identifies 120 clinics." } }],
      epistemic_distribution: { source_attributed: 2 }, agent_source_attribution: { agent2: ["canonical-1"], agent1: ["canonical-2"] },
      unresolved_evidence_conflicts: [], unknown_or_invalid_references: [], rejected_strategic_findings: [],
      per_agent_confidence: [{ agent: "agent2", native_metric_name: "confidence", native_value: "medium",
        scale_description: "Qualitative confidence scale", availability: "available" }],
      qualitative_confidence: { level: "moderate_with_caveats", rationale: "One attributed source supports the finding.", aggregation_note: "Agent confidence remains unaveraged.", key_limitations: ["Single source"] },
      evidence_coverage_limitations: ["Coverage is limited to retrieved public sources."],
    },
    execution_and_limitations: { agent_records: [], timed_out_or_budget_exhausted_nodes: [], skipped_agents: [], insufficient_evidence_agents: [], partial_agents: [], failed_agents: [], malformed_or_missing_outputs: [], provider_and_execution_limitations: [], composer_errors: [], node_timings_ms: {}, node_attempts: {}, node_retries: {} },
  };
}

test("full v2 response renders metadata plus the ten report sections and preserves partial status", () => {
  const meta = new ReportNode("div");
  const preserved = new ReportNode("div");
  const mode = new ReportNode("div");
  const nav = new ReportNode("nav");
  const root = new ReportNode("main");
  globalThis.document = {
    createElement: (tag) => new ReportNode(tag),
    createTextNode: (text) => ({ textContent: String(text), children: [] }),
    querySelector: () => null,
  };

  renderFinalEvaluationReport(makeResponse(), {
    mode: "DEMO", preservedNotice: "Previous run preserved.", metaContainer: meta,
    preservedBanner: preserved, modeCallout: mode, navWrap: nav, root,
  });

  const expected = [
    "executive-overview", "agent-idea-research", "agent-market-analysis", "agent-competitors",
    "agent-swot-risk", "agent-mvp-strategy", "agent-gtm-strategy",
    "cross-agent-consistency", "evidence-confidence", "execution-diagnostics",
  ];
  for (const id of expected) assert.equal(nodesWithId(root, id).length, 1, `${id} section rendered once`);
  assert.equal(root.children.length, 10);
  assert.match(meta.textContent, /Evaluation ID/);
  assert.match(preserved.textContent, /Previous run preserved/);
  assert.equal(preserved.hidden, false);
  assert.match(mode.textContent, /Demo Preview/);
  assert.equal(nav.children.length, 1);
  assert.equal(nav.children[0].children.length, 11);

  renderFinalEvaluationReport(makeResponse(), {
    mode: "DEMO", preservedNotice: "Previous run preserved.", metaContainer: meta,
    preservedBanner: preserved, modeCallout: mode, navWrap: nav, root,
  });
  assert.equal(root.children.length, 10, "rerender replaces report sections rather than appending duplicate sections");
  assert.equal(nodesWithId(root, "eval-source-canonical-1").length, 1);
  assert.equal(nodesWithId(root, "eval-source-canonical-2").length, 1);
  assert.equal(nodesWithId(root, "eval-claim-claim-1").length, 1);
  assert.equal(nodesWithId(root, "eval-claim-claim-2").length, 1);
  const links = [];
  const collectLinks = (node) => {
    if (node.tagName === "a") links.push(node);
    for (const child of node.children || []) collectLinks(child);
  };
  collectLinks(root);
  assert.ok(links.some((link) => link.href === "https://research.example/reports/market?year=2026#summary"));
  assert.ok(links.some((link) => link.href === "https://stats.example/clinic-counts"));
  assert.ok(links.some((link) => link.href === "#eval-source-canonical-1"), "canonical and mapped original IDs navigate to the source card");
  assert.ok(links.some((link) => link.href === "#eval-source-canonical-2"), "second original ID maps to the second source card");
  assert.ok(links.some((link) => link.href === "#eval-claim-claim-1"), "claim IDs navigate to canonical claim cards");
  assert.ok(links.some((link) => link.href === "#eval-claim-claim-2"));
  assert.match(root.textContent, /One attributed source supports the finding/);
  assert.match(root.textContent, /Qualitative Evidence Confidence Summary/);
  assert.match(root.textContent, /agent2:market-1/);
  assert.match(root.textContent, /Queries: clinic scheduling/);
  assert.match(root.textContent, /24/);
  assert.match(root.textContent, /million/);
  assert.match(root.textContent, /The report identifies 120 clinics\./);
  const numericTable = flatten(root).find((node) => node.tagName === "table" && node.textContent.includes("Raw Excerpt"));
  assert.ok(numericTable, "numeric facts table is rendered");
  const numericRows = flatten(numericTable).filter((node) => node.tagName === "tr" && node.children.some((child) => child.tagName === "td"));
  assert.equal(numericRows.length, 2);
  const firstFactCells = numericRows[0].children;
  const secondFactCells = numericRows[1].children;
  assert.ok(flatten(firstFactCells[5]).some((node) => node.href === "#eval-source-canonical-1"));
  assert.match(firstFactCells[6].textContent, /Market size reported as USD 24 million/);
  assert.ok(flatten(secondFactCells[5]).some((node) => node.href === "#eval-source-canonical-2"));
  assert.ok(flatten(secondFactCells[5]).some((node) => node.href === "#eval-claim-claim-2"));
  assert.match(secondFactCells[6].textContent, /The report identifies 120 clinics/);
});

test("missing evidence objects render unavailable source and claim references without dangling links", () => {
  globalThis.document = {
    createElement: (tag) => new ReportNode(tag),
    createTextNode: (text) => ({ textContent: String(text), children: [] }),
    querySelector: () => null,
  };
  const response = makeResponse();
  response.evidence_and_confidence.canonical_sources = [];
  response.evidence_and_confidence.canonical_claims = [];
  response.evidence_and_confidence.original_source_id_mappings = {};
  const root = new ReportNode("main");

  renderFinalEvaluationReport(response, { root, navWrap: new ReportNode("nav") });

  const unavailable = [];
  const links = [];
  const collect = (node) => {
    if (node.tagName === "a") links.push(node.href);
    if (node.className === "source-ref-unavailable") unavailable.push(node.textContent);
    for (const child of node.children || []) collect(child);
  };
  collect(root);
  assert.ok(unavailable.includes("Unavailable evidence reference: canonical-1"));
  assert.ok(unavailable.includes("Unavailable evidence reference: agent2:market-1"));
  assert.ok(unavailable.includes("Unavailable evidence reference: claim-1"));
  assert.ok(unavailable.includes("Unavailable evidence reference: canonical-2"));
  assert.ok(unavailable.includes("Unavailable evidence reference: claim-2"));
  assert.equal(links.some((href) => href.startsWith("#eval-source-") || href.startsWith("#eval-claim-")), false);
});
