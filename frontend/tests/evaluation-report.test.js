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
    swot_risk_assessment: { ...section, analysis_status: "insufficient_evidence", summary: null, strengths: [], weaknesses: [], opportunities: [], threats: [], risks: [], prioritized_risks: [], observations: [], evidence_references: [], missing_information: [], limitations: [] },
    mvp_recommendation: { ...section, analysis_status: "insufficient_evidence", summary: null, problem_solution: null, early_adopter: null, scope: null, prioritized_features: [], prioritized_roadmap: [], deferred_features: [], dependencies: [], experiments: [], success_metrics: [], assumptions: [], evidence_references: [], limitations: [] },
    gtm_strategy: { ...section, summary: null, market_entry: null, positioning: null, acquisition_channels: [], pricing_hypotheses: [], verified_pricing_benchmarks: [], unverified_pricing_hypotheses: [], launch_phases: [], experiments: [], success_metrics: [], risks_and_dependencies: [], assumptions: [], evidence_references: [], limitations: [] },
    cross_agent_consistency: { issues: [], comparisons_performed: [], undetermined_comparisons: [], limitations: [] },
    evidence_and_confidence: { canonical_sources: [], original_source_mapping: {}, claims: [], numeric_facts: [], epistemic_distribution: {}, source_attribution: {}, unresolved_conflicts: [], unknown_or_invalid_references: [], rejected_strategic_findings: [], agent_confidence: [], limitations: [] },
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
});
