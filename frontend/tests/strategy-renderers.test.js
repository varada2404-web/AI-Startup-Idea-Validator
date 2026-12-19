import test from "node:test";
import assert from "node:assert/strict";
import {
  renderGtmSection,
  renderMvpSection,
  renderSwotRiskSection,
} from "../js/render_strategy.js";

class TestNode {
  constructor(tagName) {
    this.tagName = tagName.toLowerCase();
    this.children = [];
    this.attributes = {};
    this.className = "";
    this.hidden = false;
    this._text = "";
  }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = [...nodes]; this._text = ""; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  addEventListener() {}
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map((node) => node.textContent || "").join(""); }
  get childElementCount() { return this.children.length; }
}

globalThis.document = { createElement: (tag) => new TestNode(tag) };

function flatten(node, result = []) {
  result.push(node);
  for (const child of node.children || []) flatten(child, result);
  return result;
}

function textOf(node) { return flatten(node).map((item) => item._text).join(" "); }

const evidenceOptions = {
  resolveSourceId: (id) => ({ "source-canonical-1": "source-canonical-1", "source-original-1": "source-canonical-1" })[id] || null,
  resolveClaimId: (id) => id === "claim-1" ? id : null,
};

function finding(id, statement, evidence = {}) {
  return {
    finding_id: id,
    title: `${statement} title`,
    statement,
    epistemic_type: "evidence_backed",
    evidence_refs: evidence,
    reasoning_basis: `${statement} reasoning`,
    supporting_assumptions: [`${statement} assumption`],
    validation_method: `${statement} validation`,
    missing_information_needed: `${statement} missing information`,
    uncertainty_note: `${statement} uncertainty`,
    confidence: "medium",
    limitations: [`${statement} limitation`],
  };
}

function risk(id, category) {
  return {
    risk_id: id,
    title: `${category} risk title`,
    category,
    description: `${category} risk description`,
    epistemic_type: "analytical_inference",
    severity: "high",
    likelihood: "medium",
    impact: "high",
    potential_impact: `${category} impact detail`,
    mitigation_recommendations: [{
      action: `${category} mitigation action`,
      epistemic_type: "strategic_recommendation",
      evidence_refs: { canonical_source_ids: ["source-canonical-1"], claim_ids: [], original_source_ids: [] },
      reasoning_basis: "Mitigation reasoning",
      supporting_assumptions: ["Mitigation assumption"],
      validation_method: "Mitigation validation",
      missing_information_needed: "Mitigation information needed",
      uncertainty_note: "Mitigation uncertainty",
      confidence: "low",
    }],
    evidence_refs: { canonical_source_ids: ["source-canonical-1"], claim_ids: ["claim-1"], original_source_ids: ["source-original-1"] },
    reasoning_basis: `${category} risk reasoning`,
    supporting_assumptions: [`${category} risk assumption`],
    validation_method: `${category} risk validation`,
    missing_information_needed: `${category} risk missing info`,
    uncertainty_note: `${category} risk uncertainty`,
    confidence: "low",
    residual_risk: "unknown",
    residual_uncertainty: `${category} residual uncertainty`,
    limitations: [`${category} risk limitation`],
  };
}

function makeSwot(overrides = {}) {
  return {
    availability: "available",
    execution_status: "succeeded",
    analysis_status: "completed",
    agent_confidence: "medium",
    summary: "SWOT summary fixture",
    strengths: [finding("finding-1", "Strength finding", {
      canonical_source_ids: ["source-canonical-1"],
      original_source_ids: ["source-original-1"],
      claim_ids: ["claim-1"],
    })],
    weaknesses: [finding("finding-2", "Weakness finding")],
    opportunities: [finding("finding-3", "Opportunity finding")],
    threats: [finding("finding-4", "Threat finding")],
    technical_risks: [risk("risk-technical", "technical")],
    market_risks: [risk("risk-market", "market")],
    financial_risks: [risk("risk-financial", "financial")],
    operational_risks: [risk("risk-operational", "operational")],
    regulatory_risks: [risk("risk-regulatory", "regulatory")],
    prioritized_risks: [{
      rank: 1, risk_id: "risk-technical", title: "technical risk title", category: "technical",
      severity: "high", likelihood: "medium", impact: "high", priority_tier: "high",
      prioritization_basis: "Evidence and impact require validation",
    }],
    key_strategic_observations: [finding("observation-1", "Strategic observation")],
    evidence_references: ["source-canonical-1"],
    missing_information: ["SWOT missing coverage"],
    limitations: ["SWOT limitation"],
    ...overrides,
  };
}

function feature(id, priority) {
  return {
    feature_id: id,
    name: `${priority} feature`,
    description: `${priority} feature description`,
    user_problem_addressed: `${priority} user need`,
    priority,
    priority_rank: 1,
    rationale: `${priority} rationale`,
    value_proposition_necessity: "high",
    hypothesis_test_importance: "primary",
    implementation_complexity: "medium",
    depends_on_feature_ids: [],
    technical_or_operational_dependencies: [`${priority} technical dependency`],
    epistemic_type: "strategic_recommendation",
    evidence_refs: { canonical_source_ids: ["source-canonical-1"], claim_ids: ["claim-1"], original_source_ids: [] },
    reasoning_basis: `${priority} reasoning`,
    supporting_assumptions: [`${priority} assumption`],
    missing_information_needed: `${priority} missing info`,
    uncertainty_note: `${priority} uncertainty`,
    confidence: "low",
    limitations: [`${priority} limitation`],
  };
}

function makeMvp(overrides = {}) {
  const priorities = ["must_have", "should_have", "could_have", "deferred"];
  return {
    availability: "available", execution_status: "succeeded", analysis_status: "completed",
    agent_confidence: "medium", summary: "MVP summary fixture",
    problem_solution: {
      problem_statement: "Manual customer work is the problem",
      target_user_segment: "Independent clinic operators",
      existing_alternatives: ["Spreadsheets"],
      proposed_solution: "A workflow tool",
      solution_rationale: "Rationale from the actual schema",
      validation_status: "unvalidated",
      epistemic_type: "strategic_recommendation",
      evidence_refs: { canonical_source_ids: ["source-canonical-1"], claim_ids: [], original_source_ids: [] },
      reasoning_basis: "Problem reasoning", supporting_assumptions: ["Problem assumption"],
      unresolved_questions: ["Will users adopt it?"], validation_method: "Interview users",
      missing_information_needed: "Purchase authority", uncertainty_note: "Unvalidated",
      confidence: "low",
    },
    early_adopter_profile: {
      segment_name: "Small clinic operators", user_characteristics: ["Small team"],
      unmet_need: "Reduce manual coordination", why_target_first: "Direct access to users",
      adoption_barriers: ["Migration effort"], epistemic_type: "strategic_recommendation",
      evidence_refs: { canonical_source_ids: [], claim_ids: [], original_source_ids: [] },
      reasoning_basis: "Segment reasoning", supporting_assumptions: ["Segment assumption"],
      validation_method: "Recruit pilot users", missing_information_needed: "Budget owner",
      uncertainty_note: "Segment not tested", confidence: "low",
    },
    mvp_scope: {
      in_scope: ["Scheduling"], out_of_scope: ["Billing automation"],
      scope_rationale: "Keep the first release narrow", mvp_objective: "Test workflow adoption",
      core_user_journey: ["Create a schedule", "Invite a team"],
      minimum_implementation_boundaries: ["Manual import only"], critical_dependencies: ["Calendar API"],
      explicit_non_goals: ["Enterprise integrations"], epistemic_type: "strategic_recommendation",
      evidence_refs: { canonical_source_ids: [], claim_ids: [], original_source_ids: [] },
      reasoning_basis: "Scope reasoning", supporting_assumptions: ["Scope assumption"],
      missing_information_needed: "Implementation effort", uncertainty_note: "Needs validation",
      confidence: "low",
    },
    prioritized_features: priorities.map((priority, index) => feature(`feature-${index + 1}`, priority)),
    deferred_features: [feature("feature-4", "deferred")],
    prioritized_roadmap: [{
      rank: 1, feature_id: "feature-1", name: "must_have feature", priority: "must_have",
      in_initial_mvp: true, depends_on_feature_ids: [], promoted_by_dependency: false,
      prioritization_basis: "Required to test the primary workflow",
    }],
    dependencies: [{
      dependency_id: "dependency-1", category: "third_party_services", title: "Calendar integration",
      statement: "A calendar provider is required", criticality: "high",
      mitigation_or_workaround: "Start with manual scheduling", epistemic_type: "strategic_recommendation",
      evidence_refs: { canonical_source_ids: [], claim_ids: [], original_source_ids: [] },
      reasoning_basis: "Dependency reasoning", supporting_assumptions: ["Provider access"],
      validation_method: "Prototype the integration", missing_information_needed: "API limits",
      uncertainty_note: "Integration risk remains", confidence: "low", limitations: [],
    }],
    experiments: [{
      experiment_id: "experiment-1", experiment_type: "customer_interviews",
      what_is_tested: "Whether clinics need shared scheduling", required_resources: ["Five clinics"],
      success_criteria: "Three clinics request a pilot", failure_criteria: "No repeated workflow pain",
      primary_metric_name: "Pilot requests", name: "Workflow interviews",
      hypothesis_tested: "Clinics will trial shared scheduling", method: "Structured interviews",
      target_audience: "Clinic operators", epistemic_type: "assumption_or_hypothesis",
      evidence_refs: { canonical_source_ids: [], claim_ids: [], original_source_ids: [] },
      reasoning_basis: "Experiment design", supporting_assumptions: ["Access to clinics"],
      missing_information_needed: "Recruiting source", uncertainty_note: "Small sample",
      confidence: "low", limitations: [],
    }],
    success_metrics: [{
      metric_id: "metric-1", category: "customer_validation", name: "Pilot conversion",
      definition: "Share of interviewed clinics that request a pilot", target_threshold: "3 of 5",
      measurement_method: "Record pilot requests", why_it_matters: "Tests demand",
      related_experiment_id: "experiment-1", target_basis: "proposed_experimental_threshold",
      epistemic_type: "strategic_recommendation",
      evidence_refs: { canonical_source_ids: [], claim_ids: [], original_source_ids: [] },
      reasoning_basis: "Metric design", supporting_assumptions: ["Recruiting is representative"],
      missing_information_needed: "Baseline rate", uncertainty_note: "Threshold is proposed",
      confidence: "low", limitations: [],
    }],
    assumptions: [{
      statement: "Clinics will trial a new workflow", epistemic_type: "assumption_or_hypothesis",
      rationale: "Unvalidated user behavior", impact_if_wrong: "Low adoption",
      validation_method: "Run pilot interviews",
      related_evidence_refs: { canonical_source_ids: [], claim_ids: [], original_source_ids: [] },
    }],
    evidence_references: ["source-canonical-1"], missing_information: ["Pilot demand"],
    limitations: ["Small sample"],
    ...overrides,
  };
}

function makeGtm(overrides = {}) {
  return {
    availability: "available", execution_status: "succeeded", analysis_status: "completed",
    agent_confidence: "low", summary: "GTM summary fixture",
    market_entry_strategy: {
      recommended_initial_market: "Independent clinics", launch_geography: "India",
      initial_customer_segment: "Small clinic operators", market_entry_approach: "Pilot-led launch",
      entry_rationale: "Reach operators through local associations", unresolved_assumptions: ["Association access"],
      epistemic_type: "strategic_recommendation",
      evidence_refs: { canonical_source_ids: ["source-canonical-1"], claim_ids: [], original_source_ids: [] },
      reasoning_basis: "Market entry reasoning", supporting_assumptions: ["Pilot capacity"],
      validation_method: "Test association outreach", missing_information_needed: "Channel conversion",
      uncertainty_note: "Channel fit is untested", confidence: "low",
    },
    positioning_messaging: {
      core_value_proposition: "Reduce scheduling overhead", customer_problem_addressed: "Manual coordination",
      positioning_statement: "A simple workflow for small clinics",
      differentiation_hypotheses: [finding("diff-1", "Differentiation hypothesis")],
      observed_competitor_positioning: [finding("obs-1", "Observed competitor claim")],
      messaging_themes: ["Simple setup"], epistemic_type: "strategic_recommendation",
      evidence_refs: { canonical_source_ids: [], claim_ids: [], original_source_ids: [] },
      reasoning_basis: "Positioning reasoning", supporting_assumptions: ["Users value simplicity"],
      validation_method: "Test message variants", missing_information_needed: "Recall results",
      uncertainty_note: "Messaging untested", confidence: "low",
    },
    acquisition_channels: [{
      channel_id: "channel-1", channel: "Clinic associations", rationale: "Concentrated access",
      expected_fit: "Potential access to clinic owners", target_customer_reach: "Regional association members",
      channel_dependencies: ["Association partnership"], related_experiment_ids: ["gtm-exp-1"],
      channel_risks: ["Long partnership cycle"], limitations: ["Reach is unverified"],
      epistemic_type: "strategic_recommendation",
      evidence_refs: { canonical_source_ids: [], claim_ids: [], original_source_ids: [] },
      reasoning_basis: "Channel rationale", supporting_assumptions: ["Partner interest"],
      validation_method: "Request introductions", missing_information_needed: "Response rate",
      uncertainty_note: "Expected fit is a hypothesis", confidence: "low",
    }],
    pricing_hypotheses: [
      {
        pricing_id: "price-benchmark", revenue_model: "Subscription", pricing_model: "Monthly per clinic",
        price_point_hypothesis: "₹1,000/month", rationale: "Observed in retrieved competitor material",
        pricing_evidence_classification: "observed_market_pricing",
        evidence_backed_benchmark: "Competitor lists monthly pricing",
        pricing_structure_alternatives: [], monetization_assumptions: [], related_experiment_ids: [],
        epistemic_type: "evidence_backed",
        evidence_refs: { canonical_source_ids: ["source-canonical-1"], claim_ids: ["claim-1"], original_source_ids: [] },
        reasoning_basis: "Benchmark context", supporting_assumptions: [], validation_method: null,
        missing_information_needed: null, uncertainty_note: null, confidence: "medium", limitations: [],
      },
      {
        pricing_id: "price-hypothesis", revenue_model: "Subscription", pricing_model: "Tiered monthly plan",
        price_point_hypothesis: "Test price with customers", rationale: "Proposed for validation",
        pricing_evidence_classification: "proposed_pricing_hypothesis",
        pricing_structure_alternatives: ["Per user"], monetization_assumptions: ["Willingness to pay"],
        related_experiment_ids: ["gtm-exp-1"], epistemic_type: "assumption_or_hypothesis",
        evidence_refs: { canonical_source_ids: [], claim_ids: [], original_source_ids: [] },
        reasoning_basis: "Pricing hypothesis", supporting_assumptions: ["Trial conversion"],
        validation_method: "Willingness-to-pay interviews", missing_information_needed: "Price sensitivity",
        uncertainty_note: "Not observed pricing", confidence: "low", limitations: [],
      },
    ],
    verified_pricing_benchmarks: ["price-benchmark: observed — benchmark: competitor monthly pricing"],
    unverified_pricing_hypotheses: ["price-hypothesis: proposed subscription tier"],
    launch_phases: [{
      phase_id: "phase-1", phase: "Pilot", stage: "pre_launch", objective: "Validate onboarding",
      actions: ["Recruit clinics"], depends_on_phase_ids: [], dependencies: ["Clinic access"],
      deliverables: ["Pilot cohort"], completion_criteria: ["Five clinics onboarded"],
      excluded_activities: ["National launch"], relevant_metric_ids: ["gtm-metric-1"], limitations: [],
      epistemic_type: "strategic_recommendation",
      evidence_refs: { canonical_source_ids: [], claim_ids: [], original_source_ids: [] },
      reasoning_basis: "Launch reasoning", supporting_assumptions: ["Pilot recruitment"],
      missing_information_needed: "Recruitment duration", uncertainty_note: "Timeline untested", confidence: "low",
    }],
    experiments: [{
      experiment_id: "gtm-exp-1", experiment_type: "customer_discovery_interviews",
      name: "Willingness-to-pay interviews", hypothesis_tested: "Clinics will pay for reduced scheduling work",
      method: "Structured interviews", target_audience: "Clinic operators", success_criteria: "Three indicate purchase intent",
      required_resources: ["Interview guide"], failure_criteria: "No purchase intent",
      primary_metric_name: "Purchase-intent count", threshold_basis: "proposed_experimental_threshold",
      related_gtm_components: ["pricing"], limitations: [], epistemic_type: "assumption_or_hypothesis",
      evidence_refs: { canonical_source_ids: [], claim_ids: [], original_source_ids: [] },
      reasoning_basis: "Test rationale", supporting_assumptions: ["Respondents are buyers"],
      missing_information_needed: "Budget authority", uncertainty_note: "Sample may be biased", confidence: "low",
    }],
    success_metrics: [{
      metric_id: "gtm-metric-1", category: "paid_conversion", name: "Pilot conversion",
      definition: "Invited clinics activating a pilot", target_threshold: "3 clinics",
      measurement_method: "Track accepted pilot invitations", why_it_matters: "Tests channel-to-trial conversion",
      related_experiment_id: "gtm-exp-1", target_basis: "proposed_experimental_threshold", limitations: [],
      epistemic_type: "strategic_recommendation",
      evidence_refs: { canonical_source_ids: [], claim_ids: [], original_source_ids: [] },
      reasoning_basis: "Metric rationale", supporting_assumptions: ["Pilot offer is clear"],
      missing_information_needed: "Historical baseline", uncertainty_note: "Threshold is proposed", confidence: "low",
    }],
    risks_and_dependencies: [{
      item_id: "gtm-risk-1", category: "customer_adoption", title: "Low adoption risk",
      severity_or_criticality: "medium", statement: "Clinic staff may not adopt a new tool",
      mitigation: "Test onboarding with a small pilot", limitations: [], epistemic_type: "analytical_inference",
      evidence_refs: { canonical_source_ids: [], claim_ids: [], original_source_ids: [] },
      reasoning_basis: "Adoption reasoning", supporting_assumptions: ["Training capacity"],
      validation_method: "Observe pilot onboarding", missing_information_needed: "Staff availability",
      uncertainty_note: "Adoption not tested", confidence: "low",
    }],
    assumptions: [{
      statement: "Associations can introduce clinic operators", epistemic_type: "assumption_or_hypothesis",
      rationale: "Partner access not confirmed", impact_if_wrong: "Channel unavailable",
      validation_method: "Request an introduction",
      related_evidence_refs: { canonical_source_ids: [], claim_ids: [], original_source_ids: [] },
    }],
    evidence_references: ["source-canonical-1"], missing_information: ["Channel conversion"],
    limitations: ["No paid acquisition data"],
    raw_output: { retention_considerations: [finding("retention-1", "Retention consideration")] },
    ...overrides,
  };
}

test("renders SWOT findings, all risk categories, object mitigations, observations, and provenance", () => {
  const root = renderSwotRiskSection(makeSwot(), { evidenceOptions });
  const rendered = textOf(root);
  for (const text of ["Strength finding", "Weakness finding", "Opportunity finding", "Threat finding", "technical risk title", "market risk title", "financial risk title", "operational risk title", "regulatory risk title", "technical mitigation action", "Strategic observation", "Residual Uncertainty", "Confidence: Medium", "Strength finding reasoning", "Strength finding assumption", "Strength finding validation", "Strength finding missing information", "Strength finding uncertainty"]) {
    assert.ok(rendered.includes(text), `expected rendered content: ${text}`);
  }
  const findingCard = flatten(root).find((node) => node.tagName === "article" && textOf(node).includes("Strength finding title"));
  assert.ok(findingCard);
  const findingLinks = flatten(findingCard).filter((node) => node.tagName === "a").map((node) => node.href);
  assert.equal(findingLinks.filter((href) => href === "#eval-source-source-canonical-1").length, 1,
    "the finding's canonical/original pair resolves to one source chip");
  assert.deepEqual(findingLinks.filter((href) => href.startsWith("#eval-claim-")), ["#eval-claim-claim-1"]);
  assert.ok(rendered.includes("Unavailable evidence reference: unknown-source") === false);
});

test("keeps partial, insufficient-evidence, and failed SWOT states explicit without inventing findings", () => {
  const partial = renderSwotRiskSection(makeSwot({
    availability: "partial", analysis_status: "partial", limitations: ["Only one source was usable"],
  }), { evidenceOptions });
  assert.match(textOf(partial), /Partial/);
  assert.match(textOf(partial), /Strength finding/);

  const insufficient = renderSwotRiskSection(makeSwot({
    availability: "insufficient_evidence", execution_status: "partial",
    analysis_status: "insufficient_evidence", agent_confidence: "insufficient",
    summary: null, strengths: [], weaknesses: [], opportunities: [], threats: [],
    technical_risks: [], market_risks: [], financial_risks: [], operational_risks: [],
    regulatory_risks: [], prioritized_risks: [], key_strategic_observations: [],
    evidence_references: [], missing_information: ["No usable evidence"],
    limitations: ["Cannot assess the idea from available sources"],
  }));
  assert.match(textOf(insufficient), /Insufficient Evidence/);
  assert.match(textOf(insufficient), /No usable evidence/);
  assert.doesNotMatch(textOf(insufficient), /market is emerging|competition-free/i);

  const failed = renderSwotRiskSection(makeSwot({
    availability: "failed", execution_status: "failed", analysis_status: "unavailable",
    summary: null, strengths: [], weaknesses: [], opportunities: [], threats: [],
    technical_risks: [], market_risks: [], financial_risks: [], operational_risks: [],
    regulatory_risks: [], prioritized_risks: [], key_strategic_observations: [],
    evidence_references: [], limitations: ["Analysis did not complete"],
  }));
  assert.match(textOf(failed), /Failed/);
  assert.match(textOf(failed), /Analysis did not complete/);
});

test("renders actual MVP schema fields and keeps all four priorities distinct", () => {
  const root = renderMvpSection(makeMvp(), { evidenceOptions });
  const rendered = textOf(root);
  for (const value of ["Manual customer work is the problem", "Independent clinic operators", "Spreadsheets", "A workflow tool", "Rationale from the actual schema", "Small clinic operators", "Reduce manual coordination", "Migration effort", "Test workflow adoption", "Scheduling", "Billing automation", "Create a schedule", "Manual import only", "Calendar API", "must_have feature", "should_have feature", "could_have feature", "deferred feature", "Initial MVP", "Required to test the primary workflow", "Calendar integration", "A calendar provider is required", "manual scheduling", "Whether clinics need shared scheduling", "Three clinics request a pilot", "No repeated workflow pain", "Pilot requests", "3 of 5", "Related Validation Experiment", "experiment-1", "MVP Planning Assumptions"]) {
    assert.ok(rendered.includes(value), `expected rendered content: ${value}`);
  }
  const prioritySections = flatten(root).filter((node) => node.className?.includes("mvp-tier-"));
  assert.deepEqual(prioritySections.map((node) => node.className.split(" ").find((name) => name.startsWith("mvp-tier-") && name !== "mvp-tier-card")), [
    "mvp-tier-must_have", "mvp-tier-should_have", "mvp-tier-could_have", "mvp-tier-deferred",
  ]);
  assert.equal(flatten(root).filter((node) => node.className?.includes("mvp-feature-card")).length, 4);
  assert.doesNotMatch(rendered, /Target phase|Phase —/);
});

test("renders GTM typed findings, pricing classifications, experiments, metrics, risks and retention", () => {
  const root = renderGtmSection(makeGtm(), { evidenceOptions });
  const rendered = textOf(root);
  for (const value of ["Independent clinics", "India", "Small clinic operators", "Pilot-led launch", "Reach operators through local associations", "Reduce scheduling overhead", "Differentiation hypothesis", "Observed competitor claim", "Simple setup", "Clinic associations", "Potential access to clinic owners", "Regional association members", "Observed Market Pricing Benchmarks", "Unverified Pricing Hypotheses", "Competitor lists monthly pricing", "Test price with customers", "Pilot", "Recruit clinics", "Five clinics onboarded", "Willingness-to-pay interviews", "Clinics will pay for reduced scheduling work", "No purchase intent", "Purchase-intent count", "Pilot conversion", "Low adoption risk", "Test onboarding with a small pilot", "Retention consideration", "Threshold Basis", "Proposed experimental threshold (not verified market data)", "GTM Planning Assumptions"]) {
    assert.ok(rendered.includes(value), `expected rendered content: ${value}`);
  }
  assert.doesNotMatch(rendered, /undefined|null/);
  assert.match(rendered, /Confidence: Low/);
});

test("handles omitted optional collections and marks unknown evidence references unavailable", () => {
  const root = renderSwotRiskSection({
    availability: "partial", execution_status: "partial", analysis_status: "partial",
    strengths: [finding("f-unknown", "Finding with unknown source", {
      canonical_source_ids: ["unknown-source"], claim_ids: ["unknown-claim"], original_source_ids: [],
    })],
  }, { evidenceOptions });
  assert.match(textOf(root), /Finding with unknown source/);
  assert.match(textOf(root), /Unavailable evidence reference: unknown-source/);
  assert.match(textOf(root), /Unavailable evidence reference: unknown-claim/);
  assert.equal(flatten(root).filter((node) => node.tagName === "a").length, 0);
});

test("resolves multiple provenance IDs, deduplicates repeated targets, and never links unknown IDs", () => {
  const multipleEvidenceOptions = {
    resolveSourceId: (id) => ({
      "source-canonical-1": "source-canonical-1",
      "source-canonical-2": "source-canonical-2",
      "source-original-1": "source-canonical-1",
      "source-original-2": "source-canonical-2",
    })[id] || null,
    resolveClaimId: (id) => ["claim-1", "claim-2"].includes(id) ? id : null,
  };
  const root = renderSwotRiskSection({
    availability: "available", execution_status: "succeeded", analysis_status: "completed",
    strengths: [finding("multi-reference", "Multiple linked references", {
      canonical_source_ids: ["source-canonical-1", "source-canonical-2", "source-canonical-2", "missing-source"],
      original_source_ids: ["source-original-1", "source-original-2", "source-original-2", "missing-original"],
      claim_ids: ["claim-1", "claim-2", "claim-2", "missing-claim"],
    })],
  }, { evidenceOptions: multipleEvidenceOptions });
  const links = flatten(root).filter((node) => node.tagName === "a").map((node) => node.href);
  assert.deepEqual(links.sort(), [
    "#eval-claim-claim-1", "#eval-claim-claim-2",
    "#eval-source-source-canonical-1", "#eval-source-source-canonical-2",
  ]);
  const rendered = textOf(root);
  for (const id of ["missing-source", "missing-original", "missing-claim"]) {
    assert.equal(flatten(root).filter((node) => node._text === `Unavailable evidence reference: ${id}`).length, 1);
    assert.ok(!links.some((href) => href.includes(id)), `${id} must not link to an unrelated report entry`);
  }
});
