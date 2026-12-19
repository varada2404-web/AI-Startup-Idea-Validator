/**
 * Renders Phase 2 strategic synthesis sections of FinalEvaluationResponse:
 *   - 04 SWOT & Risk Analysis (SWOTRiskAssessmentSection)
 *   - 05 MVP Recommendations (MVPRecommendationSection)
 *   - 06 Go-to-Market Strategy (GTMStrategySection)
 *
 * Preserves epistemic labels, avoids fabricated numeric risk/viability scores,
 * preserves `could_have` separately from `deferred`, and cleanly separates
 * observed pricing benchmarks from unverified pricing hypotheses.
 */

import {
  appendEvidenceRefs,
  appendField,
  appendLabeledList,
  appendList,
  createBadge,
  createEpistemicBadge,
  el,
  formatLabel,
  statusBadgeVariant,
  statusDisplayLabel,
} from "./dom.js";

function createStrategyShell(id, kicker, title, status, availability, analysisStatus, subtitle, confidence) {
  const card = el("section", "report-section-card");
  card.id = id;

  const header = el("div", "report-section-header");
  const titleWrap = el("div", "report-section-title-wrap");
  titleWrap.append(el("span", "tp-phase-kicker", kicker));
  titleWrap.append(el("h3", "report-section-title", title));
  if (subtitle) titleWrap.append(el("p", "tp-section-lead", subtitle));

  const badges = el("div", "tp-badge-row");
  if (status) badges.append(createBadge(`Execution: ${statusDisplayLabel(status)}`, statusBadgeVariant(status)));
  if (availability) badges.append(createBadge(`Output: ${statusDisplayLabel(availability)}`, statusBadgeVariant(availability)));
  if (analysisStatus && analysisStatus !== availability) {
    badges.append(createBadge(`Analysis: ${statusDisplayLabel(analysisStatus)}`, statusBadgeVariant(analysisStatus)));
  }
  if (confidence) badges.append(createBadge(`Confidence: ${formatLabel(confidence)}`, "model"));

  header.append(titleWrap, badges);
  card.append(header);
  return card;
}

function appendCoverageAlert(card, label, availability, limitations = [], missingInfo = [], analysisStatus = null) {
  const insufficient = availability === "insufficient_evidence" || analysisStatus === "insufficient_evidence";
  if (availability === "available" && !insufficient) return;
  const variant =
    availability === "failed" || availability === "unavailable" || availability === "malformed"
      ? "tp-callout-danger"
      : "tp-callout-warn";
  const box = el("div", `tp-callout ${variant}`);
  const status = insufficient ? "insufficient_evidence" : availability;
  box.append(el("strong", "", `${label}: ${statusDisplayLabel(status || "unavailable")}`));
  if (insufficient) {
    box.append(el("p", "", "The available research does not support a reliable conclusion for this section."));
  }
  if (Array.isArray(limitations) && limitations.length > 0) appendList(box, limitations);
  if (Array.isArray(missingInfo) && missingInfo.length > 0) {
    appendLabeledList(box, "Missing Information", missingInfo);
  }
  card.append(box);
}

function groundingOptions(onJumpToEvidence, evidenceOptions = {}) {
  return { ...evidenceOptions, onJump: onJumpToEvidence };
}

function appendGroundingDetails(container, value, options) {
  if (!value || typeof value !== "object") return;
  if (value.confidence) {
    container.append(createBadge(`Confidence: ${formatLabel(value.confidence)}`, value.confidence === "insufficient" ? "warn" : "model"));
  }
  appendField(container, "Reasoning Basis", value.reasoning_basis);
  appendLabeledList(container, "Supporting Assumptions", value.supporting_assumptions);
  appendField(container, "Validation Method", value.validation_method);
  appendField(container, "Missing Information", value.missing_information_needed);
  appendField(container, "Uncertainty", value.uncertainty_note);
  appendLabeledList(container, "Limitations", value.limitations);
  appendEvidenceRefs(container, value.evidence_refs, options);
}

function renderFindingCard(finding, options = {}) {
  if (!finding || typeof finding !== "object") return null;
  const item = el("article", "swot-finding-item");
  const top = el("div", "tp-badge-row");
  if (finding.finding_id) top.append(createBadge(finding.finding_id, "neutral"));
  top.append(createEpistemicBadge(finding.epistemic_type || "insufficient_evidence"));
  item.append(top);
  const title = finding.title || finding.statement;
  if (title) item.append(el("h5", "", title));
  if (finding.statement && finding.statement !== title) item.append(el("p", "swot-finding-text", finding.statement));
  appendGroundingDetails(item, finding, options);
  return item;
}

function appendFindingCards(container, label, findings, options = {}) {
  if (!Array.isArray(findings) || findings.length === 0) return;
  const sub = el("div", "tp-subsection");
  sub.append(el("h4", "tp-subsection-title", label));
  const grid = el("div", "tp-grid-two");
  for (const finding of findings) {
    const card = renderFindingCard(finding, options);
    if (card) grid.append(card);
  }
  if (grid.childElementCount > 0) {
    sub.append(grid);
    container.append(sub);
  }
}

function renderAssumptionCard(assumption, options = {}) {
  if (!assumption || typeof assumption !== "object") return null;
  const item = el("article", "swot-finding-item");
  item.append(createEpistemicBadge(assumption.epistemic_type || "assumption_or_hypothesis"));
  appendField(item, "Assumption", assumption.statement);
  appendField(item, "Rationale", assumption.rationale);
  appendField(item, "Impact if Wrong", assumption.impact_if_wrong);
  appendField(item, "Validation Method", assumption.validation_method);
  appendEvidenceRefs(item, assumption.related_evidence_refs, options);
  return item;
}

function appendAssumptions(container, label, assumptions, options = {}) {
  if (!Array.isArray(assumptions) || assumptions.length === 0) return;
  const sub = el("div", "tp-subsection");
  sub.append(el("h4", "tp-subsection-title", label));
  const grid = el("div", "tp-grid-two");
  for (const assumption of assumptions) {
    const card = renderAssumptionCard(assumption, options);
    if (card) grid.append(card);
  }
  if (grid.childElementCount > 0) {
    sub.append(grid);
    container.append(sub);
  }
}

// ===========================================================================
// 04 — SWOT & RISK ANALYSIS
// ===========================================================================
function renderSwotQuadrant(title, modifierClass, items, options = {}) {
  const quad = el("section", `swot-quadrant swot-quadrant-${modifierClass}`);
  quad.append(el("h4", "", `${title} (${Array.isArray(items) ? items.length : 0})`));

  if (!Array.isArray(items) || items.length === 0) {
    quad.append(el("p", "empty-note", `No grounded ${title.toLowerCase()} findings generated.`));
    return quad;
  }

  for (const finding of items) {
    if (!finding || typeof finding !== "object") continue;
    const item = renderFindingCard(finding, options);
    if (item) quad.append(item);
  }
  return quad;
}

const RISK_CATEGORY_DEFS = Object.freeze([
  ["technical_risks", "Technical Risks"],
  ["market_risks", "Market Risks"],
  ["financial_risks", "Financial Risks"],
  ["operational_risks", "Operational Risks"],
  ["regulatory_risks", "Regulatory & Compliance Risks"],
]);

function riskLevelVariant(level) {
  if (level === "critical" || level === "high") return "missing";
  if (level === "medium") return "warn";
  if (level === "low") return "ok";
  return "neutral";
}

function thresholdBasisLabel(basis) {
  if (basis === "evidence_backed_benchmark") return "Evidence-backed benchmark";
  if (basis === "proposed_experimental_threshold") return "Proposed experimental threshold (not verified market data)";
  if (basis === "not_set") return "Not set";
  return basis ? formatLabel(basis) : "Not specified";
}

export function renderSwotRiskSection(swot, { onJumpToEvidence = null, evidenceOptions = {} } = {}) {
  const s = swot || {};
  const refs = groundingOptions(onJumpToEvidence, evidenceOptions);
  const card = createStrategyShell(
    "agent-swot-risk",
    "AGENT 04 · PHASE 2 STRATEGY",
    "SWOT & Risk Assessment",
    s.execution_status,
    s.availability,
    s.analysis_status,
    "Synthesizes four-quadrant SWOT analysis, five categorized risk domains, and qualitative risk prioritization without fabricated numeric risk scores.",
    s.agent_confidence,
  );

  appendCoverageAlert(card, "SWOT & Risk coverage", s.availability, s.limitations, s.missing_information, s.analysis_status);

  if (s.summary) {
    const sumBox = el("div", "tp-callout tp-callout-info");
    sumBox.append(el("p", "", s.summary));
    card.append(sumBox);
  }

  // Four-Quadrant SWOT Grid
  const swotSub = el("div", "tp-subsection");
  swotSub.append(el("h4", "tp-subsection-title", "SWOT Analysis Matrix"));
  const quads = el("div", "swot-quadrants");
  quads.append(
    renderSwotQuadrant("Strengths", "strengths", s.strengths, refs),
    renderSwotQuadrant("Weaknesses", "weaknesses", s.weaknesses, refs),
    renderSwotQuadrant("Opportunities", "opportunities", s.opportunities, refs),
    renderSwotQuadrant("Threats", "threats", s.threats, refs),
  );
  swotSub.append(quads);
  card.append(swotSub);

  // Five Risk Categories
  const riskSub = el("div", "tp-subsection");
  riskSub.append(el("h4", "tp-subsection-title", "Categorized Risk Registers"));
  const riskGrid = el("div", "tp-grid-two");
  for (const [fieldKey, categoryTitle] of RISK_CATEGORY_DEFS) {
    const items = Array.isArray(s[fieldKey]) ? s[fieldKey] : [];
    const catBox = el("div", "tp-subcard");
    catBox.append(el("h4", "", `${categoryTitle} (${items.length})`));
    if (items.length === 0) {
      catBox.append(el("p", "empty-note", "No risks recorded in this category."));
    } else {
      for (const r of items) {
        const item = el("article", "swot-finding-item");
        const top = el("div", "tp-badge-row");
        if (r.risk_id) top.append(createBadge(r.risk_id, "neutral"));
        if (r.severity) top.append(createBadge(`Severity: ${formatLabel(r.severity)}`, riskLevelVariant(r.severity)));
        if (r.likelihood) top.append(createBadge(`Likelihood: ${formatLabel(r.likelihood)}`, riskLevelVariant(r.likelihood)));
        if (r.impact) top.append(createBadge(`Impact: ${formatLabel(r.impact)}`, riskLevelVariant(r.impact)));
        top.append(createEpistemicBadge(r.epistemic_type || "insufficient_evidence"));
        item.append(top);
        item.append(el("p", "swot-finding-text", r.title || r.risk_id || "Risk"));
        if (r.description) item.append(el("p", "swot-finding-detail", r.description));
        appendField(item, "Potential Impact", r.potential_impact);
        appendField(item, "Residual Risk", r.residual_risk);
        appendField(item, "Residual Uncertainty", r.residual_uncertainty);
        if (Array.isArray(r.mitigation_recommendations) && r.mitigation_recommendations.length > 0) {
          const mitigationSub = el("div", "agent3-labeled-list");
          mitigationSub.append(el("p", "orchestration-field-label", "Mitigation Recommendations"));
          const mitigations = el("ul", "editorial-list");
          for (const mitigation of r.mitigation_recommendations) {
            if (!mitigation || typeof mitigation !== "object" || !mitigation.action) continue;
            const li = el("li");
            li.append(el("p", "", mitigation.action));
            appendGroundingDetails(li, mitigation, refs);
            mitigations.append(li);
          }
          if (mitigations.childElementCount > 0) {
            mitigationSub.append(mitigations);
            item.append(mitigationSub);
          }
        }
        appendGroundingDetails(item, r, refs);
        catBox.append(item);
      }
    }
    riskGrid.append(catBox);
  }
  riskSub.append(riskGrid);
  card.append(riskSub);

  // Prioritized Risks Table
  if (Array.isArray(s.prioritized_risks) && s.prioritized_risks.length > 0) {
    const prioSub = el("div", "tp-subsection");
    prioSub.append(el("h4", "tp-subsection-title", "Prioritized Risk Ranking"));
    const methodology = s.raw_output?.execution_metadata?.prioritization_methodology;
    if (methodology) {
      prioSub.append(el("p", "tp-section-lead", `Methodology: ${methodology}`));
    }
    const wrap = el("div", "tp-table-wrap");
    const table = el("table", "tp-table");
    const thead = el("thead");
    const headRow = el("tr");
    for (const h of ["Rank", "Risk", "Category", "Severity", "Likelihood", "Impact", "Priority Tier", "Basis"]) {
      headRow.append(el("th", "", h));
    }
    thead.append(headRow);
    table.append(thead);

    const tbody = el("tbody");
    for (const p of s.prioritized_risks) {
      const tr = el("tr");
      tr.append(
        el("td", "", p.rank ?? "—"),
        el("td", "", p.title ? `${p.risk_id ? `[${p.risk_id}] ` : ""}${p.title}` : p.risk_id || "—"),
        el("td", "", formatLabel(p.category || "—")),
        el("td", "", formatLabel(p.severity || "—")),
        el("td", "", formatLabel(p.likelihood || "—")),
        el("td", "", formatLabel(p.impact || "—")),
        el("td", "", formatLabel(p.priority_tier || "—")),
        el("td", "", p.prioritization_basis || "—"),
      );
      tbody.append(tr);
    }
    table.append(tbody);
    wrap.append(table);
    prioSub.append(wrap);
    card.append(prioSub);
  }

  if (Array.isArray(s.key_strategic_observations) && s.key_strategic_observations.length > 0) {
    appendFindingCards(card, "Key Strategic Observations", s.key_strategic_observations, refs);
  }

  if (Array.isArray(s.evidence_references) && s.evidence_references.length > 0) {
    const refsSub = el("div", "tp-subsection");
    refsSub.append(el("p", "orchestration-field-label", "Evidence References Cited by SWOT & Risk"));
    appendEvidenceRefs(refsSub, s.evidence_references, refs);
    card.append(refsSub);
  }

  return card;
}

// ===========================================================================
// 05 — MVP RECOMMENDATIONS
// ===========================================================================
const MVP_TIER_DEFS = Object.freeze([
  ["must_have", "Must Have (Launch Core)", "ok"],
  ["should_have", "Should Have (High Priority)", "user"],
  ["could_have", "Could Have (Optional / Post-Core)", "accent"],
  ["deferred", "Deferred (Explicitly Out of V1 Scope)", "neutral"],
]);

function renderFeatureCard(feature, options = {}) {
  const item = el("article", "swot-finding-item mvp-feature-card");
  const top = el("div", "tp-badge-row");
  if (feature.feature_id) top.append(createBadge(feature.feature_id, "neutral"));
  top.append(createBadge(formatLabel(feature.priority || "unknown"), "model"));
  top.append(createEpistemicBadge(feature.epistemic_type || "insufficient_evidence"));
  item.append(top);
  item.append(el("p", "swot-finding-text", feature.name || "Feature"));
  if (feature.description) item.append(el("p", "swot-finding-detail", feature.description));
  appendField(item, "User Problem Addressed", feature.user_problem_addressed);
  appendField(item, "Rationale", feature.rationale);
  const depIds = [
    ...(Array.isArray(feature.depends_on_feature_ids) ? feature.depends_on_feature_ids : []),
    ...(Array.isArray(feature.technical_or_operational_dependencies) ? feature.technical_or_operational_dependencies : []),
  ];
  if (depIds.length > 0) appendField(item, "Dependencies", [...new Set(depIds)].join(", "));
  appendField(item, "Value Proposition Necessity", formatLabel(feature.value_proposition_necessity));
  appendField(item, "Hypothesis Test Importance", formatLabel(feature.hypothesis_test_importance));
  appendField(item, "Implementation Complexity", formatLabel(feature.implementation_complexity));
  appendGroundingDetails(item, feature, options);
  return item;
}

export function renderMvpSection(mvp, { onJumpToEvidence = null, evidenceOptions = {} } = {}) {
  const m = mvp || {};
  const refs = groundingOptions(onJumpToEvidence, evidenceOptions);
  const card = createStrategyShell(
    "agent-mvp-strategy",
    "AGENT 05 · PHASE 2 STRATEGY",
    "MVP Recommendations & Roadmap",
    m.execution_status,
    m.availability,
    m.analysis_status,
    "Defines the minimum viable problem/solution scope, early adopter profile, four-tier feature prioritization (keeping Could Have distinct from Deferred), dependencies, and validation experiments.",
    m.agent_confidence,
  );

  appendCoverageAlert(card, "MVP recommendation coverage", m.availability, m.limitations, m.missing_information, m.analysis_status);

  if (m.summary) {
    const sumBox = el("div", "tp-callout tp-callout-info");
    sumBox.append(el("p", "", m.summary));
    card.append(sumBox);
  }

  // Problem/Solution + Early Adopters
  if (m.problem_solution || m.early_adopter_profile) {
    const topSub = el("div", "tp-subsection");
    const grid = el("div", "tp-grid-two");
    if (m.problem_solution) {
      const ps = m.problem_solution;
      const psCard = el("div", "tp-subcard");
      const psHead = el("div", "tp-badge-row");
      psHead.append(el("h4", "", "Problem & Solution Framing"));
      psHead.append(createEpistemicBadge(ps.epistemic_type || "analytical_synthesis"));
      psCard.append(psHead);
      appendField(psCard, "Problem Statement", ps.problem_statement);
      appendField(psCard, "Target User Segment", ps.target_user_segment);
      appendLabeledList(psCard, "Existing Alternatives", ps.existing_alternatives);
      appendField(psCard, "Proposed MVP Solution", ps.proposed_solution);
      appendField(psCard, "Solution Rationale", ps.solution_rationale);
      appendField(psCard, "Validation Status", formatLabel(ps.validation_status));
      appendLabeledList(psCard, "Unresolved Questions", ps.unresolved_questions);
      appendGroundingDetails(psCard, ps, refs);
      grid.append(psCard);
    }
    if (m.early_adopter_profile) {
      const ea = m.early_adopter_profile;
      const eaCard = el("div", "tp-subcard");
      const eaHead = el("div", "tp-badge-row");
      eaHead.append(el("h4", "", "Early Adopter Profile"));
      eaHead.append(createEpistemicBadge(ea.epistemic_type || "analytical_synthesis"));
      eaCard.append(eaHead);
      appendField(eaCard, "Segment", ea.segment_name);
      appendLabeledList(eaCard, "User Characteristics", ea.user_characteristics);
      appendField(eaCard, "Unmet Need", ea.unmet_need);
      appendField(eaCard, "Why Target First", ea.why_target_first);
      appendLabeledList(eaCard, "Adoption Barriers", ea.adoption_barriers);
      appendGroundingDetails(eaCard, ea, refs);
      grid.append(eaCard);
    }
    topSub.append(grid);
    card.append(topSub);
  }

  // MVP Scope Plan
  if (m.mvp_scope) {
    const scope = m.mvp_scope;
    const scopeSub = el("div", "tp-subsection");
    const head = el("div", "tp-badge-row");
    head.append(el("h4", "tp-subsection-title", "MVP Scope Boundary"));
    head.append(createEpistemicBadge(scope.epistemic_type || "analytical_synthesis"));
    scopeSub.append(head);
    const scopeBox = el("div", "tp-subcard");
    appendField(scopeBox, "MVP Objective", scope.mvp_objective);
    appendField(scopeBox, "Scope Rationale", scope.scope_rationale);
    appendLabeledList(scopeBox, "Core User Journey", scope.core_user_journey);
    const split = el("div", "tp-grid-two");
    const inBox = el("div", "swot-finding-item");
    inBox.append(el("p", "orchestration-field-label", "In Scope"));
    appendList(inBox, scope.in_scope);
    const outBox = el("div", "swot-finding-item");
    outBox.append(el("p", "orchestration-field-label", "Out of Scope"));
    appendList(outBox, scope.out_of_scope);
    split.append(inBox, outBox);
    scopeBox.append(split);
    appendLabeledList(scopeBox, "Minimum Implementation Boundaries", scope.minimum_implementation_boundaries);
    appendLabeledList(scopeBox, "Critical Dependencies", scope.critical_dependencies);
    appendLabeledList(scopeBox, "Explicit Non Goals", scope.explicit_non_goals);
    appendGroundingDetails(scopeBox, scope, refs);
    scopeSub.append(scopeBox);
    card.append(scopeSub);
  }

  // Four-Tier Feature Prioritization (Preserving `could_have` separately from `deferred`)
  const features = Array.isArray(m.prioritized_features) ? m.prioritized_features : [];
  const deferredFallback = Array.isArray(m.deferred_features) ? m.deferred_features : [];
  const featSub = el("div", "tp-subsection");
  featSub.append(el("h4", "tp-subsection-title", "Feature Prioritization (4 MoSCoW Tiers)"));
  const tierGrid = el("div", "mvp-tiers-grid");

  for (const [tierKey, tierLabel, tierVariant] of MVP_TIER_DEFS) {
    let tierItems = features.filter((item) => item?.priority === tierKey);
    if (tierKey === "deferred") {
      const seenFeatureIds = new Set(tierItems.map((item) => item?.feature_id).filter(Boolean));
      tierItems = [...tierItems, ...deferredFallback.filter((item) => {
        if (!item || item.priority !== "deferred") return false;
        if (!item.feature_id) return true;
        if (seenFeatureIds.has(item.feature_id)) return false;
        seenFeatureIds.add(item.feature_id);
        return true;
      })];
    }
    const tierCard = el("section", `mvp-tier-card mvp-tier-${tierKey}`);
    const tHead = el("div", "tp-badge-row");
    tHead.append(el("h4", "", tierLabel));
    tHead.append(createBadge(`${tierItems.length}`, tierVariant));
    tierCard.append(tHead);
    if (tierItems.length === 0) {
      tierCard.append(el("p", "empty-note", "No features assigned to this tier."));
    } else {
      for (const feat of tierItems) {
        tierCard.append(renderFeatureCard(feat, refs));
      }
    }
    tierGrid.append(tierCard);
  }
  featSub.append(tierGrid);
  card.append(featSub);

  // Prioritized Roadmap
  if (Array.isArray(m.prioritized_roadmap) && m.prioritized_roadmap.length > 0) {
    const rmSub = el("div", "tp-subsection");
    rmSub.append(el("h4", "tp-subsection-title", "Sequenced Feature Roadmap"));
    const wrap = el("div", "tp-table-wrap");
    const table = el("table", "tp-table");
    const thead = el("thead");
    const hr = el("tr");
    for (const h of ["Rank", "Feature", "Priority", "In Initial MVP", "Dependencies", "Prioritization Basis", "Dependency Promotion"]) {
      hr.append(el("th", "", h));
    }
    thead.append(hr);
    table.append(thead);
    const tbody = el("tbody");
    for (const entry of m.prioritized_roadmap) {
      const tr = el("tr");
      tr.append(
        el("td", "", entry.rank ?? "—"),
        el("td", "", `${entry.feature_id ? `[${entry.feature_id}] ` : ""}${entry.name || entry.feature_name || "—"}`),
        el("td", "", formatLabel(entry.priority || "—")),
        el("td", "", entry.in_initial_mvp === true ? "Yes" : entry.in_initial_mvp === false ? "No" : "Unspecified"),
        el("td", "", Array.isArray(entry.depends_on_feature_ids) && entry.depends_on_feature_ids.length ? entry.depends_on_feature_ids.join(", ") : "None"),
        el("td", "", entry.prioritization_basis || "—"),
        el("td", "", entry.promoted_by_dependency ? "Yes" : "No"),
      );
      tbody.append(tr);
    }
    table.append(tbody);
    wrap.append(table);
    rmSub.append(wrap);
    card.append(rmSub);
  }

  // Dependencies, Experiments, Success Metrics
  if (Array.isArray(m.dependencies) && m.dependencies.length > 0) {
    const depSub = el("div", "tp-subsection");
    depSub.append(el("h4", "tp-subsection-title", "Key Build Dependencies"));
    const grid = el("div", "tp-grid-two");
    for (const dep of m.dependencies) {
      const dCard = el("div", "tp-subcard");
      const top = el("div", "tp-badge-row");
      if (dep.dependency_id) top.append(createBadge(dep.dependency_id, "neutral"));
      if (dep.category) top.append(createBadge(formatLabel(dep.category), "warn"));
      if (dep.criticality) top.append(createBadge(`Criticality: ${formatLabel(dep.criticality)}`, riskLevelVariant(dep.criticality)));
      top.append(createEpistemicBadge(dep.epistemic_type || "insufficient_evidence"));
      dCard.append(top);
      dCard.append(el("h4", "", dep.title || "Dependency"));
      appendField(dCard, "Description", dep.statement);
      appendField(dCard, "Mitigation / Workaround", dep.mitigation_or_workaround);
      appendGroundingDetails(dCard, dep, refs);
      grid.append(dCard);
    }
    depSub.append(grid);
    card.append(depSub);
  }

  if (Array.isArray(m.experiments) && m.experiments.length > 0) {
    const expSub = el("div", "tp-subsection");
    expSub.append(el("h4", "tp-subsection-title", "MVP Validation Experiments"));
    const grid = el("div", "tp-grid-two");
    for (const exp of m.experiments) {
      const eCard = el("div", "tp-subcard");
      const top = el("div", "tp-badge-row");
      if (exp.experiment_id) top.append(createBadge(exp.experiment_id, "neutral"));
      if (exp.experiment_type) top.append(createBadge(formatLabel(exp.experiment_type), "user"));
      top.append(createEpistemicBadge(exp.epistemic_type || "assumption_or_hypothesis"));
      eCard.append(top);
      eCard.append(el("h4", "", exp.name || "Experiment"));
      appendField(eCard, "What Is Tested", exp.what_is_tested);
      appendField(eCard, "Hypothesis", exp.hypothesis_tested);
      appendField(eCard, "Method", exp.method);
      appendField(eCard, "Target Audience", exp.target_audience);
      appendLabeledList(eCard, "Required Resources", exp.required_resources);
      appendField(eCard, "Success Criteria", exp.success_criteria);
      appendField(eCard, "Failure Criteria", exp.failure_criteria);
      appendField(eCard, "Primary Metric", exp.primary_metric_name);
      appendGroundingDetails(eCard, exp, refs);
      grid.append(eCard);
    }
    expSub.append(grid);
    card.append(expSub);
  }

  if (Array.isArray(m.success_metrics) && m.success_metrics.length > 0) {
    const metSub = el("div", "tp-subsection");
    metSub.append(el("h4", "tp-subsection-title", "MVP Success Metrics"));
    const grid = el("div", "tp-grid-two");
    for (const met of m.success_metrics) {
      const mCard = el("div", "tp-subcard");
      const top = el("div", "tp-badge-row");
      if (met.metric_id) top.append(createBadge(met.metric_id, "neutral"));
      if (met.target_basis) top.append(createEpistemicBadge(met.target_basis));
      mCard.append(top);
      mCard.append(el("h4", "", met.name || "Metric"));
      if (met.category) top.append(createBadge(formatLabel(met.category), "neutral"));
      appendField(mCard, "Definition", met.definition);
      appendField(mCard, "Target Threshold", met.target_threshold || "Not set (baseline required)");
      appendField(mCard, "Measurement", met.measurement_method);
      appendField(mCard, "Related Validation Experiment", met.related_experiment_id);
      appendField(mCard, "Why It Matters", met.why_it_matters);
      appendGroundingDetails(mCard, met, refs);
      grid.append(mCard);
    }
    metSub.append(grid);
    card.append(metSub);
  }

  appendAssumptions(card, "MVP Planning Assumptions", m.assumptions, refs);
  if (Array.isArray(m.evidence_references) && m.evidence_references.length > 0) {
    const refsSub = el("div", "tp-subsection");
    refsSub.append(el("p", "orchestration-field-label", "Evidence References Cited by MVP Recommendations"));
    appendEvidenceRefs(refsSub, m.evidence_references, refs);
    card.append(refsSub);
  }
  return card;
}

// ===========================================================================
// 06 — GO-TO-MARKET STRATEGY
// ===========================================================================
function renderPricingCard(p, options = {}) {
  const item = el("article", "swot-finding-item");
  const top = el("div", "tp-badge-row");
  if (p.pricing_id) top.append(createBadge(p.pricing_id, "neutral"));
  if (p.pricing_evidence_classification) {
    top.append(createEpistemicBadge(p.pricing_evidence_classification));
  } else {
    top.append(createEpistemicBadge(p.epistemic_type || "insufficient_evidence"));
  }
  item.append(top);
  item.append(
    el(
      "p",
      "swot-finding-text",
      `${p.revenue_model ? `${p.revenue_model} · ` : ""}${p.pricing_model || "Pricing Option"}`,
    ),
  );
  appendField(item, "Price Point Hypothesis", p.price_point_hypothesis);
  appendField(item, "Rationale", p.rationale);
  appendField(item, "Evidence-Backed Benchmark", p.evidence_backed_benchmark);
  appendLabeledList(item, "Pricing Structure Alternatives", p.pricing_structure_alternatives);
  appendLabeledList(item, "Monetization Assumptions", p.monetization_assumptions);
  appendLabeledList(item, "Related Experiments", p.related_experiment_ids);
  appendGroundingDetails(item, p, options);
  return item;
}

export function renderGtmSection(gtm, { onJumpToEvidence = null, evidenceOptions = {} } = {}) {
  const g = gtm || {};
  const refs = groundingOptions(onJumpToEvidence, evidenceOptions);
  const card = createStrategyShell(
    "agent-gtm-strategy",
    "AGENT 06 · PHASE 2 STRATEGY",
    "Go-to-Market Strategy",
    g.execution_status,
    g.availability,
    g.analysis_status,
    "Structures market entry, positioning & messaging, acquisition channels, pricing benchmarks vs unverified hypotheses, launch phases, and retention considerations.",
    g.agent_confidence,
  );

  appendCoverageAlert(card, "Go-to-Market coverage", g.availability, g.limitations, g.missing_information, g.analysis_status);

  if (g.summary) {
    const sumBox = el("div", "tp-callout tp-callout-info");
    sumBox.append(el("p", "", g.summary));
    card.append(sumBox);
  }

  // Market Entry & Positioning
  if (g.market_entry_strategy || g.positioning_messaging) {
    const topSub = el("div", "tp-subsection");
    const grid = el("div", "tp-grid-two");
    if (g.market_entry_strategy) {
      const me = g.market_entry_strategy;
      const meCard = el("div", "tp-subcard");
      const head = el("div", "tp-badge-row");
      head.append(el("h4", "", "Market Entry Strategy"));
      head.append(createEpistemicBadge(me.epistemic_type || "analytical_synthesis"));
      meCard.append(head);
      appendField(meCard, "Recommended Initial Market", me.recommended_initial_market);
      appendField(meCard, "Launch Geography", me.launch_geography);
      appendField(meCard, "Initial Customer Segment", me.initial_customer_segment);
      appendField(meCard, "Market Entry Approach", me.market_entry_approach);
      appendField(meCard, "Entry Rationale", me.entry_rationale);
      appendLabeledList(meCard, "Unresolved Assumptions", me.unresolved_assumptions);
      appendGroundingDetails(meCard, me, refs);
      grid.append(meCard);
    }
    if (g.positioning_messaging) {
      const pm = g.positioning_messaging;
      const pmCard = el("div", "tp-subcard");
      const head = el("div", "tp-badge-row");
      head.append(el("h4", "", "Positioning & Messaging"));
      head.append(createEpistemicBadge(pm.epistemic_type || "analytical_synthesis"));
      pmCard.append(head);
      appendField(pmCard, "Core Value Proposition", pm.core_value_proposition);
      appendField(pmCard, "Customer Problem Addressed", pm.customer_problem_addressed);
      appendField(pmCard, "Positioning Statement", pm.positioning_statement);
      appendLabeledList(pmCard, "Messaging Themes", pm.messaging_themes);
      appendGroundingDetails(pmCard, pm, refs);
      appendFindingCards(pmCard, "Differentiation Hypotheses", pm.differentiation_hypotheses, refs);
      appendFindingCards(pmCard, "Observed Competitor Positioning", pm.observed_competitor_positioning, refs);
      grid.append(pmCard);
    }
    topSub.append(grid);
    card.append(topSub);
  }

  // Acquisition Channels
  if (Array.isArray(g.acquisition_channels) && g.acquisition_channels.length > 0) {
    const chSub = el("div", "tp-subsection");
    chSub.append(el("h4", "tp-subsection-title", "Acquisition Channels"));
    const grid = el("div", "tp-grid-two");
    for (const ch of g.acquisition_channels) {
      const cCard = el("div", "tp-subcard");
      const head = el("div", "tp-badge-row");
      head.append(el("h4", "", ch.channel || "Channel"));
      if (ch.channel_id) head.append(createBadge(ch.channel_id, "neutral"));
      head.append(createEpistemicBadge(ch.epistemic_type || "strategic_recommendation"));
      cCard.append(head);
      appendField(cCard, "Rationale", ch.rationale);
      appendField(cCard, "Expected Fit", ch.expected_fit);
      appendField(cCard, "Target Customer Reach", ch.target_customer_reach);
      appendLabeledList(cCard, "Channel Dependencies", ch.channel_dependencies);
      appendLabeledList(cCard, "Related Experiments", ch.related_experiment_ids);
      appendLabeledList(cCard, "Channel Risks", ch.channel_risks);
      appendGroundingDetails(cCard, ch, refs);
      grid.append(cCard);
    }
    chSub.append(grid);
    card.append(chSub);
  }

  // Pricing Benchmarks vs Unverified Hypotheses Split
  const verifiedBenchmarks = Array.isArray(g.verified_pricing_benchmarks) ? g.verified_pricing_benchmarks : [];
  const unverifiedHypotheses = Array.isArray(g.unverified_pricing_hypotheses)
    ? g.unverified_pricing_hypotheses
    : [];
  const allPricing = Array.isArray(g.pricing_hypotheses) ? g.pricing_hypotheses : [];

  const benchmarkSet = allPricing.filter(
    (item) => ["observed_market_pricing", "experimentally_validated_pricing"].includes(item?.pricing_evidence_classification)
      && Boolean(item?.evidence_backed_benchmark),
  );
  const hypothesisSet = allPricing.filter((item) => !benchmarkSet.includes(item));

  const pricingSub = el("div", "tp-subsection");
  pricingSub.append(
    el("h4", "tp-subsection-title", "Pricing Strategy — Verified Benchmarks vs. Unverified Hypotheses"),
  );
  const pricingGrid = el("div", "tp-grid-two");

  const benchBox = el("div", "tp-subcard");
  const bHead = el("div", "tp-badge-row");
  bHead.append(el("h4", "", `Observed Market Pricing Benchmarks (${benchmarkSet.length || verifiedBenchmarks.length})`));
  bHead.append(createEpistemicBadge("observed_market_pricing"));
  benchBox.append(bHead);
  if (benchmarkSet.length > 0) {
    for (const p of benchmarkSet) benchBox.append(renderPricingCard(p, refs));
  } else if (verifiedBenchmarks.length > 0) {
    appendList(benchBox, verifiedBenchmarks);
  } else {
    benchBox.append(
      el(
        "p",
        "empty-note",
        "No observed competitor/market pricing benchmarks were verified in retrieved sources.",
      ),
    );
  }

  const hypBox = el("div", "tp-subcard");
  const hHead = el("div", "tp-badge-row");
  hHead.append(el("h4", "", `Unverified Pricing Hypotheses (${hypothesisSet.length || unverifiedHypotheses.length})`));
  hHead.append(createEpistemicBadge("proposed_pricing_hypothesis"));
  hypBox.append(hHead);
  if (hypothesisSet.length > 0) {
    for (const p of hypothesisSet) hypBox.append(renderPricingCard(p, refs));
  } else if (unverifiedHypotheses.length > 0) {
    appendList(hypBox, unverifiedHypotheses);
  } else {
    hypBox.append(el("p", "empty-note", "No unverified pricing hypotheses proposed."));
  }

  pricingGrid.append(benchBox, hypBox);
  pricingSub.append(pricingGrid);
  card.append(pricingSub);

  // Launch Phases
  if (Array.isArray(g.launch_phases) && g.launch_phases.length > 0) {
    const phaseSub = el("div", "tp-subsection");
    phaseSub.append(el("h4", "tp-subsection-title", "Phased Launch Rollout"));
    const grid = el("div", "tp-grid-three");
    for (const ph of g.launch_phases) {
      const pCard = el("div", "tp-subcard");
      const head = el("div", "tp-badge-row");
      if (ph.phase_id) head.append(createBadge(ph.phase_id, "neutral"));
      if (ph.stage) head.append(createBadge(formatLabel(ph.stage), "user"));
      head.append(createEpistemicBadge(ph.epistemic_type || "strategic_recommendation"));
      pCard.append(head);
      pCard.append(el("h4", "", ph.phase || "Launch Phase"));
      appendField(pCard, "Objective", ph.objective);
      appendLabeledList(pCard, "Actions", ph.actions);
      appendLabeledList(pCard, "Dependencies", ph.dependencies);
      appendLabeledList(pCard, "Deliverables", ph.deliverables);
      appendLabeledList(pCard, "Completion Criteria", ph.completion_criteria);
      appendLabeledList(pCard, "Excluded Activities", ph.excluded_activities);
      appendLabeledList(pCard, "Relevant Metrics", ph.relevant_metric_ids);
      appendGroundingDetails(pCard, ph, refs);
      grid.append(pCard);
    }
    phaseSub.append(grid);
    card.append(phaseSub);
  }

  // Retention Considerations (sourced from raw_output.retention_considerations when present)
  const retentionItems = Array.isArray(g.raw_output?.retention_considerations)
    ? g.raw_output.retention_considerations
    : [];
  if (retentionItems.length > 0) {
    appendFindingCards(card, "Customer Retention & Expansion Considerations", retentionItems, refs);
  }

  // Validation Experiments & Success Metrics & Risks/Dependencies
  if (Array.isArray(g.experiments) && g.experiments.length > 0) {
    const expSub = el("div", "tp-subsection");
    expSub.append(el("h4", "tp-subsection-title", "GTM Validation Experiments"));
    const grid = el("div", "tp-grid-two");
    for (const exp of g.experiments) {
      const eCard = el("div", "tp-subcard");
      const top = el("div", "tp-badge-row");
      if (exp.experiment_id) top.append(createBadge(exp.experiment_id, "neutral"));
      if (exp.experiment_type) top.append(createBadge(formatLabel(exp.experiment_type), "user"));
      top.append(createEpistemicBadge(exp.epistemic_type || "assumption_or_hypothesis"));
      eCard.append(top);
      eCard.append(el("h4", "", exp.name || "Experiment"));
      appendField(eCard, "Hypothesis", exp.hypothesis_tested);
      appendField(eCard, "Method", exp.method);
      appendField(eCard, "Target Audience", exp.target_audience);
      appendField(eCard, "Success Criteria", exp.success_criteria);
      appendField(eCard, "Failure Criteria", exp.failure_criteria);
      appendField(eCard, "Primary Metric", exp.primary_metric_name);
      appendField(eCard, "Threshold Basis", thresholdBasisLabel(exp.threshold_basis));
      appendLabeledList(eCard, "Required Resources", exp.required_resources);
      appendGroundingDetails(eCard, exp, refs);
      grid.append(eCard);
    }
    expSub.append(grid);
    card.append(expSub);
  }

  if (Array.isArray(g.success_metrics) && g.success_metrics.length > 0) {
    const metSub = el("div", "tp-subsection");
    metSub.append(el("h4", "tp-subsection-title", "GTM Success Metrics"));
    const grid = el("div", "tp-grid-two");
    for (const met of g.success_metrics) {
      const mCard = el("div", "tp-subcard");
      const top = el("div", "tp-badge-row");
      if (met.metric_id) top.append(createBadge(met.metric_id, "neutral"));
      if (met.target_basis) top.append(createEpistemicBadge(met.target_basis));
      mCard.append(top);
      mCard.append(el("h4", "", met.name || "Metric"));
      appendField(mCard, "Definition", met.definition);
      appendField(mCard, "Target Threshold", met.target_threshold || "Not set (requires test baseline)");
      appendField(mCard, "Measurement", met.measurement_method);
      if (met.category) mCard.append(createBadge(formatLabel(met.category), "neutral"));
      appendField(mCard, "Why It Matters", met.why_it_matters);
      appendGroundingDetails(mCard, met, refs);
      grid.append(mCard);
    }
    metSub.append(grid);
    card.append(metSub);
  }

  if (Array.isArray(g.risks_and_dependencies) && g.risks_and_dependencies.length > 0) {
    const rSub = el("div", "tp-subsection");
    rSub.append(el("h4", "tp-subsection-title", "GTM Risks & Execution Dependencies"));
    const grid = el("div", "tp-grid-two");
    for (const item of g.risks_and_dependencies) {
      const rCard = el("div", "tp-subcard");
      const top = el("div", "tp-badge-row");
      if (item.item_id) top.append(createBadge(item.item_id, "neutral"));
      if (item.category) top.append(createBadge(formatLabel(item.category), "neutral"));
      if (item.severity_or_criticality) top.append(createBadge(formatLabel(item.severity_or_criticality), riskLevelVariant(item.severity_or_criticality)));
      top.append(createEpistemicBadge(item.epistemic_type || "insufficient_evidence"));
      rCard.append(top);
      rCard.append(el("h4", "", item.title || "GTM Risk / Dependency"));
      appendField(rCard, "Description", item.statement);
      appendField(rCard, "Mitigation", item.mitigation);
      appendGroundingDetails(rCard, item, refs);
      grid.append(rCard);
    }
    rSub.append(grid);
    card.append(rSub);
  }

  appendAssumptions(card, "GTM Planning Assumptions", g.assumptions, refs);
  if (Array.isArray(g.evidence_references) && g.evidence_references.length > 0) {
    const refsSub = el("div", "tp-subsection");
    refsSub.append(el("p", "orchestration-field-label", "Evidence References Cited by Go-to-Market Strategy"));
    appendEvidenceRefs(refsSub, g.evidence_references, refs);
    card.append(refsSub);
  }
  return card;
}
