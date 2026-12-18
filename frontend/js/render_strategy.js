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

function appendCoverageAlert(card, label, availability, limitations = [], missingInfo = []) {
  if (availability === "available") return;
  const variant =
    availability === "failed" || availability === "unavailable" || availability === "malformed"
      ? "tp-callout-danger"
      : "tp-callout-warn";
  const box = el("div", `tp-callout ${variant}`);
  box.append(el("strong", "", `${label}: ${statusDisplayLabel(availability)}`));
  if (Array.isArray(limitations) && limitations.length > 0) appendList(box, limitations);
  if (Array.isArray(missingInfo) && missingInfo.length > 0) {
    appendLabeledList(box, "Missing Information", missingInfo);
  }
  card.append(box);
}

// ===========================================================================
// 04 — SWOT & RISK ANALYSIS
// ===========================================================================
function renderSwotQuadrant(title, modifierClass, items, { onJumpToEvidence = null } = {}) {
  const quad = el("section", `swot-quadrant swot-quadrant-${modifierClass}`);
  quad.append(el("h4", "", `${title} (${Array.isArray(items) ? items.length : 0})`));

  if (!Array.isArray(items) || items.length === 0) {
    quad.append(el("p", "empty-note", `No grounded ${title.toLowerCase()} findings generated.`));
    return quad;
  }

  for (const finding of items) {
    if (!finding || typeof finding !== "object") continue;
    const item = el("article", "swot-finding-item");
    const statement =
      finding.statement || finding.point || finding.finding || finding.title || finding.summary || "";
    const top = el("div", "tp-badge-row");
    top.append(createEpistemicBadge(finding.epistemic_type || "analytical_synthesis"));
    item.append(top);
    item.append(el("p", "swot-finding-text", statement));
    if (finding.evidence_basis || finding.rationale) {
      item.append(el("p", "swot-finding-detail", finding.evidence_basis || finding.rationale));
    }
    if (finding.impact_note || finding.strategic_implication) {
      appendField(item, "Strategic Implication", finding.impact_note || finding.strategic_implication);
    }
    if (Array.isArray(finding.assumptions) && finding.assumptions.length > 0) {
      appendLabeledList(item, "Assumptions", finding.assumptions);
    }
    appendEvidenceRefs(item, finding.evidence_refs, { onJump: onJumpToEvidence });
    quad.append(item);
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

export function renderSwotRiskSection(swot, { onJumpToEvidence = null } = {}) {
  const s = swot || {};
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

  appendCoverageAlert(card, "SWOT & Risk coverage", s.availability, s.limitations, s.missing_information);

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
    renderSwotQuadrant("Strengths", "strengths", s.strengths, { onJumpToEvidence }),
    renderSwotQuadrant("Weaknesses", "weaknesses", s.weaknesses, { onJumpToEvidence }),
    renderSwotQuadrant("Opportunities", "opportunities", s.opportunities, { onJumpToEvidence }),
    renderSwotQuadrant("Threats", "threats", s.threats, { onJumpToEvidence }),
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
        top.append(createEpistemicBadge(r.epistemic_type || "analytical_synthesis"));
        item.append(top);
        item.append(el("p", "swot-finding-text", r.title || r.risk_id || "Risk"));
        if (r.description) item.append(el("p", "swot-finding-detail", r.description));
        appendField(item, "Potential Impact", r.potential_impact || r.impact);
        appendLabeledList(item, "Mitigation Recommendations", r.mitigation_recommendations);
        appendField(item, "Residual Risk / Uncertainty", r.residual_uncertainty || r.residual_risk);
        appendLabeledList(item, "Limitations", r.limitations);
        appendEvidenceRefs(item, r.evidence_refs, { onJump: onJumpToEvidence });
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
    for (const h of ["Rank", "Risk", "Category", "Severity", "Likelihood", "Priority Tier", "Basis"]) {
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
    const obsSub = el("div", "tp-subsection");
    appendLabeledList(obsSub, "Key Strategic Observations", s.key_strategic_observations);
    card.append(obsSub);
  }

  if (Array.isArray(s.evidence_references) && s.evidence_references.length > 0) {
    const refsSub = el("div", "tp-subsection");
    refsSub.append(el("p", "orchestration-field-label", "Evidence References Cited by SWOT & Risk"));
    appendEvidenceRefs(refsSub, s.evidence_references, { onJump: onJumpToEvidence });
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

function renderFeatureCard(feature, { onJumpToEvidence = null } = {}) {
  const item = el("article", "swot-finding-item");
  const top = el("div", "tp-badge-row");
  if (feature.feature_id) top.append(createBadge(feature.feature_id, "neutral"));
  top.append(createBadge(formatLabel(feature.priority || "must_have"), "model"));
  top.append(createEpistemicBadge(feature.epistemic_type || "analytical_synthesis"));
  item.append(top);
  item.append(el("p", "swot-finding-text", feature.name || feature.title || "Feature"));
  if (feature.description) item.append(el("p", "swot-finding-detail", feature.description));
  appendField(item, "Rationale", feature.rationale);
  const depIds = [
    ...(Array.isArray(feature.dependency_ids) ? feature.dependency_ids : []),
    ...(Array.isArray(feature.dependencies) ? feature.dependencies : []),
  ];
  if (depIds.length > 0) appendField(item, "Dependencies", depIds.join(", "));
  appendLabeledList(item, "Assumptions", feature.assumptions);
  appendLabeledList(item, "Limitations", feature.limitations);
  appendEvidenceRefs(item, feature.evidence_refs, { onJump: onJumpToEvidence });
  return item;
}

export function renderMvpSection(mvp, { onJumpToEvidence = null } = {}) {
  const m = mvp || {};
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

  appendCoverageAlert(card, "MVP recommendation coverage", m.availability, m.limitations, m.missing_information);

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
      appendField(psCard, "Core Problem", ps.core_problem);
      appendField(psCard, "Proposed MVP Solution", ps.proposed_solution);
      appendField(psCard, "Value Proposition", ps.target_value_proposition);
      appendField(psCard, "Scope Rationale", ps.scope_rationale);
      appendLabeledList(psCard, "Assumptions", ps.assumptions);
      appendEvidenceRefs(psCard, ps.evidence_refs, { onJump: onJumpToEvidence });
      grid.append(psCard);
    }
    if (m.early_adopter_profile) {
      const ea = m.early_adopter_profile;
      const eaCard = el("div", "tp-subcard");
      const eaHead = el("div", "tp-badge-row");
      eaHead.append(el("h4", "", "Early Adopter Profile"));
      eaHead.append(createEpistemicBadge(ea.epistemic_type || "analytical_synthesis"));
      eaCard.append(eaHead);
      appendField(eaCard, "Primary Segment", ea.primary_segment);
      appendField(eaCard, "Ideal User Persona", ea.ideal_user_persona);
      appendLabeledList(eaCard, "Key Characteristics", ea.key_characteristics);
      appendLabeledList(eaCard, "Onboarding Constraints", ea.onboarding_constraints);
      appendLabeledList(eaCard, "Adoption Triggers", ea.adoption_triggers);
      appendEvidenceRefs(eaCard, ea.evidence_refs, { onJump: onJumpToEvidence });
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
    appendField(scopeBox, "Scope Summary", scope.scope_summary);
    appendField(scopeBox, "Core Hypothesis", scope.core_hypothesis);
    const split = el("div", "tp-grid-two");
    const inBox = el("div", "swot-finding-item");
    inBox.append(el("p", "orchestration-field-label", "In-Scope Capabilities"));
    appendList(inBox, scope.in_scope_capabilities);
    const outBox = el("div", "swot-finding-item");
    outBox.append(el("p", "orchestration-field-label", "Explicitly Out of Scope"));
    appendList(outBox, scope.out_of_scope_items);
    split.append(inBox, outBox);
    scopeBox.append(split);
    appendLabeledList(scopeBox, "Technical Simplifications", scope.technical_simplifications);
    appendEvidenceRefs(scopeBox, scope.evidence_refs, { onJump: onJumpToEvidence });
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
    if (tierKey === "deferred" && tierItems.length === 0 && deferredFallback.length > 0) {
      tierItems = deferredFallback;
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
        tierCard.append(renderFeatureCard(feat, { onJumpToEvidence }));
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
    for (const h of ["Rank", "Feature", "Priority", "Phase", "Justification", "Dependencies"]) {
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
        el("td", "", entry.target_phase || entry.phase || "—"),
        el("td", "", entry.rationale || entry.priority_reason || "—"),
        el("td", "", Array.isArray(entry.dependency_ids) && entry.dependency_ids.length ? entry.dependency_ids.join(", ") : "None"),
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
      if (dep.dependency_type) top.append(createBadge(formatLabel(dep.dependency_type), "warn"));
      top.append(createEpistemicBadge(dep.epistemic_type || "analytical_synthesis"));
      dCard.append(top);
      dCard.append(el("h4", "", dep.title || dep.name || "Dependency"));
      if (dep.description) dCard.append(el("p", "swot-finding-detail", dep.description));
      appendField(dCard, "Impact if Delayed", dep.impact_if_delayed);
      appendField(dCard, "Mitigation / Workaround", dep.mitigation_or_workaround);
      appendEvidenceRefs(dCard, dep.evidence_refs, { onJump: onJumpToEvidence });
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
      top.append(createEpistemicBadge(exp.epistemic_type || "assumption_or_hypothesis"));
      eCard.append(top);
      eCard.append(el("h4", "", exp.title || "Experiment"));
      appendField(eCard, "Hypothesis", exp.hypothesis);
      appendField(eCard, "Method", exp.method);
      appendField(eCard, "Success Criteria", exp.success_criteria);
      appendField(eCard, "Failure Signal", exp.failure_signal);
      appendField(eCard, "Timeframe / Sample", exp.timeframe_or_sample);
      appendEvidenceRefs(eCard, exp.evidence_refs, { onJump: onJumpToEvidence });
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
      appendField(mCard, "Definition", met.definition);
      appendField(mCard, "Target", met.target_value || "Not set (baseline required)");
      appendField(mCard, "Measurement", met.measurement_method);
      appendEvidenceRefs(mCard, met.evidence_refs, { onJump: onJumpToEvidence });
      grid.append(mCard);
    }
    metSub.append(grid);
    card.append(metSub);
  }

  appendLabeledList(card, "MVP Planning Assumptions", m.assumptions);
  if (Array.isArray(m.evidence_references) && m.evidence_references.length > 0) {
    const refsSub = el("div", "tp-subsection");
    refsSub.append(el("p", "orchestration-field-label", "Evidence References Cited by MVP Recommendations"));
    appendEvidenceRefs(refsSub, m.evidence_references, { onJump: onJumpToEvidence });
    card.append(refsSub);
  }
  return card;
}

// ===========================================================================
// 06 — GO-TO-MARKET STRATEGY
// ===========================================================================
function renderPricingCard(p, { onJumpToEvidence = null } = {}) {
  const item = el("article", "swot-finding-item");
  const top = el("div", "tp-badge-row");
  if (p.pricing_evidence_classification) {
    top.append(createEpistemicBadge(p.pricing_evidence_classification));
  } else {
    top.append(createEpistemicBadge(p.epistemic_type || "assumption_or_hypothesis"));
  }
  item.append(top);
  item.append(
    el(
      "p",
      "swot-finding-text",
      `${p.pricing_model || "Pricing Option"}${p.target_tier_or_plan ? ` · ${p.target_tier_or_plan}` : ""}`,
    ),
  );
  appendField(item, "Price Point / Range", p.price_point_or_range);
  appendField(item, "Rationale", p.rationale);
  appendField(item, "Validation Needed", p.validation_needed);
  appendLabeledList(item, "Assumptions", p.assumptions);
  appendLabeledList(item, "Limitations", p.limitations);
  appendEvidenceRefs(item, p.evidence_refs, { onJump: onJumpToEvidence });
  return item;
}

export function renderGtmSection(gtm, { onJumpToEvidence = null } = {}) {
  const g = gtm || {};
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

  appendCoverageAlert(card, "Go-to-Market coverage", g.availability, g.limitations, g.missing_information);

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
      appendField(meCard, "Beachhead Segment", me.initial_beachhead_segment);
      appendField(meCard, "Entry Geography", me.entry_geography);
      appendField(meCard, "Entry Approach", me.entry_approach);
      appendField(meCard, "Expansion Path", me.expansion_path);
      appendField(meCard, "Entry Rationale", me.entry_rationale);
      appendLabeledList(meCard, "Assumptions", me.assumptions);
      appendEvidenceRefs(meCard, me.evidence_refs, { onJump: onJumpToEvidence });
      grid.append(meCard);
    }
    if (g.positioning_messaging) {
      const pm = g.positioning_messaging;
      const pmCard = el("div", "tp-subcard");
      const head = el("div", "tp-badge-row");
      head.append(el("h4", "", "Positioning & Messaging"));
      head.append(createEpistemicBadge(pm.epistemic_type || "analytical_synthesis"));
      pmCard.append(head);
      appendField(pmCard, "Value Proposition", pm.value_proposition);
      appendField(pmCard, "Positioning Statement", pm.positioning_statement);
      appendLabeledList(pmCard, "Key Messages", pm.key_messages);
      appendLabeledList(pmCard, "Differentiation Angles", pm.differentiation_angles);
      appendLabeledList(pmCard, "Proof Points Needed", pm.proof_points_needed);
      appendEvidenceRefs(pmCard, pm.evidence_refs, { onJump: onJumpToEvidence });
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
      if (ch.role_in_funnel) head.append(createBadge(formatLabel(ch.role_in_funnel), "user"));
      head.append(createEpistemicBadge(ch.epistemic_type || "analytical_synthesis"));
      cCard.append(head);
      appendField(cCard, "Rationale", ch.rationale);
      appendField(cCard, "Suitability Signal", ch.suitability_signal);
      appendLabeledList(cCard, "Execution Tactics", ch.execution_tactics);
      appendLabeledList(cCard, "Limitations", ch.limitations);
      appendEvidenceRefs(cCard, ch.evidence_refs, { onJump: onJumpToEvidence });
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

  const benchmarkSet = verifiedBenchmarks.length > 0
    ? verifiedBenchmarks
    : allPricing.filter(
        (item) =>
          item?.pricing_evidence_classification === "observed_market_pricing" ||
          item?.pricing_evidence_classification === "experimentally_validated_pricing",
      );
  const hypothesisSet = unverifiedHypotheses.length > 0
    ? unverifiedHypotheses
    : allPricing.filter(
        (item) =>
          item?.pricing_evidence_classification !== "observed_market_pricing" &&
          item?.pricing_evidence_classification !== "experimentally_validated_pricing",
      );

  const pricingSub = el("div", "tp-subsection");
  pricingSub.append(
    el("h4", "tp-subsection-title", "Pricing Strategy — Verified Benchmarks vs. Unverified Hypotheses"),
  );
  const pricingGrid = el("div", "tp-grid-two");

  const benchBox = el("div", "tp-subcard");
  const bHead = el("div", "tp-badge-row");
  bHead.append(el("h4", "", `Observed Market Pricing Benchmarks (${benchmarkSet.length})`));
  bHead.append(createEpistemicBadge("observed_market_pricing"));
  benchBox.append(bHead);
  if (benchmarkSet.length === 0) {
    benchBox.append(
      el(
        "p",
        "empty-note",
        "No observed competitor/market pricing benchmarks were verified in retrieved sources.",
      ),
    );
  } else {
    for (const p of benchmarkSet) benchBox.append(renderPricingCard(p, { onJumpToEvidence }));
  }

  const hypBox = el("div", "tp-subcard");
  const hHead = el("div", "tp-badge-row");
  hHead.append(el("h4", "", `Unverified Pricing Hypotheses (${hypothesisSet.length})`));
  hHead.append(createEpistemicBadge("proposed_pricing_hypothesis"));
  hypBox.append(hHead);
  if (hypothesisSet.length === 0) {
    hypBox.append(el("p", "empty-note", "No unverified pricing hypotheses proposed."));
  } else {
    for (const p of hypothesisSet) hypBox.append(renderPricingCard(p, { onJumpToEvidence }));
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
      if (ph.phase_number !== undefined && ph.phase_number !== null) {
        head.append(createBadge(`Phase ${ph.phase_number}`, "user"));
      }
      head.append(createEpistemicBadge(ph.epistemic_type || "analytical_synthesis"));
      pCard.append(head);
      pCard.append(el("h4", "", ph.phase_name || "Launch Phase"));
      appendField(pCard, "Objective", ph.objective);
      appendLabeledList(pCard, "Key Activities", ph.key_activities);
      appendLabeledList(pCard, "Target Milestones", ph.target_milestones);
      appendLabeledList(pCard, "Exit Criteria", ph.exit_criteria);
      appendEvidenceRefs(pCard, ph.evidence_refs, { onJump: onJumpToEvidence });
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
    const retSub = el("div", "tp-subsection");
    appendLabeledList(retSub, "Customer Retention & Expansion Considerations", retentionItems);
    card.append(retSub);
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
      top.append(createEpistemicBadge(exp.epistemic_type || "assumption_or_hypothesis"));
      eCard.append(top);
      eCard.append(el("h4", "", exp.title || "Experiment"));
      appendField(eCard, "Hypothesis", exp.hypothesis);
      appendField(eCard, "Method", exp.method);
      appendField(eCard, "Success Criteria", exp.success_criteria);
      appendField(eCard, "Failure Signal", exp.failure_signal);
      appendField(eCard, "Timeframe / Sample", exp.timeframe_or_sample);
      appendEvidenceRefs(eCard, exp.evidence_refs, { onJump: onJumpToEvidence });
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
      appendField(mCard, "Target", met.target_value || "Not set (requires test baseline)");
      appendField(mCard, "Measurement", met.measurement_method);
      appendEvidenceRefs(mCard, met.evidence_refs, { onJump: onJumpToEvidence });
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
      if (item.risk_id || item.dependency_id) {
        top.append(createBadge(item.risk_id || item.dependency_id, "neutral"));
      }
      if (item.severity) top.append(createBadge(formatLabel(item.severity), riskLevelVariant(item.severity)));
      top.append(createEpistemicBadge(item.epistemic_type || "analytical_synthesis"));
      rCard.append(top);
      rCard.append(el("h4", "", item.title || "GTM Risk / Dependency"));
      if (item.description) rCard.append(el("p", "swot-finding-detail", item.description));
      appendField(rCard, "Mitigation", item.mitigation);
      appendEvidenceRefs(rCard, item.evidence_refs, { onJump: onJumpToEvidence });
      grid.append(rCard);
    }
    rSub.append(grid);
    card.append(rSub);
  }

  appendLabeledList(card, "GTM Planning Assumptions", g.assumptions);
  if (Array.isArray(g.evidence_references) && g.evidence_references.length > 0) {
    const refsSub = el("div", "tp-subsection");
    refsSub.append(el("p", "orchestration-field-label", "Evidence References Cited by Go-to-Market Strategy"));
    appendEvidenceRefs(refsSub, g.evidence_references, { onJump: onJumpToEvidence });
    card.append(refsSub);
  }
  return card;
}
