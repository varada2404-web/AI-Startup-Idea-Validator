/**
 * Renders Phase 1 research sections of FinalEvaluationResponse:
 *   - 01 Idea Research (IdeaResearchAssessment)
 *   - 02 Market Assessment (MarketAssessment)
 *   - 03 Competitive Assessment (CompetitiveAssessment)
 *
 * Strictly preserves epistemic boundaries between interpreted/inferred content
 * and source-attributed web research, never inventing numbers or links.
 */

import { CATEGORY_LABELS, METHOD_LABELS } from "./config.js";
import {
  appendEvidenceRefs,
  appendField,
  appendLabeledList,
  appendList,
  createBadge,
  createEpistemicBadge,
  createExternalLink,
  el,
  formatGrowthRate,
  formatLabel,
  formatMarketSizeValue,
  formatScore,
  statusBadgeVariant,
  statusDisplayLabel,
} from "./dom.js";
import { explainUnavailableMarketSize } from "./render_orchestration.js";

function createSectionShell(id, numberLabel, title, status, availability, subtitle) {
  const card = el("section", "report-section-card");
  card.id = id;

  const header = el("div", "report-section-header");
  const titleWrap = el("div", "report-section-title-wrap");
  titleWrap.append(el("span", "tp-phase-kicker", numberLabel));
  titleWrap.append(el("h3", "report-section-title", title));
  if (subtitle) titleWrap.append(el("p", "tp-section-lead", subtitle));

  const badges = el("div", "tp-badge-row");
  if (status) {
    badges.append(
      createBadge(`Execution: ${statusDisplayLabel(status)}`, statusBadgeVariant(status)),
    );
  }
  if (availability) {
    badges.append(
      createBadge(`Output: ${statusDisplayLabel(availability)}`, statusBadgeVariant(availability)),
    );
  }

  header.append(titleWrap, badges);
  card.append(header);
  return card;
}

function appendUnavailableBanner(card, label, availability, limitations = []) {
  if (availability === "available") return;
  const variant = availability === "failed" || availability === "unavailable" || availability === "malformed"
    ? "tp-callout-danger"
    : "tp-callout-warn";
  const box = el("div", `tp-callout ${variant}`);
  box.append(
    el(
      "strong",
      "",
      `${label}: ${statusDisplayLabel(availability)}`,
    ),
  );
  if (Array.isArray(limitations) && limitations.length > 0) {
    appendList(box, limitations, "editorial-list");
  }
  card.append(box);
}

// ===========================================================================
// 01 — STARTUP IDEA RESEARCH
// ===========================================================================
export function renderIdeaResearchSection(ideaResearch, metadata, { onJumpToEvidence = null } = {}) {
  const section = ideaResearch || {};
  const card = createSectionShell(
    "agent-idea-research",
    "AGENT 01 · PHASE 1 RESEARCH",
    "Startup Idea Research",
    section.execution_status,
    section.availability,
    "Separates LLM-interpreted problem framing and unverified assumptions from retrieved public web sources.",
  );

  appendUnavailableBanner(
    card,
    "Idea research coverage",
    section.availability,
    section.coverage_and_limitations,
  );

  // Interpreted Idea (explicitly marked as LLM Interpretation, not verified fact)
  const brief = section.interpreted_idea;
  if (brief) {
    const sub = el("div", "tp-subsection");
    const headRow = el("div", "tp-badge-row");
    headRow.append(el("h4", "tp-subsection-title", "Interpreted Startup Brief"));
    headRow.append(createEpistemicBadge("inference"));
    sub.append(headRow);

    const grid = el("div", "tp-grid-two");

    const coreCard = el("div", "tp-subcard");
    coreCard.append(el("h4", "", "Concept Framing (Model Interpretation)"));
    appendField(coreCard, "Target Industry", brief.industry);
    appendField(coreCard, "Business Model", brief.business_model);
    appendField(coreCard, "Target Geography", brief.target_geography);
    appendField(coreCard, "Interpreted Problem", brief.problem);
    appendField(coreCard, "Proposed Solution", brief.solution);
    if (Array.isArray(brief.target_customers) && brief.target_customers.length > 0) {
      appendLabeledList(coreCard, "Target Customer Segments", brief.target_customers);
    }
    grid.append(coreCard);

    const gapCard = el("div", "tp-subcard");
    const gapTop = el("div", "tp-badge-row");
    gapTop.append(el("h4", "", "Assumptions & Information Gaps"));
    gapTop.append(createEpistemicBadge("assumption_or_hypothesis"));
    gapCard.append(gapTop);

    if (Array.isArray(brief.assumptions) && brief.assumptions.length > 0) {
      appendLabeledList(gapCard, "Unverified Assumptions", brief.assumptions);
    } else {
      gapCard.append(el("p", "empty-note", "No explicit assumptions recorded."));
    }
    if (Array.isArray(brief.missing_information) && brief.missing_information.length > 0) {
      appendLabeledList(gapCard, "Missing Information", brief.missing_information);
    }
    grid.append(gapCard);

    sub.append(grid);
    card.append(sub);
  } else {
    card.append(el("p", "empty-note", "Structured startup brief is unavailable for this run."));
  }

  // Research Plan (preserved from raw_output.research_plan when available)
  const plan = section.raw_output?.research_plan;
  if (plan && Array.isArray(plan.queries) && plan.queries.length > 0) {
    const sub = el("div", "tp-subsection");
    sub.append(el("h4", "tp-subsection-title", "Research Plan & Questions"));
    const byCategory = new Map();
    for (const q of plan.queries) {
      const cat = q.category || "market_research";
      if (!byCategory.has(cat)) byCategory.set(cat, []);
      byCategory.get(cat).push(q);
    }
    const grid = el("div", "tp-grid-two");
    for (const [cat, items] of byCategory.entries()) {
      const catCard = el("div", "tp-subcard");
      catCard.append(el("h4", "", CATEGORY_LABELS[cat] || formatLabel(cat)));
      const ul = el("ul", "editorial-list");
      for (const item of items) {
        const text = item.purpose
          ? `${item.query} — Purpose: ${item.purpose}`
          : item.query;
        ul.append(el("li", "", text));
      }
      catCard.append(ul);
      grid.append(catCard);
    }
    sub.append(grid);
    if (Array.isArray(plan.research_gaps) && plan.research_gaps.length > 0) {
      appendLabeledList(sub, "Planned Research Gaps", plan.research_gaps);
    }
    card.append(sub);
  }

  // External Research Findings & Coverage
  const findingsSub = el("div", "tp-subsection");
  const fHead = el("div", "tp-badge-row");
  fHead.append(el("h4", "tp-subsection-title", "Retrieved Research Findings & Coverage"));
  fHead.append(createEpistemicBadge("source_attributed"));
  findingsSub.append(fHead);

  if (Array.isArray(section.research_findings) && section.research_findings.length > 0) {
    appendList(findingsSub, section.research_findings);
  } else {
    findingsSub.append(el("p", "empty-note", "No retrieved web research findings recorded."));
  }

  if (Array.isArray(section.uncovered_categories) && section.uncovered_categories.length > 0) {
    const uncRow = el("div", "tp-callout tp-callout-warn");
    uncRow.append(
      el(
        "p",
        "",
        `Uncovered research categories: ${section.uncovered_categories
          .map((cat) => CATEGORY_LABELS[cat] || formatLabel(cat))
          .join(", ")}`,
      ),
    );
    findingsSub.append(uncRow);
  }

  if (Array.isArray(section.coverage_and_limitations) && section.coverage_and_limitations.length > 0) {
    appendLabeledList(findingsSub, "Coverage & Limitations", section.coverage_and_limitations);
  }

  if (Array.isArray(section.canonical_source_ids) && section.canonical_source_ids.length > 0) {
    const refsWrap = el("div", "agent3-labeled-list");
    refsWrap.append(el("p", "orchestration-field-label", "Attributed Canonical Sources"));
    appendEvidenceRefs(refsWrap, section.canonical_source_ids, { onJump: onJumpToEvidence });
    findingsSub.append(refsWrap);
  } else if (metadata?.overall_workflow_status) {
    findingsSub.append(el("p", "empty-note", "No canonical source IDs attributed to Idea Research."));
  }

  card.append(findingsSub);
  return card;
}

// ===========================================================================
// 02 — MARKET ASSESSMENT
// ===========================================================================
function renderSizeEstimateCard(label, estimate, fallbackCurrency, marketReport, { onJumpToEvidence = null } = {}) {
  const card = el("article", "tp-subcard");
  const top = el("div", "tp-badge-row");
  top.append(el("h4", "", label));

  const formatted = formatMarketSizeValue(estimate, fallbackCurrency);
  if (formatted) {
    top.append(createBadge(METHOD_LABELS[estimate.method] || formatLabel(estimate.method), "ok"));
    card.append(top);
    card.append(el("p", "market-size-number", formatted));
    appendField(card, "Geography", estimate.geography);
    appendField(card, "Reference Year", estimate.year);
    appendField(card, "Calculation", estimate.calculation);
    if (Array.isArray(estimate.assumptions) && estimate.assumptions.length > 0) {
      appendLabeledList(card, "Declared Assumptions", estimate.assumptions);
    }
  } else {
    top.append(createBadge("Insufficient Evidence", "warn"));
    card.append(top);
    card.append(el("p", "market-size-unavailable", "Insufficient evidence to calculate"));
    const explanation = explainUnavailableMarketSize(
      label.toLowerCase(),
      estimate,
      marketReport ? { currency: fallbackCurrency, discrepancies: marketReport.market_size_discrepancies } : null,
      marketReport?.raw_output || null,
    );
    const reasonText =
      estimate?.unavailable_reason ||
      explanation?.summary ||
      "Insufficient verified quantitative inputs were found to compute this tier responsibly.";
    card.append(el("p", "empty-note", reasonText));
    if (explanation?.missingInputs?.length) {
      appendLabeledList(card, "Missing Inputs", explanation.missingInputs);
    }
  }

  if (Array.isArray(estimate?.source_ids) && estimate.source_ids.length > 0) {
    appendEvidenceRefs(card, estimate.source_ids, { onJump: onJumpToEvidence });
  }
  return card;
}

export function renderMarketAssessmentSection(market, { onJumpToEvidence = null } = {}) {
  const section = market || {};
  const card = createSectionShell(
    "agent-market-analysis",
    "AGENT 02 · PHASE 1 RESEARCH",
    "Market Analysis & Sizing",
    section.execution_status,
    section.availability,
    "Investigates market structure, deterministic TAM/SAM/SOM calculations, growth/CAGR signals, demand, pain points, and discrepancies.",
  );

  if (section.agent_confidence) {
    const confRow = el("div", "tp-badge-row");
    confRow.append(createBadge(`Agent Confidence: ${formatLabel(section.agent_confidence)}`, "model"));
    if (section.market_size_currency) {
      confRow.append(createBadge(`Currency: ${section.market_size_currency}`, "neutral"));
    }
    card.append(confRow);
  }

  appendUnavailableBanner(
    card,
    "Market assessment status",
    section.availability,
    section.assumptions_and_limitations,
  );

  // Market Definition
  if (section.market_definition) {
    const def = section.market_definition;
    const sub = el("div", "tp-subsection");
    sub.append(el("h4", "tp-subsection-title", "Market Definition"));
    const box = el("div", "tp-subcard");
    appendField(box, "Industry", def.industry);
    appendField(box, "Sub-Industry", def.sub_industry);
    appendField(box, "Business Model", def.business_model);
    appendField(box, "Target Geography", def.target_geography);
    appendLabeledList(box, "Target Customer Segments", def.target_customer_segments);
    sub.append(box);
    card.append(sub);
  }

  // TAM / SAM / SOM
  const sizeSub = el("div", "tp-subsection");
  const sizeHead = el("div", "tp-badge-row");
  sizeHead.append(el("h4", "tp-subsection-title", "TAM / SAM / SOM Market Sizing"));
  sizeHead.append(createEpistemicBadge("derived_estimate"));
  sizeSub.append(sizeHead);

  const currency = section.market_size_currency || "USD";
  const sizeGrid = el("div", "tp-grid-three");
  sizeGrid.append(
    renderSizeEstimateCard("TAM", section.tam, currency, section, { onJumpToEvidence }),
    renderSizeEstimateCard("SAM", section.sam, currency, section, { onJumpToEvidence }),
    renderSizeEstimateCard("SOM", section.som, currency, section, { onJumpToEvidence }),
  );
  sizeSub.append(sizeGrid);

  if (Array.isArray(section.market_size_discrepancies) && section.market_size_discrepancies.length > 0) {
    const discBox = el("div", "tp-callout tp-callout-warn");
    discBox.append(el("strong", "", "Market Size Discrepancies Across Sources"));
    appendList(discBox, section.market_size_discrepancies);
    sizeSub.append(discBox);
  }
  card.append(sizeSub);

  // Growth & CAGR
  if (section.growth_findings) {
    const g = section.growth_findings;
    const growthSub = el("div", "tp-subsection");
    growthSub.append(el("h4", "tp-subsection-title", "Market Growth & Trends"));
    const statsGrid = el("div", "tp-grid-three");

    const cagrCard = el("div", "tp-subcard");
    cagrCard.append(el("span", "tp-meta-label", "Projected CAGR"));
    cagrCard.append(
      el("span", "tp-meta-value", formatGrowthRate(g.cagr) || "Insufficient evidence"),
    );
    statsGrid.append(cagrCard);

    const histCard = el("div", "tp-subcard");
    histCard.append(el("span", "tp-meta-label", "Historical Growth Rate"));
    histCard.append(
      el("span", "tp-meta-value", formatGrowthRate(g.historical_growth_rate) || "Insufficient evidence"),
    );
    statsGrid.append(histCard);

    const periodCard = el("div", "tp-subcard");
    periodCard.append(el("span", "tp-meta-label", "Forecast Period"));
    periodCard.append(el("span", "tp-meta-value", g.forecast_period || "Not specified"));
    statsGrid.append(periodCard);
    growthSub.append(statsGrid);

    if (Array.isArray(g.trends) && g.trends.length > 0) {
      const trendsGrid = el("div", "tp-grid-two");
      trendsGrid.style.marginTop = "12px";
      for (const tr of g.trends) {
        const tCard = el("div", "tp-subcard");
        tCard.append(el("h4", "", tr.trend || "Trend"));
        if (tr.description) tCard.append(el("p", "swot-finding-detail", tr.description));
        appendEvidenceRefs(tCard, tr.source_ids, { onJump: onJumpToEvidence });
        trendsGrid.append(tCard);
      }
      growthSub.append(trendsGrid);
    }

    if (Array.isArray(g.discrepancies) && g.discrepancies.length > 0) {
      const gd = el("div", "tp-callout tp-callout-warn");
      gd.append(el("strong", "", "Growth / CAGR Discrepancies"));
      appendList(gd, g.discrepancies);
      growthSub.append(gd);
    }
    appendEvidenceRefs(growthSub, g.source_ids, { onJump: onJumpToEvidence });
    card.append(growthSub);
  }

  // Customer Segments, Pain Points, Demand Signals
  const custSub = el("div", "tp-subsection");
  custSub.append(el("h4", "tp-subsection-title", "Customer Segments, Pain Points & Demand Signals"));
  const custGrid = el("div", "tp-grid-three");

  const segCard = el("div", "tp-subcard");
  segCard.append(el("h4", "", "Customer Segments"));
  if (Array.isArray(section.customer_segments) && section.customer_segments.length > 0) {
    for (const seg of section.customer_segments) {
      const item = el("div", "swot-finding-item");
      item.append(el("p", "swot-finding-text", seg.name || "Segment"));
      if (seg.description) item.append(el("p", "swot-finding-detail", seg.description));
      appendField(item, "Geography", seg.geography);
      appendField(item, "Scale Note", seg.estimated_size_note);
      appendEvidenceRefs(item, seg.source_ids, { onJump: onJumpToEvidence });
      segCard.append(item);
    }
  } else {
    segCard.append(el("p", "empty-note", "No customer segments extracted."));
  }
  custGrid.append(segCard);

  const painCard = el("div", "tp-subcard");
  painCard.append(el("h4", "", "Customer Pain Points"));
  if (Array.isArray(section.pain_points) && section.pain_points.length > 0) {
    for (const pain of section.pain_points) {
      const item = el("div", "swot-finding-item");
      item.append(el("p", "swot-finding-text", pain.pain_point || "Pain Point"));
      appendField(item, "Affected Segment", pain.affected_segment);
      if (pain.evidence_summary) item.append(el("p", "swot-finding-detail", pain.evidence_summary));
      appendEvidenceRefs(item, pain.source_ids, { onJump: onJumpToEvidence });
      painCard.append(item);
    }
  } else {
    painCard.append(el("p", "empty-note", "No customer pain points extracted."));
  }
  custGrid.append(painCard);

  const demandCard = el("div", "tp-subcard");
  demandCard.append(el("h4", "", "Demand Signals"));
  if (Array.isArray(section.demand_signals) && section.demand_signals.length > 0) {
    for (const sig of section.demand_signals) {
      const item = el("div", "swot-finding-item");
      const top = el("div", "tp-badge-row");
      top.append(el("span", "swot-finding-text", sig.signal || "Signal"));
      if (sig.signal_type) top.append(createBadge(formatLabel(sig.signal_type), "user"));
      item.append(top);
      if (sig.evidence_summary) item.append(el("p", "swot-finding-detail", sig.evidence_summary));
      appendEvidenceRefs(item, sig.source_ids, { onJump: onJumpToEvidence });
      demandCard.append(item);
    }
  } else {
    demandCard.append(el("p", "empty-note", "No demand signals extracted."));
  }
  custGrid.append(demandCard);
  custSub.append(custGrid);
  card.append(custSub);

  // Market & Geographic Opportunities
  const hasMarketOpp = Array.isArray(section.market_opportunities) && section.market_opportunities.length > 0;
  const hasGeoOpp = Array.isArray(section.geographic_opportunities) && section.geographic_opportunities.length > 0;
  if (hasMarketOpp || hasGeoOpp) {
    const oppSub = el("div", "tp-subsection");
    oppSub.append(el("h4", "tp-subsection-title", "Industry & Geographic Opportunities"));
    const oppGrid = el("div", "tp-grid-two");
    for (const opp of section.market_opportunities || []) {
      const oCard = el("div", "tp-subcard");
      const row = el("div", "tp-badge-row");
      row.append(el("h4", "", opp.title || "Opportunity"));
      if (opp.category) row.append(createBadge(formatLabel(opp.category), "accent"));
      oCard.append(row);
      if (opp.description) oCard.append(el("p", "swot-finding-detail", opp.description));
      appendEvidenceRefs(oCard, opp.source_ids, { onJump: onJumpToEvidence });
      oppGrid.append(oCard);
    }
    for (const gOpp of section.geographic_opportunities || []) {
      const gCard = el("div", "tp-subcard");
      const row = el("div", "tp-badge-row");
      row.append(el("h4", "", gOpp.geography || "Geography"));
      if (gOpp.maturity_signal) row.append(createBadge(gOpp.maturity_signal, "user"));
      gCard.append(row);
      if (gOpp.rationale) gCard.append(el("p", "swot-finding-detail", gOpp.rationale));
      appendEvidenceRefs(gCard, gOpp.source_ids, { onJump: onJumpToEvidence });
      oppGrid.append(gCard);
    }
    oppSub.append(oppGrid);
    card.append(oppSub);
  }

  if (Array.isArray(section.assumptions_and_limitations) && section.assumptions_and_limitations.length > 0) {
    const limSub = el("div", "tp-subsection");
    appendLabeledList(limSub, "Market Analysis Assumptions & Limitations", section.assumptions_and_limitations);
    card.append(limSub);
  }

  if (Array.isArray(section.canonical_source_ids) && section.canonical_source_ids.length > 0) {
    const refsSub = el("div", "tp-subsection");
    refsSub.append(el("p", "orchestration-field-label", "Attributed Canonical Sources"));
    appendEvidenceRefs(refsSub, section.canonical_source_ids, { onJump: onJumpToEvidence });
    card.append(refsSub);
  }

  return card;
}

// ===========================================================================
// 03 — COMPETITIVE ASSESSMENT
// ===========================================================================
const COMPETITOR_CLASS_LABELS = Object.freeze({
  direct: ["Direct Competitor", "danger"],
  indirect: ["Indirect Alternative", "warn"],
  substitute: ["Substitute / Workaround", "neutral"],
  potential_entrant: ["Potential Entrant", "model"],
});

export function renderCompetitiveAssessmentSection(competitive, { onJumpToEvidence = null } = {}) {
  const section = competitive || {};
  const card = createSectionShell(
    "agent-competitors",
    "AGENT 03 · PHASE 1 RESEARCH",
    "Competitive Landscape",
    section.execution_status,
    section.availability,
    "Profiles validated competitors, official vs representative links, attributed claims vs model inferences, and uncovered gaps.",
  );

  const metaBadges = el("div", "tp-badge-row");
  if (section.search_status) {
    metaBadges.append(
      createBadge(`Search: ${formatLabel(section.search_status)}`, statusBadgeVariant(section.search_status)),
    );
  }
  if (section.evidence_status) {
    metaBadges.append(
      createBadge(`Evidence: ${formatLabel(section.evidence_status)}`, statusBadgeVariant(section.evidence_status)),
    );
  }
  if (typeof section.unsupported_claims_count === "number" && section.unsupported_claims_count > 0) {
    metaBadges.append(
      createBadge(`${section.unsupported_claims_count} unsupported claims stripped`, "warn"),
    );
  }
  if (metaBadges.childElementCount) card.append(metaBadges);

  appendUnavailableBanner(
    card,
    "Competitive intelligence coverage",
    section.availability,
    section.search_and_evidence_limitations,
  );

  if (section.competitive_positioning_summary) {
    const posBox = el("div", "tp-callout tp-callout-info");
    posBox.append(el("strong", "", "Competitive Positioning Summary "));
    posBox.append(createEpistemicBadge("inference"));
    posBox.append(el("p", "", section.competitive_positioning_summary));
    card.append(posBox);
  }

  if (section.classification_notes) {
    appendField(card, "Classification Methodology Note", section.classification_notes);
  }

  // Competitor Profiles
  const profilesSub = el("div", "tp-subsection");
  const compList = Array.isArray(section.competitors) ? section.competitors : [];
  profilesSub.append(
    el("h4", "tp-subsection-title", `Competitor Profiles (${compList.length})`),
  );

  if (compList.length === 0) {
    profilesSub.append(
      el(
        "p",
        "empty-note",
        "No verified competitor profiles met evidence grounding thresholds for this run.",
      ),
    );
  } else {
    const grid = el("div", "tp-grid-two");
    for (const comp of compList) {
      const cCard = el("article", "tp-subcard");
      const top = el("div", "tp-badge-row");
      top.append(el("h4", "", comp.name || "Unnamed Competitor"));
      const [clsLabel, clsVariant] = COMPETITOR_CLASS_LABELS[comp.classification] || [
        formatLabel(comp.classification || "unknown"),
        "neutral",
      ];
      top.append(createBadge(clsLabel, clsVariant === "danger" ? "missing" : clsVariant));
      cCard.append(top);

      if (comp.description) {
        cCard.append(el("p", "swot-finding-detail", comp.description));
      }

      if (comp.official_url) {
        const officialRow = el("div", "orchestration-field");
        officialRow.append(el("span", "orchestration-field-label", "Official Website (Source-Attributed)"));
        officialRow.append(createExternalLink(comp.official_url, comp.official_url, "source-url"));
        cCard.append(officialRow);
      }
      if (comp.url && comp.url !== comp.official_url) {
        const repRow = el("div", "orchestration-field");
        repRow.append(el("span", "orchestration-field-label", "Representative Evidence URL"));
        repRow.append(createExternalLink(comp.url, comp.url, "source-url"));
        cCard.append(repRow);
      }
      appendField(cCard, "Domain", comp.domain);
      appendField(cCard, "Target Segment", comp.target_segment);
      appendField(cCard, "Pricing Summary", comp.pricing_summary);
      appendLabeledList(cCard, "Offerings", comp.offerings);
      appendLabeledList(cCard, "Strengths", comp.strengths);
      appendLabeledList(cCard, "Weaknesses", comp.weaknesses);

      // Attributed Claims
      if (Array.isArray(comp.claims) && comp.claims.length > 0) {
        const claimsWrap = el("div", "agent3-labeled-list");
        const cHead = el("div", "tp-badge-row");
        cHead.append(el("span", "orchestration-field-label", "Source-Attributed Claims"));
        cHead.append(createEpistemicBadge("source_attributed"));
        claimsWrap.append(cHead);
        for (const claim of comp.claims) {
          const item = el("div", "swot-finding-item");
          item.append(el("p", "swot-finding-text", claim.claim || ""));
          if (claim.field) appendField(item, "Attribute", formatLabel(claim.field));
          if (claim.source_snippet) appendField(item, "Source Excerpt", claim.source_snippet);
          appendEvidenceRefs(item, claim.source_ids, { onJump: onJumpToEvidence });
          claimsWrap.append(item);
        }
        cCard.append(claimsWrap);
      }

      // Analytical Inferences
      if (Array.isArray(comp.inferences) && comp.inferences.length > 0) {
        const infWrap = el("div", "agent3-labeled-list");
        const iHead = el("div", "tp-badge-row");
        iHead.append(el("span", "orchestration-field-label", "Analytical Inferences"));
        iHead.append(createEpistemicBadge("inference"));
        infWrap.append(iHead);
        for (const inf of comp.inferences) {
          const item = el("div", "swot-finding-item");
          item.append(el("p", "swot-finding-text", inf.inference || ""));
          if (inf.basis) appendField(item, "Basis", inf.basis);
          appendEvidenceRefs(item, inf.source_ids, { onJump: onJumpToEvidence });
          infWrap.append(item);
        }
        cCard.append(infWrap);
      }

      if (Array.isArray(comp.unavailable_fields) && comp.unavailable_fields.length > 0) {
        appendField(
          cCard,
          "Unavailable Details",
          comp.unavailable_fields.map(formatLabel).join(", "),
        );
      }

      if (Array.isArray(comp.source_ids) && comp.source_ids.length > 0) {
        appendEvidenceRefs(cCard, comp.source_ids, { onJump: onJumpToEvidence });
      }
      grid.append(cCard);
    }
    profilesSub.append(grid);
  }
  card.append(profilesSub);

  // Market Gaps & Attributed Gap Claims
  const hasGaps = Array.isArray(section.market_gaps) && section.market_gaps.length > 0;
  const hasGapClaims = Array.isArray(section.market_gap_claims) && section.market_gap_claims.length > 0;
  if (hasGaps || hasGapClaims) {
    const gapSub = el("div", "tp-subsection");
    gapSub.append(el("h4", "tp-subsection-title", "Observed Market Gaps"));
    if (hasGaps) appendList(gapSub, section.market_gaps);
    for (const gc of section.market_gap_claims || []) {
      const item = el("div", "swot-finding-item");
      item.style.marginTop = "8px";
      item.append(el("p", "swot-finding-text", gc.claim || ""));
      if (gc.source_snippet) appendField(item, "Excerpt", gc.source_snippet);
      appendEvidenceRefs(item, gc.source_ids, { onJump: onJumpToEvidence });
      gapSub.append(item);
    }
    card.append(gapSub);
  }

  if (Array.isArray(section.unavailable_information) && section.unavailable_information.length > 0) {
    const uSub = el("div", "tp-subsection");
    appendLabeledList(uSub, "Unavailable Competitive Information", section.unavailable_information);
    card.append(uSub);
  }

  if (Array.isArray(section.canonical_source_ids) && section.canonical_source_ids.length > 0) {
    const refsSub = el("div", "tp-subsection");
    refsSub.append(el("p", "orchestration-field-label", "Attributed Canonical Sources"));
    appendEvidenceRefs(refsSub, section.canonical_source_ids, { onJump: onJumpToEvidence });
    card.append(refsSub);
  }

  if (typeof section.raw_output?.execution_metadata?.llm_calls === "object") {
    formatScore(null); // Keep dom import lean without unused-lint noise
  }

  return card;
}
