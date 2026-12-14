/** Render complete orchestration results without inferring missing agent data. */

import {
  clearChildren,
  createBadge,
  createExternalLink,
  createSourceRefChip,
  el,
  formatGrowthRate,
  formatLabel,
  formatMarketSizeValue,
  toBaseMonetaryValue,
} from "./dom.js";
import { normalizeAgentStatus } from "./state.js";

function appendList(container, values, className = "editorial-list") {
  if (!Array.isArray(values) || values.length === 0) return;
  const list = el("ul", className);
  for (const value of values) {
    if (typeof value === "string" && value.trim()) list.append(el("li", "", value));
  }
  if (list.childElementCount) container.append(list);
}

function appendField(container, label, value) {
  if (value === null || value === undefined || value === "") return;
  const row = el("div", "orchestration-field");
  row.append(el("span", "orchestration-field-label", label));
  row.append(el("span", "orchestration-field-value", Array.isArray(value) ? value.join(", ") : value));
  container.append(row);
}

function renderSources(container, sources) {
  if (!Array.isArray(sources) || sources.length === 0) return;
  const list = el("div", "orchestration-source-list");
  sources.forEach((source) => {
    if (!source || typeof source !== "object") return;
    const card = el("article", "orchestration-source-card");
    const url = source.url || source.canonical_url || "";
    const title = source.title || url || "Source";
    const sourceId = source.source_id || source.evidence_id || "";
    const heading = el("div", "orchestration-source-head");
    heading.append(createExternalLink(url, title, "source-title-link"));
    if (sourceId) heading.append(createBadge(sourceId, "neutral"));
    card.append(heading);
    const meta = [source.domain, source.category, source.reliability]
      .filter((item) => typeof item === "string" && item.trim());
    meta.push("Retrieved source · not independently verified");
    card.append(el("p", "source-meta", meta.join(" · ")));
    const snippet = source.content_snippet || source.content || source.snippet || source.claim;
    if (typeof snippet === "string" && snippet.trim()) {
      const details = document.createElement("details");
      details.className = "orchestration-source-details";
      const summary = document.createElement("summary");
      summary.textContent = "View source excerpt";
      details.append(summary, el("p", "source-snippet-preview", snippet));
      card.append(details);
    }
    list.append(card);
  });
  if (list.childElementCount) container.append(list);
}

function renderAgent1(container, output) {
  const brief = output?.idea_brief;
  if (!brief) {
    container.append(el("p", "empty-note", "Agent 1 returned no idea brief."));
    return;
  }
  const fields = el("div", "orchestration-fields");
  appendField(fields, "Problem", brief.problem);
  appendField(fields, "Solution", brief.solution);
  appendField(fields, "Industry", brief.industry);
  appendField(fields, "Business model", brief.business_model);
  appendField(fields, "Target customers", brief.target_customers);
  appendField(fields, "Geography", brief.target_geography);
  if (fields.childElementCount) container.append(fields);
  appendList(container, brief.assumptions, "editorial-list");
  appendList(container, brief.missing_information, "editorial-list editorial-list-warn");

  const research = output.research_plan;
  if (research) {
    container.append(el("h4", "orchestration-subtitle", "Research summary"));
    appendField(container, "Planned queries", Array.isArray(research.queries) ? research.queries.length : null);
    appendList(container, research.research_gaps, "editorial-list");
    appendList(container, research.assumptions_to_validate, "editorial-list editorial-list-warn");
  }
  const searchReport = output.search_report;
  if (searchReport) {
    const fields = el("div", "orchestration-fields");
    appendField(fields, "Successful queries", searchReport.successful_queries);
    appendField(fields, "Failed queries", searchReport.failed_queries);
    appendField(fields, "Unique sources", searchReport.unique_sources_count);
    if (fields.childElementCount) container.append(fields);
  }
  const metadata = output.execution_metadata;
  if (metadata?.idea_analysis_fallback_used || metadata?.query_planning_fallback_used) {
    container.append(el("p", "orchestration-fallback-note", "A fallback language model was used for part of Agent 1."));
  }
  const evidence = output.evidence_package?.categories?.flatMap((group) => group.evidence_items || []) || [];
  const sources = output.search_report?.sources || evidence;
  container.append(el("h4", "orchestration-subtitle", "Evidence and sources"));
  renderSources(container, sources);
  if (!sources.length) container.append(el("p", "empty-note", "Agent 1 returned no source records."));
}

function renderAgent2(container, output) {
  const report = output && typeof output === "object" ? output : {};
  const evidence = Array.isArray(report.evidence) ? report.evidence : [];
  const sourceMap = new Map();
  const duplicateIds = new Set();
  for (const item of evidence) {
    if (!item || typeof item.source_id !== "string" || !item.source_id) continue;
    if (sourceMap.has(item.source_id)) duplicateIds.add(item.source_id);
    else sourceMap.set(item.source_id, item);
  }
  for (const id of duplicateIds) sourceMap.delete(id);

  const reportStatus = report.status || "unavailable";
  const reportHead = el("div", "agent2-orchestration-report-head");
  reportHead.append(el("span", "orchestration-field-label", "Market analysis report"));
  reportHead.append(createBadge(
    formatLabel(reportStatus),
    reportStatus === "completed" ? "user" : reportStatus === "partial" ? "warn" : "missing",
  ));
  container.append(reportHead);
  if (reportStatus === "partial" || reportStatus === "failed") {
    container.append(el("p", "orchestration-fallback-note", `Agent 2 report status is ${formatLabel(reportStatus)}. Interpret available findings with the listed limitations.`));
  }

  const overview = report.market_overview;
  if (overview) {
    const panel = el("section", "agent2-market-panel");
    panel.append(el("h4", "orchestration-subtitle", "Market overview"));
    const fields = el("div", "orchestration-fields");
    appendField(fields, "Industry", overview.industry);
    appendField(fields, "Sub-industry", overview.sub_industry);
    appendField(fields, "Business model", overview.business_model);
    appendField(fields, "Target geography", overview.target_geography);
    appendField(fields, "Customer segments", overview.target_customer_segments);
    appendField(fields, "Overall evidence confidence", report.overall_confidence ? formatLabel(report.overall_confidence) : null);
    if (fields.childElementCount) panel.append(fields);
    if (report.overall_confidence) {
      panel.append(el("p", "agent2-market-caveat", "Confidence reflects evidence breadth and numerical consistency; it is not a guarantee of factual accuracy or commercial success."));
    }
    container.append(panel);
  }

  renderOrchestrationMarketSize(container, report.market_size, sourceMap, duplicateIds);
  renderOrchestrationMarketGrowth(container, report.market_growth, sourceMap, duplicateIds);
  renderOrchestrationCustomers(container, report.customer_analysis, sourceMap, duplicateIds);
  renderOrchestrationOpportunities(container, report.industry_opportunities, report.geographic_opportunities, sourceMap, duplicateIds);

  const execution = report.execution_metadata;
  if (execution) {
    const metadata = el("section", "agent2-market-panel");
    metadata.append(el("h4", "orchestration-subtitle", "Research execution coverage"));
    const fields = el("div", "orchestration-fields");
    appendField(fields, "Queries completed", `${execution.successful_queries ?? "—"} / ${execution.queries_executed ?? "—"}`);
    appendField(fields, "Queries planned", execution.queries_planned);
    appendField(fields, "Failed queries", execution.failed_queries);
    appendField(fields, "Retrieved results", execution.raw_results_count);
    appendField(fields, "Unique evidence records", execution.deduplicated_results_count);
    appendField(fields, "Evidence items", execution.evidence_items_count);
    appendField(fields, "Language model calls", execution.llm_calls ? Object.keys(execution.llm_calls).join(", ") : null);
    if (fields.childElementCount) metadata.append(fields);
    if (execution.llm_degraded || execution.search_degraded) {
      metadata.append(el("p", "orchestration-fallback-note", `Degraded processing: ${[
        execution.llm_degraded ? "language-model processing" : null,
        execution.search_degraded ? "web search" : null,
      ].filter(Boolean).join(" and ")}.`));
    }
    container.append(metadata);
  }

  container.append(el("h4", "orchestration-subtitle", "Market evidence and limitations"));
  if (!evidence.length) {
    container.append(el("p", "empty-note", "Agent 2 returned no market evidence records."));
  } else {
    const evidenceList = el("div", "orchestration-source-list agent2-evidence-list");
    for (const item of evidence) {
      if (item && typeof item === "object") evidenceList.append(renderOrchestrationMarketEvidence(item, duplicateIds));
    }
    container.append(evidenceList);
  }
  appendLabeledList(container, "Analysis limitations", report.limitations, "editorial-list editorial-list-warn");
}

function renderOrchestrationMarketSize(container, marketSize, sourceMap, duplicateIds) {
  if (!marketSize) return;
  const section = el("section", "agent2-market-panel");
  const heading = el("div", "agent2-market-section-head");
  heading.append(el("h4", "orchestration-subtitle", "TAM · SAM · SOM estimates"));
  if (marketSize.currency) heading.append(createBadge(`Primary currency: ${marketSize.currency}`, "neutral"));
  section.append(heading);

  const grid = el("div", "agent2-orchestration-size-grid");
  for (const [key, title] of [["tam", "Total Addressable Market"], ["sam", "Serviceable Available Market"], ["som", "Serviceable Obtainable Market"]]) {
    const estimate = marketSize[key];
    if (!estimate || typeof estimate !== "object") continue;
    const value = formatMarketSizeValue(estimate, marketSize.currency || "USD");
    const unavailable = estimate.method === "unavailable" || estimate.value === null || estimate.value === undefined || value === null;
    const card = el("article", `market-size-card agent2-size-card${unavailable ? " market-size-card-unavailable" : ""}`);
    const head = el("div", "market-size-head");
    head.append(el("span", "market-size-kicker", `${key.toUpperCase()} · ${title}`));
    head.append(createBadge(formatLabel(estimate.method || "unavailable"), estimate.method === "unavailable" ? "missing" : "accent"));
    card.append(head);
    card.append(el("p", unavailable ? "market-size-number-unavailable" : "market-size-number", unavailable ? "Unavailable" : value));

    const meta = el("div", "market-size-submeta");
    meta.append(el("span", "", `Geography: ${estimate.geography || "Not specified"}`));
    meta.append(el("span", "", `Year: ${estimate.year ?? "Not specified"}`));
    if (estimate.currency || marketSize.currency) meta.append(el("span", "", `Currency: ${estimate.currency || marketSize.currency}`));
    if (estimate.unit) meta.append(el("span", "", `Unit: ${estimate.unit}`));
    card.append(meta);
    if (unavailable) {
      card.append(el("p", "market-size-unavailable-note", estimate.unavailable_reason || "No reliable estimate is available."));
    }

    if (estimate.calculation || (Array.isArray(estimate.assumptions) && estimate.assumptions.length)) {
      const details = document.createElement("details");
      details.className = "agent2-estimate-details";
      details.append(el("summary", "", "Calculation and assumptions"));
      if (estimate.calculation) details.append(el("p", "market-size-formula", estimate.calculation));
      appendLabeledList(details, "Assumptions", estimate.assumptions, "market-size-assumptions");
      card.append(details);
    } else if (unavailable && Array.isArray(estimate.assumptions) && estimate.assumptions.length) {
      appendLabeledList(card, "Assumptions", estimate.assumptions, "market-size-assumptions");
    }
    renderMarketSourceRefs(card, estimate.source_ids, sourceMap, duplicateIds);
    grid.append(card);
  }
  if (grid.childElementCount) section.append(grid);
  renderOrchestrationMarketSizeChart(section, marketSize);
  appendLabeledList(section, "Sizing discrepancies", marketSize.discrepancies, "editorial-list editorial-list-warn");
  if (section.childElementCount > 1) container.append(section);
}

function renderOrchestrationMarketSizeChart(container, marketSize) {
  const baseCurrency = (marketSize.currency || "USD").toUpperCase();
  const candidates = ["tam", "sam", "som"].map((key) => {
    const estimate = marketSize[key];
    const currency = (estimate?.currency || baseCurrency).toUpperCase();
    return {
      label: key.toUpperCase(),
      value: currency === baseCurrency ? toBaseMonetaryValue(estimate) : null,
      formatted: formatMarketSizeValue(estimate, baseCurrency),
    };
  }).filter((item) => item.value !== null && item.value > 0 && item.formatted);
  if (candidates.length < 2) return;

  const maxValue = Math.max(...candidates.map((item) => item.value));
  const figure = el("figure", "metric-visual-card agent2-size-comparison");
  figure.setAttribute("aria-label", `Relative scale comparison of available estimates in ${baseCurrency}`);
  figure.append(el("figcaption", "metric-visual-title", `Relative scale · available estimates only (${baseCurrency})`));
  const rows = el("div", "bar-compare-list");
  for (const item of candidates) {
    const row = el("div", "bar-compare-row");
    const track = el("div", "bar-compare-track");
    const fill = el("div", "bar-compare-fill");
    fill.style.width = `${Math.max(2, Math.min(100, (item.value / maxValue) * 100)).toFixed(1)}%`;
    track.append(fill);
    row.append(el("span", "bar-compare-label", item.label), track, el("span", "bar-compare-value", item.formatted));
    rows.append(row);
  }
  figure.append(rows);
  container.append(figure);
}

function renderOrchestrationMarketGrowth(container, growth, sourceMap, duplicateIds) {
  if (!growth) return;
  const section = el("section", "agent2-market-panel");
  section.append(el("h4", "orchestration-subtitle", "Market growth and trends"));
  const grid = el("div", "agent2-growth-grid");
  for (const [label, rate, fallback] of [
    ["Projected CAGR", growth.cagr, "No sourced CAGR was available."],
    ["Historical annual growth", growth.historical_growth_rate, "No sourced historical growth figure was available."],
  ]) {
    const card = el("article", "growth-stat-card");
    const formatted = formatGrowthRate(rate);
    card.append(el("span", "growth-stat-label", label));
    card.append(el("span", "growth-stat-value", formatted ?? "Not available"));
    card.append(el("span", "growth-stat-note", formatted ? "Reported from retrieved market evidence; not independently audited." : fallback));
    if (formatted) renderMarketSourceRefs(card, growth.source_ids, sourceMap, duplicateIds);
    grid.append(card);
  }
  const period = el("article", "growth-stat-card");
  period.append(el("span", "growth-stat-label", "Forecast / reporting period"));
  period.append(el("span", "growth-stat-value", growth.forecast_period || "Not specified"));
  if (growth.source_ids?.length) renderMarketSourceRefs(period, growth.source_ids, sourceMap, duplicateIds);
  grid.append(period);
  section.append(grid);

  const trends = Array.isArray(growth.trends) ? growth.trends : [];
  if (trends.length) {
    section.append(el("h5", "agent2-market-subheading", "Market trends"));
    const trendGrid = el("div", "agent2-intelligence-grid");
    for (const trend of trends) {
      const card = el("article", "insight-card");
      card.append(el("h5", "insight-card-title", trend.trend || "Market trend"));
      card.append(el("p", "insight-card-body", trend.description || ""));
      renderMarketSourceRefs(card, trend.source_ids, sourceMap, duplicateIds);
      trendGrid.append(card);
    }
    section.append(trendGrid);
  } else {
    section.append(el("p", "empty-note", "No evidence-backed market trends were returned."));
  }
  appendLabeledList(section, "Growth discrepancies", growth.discrepancies, "editorial-list editorial-list-warn");
  container.append(section);
}

function renderOrchestrationCustomers(container, analysis, sourceMap, duplicateIds) {
  if (!analysis) return;
  const section = el("section", "agent2-market-panel");
  section.append(el("h4", "orchestration-subtitle", "Customer segments, demand, and pain points"));
  const groups = [
    ["Customer segments", analysis.primary_segments, (item) => {
      const card = el("article", "customer-item-card");
      card.append(el("h5", "customer-item-title", item.name || "Customer segment"));
      if (item.description) card.append(el("p", "customer-item-body", item.description));
      const meta = [item.geography, item.estimated_size_note].filter(Boolean).join(" · ");
      if (meta) card.append(el("p", "customer-item-meta", meta));
      renderMarketSourceRefs(card, item.source_ids, sourceMap, duplicateIds);
      return card;
    }],
    ["Demand signals", analysis.demand_signals, (item) => {
      const card = el("article", "customer-item-card");
      card.append(el("h5", "customer-item-title", item.signal || "Demand signal"));
      if (item.signal_type) card.append(createBadge(formatLabel(item.signal_type), "accent"));
      if (item.evidence_summary) card.append(el("p", "customer-item-body", item.evidence_summary));
      renderMarketSourceRefs(card, item.source_ids, sourceMap, duplicateIds);
      return card;
    }],
    ["Customer pain points", analysis.pain_points, (item) => {
      const card = el("article", "customer-item-card");
      card.append(el("h5", "customer-item-title", item.pain_point || "Pain point"));
      if (item.affected_segment) card.append(el("p", "customer-item-meta", `Affected segment: ${item.affected_segment}`));
      if (item.evidence_summary) card.append(el("p", "customer-item-body", item.evidence_summary));
      renderMarketSourceRefs(card, item.source_ids, sourceMap, duplicateIds);
      return card;
    }],
  ];
  const grid = el("div", "agent2-customer-grid");
  for (const [title, items, renderItem] of groups) {
    const column = el("section", "agent2-customer-column");
    column.append(el("h5", "agent2-market-subheading", title));
    if (Array.isArray(items) && items.length) {
      for (const item of items) if (item && typeof item === "object") column.append(renderItem(item));
    } else {
      column.append(el("p", "empty-inline", `No ${title.toLowerCase()} were identified in the returned analysis.`));
    }
    grid.append(column);
  }
  section.append(grid);
  container.append(section);
}

function renderOrchestrationOpportunities(container, industry, geographic, sourceMap, duplicateIds) {
  const hasIndustry = Array.isArray(industry) && industry.length > 0;
  const hasGeographic = Array.isArray(geographic) && geographic.length > 0;
  if (!Array.isArray(industry) && !Array.isArray(geographic)) return;
  const section = el("section", "agent2-market-panel");
  section.append(el("h4", "orchestration-subtitle", "Industry and geographic opportunities"));
  const grid = el("div", "agent2-intelligence-grid");
  if (!hasIndustry) grid.append(el("p", "empty-note", "No evidence-backed industry opportunities were returned."));
  for (const item of Array.isArray(industry) ? industry : []) {
    if (!item || typeof item !== "object") continue;
    const card = el("article", "insight-card");
    card.append(el("h5", "insight-card-title", item.title || "Industry opportunity"));
    if (item.category) card.append(createBadge(formatLabel(item.category), "accent"));
    if (item.description) card.append(el("p", "insight-card-body", item.description));
    renderMarketSourceRefs(card, item.source_ids, sourceMap, duplicateIds);
    grid.append(card);
  }
  for (const item of Array.isArray(geographic) ? geographic : []) {
    if (!item || typeof item !== "object") continue;
    const card = el("article", "insight-card");
    card.append(el("h5", "insight-card-title", item.geography || "Geographic opportunity"));
    if (item.maturity_signal) card.append(createBadge(item.maturity_signal, "user"));
    if (item.rationale) card.append(el("p", "insight-card-body", item.rationale));
    renderMarketSourceRefs(card, item.source_ids, sourceMap, duplicateIds);
    grid.append(card);
  }
  if (!hasGeographic) grid.append(el("p", "empty-note", "No evidence-backed geographic opportunities were returned."));
  section.append(grid);
  container.append(section);
}

function renderMarketSourceRefs(container, sourceIds, sourceMap, duplicateIds) {
  if (!Array.isArray(sourceIds) || sourceIds.length === 0) return;
  const refs = el("div", "source-id-row agent2-source-refs");
  refs.append(el("span", "customer-item-meta", "Evidence:"));
  for (const sourceId of sourceIds) {
    if (sourceMap.has(sourceId)) refs.append(createSourceRefChip(sourceId, "orchestration-agent2-source-"));
    else refs.append(createBadge(duplicateIds.has(sourceId) ? `${sourceId} · duplicate` : `${sourceId} · unresolved`, "missing"));
  }
  container.append(refs);
}

function renderOrchestrationMarketEvidence(item, duplicateIds) {
  const card = el("article", "orchestration-source-card agent2-market-evidence-card");
  if (item.source_id && !duplicateIds.has(item.source_id)) {
    card.id = `orchestration-agent2-source-${encodeURIComponent(item.source_id)}`;
  }
  const head = el("div", "orchestration-source-head");
  head.append(createExternalLink(item.url, item.title || item.url || "Market evidence source", "source-title-link"));
  if (item.source_id) head.append(createBadge(item.source_id, duplicateIds.has(item.source_id) ? "missing" : "neutral"));
  card.append(head);
  if (item.claim) card.append(el("p", "agent2-evidence-claim", `Retrieved claim · ${item.claim}`));
  const evidenceMeta = [item.evidence_type, item.reliability].filter(Boolean).map(formatLabel);
  if (evidenceMeta.length) card.append(el("p", "source-meta", evidenceMeta.join(" · ")));
  if (item.reliability_note) card.append(el("p", "reliability-note-text", item.reliability_note));

  const facts = Array.isArray(item.numeric_facts) ? item.numeric_facts : [];
  if (facts.length) {
    const factDetails = document.createElement("details");
    factDetails.className = "agent2-evidence-details";
    factDetails.append(el("summary", "", `Inspect ${facts.length} extracted numeric fact${facts.length === 1 ? "" : "s"}`));
    for (const fact of facts) {
      const factCard = el("div", "agent2-numeric-fact");
      factCard.append(el("p", "", `${formatLabel(fact.metric_type || "metric")}: ${fact.value}${fact.unit === "percent" ? "%" : fact.unit ? ` ${fact.unit}` : ""}`));
      const meta = [fact.currency, fact.geography, fact.year, fact.forecast_period].filter((value) => value !== null && value !== undefined && value !== "");
      if (meta.length) factCard.append(el("p", "source-meta", meta.join(" · ")));
      if (fact.raw_excerpt) factCard.append(el("blockquote", "", fact.raw_excerpt));
      factDetails.append(factCard);
    }
    card.append(factDetails);
  }

  const detail = document.createElement("details");
  detail.className = "agent2-evidence-details";
  detail.append(el("summary", "", "Source metadata"));
  const fields = el("div", "orchestration-fields");
  appendField(fields, "Publisher", item.publisher || "Not identified");
  appendField(fields, "Published date", item.published_date);
  appendField(fields, "Geography", item.geography);
  appendField(fields, "Currency", item.currency);
  appendField(fields, "Unit", item.unit);
  appendField(fields, "Reporting period", item.reporting_period);
  appendField(fields, "Matched queries", item.matched_queries);
  appendField(fields, "Matched categories", (item.matched_categories || []).map(formatLabel));
  if (typeof item.relevance_score === "number") appendField(fields, "Search relevance score", item.relevance_score);
  detail.append(fields);
  card.append(detail);
  return card;
}

function normalizeCompetitorDomain(competitor) {
  const candidate = competitor?.domain || competitor?.url;
  if (typeof candidate !== "string" || !candidate.trim()) return "";
  try {
    const hasScheme = /^[a-z][a-z\d+.-]*:\/\//i.test(candidate);
    const url = new URL(hasScheme ? candidate : `https://${candidate}`);
    return url.hostname.toLowerCase().replace(/^www\./, "");
  } catch {
    return "";
  }
}

function normalizeSourceIdentity(value) {
  if (typeof value !== "string" || !value.trim()) return "";
  try {
    const url = new URL(value.trim());
    return url.href;
  } catch {
    return value.trim();
  }
}

function uniqueValues(values) {
  const result = [];
  const seen = new Set();
  for (const value of values) {
    if (typeof value !== "string" || !value.trim()) continue;
    const normalized = value.trim().toLowerCase();
    if (seen.has(normalized)) continue;
    seen.add(normalized);
    result.push(value.trim());
  }
  return result;
}

function uniqueSourceUrls(values) {
  const seen = new Set();
  return values.filter((value) => {
    const key = normalizeSourceIdentity(value);
    if (!key || seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function isStructuredCompetitorProfile(record) {
  if (!record || typeof record !== "object") return false;
  return (
    (Array.isArray(record.claims) && record.claims.length > 0) ||
    (Array.isArray(record.source_ids) && record.source_ids.length > 0) ||
    typeof record.competitor_type === "string" ||
    typeof record.official_url === "string" ||
    typeof record.evidence_quality === "string"
  );
}

function mergeCompetitorRecords(records) {
  const merged = new Map();
  records.forEach((record, index) => {
    if (!record || typeof record !== "object") return;
    const structured = isStructuredCompetitorProfile(record);
    const domain = normalizeCompetitorDomain(record);
    const name = typeof record.name === "string" ? record.name.trim() : "";
    const normalizedName = name.toLowerCase().replace(/\s+/g, " ");
    // Structured profiles store an evidence-source domain (shared across distinct companies
    // cited from the same publisher), so identity must include the company name.
    // Legacy records use domain (when present) to merge case/www duplicates of one competitor.
    const identity = structured
      ? normalizedName
        ? `structured:${normalizedName}`
        : `structured-anon:${index}`
      : domain
        ? `domain:${domain}`
        : normalizedName
          ? `name:${normalizedName}`
          : `anonymous:${index}`;

    const existing = merged.get(identity);
    if (!existing) {
      merged.set(identity, {
        ...record,
        source_urls: uniqueSourceUrls(
          Array.isArray(record.source_urls) ? record.source_urls : [],
        ),
        offerings: Array.isArray(record.offerings)
          ? uniqueValues(record.offerings)
          : record.offerings,
        strengths: Array.isArray(record.strengths)
          ? uniqueValues(record.strengths)
          : record.strengths,
        weaknesses: Array.isArray(record.weaknesses)
          ? uniqueValues(record.weaknesses)
          : record.weaknesses,
      });
      return;
    }

    for (const field of ["name", "description"]) {
      const values = uniqueValues([existing[field], record[field]]);
      if (values.length) existing[field] = values.join(" · ");
    }
    for (const field of ["offerings", "strengths", "weaknesses", "source_urls"]) {
      const previous = Array.isArray(existing[field]) ? existing[field] : [existing[field]];
      const incoming = Array.isArray(record[field]) ? record[field] : [record[field]];
      const values = [...previous, ...incoming].filter(
        (value) => typeof value === "string" && value.trim(),
      );
      if (field === "source_urls") {
        existing[field] = uniqueSourceUrls(values);
      } else {
        existing[field] = uniqueValues(values);
      }
    }
    if (!existing.url && record.url) existing.url = record.url;
    if (!existing.domain && record.domain) existing.domain = record.domain;
    if (!existing.official_url && record.official_url) existing.official_url = record.official_url;
  });
  return [...merged.values()];
}

function renderAgent3(container, output) {
  const report = output && typeof output === "object" ? output : {};
  const searchStatus = typeof report.search_status === "string" && report.search_status
    ? report.search_status
    : "unknown";
  const competitors = mergeCompetitorRecords(
    Array.isArray(report.competitors) ? report.competitors : [],
  );
  const sources = Array.isArray(report.sources) ? report.sources : [];
  const sourceMap = new Map();
  const duplicateSourceIds = new Set();
  for (const source of sources) {
    if (!source || typeof source.source_id !== "string" || !source.source_id) continue;
    if (sourceMap.has(source.source_id)) duplicateSourceIds.add(source.source_id);
    else sourceMap.set(source.source_id, source);
  }
  for (const sourceId of duplicateSourceIds) sourceMap.delete(sourceId);
  const sourceDomIds = new Map();
  sources.forEach((source, index) => {
    if (source && typeof source.source_id === "string" && !duplicateSourceIds.has(source.source_id)) {
      sourceDomIds.set(source.source_id, `agent3-evidence-${index}`);
    }
  });

  const reportHeading = el("div", "agent3-evidence-heading");
  reportHeading.append(el("span", "orchestration-field-label", "Competitor evidence"));
  reportHeading.append(createBadge(
    `Evidence: ${formatLabel(report.evidence_status || "insufficient")}`,
    report.evidence_status === "source_attributed" ? "user" :
      report.evidence_status === "insufficient" || report.evidence_status === "degraded" ? "missing" : "warn",
  ));
  if (searchStatus !== "unknown") {
    reportHeading.append(createBadge(
      `Search: ${formatLabel(searchStatus)}`,
      searchStatus === "succeeded" ? "user" : searchStatus === "partial" ? "warn" : "missing",
    ));
  }
  container.append(reportHeading);

  if (searchStatus === "failed") {
    container.append(
      el(
        "p",
        "orchestration-error-list",
        "Competitor search failed. No conclusion about the competitive landscape can be drawn.",
      ),
    );
  } else if (searchStatus === "partial") {
    container.append(
      el(
        "p",
        "orchestration-fallback-note",
        "Competitor search coverage was partial. Available profiles are limited to retrieved results and may omit relevant alternatives.",
      ),
    );
  }

  if (report.summary) container.append(el("p", "agent3-report-summary", report.summary));

  if (!competitors.length) {
    const emptyMessage = searchStatus === "failed"
      ? "No competitor result is available because the search stage failed. Treat profile-level competitor conclusions as insufficient, regardless of workflow execution status."
      : "No competitor profiles met the evidence requirements. Treat profile-level competitor conclusions as insufficient, regardless of workflow execution status.";
    container.append(el("p", "agent3-insufficient-note", emptyMessage));
  }

  for (const [index, competitor] of competitors.entries()) {
    if (!competitor || typeof competitor !== "object") continue;
    if (isStructuredCompetitorProfile(competitor)) {
      container.append(
        renderCompetitorProfile(competitor, index, sourceMap, sourceDomIds, duplicateSourceIds),
      );
    } else {
      container.append(renderLegacyCompetitorProfile(competitor));
    }
  }

  renderAgent3Claims(container, "Market gap evidence", report.market_gap_claims, sourceMap, sourceDomIds, duplicateSourceIds);
  appendLabeledList(container, "Market gap summary", report.gap_analysis, "editorial-list");
  appendLabeledList(container, "Unavailable report information", report.unavailable_information, "editorial-list editorial-list-warn");
  appendField(container, "Unsupported claims omitted", report.unsupported_claims_count);
  appendLabeledList(container, "Research issues", report.errors, "editorial-list editorial-list-warn");

  if (Array.isArray(report.search_queries_used) && report.search_queries_used.length) {
    const queries = document.createElement("details");
    queries.className = "agent3-collapsible";
    queries.append(el("summary", "", "Research queries used"));
    appendList(queries, report.search_queries_used, "editorial-list");
    container.append(queries);
  }

  if (sources.length) {
    const evidenceSection = document.createElement("section");
    evidenceSection.className = "agent3-evidence-panel";
    if (typeof evidenceSection.setAttribute === "function") {
      evidenceSection.setAttribute("aria-label", "Competitor evidence sources");
    }
    evidenceSection.append(el("h4", "orchestration-subtitle", "Retrieved evidence sources"));
    evidenceSection.append(el("p", "agent3-evidence-disclaimer", "Source excerpts reproduce retrieved text; they are not independent factual verification."));
    for (const [index, source] of sources.entries()) {
      if (source && typeof source === "object") evidenceSection.append(renderAgent3Source(source, index, duplicateSourceIds));
    }
    container.append(evidenceSection);
  }
}

function renderLegacyCompetitorProfile(competitor) {
  const card = el("article", "orchestration-detail-card");
  card.append(el("h4", "orchestration-subtitle", competitor.name || "Competitor profile"));
  if (competitor.url) {
    const website = el("p", "orchestration-website");
    website.append(el("span", "orchestration-field-label", "Competitor website (not supporting evidence): "));
    website.append(createExternalLink(competitor.url, competitor.url));
    card.append(website);
  }
  appendField(card, "Domain", competitor.domain);
  appendField(card, "Description", competitor.description);
  appendField(card, "Offerings", competitor.offerings);
  appendField(card, "Strengths", competitor.strengths);
  appendField(card, "Weaknesses", competitor.weaknesses);
  const sourceUrls = Array.isArray(competitor.source_urls) ? competitor.source_urls : [];
  if (sourceUrls.length) {
    card.append(el("h5", "orchestration-subtitle", "Supporting sources from retrieved evidence"));
    renderSources(card, sourceUrls.map((url) => ({ url, title: url })));
  } else {
    card.append(
      el(
        "p",
        "orchestration-fallback-note",
        "No supporting URL matched retrieved evidence. Treat this profile as an unverified lead.",
      ),
    );
  }
  return card;
}

function renderCompetitorProfile(profile, index, sourceMap, sourceDomIds, duplicateSourceIds) {
  const card = el("article", "orchestration-detail-card agent3-competitor-card");
  const heading = el("div", "agent3-profile-heading");
  heading.append(el("h4", "agent3-competitor-name", profile.name || `Competitor ${index + 1}`));
  const type = ["direct", "indirect", "substitute", "unknown"].includes(profile.competitor_type)
    ? profile.competitor_type : "unknown";
  heading.append(createBadge(formatLabel(type), type === "unknown" ? "neutral" : "accent"));
  card.append(heading);

  if (profile.classification_basis) {
    card.append(el("p", "agent3-inference-label", "Analytical inference · competitor classification"));
    card.append(el("p", "agent3-inference-basis", profile.classification_basis));
  }
  if (profile.evidence_quality) {
    appendField(card, "Profile evidence quality", formatLabel(profile.evidence_quality));
  }

  if (profile.official_url) {
    const official = el("div", "agent3-official-url");
    official.append(el("span", "orchestration-field-label", "Source-attributed official website"));
    official.append(createExternalLink(profile.official_url, profile.official_url, "source-url"));
    official.append(el("p", "agent3-evidence-disclaimer", "The retrieved source attributes this URL to the competitor; website ownership was not independently verified."));
    card.append(official);
  }
  if (profile.url) {
    const representative = el("div", "agent3-representative-source");
    representative.append(el("span", "orchestration-field-label", "Representative evidence source"));
    representative.append(createExternalLink(profile.url, profile.url, "source-url"));
    if (profile.domain) representative.append(el("span", "agent3-source-domain", `Evidence source domain: ${profile.domain}`));
    card.append(representative);
  }

  renderAgent3Claims(card, "Profile claims", profile.claims, sourceMap, sourceDomIds, duplicateSourceIds);
  appendLabeledList(card, "Unavailable profile fields", profile.unavailable_fields, "editorial-list editorial-list-warn");
  return card;
}

function appendLabeledList(container, label, values, className) {
  if (!Array.isArray(values) || values.length === 0) return;
  const list = el("div", "agent3-labeled-list");
  list.append(el("p", "orchestration-field-label", label));
  appendList(list, values, className);
  if (list.childElementCount > 1) container.append(list);
}

function renderAgent3Claims(container, heading, claims, sourceMap, sourceDomIds, duplicateSourceIds) {
  if (!Array.isArray(claims) || claims.length === 0) return;
  const section = el("section", "agent3-claims-section");
  section.setAttribute("aria-label", heading);
  section.append(el("h5", "agent3-claims-heading", heading));
  for (const claim of claims) {
    if (!claim || typeof claim !== "object") continue;
    const card = el("article", `agent3-claim-card ${claim.claim_type === "inference" ? "agent3-claim-inference" : "agent3-claim-sourced"}`);
    const fieldName = formatLabel(claim.field || "claim");
    const isInference = claim.claim_type === "inference";
    card.append(el("div", "agent3-claim-label", `${fieldName} · ${isInference ? "Analytical inference" : "Source-attributed"}`));
    if (claim.text) card.append(el("p", isInference ? "agent3-claim-text" : "agent3-claim-excerpt-text", claim.text));
    if (isInference && claim.inference_basis) {
      card.append(el("p", "agent3-inference-label", "Evidence basis"));
      card.append(el("p", "agent3-inference-basis", claim.inference_basis));
    }

    const citedIds = Array.isArray(claim.source_ids) ? claim.source_ids : [];
    const citationList = el("div", "agent3-source-refs");
    citationList.append(el("span", "orchestration-field-label", "Source IDs"));
    for (const sourceId of citedIds) {
      const anchorId = sourceDomIds.get(sourceId);
      if (anchorId) {
        const link = el("a", "source-ref-chip", sourceId);
        link.href = `#${anchorId}`;
        link.title = `Jump to retrieved source ${sourceId}`;
        citationList.append(link);
      } else {
        citationList.append(createBadge(duplicateSourceIds.has(sourceId) ? `${sourceId} · duplicate ID` : `${sourceId} · unavailable`, "missing"));
      }
    }
    if (citedIds.length) card.append(citationList);

    const excerpts = Array.isArray(claim.source_excerpts) ? claim.source_excerpts : [];
    for (const citation of excerpts) {
      if (!citation || typeof citation !== "object") continue;
      const source = sourceMap.get(citation.source_id);
      const exactMatch = source && typeof source.text === "string" && citation.excerpt === source.text;
      const details = document.createElement("details");
      details.className = "agent3-exact-excerpt";
      const summary = document.createElement("summary");
      summary.textContent = exactMatch ? `View exact source excerpt · ${citation.source_id}` : `Unavailable or mismatched excerpt · ${citation.source_id || "unknown source"}`;
      details.append(summary);
      if (exactMatch) details.append(el("blockquote", "", citation.excerpt));
      else details.append(el("p", "agent3-unresolved-note", "This citation did not resolve to an identical excerpt in the report source collection."));
      card.append(details);
    }
    section.append(card);
  }
  if (section.childElementCount) container.append(section);
}

function renderAgent3Source(source, index, duplicateSourceIds) {
  const card = el("article", "orchestration-source-card agent3-source-card");
  const isDuplicate = duplicateSourceIds.has(source.source_id);
  if (!isDuplicate && source.source_id) card.id = `agent3-evidence-${index}`;
  const heading = el("div", "orchestration-source-head");
  heading.append(createExternalLink(source.url, source.title || source.url || "Retrieved source", "source-title-link"));
  if (source.source_id) heading.append(createBadge(source.source_id, isDuplicate ? "missing" : "neutral"));
  card.append(heading);

  const metadata = [];
  if (source.category) metadata.push(`Category: ${source.category}`);
  if (source.query) metadata.push(`First query: ${source.query}`);
  if (Array.isArray(source.occurrences)) {
    for (const occurrence of source.occurrences) {
      const label = [occurrence?.category, occurrence?.query].filter(Boolean).join(" · ");
      if (label) metadata.push(`Occurrence: ${label}`);
    }
  }
  if (metadata.length) card.append(el("p", "source-meta", metadata.join(" · ")));

  const details = document.createElement("details");
  details.className = "orchestration-source-details agent3-source-text";
  details.append(el("summary", "", "View retrieved source text"));
  details.append(el("p", "source-snippet-preview", typeof source.text === "string" ? source.text : "No source text was returned."));
  card.append(details);
  return card;
}

function renderAgentSection(root, name, result, renderer) {
  const status = normalizeAgentStatus(result?.status);
  const card = el("section", "orchestration-agent-result");
  const header = el("div", "orchestration-agent-result-head");
  header.append(el("h3", "", `Agent ${name.slice(-1)}`));
  header.append(createBadge(formatLabel(status), `status-${status}`));
  card.append(header);
  if (result?.output) renderer(card, result.output);
  else if (status === "skipped") card.append(el("p", "empty-note", "Skipped because a required upstream agent did not complete."));
  else if (status === "failed") card.append(el("p", "empty-note", "This agent did not return an output."));
  else if (status === "running") card.append(el("p", "empty-note", "This agent is currently running."));
  else if (name === "agent2" && status === "succeeded") card.append(el("p", "empty-note", "Agent 2 execution succeeded, but no market-analysis report was returned."));
  else card.append(el("p", "empty-note", "No result is available for this agent yet."));
  const errors = Array.isArray(result?.errors) ? result.errors : [];
  if (errors.length) {
    const box = el("div", "orchestration-error-list");
    for (const error of errors) {
      if (error?.message) box.append(el("p", "", error.message));
    }
    if (box.childElementCount) card.append(box);
  }
  root.append(card);
}

export function renderOrchestrationResults(
  response,
  { loading = false, requestError = null, currentRunId = "" } = {},
) {
  const root = document.querySelector("#orchestration-results");
  const overall = document.querySelector("#orchestration-overall-status");
  const runId = document.querySelector("#orchestration-run-id");
  const notice = document.querySelector("#orchestration-notice");
  if (!root) return;
  clearChildren(root);
  if (overall) {
    const status = loading ? "running" : response?.overall_status || (requestError ? "failed" : "not_started");
    overall.textContent = `WORKFLOW: ${formatLabel(status).toUpperCase()}`;
    overall.className = `status-pill status-pill-${status}`;
  }
  if (runId) runId.textContent = response?.run_id || currentRunId || "";
  if (notice) {
    notice.textContent = loading
      ? "Running the three agents in sequence. Individual outputs and statuses will appear when the server returns the aggregate response."
      : requestError || "";
    notice.hidden = !notice.textContent;
  }
  if (loading || requestError) return;
  if (!response) return;
  const renderers = { agent1: renderAgent1, agent2: renderAgent2, agent3: renderAgent3 };
  for (const name of ["agent1", "agent2", "agent3"]) {
    renderAgentSection(root, name, response[name], renderers[name]);
  }
}
