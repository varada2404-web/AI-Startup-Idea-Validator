/**
 * Modular DOM renderers for PitchCheck Agent 2 (Market Opportunity Analysis)
 * and Section F (Your Startup Validation Report — Combined Summary).
 * Strictly renders actual API response fields via safe textContent DOM construction.
 * Never fabricates numbers, never renders null as zero, never injects raw HTML.
 */

import {
  AGENT2_PIPELINE_STEPS,
  AGENT_STATUS_LABELS,
  METHOD_LABELS,
  RELIABILITY_LABELS,
} from "./config.js";
import {
  appendDefinition,
  clearChildren,
  createBadge,
  createExternalLink,
  createSourceRefChip,
  el,
  formatGrowthRate,
  formatLabel,
  formatMarketSizeValue,
  formatScore,
  toBaseMonetaryValue,
} from "./dom.js";

const MARKET_SIZE_DEFINITIONS = Object.freeze({
  TAM: "Total demand if every potential customer in the broader market adopted the category.",
  SAM: "The segment of the total market reachable within your target geography and product scope.",
  SOM: "The realistic near-term share of the serviceable market a new entrant can capture.",
});

function reliabilityVariant(reliability) {
  switch (reliability) {
    case "official_statistics":
      return "user";
    case "industry_report":
      return "model";
    case "secondary_research":
      return "neutral";
    case "customer_signal":
      return "accent";
    default:
      return "warn";
  }
}

function methodVariant(method) {
  if (method === "bottom_up") return "user";
  if (method === "top_down") return "model";
  return "warn";
}

function confidenceVariant(level) {
  if (level === "high") return "completed";
  if (level === "medium") return "partial";
  return "failed";
}

function renderSourceChips(sourceIds) {
  const row = el("div", "source-id-row");
  const ids = Array.isArray(sourceIds) ? sourceIds.filter(Boolean) : [];
  if (ids.length === 0) {
    row.append(el("span", "customer-item-meta", "No cited source references"));
    return row;
  }
  row.append(
    el("span", "customer-item-meta", "Sources:"),
    ...ids.map((sid) => createSourceRefChip(sid)),
  );
  return row;
}

export function renderAgent2PipelineSteps(stageList, state = "not_started", response = null) {
  if (!stageList) return;
  clearChildren(stageList);

  const meta = response?.execution_metadata || null;
  const llmCalls = meta?.llm_calls || {};

  const items = AGENT2_PIPELINE_STEPS.map((step, index) => {
    let stepStatus = "pending";
    let detail = step.detail;

    if (state === "running") {
      stepStatus = "running";
    } else if (state === "failed" && !meta) {
      stepStatus = "failed";
    } else if (meta) {
      if (step.id === "market_identification") {
        const call = llmCalls.market_identification;
        stepStatus = call ? "completed" : "partial";
        detail = call
          ? "Identified market vertical, business model, and target segments."
          : "Used deterministic fallback classification.";
      } else if (step.id === "market_query_planning") {
        const call = llmCalls.query_planning;
        stepStatus = call ? "completed" : "partial";
        detail = `Planned ${meta.queries_planned} market research queries.`;
      } else if (step.id === "independent_search") {
        detail = `${meta.successful_queries}/${meta.queries_executed} queries succeeded · ${meta.deduplicated_results_count} unique sources retrieved.`;
        if (meta.successful_queries === 0 && meta.failed_queries > 0) {
          stepStatus = "failed";
        } else if (meta.failed_queries > 0) {
          stepStatus = "partial";
        } else {
          stepStatus = "completed";
        }
      } else if (step.id === "deterministic_sizing") {
        const tamVal = formatMarketSizeValue(response?.market_size?.tam, response?.market_size?.currency);
        const samVal = formatMarketSizeValue(response?.market_size?.sam, response?.market_size?.currency);
        stepStatus = tamVal ? "completed" : "partial";
        detail = tamVal
          ? `Extracted ${meta.evidence_items_count} sources · TAM ${tamVal}${samVal ? ` · SAM ${samVal}` : " · SAM unavailable"}.`
          : `Reviewed ${meta.evidence_items_count} sources · Insufficient numeric inputs to compute TAM/SAM/SOM.`;
      } else if (step.id === "evidence_synthesis") {
        const call = llmCalls.evidence_analysis;
        if (meta.evidence_items_count === 0) {
          stepStatus = "failed";
          detail = "Skipped synthesis because zero external sources were retrieved.";
        } else if (call) {
          stepStatus = "completed";
          detail = "Synthesized customer demand, trends, opportunities, and limitations from cited sources.";
        } else {
          stepStatus = "partial";
          detail = "Narrative synthesis unavailable; retrieved sources and calculations preserved.";
        }
      }
    }

    const row = el("li", `pipeline-stage status-${stepStatus}`);
    row.append(
      el("span", "stage-index", String(index + 1).padStart(2, "0")),
      (() => {
        const content = el("span", "stage-content");
        content.append(
          el("span", "stage-label", step.label),
          el("span", "stage-detail", detail),
        );
        return content;
      })(),
      el("span", "stage-state", stepStatus === "pending" ? "Waiting" : formatLabel(stepStatus)),
    );
    return row;
  });

  stageList.append(...items);
}

function renderMarketOverview(container, metaChip, confidenceBadge, overview, confidence, meta) {
  clearChildren(container);
  if (metaChip) {
    const count = meta?.evidence_items_count ?? 0;
    metaChip.textContent = `${count} independent ${count === 1 ? "source" : "sources"}`;
  }

  const level = confidence || "low";
  if (confidenceBadge) {
    confidenceBadge.textContent = `CONFIDENCE: ${String(level).toUpperCase()}`;
    confidenceBadge.className = `status-pill status-pill-${confidenceVariant(level)}`;
  }

  if (!overview) {
    container.append(el("p", "empty-note", "No market overview was returned by Market Analysis."));
    return;
  }

  const addLine = (label, value, badge = "", variant = "neutral") => {
    const row = el("div", "brief-line");
    row.append(el("span", "brief-label", label));
    const val = el("p", "brief-value", value || "Not specified");
    if (badge) {
      val.append(document.createTextNode(" "), createBadge(badge, variant));
    }
    row.append(val);
    container.append(row);
  };

  addLine("Industry", overview.industry, "Market Analysis", "model");
  addLine("Sub-Industry", overview.sub_industry);
  addLine("Business Model", overview.business_model);

  const geoRow = el("div", "brief-line");
  geoRow.append(el("span", "brief-label", "Target Geography"));
  const geoChips = el("div", "keyword-list");
  const geos = Array.isArray(overview.target_geography) ? overview.target_geography : [];
  if (geos.length > 0) {
    geoChips.append(...geos.map((g) => el("span", "keyword-chip", g)));
  } else {
    geoChips.append(el("span", "empty-inline", "Not specified"));
  }
  geoRow.append(geoChips);
  container.append(geoRow);

  const segRow = el("div", "brief-line");
  segRow.append(el("span", "brief-label", "Target Customer"));
  const segChips = el("div", "keyword-list");
  const segs = Array.isArray(overview.target_customer_segments)
    ? overview.target_customer_segments
    : [];
  if (segs.length > 0) {
    segChips.append(...segs.map((s) => el("span", "keyword-chip", s)));
  } else {
    segChips.append(el("span", "empty-inline", "No customer segments listed."));
  }
  segRow.append(segChips);
  container.append(segRow);

  addLine(
    "Overall Confidence",
    `${formatLabel(level)} — reflects source breadth and numerical consistency, not a guarantee of factual accuracy or commercial success.`,
    formatLabel(level),
    level === "high" ? "user" : level === "medium" ? "warn" : "missing",
  );
}

function buildMarketSizeCard(code, title, estimate, fallbackCurrency) {
  const formattedVal = formatMarketSizeValue(estimate, fallbackCurrency);
  const isAvailable = formattedVal !== null;
  const card = el(
    "article",
    `market-size-card${isAvailable ? "" : " market-size-card-unavailable"}`,
  );

  const head = el("div", "market-size-head");
  head.append(
    el("span", "market-size-kicker", `${code} — ${title}`),
    createBadge(
      METHOD_LABELS[estimate?.method] || formatLabel(estimate?.method || "unavailable"),
      methodVariant(estimate?.method),
    ),
  );
  card.append(head);

  if (MARKET_SIZE_DEFINITIONS[code]) {
    card.append(el("p", "market-size-definition", MARKET_SIZE_DEFINITIONS[code]));
  }

  if (isAvailable) {
    card.append(el("p", "market-size-number", formattedVal));
  } else {
    card.append(
      el("p", "market-size-number-unavailable", "Insufficient evidence to calculate."),
    );
  }

  const submeta = el("div", "market-size-submeta");
  submeta.append(
    el("span", "", `Geography: ${estimate?.geography || "Unspecified"}`),
    el("span", "", `Currency: ${(estimate?.currency || fallbackCurrency || "USD").toUpperCase()}`),
    el("span", "", `Unit: ${estimate?.unit || "N/A"}`),
    el("span", "", `Year: ${estimate?.year ?? "Not specified"}`),
  );
  card.append(submeta);

  if (isAvailable && estimate?.calculation) {
    card.append(el("p", "market-size-formula", estimate.calculation));
  } else if (!isAvailable) {
    card.append(
      el(
        "p",
        "market-size-unavailable-note",
        estimate?.unavailable_reason ||
          "Insufficient sourced quantitative inputs to compute this estimate reliably.",
      ),
    );
  }

  const assumptions = Array.isArray(estimate?.assumptions) ? estimate.assumptions : [];
  if (assumptions.length > 0) {
    const ul = el("ul", "market-size-assumptions");
    ul.append(...assumptions.map((a) => el("li", "", a)));
    card.append(ul);
  }

  card.append(renderSourceChips(estimate?.source_ids));
  return card;
}

function renderMarketSizeChart(chartContainer, marketSize) {
  clearChildren(chartContainer);
  if (!marketSize) {
    chartContainer.hidden = true;
    return;
  }

  const baseCurr = (marketSize.currency || "USD").toUpperCase();
  const candidates = [
    ["TAM", marketSize.tam],
    ["SAM", marketSize.sam],
    ["SOM", marketSize.som],
  ]
    .map(([label, est]) => {
      const curr = (est?.currency || baseCurr).toUpperCase();
      const baseValue = curr === baseCurr ? toBaseMonetaryValue(est) : null;
      const formatted = formatMarketSizeValue(est, baseCurr);
      return { label, baseValue, formatted };
    })
    .filter((item) => item.baseValue !== null && item.baseValue > 0 && item.formatted);

  if (candidates.length < 2) {
    chartContainer.hidden = true;
    return;
  }

  const maxVal = Math.max(...candidates.map((c) => c.baseValue));
  chartContainer.append(
    el(
      "p",
      "metric-visual-title",
      `Relative Scale Comparison (${baseCurr} · Available Estimates Only)`,
    ),
  );

  const list = el("div", "bar-compare-list");
  for (const item of candidates) {
    const row = el("div", "bar-compare-row");
    const pct = Math.max(2, Math.min(100, (item.baseValue / maxVal) * 100));
    const track = el("div", "bar-compare-track");
    const fill = el("div", "bar-compare-fill");
    fill.style.width = `${pct.toFixed(1)}%`;
    track.append(fill);

    row.append(
      el("span", "bar-compare-label", item.label),
      track,
      el("span", "bar-compare-value", item.formatted),
    );
    list.append(row);
  }
  chartContainer.append(list);
  chartContainer.hidden = false;
}

function renderTamSamSom(grid, currencyChip, discrepanciesBox, chartContainer, marketSize) {
  clearChildren(grid);
  clearChildren(discrepanciesBox);

  const currency = (marketSize?.currency || "USD").toUpperCase();
  if (currencyChip) {
    currencyChip.textContent = `Currency: ${currency}`;
  }

  const discrepancies = Array.isArray(marketSize?.discrepancies) ? marketSize.discrepancies : [];
  if (discrepancies.length > 0) {
    const box = el("div", "partial-error-box");
    box.append(el("p", "partial-error-title", "Source Discrepancies Detected:"));
    const ul = el("ul", "editorial-list editorial-list-warn");
    ul.append(...discrepancies.map((d) => el("li", "", d)));
    box.append(ul);
    discrepanciesBox.append(box);
    discrepanciesBox.hidden = false;
  } else {
    discrepanciesBox.hidden = true;
  }

  grid.append(
    buildMarketSizeCard("TAM", "Total Addressable Market", marketSize?.tam, currency),
    buildMarketSizeCard("SAM", "Serviceable Available Market", marketSize?.sam, currency),
    buildMarketSizeCard("SOM", "Serviceable Obtainable Market", marketSize?.som, currency),
  );

  renderMarketSizeChart(chartContainer, marketSize);
}

function renderMarketGrowth(metricsContainer, discrepanciesBox, growth) {
  clearChildren(metricsContainer);
  clearChildren(discrepanciesBox);

  const cagrStr = formatGrowthRate(growth?.cagr);
  const histStr = formatGrowthRate(growth?.historical_growth_rate);
  const forecast = growth?.forecast_period || null;

  const statCards = [
    {
      label: "Projected Growth (CAGR)",
      value: cagrStr ?? "Not available",
      note: cagrStr
        ? "Supported by retrieved market sources."
        : "No CAGR figure was found in retrieved sources.",
      sources: cagrStr ? growth?.source_ids : [],
    },
    {
      label: "Historical Growth Rate",
      value: histStr ?? "Not available",
      note: histStr
        ? "Sourced historical annual growth figure."
        : "No historical growth figure was found in retrieved sources.",
      sources: histStr ? growth?.source_ids : [],
    },
    {
      label: "Forecast / Reporting Period",
      value: forecast ?? "Not specified",
      note: forecast
        ? "Horizon cited alongside the reported growth figure."
        : "No forecast horizon was specified in retrieved sources.",
      sources: growth?.source_ids || [],
    },
  ];

  for (const stat of statCards) {
    const card = el("article", "growth-stat-card");
    card.append(
      el("span", "growth-stat-label", stat.label),
      el("span", "growth-stat-value", stat.value),
      el("span", "growth-stat-note", stat.note),
    );
    if (Array.isArray(stat.sources) && stat.sources.length > 0) {
      card.append(renderSourceChips(stat.sources));
    }
    metricsContainer.append(card);
  }

  const discrepancies = Array.isArray(growth?.discrepancies) ? growth.discrepancies : [];
  if (discrepancies.length > 0) {
    const box = el("div", "partial-error-box");
    box.append(el("p", "partial-error-title", "Conflicting Growth Estimates Across Sources:"));
    const ul = el("ul", "editorial-list editorial-list-warn");
    ul.append(...discrepancies.map((d) => el("li", "", d)));
    box.append(ul);
    discrepanciesBox.append(box);
    discrepanciesBox.hidden = false;
  } else {
    discrepanciesBox.hidden = true;
  }
}

function renderCustomerAnalysis(container, analysis) {
  clearChildren(container);

  const segments = Array.isArray(analysis?.primary_segments) ? analysis.primary_segments : [];
  const demandSignals = Array.isArray(analysis?.demand_signals) ? analysis.demand_signals : [];
  const painPoints = Array.isArray(analysis?.pain_points) ? analysis.pain_points : [];

  const buildColumn = (title, badgeText, items, renderItem, emptyText) => {
    const col = el("div", "customer-column");
    const head = el("div", "customer-column-head");
    head.append(el("h4", "", title), createBadge(badgeText, "model"));
    col.append(head);

    if (items.length === 0) {
      col.append(el("p", "empty-inline", emptyText));
    } else {
      for (const item of items) {
        col.append(renderItem(item));
      }
    }
    return col;
  };

  const segmentsCol = buildColumn(
    "Customer Segments",
    `${segments.length} identified`,
    segments,
    (seg) => {
      const card = el("article", "customer-item-card");
      card.append(el("h5", "customer-item-title", seg.name));
      card.append(el("p", "customer-item-body", seg.description));
      const metaParts = [seg.geography || null, seg.estimated_size_note || null].filter(Boolean);
      if (metaParts.length > 0) {
        card.append(el("span", "customer-item-meta", metaParts.join(" · ")));
      }
      card.append(renderSourceChips(seg.source_ids));
      return card;
    },
    "No evidence-backed customer segments were identified.",
  );

  const demandCol = buildColumn(
    "Demand Signals",
    `${demandSignals.length} signals`,
    demandSignals,
    (sig) => {
      const card = el("article", "customer-item-card");
      const top = el("div", "insight-card-head");
      top.append(
        el("h5", "customer-item-title", sig.signal),
        createBadge(formatLabel(sig.signal_type || "demand"), "accent"),
      );
      card.append(top, el("p", "customer-item-body", sig.evidence_summary), renderSourceChips(sig.source_ids));
      return card;
    },
    "No explicit customer demand signals were found.",
  );

  const painsCol = buildColumn(
    "Customer Pain Points",
    `${painPoints.length} pain points`,
    painPoints,
    (pp) => {
      const card = el("article", "customer-item-card");
      card.append(el("h5", "customer-item-title", pp.pain_point));
      if (pp.affected_segment) {
        card.append(el("span", "customer-item-meta", `Segment: ${pp.affected_segment}`));
      }
      card.append(el("p", "customer-item-body", pp.evidence_summary));
      card.append(renderSourceChips(pp.source_ids));
      return card;
    },
    "No documented customer pain points were extracted.",
  );

  container.append(segmentsCol, demandCol, painsCol);
}

function renderOpportunitiesAndTrends(
  indContainer,
  trendsContainer,
  geoWrap,
  geoContainer,
  industryOpps,
  trends,
  geoOpps,
) {
  clearChildren(indContainer);
  clearChildren(trendsContainer);
  clearChildren(geoContainer);

  const indItems = Array.isArray(industryOpps) ? industryOpps : [];
  if (indItems.length === 0) {
    indContainer.append(
      el("p", "empty-note", "No evidence-backed industry opportunities were identified for this run."),
    );
  } else {
    for (const opp of indItems) {
      const card = el("article", "insight-card");
      const head = el("div", "insight-card-head");
      head.append(
        el("h4", "insight-card-title", opp.title),
        createBadge(formatLabel(opp.category || "opportunity"), "accent"),
      );
      card.append(head, el("p", "insight-card-body", opp.description), renderSourceChips(opp.source_ids));
      indContainer.append(card);
    }
  }

  const trendItems = Array.isArray(trends) ? trends : [];
  if (trendItems.length === 0) {
    trendsContainer.append(
      el("p", "empty-note", "No evidence-backed market trends were identified for this run."),
    );
  } else {
    for (const item of trendItems) {
      const card = el("article", "insight-card");
      const head = el("div", "insight-card-head");
      head.append(
        el("h4", "insight-card-title", item.trend),
        createBadge("Market Trend", "model"),
      );
      card.append(head, el("p", "insight-card-body", item.description), renderSourceChips(item.source_ids));
      trendsContainer.append(card);
    }
  }

  const geoItems = Array.isArray(geoOpps) ? geoOpps : [];
  if (geoItems.length > 0) {
    for (const gopp of geoItems) {
      const card = el("article", "insight-card");
      const head = el("div", "insight-card-head");
      head.append(
        el("h4", "insight-card-title", gopp.geography),
        ...(gopp.maturity_signal ? [createBadge(gopp.maturity_signal, "user")] : []),
      );
      card.append(head, el("p", "insight-card-body", gopp.rationale), renderSourceChips(gopp.source_ids));
      geoContainer.append(card);
    }
    geoWrap.hidden = false;
  } else {
    geoWrap.hidden = true;
  }
}

function buildAgent2EvidenceCard(item) {
  const card = el("article", "source-card");
  if (item.source_id) {
    card.id = `agent2-source-${encodeURIComponent(item.source_id)}`;
  }

  const heading = el("div", "source-card-heading");
  const titleWrap = el("h5", "source-title");
  titleWrap.append(
    createExternalLink(item.url, item.title || item.url || "Untitled Source", "source-title-link"),
  );
  heading.append(titleWrap);

  const badges = el("div", "source-badges");
  badges.append(createBadge(item.source_id || "SRC", "accent"));
  badges.append(
    createBadge(
      RELIABILITY_LABELS[item.reliability] || formatLabel(item.reliability),
      reliabilityVariant(item.reliability),
    ),
  );
  const formattedScore = formatScore(item.relevance_score);
  if (formattedScore !== null) {
    badges.append(createBadge(`Relevance ${formattedScore}`, "model"));
  }
  heading.append(badges);
  card.append(heading);

  const metaParts = [
    item.publisher || "Source publisher not identified",
    item.published_date ? `Published ${item.published_date}` : null,
    item.geography ? `Geography: ${item.geography}` : null,
    item.reporting_period ? `Period: ${item.reporting_period}` : null,
  ].filter(Boolean);
  card.append(el("p", "source-meta", metaParts.join(" · ")));

  if (item.claim) {
    card.append(el("p", "source-snippet-preview", item.claim));
  }

  if (item.reliability_note) {
    card.append(el("p", "reliability-note-text", item.reliability_note));
  }

  const facts = Array.isArray(item.numeric_facts) ? item.numeric_facts : [];
  if (facts.length > 0) {
    const factWrap = el("div", "fact-chips");
    for (const fact of facts.slice(0, 6)) {
      const label = [
        formatLabel(fact.metric_type),
        ": ",
        fact.currency ? `${fact.currency} ` : "",
        fact.value,
        fact.unit === "percent" ? "%" : ` ${fact.unit}`,
        fact.forecast_period ? ` (${fact.forecast_period})` : fact.year ? ` (${fact.year})` : "",
      ].join("");
      factWrap.append(el("span", "fact-chip", label));
    }
    card.append(factWrap);
  }

  const details = document.createElement("details");
  details.className = "source-details";
  const summary = document.createElement("summary");
  summary.append(
    el("span", "", "Inspect URL & source details"),
    el("span", "details-icon", "+"),
  );
  details.append(summary);

  const detailBody = el("div", "source-detail-body");
  const dl = el("dl", "source-provenance");
  appendDefinition(dl, "Source URL", item.url, { isLink: true });
  appendDefinition(dl, "Evidence Type", formatLabel(item.evidence_type));
  appendDefinition(dl, "Publisher", item.publisher || "Not identified");
  appendDefinition(dl, "Published Date", item.published_date);
  appendDefinition(dl, "Geography", item.geography);
  appendDefinition(dl, "Relevance Score", formattedScore);
  if (Array.isArray(item.matched_queries) && item.matched_queries.length > 0) {
    appendDefinition(dl, "Search Queries", item.matched_queries.join(" · "));
  }
  detailBody.append(dl);
  details.append(detailBody);
  card.append(details);

  return card;
}

function renderAgent2Evidence(countChip, statsContainer, listContainer, evidence, meta) {
  clearChildren(statsContainer);
  clearChildren(listContainer);

  const items = Array.isArray(evidence) ? evidence : [];
  if (countChip) {
    countChip.textContent = `${items.length} ${items.length === 1 ? "source" : "sources"}`;
  }

  if (meta) {
    const stats = [
      ["Queries Completed", `${meta.successful_queries ?? 0} / ${meta.queries_executed ?? 0}`],
      ["Failed Queries", String(meta.failed_queries ?? 0)],
      ["Results Reviewed", String(meta.raw_results_count ?? 0)],
      ["Unique Sources", String(meta.deduplicated_results_count ?? items.length)],
    ];
    for (const [label, value] of stats) {
      const box = el("div", "mini-stat");
      box.append(el("span", "mini-stat-value", value), el("span", "mini-stat-label", label));
      statsContainer.append(box);
    }
  }

  if (items.length === 0) {
    listContainer.append(
      el(
        "p",
        "empty-note",
        "No external market research sources were retrieved for this run. No links were fabricated.",
      ),
    );
    return;
  }

  listContainer.append(...items.map(buildAgent2EvidenceCard));
}

function renderConfidenceAndLimitationsPanel(panel, response) {
  if (!panel) return;
  clearChildren(panel);

  if (!response) {
    panel.hidden = true;
    return;
  }
  panel.hidden = false;

  const limitationsCard = el("article", "confidence-card");
  limitationsCard.append(
    el("h4", "", "Market Analysis Limitations"),
    el(
      "p",
      "confidence-disclaimer",
      "Overall confidence reflects evidence breadth and numerical consistency across public web sources. Completed research is decision support, not a guarantee of validation or commercial viability.",
    ),
  );
  const limitations = Array.isArray(response?.limitations) ? response.limitations : [];
  if (limitations.length > 0) {
    const ul = el("ul", "editorial-list");
    ul.append(...limitations.map((lim) => el("li", "", lim)));
    limitationsCard.append(ul);
  } else {
    limitationsCard.append(el("p", "empty-inline", "No additional limitations were flagged."));
  }

  const gapsCard = el("article", "confidence-card");
  gapsCard.append(el("h4", "", "Data Discrepancies & Unavailable Estimates"));

  const discrepancies = [
    ...(Array.isArray(response?.market_size?.discrepancies) ? response.market_size.discrepancies : []),
    ...(Array.isArray(response?.market_growth?.discrepancies) ? response.market_growth.discrepancies : []),
  ];

  const unavailableEstimates = [
    ["TAM", response?.market_size?.tam],
    ["SAM", response?.market_size?.sam],
    ["SOM", response?.market_size?.som],
  ].filter(([, est]) => est?.value === null || est?.value === undefined);

  if (discrepancies.length > 0) {
    gapsCard.append(el("p", "brief-label", "Conflicting Source Figures"));
    const ul = el("ul", "editorial-list editorial-list-warn");
    ul.append(...discrepancies.map((d) => el("li", "", d)));
    gapsCard.append(ul);
  }

  if (unavailableEstimates.length > 0) {
    gapsCard.append(el("p", "brief-label", "Insufficient Evidence"));
    const ul = el("ul", "editorial-list");
    for (const [label, est] of unavailableEstimates) {
      ul.append(
        el(
          "li",
          "",
          `${label}: ${est?.unavailable_reason || "Insufficient evidence to calculate."}`,
        ),
      );
    }
    gapsCard.append(ul);
  }

  if (discrepancies.length === 0 && unavailableEstimates.length === 0) {
    gapsCard.append(
      el("p", "empty-inline", "No source discrepancies or unavailable estimates were flagged."),
    );
  }

  panel.append(limitationsCard, gapsCard);
}

export function renderMarketAnalysisResults(response) {
  const banner = document.querySelector("#agent2-status-banner");
  if (banner) {
    const status = response?.status || "partial";
    banner.className = `market-banner banner-${status}`;
    if (status === "completed") {
      banner.textContent =
        "Market Opportunity Analysis completed with independent research and transparent market-sizing calculations. Review cited sources and limitations before drawing conclusions.";
    } else if (status === "partial") {
      banner.textContent =
        "Market Opportunity Analysis partially completed: some searches, numeric baselines, or narrative summaries were unavailable. Retrieved evidence and valid calculations are preserved below.";
    } else {
      banner.textContent =
        "Market Opportunity Analysis could not retrieve external market sources. Zero figures or links were fabricated; inspect limitations below and retry when ready.";
    }
  }

  renderMarketOverview(
    document.querySelector("#market-overview-card"),
    document.querySelector("#agent2-meta-chip"),
    document.querySelector("#agent2-confidence-badge"),
    response?.market_overview,
    response?.overall_confidence,
    response?.execution_metadata,
  );

  renderTamSamSom(
    document.querySelector("#tam-sam-som-grid"),
    document.querySelector("#market-currency-chip"),
    document.querySelector("#market-size-discrepancies"),
    document.querySelector("#market-size-chart"),
    response?.market_size,
  );

  renderMarketGrowth(
    document.querySelector("#market-growth-metrics"),
    document.querySelector("#market-growth-discrepancies"),
    response?.market_growth,
  );

  renderCustomerAnalysis(
    document.querySelector("#customer-analysis-grid"),
    response?.customer_analysis,
  );

  renderOpportunitiesAndTrends(
    document.querySelector("#industry-opportunities-list"),
    document.querySelector("#market-trends-list"),
    document.querySelector("#geographic-opportunities-wrap"),
    document.querySelector("#geographic-opportunities-list"),
    response?.industry_opportunities,
    response?.market_growth?.trends,
    response?.geographic_opportunities,
  );

  renderAgent2Evidence(
    document.querySelector("#agent2-evidence-count"),
    document.querySelector("#agent2-evidence-stats"),
    document.querySelector("#agent2-evidence-list"),
    response?.evidence,
    response?.execution_metadata,
  );

  renderConfidenceAndLimitationsPanel(
    document.querySelector("#agent2-confidence-panel"),
    response,
  );
}

export function renderCombinedSummary(container, state) {
  if (!container) return;
  clearChildren(container);

  const sub = state.submission;
  const orch = state.orchestration;
  const hasPreservedStandalone = Boolean(
    orch?.cancelled && (state.agent1.result || state.agent2.result),
  );
  const orchActive = Boolean(
    !hasPreservedStandalone &&
      (orch?.isRunning || orch?.response || orch?.cancelled || orch?.error),
  );

  const a1Status = orchActive ? orch.agent1?.status || "idle" : state.agent1.status;
  const a1Output = orchActive ? orch.agent1?.output || null : state.agent1.result;
  const a2Status = orchActive ? orch.agent2?.status || "idle" : state.agent2.status;
  const a2Output = orchActive ? orch.agent2?.output || null : state.agent2.result;
  const a2Error = orchActive
    ? orch.agent2?.errors?.map((item) => item?.message).filter(Boolean).join(" ") || orch.error
    : state.agent2.error;
  const a3Status = orchActive
    ? orch.cancelled && !orch.agent3?.output
      ? "cancelled"
      : orch.agent3?.status || "idle"
    : orch?.cancelled
      ? "cancelled"
      : null;
  const a3Output = orchActive ? orch.agent3?.output || null : null;

  const statusText = (status) => AGENT_STATUS_LABELS[status] || formatLabel(status);

  const addKv = (dl, label, value) => {
    const row = el("div", "summary-kv-row");
    row.append(el("dt", "", label), el("dd", "", value || "—"));
    dl.append(row);
  };

  // Card 1: Startup Idea Summary & Research Completion Status
  const overviewCard = el("article", "summary-agent-card");
  const head1 = el("div", "summary-agent-head");
  const badges1 = el("div", "inline-chip-cluster");
  if (state.health?.mode === "DEMO") {
    badges1.append(createBadge("DEMO · Simulated", "warn"));
  } else if (state.health?.mode === "LIVE") {
    badges1.append(createBadge("LIVE Research", "user"));
  }
  badges1.append(createBadge("No Synthetic Score", "neutral"));
  head1.append(el("h4", "summary-agent-title", "Idea Summary & Research Status"), badges1);
  overviewCard.append(head1);

  const dl1 = el("dl", "summary-kv-list");
  addKv(dl1, "Startup Idea", sub?.idea || orch?.response?.submission?.idea);
  addKv(dl1, "Target Geography", sub?.targetGeography || orch?.response?.submission?.target_geography);
  addKv(
    dl1,
    "Target Customer",
    sub?.targetCustomer ||
      orch?.response?.submission?.target_customer ||
      (a1Output?.idea_brief?.target_customers || []).slice(0, 2).join(", ") ||
      "Not specified",
  );
  addKv(dl1, "Idea Research", statusText(a1Status));
  addKv(dl1, "Market Analysis", statusText(a2Status));
  addKv(
    dl1,
    "Competitor Intelligence",
    a3Status ? statusText(a3Status) : "Included in Validation Report",
  );
  overviewCard.append(dl1);

  // Card 2: Market Opportunity Findings (Calculated vs Evidence-Backed vs Insufficient Evidence)
  const marketCard = el("article", "summary-agent-card");
  const head2 = el("div", "summary-agent-head");
  head2.append(
    el("h4", "summary-agent-title", "Market Opportunity Findings"),
    createBadge(
      a2Output ? formatLabel(a2Output.status || "Market Analysis") : statusText(a2Status),
      a2Output
        ? a2Output.status === "partial"
          ? "warn"
          : a2Output.status === "failed"
            ? "missing"
            : "model"
        : a2Status === "failed" || a2Status === "skipped"
          ? "missing"
          : "neutral",
    ),
  );
  marketCard.append(head2);

  if (a2Output) {
    const ov = a2Output.market_overview || {};
    const size = a2Output.market_size || {};
    const growth = a2Output.market_growth || {};
    const dl2 = el("dl", "summary-kv-list");
    addKv(dl2, "Industry", `${ov.industry || "—"} · ${ov.sub_industry || "—"}`);
    addKv(dl2, "TAM", formatMarketSizeValue(size.tam, size.currency) || "Insufficient evidence to calculate.");
    addKv(dl2, "SAM", formatMarketSizeValue(size.sam, size.currency) || "Insufficient evidence to calculate.");
    addKv(dl2, "SOM", formatMarketSizeValue(size.som, size.currency) || "Insufficient evidence to calculate.");
    addKv(
      dl2,
      "Growth (CAGR)",
      formatGrowthRate(growth.cagr)
        ? `${formatGrowthRate(growth.cagr)}${growth.forecast_period ? ` (${growth.forecast_period})` : ""}`
        : "Not available in retrieved evidence",
    );
    addKv(dl2, "Confidence", formatLabel(a2Output.overall_confidence));
    marketCard.append(dl2);

    const legend = el("div", "summary-epistemic-row");
    legend.append(
      createBadge(
        size.tam?.method === "bottom_up"
          ? "Calculated Estimate"
          : size.tam?.method === "top_down"
            ? "Sourced Baseline"
            : "Insufficient Evidence",
        methodVariant(size.tam?.method),
      ),
      createBadge("Evidence-Backed Findings", "model"),
    );
    marketCard.append(legend);
  } else if (a2Status === "running") {
    marketCard.append(el("p", "empty-inline", "Market Analysis is currently running…"));
  } else if (a2Status === "skipped") {
    marketCard.append(
      el("p", "empty-inline", "Market Analysis was skipped because Idea Research did not complete."),
    );
  } else if (a2Status === "failed") {
    marketCard.append(
      el("p", "empty-inline", a2Error || "Market Analysis did not complete. Your Idea Research results remain intact."),
    );
  } else {
    marketCard.append(
      el(
        "p",
        "empty-inline",
        "Generate a Validation Report to evaluate market sizing, growth rates, customer demand, and emerging opportunities.",
      ),
    );
  }

  // Card 3: Key Evidence & Competitor Coverage
  const evidenceCard = el("article", "summary-agent-card");
  const head3 = el("div", "summary-agent-head");
  head3.append(
    el("h4", "summary-agent-title", "Key Evidence & Competitor Coverage"),
    createBadge("Evidence-Backed", "user"),
  );
  evidenceCard.append(head3);

  const dl3 = el("dl", "summary-kv-list");
  if (a1Output) {
    const m1 = a1Output.execution_metadata || {};
    const uniqueCount = m1.packaged_unique_sources ?? m1.unique_sources_count ?? a1Output.search_report?.unique_sources_count ?? 0;
    const uncoveredCount = Array.isArray(m1.uncovered_categories) ? m1.uncovered_categories.length : 0;
    addKv(
      dl3,
      "Idea Research",
      `${uniqueCount} unique sources across ${Math.max(0, 5 - uncoveredCount)}/5 research dimensions`,
    );
  } else {
    addKv(dl3, "Idea Research", "No sources retrieved yet");
  }
  if (a2Output) {
    const m2 = a2Output.execution_metadata || {};
    addKv(
      dl3,
      "Market Analysis",
      `${m2.evidence_items_count ?? a2Output.evidence?.length ?? 0} independent market sources · ${a2Output.industry_opportunities?.length ?? 0} opportunities identified`,
    );
  } else if (a2Status === "skipped") {
    addKv(dl3, "Market Analysis", "Skipped (earlier research stage incomplete)");
  } else {
    addKv(dl3, "Market Analysis", "Not run yet");
  }
  if (a3Output) {
    const compCount = Array.isArray(a3Output.competitors) ? a3Output.competitors.length : 0;
    const srcCount = Array.isArray(a3Output.sources) ? a3Output.sources.length : 0;
    const evStatus = formatLabel(a3Output.evidence_status || "insufficient");
    const srchStatus = a3Output.search_status ? ` · Search: ${formatLabel(a3Output.search_status)}` : "";
    addKv(
      dl3,
      "Competitor Intelligence",
      `${compCount} validated profile${compCount === 1 ? "" : "s"} · ${srcCount} retrieved source${srcCount === 1 ? "" : "s"} · Evidence: ${evStatus}${srchStatus}`,
    );
  } else if (a3Status === "skipped") {
    addKv(dl3, "Competitor Intelligence", "Skipped (earlier research stage incomplete)");
  } else if (a3Status === "failed") {
    addKv(dl3, "Competitor Intelligence", "Unavailable (earlier findings preserved)");
  } else if (a3Status === "cancelled") {
    addKv(dl3, "Competitor Intelligence", "Cancelled");
  } else if (a3Status === "running") {
    addKv(dl3, "Competitor Intelligence", "In progress…");
  } else {
    addKv(dl3, "Competitor Intelligence", "Not run yet");
  }
  evidenceCard.append(dl3);

  const topSources = [
    ...(a2Output?.evidence || []).slice(0, 2).map((s) => ({
      title: s.title || s.url,
      url: s.url,
      tag: `Market (${s.source_id})`,
    })),
    ...(a1Output?.search_report?.sources || []).slice(0, 2).map((s) => ({
      title: s.title || s.url,
      url: s.url,
      tag: "Idea Research",
    })),
    ...(a3Output?.sources || []).slice(0, 2).map((s) => ({
      title: s.title || s.url,
      url: s.url,
      tag: s.source_id ? `Competitors (${s.source_id})` : "Competitors",
    })),
  ];
  if (topSources.length > 0) {
    const ul = el("ul", "editorial-list");
    for (const src of topSources) {
      const li = el("li");
      li.append(
        createExternalLink(src.url, src.title, "source-title-link"),
        document.createTextNode(` — ${src.tag}`),
      );
      ul.append(li);
    }
    evidenceCard.append(ul);
  }

  // Card 4: Assumptions, Limitations & Unanswered Questions
  const limitsCard = el("article", "summary-agent-card");
  const head4 = el("div", "summary-agent-head");
  head4.append(
    el("h4", "summary-agent-title", "Assumptions & Unanswered Questions"),
    createBadge("Verify Before Acting", "warn"),
  );
  limitsCard.append(head4);

  const assumptions = a1Output?.idea_brief?.assumptions || [];
  const missingInfo = a1Output?.idea_brief?.missing_information || [];
  const marketLimits = a2Output?.limitations || [];
  const compUnavailable = a3Output?.unavailable_information || [];

  const bulletItems = [
    ...assumptions.slice(0, 2).map((item) => `Assumption (Idea Research): ${item}`),
    ...missingInfo.slice(0, 2).map((item) => `Unanswered Question: ${item}`),
    ...marketLimits.slice(0, 2).map((item) => `Limitation (Market Analysis): ${item}`),
    ...compUnavailable.slice(0, 2).map((item) => `Unavailable (Competitor Intelligence): ${item}`),
  ];

  if (bulletItems.length > 0) {
    const ul = el("ul", "editorial-list");
    ul.append(...bulletItems.map((line) => el("li", "", line)));
    limitsCard.append(ul);
  } else {
    limitsCard.append(
      el(
        "p",
        "empty-inline",
        "Generate a Validation Report to surface assumptions, limitations, and evidence gaps.",
      ),
    );
  }

  container.append(overviewCard, marketCard, evidenceCard, limitsCard);

  // Keep the detailed Market Analysis limitations panel synchronized when Agent 2 has results
  renderConfidenceAndLimitationsPanel(
    document.querySelector("#agent2-confidence-panel"),
    a2Output,
  );
}
