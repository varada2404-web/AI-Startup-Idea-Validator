/**
 * Safe DOM construction and formatting utilities.
 * Never inserts untrusted strings via innerHTML.
 */

import { EPISTEMIC_LABELS, TWO_PHASE_STATUS_LABELS } from "./config.js";

const SAFE_URL_PROTOCOLS = new Set(["http:", "https:"]);

const SCALE_MULTIPLIERS = Object.freeze({
  unit: 1,
  units: 1,
  usd: 1,
  inr: 1,
  eur: 1,
  gbp: 1,
  thousand: 1_000,
  k: 1_000,
  lakh: 100_000,
  lakhs: 100_000,
  million: 1_000_000,
  crore: 10_000_000,
  crores: 10_000_000,
  billion: 1_000_000_000,
  trillion: 1_000_000_000_000,
});

export function el(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== "" && text !== null && text !== undefined) {
    node.textContent = String(text);
  }
  return node;
}

export function clearChildren(node) {
  if (node) node.replaceChildren();
}

export function createBadge(text, variant = "neutral") {
  return el("span", `pill-tag pill-${variant}`, text);
}

export function safeExternalUrl(rawUrl) {
  if (typeof rawUrl !== "string" || !rawUrl.trim()) return null;
  try {
    const parsed = new URL(rawUrl.trim());
    if (!SAFE_URL_PROTOCOLS.has(parsed.protocol)) return null;
    return parsed.href;
  } catch {
    return null;
  }
}

export function createExternalLink(url, label, className = "source-url") {
  const safeHref = safeExternalUrl(url);
  if (!safeHref) {
    return el("span", className, label || url || "Unavailable URL");
  }
  const anchor = el("a", className, label || safeHref);
  anchor.href = safeHref;
  anchor.target = "_blank";
  anchor.rel = "noopener noreferrer";
  return anchor;
}

export function createSourceRefChip(sourceId, anchorPrefix = "agent2-source-") {
  const safeId = String(sourceId || "").trim();
  if (!safeId) return el("span", "source-ref-chip", "Unknown");
  const link = el("a", "source-ref-chip", safeId);
  link.href = `#${anchorPrefix}${encodeURIComponent(safeId)}`;
  link.title = `Jump to evidence source ${safeId}`;
  return link;
}

export function formatLabel(value) {
  if (!value) return "Unknown";
  return String(value)
    .replaceAll("_", " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

export function formatPercent(fraction) {
  if (typeof fraction !== "number" || Number.isNaN(fraction)) return "—";
  return `${Math.round(fraction * 100)}%`;
}

export function formatGrowthRate(rate) {
  if (typeof rate !== "number" || !Number.isFinite(rate)) return null;
  return `${rate.toFixed(1).replace(/\.0$/, "")}%`;
}

export function formatScore(score) {
  if (typeof score !== "number" || Number.isNaN(score)) return null;
  return score.toFixed(2);
}

export function formatMarketSizeValue(estimate, fallbackCurrency = "USD") {
  if (!estimate || estimate.value === null || estimate.value === undefined) {
    return null;
  }
  if (typeof estimate.value !== "number" || !Number.isFinite(estimate.value)) {
    return null;
  }
  const currency = (estimate.currency || fallbackCurrency || "").toUpperCase();
  const unit = estimate.unit ? String(estimate.unit).trim() : "";
  const formattedNumber = estimate.value.toLocaleString(undefined, {
    maximumFractionDigits: 2,
  });
  const unitLabel = unit && unit.toUpperCase() !== currency ? ` ${unit}` : "";
  return `${currency ? `${currency} ` : ""}${formattedNumber}${unitLabel}`.trim();
}

export function toBaseMonetaryValue(estimate) {
  if (!estimate || typeof estimate.value !== "number" || !Number.isFinite(estimate.value)) {
    return null;
  }
  const unitKey = String(estimate.unit || "").trim().toLowerCase();
  const multiplier = SCALE_MULTIPLIERS[unitKey];
  if (!multiplier) return null;
  return estimate.value * multiplier;
}

export function appendDefinition(list, label, value, { isLink = false } = {}) {
  if (value === null || value === undefined || value === "") return;
  list.append(el("dt", "", label));
  const dd = el("dd");
  if (isLink) {
    dd.append(createExternalLink(String(value), String(value), "source-url"));
  } else {
    dd.textContent = String(value);
  }
  list.append(dd);
}

export function safeSetAttr(node, name, value) {
  if (node && typeof node.setAttribute === "function") {
    node.setAttribute(name, String(value));
  }
}

export function safeAddListener(node, eventName, handler) {
  if (node && typeof node.addEventListener === "function") {
    node.addEventListener(eventName, handler);
  }
}

export function statusBadgeVariant(status) {
  if (status === "succeeded" || status === "completed" || status === "available" || status === "consistent") {
    return "ok";
  }
  if (status === "partial" || status === "limited" || status === "insufficient_evidence" || status === "insufficient" || status === "needs_clarification" || status === "undetermined") {
    return "warn";
  }
  if (status === "failed" || status === "unavailable" || status === "malformed" || status === "conflict" || status === "unsupported_claim") {
    return "missing";
  }
  if (status === "running" || status === "active") {
    return "user";
  }
  return "neutral";
}

export function statusDisplayLabel(status) {
  if (!status) return "Unknown";
  return TWO_PHASE_STATUS_LABELS[status] || formatLabel(status);
}

export function createEpistemicBadge(type) {
  const key = typeof type === "string" ? type.trim() : "";
  const label = EPISTEMIC_LABELS[key] || formatLabel(key || "inference");
  let variant = "model";
  if (key === "source_attributed" || key === "extracted_fact" || key === "observed_market_pricing" || key === "evidence_backed_benchmark" || key === "experimentally_validated_pricing") {
    variant = "ok";
  } else if (key === "derived_estimate" || key === "derived_pricing_estimate") {
    variant = "user";
  } else if (key === "assumption_or_hypothesis" || key === "proposed_pricing_hypothesis" || key === "proposed_experimental_threshold" || key === "insufficient_evidence") {
    variant = "warn";
  }
  return createBadge(label, variant);
}

export function appendList(container, values, className = "editorial-list") {
  if (!Array.isArray(values) || values.length === 0) return;
  const list = el("ul", className);
  for (const value of values) {
    if (typeof value === "string" && value.trim()) {
      list.append(el("li", "", value.trim()));
    }
  }
  if (list.childElementCount) container.append(list);
}

export function appendField(container, label, value) {
  if (value === null || value === undefined || value === "") return;
  if (Array.isArray(value) && value.length === 0) return;
  const row = el("div", "orchestration-field");
  row.append(el("span", "orchestration-field-label", label));
  row.append(el("span", "orchestration-field-value", Array.isArray(value) ? value.join(", ") : value));
  container.append(row);
}

export function appendLabeledList(container, label, values, className = "editorial-list") {
  if (!Array.isArray(values) || values.length === 0) return;
  const wrap = el("div", "agent3-labeled-list");
  wrap.append(el("p", "orchestration-field-label", label));
  appendList(wrap, values, className);
  if (wrap.childElementCount > 1) container.append(wrap);
}

function appendReferenceChip(row, rawId, label, resolver, anchorPrefix, onJump, kind, seenReferences) {
  const id = typeof rawId === "string" ? rawId.trim() : "";
  if (!id) return;
  const targetId = typeof resolver === "function" ? resolver(id) : id;
  if (typeof targetId !== "string" || !targetId.trim()) {
    const unavailableKey = `unavailable:${kind}:${id}`;
    if (seenReferences.has(unavailableKey)) return;
    seenReferences.add(unavailableKey);
    row.append(el("span", "source-ref-unavailable", `Unavailable evidence reference: ${id}`));
    return;
  }
  const referenceKey = `${kind}:${targetId}`;
  if (seenReferences.has(referenceKey)) return;
  seenReferences.add(referenceKey);
  const chip = el("a", "source-ref-chip", label || id);
  chip.href = `#${anchorPrefix}${encodeURIComponent(targetId)}`;
  chip.title = kind === "claim" ? `Jump to evidence claim ${id}` : `Jump to evidence source ${id}`;
  if (onJump) safeAddListener(chip, "click", onJump);
  row.append(chip);
}

export function appendEvidenceRefs(container, refs, {
  anchorPrefix = "eval-source-",
  claimAnchorPrefix = "eval-claim-",
  onJump = null,
  resolveSourceId = null,
  resolveClaimId = null,
} = {}) {
  const isStrategicRef = refs && typeof refs === "object" && !Array.isArray(refs);
  if ((!Array.isArray(refs) || refs.length === 0) && !isStrategicRef) return;
  if (isStrategicRef && ![
    refs.canonical_source_ids,
    refs.original_source_ids,
    refs.claim_ids,
  ].some((ids) => Array.isArray(ids) && ids.length > 0)) return;
  const row = el("div", "agent3-citation-chips");
  const seenReferences = new Set();
  if (isStrategicRef) {
    for (const id of Array.isArray(refs.canonical_source_ids) ? refs.canonical_source_ids : []) {
      appendReferenceChip(row, id, `Source ${id}`, resolveSourceId, anchorPrefix, onJump, "source", seenReferences);
    }
    for (const id of Array.isArray(refs.original_source_ids) ? refs.original_source_ids : []) {
      appendReferenceChip(row, id, `Original ${id}`, resolveSourceId, anchorPrefix, onJump, "source", seenReferences);
    }
    for (const id of Array.isArray(refs.claim_ids) ? refs.claim_ids : []) {
      appendReferenceChip(row, id, `Claim ${id}`, resolveClaimId, claimAnchorPrefix, onJump, "claim", seenReferences);
    }
  } else {
    for (const ref of refs) {
      if (typeof ref === "string" && ref.trim()) {
        appendReferenceChip(row, ref, ref.trim(), resolveSourceId, anchorPrefix, onJump, "source", seenReferences);
        continue;
      }
      if (ref && typeof ref === "object") {
        const targetId = ref.canonical_source_id || ref.source_id || "";
        if (targetId) {
          appendReferenceChip(row, targetId, targetId, resolveSourceId, anchorPrefix, onJump, "source", seenReferences);
        }
        if (ref.url) {
          row.append(createExternalLink(ref.url, ref.title || ref.url, "source-url"));
        }
      }
    }
  }
  if (row.childElementCount) container.append(row);
}

export function formatTimestamp(isoString) {
  if (!isoString) return "Unavailable";
  const parsed = new Date(isoString);
  if (Number.isNaN(parsed.getTime())) return String(isoString);
  return parsed.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}
