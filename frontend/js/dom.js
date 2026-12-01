/**
 * Safe DOM construction and formatting utilities.
 * Never inserts untrusted strings via innerHTML.
 */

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
