/**
 * Safe DOM construction and formatting utilities.
 * Never inserts untrusted strings via innerHTML.
 */

const SAFE_URL_PROTOCOLS = new Set(["http:", "https:"]);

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

export function formatScore(score) {
  if (typeof score !== "number" || Number.isNaN(score)) return null;
  return score.toFixed(2);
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
