export default function runtimeConfig(_request, response) {
  const apiBase = process.env.PITCHCHECK_API_BASE?.trim();
  if (!apiBase) {
    response.status(503).json({ error: "PITCHCHECK_API_BASE is not configured." });
    return;
  }

  let parsed;
  try {
    parsed = new URL(apiBase);
  } catch {
    response.status(500).json({ error: "PITCHCHECK_API_BASE must be an absolute backend URL." });
    return;
  }
  if (
    !["http:", "https:"].includes(parsed.protocol) || parsed.username || parsed.password ||
    parsed.pathname !== "/" || parsed.search || parsed.hash
  ) {
    response.status(500).json({ error: "PITCHCHECK_API_BASE must be an HTTP(S) origin without credentials." });
    return;
  }

  response.setHeader("Cache-Control", "no-store");
  response.status(200).json({ api_base: parsed.origin });
}
