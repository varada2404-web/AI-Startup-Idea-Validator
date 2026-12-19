# Frontend deployment configuration

The frontend supports both a same-origin Render deployment and a separately hosted Vercel frontend. `PITCHCHECK_API_BASE` is a public service origin, not a secret; provider keys must remain in Render/backend environment variables.

## Same-origin Render deployment

When Render serves both the frontend files and FastAPI from the same `*.onrender.com` origin, the frontend first checks the runtime configuration route. If that route returns 404, it uses the page's validated HTTPS origin as the API base. It does not fall back on runtime configuration errors such as a missing Vercel setting, a server error, or a network failure. API route prefixes are appended by the frontend, so do not include `/api/v1` or another path in the base URL.

## Vercel

Configure the Vercel project with:

- **Root Directory:** `frontend`
- **Framework Preset:** `Other`
- **Build Command:** leave empty / disabled (the HTML, CSS, and JavaScript are served directly)
- **Output Directory:** `.`
- **Environment variable:** `PITCHCHECK_API_BASE=https://<your-render-backend-origin>`

Set the variable for each environment that should work: Production, Preview, and Development as applicable. Use the backend origin only, without `/api/v1` or a trailing route path. The frontend loads `/api/runtime-config` before its application module; if the setting is missing or invalid, the page displays an API configuration diagnostic instead of sending requests to the Vercel origin. A Vercel runtime-config 404 is treated as a deployment error; same-origin fallback is restricted to HTTPS `*.onrender.com` deployments. Localhost development uses its current origin by default; when the static frontend and backend run on separate local ports, pass `?apiBase=http://localhost:8000` (replace the origin with the actual local backend origin). Vercel's `api/` directory provides the runtime function route without adding a frontend build step. See [Vercel's static project build settings](https://vercel.com/docs/builds/configure-a-build) and [Node.js Functions](https://vercel.com/docs/functions/runtimes/node-js).

## Render

In the FastAPI service's **Environment** settings, set:

```text
CORS_ALLOWED_ORIGINS=https://<your-production-vercel-domain>
```

Use the exact frontend origin, with no path or trailing slash. If Render must accept requests from additional Vercel preview or custom domains, list each exact origin separated by commas, for example `https://<production-domain>,https://<preview-domain>,https://<custom-domain>`. Apply the environment change and redeploy the Render service. The current backend already reads this variable as a comma-separated list; no backend code change is part of the frontend stage.

The deployed frontend/backend request path and CORS behavior still need verification against the actual Vercel and Render deployments. No live deployment request was performed as part of this change.
