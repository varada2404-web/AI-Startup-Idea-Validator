# PitchCheck

PitchCheck turns a startup idea into a structured research brief using Agent 1. The FastAPI application serves the web frontend and API from the same origin.

## Agent 1

The frontend submits ideas to `POST /api/v1/agent1/run` with this JSON body:

```json
{
  "idea": "A detailed description of the startup idea, at least 20 characters long.",
  "target_geography": "India"
}
```

Both fields are required. The backend uses Gemini as its primary model provider and Groq as an automatic fallback for idea analysis and research planning. Tavily executes the generated search plan. A deterministic packager groups retrieved sources by research category and reports metadata presence; it does not label evidence as supporting or contradicting a claim.

The response contains `idea_brief`, `research_plan`, `search_report`, `evidence_package`, and `execution_metadata`. See [the Agent 1 API contract](docs/api/agent1-api-contract.md) for the field structure.

The active FastAPI app is `backend/app/main.py`. It also exposes the staging validation lifecycle and competitor discovery endpoints. Legacy Tavily search endpoints remain available on the same app at `/api/search`, `/api/search/single`, and `/api/health`.

## Configuration

Copy `.env.example` to `backend/.env`, then set valid credentials for:

- `GEMINI_API_KEY`
- `GROQ_API_KEY`
- `TAVILY_API_KEY`

The root `.env.example` lists settings for the restored Agent 1 and staging pipeline. Model, timeout, search-depth, and result-count settings have defaults. Set `CORS_ALLOWED_ORIGINS` to a comma-separated list only when hosting the frontend on a different origin. Do not commit `.env` files or real credentials.

## Install and run locally

Requires Python 3.11 or newer. From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. FastAPI serves the landing page, CSS, and JavaScript. JSON clients requesting `GET /` continue to receive the API health message. The structured health endpoint is `GET /api/v1/health`; interactive API documentation is at `/docs`.

## Checks

Run the configured lint and non-live test suite from the repository root:

```powershell
ruff check .
python -m pytest -q
```

Live provider tests are opt-in and require working credentials and outbound access:

```powershell
$env:RUN_LIVE_API_TESTS = "1"
python -m pytest -m live -q
```

The default test suite uses mocked providers. Agent 1 and the M1/M2 validation and competitor discovery workflows are available; market analysis and multi-agent orchestration remain future work.

## Deployment

For a Render Python service rooted at the repository root, install with `pip install -e .` and start with `uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port $PORT`. Configure the provider credentials and `VALIDATOR_MODE=live` in the Render environment. Add the deployed frontend origin to `CORS_ALLOWED_ORIGINS` when serving the frontend separately.

The backend serves `frontend/` from the same origin. This repository does not include a Vercel project/build configuration or a Render service manifest. A separate Vercel frontend deployment must set `window.PITCHCHECK_API_BASE` to the Render service URL before the frontend modules load; otherwise its same-origin API requests target Vercel.
