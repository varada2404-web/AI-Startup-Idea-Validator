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

The response contains `idea_brief`, `research_plan`, `search_report`, `evidence_package`, and `execution_metadata`. See [the Agent 1 API contract](docs/agent1-api-contract.md) for the field structure.

## Configuration

Copy `backend/.env.example` to `backend/.env`, then set valid credentials for:

- `GEMINI_API_KEY`
- `GROQ_API_KEY`
- `TAVILY_API_KEY`

The model, timeout, search-depth, and result-count settings in the example have defaults. Set `CORS_ALLOWED_ORIGINS` to a comma-separated list only when hosting the frontend on a different origin. Do not commit `.env` files or real credentials. The root `.env.example` mirrors the backend example for convenience.

## Install and run locally

Requires Python 3.10 or newer. From the repository root in PowerShell:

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

The default test suite uses mocked providers. Only Agent 1 is implemented in this milestone; later agents and a final startup verdict are outside the current scope.
