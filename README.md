# PitchCheck — AI-Powered Startup Idea Validation Platform

**Turn startup ideas into evidence-backed opportunities.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-PitchCheck-8B6BA8?style=for-the-badge)](https://pitchcheck-ai.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![AI Powered](https://img.shields.io/badge/AI-Multi--Agent%20System-8B6BA8?style=flat-square)](https://pitchcheck-ai.onrender.com)

**Live Application:** https://pitchcheck-ai.onrender.com

---

## Overview

PitchCheck is an AI-powered startup idea validation platform designed to help aspiring entrepreneurs, founders, and innovators evaluate business opportunities through specialized research agents.

Turning an idea into a viable business requires more than intuition. It requires understanding the problem, researching the market, identifying customer demand, and evaluating the competitive landscape.

PitchCheck addresses this challenge through a modular multi-agent architecture in which specialized AI agents independently investigate different dimensions of a startup idea and return structured, evidence-oriented insights.

Rather than relying on a single generic AI response, PitchCheck separates research responsibilities into specialized agents, combines LLM-powered analysis with web research, and uses deterministic calculations wherever numerical market estimates are required.

## Live Demo

Explore the deployed application:

**[Launch PitchCheck →](https://pitchcheck-ai.onrender.com)**

---

## Key Features

### 1. Startup Idea Research — Agent 1

The first agent investigates the submitted startup concept and organizes relevant research evidence.

Capabilities:

- Understands and analyzes the submitted startup idea.
- Extracts important concepts and research requirements.
- Generates relevant research queries.
- Retrieves information using web search.
- Organizes research findings and supporting evidence.
- Packages research results into a structured format.

### 2. Market Analysis — Agent 2

The second agent independently investigates the market opportunity surrounding the submitted startup idea.

Capabilities:

- Total Addressable Market (TAM) research.
- Serviceable Addressable Market (SAM) estimation.
- Serviceable Obtainable Market (SOM) estimation.
- Market growth and CAGR research.
- Target geography analysis.
- Target customer and customer-segment identification.
- Customer demand and pain-point analysis.
- Industry trends and opportunities.
- Evidence-backed findings with source references.

**Market sizing approach:** PitchCheck uses deterministic Python calculations for market estimates instead of allowing an LLM to invent numerical values. Estimates are only produced when sufficient inputs and assumptions are available.

### 3. Structured Research Output

The platform is designed to produce structured research results rather than unverified conversational responses.

It incorporates:

- Structured Pydantic schemas.
- Source references and evidence tracking.
- Research confidence indicators.
- Missing-evidence handling.
- Validation of source references.
- Separation of findings, assumptions, and calculated estimates.

### 4. Multi-Agent Architecture

PitchCheck follows a modular architecture that allows additional specialized agents to be integrated without tightly coupling their responsibilities.

Each agent has its own research workflow, execution lifecycle, and structured output.

### 5. Interactive Frontend

The frontend provides a unified workspace for submitting startup ideas and reviewing research results.

Features include:

- Startup idea submission.
- Target geography and customer inputs.
- Independent agent execution states.
- Research result visualization.
- Market sizing presentation.
- Source references.
- Error handling and retry support.
- Responsive interface.

---
## System Architecture

PitchCheck uses a modular multi-agent architecture with shared infrastructure services. A sequential orchestrator coordinates Agent 1, Agent 2, and Agent 3 to produce consolidated startup research results.

```text
                         USER
                           |
                           v
                  PITCHCHECK FRONTEND
                           |
                           v
                     FASTAPI BACKEND
                           |
                           v
                 MULTI-AGENT ORCHESTRATOR
                           |
             +-------------+-------------+
             |             |             |
             v             v             v
          AGENT 1       AGENT 2       AGENT 3
       Idea Research  Market Analysis Competitor Analysis
             |             |             |
             v             v             v
       Query Planner  Query Planner  Competitor Research
             |             |             |
             v             v             v
       Search Executor Search Executor Competitor Analysis
             |             |             |
             v             v             v
       Evidence       Evidence       Evidence
       Packaging      Extraction     Grounding
             |             |             |
             +-------------+-------------+
                           |
                           v
                  CONSOLIDATED RESULTS
                           |
                           v
                    FRONTEND RESULTS
                           |
                           v
                  VALIDATION WORKSPACE

             SHARED INFRASTRUCTURE SERVICES
             --------------------------------
             LLM Fallback Service
             Tavily Search Provider
             Pydantic Schemas
             Configuration Management
             Error Handling
```

### Research Workflow

1. The user submits a startup idea through the frontend.
2. The FastAPI backend receives the request.
3. The Multi-Agent Orchestrator coordinates the research workflow.
4. Agent 1 analyzes the startup idea and gathers supporting research evidence.
5. Agent 2 investigates the market opportunity and performs market analysis.
6. Agent 3 identifies direct and indirect competitors and analyzes their strengths and weaknesses.
7. The orchestrator coordinates the agents and collects their structured outputs.
8. The research findings and supporting evidence are consolidated.
9. The frontend presents the available results in the validation workspace.

---

## Technology Stack

| Layer               | Technologies                       |
| ------------------- | ---------------------------------- |
| Backend             | Python, FastAPI                    |
| Data Validation     | Pydantic                           |
| AI / LLM            | Google Gemini, Groq                |
| Web Research        | Tavily Search API                  |
| Market Calculations | Python                             |
| Frontend            | HTML5, CSS3, JavaScript ES Modules |
| Testing             | Pytest                             |
| Code Quality        | Ruff                               |
| API Documentation   | Swagger UI / OpenAPI               |
| Version Control     | Git, GitHub                        |
| Deployment          | Render                             |

### AI Model Integration

PitchCheck uses an LLM fallback architecture:

- **Primary:** Google Gemini
- **Fallback:** Groq

The fallback service helps maintain application functionality when the primary model encounters failures.

### Web Research

Tavily is used to retrieve relevant external information for research workflows.

Search results are treated as evidence candidates rather than automatically verified facts.

---

## Project Structure

```text
AI-Startup-Idea-Validator/
│
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   │
│   │   ├── agents/
│   │   │   ├── web_search/
│   │   │   │   ├── agent1_runner.py
│   │   │   │   ├── query_planner.py
│   │   │   │   ├── search_executor.py
│   │   │   │   └── evidence_packager.py
│   │   │   │
│   │   │   ├── market_analysis/
│   │   │   │   ├── agent.py
│   │   │   │   ├── runner.py
│   │   │   │   ├── query_planner.py
│   │   │   │   ├── search_executor.py
│   │   │   │   ├── evidence_extractor.py
│   │   │   │   ├── market_sizer.py
│   │   │   │   ├── analyzer.py
│   │   │   │   └── schemas.py
│   │   │   │
│   │   │   ├── competitor_analysis/
│   │   │   └── orchestrator/
│   │   │
│   │   ├── api/
│   │   ├── providers/
│   │   ├── pipeline/
│   │   ├── schemas/
│   │   ├── services/
│   │   ├── prompts/
│   │   └── config/
│   │
│   └── tests/
│
├── frontend/
│   ├── index.html
│   ├── css/
│   │   └── styles.css
│   └── js/
│       ├── config.js
│       ├── dom.js
│       ├── api.js
│       ├── state.js
│       ├── render.js
│       ├── render_market.js
│       └── app.js
│
├── docs/
├── agile/
├── .github/
│   └── workflows/
│
├── .env.example
├── .gitignore
├── pyproject.toml
├── uv.lock
├── README.md
└── LICENSE
```

_Note: The structure above highlights the main architectural components. Individual files and supporting modules may evolve as development progresses._

---

## Getting Started

Follow these steps to run PitchCheck locally.

### Prerequisites

Make sure you have:

- Python 3.11 or later.
- Git.
- An API key for Google Gemini.
- An API key for Groq.
- A Tavily API key.

### 1. Clone the Repository

```bash
git clone https://github.com/varada2404-web/AI-Startup-Idea-Validator.git
```

```bash
cd AI-Startup-Idea-Validator
```

### 2. Create a Virtual Environment

**Windows PowerShell:**

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

If you have `uv` installed:

```bash
uv sync
```

### 4. Configure Environment Variables

Create your local environment configuration using `.env.example` as the template.

Configure the API credentials required by the application:

```env
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Use the variable names and configuration locations expected by the current application.

**Important:** Never commit actual API keys or `.env` files to GitHub.

### 5. Start the Backend

From the repository root:

```bash
python -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

### 6. Open the Application

Frontend:

http://127.0.0.1:8000

API documentation:

http://127.0.0.1:8000/docs

---

## API Endpoints

The application exposes REST APIs through FastAPI.

| Method | Endpoint                         | Description                                                                    |
| ------ | -------------------------------- | ------------------------------------------------------------------------------ |
| POST   | `/api/v1/agent1/run`             | Execute startup idea research                                                  |
| POST   | `/api/v1/agent1`                 | Check the registered route documentation for any additional Agent 1 operations |
| POST   | `/api/v1/agent2/market-analysis` | Execute market analysis                                                        |

For the complete and current API specification, visit:

http://127.0.0.1:8000/docs

The API documentation is generated through FastAPI's OpenAPI integration.

---

## Market Sizing Methodology

Market sizing is an important part of PitchCheck's Agent 2 implementation.

Instead of asking an LLM to generate arbitrary market values, PitchCheck uses deterministic calculations based on available evidence and explicit assumptions.

### TAM — Total Addressable Market

The total revenue opportunity if the business could serve the entire relevant market.

### SAM — Serviceable Available Market

The portion of TAM that the business can realistically serve based on its product, geography, and target customer.

### SOM — Serviceable Obtainable Market

The portion of SAM that the business could realistically capture within a defined period and under stated assumptions.

### Evidence and Reliability

PitchCheck aims to:

- Preserve source references for research findings.
- Avoid generating unsupported market estimates.
- Identify missing calculation inputs.
- Distinguish calculated values from sourced figures.
- Flag discrepancies between market estimates.
- Return unavailable estimates when evidence is insufficient.

A market estimate should not be interpreted as a guarantee of actual business revenue.

---

## Testing and Code Quality

The project uses Pytest for backend testing and Ruff for Python code quality checks.

Run the test suite:

```bash
python -m pytest backend/tests -v -m "not live"
```

Run Ruff:

```bash
python -m ruff check .
```

Check JavaScript syntax using Node.js:

```bash
node --check frontend/js/app.js
```

Repeat the JavaScript syntax check for the other frontend modules when making frontend changes.

---

## Roadmap

PitchCheck is being developed as an extensible multi-agent startup validation system.

| Component | Status |
|---|---|
| Agent 1 — Startup Idea Research | Implemented |
| Agent 2 — Market Analysis | Implemented |
| Agent 3 — Competitor Analysis | Implemented |
| Sequential Multi-Agent Orchestration | Implemented |
| Frontend Agent Integration | Implemented |
| Structured Research Output | Implemented |
| Consolidated Startup Validation Report | Planned |
| Advanced Opportunity Scoring | Planned |

### Implemented Agent 3 — Competitor Analysis

Agent 3 investigates the competitive landscape using retrieved search evidence.

Capabilities include:

- Direct and indirect competitor identification.
- Competitor products and services analysis.
- Competitor strengths and weaknesses.
- Supporting evidence source references.
- Evidence-grounded competitor profiles.
- Duplicate competitor profile consolidation.
- Search failure and partial-result handling.

### Implemented Sequential Multi-Agent Orchestrator

The orchestrator coordinates Agent 1, Agent 2, and Agent 3 in a sequential workflow.

Capabilities include:

- Sequential execution of specialized agents.
- Context passing between agents.
- Independent agent status tracking.
- Error handling and partial-result support.
- Structured research output.
- DEMO-mode and LIVE-mode provider support.

**Note:** LIVE provider execution remains pending verification.

## Design Philosophy

PitchCheck is built around a few core principles:

**Evidence over assumptions**

Research findings should be supported by relevant sources wherever possible.

**Specialization over monolithic AI**

Each agent should have a clearly defined responsibility.

**Deterministic calculations over fabricated numbers**

Numerical estimates should come from transparent calculations and explicit assumptions.

**Modularity over tight coupling**

New agents should be integrable without rewriting existing research workflows.

**Transparency over exaggerated confidence**

Missing evidence, assumptions, and limitations should be communicated clearly.

---

## Contributing

Contributions, suggestions, and improvements are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Implement your changes.
4. Run the relevant tests.
5. Submit a pull request with a clear description of the changes.

Please avoid committing API keys, environment files, or other sensitive information.

---

## License

This project is distributed under the license specified in the repository's `LICENSE` file.

---

## Project Links

| Resource          | Link                                                                                     |
| ----------------- | ---------------------------------------------------------------------------------------- |
| Live Application  | [PitchCheck](https://pitchcheck-ai.onrender.com)                                         |
| GitHub Repository | [AI-Startup-Idea-Validator](https://github.com/varada2404-web/AI-Startup-Idea-Validator) |
| API Documentation | [Swagger UI](https://pitchcheck-ai.onrender.com/docs)                                    |

---

<p align="center">
  <strong>PitchCheck</strong><br/>
  From startup ideas to evidence-backed opportunities.
</p>
