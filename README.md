# PitchCheck.ai — AI-Powered Startup Idea Validation Platform

**Turn startup ideas into evidence-backed opportunities.**

PitchCheck.ai is an AI-powered startup validation platform that transforms early-stage business ideas into structured, research-backed evaluations using a coordinated multi-agent architecture.

<p align="center">
  <a href="https://pitchcheck-ai.onrender.com"><img src="https://img.shields.io/badge/Live%20Demo-PitchCheck.ai-8B6BA8?style=for-the-badge" alt="Live Demo"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/LangGraph-Orchestration-1C7C54?style=flat-square" alt="LangGraph">
  <img src="https://img.shields.io/badge/AI-Six%20Specialized%20Agents-8B6BA8?style=flat-square" alt="Multi-Agent AI">
  <img src="https://img.shields.io/badge/Deployment-Render-46E3B7?style=flat-square&logo=render&logoColor=black" alt="Render">
</p>

<p align="center">
  <strong><a href="https://pitchcheck-ai.onrender.com">Launch PitchCheck.ai →</a></strong>
</p>

---

## Table of Contents

- [Overview](#overview)
- [The Problem](#the-problem)
- [Key Features](#key-features)
- [Six-Agent Architecture](#six-agent-architecture)
- [System Architecture](#system-architecture)
- [Evaluation Workflow](#evaluation-workflow)
- [Evidence and Reliability](#evidence-and-reliability)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [API Documentation](#api-documentation)
- [Testing and Code Quality](#testing-and-code-quality)
- [Deployment](#deployment)
- [Design Principles](#design-principles)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

Turning a startup idea into a viable business requires more than creativity. Founders need to understand the problem they are solving, investigate market demand, identify existing competitors, assess risks, define an initial product, and determine how to reach their customers.

These activities traditionally require extensive research, multiple tools, and considerable business analysis.

**PitchCheck.ai brings these validation activities into one integrated platform.**

It uses six specialized AI agents coordinated through a two-phase evaluation workflow to investigate different dimensions of a startup opportunity.

Instead of depending on a single generic AI response, the platform separates research and strategic responsibilities, consolidates evidence, and produces a structured startup evaluation.

The system is designed around three fundamental principles:

- **Research before strategy:** Strategic recommendations are informed by previously collected research.
- **Evidence before conclusions:** Findings retain supporting evidence and distinguish facts from assumptions.
- **Structured intelligence over generic responses:** Each agent has a defined responsibility and produces validated structured outputs.

The result is a unified evaluation that helps founders understand their opportunities, identify uncertainties, and make more informed early-stage business decisions.

## The Problem

Early-stage founders frequently encounter several challenges:

- Limited access to reliable market research.
- Difficulty estimating market opportunities.
- Incomplete understanding of competitors.
- Uncertainty about business risks and opportunities.
- Difficulty prioritizing MVP features.
- Lack of a clear go-to-market strategy.
- Fragmented research across multiple platforms.

PitchCheck.ai addresses these challenges by combining specialized research and strategic analysis into one coordinated evaluation process.

---

## Key Features

### 1. Six Specialized AI Agents

Six independent agents perform dedicated startup validation tasks across research and strategy.

### 2. Two-Phase Parallel Execution

The evaluation workflow separates research from strategic analysis.

- Phase 1 executes three research agents in parallel.
- Evidence aggregation consolidates their outputs.
- Phase 2 executes three strategic agents in parallel.

This architecture allows strategic agents to work with a shared research foundation.

### 3. Evidence-Grounded Research

- Web-based information retrieval.
- Supporting source references.
- Evidence extraction and validation.
- Source provenance.
- Confidence and uncertainty handling.
- Separation of research findings and assumptions.

### 4. Structured AI Outputs

The application uses structured data contracts to improve consistency and reliability.

- Pydantic-based validation.
- Typed agent outputs.
- Schema validation.
- Explicit missing-evidence handling.
- Agent-specific execution states.
- Error and partial-result handling.

### 5. Consolidated Startup Evaluation

Research and strategic outputs are combined into a unified evaluation rather than presented as disconnected AI responses.

### 6. Interactive Validation Workspace

The frontend provides:

- Startup idea submission.
- Target geography input.
- Optional target customer input.
- Evaluation report visualization.
- Agent assessment sections.
- Supporting evidence.
- Evaluation limitations.
- Error handling and retry support.

---

## Six-Agent Architecture

PitchCheck.ai uses six specialized agents organized into two distinct phases.

### Phase 1 — Research Agents

<details>
<summary><strong>Agent 1 — Startup Idea Research</strong></summary>

Investigates the submitted startup concept and establishes the research foundation.

Responsibilities:

- Understands and analyzes the startup idea.
- Extracts important concepts and research requirements.
- Develops relevant research queries.
- Retrieves relevant external information.
- Organizes findings and supporting evidence.
- Packages research into structured outputs.

**Purpose:** Establish a research foundation for understanding the startup opportunity.

</details>

<details>
<summary><strong>Agent 2 — Market Analysis</strong></summary>

Investigates the market opportunity surrounding the startup idea.

Responsibilities:

- Total Addressable Market (TAM) research.
- Serviceable Addressable Market (SAM) estimation.
- Serviceable Obtainable Market (SOM) estimation.
- Market growth and CAGR research.
- Target geography analysis.
- Customer-segment identification.
- Customer demand and pain-point analysis.
- Industry trends and market opportunities.
- Supporting evidence and source references.

**Market sizing methodology:**

PitchCheck uses deterministic calculations for numerical market estimates wherever the required inputs and assumptions are available.

LLMs assist with research and interpretation rather than independently inventing market-size figures.

**Purpose:** Understand the market opportunity and commercial potential.

</details>

<details>
<summary><strong>Agent 3 — Competitor Analysis</strong></summary>

Investigates the competitive landscape surrounding the startup concept.

Responsibilities:

- Direct competitor identification.
- Indirect competitor identification.
- Competitor product and service analysis.
- Competitor strengths and weaknesses.
- Competitive positioning.
- Market gaps and differentiation opportunities.
- Competitor evidence and source references.
- Duplicate competitor consolidation.
- Source and profile validation.

**Purpose:** Understand existing alternatives and identify potential competitive differentiation.

</details>

### Evidence Aggregation Layer

After the three research agents complete their execution, their structured outputs are consolidated into a shared evidence context.

This layer prepares research information for the strategic agents.

Its responsibilities include:

- Collecting research outputs.
- Organizing supporting evidence.
- Preserving source references.
- Maintaining the distinction between findings and assumptions.
- Preparing a consolidated research context.
- Handling incomplete research results.

The strategic phase uses this consolidated context rather than independently repeating the entire research process.

### Phase 2 — Strategic Agents

<details>
<summary><strong>Agent 4 — SWOT and Risk Analysis</strong></summary>

Evaluates the startup opportunity using structured strategic analysis.

Responsibilities:

- Strength identification.
- Weakness identification.
- Opportunity assessment.
- Threat identification.
- Business risk analysis.
- Market-related risks.
- Strategic considerations.
- Evidence-supported SWOT findings.

**Purpose:** Understand the internal and external factors influencing the startup opportunity.

</details>

<details>
<summary><strong>Agent 5 — MVP Recommendation</strong></summary>

Translates the startup concept and research findings into an initial product-development direction.

Responsibilities:

- Core MVP feature identification.
- Feature prioritization.
- Essential versus optional feature classification.
- Initial product scope.
- Features to postpone.
- Development considerations.
- MVP validation recommendations.

**Purpose:** Help founders determine what to build first without unnecessarily expanding the initial product scope.

</details>

<details>
<summary><strong>Agent 6 — Go-To-Market Strategy</strong></summary>

Develops an initial commercialization strategy using the available research and strategic context.

Responsibilities:

- Product positioning.
- Target customer identification.
- Customer acquisition channels.
- Launch strategy.
- Initial market-entry recommendations.
- Pricing considerations where supported.
- Growth opportunities.
- Go-to-market risks and assumptions.

**Purpose:** Translate the startup opportunity into an actionable market-entry direction.

</details>

---

## System Architecture

PitchCheck.ai follows a two-phase multi-agent architecture coordinated through a LangGraph-based orchestration workflow.

### High-Level Architecture

![PitchCheck System Architecture](https://github.com/user-attachments/assets/3bbcf412-5d76-4e04-b980-5c5533796ff3)

### Architecture Flow

```mermaid
flowchart TB
    U[Founder / User]
    UI[PitchCheck Frontend]
    API[FastAPI Backend]
    ORCH[LangGraph Evaluation Orchestrator]

    subgraph P1["PHASE 1 — PARALLEL RESEARCH"]
        A1[Agent 1: Idea Research]
        A2[Agent 2: Market Analysis]
        A3[Agent 3: Competitor Analysis]
    end

    subgraph E["EVIDENCE AGGREGATION"]
        EP[Research Consolidation]
        EV[Evidence and Provenance]
    end

    subgraph P2["PHASE 2 — PARALLEL STRATEGY"]
        A4[Agent 4: SWOT and Risk]
        A5[Agent 5: MVP Recommendation]
        A6[Agent 6: Go-To-Market]
    end

    subgraph FINAL["FINAL EVALUATION"]
        RC[Consolidated Evaluation]
        VALID[Schema and Contract Validation]
        REPORT[Structured Startup Report]
    end

    U --> UI
    UI --> API
    API --> ORCH

    ORCH --> A1
    ORCH --> A2
    ORCH --> A3

    A1 --> EP
    A2 --> EP
    A3 --> EP

    EP --> EV
    EV --> A4
    EV --> A5
    EV --> A6

    A4 --> RC
    A5 --> RC
    A6 --> RC

    RC --> VALID
    VALID --> REPORT
    REPORT --> API
    API --> UI
    UI --> U
```

### Shared Infrastructure

The evaluation workflow is supported by shared infrastructure components:

- **LLM Provider Layer:** Integrates configured language model providers.
- **Web Research Layer:** Retrieves external information for research workflows.
- **Prompt Management:** Maintains specialized instructions for individual agents.
- **Pydantic Contracts:** Defines structured agent inputs and outputs.
- **Evidence Management:** Preserves supporting sources and research provenance.
- **Orchestration Layer:** Coordinates agent execution and data flow.
- **Configuration Management:** Handles application configuration and provider settings.
- **Error Handling:** Manages failures, execution states, and partial results.

---

## Evaluation Workflow

The platform processes a startup idea through the following stages.

| Stage | Operation |
|---|---|
| 1 | User submits a startup idea and target geography. |
| 2 | FastAPI receives the evaluation request. |
| 3 | LangGraph orchestrates the evaluation workflow. |
| 4 | Three research agents execute in parallel. |
| 5 | Research findings and evidence are consolidated. |
| 6 | Three strategic agents execute in parallel. |
| 7 | Agent outputs are collected and validated. |
| 8 | The consolidated evaluation is assembled. |
| 9 | The structured results are returned to the frontend. |
| 10 | The founder reviews the evaluation and supporting evidence. |

### Workflow Characteristics

- Two-phase execution.
- Parallel agent execution within each phase.
- Shared research context between phases.
- Independent agent responsibilities.
- Structured output validation.
- Error isolation and partial-result handling.
- Consolidated evaluation response.

**Note:** The deployed evaluation endpoint returns completed execution statuses rather than streaming individual agent progress in real time.

---

## Evidence and Reliability

AI-generated business analysis can be misleading when unsupported conclusions are presented as verified facts.

PitchCheck is designed to reduce this problem through structured research and validation.

### Evidence Management

Research findings should retain their supporting source references wherever available.

### Source Grounding

External search results are treated as evidence candidates, not automatically verified facts.

### Structured Validation

Pydantic contracts help ensure that agent outputs conform to expected data structures.

### Confidence and Uncertainty

The evaluation distinguishes between:

- Supported findings.
- Research-backed observations.
- Assumptions.
- Calculated estimates.
- Missing information.
- Uncertain conclusions.

### Numerical Reliability

Market estimates use explicit inputs, assumptions, and deterministic calculations wherever applicable.

### Failure Handling

The architecture supports agent-specific failures and partial results rather than requiring every research component to succeed before any useful output can be returned.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Programming Language | Python |
| Backend Framework | FastAPI |
| Agent Orchestration | LangGraph |
| Data Validation | Pydantic |
| AI / LLM | Google Gemini, Groq |
| Web Research | Tavily Search API |
| Market Calculations | Python |
| Frontend | HTML5, CSS3, JavaScript ES Modules |
| Testing | Pytest |
| Code Quality | Ruff |
| API Documentation | OpenAPI / Swagger UI |
| Dependency Management | uv |
| Version Control | Git, GitHub |
| Deployment | Render |

### AI Model Integration

The application integrates configurable language model providers.

The provider layer is designed to support:

- Centralized model configuration.
- Provider-specific execution.
- Error handling.
- Fallback policies where configured.
- Structured generation.
- Token and execution-budget management.

Provider availability and fallback behavior depend on the configured application environment.

### Web Research Integration

External search services provide information used by the research agents.

Retrieved information is processed and organized before being used in downstream strategic analysis.

---

## Project Structure

The following structure represents the main architectural organization. Individual modules may evolve as development progresses.

```text
AI-Startup-Idea-Validator/
│
├── backend/
│   ├── app/
│   │   │
│   │   ├── main.py
│   │   │
│   │   ├── agents/
│   │   │   ├── web_search/
│   │   │   ├── market_analysis/
│   │   │   ├── competitor_analysis/
│   │   │   ├── swot_risk/
│   │   │   ├── mvp_recommendation/
│   │   │   └── gtm_strategy/
│   │   │
│   │   ├── api/
│   │   │   └── routes/
│   │   │
│   │   ├── orchestrator/
│   │   │
│   │   ├── pipeline/
│   │   │
│   │   ├── providers/
│   │   │
│   │   ├── schemas/
│   │   │
│   │   ├── services/
│   │   │
│   │   ├── prompts/
│   │   │
│   │   ├── config/
│   │   │
│   │   └── utils/
│   │
│   └── tests/
│       ├── api/
│       ├── agents/
│       ├── pipeline/
│       ├── providers/
│       └── schemas/
│
├── frontend/
│   ├── index.html
│   ├── css/
│   │   └── styles.css
│   │
│   └── js/
│       ├── config.js
│       ├── dom.js
│       ├── api.js
│       ├── state.js
│       ├── render.js
│       └── app.js
│
├── docs/
│
├── agile/
│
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

---

## Getting Started

Follow these instructions to run PitchCheck locally.

### Prerequisites

Make sure you have:

- Python 3.11 or later.
- Git.
- uv package manager.
- Google Gemini API key.
- Groq API key, if using the configured Groq provider.
- Tavily API key, if using Tavily for web research.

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

Activate the environment:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

Using uv:

```bash
uv sync
```

### 4. Configure Environment Variables

Create a local `.env` file using `.env.example` as the reference.

Configure the API credentials required by your selected providers.

Example:

```env
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

**Important:**

- Use the exact environment variable names expected by the application.
- Never hardcode API credentials.
- Never commit `.env` files or actual API keys.
- Configure additional variables required by the current deployment and provider settings.

### 5. Start the Backend

From the repository root:

```bash
python -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

### 6. Open the Application

Frontend:

```text
http://127.0.0.1:8000
```

Swagger API documentation:

```text
http://127.0.0.1:8000/docs
```

---

## API Documentation

PitchCheck exposes its evaluation functionality through REST APIs powered by FastAPI.

### Primary Evaluation Endpoint

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/v2/evaluations` | Execute the complete six-agent startup evaluation. |

### Example Request

```json
{
  "idea": "An AI-powered platform for independent retailers",
  "target_geography": "India",
  "target_customer": "Independent retail store owners",
  "run_id": "unique-evaluation-run-id"
}
```

`target_customer` is optional. The `run_id` is generated for the evaluation request.

### Example Workflow

```text
POST /api/v2/evaluations
          |
          v
   Input Validation
          |
          v
   Research Phase
          |
          v
 Evidence Aggregation
          |
          v
   Strategy Phase
          |
          v
 Consolidated Evaluation
          |
          v
    Structured Response
```

### Interactive API Documentation

Explore the complete API specification, request schemas, and registered routes:

**[Swagger UI — PitchCheck API](https://pitchcheck-ai.onrender.com/docs)**

For local development, use:

```text
http://127.0.0.1:8000/docs
```

---

## Testing and Code Quality

PitchCheck uses Pytest for backend testing and Ruff for Python linting.

### Run Backend Tests

```bash
python -m pytest backend/tests -v -m "not live"
```

The command excludes tests marked as `live`, which may require external provider credentials or network access.

### Run Ruff

```bash
python -m ruff check .
```

### Check Frontend JavaScript Syntax

```bash
node --check frontend/js/app.js
```

Repeat the syntax check for other JavaScript modules when modifying the frontend.

### Testing Philosophy

The testing strategy focuses on:

- Agent-specific behavior.
- Input and output contracts.
- API request and response validation.
- Orchestration and graph-state transitions.
- Provider failure handling.
- Evidence validation.
- Partial-result handling.
- Frontend integration.

---

## Deployment

PitchCheck.ai is deployed using Render.

**Production Application:**

https://pitchcheck-ai.onrender.com

### Deployment Configuration

The deployment requires:

1. A connected GitHub repository.
2. Python runtime and application dependencies.
3. Configured environment variables.
4. Backend startup configuration.
5. Valid AI provider credentials.
6. Configured external research services.

The application is served through its FastAPI backend, which also serves the frontend.

### Production API

```text
https://pitchcheck-ai.onrender.com/api/v2/evaluations
```

### Production API Documentation

```text
https://pitchcheck-ai.onrender.com/docs
```

---

## Design Principles

PitchCheck is built around the following engineering principles.

**1. Evidence over assumptions**

Research findings should be supported by relevant sources wherever possible.

**2. Specialization over monolithic AI**

Each agent has a clearly defined responsibility, input contract, and output structure.

**3. Research before strategy**

Strategic recommendations should be based on consolidated research rather than unsupported assumptions.

**4. Deterministic calculations over fabricated numbers**

Numerical estimates should come from transparent calculations and explicit assumptions.

**5. Modularity over tight coupling**

Agents, providers, schemas, and orchestration components should remain independently maintainable.

**6. Transparency over exaggerated confidence**

Missing evidence, uncertainty, assumptions, and limitations should remain visible.

**7. Reliability over superficial AI output**

Structured validation, controlled execution, and error handling are fundamental parts of the system.

---

## Roadmap

PitchCheck is designed to evolve into a comprehensive startup decision-intelligence platform.

| Component | Scope |
|---|---|
| Agent 1 — Idea Research | Implemented |
| Agent 2 — Market Analysis | Implemented |
| Agent 3 — Competitor Analysis | Implemented |
| Agent 4 — SWOT and Risk | Implemented |
| Agent 5 — MVP Recommendation | Implemented |
| Agent 6 — Go-To-Market | Implemented |
| Two-Phase Agent Orchestration | Implemented |
| Evidence Aggregation | Implemented |
| Structured Agent Contracts | Implemented |
| Unified Evaluation API | Implemented |
| Interactive Evaluation Workspace | Implemented |
| Advanced Evaluation Scoring | Future enhancement |
| Historical Evaluation Comparison | Future enhancement |
| Exportable Evaluation Reports | Future enhancement |
| Continuous Market Monitoring | Future enhancement |

---

## Limitations

PitchCheck provides AI-assisted startup evaluation, not guaranteed business outcomes.

- Research coverage depends on the availability and quality of external information.
- Market estimates depend on available data and stated assumptions.
- Competitor identification may not capture every market participant.
- Strategic recommendations require independent business judgment.
- AI-generated outputs can contain inaccuracies despite validation and grounding mechanisms.
- Provider availability, rate limits, and deployment configuration can affect execution.

Founders should independently verify important business, financial, and market decisions.

---

## Contributing

Contributions, suggestions, and improvements are welcome.

To contribute:

1. Fork the repository.
2. Create a feature branch.
3. Implement your changes.
4. Add or update relevant tests.
5. Run the test suite and lint checks.
6. Submit a pull request with a clear description of your changes.

Please avoid committing API keys, environment files, or other sensitive information.

---

## License

This project is distributed under the license specified in the repository's `LICENSE` file.

---

## Project Links

| Resource | Link |
|---|---|
| Live Application | [PitchCheck.ai](https://pitchcheck-ai.onrender.com) |
| GitHub Repository | [AI-Startup-Idea-Validator](https://github.com/varada2404-web/AI-Startup-Idea-Validator) |
| API Documentation | [Swagger UI](https://pitchcheck-ai.onrender.com/docs) |

---

<p align="center">
  <strong>PitchCheck.ai</strong>
  <br>
  From startup ideas to evidence-backed opportunities.
  <br><br>
  Built with Python, AI, research, and a multi-agent architecture.
</p>
