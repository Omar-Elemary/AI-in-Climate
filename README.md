# Climate Finance AI Agent

A grounded, multi-persona AI system for climate-finance research, structured opinion generation, and multi-agent policy debate.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-103%20passing-brightgreen.svg)](#testing)
[![LLM Providers](https://img.shields.io/badge/LLM-OpenRouter%20%7C%20OpenAI%20%7C%20Gemini%20%7C%20Ollama%20%7C%20Anthropic-orange.svg)](#configuration)

---

## Features

- **Hybrid RAG Pipeline**: Scrapes and chunks climate-finance sources (IPCC, UNFCCC, IEA, IRENA, World Bank, ICMA, Climate Bonds Initiative, EU Taxonomy) and retrieves evidence using BM25 + `pgvector` with Reciprocal Rank Fusion (RRF) and cross-encoder re-ranking. Automatically falls back to BM25 when `torch` or Postgres is unavailable.
- **Persona-Agnostic Agent**: Configurable `Agent` class combining JSON-defined personas, conversation/hybrid memory, and tool routing (`climate_knowledge_search`, `financial_calculator`, `web_search`).
- **Multi-Agent Discussion Engine**: Deterministic directed-graph orchestration (`ring`, `fully_connected`, `persona_based_topology`) with neighbor-only routing, bounded context, and JSON state persistence.
- **Discussion Analytics**: Quantitative metrics for opinion trajectory (`[-1, +1]`), round-by-round agreement (`[0, 1]`), and normalized directional agent influence.
- **Multi-Provider LLM Support**: Auto-discovers providers from `src/llm/*.py` (OpenRouter, OpenAI, Gemini, Ollama, Anthropic, or any OpenAI-compatible endpoint).

---

## Architecture

```text
┌─────────────────────────────────────────────────────────────────┐
│                    Climate Finance AI Agent                     │
├─────────────────┬───────────────────────┬───────────────────────┤
│   RAG Pipeline  │      Core Agent       │  Multi-Agent Engine   │
│                 │                       │                       │
│ scraper.py      │ src/agent.py          │ src/graph/            │
│ chunker.py      │ src/personas/ (12)    │ src/routing/          │
│ embedder.py     │ src/memory/           │ src/orchestration/    │
│ retriever.py    │ src/tools/            │ src/persistence/      │
└────────┬────────┴───────────┬───────────┴───────────┬───────────┘
         │                    │                       │
         └────────────────────▼───────────────────────┘
                     Discussion Analytics
              src/metrics/ (opinion, agreement, influence)
```

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/Omar-Elemary/climate-finance-ai-agent.git
cd climate-finance-ai-agent

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configuration

Copy `.env.example` to `.env` and configure your LLM provider:

```env
LLM_PROVIDER=openrouter   # openrouter | openai | gemini | ollama | anthropic | openai_compat
LLM_API_KEY=your_key_here # or <PROVIDER>_API_KEY, e.g. GEMINI_API_KEY
LLM_MODEL=...
LLM_TEMPERATURE=0.2
LLM_MAX_TOKENS=2048
```

> **Note:** Google AI Studio keys starting with `AQ.` should use `LLM_PROVIDER=gemini` (native `google-genai` route) rather than an OpenAI-compatible endpoint.

### 3. Knowledge Base Setup (Optional)

Pre-scraped and chunked data is already included in `data/`. Postgres + `pgvector` is only needed if you want dense vector search; otherwise, retrieval automatically uses the BM25 fallback from `data/chunks/master_chunks.json`.

```bash
python setup_postgres.py   # Creates DB `climate_rag` (user: postgres)
python scraper.py          # Scrapes URLs -> data/raw/
python chunker.py          # Chunks docs -> data/chunks/master_chunks.json
python embedder.py         # Builds pgvector embeddings + bm25_index.pkl
```

---

## Product & Usage

Climate Finance AI Agent is designed for analysts, researchers, and policy teams who need evidence-backed answers and multi-stakeholder perspectives on climate finance, green bonds, carbon markets, and energy transition policy.

### 1. Evidence-Backed Q&A
Ask questions about climate finance frameworks, green bond standards, or transition policies and receive answers grounded in retrieved source documents with citations:

```bash
python rag_agent.py
```

### 2. Single-Persona Analysis
Evaluate a topic from a specific stakeholder's perspective (e.g., an investor, policy expert, CFO, or scientist) with structured reasoning, evidence, and financial calculations:

```bash
python week2_demo.py --persona investor --topic "Should fossil fuel subsidies be eliminated?" -v
```

### 3. Multi-Agent Stakeholder Debate
Simulate a structured, multi-round debate across multiple personas (e.g., investor, regulator, ESG analyst, CFO) to see how positions evolve and where consensus or disagreement emerges:

```bash
python week3_demo.py
```

### 4. Python API

Use the `Agent` class directly in your own scripts or applications:

```python
from src.agent import Agent
from src.personas import load_persona
from src.llm import get_provider
from src.tools import RetrievalTool

agent = Agent(
    persona=load_persona("investor"),
    llm=get_provider(),
    tools=[RetrievalTool()],
)

# Conversational response
reply = agent.respond("What is climate adaptation finance?")

# Structured opinion with evidence and citations
opinion = agent.generate_opinion("Should developed countries increase climate finance?")
```

---

## Available Personas

Personas are defined as JSON files in `personas/` and loaded via `load_persona(name)`:

- `investor` — Climate investor focused on ROI, risk, and green bonds
- `policy_expert` — Policy expert focused on equity/CBDR, IPCC/UNFCCC, and loss & damage
- `scientist` — Environmental scientist focused on carbon budgets, MRV, and IPCC evidence
- `cfo_agent` — CFO focused on NPV/IRR, payback, and stranded assets
- `env_specialist` — ESG analyst focused on anti-greenwashing, LCA, and net-zero
- `industry_representative` — Renewables manager focused on LCOE and blended finance
- `labour_representative` — Labour representative focused on ILO and just transition
- `Government Agent` / `Fossil Fuel Industry Agent` — Diplomatic and transition perspectives
- `sustainable_supply_chain` / `policy_compliance_officer` — Operational and compliance perspectives

---

## Testing

The test suite includes 103 unit, integration, metric, and smoke tests and runs without requiring a live LLM or database:

```bash
python -m pytest tests/ -v
```

---

## Project Structure

```text
├── scraper.py / chunker.py / embedder.py / setup_postgres.py / retriever.py
├── rag_agent.py / evaluate_rag.py
├── week2_demo.py / week3_demo.py / demo.py
├── src/
│   ├── agent.py                 # Core Agent
│   ├── llm/                     # LLM provider registry
│   ├── tools/                   # Retrieval, financial calculator, web search
│   ├── memory/                  # Conversation & hybrid memory
│   ├── personas/                # Persona dataclass & loader
│   ├── prompts/builder.py       # Prompt & opinion builders
│   ├── graph/                   # Agent graph & topologies
│   ├── routing/                 # Graph router
│   ├── orchestration/           # Discussion orchestrator
│   ├── persistence/             # File & in-memory persistence
│   └── metrics/                 # Opinion, agreement & influence analytics
├── personas/                    # Persona JSON configs
├── tests/                       # Test suite (103 tests)
├── docs/                        # Architecture, guides & benchmark reports
└── data/                        # Raw docs (122), chunks (9,135), discussions (39)
```

---

## Documentation

- [Architecture Overview](docs/architecture.md)
- [Multi-Agent Discussion Guide](docs/week3_guide.md)
- [RAG Evaluation](docs/evaluation.md)
- [Opinion & Agreement Metrics](docs/opinion_agreement_metrics.md)

---

## Contributing

Contributions are welcome! To add a new tool, subclass `src.tools.base.Tool` (`name`, `description`, `run() -> ToolResult`). To add a new persona, place a JSON config in `personas/`.

1. Fork the repository
2. Create a feature branch (`git checkout -b feat/your-feature`)
3. Commit your changes and run `python -m pytest tests/ -v`
4. Open a Pull Request
