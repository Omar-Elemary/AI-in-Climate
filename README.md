# Climate Finance AI Agent

A grounded, multi-persona AI system for climate-finance analysis—built incrementally from RAG retrieval to configurable agents, multi-agent discussions, and discussion analytics.

---

## Overview

| Phase | Focus | Entry Point |
|-------|-------|-------------|
| **Week 1** | Scrape → Chunk → Embed → Hybrid Retrieval → Grounded Q&A | `rag_agent.py` |
| **Week 2** | Persona-agnostic `Agent` (persona + memory + tools + multi-provider LLM) | `week2_demo.py` |
| **Week 3** | Multi-agent discussion engine (graph + router + orchestrator + persistence) | `week3_demo.py` |
| **Week 4** | Opinion, agreement, and influence analytics + retrieval hardening | `tests/test_opinion.py`, `tests/test_agreement.py` |

---

## Quick Start

### 1. Environment Setup

```bash
git clone https://github.com/Omar-Elemary/climate-finance-ai-agent.git
cd climate-finance-ai-agent
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Configure your LLM provider by copying `.env.example` to `.env`:

```env
LLM_PROVIDER=openrouter   # openrouter | openai | gemini | ollama | anthropic | openai_compat
LLM_API_KEY=...           # or <PROVIDER>_API_KEY, e.g. GEMINI_API_KEY
LLM_MODEL=...
LLM_TEMPERATURE=0.2
LLM_MAX_TOKENS=2048
```

> **Note:** Google AI Studio keys starting with `AQ.` should use `LLM_PROVIDER=gemini` (native `google-genai` route) rather than an OpenAI-compatible endpoint.

### 2. Knowledge Base Setup (Optional for BM25 Fallback)

Postgres + `pgvector` is only required for vector search. Without it, retrieval automatically falls back to BM25 built from `data/chunks/master_chunks.json`.

```bash
python setup_postgres.py   # Creates DB `climate_rag` (user: postgres)
python scraper.py          # Scrapes sources -> data/raw/
python chunker.py          # Splits into chunks -> data/chunks/master_chunks.json
python embedder.py         # Builds pgvector embeddings + bm25_index.pkl
```

### 3. Running Demos & Tests

```bash
python rag_agent.py                                   # Week 1: Interactive RAG Q&A
python week2_demo.py --persona investor --topic "..." # Week 2: Single-agent opinion
python week3_demo.py                                  # Week 3: 4-agent x 3-round discussion
python demo.py                                        # Memory fact-recall demo
python simple_llm_test.py                             # LLM provider smoke test
python -m pytest tests/ -v                            # Run full test suite (103 tests)
```

---

## Architecture by Week

### Week 1 — RAG Pipeline

Builds a grounded knowledge base from ~122 climate-finance URLs (IPCC, UNFCCC, IRENA, IEA, WRI, ILO) and retrieves evidence using hybrid search.

1. **Scrape (`scraper.py`)**: Uses `crawl4ai` with a 3s delay and skip-if-exists logic to save Markdown files to `data/raw/doc_<md5>.md`.
2. **Chunk (`chunker.py`)**: Uses `RecursiveCharacterTextSplitter` (1000 chars / 200 overlap) and saves chunks to `data/chunks/master_chunks.json`.
3. **Embed (`embedder.py`)**: Generates `all-MiniLM-L6-v2` (384-d) embeddings for Postgres `pgvector` and builds `bm25_index.pkl`.
4. **Retrieve (`retriever.py`)**: `hybrid_search_with_metadata` combines BM25 + vector search via Reciprocal Rank Fusion (RRF), then re-ranks with `ms-marco-MiniLM-L-6-v2`. Uses lazy loading with graceful fallback to BM25 if `torch` or Postgres is unavailable.
5. **Generate & Evaluate (`rag_agent.py`, `evaluate_rag.py`)**: Synthesizes cited answers with Gemini (temp `0.2`). Evaluated on 5 ground-truth queries (Precision@3 ≈ 1.00, Recall ≈ 0.78; see `docs/evaluation.md`).

---

### Week 2 — Core Agent

A reusable, persona-agnostic `Agent` (`src/agent.py`) that orchestrates persona, memory, tools, and LLM generation.

```text
Persona (JSON) ──► Agent (respond / generate_opinion)
                     ├── Memory (Conversation / Hybrid)
                     ├── Tools  (climate_knowledge_search, financial_calculator, web_search)
                     └── LLM    (auto-discovered provider from src/llm/*.py)
```

- **Tool Routing**: Keyword-based routing selects `financial_calculator` (ROI/NPV), `web_search` (recent/latest queries), or `climate_knowledge_search` (default).
- **Personas (`personas/*.json`)**: 12 configurable personas (`investor`, `policy_expert`, `scientist`, `cfo_agent`, `env_specialist`, `industry_representative`, `labour_representative`, `Government Agent`, `Fossil Fuel Industry Agent`, `sustainable_supply_chain`, `policy_compliance_officer`, plus `industry__represenatative.json`).

#### Example Usage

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

agent.respond("What is climate adaptation finance?")
agent.generate_opinion("Should developed countries increase climate finance?")
```

For full details, see `docs/architecture.md`.

---

### Week 3 — Multi-Agent Discussion

A deterministic discussion engine where agents interact over ≥3 rounds in a directed graph with persistent state.

- **Graph (`src/graph/`)**: Supports `ring`, `fully_connected`, and `persona_based_topology` with strong-connectivity validation.
- **Router (`src/routing/graph_router.py`)**: Routes messages strictly to graph neighbors.
- **Orchestrator (`src/orchestration/`)**: Manages rounds, sequential scheduling, bounded context (last 20 messages + prior opinion + retrieval), and termination (`MaxRoundsTermination`).
- **Persistence (`src/persistence/file_persistence.py`)**: Saves full discussion states to `data/discussions/{discussion_id}.json`.

For full details, see `docs/week3_guide.md`.

---

### Week 4 — Analytics & Hardening

#### Discussion Metrics (`src/metrics/`)

- **Opinion Trajectory (`opinion.py`)**: Derives deterministic stance scores in `[-1, +1]` from free-text opinions using support/oppose cue counts, negation flipping, and conditional dampening. Tracks per-round stance, change, and overall direction (`up`, `down`, `flat`, `mixed`).
- **Agreement (`agreement.py`)**: Computes per-round agreement in `[0, 1]` as `1 - mean(pairwise |Δstance|) / 2`. Returns `insufficient_data` when fewer than 2 valid stances exist.
- **Agent Influence**: Quantifies directional influence across consecutive rounds ($r \to r+1$) by measuring how much peers' stances converge toward a speaker's stance, normalized so scores sum to `1.0`.

For full details, see `docs/opinion_agreement_metrics.md`.

#### Retrieval Hardening & Benchmarking

- Refactored `retriever.py` to lazy-load models and fall back cleanly to BM25 when `torch` or Postgres is unavailable.
- Added multi-LLM benchmark scripts (`test_glm53flash.py`, `test_personas_llms.py`, `run_evaluation.py`) with reports in `docs/`.

---

## LLM Providers

Providers are auto-discovered from `src/llm/*.py` and selected via `LLM_PROVIDER`:

| Provider | `LLM_PROVIDER` | Default Model |
|----------|----------------|---------------|
| OpenRouter | `openrouter` | `anthropic/claude-3.5-sonnet` |
| OpenAI | `openai` | `gpt-4o-mini` |
| Gemini | `gemini` | `gemini-3.5-flash` |
| Ollama | `ollama` | `llama3.1` (local) |
| Anthropic | `anthropic` | `claude-3-5-sonnet-20241022` |
| OpenAI-Compatible | `openai_compat` | Custom (`+ LLM_BASE_URL`) |

---

## Data

- `data/raw/` — 100 scraped Markdown documents (~5.36 MB)
- `data/chunks/master_chunks.json` — Chunked knowledge base (~7.47 MB)
- `data/discussions/` — 39 persisted discussion JSON files (~0.67 MB)
- `bm25_index.pkl` — Generated by `embedder.py` (gitignored, optional at runtime)

---

## Project Structure

```text
├── scraper.py / chunker.py / embedder.py / setup_postgres.py / retriever.py
├── rag_agent.py / evaluate_rag.py
├── week2_demo.py / week3_demo.py / demo.py
├── test_glm53flash.py / test_personas_llms.py / simple_llm_test.py
├── src/
│   ├── agent.py                 # Core Agent (Week 2)
│   ├── llm/                     # LLM provider registry
│   ├── tools/                   # Retrieval, financial calculator, web search
│   ├── memory/                  # Conversation & hybrid memory
│   ├── personas/                # Persona dataclass & loader
│   ├── prompts/builder.py       # Prompt & opinion builders
│   ├── graph/                   # Agent graph & topologies (Week 3)
│   ├── routing/                 # Graph router (Week 3)
│   ├── orchestration/           # Discussion orchestrator (Week 3)
│   ├── persistence/             # File & in-memory persistence (Week 3)
│   └── metrics/                 # Opinion, agreement & influence analytics (Week 4)
├── personas/                    # 12 persona JSON configs
├── tests/                       # Unit, integration, metric, and smoke tests
├── docs/                        # Architecture, guides, and benchmark reports
└── data/                        # Raw docs, chunks, and saved discussions
```

---

## Limitations & Next Steps

- **Tool Routing**: Currently keyword-based; future work can migrate to native LLM function calling.
- **Persistence**: `FilePersistence` and hybrid memory are single-process without file locking.
- **Stance Proxy**: Lexicon-based stance scoring compresses hedging/sarcasm toward `0.0`; a native numeric stance field in Week 3 would improve accuracy.
- **Cleanup**: Consolidate duplicate evaluation scripts (`run__evaluation.py`, `runevaluation.py`) and remove the duplicate `industry__represenatative.json` persona file.
