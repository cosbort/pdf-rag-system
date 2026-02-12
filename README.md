# PDF RAG System

**Production-minded Retrieval-Augmented Generation pipeline for PDF documents.**

Built to demonstrate how an AI feature should be designed, shipped, and measured — not just prototyped.

```
PDF Upload → Chunking → Vector Indexing → Multi-Query Retrieval → LLM Generation → Evaluation
```

---

## Why This Project Exists

Most RAG demos stop at "it works on my laptop." This one doesn't.

This system is designed with the same principles I'd apply to a real product feature: **measurable quality**, **operational efficiency**, and **clear trade-off reasoning**. Every architectural choice has a "why" — documented below.

| Principle | How it's applied |
|---|---|
| **Ship fast, measure everything** | Streamlit UI for rapid iteration + evaluation module for data-driven tuning |
| **Own the full stack** | From PDF parsing to vector indexing to LLM orchestration to caching to UI |
| **Optimize what matters** | Cache layer cuts repeated-query cost to zero; multi-query retrieval improves recall when accuracy matters more than latency |
| **Keep it simple until it shouldn't be** | Sensible defaults that work out of the box, configurable knobs for complex use cases |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      User Interfaces                        │
│              Streamlit Web UI  ·  CLI                        │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│                   RAG Generator                              │
│         Query → Retrieve → Augment → Generate                │
│                                                              │
│  ┌──────────────┐  ┌────────────────┐  ┌─────────────────┐  │
│  │ Cache Layer   │  │ Multi-Query    │  │ LLM Generation  │  │
│  │ (MD5 hashing, │  │ Retrieval      │  │ (GPT-4o /       │  │
│  │  7-day TTL)   │  │ (query         │  │  GPT-3.5-turbo) │  │
│  │               │  │  expansion)    │  │                 │  │
│  └──────────────┘  └───────┬────────┘  └─────────────────┘  │
└─────────────────────────────┼────────────────────────────────┘
                              │
┌─────────────────────────────▼────────────────────────────────┐
│                    Vector Store                               │
│            FAISS (default)  ·  Chroma                         │
│         Embeddings: OpenAI text-embedding-3-small             │
└─────────────────────────────┬────────────────────────────────┘
                              │
┌─────────────────────────────▼────────────────────────────────┐
│                  Document Processing                          │
│     PDF Loader → Recursive Text Splitter → Chunks             │
│         (configurable chunk_size + overlap)                    │
└──────────────────────────────────────────────────────────────┘

                    ┌─────────────────┐
                    │   Evaluation    │
                    │   Module        │
                    │  (accuracy,     │
                    │   completeness, │
                    │   conciseness,  │
                    │   citations)    │
                    └─────────────────┘
```

---

## Tech Stack

| Layer | Technology | Rationale |
|---|---|---|
| **Orchestration** | LangChain | Declarative pipelines, composable retrievers, production-ready abstractions |
| **Vector Search** | FAISS / Chroma | FAISS for speed on single-node; Chroma as alternative with metadata filtering |
| **Embeddings** | OpenAI `text-embedding-3-small` | Best cost/quality ratio for document retrieval |
| **LLM** | GPT-4o / GPT-3.5-turbo | Configurable model selection based on quality vs. cost needs |
| **PDF Parsing** | PyPDF | Reliable extraction, no external dependencies |
| **Web UI** | Streamlit | Fastest path to interactive product demo |
| **Language** | Python 3.12 | Type hints, performance improvements, modern syntax |

---

## Key Engineering Decisions

### 1. Multi-Query Retrieval

**Problem:** Single-query retrieval misses relevant chunks when the user's phrasing doesn't match the document's language.

**Solution:** Generate N alternative query formulations via LLM, retrieve for each, merge results. Improves recall at the cost of additional LLM calls.

**Trade-off:** Higher latency and API cost vs. significantly better answer quality. Enabled via flag (`--use_multi_query`) so the user controls the trade-off.

### 2. Caching Strategy

**Problem:** Repeated queries to the same document set waste API calls and add latency.

**Solution:** MD5-based query hashing with JSON file persistence and 7-day TTL. Cache hit returns instantly with zero API cost.

**Trade-off:** Stale answers if documents change. Acceptable for most use cases; cache can be invalidated manually via CLI.

### 3. Evaluation-Driven Development

**Problem:** "It seems to work" is not a quality standard.

**Solution:** Built-in evaluation module scoring answers on 4 axes: **accuracy**, **completeness**, **conciseness**, and **citation quality**. Enables data-driven comparison of configurations (chunk sizes, retrieval strategies, models).

### 4. Dual Interface (UI + CLI)

**Problem:** Different users need different workflows — exploration vs. automation.

**Solution:** Streamlit for interactive exploration and demos; CLI for scripting, batch processing, and CI integration. Both share the same core pipeline.

---

## Quick Start

```bash
# Clone
git clone https://github.com/cosbort/pdf-rag-system.git
cd pdf-rag-system

# Install dependencies
pip install -r requirements.txt     # or: poetry install

# Configure API key
echo "OPENAI_API_KEY=your_key" > .env

# Launch web UI
streamlit run streamlit_app/app.py
```

Upload a PDF, ask a question, get an answer with source citations.

---

## Usage

### Web UI (Streamlit)

```bash
streamlit run streamlit_app/app.py
```

Features:
- Drag & drop PDF upload
- Interactive chat with source attribution
- Configurable chunking, retrieval depth, and model selection
- Chat history export

### CLI — Index Documents

```bash
python cli.py index --pdf_dir "./documents" --index_type faiss
```

Options: `--chunk_size`, `--chunk_overlap`, `--persist_dir`, `--index_type [faiss|chroma]`

### CLI — Interactive Query Session

```bash
python cli.py interactive --index_type faiss --k 4 --use_cache --use_multi_query
```

### CLI — Cache Management

```bash
python cli.py cache --stats    # View cache hit rate and size
python cli.py cache --clear    # Invalidate all cached responses
```

---

## Project Structure

```
pdf-rag-system/
├── pdf_loader.py           # PDF ingestion and text splitting
├── vector_store.py         # FAISS/Chroma index creation and persistence
├── rag_generator.py        # Core RAG pipeline (retrieve → augment → generate)
├── advanced_retrieval.py   # Multi-query retrieval and query expansion
├── cache_manager.py        # Query/response cache with TTL
├── evaluation.py           # Answer quality scoring (4-axis evaluation)
├── cli.py                  # CLI interface with subcommands
├── streamlit_app/
│   ├── app.py              # Main Streamlit application
│   ├── chat_interface.py   # Chat UI component
│   ├── sidebar.py          # Document management sidebar
│   └── utils.py            # Shared utilities
├── requirements.txt
├── pyproject.toml          # Poetry config (Python 3.12)
└── README.md
```

~1,900 lines of Python. No dead code. Every module has a clear responsibility.

---

## What I'd Build Next

With more time and a production context, the natural next steps would be:

- **Observability** — Latency tracking, token usage monitoring, retrieval hit-rate dashboards
- **Automated test suite** — Unit tests for each module + integration tests on benchmark datasets
- **Guardrails** — Hallucination detection, citation verification, content safety filters
- **Containerization** — Dockerfile + docker-compose for one-command deployment
- **Multi-tenancy** — Document isolation, access control, per-user index partitioning

These aren't afterthoughts — the modular architecture was designed to support them.

---

## Requirements

- Python 3.12+
- OpenAI API key

## License

MIT
