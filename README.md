# LocoMind

**LocoMind** is a local-first AI agent built with LangGraph, Ollama, ChromaDB, and automatic Gemini 2.5 Flash fallback. It runs `qwen3:4b` and `nomic-embed-text` locally on an 8 GB MacBook Pro M1 by default, switches to Gemini on local failures/timeouts, and includes an offline RAG pipeline over 1,100 Wikipedia articles.

---

## Architecture

LocoMind uses a **stateful graph** (`StateGraph`, **not** a DAG because `tools` loops back to `agent`):

```mermaid
flowchart LR
    U(["User Input"]) --> A["agent Node<br/>(FallbackLLM)"]
    A -->|"tool_calls & steps < max_steps"| T["tools Node<br/>(ToolNode: 8 tools)"]
    T --> A
    A -->|"no tool_calls or max_steps"| E(["END + Backend Log"])

    subgraph Fallback ["FallbackLLM (src/locomind/llm.py)"]
        L["Local: qwen3:4b<br/>(Ollama :11434)"] -->|"exception / 60s timeout /<br/>invalid tool calls x2"| G["Cloud: gemini-2.5-flash<br/>(langchain-google-genai)"]
    end

    A -.-> Fallback
```

### Key Components
- **`src/locomind/config.py`**: Central Pydantic `Settings` loaded from `.env` (model names, timeouts, chunk size/overlap, `top_k`, paths).
- **`src/locomind/llm.py`**: `FallbackLLM` tries local Ollama first and falls back to Gemini 2.5 Flash on any exception, wall-clock timeout (`llm_timeout_seconds`), or `invalid_tool_calls` after `local_max_retries`.
- **`src/locomind/graph.py`**: Stateful LangGraph `StateGraph` with `AgentState` (`messages`, `steps`, `backend`) and `ToolNode(handle_tool_errors=True)`.
- **`src/locomind/rag/store.py`**: Persistent ChromaDB vector store + `nomic-embed-text` embeddings + hybrid vector-and-lexical re-ranking.
- **`src/locomind/tools/`**: 8 typed tools with docstrings and error handling.

---

## Tools (8)

| Tool | Purpose | Safety / Error Handling |
| --- | --- | --- |
| `get_weather(city)` | Open-Meteo geocoding + forecast (`httpx`) | Request timeout, unknown-city message |
| `web_search(query)` | DuckDuckGo top-3 search (`ddgs`) | 280-char snippet cap, untrusted-data wrapper |
| `calculator(expression)` | Safe arithmetic (`+ - * / // % **`) | Python `ast` allowlist (no `eval`), exponent cap |
| `read_file(path)` | Read UTF-8 file in `workspace/` | Rejects `..`, absolute paths, escaping symlinks |
| `write_file(path, text)` | Write UTF-8 file in `workspace/` | Same `resolve_safe_path()` sandbox |
| `save_note(title, text)` | Save markdown note in `workspace/notes/` | Slugified filename inside `workspace/notes/` |
| `ingest_document(path)` | Chunk, embed, store 1 `workspace/` file | Deletes stale chunks for `doc_id` before upsert |
| `ask_rag(question)` | Offline RAG answer + source `doc_id`s | Untrusted-context prompt, `FallbackLLM` |

---

## Quickstart

### 1. Prerequisites
- Python 3.11+ and [`uv`](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running on `http://localhost:11434` with:
  ```bash
  ollama pull qwen3:4b
  ollama pull nomic-embed-text
  ```

### 2. Install & Configure
```bash
uv sync
cp .env.example .env
# Add your GOOGLE_API_KEY in .env to enable Gemini 2.5 Flash fallback
```

### 3. Build & Ingest the Offline Corpus
```bash
PYTHONPATH=. uv run python scripts/build_corpus.py --target-docs 1100
PYTHONPATH=. uv run python scripts/ingest_corpus.py --reset
```

### 4. Run the Agent
```bash
uv run python -m locomind.chat
```

### 5. Run Tests, Linter & Evaluation
```bash
uv run pytest -v
uv run ruff check .
PYTHONPATH=. uv run python scripts/run_eval.py --rag-e2e-limit 20
```

---

## Corpus & License
- **Source:** English Wikipedia via MediaWiki API (`prop=extracts`, `exintro=1`) across 15 computer science, AI, database, networking, and systems categories (`scripts/build_corpus.py`).
- **Size:** 1,100 articles (`1,998` chunks in ChromaDB), recorded in [`data/corpus_manifest.json`](data/corpus_manifest.json).
- **License:** CC BY-SA 4.0 (Wikipedia text). Raw corpus (`data/raw/`) and vector store (`chroma_db/`) are gitignored.

---

## Measured Evaluation Results

Protocol defined in [`eval/EVAL.md`](eval/EVAL.md) before measurement. Run on MacBook Pro M1 (8 GB RAM, macOS) with models warmed up (`results/eval_20261223T183841Z.json`):

| Benchmark | Metric | Measured Result |
| --- | --- | --- |
| **RAG (`eval/rag_eval.jsonl`, `n=105`)** | `hit@4` | **73 / 105 (69.52%)** |
| **RAG Retrieval Latency (`n=105`)** | `p50` / `p95` | **0.0267 s** / **0.0328 s** |
| **RAG End-to-End Latency (`n=20`)** | `p50` / `p95` | **36.8909 s** / **55.7809 s** |
| **Current-Info (`eval/current_info_eval.jsonl`, `n=40`)** | Resolved rate | **34 / 40 (85.00%)** *(Weather: 19/20, Web search: 15/20)* |
| **Current-Info Latency (`n=40`)** | `p50` / `p95` | **46.5101 s** / **416.5975 s** *(6 Gemini fallbacks, 0 crashes)* |
