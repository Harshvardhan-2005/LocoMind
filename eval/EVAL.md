# LocoMind Evaluation Protocol

This document defines all evaluation metrics, datasets, and pass/fail rules **before** running any measurements.

## 1. Environment & Warm-up
- Hardware: MacBook Pro M1, 8 GB RAM, macOS.
- Models: `qwen3:4b` (chat + tool calling), `nomic-embed-text` (embeddings), optional `gemini-2.5-flash` fallback.
- Timing: plain `time.perf_counter()`.
- Warm-up: before timing begins, run 1 embedding query (`nomic-embed-text`) and 1 short chat call (`qwen3:4b`) so cold model-loading from disk is excluded from steady-state latency.

## 2. RAG Evaluation (`eval/rag_eval.jsonl`)
- Dataset: 105 questions, each paired with one known `expected_doc_id` from `data/raw/corpus.jsonl`.
- **Retrieval `hit@k` (`k = 4`):**
  $$\text{hit@k} = \frac{\text{queries where } \text{expected\_doc\_id} \in \text{top-}k\text{ retrieved doc\_ids}}{\text{total RAG queries}}$$
- **Retrieval latency (`p50`, `p95`):**
  Wall-clock seconds for `RagStore.retrieve(question, top_k=4)` only (query embedding + ChromaDB similarity search). Reported separately from generation latency.
- **End-to-end RAG latency (`p50`, `p95`):**
  Wall-clock seconds for `answer_with_rag(question, settings)` (retrieval + LLM answer generation).

## 3. Current-Information Evaluation (`eval/current_info_eval.jsonl`)
- Dataset: 40 questions requiring real-time tools:
  - 20 weather questions (`expected_tool = "get_weather"`)
  - 20 web search questions (`expected_tool = "web_search"`)
- **Definition of `"resolved"`:**
  A query is counted as **resolved** if and only if ALL three conditions hold:
  1. The agent called `expected_tool` at least once during the turn.
  2. The `ToolMessage` output from `expected_tool` did not start with `"Error"` or `"Unknown city"`.
  3. The final `AIMessage.content` is non-empty AND contains at least one key fact token from the tool output (for weather: a number matching the temperature/humidity/wind or weather condition from the `ToolMessage`; for search: at least one non-trivial content token >= 5 chars from the `ToolMessage` titles/snippets).
- **Success rate:**
  $$\text{resolved\_rate} = \frac{\text{resolved queries}}{\text{total current-info queries}}$$

## 4. Reporting Rules
- Save raw per-query records and summary percentiles to `results/eval_<timestamp>.json`.
- Report exact measured numbers; never tune, hide, or round results to hit a target.
