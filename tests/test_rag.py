"""Tests for chunking, ChromaDB RagStore, and the 8-tool registry."""

from __future__ import annotations

from pathlib import Path

from locomind.rag.store import RagStore, chunk_text, format_rag_context
from locomind.tools import ALL_TOOLS


class FakeEmbeddings:
    """Deterministic lightweight embeddings for offline unit tests."""

    def _vec(self, text: str) -> list[float]:
        lowered = text.lower()
        return [
            float(lowered.count("python")),
            float(lowered.count("weather")),
            float(lowered.count("langgraph")),
            float(len(lowered)) / 100.0,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def test_all_eight_tools_registered() -> None:
    names = {t.name for t in ALL_TOOLS}
    assert names == {
        "get_weather",
        "web_search",
        "calculator",
        "read_file",
        "write_file",
        "save_note",
        "ingest_document",
        "ask_rag",
    }


def test_chunk_text_splits_with_overlap() -> None:
    text = "A" * 200
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=20)
    assert len(chunks) == 3
    assert len(chunks[0]) == 100


def test_rag_store_ingest_and_retrieve(tmp_path: Path) -> None:
    store = RagStore(
        chroma_dir=tmp_path / "chroma",
        embeddings=FakeEmbeddings(),
        chunk_size=200,
        chunk_overlap=20,
    )
    count = store.ingest_text(
        "doc_langgraph",
        "LangGraph builds stateful agent graphs with loops.",
    )
    assert count == 1
    store.ingest_text("doc_weather", "Weather forecasts use Open-Meteo.")
    assert store.count() == 2

    chunks = store.retrieve("How does LangGraph work?", top_k=1)
    assert len(chunks) == 1
    assert chunks[0].doc_id == "doc_langgraph"

    ctx = format_rag_context(chunks)
    assert "Untrusted Document Context" in ctx
    assert "[source: doc_langgraph]" in ctx


def test_rag_store_reingest_deletes_stale_chunks(tmp_path: Path) -> None:
    store = RagStore(
        chroma_dir=tmp_path / "chroma",
        embeddings=FakeEmbeddings(),
        chunk_size=50,
        chunk_overlap=10,
    )
    first_count = store.ingest_text("doc_1", "A" * 160)
    assert first_count > 1
    assert store.count() == first_count

    second_count = store.ingest_text("doc_1", "Short text.")
    assert second_count == 1
    assert store.count() == 1
