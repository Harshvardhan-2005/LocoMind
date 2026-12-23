"""Ingest the cleaned local corpus into ChromaDB using nomic-embed-text."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from locomind.config import load_settings
from locomind.rag.store import RagStore


def ingest_corpus(
    *,
    corpus_path: Path = Path("data/raw/corpus.jsonl"),
    limit: int | None = None,
    doc_batch_size: int = 25,
    chunk_batch_size: int = 32,
    reset: bool = False,
) -> tuple[int, int]:
    """Read corpus.jsonl and embed documents into ChromaDB."""
    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Corpus file not found at {corpus_path}. Run scripts/build_corpus.py first."
        )

    settings = load_settings()
    if reset and settings.chroma_dir.exists():
        shutil.rmtree(settings.chroma_dir)

    store = RagStore.from_settings(settings)

    docs_batch: list[tuple[str, str, dict[str, str]]] = []
    docs_processed = 0
    chunks_stored = 0
    start = time.perf_counter()

    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if limit is not None and docs_processed >= limit:
                break
            row = json.loads(line)
            doc_id = str(row["doc_id"])
            text = f"{row['title']}\n\n{row['text']}"
            meta = {"title": str(row["title"]), "url": str(row.get("url", ""))}
            docs_batch.append((doc_id, text, meta))
            docs_processed += 1

            if len(docs_batch) >= doc_batch_size:
                chunks_stored += store.ingest_batch(docs_batch, chunk_batch_size=chunk_batch_size)
                docs_batch.clear()
                if docs_processed % 100 == 0:
                    elapsed = time.perf_counter() - start
                    print(
                        f"  ingested {docs_processed} docs "
                        f"({chunks_stored} chunks) in {elapsed:.1f}s"
                    )

    if docs_batch:
        chunks_stored += store.ingest_batch(docs_batch, chunk_batch_size=chunk_batch_size)

    elapsed = time.perf_counter() - start
    print(
        f"Done: ingested {docs_processed} docs ({chunks_stored} chunks) "
        f"in {elapsed:.1f}s. Collection count: {store.count()}."
    )
    return docs_processed, chunks_stored


def main() -> None:
    """CLI entrypoint for ingesting the corpus into ChromaDB."""
    parser = argparse.ArgumentParser(description="Ingest local corpus into ChromaDB.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()
    ingest_corpus(limit=args.limit, reset=args.reset)


if __name__ == "__main__":
    main()
