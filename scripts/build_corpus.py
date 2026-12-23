"""Download and clean a 1,000+ document public Wikipedia corpus for offline RAG."""

from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import httpx
from pydantic import BaseModel

WIKI_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "LocoMind/0.1 (https://github.com/Harshvardhan-2005/LocoMind)"

DEFAULT_CATEGORIES = [
    "Category:Computer_science",
    "Category:Machine_learning",
    "Category:Databases",
    "Category:Operating_systems",
    "Category:Computer_networks",
    "Category:Algorithms",
    "Category:Data_structures",
    "Category:Software_engineering",
    "Category:Cryptography",
    "Category:Artificial_intelligence",
    "Category:Programming_languages",
    "Category:Distributed_computing",
    "Category:Computer_architecture",
    "Category:Information_retrieval",
    "Category:Compilers",
]


class CorpusManifest(BaseModel):
    """Metadata describing the built local corpus."""

    source: str
    license: str
    categories: list[str]
    document_count: int
    min_chars: int
    built_at_utc: str


def clean_article_text(text: str) -> str:
    """Normalize whitespace and drop trailing See-also/References boilerplate."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    for marker in ("\n== See also ==\n", "\n== References ==\n", "\n== External links ==\n"):
        idx = cleaned.find(marker)
        if idx > 400:
            cleaned = cleaned[:idx].strip()
    return cleaned


def collect_category_titles(
    client: httpx.Client,
    categories: list[str],
    *,
    target_titles: int = 1600,
) -> list[str]:
    """Collect unique Wikipedia article titles from seed categories and 1-hop subcats."""
    seen_titles: set[str] = set()
    ordered_titles: list[str] = []
    seen_cats: set[str] = set(categories)
    subcats: list[str] = []

    def _fetch_cat(cat: str, cmtype: str, limit: int = 200) -> list[dict[str, object]]:
        resp = client.get(
            WIKI_API,
            params={
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat,
                "cmtype": cmtype,
                "cmlimit": limit,
                "format": "json",
            },
        )
        resp.raise_for_status()
        return list(resp.json().get("query", {}).get("categorymembers", []))

    for cat in categories:
        for item in _fetch_cat(cat, "page|subcat", limit=250):
            ns = item.get("ns")
            title = str(item.get("title", ""))
            if ns == 0 and title and title not in seen_titles:
                seen_titles.add(title)
                ordered_titles.append(title)
            elif ns == 14 and title and title not in seen_cats:
                seen_cats.add(title)
                subcats.append(title)
        if len(ordered_titles) >= target_titles:
            return ordered_titles[:target_titles]

    for subcat in subcats:
        for item in _fetch_cat(subcat, "page", limit=100):
            title = str(item.get("title", ""))
            if item.get("ns") == 0 and title and title not in seen_titles:
                seen_titles.add(title)
                ordered_titles.append(title)
        if len(ordered_titles) >= target_titles:
            break

    return ordered_titles[:target_titles]


def fetch_extracts_batch(client: httpx.Client, titles: list[str]) -> list[dict[str, str]]:
    """Fetch plain-text extracts for up to 20 Wikipedia titles in one request."""
    resp = client.get(
        WIKI_API,
        params={
            "action": "query",
            "prop": "extracts|info",
            "inprop": "url",
            "explaintext": "1",
            "exintro": "1",
            "exsectionformat": "plain",
            "exlimit": "20",
            "titles": "|".join(titles),
            "format": "json",
        },
    )
    resp.raise_for_status()
    pages = resp.json().get("query", {}).get("pages", {})
    docs: list[dict[str, str]] = []
    for page in pages.values():
        if "missing" in page:
            continue
        pageid = page.get("pageid")
        title = str(page.get("title", "")).strip()
        extract = clean_article_text(str(page.get("extract", "")))
        url = str(page.get("fullurl", f"https://en.wikipedia.org/?curid={pageid}"))
        if pageid and title and extract:
            docs.append(
                {
                    "doc_id": f"wiki_{pageid}",
                    "title": title,
                    "url": url,
                    "text": extract,
                }
            )
    return docs


def build_corpus(
    *,
    output_path: Path = Path("data/raw/corpus.jsonl"),
    manifest_path: Path = Path("data/corpus_manifest.json"),
    target_docs: int = 1100,
    min_chars: int = 300,
) -> CorpusManifest:
    """Download, clean, and save the Wikipedia corpus and manifest."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=20.0, headers={"User-Agent": USER_AGENT}) as client:
        titles = collect_category_titles(
            client,
            DEFAULT_CATEGORIES,
            target_titles=int(target_docs * 1.5),
        )
        print(f"Collected {len(titles)} candidate titles. Downloading extracts...")

        saved: list[dict[str, str]] = []
        seen_ids: set[str] = set()
        for idx in range(0, len(titles), 20):
            batch = titles[idx : idx + 20]
            for doc in fetch_extracts_batch(client, batch):
                if len(doc["text"]) < min_chars or doc["doc_id"] in seen_ids:
                    continue
                seen_ids.add(doc["doc_id"])
                saved.append(doc)
                if len(saved) >= target_docs:
                    break
            if len(saved) >= target_docs:
                break
            if (idx // 20 + 1) % 10 == 0:
                print(f"  downloaded {len(saved)}/{target_docs} valid articles...")

    with output_path.open("w", encoding="utf-8") as fh:
        for doc in saved:
            fh.write(json.dumps(doc, ensure_ascii=False) + "\n")

    manifest = CorpusManifest(
        source="English Wikipedia (MediaWiki API: prop=extracts)",
        license="CC BY-SA 4.0",
        categories=DEFAULT_CATEGORIES,
        document_count=len(saved),
        min_chars=min_chars,
        built_at_utc=datetime.now(UTC).isoformat(),
    )
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(saved)} documents to {output_path} and manifest to {manifest_path}.")
    return manifest


def main() -> None:
    """CLI entrypoint for building the local Wikipedia corpus."""
    parser = argparse.ArgumentParser(description="Build local Wikipedia corpus for RAG.")
    parser.add_argument("--target-docs", type=int, default=1100)
    parser.add_argument("--min-chars", type=int, default=300)
    args = parser.parse_args()
    build_corpus(target_docs=args.target_docs, min_chars=args.min_chars)


if __name__ == "__main__":
    main()
