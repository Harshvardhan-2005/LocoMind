"""Tests for corpus cleaning and MediaWiki batch parsing."""

from __future__ import annotations

from scripts.build_corpus import CorpusManifest, clean_article_text


def test_clean_article_text_strips_see_also_and_extra_newlines() -> None:
    body = "A" * 450 + "\n\n\n\n== See also ==\n* Something else"
    cleaned = clean_article_text(body)
    assert "== See also ==" not in cleaned
    assert "\n\n\n" not in cleaned
    assert len(cleaned) == 450


def test_corpus_manifest_model() -> None:
    manifest = CorpusManifest(
        source="English Wikipedia",
        license="CC BY-SA 4.0",
        categories=["Category:Computer_science"],
        document_count=1050,
        min_chars=400,
        built_at_utc="2026-12-23T00:00:00+00:00",
    )
    assert manifest.document_count == 1050
    assert manifest.license == "CC BY-SA 4.0"
