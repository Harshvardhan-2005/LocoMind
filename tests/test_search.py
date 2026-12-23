"""Tests for the DuckDuckGo web search tool."""

from __future__ import annotations

import pytest
from ddgs.exceptions import DDGSException

from locomind.tools import search as search_mod


def test_web_search_formats_top_3(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_results = [
        {"title": "Result 1", "link": "https://example.com/1", "snippet": "Snippet 1"},
        {"title": "Result 2", "link": "https://example.com/2", "snippet": "Snippet 2"},
        {"title": "Result 3", "link": "https://example.com/3", "snippet": "Snippet 3"},
    ]
    monkeypatch.setattr(search_mod, "search_duckduckgo", lambda *a, **kw: fake_results)

    output = search_mod.web_search.invoke({"query": "python 3.13"})
    assert "Untrusted Web Search Results" in output
    assert "1. Result 1" in output
    assert "https://example.com/2" in output
    assert "Snippet 3" in output


def test_web_search_handles_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search_mod, "search_duckduckgo", lambda *a, **kw: [])
    output = search_mod.web_search.invoke({"query": "xyznonexistent"})
    assert "No web search results found" in output


def test_web_search_handles_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> list[dict[str, str]]:
        raise DDGSException("rate limited")

    monkeypatch.setattr(search_mod, "search_duckduckgo", boom)
    output = search_mod.web_search.invoke({"query": "news"})
    assert output.startswith("Error running web search:")
