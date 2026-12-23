"""Tests for evaluation metric helpers."""

from __future__ import annotations

import pytest

from scripts.run_eval import compute_hit_at_k, is_current_info_resolved, percentile


def test_percentile_p50_and_p95() -> None:
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert percentile(vals, 50) == 3.0
    assert percentile(vals, 95) == pytest.approx(4.8)
    assert percentile([], 50) == 0.0


def test_compute_hit_at_k() -> None:
    assert compute_hit_at_k("wiki_1", ["wiki_2", "wiki_1", "wiki_3"]) is True
    assert compute_hit_at_k("wiki_9", ["wiki_2", "wiki_1", "wiki_3"]) is False


def test_is_current_info_resolved_weather() -> None:
    called = [("get_weather", "Weather in Delhi, India: Clear sky, 16.2°C, humidity 92%.")]
    assert is_current_info_resolved("get_weather", called, "It is 16.2°C in Delhi.") is True
    assert is_current_info_resolved("get_weather", called, "I cannot check.") is False
    assert (
        is_current_info_resolved(
            "get_weather",
            [("get_weather", "Error fetching weather")],
            "Error fetching weather",
        )
        is False
    )


def test_is_current_info_resolved_web_search() -> None:
    called = [
        (
            "web_search",
            "1. Python 3.13 Release\n   Link: https://python.org\n   Snippet: Released in October.",
        )
    ]
    assert (
        is_current_info_resolved("web_search", called, "Python 3.13 was released in October.")
        is True
    )
    assert is_current_info_resolved("calculator", called, "Python 3.13") is False
