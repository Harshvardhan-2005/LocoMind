"""Tests for the chat module helpers."""

from __future__ import annotations

from locomind.chat import create_local_llm
from locomind.config import Settings


def test_create_local_llm_uses_settings() -> None:
    llm = create_local_llm(Settings(local_model="qwen3:4b"))
    assert llm.model == "qwen3:4b"
