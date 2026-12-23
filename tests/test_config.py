"""Tests for LocoMind configuration."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from locomind.config import Settings, load_settings


def test_load_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "OLLAMA_BASE_URL",
        "LOCAL_MODEL",
        "EMBED_MODEL",
        "LLM_TIMEOUT_SECONDS",
        "GOOGLE_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = load_settings(use_dotenv=False)
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.local_model == "qwen3:4b"
    assert settings.embed_model == "nomic-embed-text"
    assert settings.llm_timeout_seconds == 60.0
    assert settings.google_api_key is None


def test_load_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_MODEL", "qwen3:4b-custom")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "30")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-secret")

    settings = load_settings(use_dotenv=False)
    assert settings.local_model == "qwen3:4b-custom"
    assert settings.llm_timeout_seconds == 30.0
    assert settings.google_api_key == "test-secret"
    assert "test-secret" not in repr(settings)


def test_settings_rejects_non_positive_timeout() -> None:
    with pytest.raises(ValidationError):
        Settings(llm_timeout_seconds=0)
