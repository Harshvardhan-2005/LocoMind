"""Central configuration for LocoMind."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field


class Settings(BaseModel):
    """Application settings loaded from environment variables."""

    ollama_base_url: str = Field(default="http://localhost:11434")
    local_model: str = Field(default="qwen3:4b")
    embed_model: str = Field(default="nomic-embed-text")
    llm_timeout_seconds: float = Field(default=60.0, gt=0.0)
    max_tool_steps: int = Field(default=5, ge=1)
    google_api_key: str | None = Field(default=None, repr=False)


def load_settings(env_path: Path | None = None, *, use_dotenv: bool = True) -> Settings:
    """Load settings from optional .env file and process environment."""
    if use_dotenv:
        load_dotenv(dotenv_path=env_path)

    timeout_raw = os.getenv("LLM_TIMEOUT_SECONDS")
    timeout = float(timeout_raw) if timeout_raw is not None else 60.0
    max_steps_raw = os.getenv("MAX_TOOL_STEPS")
    max_steps = int(max_steps_raw) if max_steps_raw is not None else 5

    return Settings(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        local_model=os.getenv("LOCAL_MODEL", "qwen3:4b"),
        embed_model=os.getenv("EMBED_MODEL", "nomic-embed-text"),
        llm_timeout_seconds=timeout,
        max_tool_steps=max_steps,
        google_api_key=os.getenv("GOOGLE_API_KEY") or None,
    )
