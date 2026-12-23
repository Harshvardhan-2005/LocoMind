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
    cloud_model: str = Field(default="gemini-2.5-flash")
    embed_model: str = Field(default="nomic-embed-text")
    llm_timeout_seconds: float = Field(default=60.0, gt=0.0)
    local_max_retries: int = Field(default=2, ge=0)
    http_timeout_seconds: float = Field(default=10.0, gt=0.0)
    max_tool_steps: int = Field(default=5, ge=1)
    workspace_dir: Path = Field(default=Path("workspace"))
    chroma_dir: Path = Field(default=Path("chroma_db"))
    chunk_size: int = Field(default=800, ge=100)
    chunk_overlap: int = Field(default=120, ge=0)
    rag_top_k: int = Field(default=4, ge=1)
    google_api_key: str | None = Field(default=None, repr=False)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw is not None else default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw is not None else default


def load_settings(env_path: Path | None = None, *, use_dotenv: bool = True) -> Settings:
    """Load settings from optional .env file and process environment."""
    if use_dotenv:
        load_dotenv(dotenv_path=env_path)

    return Settings(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        local_model=os.getenv("LOCAL_MODEL", "qwen3:4b"),
        cloud_model=os.getenv("CLOUD_MODEL", "gemini-2.5-flash"),
        embed_model=os.getenv("EMBED_MODEL", "nomic-embed-text"),
        llm_timeout_seconds=_env_float("LLM_TIMEOUT_SECONDS", 60.0),
        local_max_retries=_env_int("LOCAL_MAX_RETRIES", 2),
        http_timeout_seconds=_env_float("HTTP_TIMEOUT_SECONDS", 10.0),
        max_tool_steps=_env_int("MAX_TOOL_STEPS", 5),
        workspace_dir=Path(os.getenv("WORKSPACE_DIR", "workspace")),
        chroma_dir=Path(os.getenv("CHROMA_DIR", "chroma_db")),
        chunk_size=_env_int("CHUNK_SIZE", 800),
        chunk_overlap=_env_int("CHUNK_OVERLAP", 120),
        rag_top_k=_env_int("RAG_TOP_K", 4),
        google_api_key=os.getenv("GOOGLE_API_KEY") or None,
    )
