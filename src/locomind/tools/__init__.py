"""Tools package for LocoMind."""

from __future__ import annotations

from langchain_core.tools import BaseTool

from locomind.tools.calculator import calculator
from locomind.tools.files import read_file, save_note, write_file
from locomind.tools.rag_tools import ask_rag, ingest_document
from locomind.tools.search import web_search
from locomind.tools.weather import get_weather

ALL_TOOLS: list[BaseTool] = [
    get_weather,
    web_search,
    calculator,
    read_file,
    write_file,
    save_note,
    ingest_document,
    ask_rag,
]

__all__ = [
    "ALL_TOOLS",
    "ask_rag",
    "calculator",
    "get_weather",
    "ingest_document",
    "read_file",
    "save_note",
    "web_search",
    "write_file",
]
