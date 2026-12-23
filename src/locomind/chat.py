"""Minimal terminal chat loop using local Ollama."""

from __future__ import annotations

import httpx
import ollama
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from locomind.config import Settings, load_settings

SYSTEM_PROMPT = (
    "You are LocoMind, a helpful local-first AI assistant. "
    "Answer clearly and concisely."
)


def create_local_llm(settings: Settings) -> ChatOllama:
    """Build a ChatOllama client from application settings."""
    return ChatOllama(
        model=settings.local_model,
        base_url=settings.ollama_base_url,
        sync_client_kwargs={"timeout": settings.llm_timeout_seconds},
    )


def run_chat() -> None:
    """Run an interactive terminal chat session with local Ollama."""
    settings = load_settings()
    llm = create_local_llm(settings)
    messages: list[BaseMessage] = [SystemMessage(content=SYSTEM_PROMPT)]

    print(f"LocoMind M1 Chat ({settings.local_model}). Type 'exit' or 'quit' to stop.")
    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            print("Bye.")
            break

        messages.append(HumanMessage(content=user_text))
        try:
            reply = llm.invoke(messages)
        except (
            httpx.HTTPError,
            ollama.RequestError,
            ollama.ResponseError,
            OSError,
            TimeoutError,
        ) as exc:
            print(f"\nError calling Ollama: {exc}")
            messages.pop()
            continue

        messages.append(reply)
        print(f"\nAssistant: {reply.content}")


if __name__ == "__main__":
    run_chat()
