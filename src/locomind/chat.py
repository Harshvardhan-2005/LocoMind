"""Terminal chat loop with manual tool calling."""

from __future__ import annotations

import httpx
import ollama
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langchain_ollama import ChatOllama
from pydantic import ValidationError

from locomind.config import Settings, load_settings
from locomind.tools.calculator import calculator

SYSTEM_PROMPT = (
    "You are LocoMind, a helpful local-first AI assistant. "
    "Use your tools when they help answer accurately. "
    "Answer clearly and concisely."
)


def create_local_llm(settings: Settings) -> ChatOllama:
    """Build a ChatOllama client from application settings."""
    return ChatOllama(
        model=settings.local_model,
        base_url=settings.ollama_base_url,
        sync_client_kwargs={"timeout": settings.llm_timeout_seconds},
    )


def run_agent_turn(
    llm_with_tools: BaseChatModel,
    messages: list[BaseMessage],
    tools_by_name: dict[str, BaseTool],
    max_steps: int = 5,
) -> AIMessage:
    """Run one user turn, executing any requested tool calls up to max_steps."""
    for step in range(max_steps):
        reply = llm_with_tools.invoke(messages)
        if not isinstance(reply, AIMessage):
            raise TypeError(f"Expected AIMessage, got {type(reply).__name__}")
        messages.append(reply)

        if reply.invalid_tool_calls and not reply.tool_calls:
            errors = "; ".join(
                f"{c.get('name') or 'unknown'}: {c.get('error') or 'invalid JSON'}"
                for c in reply.invalid_tool_calls
            )
            messages.append(
                HumanMessage(
                    content=(
                        f"Your tool call was invalid ({errors}). "
                        "Please call the tool again with valid JSON arguments."
                    )
                )
            )
            continue

        if not reply.tool_calls:
            return reply

        for idx, call in enumerate(reply.tool_calls):
            tool_name = call["name"]
            tool_call_id = call.get("id") or f"call_{step}_{idx}"
            tool = tools_by_name.get(tool_name)
            if tool is None:
                output = f"Error: unknown tool '{tool_name}'."
            else:
                print(f"[tool] {tool_name}({call['args']})")
                try:
                    output = str(tool.invoke(call["args"]))
                except (ValidationError, TypeError, ValueError) as exc:
                    output = f"Error running tool '{tool_name}': {exc}"

            messages.append(
                ToolMessage(
                    content=output,
                    tool_call_id=tool_call_id,
                    name=tool_name,
                )
            )

    fallback = AIMessage(
        content=f"Stopped after {max_steps} tool steps without a final answer."
    )
    messages.append(fallback)
    return fallback


def run_chat() -> None:
    """Run an interactive terminal chat session with local Ollama and tools."""
    settings = load_settings()
    tools: list[BaseTool] = [calculator]
    tools_by_name = {t.name: t for t in tools}
    llm_with_tools = create_local_llm(settings).bind_tools(tools)

    messages: list[BaseMessage] = [SystemMessage(content=SYSTEM_PROMPT)]

    print(f"LocoMind M2 Chat ({settings.local_model}, tools: {list(tools_by_name)}).")
    print("Type 'exit' or 'quit' to stop.")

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
            reply = run_agent_turn(
                llm_with_tools=llm_with_tools,
                messages=messages,
                tools_by_name=tools_by_name,
                max_steps=settings.max_tool_steps,
            )
        except (
            httpx.HTTPError,
            ollama.RequestError,
            ollama.ResponseError,
            OSError,
            TimeoutError,
            NotImplementedError,
        ) as exc:
            print(f"\nError: {exc}")
            messages.pop()
            continue

        print(f"\nAssistant: {reply.content}")


if __name__ == "__main__":
    run_chat()
