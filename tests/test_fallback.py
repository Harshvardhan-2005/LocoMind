"""Tests for FallbackLLM local-to-Gemini switching behavior."""

from __future__ import annotations

import time
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from locomind.llm import FallbackLLM, extract_text


class ScriptedLLM:
    """Fake chat model returning scripted replies, raising errors, or sleeping."""

    def __init__(
        self,
        *,
        replies: list[AIMessage] | None = None,
        error: Exception | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self._replies = list(replies or [])
        self._error = error
        self._delay_seconds = delay_seconds
        self.calls = 0

    def invoke(self, messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        self.calls += 1
        if self._delay_seconds > 0:
            time.sleep(self._delay_seconds)
        if self._error is not None:
            raise self._error
        return self._replies[self.calls - 1]


def test_fallback_uses_local_when_healthy() -> None:
    local = ScriptedLLM(replies=[AIMessage(content="Local answer")])
    cloud = ScriptedLLM(replies=[AIMessage(content="Cloud answer")])
    llm = FallbackLLM(
        local_llm=local,
        cloud_llm=cloud,
        local_name="local:qwen3:4b",
        cloud_name="cloud:gemini-2.5-flash",
    )

    res = llm.invoke_with_meta([HumanMessage(content="Hi")])
    assert res.message.content == "Local answer"
    assert res.backend == "local:qwen3:4b"
    assert res.fallback_reason is None
    assert local.calls == 1
    assert cloud.calls == 0


def test_fallback_switches_on_local_exception() -> None:
    req = httpx.Request("POST", "http://localhost:11434/api/chat")
    local = ScriptedLLM(error=httpx.ConnectError("connection refused", request=req))
    cloud = ScriptedLLM(replies=[AIMessage(content="Cloud recovered")])
    llm = FallbackLLM(
        local_llm=local,
        cloud_llm=cloud,
        local_name="local:qwen3:4b",
        cloud_name="cloud:gemini-2.5-flash",
    )

    res = llm.invoke_with_meta([HumanMessage(content="Hi")])
    assert res.message.content == "Cloud recovered"
    assert res.backend == "cloud:gemini-2.5-flash"
    assert res.fallback_reason is not None
    assert "ConnectError" in res.fallback_reason
    assert cloud.calls == 1


def test_fallback_switches_on_timeout() -> None:
    local = ScriptedLLM(replies=[AIMessage(content="Too late")], delay_seconds=0.3)
    cloud = ScriptedLLM(replies=[AIMessage(content="Fast cloud")])
    llm = FallbackLLM(
        local_llm=local,
        cloud_llm=cloud,
        local_name="local:qwen3:4b",
        cloud_name="cloud:gemini-2.5-flash",
        timeout_seconds=0.05,
    )

    res = llm.invoke_with_meta([HumanMessage(content="Hi")])
    assert res.message.content == "Fast cloud"
    assert res.backend == "cloud:gemini-2.5-flash"
    assert res.fallback_reason is not None
    assert "TimeoutError" in res.fallback_reason


def test_fallback_retries_invalid_tool_calls_then_switches() -> None:
    bad_reply = AIMessage(
        content="",
        invalid_tool_calls=[
            {"name": "calculator", "args": "{bad", "id": "1", "error": "JSONDecodeError"}
        ],
    )
    local = ScriptedLLM(replies=[bad_reply, bad_reply, bad_reply])
    cloud = ScriptedLLM(replies=[AIMessage(content="Cloud fixed tool call")])
    llm = FallbackLLM(
        local_llm=local,
        cloud_llm=cloud,
        local_name="local:qwen3:4b",
        cloud_name="cloud:gemini-2.5-flash",
        local_max_retries=2,
    )

    res = llm.invoke_with_meta([HumanMessage(content="Compute 2 + 2")])
    assert local.calls == 3
    assert cloud.calls == 1
    assert res.backend == "cloud:gemini-2.5-flash"
    assert res.fallback_reason == "invalid_tool_calls after 3 attempt(s)"


def test_fallback_raises_when_cloud_missing() -> None:
    local = ScriptedLLM(error=OSError("ollama down"))
    llm = FallbackLLM(local_llm=local, cloud_llm=None)

    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY"):
        llm.invoke_with_meta([HumanMessage(content="Hi")])


def test_extract_text_handles_str_and_content_blocks() -> None:
    assert extract_text("hello") == "hello"
    assert extract_text([{"type": "text", "text": "Four."}]) == "Four."
    assert extract_text(None) == ""
