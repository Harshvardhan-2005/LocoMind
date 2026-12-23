"""Tests for the manual tool-calling loop in chat.py."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from locomind.chat import run_agent_turn
from locomind.tools.calculator import calculator


class FakeBoundLLM:
    """Minimal fake LLM returning pre-scripted AIMessage replies."""

    def __init__(self, replies: list[AIMessage]) -> None:
        self._replies = list(replies)
        self.calls = 0

    def invoke(self, messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        reply = self._replies[self.calls]
        self.calls += 1
        return reply


def test_run_agent_turn_direct_answer() -> None:
    llm = FakeBoundLLM([AIMessage(content="Hello!")])
    messages: list[BaseMessage] = [HumanMessage(content="Hi")]

    reply = run_agent_turn(llm, messages, {"calculator": calculator}, max_steps=5)
    assert reply.content == "Hello!"
    assert llm.calls == 1
    assert len(messages) == 2


def test_run_agent_turn_executes_calculator() -> None:
    llm = FakeBoundLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculator",
                        "args": {"expression": "(125 * 8) + 42"},
                        "id": "call_1",
                    }
                ],
            ),
            AIMessage(content="The answer is 1042."),
        ]
    )
    messages: list[BaseMessage] = [HumanMessage(content="What is (125 * 8) + 42?")]

    reply = run_agent_turn(llm, messages, {"calculator": calculator}, max_steps=5)
    assert reply.content == "The answer is 1042."
    assert llm.calls == 2
    tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].content == "1042"
    assert tool_msgs[0].tool_call_id == "call_1"


def test_run_agent_turn_unknown_tool() -> None:
    llm = FakeBoundLLM(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "missing_tool", "args": {}, "id": "call_x"}],
            ),
            AIMessage(content="Sorry, that tool is unavailable."),
        ]
    )
    messages: list[BaseMessage] = [HumanMessage(content="Use missing tool")]

    reply = run_agent_turn(llm, messages, {"calculator": calculator}, max_steps=5)
    assert "unavailable" in str(reply.content)
    tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert "unknown tool" in str(tool_msgs[0].content)


def test_run_agent_turn_respects_max_steps() -> None:
    looping_reply = AIMessage(
        content="",
        tool_calls=[
            {"name": "calculator", "args": {"expression": "1 + 1"}, "id": "call_loop"}
        ],
    )
    llm = FakeBoundLLM([looping_reply, looping_reply, looping_reply])
    messages: list[BaseMessage] = [HumanMessage(content="Loop forever")]

    reply = run_agent_turn(llm, messages, {"calculator": calculator}, max_steps=2)
    assert llm.calls == 2
    assert "Stopped after 2 tool steps" in str(reply.content)


def test_run_agent_turn_retries_on_invalid_tool_calls() -> None:
    llm = FakeBoundLLM(
        [
            AIMessage(
                content="",
                invalid_tool_calls=[
                    {
                        "name": "calculator",
                        "args": "{bad json",
                        "id": "bad_1",
                        "error": "JSONDecodeError",
                    }
                ],
            ),
            AIMessage(content="42"),
        ]
    )
    messages: list[BaseMessage] = [HumanMessage(content="Compute 40 + 2")]

    reply = run_agent_turn(llm, messages, {"calculator": calculator}, max_steps=5)
    assert reply.content == "42"
    assert llm.calls == 2


def test_run_agent_turn_handles_missing_tool_call_id() -> None:
    llm = FakeBoundLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculator",
                        "args": {"expression": "2 + 2"},
                        "id": None,
                    }
                ],
            ),
            AIMessage(content="4"),
        ]
    )
    messages: list[BaseMessage] = [HumanMessage(content="2 + 2?")]

    reply = run_agent_turn(llm, messages, {"calculator": calculator}, max_steps=5)
    assert reply.content == "4"
    tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].tool_call_id == "call_0_0"
    assert tool_msgs[0].content == "4"
