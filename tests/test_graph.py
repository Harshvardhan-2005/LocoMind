"""Tests for the stateful LangGraph agent loop."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from locomind.graph import build_graph
from locomind.tools.calculator import calculator


class FakeGraphLLM:
    """Minimal fake LLM returning scripted AIMessage responses."""

    def __init__(self, replies: list[AIMessage]) -> None:
        self._replies = list(replies)
        self.calls = 0

    def invoke(self, messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        reply = self._replies[self.calls]
        self.calls += 1
        return reply


def test_graph_direct_answer() -> None:
    llm = FakeGraphLLM([AIMessage(content="Hi there!")])
    app = build_graph(llm, [calculator], max_steps=5)

    result = app.invoke({"messages": [HumanMessage(content="Hello")], "steps": 0})
    assert result["steps"] == 1
    assert result["messages"][-1].content == "Hi there!"


def test_graph_executes_tool_and_loops_back_to_agent() -> None:
    llm = FakeGraphLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "calculator", "args": {"expression": "15 * 24"}, "id": "c1"}
                ],
            ),
            AIMessage(content="15 * 24 is 360."),
        ]
    )
    app = build_graph(llm, [calculator], max_steps=5)

    result = app.invoke(
        {"messages": [HumanMessage(content="What is 15 * 24?")], "steps": 0}
    )
    assert llm.calls == 2
    assert result["steps"] == 2
    assert result["messages"][-1].content == "15 * 24 is 360."
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].content == "360"


def test_graph_stops_at_max_steps() -> None:
    loop_msg = AIMessage(
        content="",
        tool_calls=[{"name": "calculator", "args": {"expression": "1 + 1"}, "id": "c_loop"}],
    )
    llm = FakeGraphLLM([loop_msg, loop_msg, loop_msg])
    app = build_graph(llm, [calculator], max_steps=2)

    result = app.invoke({"messages": [HumanMessage(content="Loop")], "steps": 0})
    assert llm.calls == 2
    assert result["steps"] == 2
