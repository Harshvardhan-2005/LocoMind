"""Stateful LangGraph agent loop with conditional tool routing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from locomind.llm import ChatModelLike, FallbackLLM


class AgentState(TypedDict):
    """State passed between nodes in the stateful agent graph."""

    messages: Annotated[list[BaseMessage], add_messages]
    steps: int
    backend: str


def build_graph(
    llm_with_tools: ChatModelLike | FallbackLLM,
    tools: Sequence[BaseTool],
    *,
    max_steps: int = 5,
) -> CompiledStateGraph:
    """Build and compile the stateful LangGraph agent graph.

    Topology:
        START -> agent -> (tools -> agent)* -> END
    """

    def agent_node(state: AgentState) -> dict[str, object]:
        if isinstance(llm_with_tools, FallbackLLM):
            res = llm_with_tools.invoke_with_meta(state["messages"])
            reply = res.message
            backend = res.backend
        else:
            reply = llm_with_tools.invoke(state["messages"])
            backend = "direct"

        if not isinstance(reply, AIMessage):
            raise TypeError(f"Expected AIMessage, got {type(reply).__name__}")
        return {
            "messages": [reply],
            "steps": state.get("steps", 0) + 1,
            "backend": backend,
        }

    def route_after_agent(state: AgentState) -> str:
        last_msg = state["messages"][-1]
        if (
            isinstance(last_msg, AIMessage)
            and last_msg.tool_calls
            and state.get("steps", 0) < max_steps
        ):
            return "tools"
        return END

    tool_node = ToolNode(tools, handle_tool_errors=True)

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", END: END},
    )
    graph.add_edge("tools", "agent")

    return graph.compile()
