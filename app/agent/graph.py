"""The agent: a small explicit LangGraph.

    START -> agent -> (tool calls?) -> tools -> agent -> ... -> END

Explicit nodes (instead of a prebuilt helper) so every step shows up by name in traces, and so the
"decide which tool(s) to use" behaviour is plainly the model's tool-calling loop, not hidden routing.
State = the message list, persisted per conversation by the checkpointer (thread_id = conversation_id).
"""
from __future__ import annotations

from typing import Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from ..config import today
from .prompts import build_system_prompt

MAX_GRAPH_STEPS = 14  # recursion limit: ~6 tool round-trips, then give up instead of looping


def build_graph(llm: BaseChatModel, tools: Sequence[BaseTool], checkpointer):
    llm_with_tools = llm.bind_tools(list(tools))
    has_docs = any(t.name == "search_documents" for t in tools)

    async def agent(state: MessagesState):
        # The system prompt is rebuilt every call (so dates are always right) and is NOT stored in state.
        system = SystemMessage(content=build_system_prompt(today(), has_docs=has_docs))
        response = await llm_with_tools.ainvoke([system, *state["messages"]])
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(list(tools)))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer)
