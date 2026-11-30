"""A scripted stand-in for the LLM so agent plumbing can be tested without network or API keys."""
from __future__ import annotations

import json
import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedToolModel(BaseChatModel):
    """Behaviour:
    - last message is a user turn mentioning 'follow-up' -> call query_ads for the ad_ids found in the
      EARLIER tool message (proves the history survived), sorted by cost per purchase
    - any other user turn -> call query_ads for top-5 ROAS last month
    - last message is a tool result -> final answer listing the ad_ids it saw
    """

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        history = [m for m in messages if not m.type == "system"]
        last = history[-1]
        if isinstance(last, ToolMessage):
            data = json.loads(last.content)
            ids = [r["ad_id"] for r in data["rows"]]
            msg = AIMessage(content=f"Ads: {', '.join(ids)}",
                            usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120})
        elif isinstance(last, HumanMessage) and "follow-up" in last.content:
            prev = next(m for m in reversed(history) if isinstance(m, ToolMessage))
            ids = [r["ad_id"] for r in json.loads(prev.content)["rows"]]
            msg = AIMessage(content="", tool_calls=[{
                "name": "query_ads", "id": "call_2",
                "args": {"ad_ids": ids, "sort_by": "cpa", "order": "asc", "limit": 1}}],
                usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110})
        else:
            msg = AIMessage(content="", tool_calls=[{
                "name": "query_ads", "id": "call_1",
                "args": {"launched_from": "2026-10-01", "launched_to": "2026-10-31",
                         "sort_by": "roas", "order": "desc", "limit": 5}}],
                usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110})
        return ChatResult(generations=[ChatGeneration(message=msg)])
