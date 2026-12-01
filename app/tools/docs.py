"""Tools for uploaded documents. Built by a factory so they share the app's embedder.

The user scope comes from the LangGraph run config (configurable.user_id), NOT from model-supplied
arguments: the model can never ask for another user's documents."""
from __future__ import annotations

import json

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from ..db import connect
from ..observability import span
from ..retrieval import search


def _user_id(config: RunnableConfig | None) -> str:
    return ((config or {}).get("configurable") or {}).get("user_id", "demo")


class SearchDocsInput(BaseModel):
    query: str = Field(..., min_length=2, max_length=300,
                       description="The topic or terms you need, e.g. 'exclamation marks' or 'approved calls to action'. "
                                   "Do not include the document's name here (use `filename` for that).")
    filename: str | None = Field(None, description="Restrict the search to one uploaded file, e.g. 'brand_guide.pdf'.")
    top_k: int = Field(6, ge=1, le=15, description="How many passages to return. Use 10-15 for overview questions "
                       "such as 'what are the main rules?'.")


class NoArgs(BaseModel):
    pass


SEARCH_DESCRIPTION = """Search the documents the user uploaded (brand guides, briefs, notes). Returns the most relevant
passages, each with a `citation` such as 'brand_guide.pdf, p.2' or 'brief.txt, lines 10-18 (section: Audience)'.
Cite that string exactly when you use a passage. If `results` is empty, the documents do not cover the topic:
say so plainly; never answer from general knowledge as if it came from the document."""


def make_doc_tools(embedder) -> list[StructuredTool]:
    def search_documents(query: str, filename: str | None = None, top_k: int = 6,
                         config: RunnableConfig = None) -> str:
        user_id = _user_id(config)
        with span("retrieval.search", query=query, user_id=user_id, filename=filename or ""):
            res = search(query, user_id, embedder, top_k=top_k, filename=filename)
        payload: dict = {"query": query, "chunks_searched": res["searched_chunks"]}
        if res["notes"]:
            payload["notes"] = res["notes"]
        if not res["passages"]:
            payload["results"] = []
            payload["message"] = ("No passage in the uploaded documents is relevant to this query. "
                                  "Tell the user the documents don't cover it.")
        else:
            payload["results"] = [{"citation": p.citation, "text": p.text} for p in res["passages"]]
        return json.dumps(payload, ensure_ascii=False)

    def list_documents(config: RunnableConfig = None) -> str:
        user_id = _user_id(config)
        conn = connect(readonly=True)
        try:
            rows = conn.execute(
                "SELECT filename, status, n_pages, n_chunks, created_at, error FROM uploads "
                "WHERE user_id = ? ORDER BY created_at DESC LIMIT 30", (user_id,)).fetchall()
        finally:
            conn.close()
        docs = [{"filename": r["filename"], "status": r["status"], "pages": r["n_pages"],
                 "passages": r["n_chunks"], "uploaded_at": r["created_at"],
                 **({"error": r["error"]} if r["error"] else {})} for r in rows]
        msg = None if docs else "The user has not uploaded any documents yet."
        return json.dumps({"documents": docs, **({"message": msg} if msg else {})})

    return [
        StructuredTool.from_function(func=search_documents, name="search_documents",
                                     description=SEARCH_DESCRIPTION, args_schema=SearchDocsInput),
        StructuredTool.from_function(func=list_documents, name="list_documents",
                                     description="List the documents the user has uploaded and whether each is ready "
                                                 "to search. Use when asked what was uploaded or before assuming a file exists.",
                                     args_schema=NoArgs),
    ]
