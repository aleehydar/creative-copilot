"""HTTP API. Thin on purpose: validation, turn execution, error mapping. Logic lives elsewhere."""
from __future__ import annotations

import asyncio
import logging
import re
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, Field

from ..agent.graph import MAX_GRAPH_STEPS, build_graph
from ..agent.llm import get_chat_model
from ..config import get_settings
from ..db import connect, init_db
from ..ingestion.embeddings import get_embedder
from ..ingestion.worker import IngestionWorker
from ..retrieval import search as retrieval_search
from ..seed import seed_database
from ..tools import ALL_TOOLS
from ..tools.docs import make_doc_tools

log = logging.getLogger("copilot")

ALLOWED_EXTENSIONS = {".pdf": "pdf", ".txt": "text", ".md": "text"}


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    conversation_id: str | None = Field(None, max_length=64)
    user_id: str = Field("demo", max_length=64)


def text_of(content) -> str:
    """Gemini may return content as a list of blocks; flatten to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b if isinstance(b, str) else b.get("text", "") if isinstance(b, dict) and b.get("type") == "text" else ""
            for b in content
        )
    return str(content)


def serialize(messages: list[BaseMessage]) -> list[dict]:
    out: list[dict] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            out.append({"role": "user", "content": text_of(m.content)})
        elif isinstance(m, AIMessage):
            out.append({
                "role": "assistant",
                "content": text_of(m.content),
                "tool_calls": [{"name": c["name"], "args": c["args"]} for c in (m.tool_calls or [])],
            })
        elif isinstance(m, ToolMessage):
            out.append({"role": "tool", "name": m.name, "content": text_of(m.content)})
    return out


def summarise_turn(msgs: list[BaseMessage]) -> dict:
    """Pull answer / steps / token usage for the messages produced by one turn."""
    last_human = max(i for i, m in enumerate(msgs) if isinstance(m, HumanMessage))
    turn = msgs[last_human + 1:]
    answer = ""
    for m in reversed(turn):
        if isinstance(m, AIMessage) and not m.tool_calls:
            answer = text_of(m.content)
            break
    steps = [{"tool": c["name"], "args": c["args"]} for m in turn if isinstance(m, AIMessage) for c in m.tool_calls]
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "llm_calls": 0}
    for m in turn:
        if isinstance(m, AIMessage):
            usage["llm_calls"] += 1
            u = m.usage_metadata or {}
            for k in ("input_tokens", "output_tokens", "total_tokens"):
                usage[k] += u.get(k, 0)
    return {"answer": answer, "steps": steps, "usage": usage}


def classify_error(exc: Exception) -> tuple[int, str]:
    text = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, GraphRecursionError):
        return 500, "The agent took too many steps without finishing. Try rephrasing the question."
    if "429" in text or "RESOURCE_EXHAUSTED" in text or "rate limit" in text.lower():
        return 503, "The model API is rate-limited right now (free tier). Wait a few seconds and retry."
    if "API key" in text or "API_KEY" in text or "PERMISSION_DENIED" in text or "401" in text:
        return 500, "The LLM credentials were rejected. Check the API key in .env."
    return 502, "The model call failed. See server logs for details."


def safe_filename(name: str) -> str:
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", Path(name or "").name).strip(" .")[:120]
    return base or "upload"


def upload_dict(r) -> dict:
    return {k: r[k] for k in ("upload_id", "filename", "status", "stage", "n_pages", "n_chunks",
                              "error", "warning", "size_bytes", "created_at", "updated_at")}


def create_app(llm_factory: Callable = get_chat_model, embedder_factory: Callable = get_embedder) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = get_settings()
        init_db()
        seeded = seed_database()  # no-op when the table already has rows
        if seeded:
            log.info("Seeded %d synthetic ads", seeded)
        embedder = embedder_factory()
        app.state.worker = IngestionWorker(embedder)
        await app.state.worker.start()
        tools = [*ALL_TOOLS, *make_doc_tools(embedder)]
        app.state.embedder = embedder
        async with AsyncSqliteSaver.from_conn_string(settings.checkpoint_db_path) as saver:
            app.state.graph = build_graph(llm_factory(), tools, saver)
            app.state.locks = defaultdict(asyncio.Lock)
            try:
                yield
            finally:
                await app.state.worker.stop()

    app = FastAPI(title="Creative Copilot", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    # ------------------------------------------------------------------ chat
    def _check_owner(conn, cid: str, user_id: str) -> None:
        row = conn.execute("SELECT user_id FROM conversations WHERE conversation_id = ?", (cid,)).fetchone()
        if row is not None and row["user_id"] != user_id:
            raise HTTPException(status_code=404, detail="Unknown conversation")

    @app.post("/api/chat")
    async def chat(req: ChatRequest):
        cid = req.conversation_id or str(uuid.uuid4())
        conn = connect()
        try:
            _check_owner(conn, cid, req.user_id)
            conn.execute(
                "INSERT OR IGNORE INTO conversations (conversation_id, user_id, title) VALUES (?, ?, ?)",
                (cid, req.user_id, req.message[:60]),
            )
            conn.commit()
        finally:
            conn.close()

        config = {"configurable": {"thread_id": cid, "user_id": req.user_id}, "recursion_limit": MAX_GRAPH_STEPS}
        # One in-flight turn per conversation: two concurrent turns would interleave in the same thread.
        async with app.state.locks[cid]:
            try:
                result = await app.state.graph.ainvoke({"messages": [HumanMessage(content=req.message)]}, config)
            except Exception as exc:  # noqa: BLE001 - mapped to a clean HTTP error below
                log.exception("chat turn failed (conversation %s)", cid)
                status, detail = classify_error(exc)
                raise HTTPException(status_code=status, detail=detail) from exc
        return {"conversation_id": cid, **summarise_turn(result["messages"])}

    @app.get("/api/conversations")
    async def list_conversations(user_id: str = "demo"):
        conn = connect()
        try:
            rows = conn.execute(
                "SELECT conversation_id, title, created_at FROM conversations WHERE user_id = ? "
                "ORDER BY created_at DESC LIMIT 50", (user_id,)).fetchall()
        finally:
            conn.close()
        return [dict(r) for r in rows]

    @app.get("/api/conversations/{conversation_id}/messages")
    async def get_messages(conversation_id: str, user_id: str = "demo"):
        conn = connect()
        try:
            _check_owner(conn, conversation_id, user_id)
        finally:
            conn.close()
        state = await app.state.graph.aget_state({"configurable": {"thread_id": conversation_id}})
        if not state.values:
            raise HTTPException(status_code=404, detail="Unknown conversation")
        return {"conversation_id": conversation_id, "messages": serialize(state.values["messages"])}

    # --------------------------------------------------------------- uploads
    @app.post("/api/uploads", status_code=202)
    async def create_upload(file: UploadFile = File(...), user_id: str = Form("demo")):
        settings = get_settings()
        name = safe_filename(file.filename or "")
        ext = Path(name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(400, f"Unsupported file type {ext or '(none)'}. Upload a PDF, .txt or .md file.")
        max_bytes = settings.max_upload_mb * 1024 * 1024
        data = await file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, f"File too large (limit {settings.max_upload_mb} MB).")
        if not data:
            raise HTTPException(400, "The file is empty.")
        kind = ALLOWED_EXTENSIONS[ext]
        if kind == "pdf" and not data.startswith(b"%PDF-"):
            raise HTTPException(400, "This does not look like a PDF file.")
        if kind == "text" and b"\x00" in data[:4096]:
            raise HTTPException(400, "This looks like a binary file, not text.")

        upload_id = uuid.uuid4().hex[:12]
        folder = settings.uploads_dir / upload_id
        folder.mkdir(parents=True)
        path = folder / name
        path.write_bytes(data)
        conn = connect()
        try:
            conn.execute(
                "INSERT INTO uploads (upload_id, user_id, filename, stored_path, content_type, size_bytes, status, stage) "
                "VALUES (?, ?, ?, ?, ?, ?, 'queued', 'queued')",
                (upload_id, user_id, name, str(path), kind, len(data)))
            conn.commit()
            row = conn.execute("SELECT * FROM uploads WHERE upload_id = ?", (upload_id,)).fetchone()
        finally:
            conn.close()
        app.state.worker.enqueue(upload_id)   # processing happens in the background; client polls status
        return upload_dict(row)

    @app.get("/api/uploads")
    async def list_uploads(user_id: str = "demo"):
        conn = connect()
        try:
            rows = conn.execute("SELECT * FROM uploads WHERE user_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 50",
                                (user_id,)).fetchall()
        finally:
            conn.close()
        return [upload_dict(r) for r in rows]

    @app.get("/api/uploads/{upload_id}")
    async def get_upload(upload_id: str, user_id: str = "demo"):
        conn = connect()
        try:
            row = conn.execute("SELECT * FROM uploads WHERE upload_id = ? AND user_id = ?", (upload_id, user_id)).fetchone()
        finally:
            conn.close()
        if row is None:
            raise HTTPException(404, "Unknown upload")
        return upload_dict(row)

    @app.get("/api/debug/search")
    async def debug_search(q: str, user_id: str = "demo", top_k: int = 8, filename: str | None = None,
                           min_semantic: float | None = None):
        """Shows scores so you can calibrate MIN_SEMANTIC_SCORE for your own documents."""
        res = await asyncio.to_thread(retrieval_search, q, user_id, app.state.embedder, top_k=top_k,
                                      filename=filename, min_semantic=min_semantic)
        return {"notes": res["notes"], "chunks_searched": res["searched_chunks"], "results": [
            {"citation": p.citation, "rrf": round(p.score, 4), "cosine": None if p.cosine is None else round(p.cosine, 3),
             "keyword_hit": p.keyword_hit, "text": p.text[:200]} for p in res["passages"]]}

    return app


app = create_app()
