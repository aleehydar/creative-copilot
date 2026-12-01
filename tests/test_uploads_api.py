import json
import shutil
import time
import uuid
from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.language_models.chat_models import BaseChatModel

from app.api.main import create_app
from app.config import get_settings
from app.db import connect, init_db
from app.ingestion.embeddings import HashEmbedder
from tests.fakes import ScriptedToolModel

SAMPLES = Path(__file__).resolve().parent.parent / "sample_docs"


def client(llm=ScriptedToolModel):
    return TestClient(create_app(llm_factory=llm, embedder_factory=lambda: HashEmbedder()))


def upload(c, path: Path, user="demo", name=None, content=None, ctype="application/octet-stream"):
    data = content if content is not None else path.read_bytes()
    return c.post("/api/uploads", files={"file": (name or path.name, data, ctype)}, data={"user_id": user})


def wait_ready(c, uid, user="demo", timeout=10):
    end = time.time() + timeout
    while time.time() < end:
        s = c.get(f"/api/uploads/{uid}", params={"user_id": user}).json()
        if s["status"] in ("ready", "failed"):
            return s
        time.sleep(0.05)
    raise AssertionError("upload did not finish")


def test_upload_returns_202_then_status_reaches_ready():
    with client() as c:
        r = upload(c, SAMPLES / "brand_guide.pdf")
        assert r.status_code == 202 and r.json()["status"] in ("queued", "processing", "ready")
        s = wait_ready(c, r.json()["upload_id"])
        assert s["status"] == "ready" and s["n_pages"] == 3 and s["n_chunks"] >= 10
        assert [u["filename"] for u in c.get("/api/uploads").json()] == ["brand_guide.pdf"]


def test_text_file_upload():
    with client() as c:
        s = wait_ready(c, upload(c, SAMPLES / "campaign_brief.txt").json()["upload_id"])
        assert s["status"] == "ready" and s["n_pages"] is None


def test_rejects_bad_uploads(monkeypatch):
    with client() as c:
        assert upload(c, None, name="x.exe", content=b"MZ....").status_code == 400
        assert upload(c, None, name="fake.pdf", content=b"hello, not a pdf").status_code == 400
        assert upload(c, None, name="empty.txt", content=b"").status_code == 400
        assert upload(c, None, name="bin.txt", content=b"abc\x00\x01\x02").status_code == 400
        assert upload(c, None, name="../../etc/passwd.txt", content=b"fine text").json()["filename"] == "passwd.txt"
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    with client() as c:
        assert upload(c, None, name="big.txt", content=b"a" * (1024 * 1024 + 1)).status_code == 413


def test_corrupt_pdf_reports_failure_in_status():
    with client() as c:
        uid = upload(c, None, name="bad.pdf", content=b"%PDF-1.4 garbage").json()["upload_id"]
        s = wait_ready(c, uid)
        assert s["status"] == "failed" and s["error"]


def test_other_users_cannot_read_status():
    with client() as c:
        uid = upload(c, SAMPLES / "brand_guide.pdf", user="alice").json()["upload_id"]
        wait_ready(c, uid, "alice")
        assert c.get(f"/api/uploads/{uid}", params={"user_id": "bob"}).status_code == 404
        assert c.get("/api/uploads", params={"user_id": "bob"}).json() == []


def test_unfinished_uploads_are_requeued_after_restart():
    # Simulate a crash: a row left in 'processing' with its file on disk, before the app starts.
    init_db()
    uid = uuid.uuid4().hex[:12]
    dest = get_settings().uploads_dir / uid / "brand_guide.pdf"
    dest.parent.mkdir(parents=True)
    shutil.copy(SAMPLES / "brand_guide.pdf", dest)
    conn = connect()
    conn.execute("INSERT INTO uploads (upload_id, user_id, filename, stored_path, content_type, size_bytes, status, stage) "
                 "VALUES (?, 'demo', 'brand_guide.pdf', ?, 'pdf', ?, 'processing', 'embedding')",
                 (uid, str(dest), dest.stat().st_size))
    conn.commit(); conn.close()
    with client() as c:
        assert wait_ready(c, uid)["status"] == "ready"


def test_debug_search_shows_scores():
    with client() as c:
        wait_ready(c, upload(c, SAMPLES / "brand_guide.pdf").json()["upload_id"])
        res = c.get("/api/debug/search", params={"q": "competitors"}).json()
        assert res["results"][0]["citation"].startswith("brand_guide.pdf, p.2") and res["results"][0]["keyword_hit"]
        assert c.get("/api/debug/search", params={"q": "discounts"}).json()["results"] == []


# --- the agent really is scoped to the calling user (config -> ToolNode -> tool) -----------------
class DocSearchModel(BaseChatModel):
    @property
    def _llm_type(self):
        return "doc-scripted"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        last = [m for m in messages if m.type != "system"][-1]
        if isinstance(last, ToolMessage):
            data = json.loads(last.content)
            ans = data["results"][0]["citation"] if data["results"] else "NOT COVERED"
            msg = AIMessage(content=ans)
        else:
            msg = AIMessage(content="", tool_calls=[{"name": "search_documents", "id": "c1",
                                                     "args": {"query": "exclamation marks in hooks"}}])
        return ChatResult(generations=[ChatGeneration(message=msg)])


def test_agent_searches_only_the_callers_documents():
    with client(DocSearchModel) as c:
        wait_ready(c, upload(c, SAMPLES / "brand_guide.pdf", user="alice").json()["upload_id"], "alice")
        mine = c.post("/api/chat", json={"message": "what about exclamation marks?", "user_id": "alice"}).json()
        assert mine["answer"].startswith("brand_guide.pdf, p.1 (Rule 3")
        assert mine["steps"][0]["tool"] == "search_documents"
        theirs = c.post("/api/chat", json={"message": "what about exclamation marks?", "user_id": "bob"}).json()
        assert theirs["answer"] == "NOT COVERED"


def test_conversations_are_private_to_their_owner():
    with client() as c:
        cid = c.post("/api/chat", json={"message": "hi", "user_id": "alice"}).json()["conversation_id"]
        assert c.get(f"/api/conversations/{cid}/messages", params={"user_id": "alice"}).status_code == 200
        assert c.get(f"/api/conversations/{cid}/messages", params={"user_id": "bob"}).status_code == 404
        assert c.post("/api/chat", json={"message": "hi", "conversation_id": cid, "user_id": "bob"}).status_code == 404
