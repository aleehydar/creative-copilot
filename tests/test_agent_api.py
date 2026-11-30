"""Agent + API wiring with a scripted model: tool loop, usage accounting, and restart survival."""
import json

from fastapi.testclient import TestClient

from app.api.main import create_app
from tests.fakes import ScriptedToolModel


def make_client():
    return TestClient(create_app(llm_factory=ScriptedToolModel))


def test_chat_runs_tool_loop_and_reports_steps_and_usage():
    with make_client() as c:
        r = c.post("/api/chat", json={"message": "Which five ads had the best ROAS last month?"})
        assert r.status_code == 200
        body = r.json()
        assert body["answer"].startswith("Ads: AD-")
        assert body["steps"][0]["tool"] == "query_ads"
        assert body["usage"]["llm_calls"] == 2 and body["usage"]["total_tokens"] == 230


def test_conversation_survives_server_restart_and_followup_uses_earlier_tool_result():
    with make_client() as c1:
        first = c1.post("/api/chat", json={"message": "top five by roas"}).json()
        cid = first["conversation_id"]
        ids = first["answer"].removeprefix("Ads: ").split(", ")
        assert len(ids) == 5

    # "restart": a brand-new app instance (new graph, new checkpointer connection) on the same data dir
    with make_client() as c2:
        history = c2.get(f"/api/conversations/{cid}/messages").json()["messages"]
        assert [m["role"] for m in history][:2] == ["user", "assistant"]   # old turn is still there

        second = c2.post("/api/chat", json={"conversation_id": cid, "message": "follow-up: lowest cost per purchase?"}).json()
        assert second["conversation_id"] == cid
        # The scripted model could only know these IDs from the restored history:
        assert second["steps"][0]["args"]["ad_ids"] == ids
        assert second["answer"].startswith("Ads: AD-") and len(second["answer"].split(", ")) == 1


def test_unknown_conversation_is_404_and_empty_message_is_422():
    with make_client() as c:
        assert c.get("/api/conversations/nope/messages").status_code == 404
        assert c.post("/api/chat", json={"message": ""}).status_code == 422


def test_conversations_listing():
    with make_client() as c:
        cid = c.post("/api/chat", json={"message": "hello there"}).json()["conversation_id"]
        listing = c.get("/api/conversations").json()
        assert listing[0]["conversation_id"] == cid and listing[0]["title"] == "hello there"
