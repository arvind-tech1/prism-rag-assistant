from types import SimpleNamespace

from app.services import rag_service


class _FakeCompletions:
    def __init__(self, reply: str, should_fail: bool = False):
        self.reply = reply
        self.should_fail = should_fail

    def create(self, **kwargs):
        if self.should_fail:
            raise RuntimeError("Upstream provider error")
        if kwargs.get("stream"):
            return [
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=tok))])
                for tok in [self.reply[:15], self.reply[15:]]
                if tok
            ]
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))]
        )


def test_chat_lifecycle_ask_stream_and_feedback(client, auth_headers, monkeypatch):
    doc = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={"file": ("handbook.txt", b"Core working hours are 10 AM to 4 PM UTC.", "text/plain")},
    ).json()

    chat_res = client.post(
        "/api/v1/chats",
        headers=auth_headers,
        json={"title": "Handbook Q&A", "document_ids": [doc["id"]]},
    )
    assert chat_res.status_code == 201
    chat_id = chat_res.json()["id"]

    fake = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions("Core hours are 10 AM to 4 PM UTC [1].")))
    monkeypatch.setattr(rag_service, "get_openai_client", lambda: fake)

    ask_res = client.post(
        f"/api/v1/chats/{chat_id}/ask",
        headers=auth_headers,
        json={"question": "What are core working hours?"},
    )
    assert ask_res.status_code == 200
    ask_data = ask_res.json()
    assert "Core hours" in ask_data["answer"]
    assert ask_data["sources"][0]["filename"] == "handbook.txt"
    msg_id = ask_data["message_id"]

    # Feedback persistence
    fb_res = client.patch(
        f"/api/v1/chats/{chat_id}/messages/{msg_id}/feedback",
        headers=auth_headers,
        json={"feedback": "up"},
    )
    assert fb_res.status_code == 200
    assert fb_res.json()["feedback"] == "up"

    # Streaming response
    stream_res = client.post(
        f"/api/v1/chats/{chat_id}/ask/stream",
        headers=auth_headers,
        json={"question": "Can you repeat that?"},
    )
    assert stream_res.status_code == 200
    assert "text/event-stream" in stream_res.headers["content-type"]
    assert "event: sources" in stream_res.text
    assert "event: token" in stream_res.text
    assert "event: done" in stream_res.text

    # Rename & delete chat
    rename_res = client.patch(
        f"/api/v1/chats/{chat_id}",
        headers=auth_headers,
        json={"title": "Updated Title"},
    )
    assert rename_res.status_code == 200
    assert rename_res.json()["title"] == "Updated Title"

    del_res = client.delete(f"/api/v1/chats/{chat_id}", headers=auth_headers)
    assert del_res.status_code == 204


def test_failed_ask_does_not_leave_dangling_user_message(client, auth_headers, monkeypatch):
    client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={"file": ("doc.txt", b"Quarterly revenue increased by 24 percent.", "text/plain")},
    )
    chat_id = client.post("/api/v1/chats", headers=auth_headers, json={"title": "Finance"}).json()["id"]

    def failing_answer(*args, **kwargs):
        raise rag_service.LLMProviderError("Provider timeout")

    monkeypatch.setattr("app.api.v1.chats.answer_question", failing_answer)

    res = client.post(
        f"/api/v1/chats/{chat_id}/ask",
        headers=auth_headers,
        json={"question": "What was revenue growth?"},
    )
    assert res.status_code == 502

    msgs = client.get(f"/api/v1/chats/{chat_id}/messages", headers=auth_headers).json()
    assert msgs == []


def test_chat_isolation_and_health_endpoints(client, auth_headers, second_auth_headers):
    doc = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={"file": ("a.txt", b"Alice private data", "text/plain")},
    ).json()
    chat_id = client.post("/api/v1/chats", headers=auth_headers, json={"title": "Alice Chat"}).json()["id"]

    # Bob cannot access Alice's chat or scope his chat to Alice's doc
    assert client.get(f"/api/v1/chats/{chat_id}/messages", headers=second_auth_headers).status_code == 404
    assert client.post(
        f"/api/v1/chats/{chat_id}/ask",
        headers=second_auth_headers,
        json={"question": "Tell me secrets"},
    ).status_code == 404
    assert client.post(
        "/api/v1/chats",
        headers=second_auth_headers,
        json={"title": "Bob Hijack", "document_ids": [doc["id"]]},
    ).status_code == 404

    assert client.get("/health").status_code == 200
    ready = client.get("/health/ready")
    assert ready.status_code == 200
    assert ready.json()["checks"]["database"]["status"] == "ok"
    assert ready.json()["checks"]["vector_store"]["status"] == "ok"
    assert client.get("/").status_code == 200
