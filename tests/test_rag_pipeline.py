from types import SimpleNamespace

from app.services import rag_service
from app.services.retrieval_service import bm25_rank, retrieve_relevant_chunks


class _FakeCompletions:
    def __init__(self, reply_text: str):
        self.reply_text = reply_text
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        if kwargs.get("stream"):
            tokens = [self.reply_text[i : i + 12] for i in range(0, len(self.reply_text), 12)]
            return [
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=tok))])
                for tok in tokens
            ]
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply_text))]
        )


class _FakeOpenAI:
    def __init__(self, reply_text: str):
        self.chat = SimpleNamespace(completions=_FakeCompletions(reply_text))


def test_hybrid_retrieval_accuracy_and_user_isolation(client, auth_headers, second_auth_headers):
    doc1 = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={
            "file": (
                "api_errors.md",
                b"# Error Codes\n\nERR_QUOTA_902 indicates the tenant exceeded 1000 requests per minute.",
                "text/markdown",
            )
        },
    ).json()
    doc2 = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={
            "file": (
                "vacation.txt",
                b"Full-time staff receive 15 vacation days and 5 wellness days annually.",
                "text/plain",
            )
        },
    ).json()

    alice = client.get("/api/v1/auth/me", headers=auth_headers).json()
    bob = client.get("/api/v1/auth/me", headers=second_auth_headers).json()

    # Exact identifier + semantic query should rank api_errors.md first
    hits = retrieve_relevant_chunks(alice["id"], "What does ERR_QUOTA_902 mean?", top_k=2)
    assert hits
    assert hits[0]["document_id"] == doc1["id"]
    assert hits[0]["score"] > 0.2

    # Scoped retrieval respects document_ids
    scoped = retrieve_relevant_chunks(
        alice["id"], "vacation days", top_k=2, document_ids=[doc2["id"]]
    )
    assert scoped
    assert all(item["document_id"] == doc2["id"] for item in scoped)

    # User B cannot retrieve User A's chunks
    bob_hits = retrieve_relevant_chunks(bob["id"], "ERR_QUOTA_902", top_k=5)
    assert bob_hits == []


def test_bm25_ranks_exact_keyword_match_highest():
    chunks = [
        {"id": "1", "text": "General cloud deployment instructions for Kubernetes clusters."},
        {"id": "2", "text": "Error code X99_TIMEOUT occurs when Redis connection pools exhaust."},
    ]
    ranked = bm25_rank("X99_TIMEOUT Redis", chunks)
    assert ranked[0][0]["id"] == "2"
    assert ranked[0][1] > ranked[1][1]


def test_summarize_and_compare_documents(client, auth_headers, monkeypatch):
    d1 = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={"file": ("plan_a.txt", b"Plan A costs $20 per month and includes 50GB storage.", "text/plain")},
    ).json()
    d2 = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={"file": ("plan_b.txt", b"Plan B costs $49 per month and includes 500GB storage.", "text/plain")},
    ).json()

    fake_client = _FakeOpenAI("Grounded AI synthesis [1].")
    monkeypatch.setattr(rag_service, "get_openai_client", lambda: fake_client)

    summary_res = client.post(
        f"/api/v1/documents/{d1['id']}/summarize",
        headers=auth_headers,
        json={"style": "executive"},
    )
    assert summary_res.status_code == 200
    assert "Grounded AI synthesis" in summary_res.json()["summary"]

    compare_res = client.post(
        "/api/v1/documents/compare",
        headers=auth_headers,
        json={"document_ids": [d1["id"], d2["id"]], "focus_topic": "pricing and storage"},
    )
    assert compare_res.status_code == 200
    body = compare_res.json()
    assert len(body["documents"]) == 2
    assert len(body["sources"]) >= 2


def test_openai_error_distinguishes_quota_from_rate_limit():
    import httpx
    from openai import RateLimitError

    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    resp = httpx.Response(429, request=req)

    quota_err = RateLimitError(
        "Error code: 429 - You have no credits remaining.",
        response=resp,
        body={"error": {"code": "insufficient_quota"}},
    )
    handled_quota = rag_service._handle_openai_error(quota_err)
    assert "quota or credits exhausted" in str(handled_quota).lower()

    rpm_err = RateLimitError(
        "Rate limit reached for requests per min.",
        response=resp,
        body={"error": {"code": "rate_limit_exceeded"}},
    )
    handled_rpm = rag_service._handle_openai_error(rpm_err)
    assert "rate limit reached" in str(handled_rpm).lower()
