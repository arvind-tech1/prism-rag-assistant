import json
from types import SimpleNamespace

import httpx
import pytest

from app.core.config import settings
from app.services import rag_service, vector_service
from app.services.providers import (
    LocalSentenceTransformerEmbeddingProvider,
    OllamaLLMProvider,
    OpenAIEmbeddingProvider,
    OpenAILLMProvider,
    ProviderConfigurationError,
    ProviderExecutionError,
    ProviderUnavailableError,
    get_embedding_provider,
    get_llm_provider,
)


def test_provider_factories_select_configured_providers(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "local")
    assert isinstance(get_llm_provider(), OllamaLLMProvider)
    assert isinstance(get_embedding_provider(), LocalSentenceTransformerEmbeddingProvider)

    monkeypatch.setattr(settings, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "openai")
    assert isinstance(get_llm_provider(), OpenAILLMProvider)
    assert isinstance(get_embedding_provider(), OpenAIEmbeddingProvider)

    with pytest.raises(ProviderConfigurationError):
        get_llm_provider("unknown-provider")
    with pytest.raises(ProviderConfigurationError):
        get_embedding_provider("unknown-embedder")


def test_ollama_generate_stream_and_health_check(monkeypatch):
    def fake_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:1.5b"}]})
        if request.url.path == "/api/chat":
            payload = json.loads(request.content.decode("utf-8"))
            if payload.get("stream"):
                body = (
                    json.dumps({"message": {"content": "Local "}, "done": False}) + "\n"
                    + json.dumps({"message": {"content": "Ollama works [1]."}, "done": True}) + "\n"
                )
                return httpx.Response(200, text=body)
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": "Grounded Ollama answer [1]."}},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(fake_handler)
    real_client = httpx.Client

    def mock_client(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", mock_client)

    provider = OllamaLLMProvider(base_url="http://localhost:11434", model_name="qwen2.5:1.5b")
    health = provider.health_check()
    assert health["status"] == "ok"
    assert health["model"] == "qwen2.5:1.5b"

    reply = provider.generate([{"role": "user", "content": "Hello"}])
    assert reply == "Grounded Ollama answer [1]."

    tokens = list(provider.stream([{"role": "user", "content": "Hello"}]))
    assert "".join(tokens) == "Local Ollama works [1]."


def test_ollama_error_handling_for_unreachable_and_missing_model(monkeypatch):
    def unreachable_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    real_client = httpx.Client

    def mock_unreachable(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(unreachable_handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", mock_unreachable)
    provider = OllamaLLMProvider(base_url="http://localhost:11434", model_name="qwen2.5:1.5b")

    assert provider.health_check()["status"] == "unreachable"
    with pytest.raises(ProviderUnavailableError, match="not reachable"):
        provider.generate([{"role": "user", "content": "Hi"}])
    with pytest.raises(ProviderUnavailableError, match="not reachable"):
        list(provider.stream([{"role": "user", "content": "Hi"}]))

    def missing_model_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "llama3.2:1b"}]})
        return httpx.Response(404, json={"error": "model 'qwen2.5:1.5b' not found"})

    def mock_missing(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(missing_model_handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", mock_missing)
    assert provider.health_check()["status"] == "model_not_pulled"
    with pytest.raises(ProviderUnavailableError, match="ollama pull qwen2.5:1.5b"):
        provider.generate([{"role": "user", "content": "Hi"}])


def test_end_to_end_local_rag_with_ollama_returns_503_when_down(client, auth_headers, monkeypatch):
    client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={"file": ("local.txt", b"Local RAG uses all-MiniLM-L6-v2 embeddings.", "text/plain")},
    )
    chat_id = client.post("/api/v1/chats", headers=auth_headers, json={"title": "Local Chat"}).json()["id"]

    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")

    def fail_unreachable(*args, **kwargs):
        raise ProviderUnavailableError("Ollama is not reachable at http://localhost:11434.")

    monkeypatch.setattr(OllamaLLMProvider, "generate", fail_unreachable)
    res = client.post(
        f"/api/v1/chats/{chat_id}/ask",
        headers=auth_headers,
        json={"question": "Which embedding model is used?"},
    )
    assert res.status_code == 503
    assert "Ollama is not reachable" in res.json()["detail"]


def test_ingestion_and_query_use_same_local_embedding_model_and_detect_dimension_mismatch(client, auth_headers, monkeypatch):
    res = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={"file": ("embed.txt", b"Sentence transformers generate 384-dim embeddings.", "text/plain")},
    )
    assert res.status_code == 201

    user = client.get("/api/v1/auth/me", headers=auth_headers).json()
    hits = vector_service.search_chunks(user["id"], "384-dim embeddings", top_k=2)
    assert len(hits) == 1
    assert hits[0]["score"] > 0.3

    class _DimMismatchEmbedder:
        provider_name = "openai"
        model_name = "text-embedding-3-small"

        def embed_query(self, _text: str):
            return [0.1] * 1536

    monkeypatch.setattr(vector_service, "get_embedding_provider", lambda: _DimMismatchEmbedder())
    with pytest.raises(ProviderConfigurationError, match="dimension"):
        vector_service.search_chunks(user["id"], "384-dim embeddings", top_k=2)


def test_ollama_payload_includes_anti_repetition_and_stream_breaks_loops(monkeypatch):
    captured_payloads = []
    repeated_phrase = "Built a responsive UI with HTML, CSS, and JavaScript. "

    def fake_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(payload)
        lines = [
            json.dumps({"message": {"content": "Summary:\n"}, "done": False}),
            *[
                json.dumps({"message": {"content": repeated_phrase}, "done": False})
                for _ in range(10)
            ],
            json.dumps({"message": {"content": "tail"}, "done": True}),
        ]
        return httpx.Response(200, text="\n".join(lines) + "\n")

    real_client = httpx.Client

    def mock_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(fake_handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", mock_client)
    provider = OllamaLLMProvider(base_url="http://localhost:11434", model_name="qwen2.5:1.5b")
    streamed = "".join(provider.stream([{"role": "user", "content": "Summarize"}]))

    assert captured_payloads[0]["options"]["repeat_penalty"] >= 1.1
    assert captured_payloads[0]["options"]["num_ctx"] == settings.OLLAMA_NUM_CTX
    assert captured_payloads[0]["options"]["num_predict"] == settings.OLLAMA_MAX_TOKENS
    assert streamed.count(repeated_phrase) < 4
    assert "tail" not in streamed


def test_conversational_messages_return_concise_reply_without_calling_llm(client, auth_headers, monkeypatch):
    def fail_if_called():
        raise AssertionError("LLM should not be called for pure greetings/thanks/acks")

    monkeypatch.setattr(rag_service, "resolve_llm_provider", fail_if_called)

    chat_id = client.post("/api/v1/chats", headers=auth_headers, json={"title": "Quick"}).json()["id"]
    for phrase in ("thankyou", "ok!", "Hi"):
        res = client.post(
            f"/api/v1/chats/{chat_id}/ask",
            headers=auth_headers,
            json={"question": phrase},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["sources"] == []
        assert "\n" not in body["answer"]

    stream_res = client.post(
        f"/api/v1/chats/{chat_id}/ask/stream",
        headers=auth_headers,
        json={"question": "thanks"},
    )
    assert stream_res.status_code == 200
    assert "You're welcome!" in stream_res.text


def test_cloud_settings_normalize_postgres_url_and_cors():
    from app.core.config import Settings

    assert Settings.normalize_database_url("postgres://u:p@host:5432/db") == "postgresql+psycopg://u:p@host:5432/db"
    assert Settings.normalize_database_url("postgresql://u:p@host:5432/db") == "postgresql+psycopg://u:p@host:5432/db"
    assert Settings.parse_cors_origins("https://a.com, https://b.com") == ["https://a.com", "https://b.com"]
    assert Settings.parse_cors_origins('["https://a.com"]') == ["https://a.com"]


def test_huggingface_inference_embedding_provider(monkeypatch):
    from app.services.providers import HuggingFaceInferenceEmbeddingProvider

    def fake_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer hf_test_token"
        return httpx.Response(200, json=[[3.0, 4.0], [0.0, 5.0]])

    real_client = httpx.Client

    def mock_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(fake_handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", mock_client)
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "huggingface")
    monkeypatch.setattr(settings, "HF_TOKEN", "hf_test_token")

    provider = get_embedding_provider()
    assert isinstance(provider, HuggingFaceInferenceEmbeddingProvider)
    vecs = provider.embed_texts(["hello", "world"])
    assert len(vecs) == 2
    assert pytest.approx(vecs[0], rel=1e-4) == [0.6, 0.8]
    assert pytest.approx(vecs[1], rel=1e-4) == [0.0, 1.0]


def test_openai_embedding_batches_large_inputs_and_llm_stream_falls_back(monkeypatch):
    batch_sizes = []

    class _FakeEmbeddingsAPI:
        def create(self, model, input):
            batch_sizes.append(len(input))
            # Simulate Gemini OpenAI-compat returning index=None on multi-chunk batches
            return SimpleNamespace(
                data=[
                    SimpleNamespace(index=None if i == 0 else i, embedding=[3.0, 4.0])
                    for i in range(len(input))
                ]
            )

    emb_provider = OpenAIEmbeddingProvider(api_key="test-key", model_name="gemini-embedding-001")
    monkeypatch.setattr(
        emb_provider,
        "_client",
        lambda: SimpleNamespace(embeddings=_FakeEmbeddingsAPI()),
    )
    vectors = emb_provider.embed_texts([f"chunk {i}" for i in range(45)])
    assert len(vectors) == 45
    assert batch_sizes == [20, 20, 5]

    class _StreamFailChatCompletions:
        def create(self, **kwargs):
            if kwargs.get("stream"):
                raise RuntimeError("Stream hiccup")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Fallback non-stream answer [1]."))]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_StreamFailChatCompletions()))
    llm = OpenAILLMProvider(model_name="gemini-2.5-flash", client=fake_client)
    output = "".join(llm.stream([{"role": "user", "content": "Hi"}]))
    assert output == "Fallback non-stream answer [1]."


def test_openai_llm_404_auto_discovers_fallback_chat_model():
    from openai import NotFoundError
    from app.services.providers import llm_providers

    llm_providers._resolved_model_cache.clear()
    req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
    resp = httpx.Response(404, request=req)
    called_models = []

    class _FakeModels:
        def list(self):
            return SimpleNamespace(
                data=[
                    SimpleNamespace(id="models/gemini-embedding-001"),
                    SimpleNamespace(id="models/gemini-3.5-flash-lite"),
                    SimpleNamespace(id="models/gemini-3.8-flash"),
                ]
            )

    class _FakeCompletions:
        def create(self, **kwargs):
            called_models.append(kwargs["model"])
            if kwargs["model"] == "gemini-2.5-flash":
                raise NotFoundError("Model not found", response=resp, body=None)
            if kwargs.get("stream"):
                return [
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="Resolved OK!"))]
                    )
                ]
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Resolved OK!"))]
            )

    fake_client = SimpleNamespace(
        models=_FakeModels(),
        chat=SimpleNamespace(completions=_FakeCompletions()),
    )
    llm = OpenAILLMProvider(model_name="gemini-2.5-flash", client=fake_client)
    assert llm.generate([{"role": "user", "content": "Hi"}]) == "Resolved OK!"
    assert "".join(llm.stream([{"role": "user", "content": "Hi"}])) == "Resolved OK!"
    assert called_models == ["gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite"]
    llm_providers._resolved_model_cache.clear()
