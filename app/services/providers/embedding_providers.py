from __future__ import annotations

import logging
import math
import threading
import time
from typing import TYPE_CHECKING, Any

import httpx
from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError

from app.core.config import settings
from app.services.providers.base import (
    BaseEmbeddingProvider,
    ProviderConfigurationError,
    ProviderExecutionError,
    ProviderUnavailableError,
)

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_st_models: dict[str, Any] = {}
_openai_clients: dict[str, OpenAI] = {}


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        return vec
    return [v / norm for v in vec]


def get_sentence_transformer(model_name: str | None = None):
    name = model_name or settings.EMBEDDING_MODEL
    with _lock:
        model = _st_models.get(name)
        if model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ProviderConfigurationError(
                    "sentence-transformers is not installed in this slim cloud build. "
                    "Set EMBEDDING_PROVIDER=openai or EMBEDDING_PROVIDER=huggingface."
                ) from exc
            try:
                logger.info("Loading local sentence-transformers model: %s", name)
                model = SentenceTransformer(name)
                _st_models[name] = model
            except Exception as exc:
                raise ProviderUnavailableError(
                    f"Unable to load local embedding model '{name}': {exc}"
                ) from exc
    return model


class LocalSentenceTransformerEmbeddingProvider(BaseEmbeddingProvider):
    provider_name = "local"

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.EMBEDDING_MODEL

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = get_sentence_transformer(self.model_name)
        try:
            vectors = model.encode(
                texts,
                batch_size=64,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return vectors.tolist()
        except Exception as exc:
            logger.exception("Local embedding generation failed")
            raise ProviderExecutionError(
                f"Local embedding model '{self.model_name}' failed to encode text: {exc}"
            ) from exc

    def health_check(self) -> dict[str, Any]:
        loaded = self.model_name in _st_models
        return {
            "provider": self.provider_name,
            "model": self.model_name,
            "status": "ok",
            "loaded": loaded,
        }


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
    provider_name = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
    ):
        raw_key = api_key if api_key is not None else (settings.EMBEDDING_API_KEY or settings.OPENAI_API_KEY)
        self.api_key = (raw_key or "").strip()
        self.model_name = model_name or settings.active_embedding_model
        raw_url = base_url if base_url is not None else (settings.EMBEDDING_BASE_URL or settings.OPENAI_BASE_URL or "")
        self.base_url = raw_url.strip() or None
        self.timeout = timeout or settings.OPENAI_TIMEOUT_SECONDS

    def _client(self) -> OpenAI:
        if not self.api_key or self.api_key == "replace-with-your-key":
            raise ProviderConfigurationError(
                "OPENAI_API_KEY (or EMBEDDING_API_KEY) is required when EMBEDDING_PROVIDER=openai."
            )
        cache_key = f"{self.api_key}|{self.base_url or ''}"
        with _lock:
            client = _openai_clients.get(cache_key)
            if client is None:
                client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    timeout=self.timeout,
                    max_retries=2,
                )
                _openai_clients[cache_key] = client
        return client

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        client = self._client()
        batch_size = 20
        all_vectors: list[list[float]] = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            last_exc: Exception | None = None
            for attempt in range(3):
                try:
                    response = client.embeddings.create(model=self.model_name, input=batch)
                    # Some OpenAI-compatible providers (e.g. Gemini) return item.index=None on batches
                    if all(getattr(item, "index", None) is not None for item in response.data):
                        ordered = sorted(response.data, key=lambda item: item.index)
                    else:
                        ordered = list(response.data)
                    all_vectors.extend(_l2_normalize(list(item.embedding)) for item in ordered)
                    last_exc = None
                    break
                except AuthenticationError as exc:
                    raise ProviderConfigurationError("The configured embedding API key was rejected.") from exc
                except RateLimitError as exc:
                    last_exc = exc
                    if attempt < 2:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    raise ProviderExecutionError(
                        f"Embedding API rate limit or quota exceeded ({getattr(exc, 'status_code', 429)})."
                    ) from exc
                except (APIConnectionError, APIError) as exc:
                    last_exc = exc
                    status = getattr(exc, "status_code", None)
                    if status == 404:
                        raise ProviderConfigurationError(
                            f"Embedding model '{self.model_name}' was not found on the configured endpoint."
                        ) from exc
                    if status in (None, 429, 500, 502, 503, 504) and attempt < 2:
                        time.sleep(1.0 * (attempt + 1))
                        continue
                    logger.exception("Embedding API error for model %s", self.model_name)
                    detail = str(getattr(exc, "message", "") or exc)[:180]
                    raise ProviderExecutionError(
                        f"Embedding API error ({status or type(exc).__name__}): {detail}"
                    ) from exc
            if last_exc is not None:
                raise ProviderExecutionError(f"Embedding API failed: {last_exc}") from last_exc

        return all_vectors

    def health_check(self) -> dict[str, Any]:
        configured = bool(self.api_key and self.api_key != "replace-with-your-key")
        return {
            "provider": self.provider_name,
            "model": self.model_name,
            "status": "configured" if configured else "unconfigured",
        }


class HuggingFaceInferenceEmbeddingProvider(BaseEmbeddingProvider):
    """Lightweight API embedding provider using Hugging Face Inference Router (zero PyTorch RAM)."""

    provider_name = "huggingface"

    def __init__(
        self,
        model_name: str | None = None,
        token: str | None = None,
        timeout: float = 30.0,
    ):
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.token = (token if token is not None else (settings.HF_TOKEN or "")).strip()
        self.timeout = timeout

    def _endpoint(self) -> str:
        return f"https://router.huggingface.co/hf-inference/models/{self.model_name}/pipeline/feature-extraction"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self.token:
            raise ProviderConfigurationError(
                "HF_TOKEN is required when EMBEDDING_PROVIDER=huggingface."
            )
        headers = {"Authorization": f"Bearer {self.token}"}
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(
                    self._endpoint(),
                    headers=headers,
                    json={"inputs": texts, "options": {"wait_for_model": True}},
                )
            if resp.status_code in (401, 403):
                raise ProviderConfigurationError("Invalid HF_TOKEN for Hugging Face Inference API.")
            if resp.status_code >= 400:
                raise ProviderExecutionError(
                    f"Hugging Face embedding API returned HTTP {resp.status_code}: {resp.text[:200]}"
                )
            data = resp.json()
            if not isinstance(data, list) or not data:
                raise ProviderExecutionError("Unexpected embedding payload from Hugging Face API.")
            # Handle both 2D [batch, dim] and 3D token-level [batch, tokens, dim] responses
            vectors: list[list[float]] = []
            for item in data:
                if item and isinstance(item[0], list):
                    dim = len(item[0])
                    pooled = [sum(tok[d] for tok in item) / len(item) for d in range(dim)]
                    vectors.append(_l2_normalize(pooled))
                else:
                    vectors.append(_l2_normalize([float(v) for v in item]))
            return vectors
        except (ProviderConfigurationError, ProviderExecutionError):
            raise
        except httpx.TimeoutException as exc:
            raise ProviderExecutionError("Hugging Face embedding API timed out.") from exc
        except Exception as exc:
            raise ProviderExecutionError(f"Hugging Face embedding request failed: {exc}") from exc

    def health_check(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "model": self.model_name,
            "status": "configured" if bool(self.token) else "unconfigured",
        }


def get_embedding_provider(
    provider: str | None = None,
    model_name: str | None = None,
) -> BaseEmbeddingProvider:
    selected = (provider or settings.EMBEDDING_PROVIDER or "local").lower().strip()
    if selected in {"local", "sentence-transformers", "sentence_transformers"}:
        return LocalSentenceTransformerEmbeddingProvider(model_name=model_name)
    if selected in {"huggingface", "hf", "hf_inference"}:
        return HuggingFaceInferenceEmbeddingProvider(model_name=model_name)
    if selected == "openai":
        return OpenAIEmbeddingProvider(model_name=model_name)
    raise ProviderConfigurationError(
        f"Unsupported EMBEDDING_PROVIDER '{selected}'. Use 'local', 'huggingface', or 'openai'."
    )
