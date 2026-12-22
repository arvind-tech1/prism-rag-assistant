from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Generator
from typing import Any


class ProviderError(RuntimeError):
    """Base exception for LLM and embedding provider errors."""


class ProviderConfigurationError(ProviderError):
    """Raised when provider configuration or credentials are missing or invalid."""


class ProviderUnavailableError(ProviderError):
    """Raised when a local or remote model/service is unreachable or missing."""


class ProviderExecutionError(ProviderError):
    """Raised when a provider fails during inference or embedding execution."""


class BaseEmbeddingProvider(ABC):
    provider_name: str
    model_name: str

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized embedding vectors for a batch of texts."""

    def embed_query(self, text: str) -> list[float]:
        vectors = self.embed_texts([text])
        return vectors[0] if vectors else []

    @abstractmethod
    def health_check(self) -> dict[str, Any]:
        """Return provider and model readiness metadata."""


class BaseLLMProvider(ABC):
    provider_name: str
    model_name: str

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> str:
        """Generate a complete chat response from structured messages."""

    @abstractmethod
    def stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> Generator[str, None, None]:
        """Stream response text tokens from structured messages."""

    @abstractmethod
    def health_check(self) -> dict[str, Any]:
        """Return provider and model availability metadata."""
