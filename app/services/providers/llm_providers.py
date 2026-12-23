from __future__ import annotations

import json
import logging
import threading
from collections.abc import Generator
from typing import Any

import httpx
from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError

from app.core.config import settings
from app.services.providers.base import (
    BaseLLMProvider,
    ProviderConfigurationError,
    ProviderExecutionError,
    ProviderUnavailableError,
)

logger = logging.getLogger(__name__)

_client_lock = threading.Lock()
_openai_clients: dict[str, OpenAI] = {}


def _has_repetition_loop(text: str, min_unit_len: int = 24, repeats: int = 3) -> bool:
    """Detect runaway consecutive phrase repetition common in small quantized local LLMs."""
    if len(text) < min_unit_len * repeats:
        return False
    tail = text[-480:]
    max_unit = min(140, len(tail) // repeats)
    for unit_len in range(min_unit_len, max_unit + 1):
        unit = tail[-unit_len:]
        if not unit.strip():
            continue
        if tail.endswith(unit * repeats):
            return True
    return False


def get_openai_client() -> OpenAI:
    api_key = (settings.OPENAI_API_KEY or "").strip()
    if not api_key or api_key == "replace-with-your-key":
        raise ProviderConfigurationError("OPENAI_API_KEY is not configured")
    base_url = (settings.OPENAI_BASE_URL or "").strip() or None
    cache_key = f"{api_key}|{base_url or ''}"
    with _client_lock:
        client = _openai_clients.get(cache_key)
        if client is None:
            client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=settings.OPENAI_TIMEOUT_SECONDS,
                max_retries=2,
            )
            _openai_clients[cache_key] = client
    return client


def handle_openai_error(exc: Exception) -> ProviderExecutionError | ProviderConfigurationError:
    if isinstance(exc, AuthenticationError):
        return ProviderConfigurationError("The configured OpenAI API key was rejected.")
    if isinstance(exc, RateLimitError):
        msg_lower = str(exc).lower()
        code_lower = str(getattr(exc, "code", "") or "").lower()
        if (
            "insufficient_quota" in msg_lower
            or "insufficient_quota" in code_lower
            or "no credits" in msg_lower
            or "billing" in msg_lower
        ):
            return ProviderExecutionError(
                "AI provider quota or credits exhausted. Add billing credits or switch "
                "LLM_PROVIDER=ollama in .env for free local inference."
            )
        return ProviderExecutionError("AI provider rate limit reached. Please wait a moment and try again.")
    if isinstance(exc, (APIConnectionError, APIError)):
        status = getattr(exc, "status_code", None)
        detail = str(getattr(exc, "message", "") or exc)[:180]
        return ProviderExecutionError(
            f"The AI provider returned an error ({status or type(exc).__name__}): {detail}"
        )
    return ProviderExecutionError("The AI provider could not complete the request.")


class OpenAILLMProvider(BaseLLMProvider):
    provider_name = "openai"

    def __init__(self, model_name: str | None = None, client: OpenAI | None = None):
        self.model_name = model_name or settings.OPENAI_MODEL
        self._injected_client = client

    def _client(self) -> OpenAI:
        return self._injected_client or get_openai_client()

    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> str:
        client = self._client()
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "temperature": temperature,
            "messages": messages,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        try:
            response = client.chat.completions.create(**kwargs)
            return (response.choices[0].message.content or "").strip()
        except ProviderConfigurationError:
            raise
        except Exception as exc:
            logger.exception("OpenAI completion failed")
            raise handle_openai_error(exc) from exc

    def stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> Generator[str, None, None]:
        client = self._client()
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "temperature": temperature,
            "messages": messages,
            "stream": True,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        yielded_any = False
        try:
            stream = client.chat.completions.create(**kwargs)
            for part in stream:
                choices = getattr(part, "choices", None) or []
                if not choices:
                    continue
                delta_obj = getattr(choices[0], "delta", None)
                delta = getattr(delta_obj, "content", None) if delta_obj else None
                if delta:
                    yielded_any = True
                    yield delta
        except ProviderConfigurationError:
            raise
        except (AuthenticationError, RateLimitError) as exc:
            logger.exception("OpenAI streaming auth/rate error")
            raise handle_openai_error(exc) from exc
        except Exception as exc:
            if not yielded_any:
                logger.warning("OpenAI streaming failed before first token (%s); falling back to non-streaming.", exc)
                yield self.generate(messages=messages, temperature=temperature, max_tokens=max_tokens)
                return
            logger.exception("OpenAI streaming failed")
            raise handle_openai_error(exc) from exc

    def health_check(self) -> dict[str, Any]:
        api_key = (settings.OPENAI_API_KEY or "").strip()
        configured = bool(api_key and api_key != "replace-with-your-key")
        return {
            "provider": self.provider_name,
            "model": self.model_name,
            "status": "configured" if configured else "unconfigured",
        }


class OllamaLLMProvider(BaseLLMProvider):
    provider_name = "ollama"

    def __init__(
        self,
        base_url: str | None = None,
        model_name: str | None = None,
        timeout: float | None = None,
    ):
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")
        self.model_name = model_name or settings.OLLAMA_MODEL
        self.timeout = timeout or settings.OLLAMA_TIMEOUT_SECONDS

    def _payload(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int | None,
        stream: bool,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_ctx": settings.OLLAMA_NUM_CTX,
            "num_predict": max_tokens or settings.OLLAMA_MAX_TOKENS,
            "repeat_penalty": 1.18,
            "repeat_last_n": 128,
            "top_k": 40,
            "top_p": 0.9,
        }
        return {
            "model": self.model_name,
            "messages": messages,
            "stream": stream,
            "keep_alive": settings.OLLAMA_KEEP_ALIVE,
            "options": options,
        }

    def _parse_http_error(self, response: httpx.Response) -> ProviderExecutionError | ProviderUnavailableError:
        detail = ""
        try:
            body = response.json()
            detail = str(body.get("error") or "")
        except Exception:
            detail = response.text[:300]

        if response.status_code == 404 or "not found" in detail.lower():
            return ProviderUnavailableError(
                f"Local Ollama model '{self.model_name}' is not installed. "
                f"Run 'ollama pull {self.model_name}' and try again."
            )
        return ProviderExecutionError(
            f"Ollama returned HTTP {response.status_code}: {detail or 'inference error'}"
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> str:
        url = f"{self.base_url}/api/chat"
        payload = self._payload(messages, temperature, max_tokens, stream=False)
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, json=payload)
            if response.status_code >= 400:
                raise self._parse_http_error(response)
            data = response.json()
            if data.get("error"):
                raise ProviderExecutionError(f"Ollama error: {data['error']}")
            return str((data.get("message") or {}).get("content") or "").strip()
        except (ProviderUnavailableError, ProviderExecutionError):
            raise
        except httpx.ConnectError as exc:
            raise ProviderUnavailableError(
                f"Ollama is not reachable at {self.base_url}. "
                "Start Ollama (e.g. 'ollama serve') or set LLM_PROVIDER=openai in .env."
            ) from exc
        except httpx.TimeoutException as exc:
            raise ProviderExecutionError(
                f"Local Ollama model '{self.model_name}' timed out after {self.timeout:.0f}s."
            ) from exc
        except Exception as exc:
            logger.exception("Ollama inference failed")
            raise ProviderExecutionError(f"Ollama request failed: {exc}") from exc

    def stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> Generator[str, None, None]:
        url = f"{self.base_url}/api/chat"
        payload = self._payload(messages, temperature, max_tokens, stream=True)
        try:
            with httpx.Client(timeout=self.timeout) as client:
                with client.stream("POST", url, json=payload) as response:
                    if response.status_code >= 400:
                        response.read()
                        raise self._parse_http_error(response)
                    collected = ""
                    for line in response.iter_lines():
                        if not line:
                            continue
                        chunk = json.loads(line)
                        if chunk.get("error"):
                            raise ProviderExecutionError(f"Ollama error: {chunk['error']}")
                        token = (chunk.get("message") or {}).get("content")
                        if token:
                            tok_str = str(token)
                            collected += tok_str
                            if _has_repetition_loop(collected):
                                logger.warning(
                                    "Stopped Ollama stream early due to repetition loop (%s)",
                                    self.model_name,
                                )
                                break
                            yield tok_str
                        if chunk.get("done"):
                            break
        except (ProviderUnavailableError, ProviderExecutionError):
            raise
        except httpx.ConnectError as exc:
            raise ProviderUnavailableError(
                f"Ollama is not reachable at {self.base_url}. "
                "Start Ollama (e.g. 'ollama serve') or set LLM_PROVIDER=openai in .env."
            ) from exc
        except httpx.TimeoutException as exc:
            raise ProviderExecutionError(
                f"Local Ollama model '{self.model_name}' timed out while streaming."
            ) from exc
        except Exception as exc:
            logger.exception("Ollama streaming failed")
            raise ProviderExecutionError(f"Ollama streaming failed: {exc}") from exc

    def health_check(self) -> dict[str, Any]:
        tags_url = f"{self.base_url}/api/tags"
        try:
            with httpx.Client(timeout=2.0) as client:
                resp = client.get(tags_url)
            if resp.status_code != 200:
                return {
                    "provider": self.provider_name,
                    "model": self.model_name,
                    "base_url": self.base_url,
                    "status": "error",
                }
            models = [m.get("name", "") for m in (resp.json().get("models") or [])]
            target_base = self.model_name.split(":")[0]
            model_ready = any(
                m == self.model_name or m == f"{self.model_name}:latest" or m.split(":")[0] == target_base
                for m in models
            )
            return {
                "provider": self.provider_name,
                "model": self.model_name,
                "base_url": self.base_url,
                "status": "ok" if model_ready else "model_not_pulled",
                "installed_models": models,
            }
        except Exception:
            return {
                "provider": self.provider_name,
                "model": self.model_name,
                "base_url": self.base_url,
                "status": "unreachable",
            }


def get_llm_provider(provider: str | None = None) -> BaseLLMProvider:
    selected = (provider or settings.LLM_PROVIDER or "ollama").lower().strip()
    if selected == "ollama":
        return OllamaLLMProvider()
    if selected == "openai":
        return OpenAILLMProvider()
    raise ProviderConfigurationError(
        f"Unsupported LLM_PROVIDER '{selected}'. Use 'ollama' or 'openai'."
    )
