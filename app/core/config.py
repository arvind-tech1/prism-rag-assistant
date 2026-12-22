import json
from typing import Any

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "Knowledge Base RAG API"
    APP_VERSION: str = "2.1.0"
    ENVIRONMENT: str = "development"
    LOG_LEVEL: str = "INFO"

    DATABASE_URL: str = "sqlite:///./rag.db"
    SECRET_KEY: str = "change-this-development-secret"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    # AI Provider Selection: "ollama" (local) or "openai" (OpenAI / Groq / OpenRouter / compatible)
    LLM_PROVIDER: str = "ollama"
    EMBEDDING_PROVIDER: str = "local"

    # Local Ollama Configuration
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen2.5:1.5b"
    OLLAMA_TIMEOUT_SECONDS: float = 120.0
    OLLAMA_NUM_CTX: int = 2048
    OLLAMA_MAX_TOKENS: int = 380
    OLLAMA_MAX_CONTEXT_CHARS: int = 3200
    OLLAMA_KEEP_ALIVE: str = "10m"

    # OpenAI / OpenAI-Compatible Configuration
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str | None = None
    OPENAI_MODEL: str = "gpt-4o-mini"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
    OPENAI_TIMEOUT_SECONDS: float = 45.0
    ENABLE_LLM_QUERY_REWRITE: bool = False

    # Local Sentence-Transformers / Cloud API Embeddings
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_API_KEY: str | None = None
    EMBEDDING_BASE_URL: str | None = None
    HF_TOKEN: str | None = None

    CHROMA_PATH: str = "./chroma_data"
    UPLOAD_DIR: str = "./uploads"
    MAX_UPLOAD_MB: int = 20
    ALLOWED_EXTENSIONS: list[str] = [".pdf", ".docx", ".txt", ".md"]

    TOP_K: int = 5
    CHUNK_SIZE: int = 900
    CHUNK_OVERLAP: int = 150
    MIN_RELEVANCE_SCORE: float = 0.15
    MAX_CONTEXT_CHARS: int = 12000
    CHAT_HISTORY_TURNS: int = 6
    HYBRID_ALPHA: float = 0.65
    RERANK_CANDIDATE_MULTIPLIER: int = 3

    CORS_ORIGINS: list[str] = [
        "http://localhost:3000",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def normalize_database_url(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        url = value.strip()
        # Cloud PaaS providers (Render/Railway/Heroku) often provide postgres:// or postgresql://
        if url.startswith("postgres://"):
            return "postgresql+psycopg://" + url[len("postgres://") :]
        if url.startswith("postgresql://"):
            return "postgresql+psycopg://" + url[len("postgresql://") :]
        return url

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: Any) -> Any:
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                return json.loads(raw)
            return [item.strip() for item in raw.split(",") if item.strip()]
        return value

    @property
    def active_llm_model(self) -> str:
        if self.LLM_PROVIDER.lower().strip() == "ollama":
            return self.OLLAMA_MODEL
        return self.OPENAI_MODEL

    @property
    def active_embedding_model(self) -> str:
        if self.EMBEDDING_PROVIDER.lower().strip() == "openai":
            if self.EMBEDDING_MODEL.startswith("text-embedding"):
                return self.EMBEDDING_MODEL
            return self.OPENAI_EMBEDDING_MODEL
        return self.EMBEDDING_MODEL


settings = Settings()
