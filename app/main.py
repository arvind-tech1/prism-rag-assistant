from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.v1.health import router as health_router
from app.api.v1.router import api_router
from app.core.config import settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging, request_logging_middleware
from app.db import init_db

configure_logging(settings.LOG_LEVEL)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _warmup_local_embeddings() -> None:
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    if settings.EMBEDDING_PROVIDER.lower().strip() == "local":
        try:
            from app.services.providers import get_sentence_transformer

            get_sentence_transformer()
        except Exception as exc:
            logger.warning("Background embedding warmup skipped: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    if settings.SECRET_KEY in {"change-this-development-secret", "replace-with-a-long-random-secret"}:
        logger.warning("Using default development SECRET_KEY; set a strong SECRET_KEY in production.")
    threading.Thread(target=_warmup_local_embeddings, daemon=True).start()
    logger.info("Application startup complete (%s v%s)", settings.APP_NAME, settings.APP_VERSION)
    yield
    logger.info("Application shutdown complete")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Multi-user AI Knowledge Base with Hybrid RAG, Reranking, Streaming, and Citations.",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials="*" not in settings.CORS_ORIGINS,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
)
app.middleware("http")(request_logging_middleware)
register_exception_handlers(app)

app.include_router(health_router)
app.include_router(api_router, prefix="/api/v1")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def frontend():
    return FileResponse(str(STATIC_DIR / "index.html"))
