from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db import check_db_health, get_db
from app.services.providers import ProviderConfigurationError, get_embedding_provider, get_llm_provider
from app.services.vector_service import check_vector_store_health

router = APIRouter(tags=["health"])


@router.get("/health")
def health():
    return {
        "status": "ok",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "llm_provider": settings.LLM_PROVIDER,
        "llm_model": settings.active_llm_model,
        "embedding_provider": settings.EMBEDDING_PROVIDER,
        "embedding_model": settings.active_embedding_model,
    }


@router.get("/health/ready")
def readiness(db: Session = Depends(get_db)):
    checks: dict[str, dict] = {}
    healthy = True

    try:
        checks["database"] = check_db_health(db)
    except Exception as exc:
        healthy = False
        checks["database"] = {"status": "error", "detail": str(exc)}

    try:
        checks["vector_store"] = check_vector_store_health()
    except Exception as exc:
        healthy = False
        checks["vector_store"] = {"status": "error", "detail": str(exc)}

    try:
        checks["llm"] = get_llm_provider().health_check()
    except ProviderConfigurationError as exc:
        checks["llm"] = {"provider": settings.LLM_PROVIDER, "status": "misconfigured", "detail": str(exc)}

    try:
        checks["embeddings"] = get_embedding_provider().health_check()
    except ProviderConfigurationError as exc:
        checks["embeddings"] = {
            "provider": settings.EMBEDDING_PROVIDER,
            "status": "misconfigured",
            "detail": str(exc),
        }

    status_code = 200 if healthy else 503
    return JSONResponse(
        status_code=status_code,
        content={"status": "ready" if healthy else "degraded", "checks": checks},
    )
