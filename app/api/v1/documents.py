from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db import get_db
from app.dependencies import get_current_user
from app.models import Document, User
from app.schemas import (
    CompareRequest,
    CompareResponse,
    DocumentChunksResponse,
    DocumentOut,
    SummarizeRequest,
    SummarizeResponse,
)
from app.services.document_parser import (
    DocumentValidationError,
    chunk_pages,
    detect_extension,
    extract_document_pages,
    validate_file_bytes,
)
from app.services.providers import (
    ProviderConfigurationError,
    ProviderExecutionError,
    ProviderUnavailableError,
)
from app.services.rag_service import (
    compare_documents,
    summarize_document,
)
from app.services.vector_service import (
    add_document_chunks,
    build_db_chunk_models,
    delete_document_chunks,
    get_document_chunks,
    rehydrate_user_vectors,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])


def _owned_document(document_id: str, user_id: str, db: Session) -> Document:
    document = db.scalar(
        select(Document).where(Document.id == document_id, Document.user_id == user_id)
    )
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    return document


@router.post("/upload", response_model=DocumentOut, status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    try:
        ext = detect_extension(file.filename, file.content_type)
    except DocumentValidationError as exc:
        raise HTTPException(status_code=415, detail=str(exc))

    content = await file.read()
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    if not content or len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File must be non-empty and no larger than {settings.MAX_UPLOAD_MB} MB",
        )

    try:
        validate_file_bytes(ext, content)
    except DocumentValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    safe_filename = Path(file.filename or f"document{ext}").name[:255]
    content_hash = hashlib.sha256(content).hexdigest()

    Path(settings.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
    document_id = str(uuid4())
    path = Path(settings.UPLOAD_DIR) / f"{document_id}{ext}"
    path.write_bytes(content)

    chunks_indexed = False
    try:
        pages = extract_document_pages(str(path), ext=ext)
        chunks = chunk_pages(pages, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
        if not chunks:
            raise ValueError("Document contains no extractable text")

        chunk_count, vectors, embedding_model_id = add_document_chunks(
            user_id=user.id,
            document_id=document_id,
            chunks=chunks,
            filename=safe_filename,
            file_type=ext,
            return_vectors=True,
        )
        chunks_indexed = True

        document = Document(
            id=document_id,
            user_id=user.id,
            filename=safe_filename,
            stored_path=str(path),
            file_type=ext,
            file_size_bytes=len(content),
            status="processed",
            page_count=len(pages),
            chunk_count=chunk_count,
            content_hash=content_hash,
        )
        chunk_rows = build_db_chunk_models(
            user_id=user.id,
            document_id=document_id,
            chunks=chunks,
            embeddings=vectors,
            embedding_model=embedding_model_id,
        )
        db.add(document)
        db.add_all(chunk_rows)
        db.commit()
        db.refresh(document)
        return document
    except HTTPException:
        if chunks_indexed:
            delete_document_chunks(document_id, user.id)
        path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        db.rollback()
        if chunks_indexed:
            delete_document_chunks(document_id, user.id)
        path.unlink(missing_ok=True)
        logger.warning("Document ingestion failed for %s: %s", safe_filename, exc)
        raise HTTPException(status_code=422, detail=f"Document processing failed: {exc}")


@router.get("", response_model=list[DocumentOut])
def list_documents(
    q: str | None = Query(default=None, max_length=120),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    stmt = select(Document).where(Document.user_id == user.id)
    if q and q.strip():
        stmt = stmt.where(Document.filename.ilike(f"%{q.strip()}%"))
    stmt = stmt.order_by(Document.created_at.desc()).offset(offset).limit(limit)
    return list(db.scalars(stmt))


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(
    document_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    return _owned_document(document_id, user.id, db)


@router.get("/{document_id}/chunks", response_model=DocumentChunksResponse)
def list_document_chunks(
    document_id: str,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    doc = _owned_document(document_id, user.id, db)
    rehydrate_user_vectors(db, user.id, [doc.id])
    chunks = get_document_chunks(user_id=user.id, document_id=doc.id)
    sliced = chunks[offset : offset + limit]
    return {
        "document_id": doc.id,
        "filename": doc.filename,
        "total_chunks": len(chunks),
        "chunks": [
            {
                "id": c["id"],
                "page": c["page"],
                "chunk_index": c["chunk_index"],
                "section": c["section"],
                "text": c["text"],
            }
            for c in sliced
        ],
    }


@router.post("/{document_id}/summarize", response_model=SummarizeResponse)
def summarize(
    document_id: str,
    payload: SummarizeRequest | None = None,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    req = payload or SummarizeRequest()
    doc = _owned_document(document_id, user.id, db)

    if doc.summary and not req.refresh and req.style == "executive":
        return {
            "document_id": doc.id,
            "filename": doc.filename,
            "summary": doc.summary,
            "sources": [],
        }

    rehydrate_user_vectors(db, user.id, [doc.id])
    try:
        summary, sources = summarize_document(
            user_id=user.id,
            document_id=doc.id,
            filename=doc.filename,
            style=req.style,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=(
                f"{exc} If this document was uploaded before persistent vector storage was enabled "
                "and the cloud server restarted, please delete and re-upload it once."
            ),
        )
    except (ProviderConfigurationError, ProviderUnavailableError) as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ProviderExecutionError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    if req.style == "executive":
        doc.summary = summary
        db.add(doc)
        db.commit()

    return {
        "document_id": doc.id,
        "filename": doc.filename,
        "summary": summary,
        "sources": sources,
    }


@router.post("/compare", response_model=CompareResponse)
def compare(
    payload: CompareRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    unique_ids = list(dict.fromkeys(payload.document_ids))
    if len(unique_ids) < 2:
        raise HTTPException(status_code=422, detail="Select at least 2 distinct documents to compare.")

    docs = list(
        db.scalars(
            select(Document).where(Document.user_id == user.id, Document.id.in_(unique_ids))
        )
    )
    if len(docs) != len(unique_ids):
        raise HTTPException(status_code=404, detail="One or more documents were not found.")

    doc_map = {d.id: d for d in docs}
    ordered_docs = [doc_map[doc_id] for doc_id in unique_ids]
    docs_meta = [{"id": d.id, "filename": d.filename} for d in ordered_docs]

    rehydrate_user_vectors(db, user.id, unique_ids)
    try:
        comparison, sources = compare_documents(
            user_id=user.id,
            documents_meta=docs_meta,
            focus_topic=payload.focus_topic,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except (ProviderConfigurationError, ProviderUnavailableError) as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ProviderExecutionError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    return {
        "comparison": comparison,
        "documents": ordered_docs,
        "sources": sources,
    }


@router.delete("/{document_id}", status_code=204)
def delete_document(
    document_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    document = _owned_document(document_id, user.id, db)
    delete_document_chunks(document.id, user.id)
    Path(document.stored_path).unlink(missing_ok=True)
    db.delete(document)
    db.commit()
