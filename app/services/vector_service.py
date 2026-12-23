from __future__ import annotations

from array import array
import base64
import logging
import threading
from pathlib import Path
from typing import Any

import chromadb
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.services.providers import (
    ProviderConfigurationError,
    get_embedding_provider,
    get_sentence_transformer,
)

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_clients: dict[str, chromadb.PersistentClient] = {}

COLLECTION_NAME = "knowledge_chunks"


def encode_embedding_b64(vec: list[float]) -> str:
    arr = array("f", vec)
    return base64.b64encode(arr.tobytes()).decode("ascii")


def decode_embedding_b64(b64: str) -> list[float]:
    arr = array("f")
    arr.frombytes(base64.b64decode(b64.encode("ascii")))
    return list(arr)


def get_collection(chroma_path: str | None = None):
    resolved_path = str(Path(chroma_path or settings.CHROMA_PATH).resolve())
    with _lock:
        client = _clients.get(resolved_path)
        if client is None:
            Path(resolved_path).mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=resolved_path)
            _clients[resolved_path] = client
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def get_embedding_model(model_name: str | None = None):
    """Backward-compatible helper returning the cached SentenceTransformer model."""
    return get_sentence_transformer(model_name)


def _build_where(user_id: str, document_ids: list[str] | None = None) -> dict[str, Any]:
    if document_ids:
        unique_ids = list(dict.fromkeys(document_ids))
        if len(unique_ids) == 1:
            return {"$and": [{"user_id": user_id}, {"document_id": unique_ids[0]}]}
        return {"$and": [{"user_id": user_id}, {"document_id": {"$in": unique_ids}}]}
    return {"user_id": user_id}


def add_document_chunks(
    user_id: str,
    document_id: str,
    chunks: list[dict],
    filename: str = "",
    file_type: str = ".pdf",
    return_vectors: bool = False,
) -> int | tuple[int, list[list[float]], str]:
    if not chunks:
        raise ValueError("No extractable text found in document")

    collection = get_collection()
    embedder = get_embedding_provider()

    ids = [f"{document_id}:{i}" for i in range(len(chunks))]
    texts = [item["text"] for item in chunks]
    embeddings = embedder.embed_texts(texts)

    metadatas = [
        {
            "user_id": str(user_id),
            "document_id": str(document_id),
            "page": int(item.get("page", 1)),
            "chunk_index": int(item.get("chunk_index", i)),
            "section": str(item.get("section") or f"Page {item.get('page', 1)}")[:120],
            "filename": str(filename or "")[:255],
            "file_type": str(file_type or ".pdf")[:16],
            "embedding_provider": embedder.provider_name,
            "embedding_model": embedder.model_name[:120],
        }
        for i, item in enumerate(chunks)
    ]

    try:
        collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
    except Exception as exc:
        if "dimension" in str(exc).lower():
            raise ProviderConfigurationError(
                f"Embedding dimension mismatch with existing ChromaDB collection using "
                f"{embedder.provider_name}/{embedder.model_name}. Keep EMBEDDING_MODEL consistent "
                "with existing indexed documents or re-index in a fresh CHROMA_PATH."
            ) from exc
        raise

    if return_vectors:
        return len(chunks), embeddings, f"{embedder.provider_name}:{embedder.model_name}"[:120]
    return len(chunks)


def build_db_chunk_models(
    user_id: str,
    document_id: str,
    chunks: list[dict],
    embeddings: list[list[float]],
    embedding_model: str,
) -> list[Any]:
    from app.models import DocumentChunk

    rows: list[DocumentChunk] = []
    for i, (item, vec) in enumerate(zip(chunks, embeddings)):
        rows.append(
            DocumentChunk(
                id=f"{document_id}:{i}",
                document_id=str(document_id),
                user_id=str(user_id),
                page=int(item.get("page", 1)),
                chunk_index=int(item.get("chunk_index", i)),
                section=str(item.get("section") or f"Page {item.get('page', 1)}")[:160],
                text=item["text"],
                embedding_b64=encode_embedding_b64(vec),
                embedding_model=embedding_model[:120],
            )
        )
    return rows


def rehydrate_user_vectors(
    db: Session,
    user_id: str,
    document_ids: list[str] | None = None,
) -> int:
    """Restore missing ChromaDB vectors from PostgreSQL/SQLite DocumentChunk records."""
    from app.models import Document, DocumentChunk

    doc_stmt = select(Document.id, Document.filename, Document.file_type).where(
        Document.user_id == user_id
    )
    if document_ids:
        doc_stmt = doc_stmt.where(Document.id.in_(list(dict.fromkeys(document_ids))))

    docs_info = {doc_id: (fname, ftype) for doc_id, fname, ftype in db.execute(doc_stmt).all()}
    if not docs_info:
        return 0

    collection = get_collection()
    present_doc_ids: set[str] = set()
    if collection.count() > 0:
        existing = collection.get(
            where=_build_where(user_id, list(docs_info.keys())),
            include=["metadatas"],
        )
        for meta in existing.get("metadatas") or []:
            if meta and meta.get("document_id"):
                present_doc_ids.add(str(meta["document_id"]))

    missing_doc_ids = [doc_id for doc_id in docs_info if doc_id not in present_doc_ids]
    if not missing_doc_ids:
        return 0

    chunk_rows = list(
        db.scalars(
            select(DocumentChunk)
            .where(
                DocumentChunk.user_id == user_id,
                DocumentChunk.document_id.in_(missing_doc_ids),
            )
            .order_by(DocumentChunk.document_id, DocumentChunk.chunk_index)
        )
    )
    if not chunk_rows:
        return 0

    ids: list[str] = []
    texts: list[str] = []
    embeddings: list[list[float]] = []
    metadatas: list[dict[str, Any]] = []
    need_reembed_indices: list[int] = []

    for idx, row in enumerate(chunk_rows):
        fname, ftype = docs_info.get(row.document_id, ("", ".pdf"))
        ids.append(row.id)
        texts.append(row.text)
        metadatas.append(
            {
                "user_id": str(user_id),
                "document_id": str(row.document_id),
                "page": int(row.page),
                "chunk_index": int(row.chunk_index),
                "section": str(row.section or f"Page {row.page}")[:120],
                "filename": str(fname or "")[:255],
                "file_type": str(ftype or ".pdf")[:16],
                "embedding_model": str(row.embedding_model or "")[:120],
            }
        )
        if row.embedding_b64:
            embeddings.append(decode_embedding_b64(row.embedding_b64))
        else:
            embeddings.append([])
            need_reembed_indices.append(idx)

    if need_reembed_indices:
        embedder = get_embedding_provider()
        reembedded = embedder.embed_texts([texts[i] for i in need_reembed_indices])
        for idx, vec in zip(need_reembed_indices, reembedded):
            embeddings[idx] = vec

    collection.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
    logger.info("Rehydrated %d vector chunks from SQL for user %s", len(ids), user_id)
    return len(ids)


def search_chunks(
    user_id: str,
    question: str,
    top_k: int,
    document_ids: list[str] | None = None,
    min_score: float = 0.0,
) -> list[dict]:
    collection = get_collection()
    total_count = collection.count()
    if total_count == 0 or top_k <= 0:
        return []

    if document_ids is not None and len(document_ids) == 0:
        return []

    embedder = get_embedding_provider()
    query_embedding = embedder.embed_query(question)
    where = _build_where(user_id, document_ids)

    try:
        result = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total_count),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        if "dimension" in str(exc).lower():
            raise ProviderConfigurationError(
                f"Query embedding dimension from {embedder.provider_name}/{embedder.model_name} "
                "does not match the indexed ChromaDB vectors. Ensure EMBEDDING_PROVIDER and "
                "EMBEDDING_MODEL match the model used during document ingestion."
            ) from exc
        raise

    ids_row = (result.get("ids") or [[]])[0]
    docs_row = (result.get("documents") or [[]])[0]
    metas_row = (result.get("metadatas") or [[]])[0]
    dists_row = (result.get("distances") or [[]])[0]

    matches: list[dict] = []
    for chunk_id, doc, metadata, distance in zip(ids_row, docs_row, metas_row, dists_row):
        score = max(0.0, min(1.0, 1.0 - float(distance)))
        if score < min_score:
            continue
        meta = metadata or {}
        matches.append(
            {
                "id": chunk_id,
                "text": doc,
                "user_id": meta.get("user_id", user_id),
                "document_id": meta.get("document_id", ""),
                "page": int(meta.get("page", 1)),
                "chunk_index": int(meta.get("chunk_index", 0)),
                "section": meta.get("section") or f"Page {meta.get('page', 1)}",
                "filename": meta.get("filename", ""),
                "distance": float(distance),
                "score": round(score, 4),
            }
        )
    return matches


def get_user_chunks(user_id: str, document_ids: list[str] | None = None) -> list[dict]:
    collection = get_collection()
    if collection.count() == 0:
        return []
    if document_ids is not None and len(document_ids) == 0:
        return []

    where = _build_where(user_id, document_ids)
    result = collection.get(where=where, include=["documents", "metadatas"])
    chunks: list[dict] = []
    for chunk_id, doc, meta in zip(
        result.get("ids") or [],
        result.get("documents") or [],
        result.get("metadatas") or [],
    ):
        m = meta or {}
        chunks.append(
            {
                "id": chunk_id,
                "text": doc,
                "user_id": m.get("user_id", user_id),
                "document_id": m.get("document_id", ""),
                "page": int(m.get("page", 1)),
                "chunk_index": int(m.get("chunk_index", 0)),
                "section": m.get("section") or f"Page {m.get('page', 1)}",
                "filename": m.get("filename", ""),
            }
        )
    return chunks


def get_document_chunks(user_id: str, document_id: str) -> list[dict]:
    chunks = get_user_chunks(user_id, document_ids=[document_id])
    chunks.sort(key=lambda c: (c["page"], c["chunk_index"]))
    return chunks


def delete_document_chunks(document_id: str, user_id: str | None = None) -> None:
    collection = get_collection()
    if user_id:
        where = {"$and": [{"document_id": document_id}, {"user_id": user_id}]}
    else:
        where = {"document_id": document_id}
    collection.delete(where=where)


def check_vector_store_health() -> dict[str, Any]:
    collection = get_collection()
    return {"status": "ok", "chunks_indexed": collection.count()}
