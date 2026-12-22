from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import chromadb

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
) -> int:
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
    return len(chunks)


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
