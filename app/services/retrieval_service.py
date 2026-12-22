from __future__ import annotations

import math
import re
from collections import Counter

from app.core.config import settings
from app.services.vector_service import get_user_chunks, search_chunks

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to",
    "was", "were", "will", "with", "what", "when", "where", "which", "who",
    "why", "how", "can", "could", "would", "should", "do", "does", "did",
    "this", "these", "those", "there", "their", "about", "into", "tell",
    "me", "my", "your", "our", "you", "i", "please", "explain",
}


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if not drop_stopwords:
        return tokens
    filtered = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    return filtered if filtered else tokens


def bm25_rank(query: str, chunks: list[dict], k1: float = 1.5, b: float = 0.75) -> list[tuple[dict, float]]:
    """Compute Okapi BM25 lexical relevance scores across candidate chunks."""
    if not chunks:
        return []
    query_tokens = tokenize(query)
    if not query_tokens:
        return [(c, 0.0) for c in chunks]

    doc_tokens_list = [tokenize(c.get("text", ""), drop_stopwords=False) for c in chunks]
    doc_freqs = [Counter(dt) for dt in doc_tokens_list]
    doc_lens = [len(dt) for dt in doc_tokens_list]
    avg_dl = sum(doc_lens) / len(doc_lens) if doc_lens else 1.0
    avg_dl = max(avg_dl, 1.0)

    n_docs = len(chunks)
    df: Counter[str] = Counter()
    for dt in doc_tokens_list:
        for term in set(dt):
            df[term] += 1

    scored: list[tuple[dict, float]] = []
    for chunk, tf_map, dl in zip(chunks, doc_freqs, doc_lens):
        score = 0.0
        for term in query_tokens:
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            n_q = df.get(term, 0)
            idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
            denom = tf + k1 * (1.0 - b + b * (dl / avg_dl))
            score += idf * ((tf * (k1 + 1.0)) / denom)
        scored.append((chunk, score))

    max_score = max((s for _, s in scored), default=0.0)
    if max_score > 0:
        scored = [(c, s / max_score) for c, s in scored]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored


def _jaccard_similarity(a: str, b: str) -> float:
    set_a = set(tokenize(a, drop_stopwords=False))
    set_b = set(tokenize(b, drop_stopwords=False))
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def _rerank_score(query: str, item: dict, dense_score: float, bm25_score: float, rrf_score: float) -> float:
    query_terms = set(tokenize(query))
    text_lower = (item.get("text") or "").lower()
    section_lower = (item.get("section") or "").lower()

    term_coverage = 0.0
    if query_terms:
        hits = sum(1 for t in query_terms if t in text_lower)
        term_coverage = hits / len(query_terms)

    phrase_bonus = 0.08 if len(query.strip()) >= 6 and query.strip().lower() in text_lower else 0.0
    section_bonus = 0.06 if query_terms and any(t in section_lower for t in query_terms) else 0.0

    alpha = settings.HYBRID_ALPHA
    blended = (
        alpha * dense_score
        + (1.0 - alpha) * bm25_score
        + 0.15 * term_coverage
        + 0.15 * rrf_score
        + phrase_bonus
        + section_bonus
    )
    return round(min(1.0, max(0.0, blended)), 4)


def retrieve_relevant_chunks(
    user_id: str,
    question: str,
    top_k: int | None = None,
    document_ids: list[str] | None = None,
    use_hybrid: bool = True,
    min_score: float | None = None,
) -> list[dict]:
    """Retrieve, fuse (semantic + BM25), rerank, and deduplicate relevant chunks."""
    k = top_k or settings.TOP_K
    threshold = settings.MIN_RELEVANCE_SCORE if min_score is None else min_score
    candidate_k = max(k * settings.RERANK_CANDIDATE_MULTIPLIER, k + 5)

    dense_matches = search_chunks(
        user_id=user_id,
        question=question,
        top_k=candidate_k,
        document_ids=document_ids,
        min_score=0.0,
    )
    if not dense_matches and not use_hybrid:
        return []

    by_id: dict[str, dict] = {}
    dense_rank: dict[str, int] = {}
    dense_scores: dict[str, float] = {}
    for rank, item in enumerate(dense_matches, start=1):
        cid = item["id"]
        by_id[cid] = dict(item)
        dense_rank[cid] = rank
        dense_scores[cid] = float(item.get("score", 0.0))

    bm25_rank_map: dict[str, int] = {}
    bm25_scores: dict[str, float] = {}

    if use_hybrid:
        user_chunks = get_user_chunks(user_id=user_id, document_ids=document_ids)
        if user_chunks:
            ranked_bm25 = bm25_rank(question, user_chunks)
            for rank, (chunk, bscore) in enumerate(ranked_bm25[:candidate_k], start=1):
                cid = chunk["id"]
                if cid not in by_id:
                    by_id[cid] = dict(chunk)
                bm25_rank_map[cid] = rank
                bm25_scores[cid] = float(bscore)

    if not by_id:
        return []

    max_rrf = 2.0 / 61.0
    reranked: list[dict] = []
    for cid, item in by_id.items():
        rrf = 0.0
        if cid in dense_rank:
            rrf += 1.0 / (60.0 + dense_rank[cid])
        if cid in bm25_rank_map:
            rrf += 1.0 / (60.0 + bm25_rank_map[cid])
        norm_rrf = rrf / max_rrf

        d_score = dense_scores.get(cid, 0.0)
        b_score = bm25_scores.get(cid, 0.0)
        final_score = _rerank_score(question, item, d_score, b_score, norm_rrf)

        item["dense_score"] = round(d_score, 4)
        item["bm25_score"] = round(b_score, 4)
        item["score"] = final_score
        reranked.append(item)

    reranked.sort(key=lambda x: x["score"], reverse=True)

    # Deduplicate near-identical overlapping passages and apply relevance floor
    selected: list[dict] = []
    for item in reranked:
        if item["score"] < threshold:
            continue
        if any(
            existing["document_id"] == item["document_id"]
            and _jaccard_similarity(existing["text"], item["text"]) > 0.82
            for existing in selected
        ):
            continue
        selected.append(item)
        if len(selected) >= k:
            break

    # Fallback: if all items fell just short of threshold but top match has strong semantic/BM25 signal
    if not selected and reranked and reranked[0]["score"] >= max(0.10, threshold * 0.65):
        selected.append(reranked[0])

    return selected


def build_grounded_context(
    matches: list[dict],
    filename_map: dict[str, str] | None = None,
    max_chars: int | None = None,
) -> tuple[str, list[dict]]:
    """Format retrieved chunks within context budget and return numbered citation metadata."""
    budget = max_chars or settings.MAX_CONTEXT_CHARS
    names = filename_map or {}
    context_blocks: list[str] = []
    sources: list[dict] = []
    used_chars = 0

    for idx, item in enumerate(matches, start=1):
        doc_id = item["document_id"]
        filename = names.get(doc_id) or item.get("filename") or "Document"
        page = int(item.get("page", 1))
        section = item.get("section") or f"Page {page}"
        score = float(item.get("score", 0.0))
        text = (item.get("text") or "").strip()

        block = (
            f'<source index="{idx}" filename="{filename}" page="{page}" '
            f'section="{section}" relevance="{score:.2f}">\n{text}\n</source>'
        )
        if context_blocks and used_chars + len(block) > budget:
            break

        context_blocks.append(block)
        used_chars += len(block) + 2
        sources.append(
            {
                "index": idx,
                "document_id": doc_id,
                "filename": filename,
                "page": page,
                "section": section,
                "score": round(score, 4),
                "excerpt": text[:400],
            }
        )

    return "\n\n".join(context_blocks), sources
