---
title: Prism AI Knowledge Base
emoji: 📚
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 8000
startup_duration_timeout: 10m
pinned: false
---

# Prism — AI Knowledge Base & Intelligent RAG Assistant

A production-ready, multi-user Retrieval-Augmented Generation (RAG) workspace built with **FastAPI**, **PostgreSQL / SQLAlchemy**, **Alembic**, **ChromaDB**, **Sentence Transformers**, and **configurable LLM providers (Local Ollama or OpenAI)**. Upload PDF, DOCX, TXT, and Markdown documents, index them locally with hybrid semantic + BM25 search and reranking, and chat with streaming responses, conversation memory, and verifiable page/section citations — **100% locally with zero API credits required**, or via OpenAI.

- **Live Demo:** https://prism-rag-assistant.onrender.com
- **Interactive API Docs:** https://prism-rag-assistant.onrender.com/docs

---

## Key Capabilities

### Dual AI Provider Architecture (Local-First)
- **Fully Local AI Mode (Default):**
  - **Local LLM (`LLM_PROVIDER=ollama`):** Runs locally via **Ollama** (`qwen2.5:1.5b` by default — ~1 GB footprint, ideal for 8 GB RAM laptops).
  - **Local Embeddings (`EMBEDDING_PROVIDER=local`):** Uses `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) for both document ingestion and query embedding so vectors always stay consistent.
- **Cloud / OpenAI Mode (Optional):** Switch `LLM_PROVIDER=openai` (and optionally `EMBEDDING_PROVIDER=openai`) in `.env` at any time.
- **Provider Abstraction Layer (`app/services/providers/`):** Unified `BaseLLMProvider` & `BaseEmbeddingProvider` interfaces with structured error handling (`503` when Ollama is unreachable or a model has not been pulled yet).

### Intelligent RAG Pipeline
- **Multi-Format Ingestion:** Native extraction for **PDF** (`pymupdf`), **DOCX** (ZIP/XML paragraph & table parsing), **TXT**, and **Markdown** with magic-byte signature validation.
- **Structure-Aware Chunking:** Preserves paragraphs, headings/sections, sentence boundaries, and configurable overlap without splitting mid-word.
- **Hybrid Retrieval & Reranking:** Combines dense cosine vector search in **ChromaDB** with **Okapi BM25** lexical scoring via **Reciprocal Rank Fusion (RRF)**, query-term coverage, section matching, and near-duplicate filtering.
- **Hallucination & Injection Defense:** Wraps retrieved evidence in `<source>` delimiters treated as untrusted reference text, enforces relevance score floors and context budgets, and generates clickable `[N]` citations with filename, page, section, and match score.

### Advanced AI Workflows
- **Conversation Memory & Context-Aware Follow-Ups:** Resolves follow-up questions using prior turns.
- **Real-Time SSE Streaming:** Streams sources first, then tokens via `POST /api/v1/chats/{chat_id}/ask/stream` for both Ollama and OpenAI.
- **Document Scoping, Summarization & Comparison:** Filter chats to selected documents, cache Executive/Bullet/Detailed summaries, and compare 2–5 documents side by side.

### SaaS Frontend & Security
- **Prism Workspace UI:** Dark/light workspace with auth screens, document library modal, chunk inspector, compare tools, Markdown + code-copy rendering, clickable inline `[N]` citations, persistent 👍/👎 feedback, and Markdown chat export.
- **Strict Tenant Isolation:** Every SQL query, ChromaDB metadata filter, chat scope, summary, and comparison enforces `user_id` ownership.

---

## Architecture

```text
Browser (Prism SPA)
  |  JWT Bearer + SSE Streaming
  v
FastAPI (app/api/v1: auth, documents, chats, health)
  |---> PostgreSQL / SQLite (SQLAlchemy + Alembic)
  |       users / documents / chat_sessions / messages
  |
  +---> Document Parser (PDF, DOCX, TXT, MD + magic-byte checks)
          +--> Sentence-Boundary Chunker
                 +--> Embedding Provider (local all-MiniLM-L6-v2 | openai)
                        +--> ChromaDB (per-user metadata isolation)

Question + History
  --> Query Contextualizer
  --> Hybrid Retrieval (Chroma Dense + BM25 RRF + Reranker)
  --> Grounded Context Builder (<source> budget & deduplication)
  --> LLM Provider (Ollama qwen2.5:1.5b | OpenAI) --> Answer + [N] Citations
```

---

## Setup Guide: Fully Local AI Mode (No OpenAI Credits Needed)

### 1. Install and Start Ollama
Download and install Ollama from https://ollama.com/download, then pull the lightweight default model (recommended for 8 GB RAM laptops):

```bash
ollama pull qwen2.5:1.5b
```

*(Alternative lightweight models for 8 GB RAM: `llama3.2:1b` or `gemma2:2b`. Ensure the Ollama app or `ollama serve` is running on `http://localhost:11434`.)*

### 2. Install Python Dependencies
```bash
cd rag-knowledge-base
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

### 3. Configure `.env` for Local AI Mode
For a local SQLite + ChromaDB + Ollama setup:

```env
DATABASE_URL=sqlite:///./rag.db
CHROMA_PATH=./chroma_data
UPLOAD_DIR=./uploads
SECRET_KEY=replace-with-a-long-random-secret

LLM_PROVIDER=ollama
EMBEDDING_PROVIDER=local
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:1.5b
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

> **Important Embedding Consistency Note:** Document ingestion and search must use the same `EMBEDDING_PROVIDER` and `EMBEDDING_MODEL`. Keep `EMBEDDING_PROVIDER=local` and `EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2` to preserve and query your existing `chroma_data` index seamlessly.

### 4. Run the Application
```bash
uvicorn app.main:app --reload
```

- **Web App:** http://localhost:8000
- **Swagger UI:** http://localhost:8000/docs
- **Readiness Probe:** http://localhost:8000/health/ready *(reports database, ChromaDB, embedding model, and Ollama connectivity/model status)*

---

## Switching to OpenAI (Optional)

Update `.env` and restart the server:

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
# Keep EMBEDDING_PROVIDER=local to continue querying existing local ChromaDB vectors
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

---

## Run with Docker Compose (PostgreSQL + API)

```bash
cp .env.example .env
# Set SECRET_KEY in .env (and LLM_PROVIDER=ollama or openai)
# If Ollama runs on your host machine, set OLLAMA_BASE_URL=http://host.docker.internal:11434
docker compose up -d --build
```

The container automatically runs `alembic upgrade head` before starting Uvicorn. See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for production deployment and hardening guidance.

---

## Testing

Run the automated Pytest suite (uses isolated temporary SQLite, ChromaDB, and upload directories):

```bash
pytest -v
```
