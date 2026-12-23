# Deployment & Cloud Hosting Guide

## 1. Free 24/7 Resume Deployment: Render Free (512 MB RAM) + Neon Postgres + Gemini/Groq

This project includes a slim cloud image ([Dockerfile.cloud](../Dockerfile.cloud) + [requirements-cloud.txt](../requirements-cloud.txt)) that omits heavy local PyTorch wheels so the FastAPI + ChromaDB backend runs comfortably inside Render's **512 MB RAM Free Tier ($0/month)**.

### Step 1: Free API Key & Database
1. **LLM + Embeddings Key (easiest: single free Google Gemini key):**
   - Create a free API key at https://aistudio.google.com/apikey
   - `LLM_PROVIDER=openai`, `OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`, `OPENAI_MODEL=gemini-3.5-flash-lite`
   - `EMBEDDING_PROVIDER=openai`, `OPENAI_EMBEDDING_MODEL=gemini-embedding-001`
   *(Alternative: use **Groq** `https://api.groq.com/openai/v1` for LLM + **Hugging Face** `EMBEDDING_PROVIDER=huggingface` with your `HF_TOKEN` for `all-MiniLM-L6-v2` embeddings.)*
2. **Free Permanent PostgreSQL (optional, recommended):**
   - Create a free database at https://neon.tech and copy its connection string into `DATABASE_URL` (or use `sqlite:////data/rag.db` for quick demos).

### Step 2: Push to GitHub
`.gitignore` excludes `.env`, `.venv/`, `*.db`, `chroma_data/`, and `uploads/`.

```powershell
cd "E:\dsa in java\python\ai-knowledge-base-rag-project\rag-knowledge-base"
git config user.name "Your Name"
git config user.email "you@example.com"
git add .
git commit -m "Production-ready AI Knowledge Base RAG"
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

### Step 3: Deploy on Render (Free Blueprint)
1. Go to https://dashboard.render.com → **New + → Blueprint** and connect your GitHub repository.
2. Render reads `render.yaml` (`plan: free`, `Dockerfile.cloud`, `/health/ready`) and prompts for:
   - `OPENAI_API_KEY`: your Google Gemini API key
   - `DATABASE_URL`: your Neon Postgres URL (or `sqlite:////data/rag.db`)
3. Click **Apply**. Once deployed, your permanent resume URL will be:
   `https://prism-rag-assistant.onrender.com`

---

## 2. Full-Stack Paid/VPS Deployment (Local `sentence-transformers` + Ollama)

For 2 GB+ RAM instances (Railway, Render Standard, or Docker Compose VPS):
- Use the standard `Dockerfile` (`requirements.txt`) or `docker-compose.yml` (`railway.toml` is included).

```bash
cp .env.example .env
# Edit .env with SECRET_KEY, and set LLM_PROVIDER=ollama (or openai)
docker compose up -d --build
```

---

## 3. Production Hardening Checklist

- Terminate TLS/HTTPS at your cloud platform / reverse proxy.
- Restrict `CORS_ORIGINS` to your deployed domain once live.
- Add edge rate limiting on `/api/v1/auth/*` and `/api/v1/chats/*/ask*`.
- Use managed PostgreSQL (e.g. Neon, Railway Postgres) and persistent storage for `/data`.
