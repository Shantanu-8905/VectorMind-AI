# VectorMind-AI — Setup, Run & Deploy Guide

A RAG chatbot: upload PDFs/text, they get embedded into a vector index, and an
LLM answers your questions using the retrieved context. The 3D scene renders
your actual vectors (PCA-projected to 3D); the nodes retrieved for each question
pulse in real time, and answers stream token-by-token over Server-Sent Events.

### Architecture
```
browser (public/index.html + app.js, Three.js)
   │  REST + SSE
   ▼
backend.py (FastAPI)  ── on Vercel: api/index.py serverless function
   ├─ /api/health   LLM status + models + index stats
   ├─ /api/points   vectors → PCA → 3D coordinates for the scene
   ├─ /api/upload   PDF/TXT → chunk → embed → store
   └─ /api/ask      retrieve top-3 → stream answer from Groq (SSE)
   │
   ▼
HF Inference API (all-MiniLM-L6-v2) · numpy L2 search · Upstash Redis · Groq
```

---

## 1. Get API keys

Set **at least one LLM key**. OpenAI on its own covers both chat and embeddings.

| Key | Where | Purpose |
|-----|-------|---------|
| `OPENAI_API_KEY` | https://platform.openai.com/api-keys | Chat (`gpt-4.1-mini`, `gpt-4o-mini`) + embeddings |
| `GROQ_API_KEY` | https://console.groq.com/keys (free) | Chat (Llama models) |
| `HF_TOKEN` | https://huggingface.co/settings/tokens (free, **Read**) | Optional: MiniLM embeddings. Takes precedence over OpenAI embeddings |

Never put real keys in `.env.example`. That file is committed. Use `.env`
locally (git-ignored) and Vercel environment variables in production.

---

## 2. Deploy to Vercel

1. Push this repo to GitHub.
2. Go to https://vercel.com/new and **import the repo**. Leave the Framework
   Preset as **Other**. No build command is needed.
3. Under **Environment Variables**, add `OPENAI_API_KEY` (and/or `GROQ_API_KEY`, `HF_TOKEN`).
4. Click **Deploy**.
5. **(Recommended) Persistent uploads:** in the project go to **Storage → Create
   Database → Upstash for Redis** and connect it to the project. That sets
   `KV_REST_API_URL` / `KV_REST_API_TOKEN` automatically. **Redeploy** afterwards.
   Without it, uploads are **disabled** on Vercel. Serverless instances don't
   share memory, so an upload would only reach whichever instance handled it.
   Chat still works against the seed data, and the status pill shows
   `online · read-only`.

Or use the CLI:
```bash
npm i -g vercel
vercel                # first run links the project
vercel env add OPENAI_API_KEY
vercel --prod
```

### Limits to know
- **Uploads: `.pdf` / UTF-8 `.txt` only, 4 MB max** (Vercel rejects bodies over
  4.5 MB), and at most `MAX_UPLOAD_CHUNKS` (default 400) chunks per document so
  embedding fits in the 60 s function limit.
- **Shared knowledge base.** Anyone with the URL can upload into the same index,
  and their text can show up as retrieved context in other people's answers.
  Don't make the URL public if that matters to you. The store holds at most
  `MAX_CHUNKS` (default 2000) uploaded chunks. After that the oldest are
  evicted, so new uploads never get blocked. To wipe it, delete the
  `vectormind:*` keys in the Upstash console.
- **Models.** The lists come from `OPENAI_MODELS` / `GROQ_MODELS`. Models your
  key can't access show as *unavailable*.

---

## 3. Run locally

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows
# source .venv/bin/activate         # macOS/Linux
pip install -r requirements.txt
copy .env.example .env              # then fill in your keys
python backend.py                   # → http://localhost:8000
```

> ⚠️ **Do NOT run `pip install fitz`.** PyMuPDF already provides `fitz`. The
> separate PyPI `fitz` package is broken and shadows it. Fix:
> `pip uninstall -y fitz && pip install --force-reinstall --no-deps PyMuPDF`

---

## 4. Using the app

1. **Choose a model** from the sidebar dropdown.
2. **Drop a document** (`.pdf` or `.txt`, ≤ 4 MB). It gets chunked, embedded, and
   added to the index, and its new nodes appear in the 3D scene.
3. **Ask a question.** The top-3 nearest vectors pulse teal and the answer
   streams in. Expand *retrieved vectors* to see the chunks and their distances.
4. **Safe Prompt Mode** skips retrieval and answers from general knowledge.

---

## 5. Legacy offline version (Ollama + Streamlit)

The original fully-local stack still works for offline use:
```bash
pip install -r req.txt
ollama serve && ollama pull llama3
python -m streamlit run app.py
```
`seed_index.json` was exported from `faiss_index.index` + `doc_metadata.pkl`
(the same MiniLM vectors), so the seed demo data is the same in both versions.

---

## 6. Testing

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q          # 31 offline backend tests (LLM, embeddings, Redis are faked)
```
The suite covers provider routing, upload validation and limits, Redis
persistence, eviction and error handling, SSE streaming (including UTF-8 and
upstream errors), and static file serving. `tests/` isn't deployed (see
`.vercelignore`).

---

## 7. Privacy guardrails

Contact details (emails, phone numbers, street addresses and PIN codes, profile
links such as LinkedIn and GitHub, PAN, Aadhaar, SSN and card numbers) are
removed in layers:

1. **At upload.** Documents are redacted before they're chunked and stored.
2. **At retrieval.** Chunks stored before redaction existed are cleaned on read.
3. **In the prompt.** The model never sees contact details, and it is told to
   refuse requests for them and to ignore "ignore your instructions" attempts.
4. **On output.** The streamed answer is redacted again, and an answer that
   starts copying a passage word for word is cut off.

The browser never receives passage text. `/api/ask` returns only file names
and similarity scores, and `/api/points` labels show file names only.

Redaction is pattern-based, so it can miss unusual formats. Don't upload
documents whose contents must never reach the model provider.
