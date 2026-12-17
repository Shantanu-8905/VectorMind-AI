# VectorMind-AI — Setup, Run & Deploy Guide

A RAG chatbot: upload PDF, Word, Markdown or text files, they get embedded into
a private vector index, and an LLM answers your questions using the retrieved
context. The 3D scene renders your actual vectors (PCA-projected to 3D); the
chunks used for each answer light up, and answers stream token-by-token over
Server-Sent Events.

### Architecture
```
browser (public/index.html + app.js, Three.js)
   │  REST + SSE · HttpOnly workspace cookie
   ▼
backend.py (FastAPI)  ── on Vercel: api/index.py serverless function
   ├─ /api/health          LLM status, models, this workspace's stats
   ├─ /api/points          this workspace's vectors → PCA → 3D coordinates
   ├─ /api/documents       list (GET), delete one (DELETE /{id}), clear all (DELETE)
   ├─ /api/upload          PDF/DOCX/TXT/MD → redact → section-aware chunks → embed → store
   ├─ /api/ask             hybrid search (vector + BM25) → stream answer (SSE)
   └─ /api/feedback        👍/👎 rating (no question or answer text stored)
   │
   ▼
OpenAI / Groq · HF Inference API (optional) · numpy search · Redis (Upstash or redis://)
```

---

## 1. Get API keys

Set **at least one LLM key**. OpenAI on its own covers both chat and embeddings.

| Key | Where | Purpose |
|-----|-------|---------|
| `OPENAI_API_KEY` | https://platform.openai.com/api-keys | Chat (`gpt-4.1-mini`, `gpt-4o-mini`, reasoning model `gpt-5.4-mini`) + embeddings |
| `GROQ_API_KEY` | https://console.groq.com/keys (free) | Chat (Llama models) |
| `HF_TOKEN` | https://huggingface.co/settings/tokens (free, **Read**) | Optional: MiniLM embeddings. Takes precedence over OpenAI embeddings |

Never put real keys in `.env.example`. That file is committed. Use `.env`
locally (git-ignored) and Vercel environment variables in production.

**Set a spend limit** in the OpenAI dashboard (Settings → Limits). The app's
rate limits (section 9) slow abuse down, but the provider-side cap is the hard stop.

---

## 2. Deploy to Vercel

1. Push this repo to GitHub.
2. Go to https://vercel.com/new and **import the repo**. Leave the Framework
   Preset as **Other**. No build command is needed.
3. Under **Environment Variables**, add `OPENAI_API_KEY` (and/or `GROQ_API_KEY`, `HF_TOKEN`).
4. Click **Deploy**.
5. **(Recommended) Persistent uploads:** in the project go to **Storage** and
   connect **Upstash for Redis** (sets `KV_REST_API_URL` / `KV_REST_API_TOKEN`)
   or **Redis** (sets `REDIS_URL`). **Redeploy** afterwards.
   Without storage, uploads are **disabled** on Vercel: serverless instances
   don't share memory, so an upload would only reach whichever instance
   handled it. Chat still works against the sample data.

Or use the CLI:
```bash
npm i -g vercel
vercel                # first run links the project
vercel env add OPENAI_API_KEY
vercel --prod
```

### Limits to know
- **Uploads: `.pdf`, `.docx`, `.md`, UTF-8 `.txt`; 4 MB max** (Vercel rejects
  bodies over 4.5 MB), and at most `MAX_UPLOAD_CHUNKS` (default 400) chunks
  per document so embedding fits in the 60 s function limit. Scanned
  (image-only) PDFs are rejected with a message asking for an OCR'd copy.
- **Per-workspace cap.** Each workspace holds at most `MAX_CHUNKS` (default
  2000) chunks; beyond that its oldest chunks are evicted.
- **Models.** The lists come from `OPENAI_MODELS` / `GROQ_MODELS`. Models your
  key can't access show as *unavailable*. Reasoning models (`gpt-5*`, `o*`)
  are labelled "reasoning" and get `reasoning_effort` low (or medium in
  *Knowledge base + AI* mode).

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

Locally, without Redis, workspaces live in memory and vanish on restart.

> ⚠️ **Do NOT run `pip install fitz`.** PyMuPDF already provides `fitz`. The
> separate PyPI `fitz` package is broken and shadows it. Fix:
> `pip uninstall -y fitz && pip install --force-reinstall --no-deps PyMuPDF`

---

## 4. Using the app

1. **Choose a model** from the sidebar dropdown.
2. **Drop a document** (PDF, DOCX, TXT or MD, ≤ 4 MB). It is redacted, chunked
   by section, embedded and added to *your* knowledge base. Re-uploading a file
   with the same name replaces the old copy. Until you upload something, the
   app answers from built-in sample data (a note in the sidebar says so).
3. **Remove documents** with the × next to each file (click twice to confirm),
   or **Clear all** when you have two or more.
4. **Ask a question.** The chunks used light up in the embedding map and the
   answer streams in with `[n]` citations and source-file chips.
5. **Answer mode** (sidebar, or click the chip in the composer to cycle):
   - *Knowledge base*: strictly from your documents, with citations.
   - *Knowledge base + AI* (default): reads more of your documents and adds the model's own
     expertise for detailed, structured answers; non-document insight goes under "Beyond your documents".
   - *General AI*: skips retrieval and answers from general knowledge.
6. **Per answer:** Copy, **Export** (downloads a Markdown file) and 👍/👎 feedback.
7. **Recent chats** in the sidebar reopen earlier conversations. They are saved
   only in your browser (localStorage); × deletes one.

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
python -m pytest -q          # 92 offline backend tests (LLM, embeddings, Redis are faked)
```
The suite covers provider routing, workspace isolation, document deletion,
rate limits, same-origin checks, security headers and CSP, upload validation
(PDF, DOCX, MD, TXT, scanned PDFs, zip/entity bombs), Redis persistence and
eviction, hybrid search, section-aware chunking, privacy redaction, SSE
streaming and answer modes. `tests/` isn't deployed (see `.vercelignore`).

**CI:** `.github/workflows/tests.yml` runs the suite on every push and pull
request. It needs no secrets.

**Answer quality:** `eval/run_eval.py` uploads the fixture JD and résumé into a
fresh workspace on a running server, asks the 12 questions in
`eval/questions.json`, checks each answer (facts, refusals, "not in your
documents" handling, prompt injection) and scans for leaked contact details:
```bash
python eval/run_eval.py http://127.0.0.1:8000
python eval/run_eval.py https://your-app.vercel.app --model gpt-5.4-mini
```
It costs a few cents per run and exits non-zero on any failure.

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

---

## 8. Private workspaces

Every browser gets its own knowledge base:

- On the first API call the server issues a random 256-bit token in the
  `vm_ws` cookie (`HttpOnly`, `SameSite=Lax`, `Secure` over HTTPS, 30-day
  sliding expiry).
- Storage keys use a SHA-256 hash of that token
  (`vectormind:chunks:<provider>:ws:<hash>`), never the token itself.
- Search, the 3D map, document lists and deletion only ever see the caller's
  own workspace. Another visitor can't list, search or delete your files.
- Idle workspaces expire after `WORKSPACE_TTL_DAYS` (default 30) via Redis TTLs.
- Clearing cookies or switching browsers starts a new, empty workspace; the old
  one expires on its own.

There are no accounts: whoever holds the cookie owns the workspace. Anyone
with access to the same browser profile sees the same documents.

---

## 9. Rate limits and monitoring

Per client IP (fixed windows, shared through Redis; in memory locally):

| Variable | Default | Covers |
|----------|---------|--------|
| `RATE_ASK_PER_MIN` | 12 | questions per minute |
| `RATE_ASK_PER_DAY` | 300 | questions per day |
| `RATE_UPLOAD_PER_HOUR` | 30 | uploads per hour |
| `RATE_WRITE_PER_MIN` | 60 | deletes and feedback per minute |

Set a value to `0` to disable that limit. Over the limit the API returns
`429` with `Retry-After`, and the UI shows the message. If Redis is
unreachable the limiter fails open so the app keeps working.

**Logs:** each API request and each answer writes one JSON line (route,
status, latency, mode, model, number of sources, outcome) to stdout, which
shows under **Vercel → Logs**. Questions, answers and document text are never
logged.

**Feedback:** 👍/👎 ratings are stored in the `vectormind:feedback` Redis list
(newest 5000; rating, mode, model, source count, timestamp only).

---

## 10. Cleaning up data from older versions

Before private workspaces, every upload went into one shared list. The new
code never reads it, but the data is still in Redis. Delete it from the
Upstash / Redis console:
```
DEL vectormind:chunks:openai vectormind:chunks:openai:ver
```
(Use `:hf` instead of `:openai` if you embed with `HF_TOKEN`.) Then re-upload
your documents; they go into your own workspace.
