# AGENT.md — working on VectorMind-AI

Guide for developers and AI coding agents changing this repo: how it fits
together, the rules that must not break, how to verify a change, and a log of
what has changed. Security details live in [SECURITY.md](SECURITY.md);
deploy and usage steps in [setup_run.md](setup_run.md).

## Layout

| Path | What it is |
|------|------------|
| `backend.py` | The whole server: FastAPI app, RAG pipeline, privacy guardrails, workspaces, rate limits |
| `api/index.py` | Vercel entry point; imports `app` from `backend.py` |
| `public/` | Static frontend: `index.html`, `app.js` (ES module, Three.js via import map), `style.css` |
| `seed_index.json` | Sample chunks + MiniLM vectors shown to workspaces with no uploads |
| `tests/test_backend.py` | Offline pytest suite (all external services faked) |
| `eval/` | Live answer-quality + privacy evaluation (`run_eval.py`, `questions.json`, fixture docs) |
| `.github/workflows/tests.yml` | CI: runs the test suite on every push / PR |
| `vercel.json` | Function config, `/api/*` rewrite, static security headers + CSP |
| `app.py`, `index_builder.py`, `req.txt` | Legacy offline Streamlit/Ollama version (not deployed) |

## Request flow

1. **Middleware** (`workspace_and_security`) rejects cross-origin writes, reads
   or issues the `vm_ws` cookie, and sets `request.state.wid` (SHA-256 of the token).
   It also adds security headers and logs one JSON line per API call.
2. **Upload:** `extract_text` → `redact` → `chunk_text` (section-aware) →
   `embed` (title + chunk) → `store.add(wid, …)`. Same-named files are replaced.
3. **Ask:** `rate_limited` → `search(…, wid=wid)` (cosine + BM25) →
   `relevant` cutoff → `build_messages` (mode-specific system prompt +
   `PRIVACY_RULE`) → stream from the provider through `StreamRedactor` and
   `VerbatimGuard` → SSE `meta` / `token` / `error` / `done`.
4. **Frontend** renders Markdown escape-first, cites `[n]` against `meta.context`,
   and saves finished turns to `localStorage` (`vm-chats`).

## Invariants — do not break these

- **Every store/search call is workspace-scoped.** `search`, `project_index_to_3d`,
  `store.view/add/delete/documents` all take the caller's `wid`. Never add a
  code path that reads another workspace or a global upload list.
- **Passage text never leaves the server.** `/api/ask` meta carries only
  `id`, `source`, `score`; `/api/points` labels are file names.
- **All document text is redacted before storage and again on read**, and the
  answer stream always goes through `StreamRedactor`.
- **Never log content.** `_log` lines carry metadata only (no questions,
  answers, document text, tokens or raw IPs).
- **The frontend never uses `innerHTML` with untrusted strings.** Model output
  goes through `renderMarkdown` (escape-first); names go through `textContent`.
- **Inline scripts in `index.html` are pinned by hash in the CSP.** If you edit
  them, update `vercel.json` (the `test_vercel_csp_matches_the_page` test tells
  you; regenerate with `backend.build_csp`).
- **No secrets in the repo.** Real keys go in `.env` (git-ignored) or Vercel env vars.

## Verify a change

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q                               # 92 tests, ~5 s, offline
python backend.py                                 # http://localhost:8000
python eval/run_eval.py http://127.0.0.1:8000     # live quality + leak check (costs cents)
```
Run the eval with each model you ship (`--model gpt-5.4-mini`, etc.). It is
paced at ~5 s per question to stay under the default rate limit.

## Conventions

- Python: one module, small functions, comments explain *why*. JSON error
  bodies are `{"error": "..."}` with a meaningful status code.
- Frontend: vanilla JS, no build step. Colours come from CSS tokens in
  `style.css` (light + dark). Wrap every `localStorage` access in try/catch
  (`store.get/set`).
- Tests: use `load_backend(**env)` for a fresh import with a clean
  environment, and `client(b, token)` for a browser with a fixed workspace.

## Changelog

### 2026-12-18 — private workspaces, document management, hardening
- **Per-user isolation:** each browser gets a private workspace (HttpOnly
  cookie → SHA-256 → Redis key with 30-day sliding TTL). Visitors can no
  longer see, search or delete each other's documents.
- **Document management:** `GET /api/documents`, `DELETE /api/documents/{id}`,
  `DELETE /api/documents`; sidebar list with × (two-click confirm) and
  "Clear all"; re-uploading a file name replaces it. Deletes use `LREM` on
  exact rows, so concurrent uploads aren't lost.
- **Sample data** is shown only until a workspace has its own files.
- **Rate limiting** per client IP for asks, uploads and writes (429 +
  `Retry-After`), configurable via `RATE_*` env vars.
- **Security:** same-origin check on writes, CSP (hash-pinned inline scripts)
  + `nosniff`, `DENY` framing, HSTS, `no-store` on API responses; question
  length cap (4000 chars); upload read capped at 4 MB.
- **Retrieval:** hybrid search (cosine + BM25 keyword bonus, `LEXICAL_WEIGHT`
  0.15) and section-aware chunking that keeps headed sections together.
- **Files:** `.docx` (stdlib zip/XML parser, DTD/entity and size guards) and
  `.md`; scanned PDFs get a clear OCR message.
- **Models:** `gpt-5.4-mini` added and labelled "reasoning"; reasoning models
  get `reasoning_effort` (low, or medium in *Knowledge base + AI*).
- **Product:** saved conversations (Recent chats, browser-only), Markdown
  export per answer, 👍/👎 feedback (`/api/feedback`, metadata only).
- **Ops:** structured JSON logs, GitHub Actions CI, live eval suite.
- **Fix:** clicking a source chip right after an answer no longer gets its
  highlight wiped by the closing map animation.

### 2026-12-17 — answer modes, stalled answers, layout
- Answer modes: *Knowledge base*, *Knowledge base + AI* (deeper, 8 chunks,
  "Beyond your documents" section), *General AI*.
- Fixed answers never appearing while the vector panel was hidden (tweens
  only advanced while the canvas rendered) and the status text rendering
  into a loading dot.
- Sources list only files the answer actually cites; layout polish.

### Earlier
- Privacy guardrails (layered redaction, prompt rules, verbatim cut-off);
  passages hidden from the browser.
- Grounded answers with conversation history, source file names and a
  relevance cutoff.
- Frontend redesign and the offline backend test suite.
- Vercel deployment: FastAPI serverless function, hosted embeddings and LLMs,
  Upstash / redis:// persistence.
