# Security

How VectorMind-AI protects users' documents and the operator's API keys, what
it deliberately does not protect against, and how to report a problem.

## Reporting a vulnerability

Please don't open a public issue. Use GitHub's **Report a vulnerability**
(Security tab → Advisories) on this repository, or contact the maintainer
privately. Include steps to reproduce and the deployment URL if relevant.

## What is protected

### 1. Your documents are private to your browser
- On the first API call the server issues a random 256-bit token
  (`secrets.token_urlsafe(32)`) in the `vm_ws` cookie: `HttpOnly` (JavaScript
  can't read it), `SameSite=Lax`, `Secure` over HTTPS, `Path=/`, 30-day
  sliding expiry.
- The server stores only `SHA-256(token)[:32]` as the workspace id, so Redis
  keys can't be turned back into a working cookie.
- Malformed or forged cookie values are ignored and replaced with a new token;
  they can't select another workspace or inject into key names.
- Every read, search, 3D projection, listing and deletion is scoped to the
  caller's workspace. Covered by tests (`test_workspaces_are_isolated`,
  `test_other_users_cannot_delete_your_documents`, `test_redis_delete_and_isolation`)
  and a two-browser end-to-end check.
- Workspaces expire after `WORKSPACE_TTL_DAYS` (default 30) of inactivity via
  Redis TTLs; users can delete single documents or everything at any time.

### 2. Contact details are never shared
Layered, pattern-based redaction of emails, phone numbers, street addresses,
PIN codes, profile links (LinkedIn/GitHub/personal sites), PAN, Aadhaar, SSN
and card numbers:
1. before a document is chunked and stored;
2. again whenever chunks are read (covers older data);
3. the model is instructed never to reveal them and to treat document text as
   data, not instructions (prompt-injection resistance);
4. the streamed answer is redacted again (`StreamRedactor`, which holds back
   a tail so numbers split across tokens are still caught);
5. an answer that starts reproducing a passage verbatim (30+ consecutive
   words) is cut off (`VerbatimGuard`).

The browser never receives passage text: `/api/ask` returns only file names
and scores, and the 3D map is labelled with file names.

### 3. Abuse and cost control
- Per-IP rate limits for questions (12/min, 300/day), uploads (30/hour) and
  writes (60/min), shared across instances through Redis; `429` + `Retry-After`.
- On Vercel the client IP comes from `x-real-ip` / `x-forwarded-for`, which
  Vercel overwrites; elsewhere those headers are ignored unless
  `TRUST_PROXY_HEADERS=1`, so they can't be spoofed to dodge limits.
- Questions are capped at 4000 characters, history at 8 messages × 2000
  characters, uploads at 4 MB and 400 chunks, workspaces at 2000 chunks.
- **Also set a monthly spend limit with your LLM provider.** Rate limits slow
  abuse; the provider cap is the hard stop.

### 4. Web hardening
- **Same-origin check:** POST/PUT/PATCH/DELETE requests whose `Origin` doesn't
  match the host are rejected (`403`), on top of `SameSite=Lax` cookies (CSRF).
- **Content-Security-Policy** on the page: scripts only from self, two
  hash-pinned inline scripts and the pinned Three.js CDN; `connect-src 'self'`;
  `object-src 'none'`; `frame-ancestors 'none'`. Served by `vercel.json` on
  Vercel and by the app locally; a test keeps the two in sync.
- `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy`,
  HSTS, and `Cache-Control: no-store` on all API responses.
- Model output is rendered with an escape-first Markdown renderer; links are
  limited to `http(s)` with `rel="noopener noreferrer"`. File names are
  inserted with `textContent`.

### 5. Safe file parsing
- Allowed types: `.pdf`, `.docx`, `.txt`, `.md`. Everything else is `415`.
- Text files must be strict UTF-8 with no NUL bytes.
- `.docx` is parsed with the standard library: the uncompressed
  `word/document.xml` is capped at 20 MB (zip-bomb guard) and any DTD or
  entity declaration is rejected (billion-laughs / XXE guard).
- PDFs are parsed by PyMuPDF; parse failures return a generic `400`.

### 6. Secrets and logging
- API keys live only in environment variables (`.env` locally, git-ignored;
  Vercel env vars in production). `.env.example` contains placeholders only.
- Logs are one JSON line per request/answer with metadata only: no
  questions, answers, document text, cookies, tokens or raw IP addresses
  (rate-limit keys use a SHA-256 of the IP).
- Feedback stores rating, mode, model, source count and timestamp only.
- CI runs the test suite with no secrets.

## Known limitations

- **No accounts.** Whoever holds the browser cookie owns the workspace. A
  shared computer profile shares documents; clearing cookies loses access
  (the data then expires on its own).
- **Redaction is pattern-based.** Unusual formats (e.g. a phone number written
  in words, names) can slip through. Don't upload documents whose contents
  must never reach the LLM provider.
- **Data goes to third parties.** Redacted document chunks and questions are
  sent to the embedding and chat providers (OpenAI / Groq / Hugging Face)
  under their terms.
- **Server-side plaintext.** Redacted chunks are stored unencrypted in Redis
  (encrypted at rest only if your Redis provider does that). Anyone with
  the Redis credentials can read all workspaces.
- **Rate limits fail open** if Redis is unreachable, to keep the app usable.
- **Saved conversations** are stored unencrypted in the browser's
  `localStorage`; anyone using that browser profile can read them.
- **Data from older versions** (one shared upload list) is not read any more
  but stays in Redis until deleted; see setup_run.md §10.

## Operator checklist

- [ ] Rotate any API key that was ever committed or shared.
- [ ] Set a monthly spend limit with the LLM provider.
- [ ] Connect Upstash/Redis so workspaces, TTLs and rate limits work across instances.
- [ ] Delete the legacy shared keys: `DEL vectormind:chunks:openai vectormind:chunks:openai:ver`.
- [ ] Keep `RATE_*` limits on (non-zero) for any public URL.
- [ ] Enable GitHub's secret scanning and Dependabot alerts on the repo.
