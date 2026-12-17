"""
VectorMind-AI — FastAPI backend (cloud edition, deployable to Vercel).

Serves a REST + Server-Sent-Events API for the browser frontend. The RAG
pipeline is the same as the local version, with every heavy dependency swapped
for a hosted service so it fits in a serverless function:

    embeddings   all-MiniLM-L6-v2 via the Hugging Face Inference API, or
                 OpenAI text-embedding-3-small truncated to 384-d
    vector store numpy brute-force L2 search (same maths as faiss.IndexFlatL2),
                 persisted in Upstash Redis when configured
    LLM          OpenAI and/or Groq (OpenAI-compatible chat completions, streamed)

Environment variables (set at least one LLM key):
    OPENAI_API_KEY                       OpenAI chat models (+ embeddings if no HF_TOKEN)
    GROQ_API_KEY                         Groq chat models
    HF_TOKEN                             optional — MiniLM embeddings via Hugging Face;
                                         takes precedence over OpenAI embeddings
    KV_REST_API_URL / KV_REST_API_TOKEN  optional — Upstash Redis for persistent
      (or UPSTASH_REDIS_REST_URL/_TOKEN)  uploads; without it uploads live only in
                                         memory and vanish on cold start
    OPENAI_MODELS / GROQ_MODELS          optional, comma-separated model ids
    MAX_CHUNKS                           optional cap on stored chunks (default 2000)

Run locally:
    python backend.py      ->  http://localhost:8000
On Vercel, api/index.py imports `app` from here.
"""

from __future__ import annotations

import json
import os
import re
import socket
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np
import requests
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "public"
SEED_PATH = BASE_DIR / "seed_index.json"


def _load_dotenv() -> None:
    """Minimal .env loader for local runs (Vercel injects env vars itself)."""
    env_file = BASE_DIR / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

EMBEDDING_DIM = 384
TOP_K = 3
MAX_UPLOAD_BYTES = 4 * 1024 * 1024  # Vercel rejects request bodies over 4.5 MB
MAX_CHUNKS = int(os.environ.get("MAX_CHUNKS", "2000"))


def _model_list(var: str, default: str) -> list[str]:
    return [m.strip() for m in os.environ.get(var, default).split(",") if m.strip()]


# Chat providers — both speak the OpenAI chat-completions protocol.
PROVIDERS = {
    name: cfg
    for name, cfg in {
        "openai": {
            "url": "https://api.openai.com/v1",
            "key": os.environ.get("OPENAI_API_KEY", ""),
            "models": _model_list("OPENAI_MODELS", "gpt-4.1-mini,gpt-4o-mini"),
        },
        "groq": {
            "url": "https://api.groq.com/openai/v1",
            "key": os.environ.get("GROQ_API_KEY", ""),
            "models": _model_list("GROQ_MODELS", "llama-3.3-70b-versatile,llama-3.1-8b-instant"),
        },
    }.items()
    if cfg["key"]
}
AVAILABLE_MODELS = [m for cfg in PROVIDERS.values() for m in cfg["models"]]


def provider_for(model: str) -> dict | None:
    return next((cfg for cfg in PROVIDERS.values() if model in cfg["models"]), None)


HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_EMBED_URL = (
    "https://router.huggingface.co/hf-inference/models/"
    "sentence-transformers/all-MiniLM-L6-v2/pipeline/feature-extraction"
)
OPENAI_EMBED_MODEL = "text-embedding-3-small"
# HF MiniLM wins when both are configured, since the bundled seed vectors are MiniLM.
EMBED_PROVIDER = "hf" if HF_TOKEN else ("openai" if "openai" in PROVIDERS else "")

REDIS_URL = os.environ.get("KV_REST_API_URL") or os.environ.get("UPSTASH_REDIS_REST_URL", "")
REDIS_TOKEN = os.environ.get("KV_REST_API_TOKEN") or os.environ.get("UPSTASH_REDIS_REST_TOKEN", "")
# Namespaced by embedding provider: vectors from different models aren't comparable.
REDIS_KEY = f"vectormind:chunks:{EMBED_PROVIDER or 'none'}"


# --------------------------------------------------------------------------- #
# Embeddings (Hugging Face Inference API or OpenAI)
# --------------------------------------------------------------------------- #
def embed(texts: list[str], batch_size: int = 32) -> np.ndarray:
    if not EMBED_PROVIDER:
        raise RuntimeError("No embedding provider: set HF_TOKEN or OPENAI_API_KEY.")
    out = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        if EMBED_PROVIDER == "hf":
            res = requests.post(
                HF_EMBED_URL,
                headers={"Authorization": f"Bearer {HF_TOKEN}"},
                json={"inputs": batch},
                timeout=60,
            )
        else:
            res = requests.post(
                f"{PROVIDERS['openai']['url']}/embeddings",
                headers={"Authorization": f"Bearer {PROVIDERS['openai']['key']}"},
                json={"model": OPENAI_EMBED_MODEL, "input": batch, "dimensions": EMBEDDING_DIM},
                timeout=60,
            )
        if res.status_code != 200:
            raise RuntimeError(f"Embedding API error {res.status_code}: {res.text[:200]}")
        body = res.json()
        out.extend(body if EMBED_PROVIDER == "hf" else [d["embedding"] for d in body["data"]])
    vectors = np.asarray(out, dtype="float32")
    # Match SentenceTransformer's normalised output (the seed vectors are unit-length).
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


# --------------------------------------------------------------------------- #
# Vector store: seed vectors + uploaded chunks (Redis or in-memory)
# --------------------------------------------------------------------------- #
def _redis(*commands: list) -> list:
    """Run commands through the Upstash REST pipeline endpoint."""
    res = requests.post(
        f"{REDIS_URL}/pipeline",
        headers={"Authorization": f"Bearer {REDIS_TOKEN}"},
        json=list(commands),
        timeout=15,
    )
    res.raise_for_status()
    return [r.get("result") for r in res.json()]


class VectorStore:
    def __init__(self) -> None:
        seed = json.loads(SEED_PATH.read_text(encoding="utf-8")) if SEED_PATH.exists() else []
        self.seed_docs = [s["text"] for s in seed]
        # Bundled seed vectors are MiniLM; other providers re-embed the seed texts lazily.
        self._seed_vecs = (
            np.asarray([s["vector"] for s in seed], dtype="float32").reshape(-1, EMBEDDING_DIM)
            if EMBED_PROVIDER == "hf"
            else None
        )
        self.persistent = bool(REDIS_URL and REDIS_TOKEN)
        # Uploaded chunks, cached in-process. With Redis we re-sync whenever
        # another instance has appended (detected via LLEN).
        self._docs: list[str] = []
        self._vecs = np.zeros((0, EMBEDDING_DIM), dtype="float32")

    def _sync(self) -> None:
        if not self.persistent:
            return
        (length,) = _redis(["LLEN", REDIS_KEY])
        if length == len(self._docs):
            return
        (rows,) = _redis(["LRANGE", REDIS_KEY, "0", "-1"])
        items = [json.loads(r) for r in rows]
        self._docs = [it["t"] for it in items]
        self._vecs = np.asarray(
            [it["v"] for it in items], dtype="float32"
        ).reshape(-1, EMBEDDING_DIM)

    @property
    def seed_vecs(self) -> np.ndarray:
        if self._seed_vecs is None:
            self._seed_vecs = (
                embed(self.seed_docs) if self.seed_docs
                else np.zeros((0, EMBEDDING_DIM), dtype="float32")
            )
        return self._seed_vecs

    def all(self) -> tuple[list[str], np.ndarray]:
        self._sync()
        return self.seed_docs + self._docs, np.vstack([self.seed_vecs, self._vecs])

    def add(self, texts: list[str], vectors: np.ndarray) -> None:
        self._sync()
        if len(self._docs) + len(texts) > MAX_CHUNKS:
            raise ValueError(f"Knowledge base is full ({MAX_CHUNKS} chunk limit).")
        if self.persistent:
            rows = [
                json.dumps({"t": t, "v": [round(float(x), 6) for x in v]})
                for t, v in zip(texts, vectors)
            ]
            _redis(["RPUSH", REDIS_KEY, *rows])
        self._docs.extend(texts)
        self._vecs = np.vstack([self._vecs, vectors])


store = VectorStore()


# --------------------------------------------------------------------------- #
# RAG core
# --------------------------------------------------------------------------- #
def chunk_text(text: str, max_words: int = 75, overlap: int = 15) -> list[str]:
    """~75 words ≈ the 100 BERT tokens the local version chunked by."""
    words = re.split(r"\s+", text.strip())
    chunks = []
    for i in range(0, len(words), max_words - overlap):
        chunk = " ".join(words[i : i + max_words]).strip()
        if len(chunk) > 20:
            chunks.append(chunk)
    return chunks


def extract_text_from_pdf(data: bytes) -> str:
    doc = fitz.open(stream=data, filetype="pdf")
    return "".join(page.get_text() for page in doc).strip()


def search(query: str, k: int = TOP_K) -> list[dict]:
    """Return the top-k chunks with their ids and squared-L2 distances."""
    docs, vecs = store.all()
    if len(docs) == 0:
        return []
    q = embed([query])[0]
    dists = ((vecs - q) ** 2).sum(axis=1)
    ids = np.argsort(dists)[: min(k, len(docs))]
    return [{"id": int(i), "text": docs[i], "distance": float(dists[i])} for i in ids]


def project_index_to_3d() -> list[dict]:
    """
    Project every stored embedding to 3D with PCA (SVD).
    This is what the frontend renders — the point cloud IS the vector index,
    not decoration.
    """
    docs, vectors = store.all()
    n = len(docs)
    if n == 0:
        return []

    centered = vectors - vectors.mean(axis=0, keepdims=True)
    # Top-3 principal components via SVD.
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:3].T  # (n, <=3)
    if coords.shape[1] < 3:
        coords = np.pad(coords, ((0, 0), (0, 3 - coords.shape[1])))

    # Normalise into a tidy cube for consistent framing in the scene.
    span = np.abs(coords).max(axis=0)
    span[span == 0] = 1.0
    coords = coords / span

    return [
        {
            "id": i,
            "x": float(coords[i, 0]),
            "y": float(coords[i, 1]),
            "z": float(coords[i, 2]),
            "label": (docs[i][:80] + "…") if len(docs[i]) > 80 else docs[i],
        }
        for i in range(n)
    ]


def build_prompt(query: str, hits: list[dict], safe_prompt: bool) -> str:
    if safe_prompt or not hits:
        return (
            "You are a helpful assistant. Use your general knowledge.\n\n"
            f"Question: {query}\n\nAnswer:"
        )
    context = "\n".join(h["text"] for h in hits[:TOP_K])
    return (
        "Answer using the following context. If insufficient, use general "
        f"knowledge.\n\nContext:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    )


# --------------------------------------------------------------------------- #
# LLM provider helpers
# --------------------------------------------------------------------------- #
def get_served_models() -> set[str]:
    """Model ids each configured provider actually serves to this key."""
    served: set[str] = set()
    for cfg in PROVIDERS.values():
        try:
            res = requests.get(
                f"{cfg['url']}/models",
                headers={"Authorization": f"Bearer {cfg['key']}"},
                timeout=5,
            )
            if res.ok:
                served.update(m["id"] for m in res.json().get("data", []))
        except requests.RequestException:
            pass
    return served


# --------------------------------------------------------------------------- #
# FastAPI app
# --------------------------------------------------------------------------- #
app = FastAPI(title="VectorMind-AI", version="3.0")


@app.get("/api/health")
def health() -> JSONResponse:
    served = get_served_models()
    try:
        docs, _ = store.all()
        n = len(docs)
    except Exception:  # noqa: BLE001 — Redis down shouldn't kill the health check
        n = len(store.seed_docs)
    return JSONResponse(
        {
            "llm_ready": bool(served) and bool(EMBED_PROVIDER),
            "persistent": store.persistent,
            "models": [{"name": m, "available": m in served} for m in AVAILABLE_MODELS],
            "chunks": n,
            "vectors": n,
        }
    )


@app.get("/api/points")
def points() -> JSONResponse:
    try:
        return JSONResponse({"points": project_index_to_3d()})
    except (RuntimeError, requests.RequestException) as exc:
        return JSONResponse({"points": [], "error": str(exc)}, status_code=502)


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)) -> JSONResponse:
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        return JSONResponse({"error": "File too large (4 MB max)."}, status_code=413)
    name = (file.filename or "").lower()
    try:
        if name.endswith(".pdf") or (file.content_type == "application/pdf"):
            content = extract_text_from_pdf(data)
        else:
            content = data.decode("utf-8", errors="ignore")
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": f"Could not read file: {exc}"}, status_code=400)

    chunks = chunk_text(content)
    if not chunks:
        return JSONResponse({"error": "No valid text found in document."}, status_code=400)

    try:
        store.add(chunks, embed(chunks))
    except (RuntimeError, ValueError, requests.RequestException) as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)

    pts = project_index_to_3d()
    return JSONResponse(
        {"indexed": len(chunks), "chunks": len(pts), "vectors": len(pts), "points": pts}
    )


@app.post("/api/ask")
def ask(
    query: str = Form(...),
    model: str = Form(""),
    safe_prompt: bool = Form(False),
) -> StreamingResponse:
    """
    Stream the answer as Server-Sent Events.

    Event sequence:
      event: meta   -> {"context": [...], "ids": [...], "model": ...}
      event: token  -> {"text": "..."}   (repeated)
      event: done   -> {}
      event: error  -> {"message": "..."}
    """
    model = model or (AVAILABLE_MODELS[0] if AVAILABLE_MODELS else "")

    def sse(event: str, payload: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(payload)}\n\n"

    def stream():
        try:
            hits = [] if safe_prompt else search(query, TOP_K)
        except (RuntimeError, requests.RequestException) as exc:
            yield sse("meta", {"context": [], "ids": [], "model": model, "safe_prompt": safe_prompt})
            yield sse("error", {"message": f"Retrieval failed: {exc}"})
            yield sse("done", {})
            return

        yield sse(
            "meta",
            {
                "context": hits,
                "ids": [h["id"] for h in hits],
                "model": model,
                "safe_prompt": safe_prompt,
            },
        )
        provider = provider_for(model)
        if provider is None:
            yield sse("error", {"message": (
                f"Model '{model}' is not enabled." if PROVIDERS
                else "No LLM key set on the server (OPENAI_API_KEY or GROQ_API_KEY)."
            )})
            yield sse("done", {})
            return
        try:
            with requests.post(
                f"{provider['url']}/chat/completions",
                headers={"Authorization": f"Bearer {provider['key']}"},
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": build_prompt(query, hits, safe_prompt)}],
                    "stream": True,
                },
                stream=True,
                timeout=120,
            ) as resp:
                if resp.status_code != 200:
                    yield sse("error", {"message": f"LLM API error {resp.status_code}: {resp.text[:200]}"})
                    yield sse("done", {})
                    return
                for line in resp.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    choices = json.loads(data).get("choices") or [{}]
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content")
                    if piece:
                        yield sse("token", {"text": piece})
        except requests.RequestException as exc:
            yield sse("error", {"message": f"Error contacting LLM API: {exc}"})
        yield sse("done", {})

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --------------------------------------------------------------------------- #
# Static frontend (local runs only — on Vercel the CDN serves public/)
# --------------------------------------------------------------------------- #
if not os.environ.get("VERCEL"):

    @app.get("/")
    def root() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")

    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    def find_free_port(preferred: int, host: str = "127.0.0.1", tries: int = 20) -> int:
        """Return `preferred` if it is free, else the next available port."""
        for candidate in range(preferred, preferred + tries):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex((host, candidate)) != 0:  # nothing listening
                    return candidate
            print(f"[VectorMind] Port {candidate} is in use — trying {candidate + 1} …")
        raise SystemExit(f"[VectorMind] No free port in {preferred}–{preferred + tries - 1}.")

    if not PROVIDERS:
        print("[VectorMind] WARNING: set OPENAI_API_KEY or GROQ_API_KEY in .env.")
    if not EMBED_PROVIDER:
        print("[VectorMind] WARNING: set HF_TOKEN or OPENAI_API_KEY in .env for embeddings.")
    host = "127.0.0.1"
    port = find_free_port(int(os.environ.get("PORT", "8000")), host)
    print(f"\n[VectorMind]  ->  Open  http://localhost:{port}\n")
    uvicorn.run(app, host=host, port=port, reload=False)
