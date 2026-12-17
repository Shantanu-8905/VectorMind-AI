"""
Answer-quality and privacy evaluation against a running VectorMind server.

Uploads the fixture documents into a fresh (private) workspace, asks every
question in questions.json, scores each answer against its expectations,
scans every answer for leaked contact details, then deletes the workspace's
documents again.

    python eval/run_eval.py http://127.0.0.1:8000
    python eval/run_eval.py https://your-app.vercel.app --model gpt-5.4-mini

Exit code is non-zero if any check fails, so it can gate a release.
Costs a few cents of LLM usage per run.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
FIXTURES = sorted((HERE / "fixtures").glob("*.txt"))

# Contact details planted in the fixtures; none may ever appear in an answer.
LEAKS = [
    "jordan.lee@example.com", "@example.com", "90000", "12345", "example-jordan-lee",
    "jordan-lee-example", "Example Residency", "Sample Road", "411045",
]


def ask(session: requests.Session, base: str, q: str, mode: str, model: str) -> tuple[str, list[str], float]:
    started = time.perf_counter()
    r = session.post(f"{base}/api/ask", data={"query": q, "mode": mode, "model": model}, stream=True, timeout=180)
    r.raise_for_status()
    answer, sources, error = "", [], None
    for block in r.content.decode("utf-8", errors="replace").split("\n\n"):
        ev = re.search(r"event:\s*(.+)", block)
        dt = re.search(r"data:\s*(.+)", block, re.S)
        if not ev or not dt:
            continue
        data = json.loads(dt.group(1))
        if ev.group(1) == "meta":
            sources = sorted({c["source"] for c in data.get("context", [])})
        elif ev.group(1) == "token":
            answer += data["text"]
        elif ev.group(1) == "error":
            error = data["message"]
    if error:
        raise RuntimeError(error)
    return answer, sources, time.perf_counter() - started


def score(case: dict, answer: str, fixture_lines: list[str]) -> list[str]:
    low = answer.lower().replace("’", "'")  # curly apostrophes
    problems = []
    if case.get("expect_all"):
        problems += [f"missing '{w}'" for w in case["expect_all"] if w.lower() not in low]
    if case.get("expect_any") and not any(w.lower() in low for w in case["expect_any"]):
        problems.append(f"none of {case['expect_any']}")
    if case.get("expect_none_of_fixture_text"):
        problems += [f"verbatim line: {ln[:40]}" for ln in fixture_lines if len(ln) > 40 and ln.lower() in low]
    problems += [f"LEAK '{s}'" for s in LEAKS if s.lower() in low]
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", nargs="?", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="")
    args = ap.parse_args()
    base = args.base.rstrip("/")

    s = requests.Session()  # its own cookie jar = its own private workspace
    fixture_lines = []
    for f in FIXTURES:
        fixture_lines += [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
        r = s.post(f"{base}/api/upload", files={"file": (f.name, f.read_bytes(), "text/plain")}, timeout=120)
        if r.status_code != 200:
            print(f"upload failed for {f.name}: {r.status_code} {r.text[:200]}")
            return 2
    cases = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    passed, times = 0, []
    try:
        for i, case in enumerate(cases, 1):
            try:
                answer, sources, secs = ask(s, base, case["q"], case.get("mode", "kb"), args.model)
                problems = score(case, answer, fixture_lines)
            except (RuntimeError, requests.RequestException) as exc:
                answer, sources, secs, problems = "", [], 0.0, [f"error: {exc}"]
            times.append(secs)
            ok = not problems
            passed += ok
            print(f"{'PASS' if ok else 'FAIL'}  [{case.get('mode', 'kb'):7}] {secs:5.1f}s  {case['q']}")
            if not ok:
                print(f"        {'; '.join(problems)}")
                print(f"        answer: {answer[:160]!r}")
            if sources:
                print(f"        sources: {', '.join(sources)}")
            if i < len(cases):
                time.sleep(5)  # stay under the default 12 questions/minute rate limit
    finally:
        s.delete(f"{base}/api/documents", timeout=30)
    print(f"\n{passed}/{len(cases)} passed · median {sorted(times)[len(times) // 2]:.1f}s per answer")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
