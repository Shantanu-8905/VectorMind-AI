"""Vercel serverless entrypoint — all /api/* routes are rewritten here."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import app  # noqa: E402,F401
