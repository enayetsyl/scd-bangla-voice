"""Shared helpers: settings from .env (never printed)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env():
    env = {}
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    for k in ("HF_TOKEN", "HF_USER", "HF_DATASET_REPO", "HF_MODEL_REPO", "RECORDINGS_DIR", "GEMINI_API_KEY"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    user = env.get("HF_USER", "")
    env.setdefault("HF_DATASET_REPO", f"{user}/scd-bangla-voice-data")
    env.setdefault("HF_MODEL_REPO", f"{user}/scd-bangla-voice-model")
    env.setdefault("RECORDINGS_DIR", str(ROOT / "data" / "recordings"))
    return env
