"""Central configuration: every path and setting lives here, nowhere else.

Why one config file?
    If a path or model name is hard-coded in five scripts, changing it means
    five edits and one forgotten bug. Here, every other module imports from
    this file, so there is a single source of truth.

    This paid off already: Groq shut down Llama 3.3 70B (Aug 2026). Because the
    model and provider live here + in .env, switching costs one line.
"""

from pathlib import Path
import os

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# This file is  <root>/src/specx/config.py  -> go up 3 levels to reach <root>.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"              # the original PDF (never modified)
PROCESSED_DIR = DATA_DIR / "processed"  # cleaned procedures, chunks (Sessions 2-3)
INDEX_DIR = DATA_DIR / "index"          # FAISS + BM25 index files (Session 4)
CACHE_DIR = DATA_DIR / "llm_cache"      # saved LLM responses (Session 5)
OUTPUT_DIR = PROJECT_ROOT / "outputs"   # extracted JSON / CSV results

MANUAL_PDF = RAW_DIR / "service_manual.pdf"

# ---------------------------------------------------------------------------
# LLM settings (read from the .env file)
# ---------------------------------------------------------------------------
# We talk to the LLM through the OpenAI-compatible API standard. Groq, Cerebras,
# OpenAI and a local Ollama all speak it, so changing provider = changing
# LLM_BASE_URL + LLM_API_KEY + LLM_MODEL in .env. No code changes.
load_dotenv(PROJECT_ROOT / ".env")

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")          # final answers + graded eval
LLM_DEV_MODEL = os.getenv("LLM_DEV_MODEL", "openai/gpt-oss-20b")   # cheap model while debugging

# 0 = most repeatable. Groq suggests 0.5-0.7 for reasoning models (to avoid repetition);
# we copy values rather than write prose, so we start at 0 and watch the invalid-JSON rate.
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))
# gpt-oss "thinks" before answering; "low" cuts those hidden tokens (cost + quota). "" = off.
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low")

# Embedding model runs locally (no API, no quota). Chosen in Session 4.
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")


def ensure_dirs() -> None:
    """Create the data/output folders if they don't exist yet."""
    for d in (RAW_DIR, PROCESSED_DIR, INDEX_DIR, CACHE_DIR, OUTPUT_DIR):
        d.mkdir(parents=True, exist_ok=True)
