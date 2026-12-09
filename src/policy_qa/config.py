"""Settings read from environment variables. No secrets have defaults here."""

import os
from pathlib import Path

from dotenv import load_dotenv

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"  # the repo root, wherever the command is run from
DEFAULT_PORT = 8000
DEFAULT_HOST = "127.0.0.1"
# The contract allows 60 s per request; we give up earlier so the 500 reaches the client in time.
DEFAULT_ANSWER_TIMEOUT_SECONDS = 50.0
# Sections retrieved per question, of 48. Small enough for the prompt, large enough that a two-policy question
# (graded q11, q12) gets both sections. Measured with `uv run python -m policy_qa.eval_retrieval`.
DEFAULT_TOP_K = 10
# Gemini model that writes the answers. Chosen by measurement on the 15 test questions (see README).
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
# How much the model "thinks" before answering: minimal | low | medium | high. Medium, measured 2026-12-09: on
# "I lost my work laptop" it wrote the theft-only police rule as conditional ("If the device was stolen, ...") in
# 5 of 5 tries; low stated it as a duty in 1 of 4 eval runs. Cost: about 3 s -> 10 s per answer.
DEFAULT_THINKING_LEVEL = "medium"
# Same low-cost tier, separate model: used for the last attempt when the main one is overloaded.
DEFAULT_FALLBACK_MODEL = "gemini-3.1-flash-lite"
# Time limit for one HTTP call to Gemini. 3 attempts x 15 s + 3 s of backoff stays under the 50 s answer timeout.
GEMINI_CALL_TIMEOUT_MS = 15_000


def load_env() -> None:
    """Copy the repo's .env file (if any) into os.environ. Variables already set in the shell win."""
    load_dotenv(ENV_FILE, override=False)


def get_gemini_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set: copy .env.example to .env and add your key")
    return key


def get_port() -> int:
    raw = os.environ.get("PORT", "").strip()
    if not raw:
        return DEFAULT_PORT
    port = int(raw)  # a non-number fails loudly at startup, not silently on 8000
    if not 1 <= port <= 65535:
        raise ValueError(f"PORT must be between 1 and 65535, got {port}")
    return port


def get_host() -> str:
    return os.environ.get("HOST", "").strip() or DEFAULT_HOST


def get_top_k() -> int:
    raw = os.environ.get("TOP_K", "").strip()
    top_k = int(raw) if raw else DEFAULT_TOP_K
    if top_k < 1:
        raise ValueError(f"TOP_K must be at least 1, got {top_k}")
    return top_k


def get_answer_timeout() -> float:
    raw = os.environ.get("ANSWER_TIMEOUT_SECONDS", "").strip()
    return float(raw) if raw else DEFAULT_ANSWER_TIMEOUT_SECONDS


def get_gemini_model() -> str:
    return os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL


def get_thinking_level() -> str:
    return os.environ.get("GEMINI_THINKING_LEVEL", "").strip() or DEFAULT_THINKING_LEVEL


def get_fallback_model() -> str:
    return os.environ.get("GEMINI_FALLBACK_MODEL", "").strip() or DEFAULT_FALLBACK_MODEL
