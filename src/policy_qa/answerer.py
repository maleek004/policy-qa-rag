"""The answerer is the part that turns a question into an Answer.

`StubAnswerer` always refuses: Layer 0 used it to test the API shape before any AI existed, and tests still use
it. The real one is `GeminiAnswerer` in gemini_answerer.py, behind the same interface.
"""

import logging
import time
from collections.abc import Callable, Sequence
from typing import Protocol, TypeVar

from policy_qa.schemas import Answer

REFUSAL_TEXT = "The policy documents do not contain information about this."


class ProviderError(Exception):
    """The model provider failed (down, rate-limited, bad key, malformed output). Maps to HTTP 500."""


T = TypeVar("T")
logger = logging.getLogger("policy_qa")

# HTTP codes worth another try: rate limit (429) and server-side trouble (500, 502, 503 "high demand", 504).
# A bad key (400/403) or an unknown model (404) will fail the same way every time, so those fail at once.
TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
RETRY_DELAYS_SECONDS = (1.0, 2.0)  # 3 attempts in all, 3 s of waiting; with 15 s per call, 48 s at worst


def is_transient(exc: Exception) -> bool:
    """True for provider errors that may succeed on a retry: an overload code (google-genai's APIError carries
    `.code`) or a call that hit its time limit (the SDK raises httpx's timeout errors)."""
    if getattr(exc, "code", None) in TRANSIENT_STATUS_CODES:
        return True
    return isinstance(exc, TimeoutError) or "Timeout" in type(exc).__name__


def call_with_retries(call: Callable[[int], T], what: str, delays: Sequence[float] = RETRY_DELAYS_SECONDS,
                      sleep: Callable[[float], None] | None = None) -> T:
    """Run `call(attempt)` (attempt = 0, 1, 2...), retrying transient provider errors after each delay. The
    attempt number lets the caller switch to a fallback model on the last try. Every other failure, or the last
    transient one, becomes ProviderError, which /ask turns into a 500."""
    for attempt in range(len(delays) + 1):
        try:
            return call(attempt)
        except Exception as exc:
            if attempt < len(delays) and is_transient(exc):
                logger.warning("%s failed (%s); retrying in %.0f s", what,
                               getattr(exc, "code", type(exc).__name__), delays[attempt])
                (sleep or time.sleep)(delays[attempt])  # looked up at call time, so tests can patch it
                continue
            raise ProviderError(f"{what} failed: {type(exc).__name__}") from exc
    raise AssertionError("unreachable")


class Answerer(Protocol):
    def answer(self, question: str) -> Answer: ...


class StubAnswerer:
    """Refuses everything. Honest placeholder: it never claims an answer it doesn't have."""

    def answer(self, question: str) -> Answer:
        return Answer(answered=False, answer=REFUSAL_TEXT, citations=[])
