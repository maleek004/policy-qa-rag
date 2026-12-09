"""The answerer is the part that turns a question into an Answer.

Layer 0 ships a stub that always refuses, so the API shape can be tested before any AI exists.
Layer 2 replaces it with retrieval + Gemini behind the same interface.
"""

from typing import Protocol

from policy_qa.schemas import Answer

REFUSAL_TEXT = "The policy documents do not contain information about this."


class ProviderError(Exception):
    """The model provider failed (down, rate-limited, bad key, malformed output). Maps to HTTP 500."""


class Answerer(Protocol):
    def answer(self, question: str) -> Answer: ...


class StubAnswerer:
    """Refuses everything. Honest placeholder: it never claims an answer it doesn't have."""

    def answer(self, question: str) -> Answer:
        return Answer(answered=False, answer=REFUSAL_TEXT, citations=[])
