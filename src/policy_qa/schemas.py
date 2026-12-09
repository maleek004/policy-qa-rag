"""Request and response shapes from API_CONTRACT.md.

These models are the contract in code: if a response can't be built from them, it isn't sent.
"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

MAX_QUESTION_CHARS = 1000

# A str of 1-1000 characters. Pydantic already rejects numbers, lists and null for a str field; strict=True
# also stops it turning bytes into str, so the rule reads as "a JSON string, nothing else".
QuestionText = Annotated[str, StringConstraints(strict=True, min_length=1, max_length=MAX_QUESTION_CHARS)]


class AskRequest(BaseModel):
    question: QuestionText

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        # "   " passes min_length=1 but asks nothing, so it counts as empty.
        # We only check; the original string (spaces included) is what gets echoed back.
        if not value.strip():
            raise ValueError("question must not be blank")
        return value


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)  # policy file name without .md
    section: str = Field(min_length=1)  # top-level section number, as a string: "4"
    quote: str = Field(min_length=1)  # copied word for word from the document


class Answer(BaseModel):
    """What an answerer produces. The API adds the question to it."""

    answered: bool
    answer: str = Field(min_length=1)
    citations: list[Citation]

    @model_validator(mode="after")
    def citations_match_answered(self) -> "Answer":
        if self.answered and not self.citations:
            raise ValueError("an answered question needs at least one citation")
        if not self.answered and self.citations:
            raise ValueError("a refusal must have no citations")
        return self


class AskResponse(Answer):
    question: str


class ErrorResponse(BaseModel):
    """Body of every 4xx/5xx response: {"error": "<short message>"}. Built by app.error()."""

    error: str
