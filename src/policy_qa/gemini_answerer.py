"""The real answerer: retrieve sections, ask Gemini for a structured answer, then check every citation in code.

Flow for one question:
    retriever.search(question, top_k)           -> the k closest sections (always k, even off-topic)
    build_prompt(question, hits)                -> the sections, labelled with doc_id and section number
    Gemini, JSON output in ModelAnswer's shape  -> answered / answer / citations
    check_citations(...)                        -> keep only citations whose quote is really in that section
                                                   (repairing near-misses from the source line), drop the rest
    no valid citation left on an answer?        -> ask once more, saying what was wrong; still none -> refuse

The model decides whether the sections answer the question; the code decides whether its citations are real.
"""

import logging
import re

from pydantic import BaseModel, Field, ValidationError

from policy_qa.answerer import REFUSAL_TEXT, RETRY_DELAYS_SECONDS, ProviderError, call_with_retries
from policy_qa.quotes import quote_in_source, snap_to_source
from policy_qa.retrieval import EmbeddingRetriever, ScoredSection
from policy_qa.schemas import Answer, Citation

logger = logging.getLogger("policy_qa")


# --- what we ask the model to return (sent to Gemini as a JSON schema) ---


class ModelCitation(BaseModel):
    doc_id: str = Field(description="The doc_id exactly as given in the section label, e.g. 04_business_travel_policy.")
    section: str = Field(description="The section number from the label, digits only, e.g. \"4\".")
    quote: str = Field(description="Text copied character for character from that section: one sentence or bullet.")


class ModelAnswer(BaseModel):
    answered: bool = Field(description="true only if the sections contain the answer.")
    answer: str = Field(description="The answer in plain language. If answered is false, say the policies do not cover it.")
    citations: list[ModelCitation] = Field(description="One per fact used; empty if answered is false.")


SYSTEM_INSTRUCTION = """\
You answer employees' questions about Kestrel Nova Ltd's company policies, using ONLY the policy sections given
in the message. You have no other knowledge of this company.

Deciding whether to answer:
- If the sections contain the answer, set answered to true.
- If they do not (the topic is missing, or only something related is mentioned), set answered to false, give no
  citations, and do not guess, estimate or give general advice.
- If the question has several parts and only some are covered, answer those parts, say plainly which part the
  policies do not cover, and set answered to true.

Writing the answer:
- Plain language, two to four sentences, no Markdown. Give the concrete figures and conditions from the text.
- When the question needs a calculation or comparison (a limit, a number of months, a share to repay), do it and
  show the figures briefly.
- Apply a rule only when its condition matches the question. If a rule depends on something the question does
  not state (for example, a rule for international trips when the question is about a domestic one), either
  leave it out or present it as conditional ("if the trip is international, ..."), never as something the
  employee must do.

Citations:
- Every fact in the answer must be supported by a citation. If you use sections from more than one document,
  cite each document.
- Cite only sections you actually relied on, not every section you were given.
- doc_id and section must be copied from the section's label.
- quote must be copied exactly, character for character, from that section's text: one sentence or one bullet
  point (without the leading "- "). Do not paraphrase, shorten with "...", fix wording, or join two bullets.
"""


def format_section(hit: ScoredSection) -> str:
    s = hit.section
    return (
        f'<section doc_id="{s.doc_id}" section="{s.section}">\n'
        f"{s.title} ({s.policy_code}), section {s.section}: {s.heading}\n"
        f"{s.text}\n"
        f"</section>"
    )


def build_prompt(question: str, hits: list[ScoredSection]) -> str:
    sections = "\n\n".join(format_section(h) for h in hits)
    return f"Policy sections:\n\n{sections}\n\nEmployee question:\n{question}"


SECTION_NUMBER_RE = re.compile(r"\d+")


def clean_section_number(raw: str) -> str:
    """'§4', '4.', 'Section 4' -> '4'. The contract wants the bare number as a string."""
    match = SECTION_NUMBER_RE.search(raw)
    return match.group() if match else raw.strip()


def check_citations(model_citations: list[ModelCitation], hits: list[ScoredSection]) -> tuple[list[Citation], list[str]]:
    """Keep the citations that point at a retrieved section and quote it for real. Returns (kept, problems).

    A quote that fails the exact check is replaced by the section line it overlaps most (snap_to_source), so
    what we return is always text from the file. Citations that can't be saved are dropped, and each reason is
    returned so the retry prompt can tell the model what went wrong.
    """
    by_key = {h.section.key: h.section for h in hits}
    kept: list[Citation] = []
    problems: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for c in model_citations:
        doc_id = c.doc_id.strip().removesuffix(".md")
        number = clean_section_number(c.section)
        section = by_key.get(f"{doc_id}#{number}")
        if section is None:
            problems.append(f"{doc_id} section {number} was not among the sections given")
            continue
        quote = c.quote.strip().removeprefix("- ")  # a bullet marker is Markdown, not part of the quote
        if not quote_in_source(quote, section.text):
            snapped = snap_to_source(quote, section.text)
            if snapped is None:
                problems.append(f'the quote "{quote[:80]}" is not in {doc_id} section {number}')
                continue
            logger.info("Quote repaired from source: %r -> %r", quote, snapped)
            quote = snapped
        identity = (doc_id, number, quote)
        if identity not in seen:
            seen.add(identity)
            kept.append(Citation(doc_id=doc_id, section=number, quote=quote))
    return kept, problems


def refusal() -> Answer:
    return Answer(answered=False, answer=REFUSAL_TEXT, citations=[])


class GeminiAnswerer:
    """Implements the Answerer protocol from answerer.py. `client` is a google.genai Client (or a test fake)."""

    def __init__(self, retriever: EmbeddingRetriever, client, model: str, top_k: int, thinking_level: str = "medium",
                 fallback_model: str | None = None):
        self.retriever = retriever
        self.client = client
        self.model = model
        # Used for the last attempt only, when the main model keeps failing with overloads or timeouts (we saw
        # 503 "high demand" on about 1 call in 3 on the free tier, 2026-12-09).
        self.fallback_model = fallback_model or model
        self.top_k = top_k
        self.thinking_level = thinking_level

    def _ask_model(self, prompt: str) -> ModelAnswer:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,  # the same question should get the same answer
            response_mime_type="application/json",
            response_json_schema=ModelAnswer.model_json_schema(),
            thinking_config=types.ThinkingConfig(thinking_level=self.thinking_level),
        )
        last_attempt = len(RETRY_DELAYS_SECONDS)

        def call(attempt: int):
            model = self.fallback_model if attempt == last_attempt else self.model
            return self.client.models.generate_content(model=model, contents=prompt, config=config)

        response = call_with_retries(call, "Gemini answer call")
        text = getattr(response, "text", None)
        if not text:
            raise ProviderError("Gemini returned no text (blocked or empty response)")
        try:
            return ModelAnswer.model_validate_json(text)
        except ValidationError as exc:
            raise ProviderError("Gemini returned JSON in the wrong shape") from exc

    def answer(self, question: str) -> Answer:
        hits = self.retriever.search(question, self.top_k)
        prompt = build_prompt(question, hits)
        result = self._ask_model(prompt)
        if not result.answered:
            return refusal()

        citations, problems = check_citations(result.citations, hits)
        if not citations:
            # The model says it answered but nothing it cited checks out. Ask once more, saying what was wrong.
            logger.warning("No valid citation (%s); retrying once", "; ".join(problems) or "none given")
            feedback = (
                "\n\nYour previous reply could not be used, because none of its citations could be verified: "
                + ("; ".join(problems) or "it gave no citations")
                + ". Copy each quote exactly from the section it cites, or set answered to false if the sections"
                " do not contain the answer."
            )
            result = self._ask_model(prompt + feedback)
            if not result.answered:
                return refusal()
            citations, problems = check_citations(result.citations, hits)
            if not citations:
                # An answer we can't support from the documents is a guess. Refusing is the honest outcome.
                logger.warning("Still no valid citation after retry (%s); refusing", "; ".join(problems))
                return refusal()

        return Answer(answered=True, answer=result.answer.strip(), citations=citations)


def build_gemini_answerer() -> GeminiAnswerer:
    """Everything the real service needs, from the environment: key, policies, cached embeddings, model.

    Called once at startup (app.py's lifespan). A missing key or policies folder fails here, loudly, before the
    service accepts a request. One Gemini client is shared by the embedder and the answerer.
    """
    from google import genai

    from google.genai import types

    from policy_qa.config import (
        GEMINI_CALL_TIMEOUT_MS,
        get_fallback_model,
        get_gemini_api_key,
        get_gemini_model,
        get_thinking_level,
        get_top_k,
        load_env,
    )
    from policy_qa.corpus import load_sections
    from policy_qa.retrieval import DEFAULT_CACHE_PATH, EmbeddingCache, GeminiEmbedder

    load_env()
    api_key = get_gemini_api_key()
    # Each HTTP call gives up after GEMINI_CALL_TIMEOUT_MS, so a hung call becomes a retry, not a 60 s wait.
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=GEMINI_CALL_TIMEOUT_MS))
    retriever = EmbeddingRetriever(
        load_sections(), GeminiEmbedder(api_key, client=client), EmbeddingCache(DEFAULT_CACHE_PATH)
    )
    return GeminiAnswerer(retriever, client, get_gemini_model(), get_top_k(), get_thinking_level(),
                          fallback_model=get_fallback_model())
