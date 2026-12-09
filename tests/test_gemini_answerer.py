"""GeminiAnswerer with a fake Gemini client: refusals, citation checking, retries and provider failures.

FakeGemini returns scripted JSON replies (or raises), and records every prompt and config it receives, so each
rule is tested exactly and offline. The live tests at the bottom run only with RUN_LIVE_TESTS=1.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from policy_qa import answerer as answerer_module
from policy_qa.answerer import REFUSAL_TEXT, ProviderError, call_with_retries
from policy_qa.app import create_app
from policy_qa.corpus import Section
from policy_qa.gemini_answerer import GeminiAnswerer, ModelAnswer, build_prompt, clean_section_number
from policy_qa.quotes import quote_in_source
from policy_qa.retrieval import ScoredSection

HOTEL = Section("04_business_travel_policy", "4", "Accommodation",
                "- Domestic hotels: maximum **NGN 80,000 per night**.\n- International hotels: maximum **USD 180 per night**.",
                title="Business Travel Policy", policy_code="FIN-03")
APPROVAL = Section("05_expense_reimbursement_policy", "3", "Approvals",
                   "- Items **above NGN 50,000**: line manager **and** Finance approval.",
                   title="Expense Reimbursement Policy", policy_code="FIN-01")
NOT_RETRIEVED = Section("09_code_of_conduct_gifts_policy", "2", "Gifts", "Gifts above NGN 20,000 must be declared.",
                        title="Gifts Policy", policy_code="HR-09")


class FakeRetriever:
    def __init__(self, sections):
        self.sections = sections
        self.queries = []

    def search(self, query, k):
        self.queries.append((query, k))
        return [ScoredSection(s, 0.7) for s in self.sections[:k]]


class APIError(Exception):
    """Stands in for google.genai.errors.APIError, which carries an HTTP status as `.code`."""

    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.code = code


def reply(answered, answer="A.", citations=()):
    return json.dumps({"answered": answered, "answer": answer,
                       "citations": [dict(zip(("doc_id", "section", "quote"), c)) for c in citations]})


class FakeGemini:
    """`replies` are consumed in order: a JSON string is returned as response.text, an exception is raised."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []
        self.models = self

    def generate_content(self, *, model, contents, config):
        self.calls.append(SimpleNamespace(model=model, prompt=contents, config=config))
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(text=item)


@pytest.fixture(autouse=True)
def no_retry_sleep(monkeypatch):
    monkeypatch.setattr(answerer_module.time, "sleep", lambda seconds: None)


def make(*replies, sections=(HOTEL, APPROVAL)):
    fake = FakeGemini(*replies)
    return GeminiAnswerer(FakeRetriever(list(sections)), fake, model="test-model", top_k=10), fake


GOOD_HOTEL = ("04_business_travel_policy", "4", "Domestic hotels: maximum **NGN 80,000 per night**.")
FAKE_QUOTE = ("04_business_travel_policy", "4", "Domestic hotels: maximum NGN 100,000 per night, no approval needed.")


# --- answering and refusing ---


def test_supported_answer_is_returned_with_its_citation():
    a, _ = make(reply(True, "Yes, within the NGN 80,000 limit.", [GOOD_HOTEL]))
    result = a.answer("Is NGN 70,000 within the hotel limit?")
    assert result.answered and result.answer == "Yes, within the NGN 80,000 limit."
    assert [(c.doc_id, c.section, c.quote) for c in result.citations] == [GOOD_HOTEL]


def test_refusal_uses_fixed_text_and_drops_any_citations():
    a, _ = make(reply(False, "Probably two dogs are fine.", [GOOD_HOTEL]))
    result = a.answer("Can I bring my dog?")
    assert not result.answered and result.answer == REFUSAL_TEXT and result.citations == []


def test_two_document_answer_keeps_both_citations():
    a, _ = make(reply(True, "Within limit; manager and Finance approve.",
                      [GOOD_HOTEL, ("05_expense_reimbursement_policy", "3", "line manager **and** Finance approval")]))
    assert {c.doc_id for c in a.answer("q").citations} == {"04_business_travel_policy", "05_expense_reimbursement_policy"}


def test_messy_labels_are_cleaned():
    a, _ = make(reply(True, "A.", [("04_business_travel_policy.md", "§4.", "- Domestic hotels: maximum **NGN 80,000 per night**.")]))
    c = a.answer("q").citations[0]
    assert (c.doc_id, c.section, c.quote) == GOOD_HOTEL


def test_duplicate_citations_are_merged():
    a, _ = make(reply(True, "A.", [GOOD_HOTEL, GOOD_HOTEL]))
    assert len(a.answer("q").citations) == 1


@pytest.mark.parametrize("raw, number", [("4", "4"), ("§4", "4"), ("4.", "4"), ("Section 12", "12")])
def test_clean_section_number(raw, number):
    assert clean_section_number(raw) == number


# --- the citation checks: the rigor gate's planted fake ---


def test_planted_fake_quote_is_dropped_and_the_real_one_kept():
    a, _ = make(reply(True, "A.", [FAKE_QUOTE, ("05_expense_reimbursement_policy", "3",
                                                "Items above NGN 50,000: line manager and Finance approval.")]))
    result = a.answer("q")
    assert [c.doc_id for c in result.citations] == ["05_expense_reimbursement_policy"]


def test_near_miss_quote_is_replaced_by_the_source_line():
    a, _ = make(reply(True, "A.", [("04_business_travel_policy", "4", "Domestic hotels maximum NGN 80000 per night")]))
    quote = a.answer("q").citations[0].quote
    assert quote == "Domestic hotels: maximum **NGN 80,000 per night**."
    assert quote_in_source(quote, HOTEL.text)


def test_citation_to_a_section_that_was_not_retrieved_is_dropped():
    a, _ = make(reply(True, "A.", [("09_code_of_conduct_gifts_policy", "2", "Gifts above NGN 20,000 must be declared."),
                                   GOOD_HOTEL]))
    assert [c.doc_id for c in a.answer("q").citations] == ["04_business_travel_policy"]


def test_no_valid_citation_triggers_one_retry_that_explains_why():
    a, fake = make(reply(True, "A.", [FAKE_QUOTE]), reply(True, "A.", [GOOD_HOTEL]))
    result = a.answer("q")
    assert result.answered and len(fake.calls) == 2
    assert "none of its citations could be verified" in fake.calls[1].prompt and "is not in 04_business_travel_policy" in fake.calls[1].prompt


def test_still_no_valid_citation_after_retry_means_refusal():
    a, fake = make(reply(True, "A guess.", [FAKE_QUOTE]), reply(True, "Another guess.", []))
    result = a.answer("q")
    assert not result.answered and result.citations == [] and len(fake.calls) == 2


def test_retry_may_turn_into_a_refusal():
    a, _ = make(reply(True, "A.", []), reply(False, "Not covered."))
    assert not a.answer("q").answered


# --- what is sent to Gemini ---


def test_prompt_labels_each_section_and_ends_with_the_question():
    prompt = build_prompt("Hotel limit?", [ScoredSection(HOTEL, 0.7)])
    assert '<section doc_id="04_business_travel_policy" section="4">' in prompt
    assert "NGN 80,000" in prompt and prompt.endswith("Employee question:\nHotel limit?")


def test_request_uses_json_schema_zero_temperature_and_top_k():
    a, fake = make(reply(False))
    a.answer("q")
    config = fake.calls[0].config
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == ModelAnswer.model_json_schema()
    assert config.temperature == 0.0 and config.system_instruction
    assert a.retriever.queries == [("q", 10)]


# --- provider failures: always ProviderError (a 500), never a refusal ---


def test_overload_is_retried_then_succeeds():
    a, fake = make(APIError(503), APIError(429), reply(True, "A.", [GOOD_HOTEL]))
    assert a.answer("q").answered and len(fake.calls) == 3


def test_overload_that_persists_becomes_provider_error():
    a, fake = make(APIError(503), APIError(503), APIError(503))
    with pytest.raises(ProviderError):
        a.answer("q")
    assert len(fake.calls) == 3


def test_bad_key_is_not_retried():
    a, fake = make(APIError(403))
    with pytest.raises(ProviderError):
        a.answer("q")
    assert len(fake.calls) == 1


@pytest.mark.parametrize("text", ["", "not json", '{"answered": true}'])
def test_empty_or_malformed_reply_is_provider_error(text):
    a, _ = make(text)
    with pytest.raises(ProviderError):
        a.answer("q")


def test_call_with_retries_waits_the_given_delays():
    waits, attempts = [], []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise APIError(500)
        return "ok"

    assert call_with_retries(lambda attempt: flaky(), "test", delays=(1.0, 3.0), sleep=waits.append) == "ok"
    assert waits == [1.0, 3.0]


def test_last_attempt_uses_the_fallback_model():
    fake = FakeGemini(APIError(503), APIError(503), reply(True, "A.", [GOOD_HOTEL]))
    a = GeminiAnswerer(FakeRetriever([HOTEL]), fake, model="main", top_k=10, fallback_model="backup")
    assert a.answer("q").answered
    assert [c.model for c in fake.calls] == ["main", "main", "backup"]


def test_timeout_counts_as_transient():
    class ReadTimeout(Exception):
        pass

    a, fake = make(ReadTimeout(), reply(False))
    assert not a.answer("q").answered and len(fake.calls) == 2


# --- through the HTTP API ---


def test_api_returns_verified_answer():
    a, _ = make(reply(True, "Yes.", [GOOD_HOTEL]))
    body = TestClient(create_app(answerer=a)).post("/ask", json={"question": "Hotel limit?"}).json()
    assert body["answered"] is True and body["citations"][0]["section"] == "4"


def test_api_provider_failure_is_500_not_a_refusal():
    a, _ = make(APIError(503), APIError(503), APIError(503))
    response = TestClient(create_app(answerer=a), raise_server_exceptions=False).post("/ask", json={"question": "q"})
    assert response.status_code == 500 and "error" in response.json()


def test_default_app_builds_the_gemini_answerer_at_startup(monkeypatch):
    built = []
    fake, _ = make(reply(False))

    def build():
        built.append(1)
        return fake

    monkeypatch.setattr("policy_qa.gemini_answerer.build_gemini_answerer", build)
    with TestClient(create_app()) as client:  # `with` runs the lifespan startup
        assert built == [1]
        assert client.post("/ask", json={"question": "q"}).json()["answered"] is False


# --- live: real Gemini, real policies ---

live = pytest.mark.skipif(os.environ.get("RUN_LIVE_TESTS") != "1", reason="calls Gemini; set RUN_LIVE_TESTS=1")
POLICIES = Path(__file__).resolve().parents[1] / "policies"


@pytest.fixture(scope="module")
def real():
    from policy_qa.gemini_answerer import build_gemini_answerer

    return build_gemini_answerer()


@live
def test_live_answer_cites_real_text(real):
    result = real.answer("How much paternity leave do I get?")
    assert result.answered
    assert "08_parental_leave_policy" in {c.doc_id for c in result.citations}
    for c in result.citations:  # the graders' check, against the whole file
        assert quote_in_source(c.quote, (POLICIES / f"{c.doc_id}.md").read_text(encoding="utf-8"))


@live
def test_live_out_of_scope_question_is_refused(real):
    result = real.answer("Can I bring my dog to the office?")
    assert not result.answered and result.citations == []
