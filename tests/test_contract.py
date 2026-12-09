"""Contract tests: one per rule or trap in API_CONTRACT.md. The answerer is faked, so these test the API only."""

import time

import pytest
from fastapi.testclient import TestClient

from policy_qa.answerer import REFUSAL_TEXT, ProviderError, StubAnswerer
from policy_qa.app import create_app
from policy_qa.config import DEFAULT_PORT, get_port
from policy_qa.schemas import Answer, Citation

HOTEL_QUOTE = "Domestic hotels: maximum **NGN 80,000 per night**."


class FixedAnswerer:
    def __init__(self, result: Answer):
        self.result = result
        self.calls: list[str] = []

    def answer(self, question: str) -> Answer:
        self.calls.append(question)
        return self.result


class RaisingAnswerer:
    def __init__(self, exc: Exception):
        self.exc = exc

    def answer(self, question: str) -> Answer:
        raise self.exc


class SlowAnswerer:
    def answer(self, question: str) -> Answer:
        time.sleep(2)
        return Answer(answered=False, answer=REFUSAL_TEXT, citations=[])


class SelfContradictingAnswerer:
    """Bypasses validation to return answered=True with no citations, like a buggy model wrapper might."""

    def answer(self, question: str) -> Answer:
        return Answer.model_construct(answered=True, answer="Yes.", citations=[])


ANSWERED = Answer(
    answered=True,
    answer="Yes. The domestic hotel limit is NGN 80,000 per night.",
    citations=[Citation(doc_id="04_business_travel_policy", section="4", quote=HOTEL_QUOTE)],
)


def client_for(answerer, **kwargs) -> TestClient:
    # raise_server_exceptions=False: we want to see the 500 the client would see, not a Python traceback.
    return TestClient(create_app(answerer=answerer, **kwargs), raise_server_exceptions=False)


@pytest.fixture
def stub_client() -> TestClient:
    return client_for(StubAnswerer())


# --- GET /health ---


def test_health_returns_ok(stub_client):
    response = stub_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["content-type"].startswith("application/json")


# --- POST /ask: successful shapes ---


def test_answered_response_has_exact_contract_fields():
    client = client_for(FixedAnswerer(ANSWERED))
    response = client.post("/ask", json={"question": "Is NGN 70,000 within the hotel limit?"})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"question", "answered", "answer", "citations"}
    assert body["answered"] is True
    assert body["citations"] == [{"doc_id": "04_business_travel_policy", "section": "4", "quote": HOTEL_QUOTE}]
    assert isinstance(body["citations"][0]["section"], str)


def test_refusal_has_empty_citations(stub_client):
    response = stub_client.post("/ask", json={"question": "Can I bring my dog to the office?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answered"] is False
    assert body["citations"] == []
    assert body["answer"] == REFUSAL_TEXT


@pytest.mark.parametrize(
    "question",
    ["  How much paternity leave do I get?  ", "Leave\nquestion\twith tabs", "Ça coûte NGN 70,000 — ok?", "x"],
)
def test_question_is_echoed_exactly_as_received(question):
    answerer = FixedAnswerer(ANSWERED)
    response = client_for(answerer).post("/ask", json={"question": question})
    assert response.status_code == 200
    assert response.json()["question"] == question
    assert answerer.calls == [question]


def test_question_of_exactly_1000_chars_is_accepted(stub_client):
    response = stub_client.post("/ask", json={"question": "a" * 1000})
    assert response.status_code == 200


def test_extra_request_fields_are_ignored(stub_client):
    response = stub_client.post("/ask", json={"question": "Hello?", "debug": True})
    assert response.status_code == 200


# --- POST /ask: validation errors are 422 with {"error": "..."} ---


@pytest.mark.parametrize(
    "payload",
    [
        {},  # missing
        {"question": ""},  # empty
        {"question": "   \n\t "},  # blank
        {"question": "a" * 1001},  # too long
        {"question": None},
        {"question": 42},  # not a string
        {"question": ["a list"]},
        {"wrong_field": "How much leave?"},
    ],
    ids=["missing", "empty", "blank", "too-long", "null", "number", "list", "wrong-field"],
)
def test_invalid_question_returns_422_error_object(stub_client, payload):
    response = stub_client.post("/ask", json=payload)
    assert response.status_code == 422
    body = response.json()
    assert set(body) == {"error"}
    assert isinstance(body["error"], str) and body["error"]


@pytest.mark.parametrize("raw", ["not json", '{"question": ', "[]", '"just a string"'])
def test_malformed_body_returns_422_error_object(stub_client, raw):
    response = stub_client.post("/ask", content=raw, headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert set(response.json()) == {"error"}


def test_unknown_route_uses_error_object(stub_client):
    response = stub_client.get("/nope")
    assert response.status_code == 404
    assert set(response.json()) == {"error"}


def test_wrong_method_uses_error_object(stub_client):
    response = stub_client.get("/ask")
    assert response.status_code == 405
    assert set(response.json()) == {"error"}


# --- POST /ask: failures are 500 with {"error": "..."}, never 200 + answered:false ---


@pytest.mark.parametrize(
    "exc",
    [ProviderError("Gemini is unavailable"), RuntimeError("bug"), ValueError("bad model output")],
    ids=["provider-down", "unexpected-bug", "bad-output"],
)
def test_answerer_failure_returns_500_error_object(exc):
    response = client_for(RaisingAnswerer(exc)).post("/ask", json={"question": "How much leave?"})
    assert response.status_code == 500
    body = response.json()
    assert set(body) == {"error"}
    assert "answered" not in body


def test_internal_error_message_does_not_leak_details():
    secret_ish = "key=AIza-should-not-leak"
    response = client_for(RaisingAnswerer(RuntimeError(secret_ish))).post("/ask", json={"question": "Hi?"})
    assert response.status_code == 500
    assert secret_ish not in response.text


def test_self_contradicting_answer_returns_500():
    response = client_for(SelfContradictingAnswerer()).post("/ask", json={"question": "Can I?"})
    assert response.status_code == 500
    assert set(response.json()) == {"error"}


def test_slow_answerer_times_out_with_500():
    # `with` keeps one event loop alive, as a real server does. Without it the test client opens a loop per
    # request and, on closing it, waits for the abandoned worker thread, which hides the early 500.
    with client_for(SlowAnswerer(), answer_timeout=0.2) as client:
        started = time.monotonic()
        response = client.post("/ask", json={"question": "Slow?"})
        elapsed = time.monotonic() - started
    assert response.status_code == 500
    assert set(response.json()) == {"error"}
    assert elapsed < 1.5


# --- configuration ---


def test_port_defaults_to_8000(monkeypatch):
    monkeypatch.delenv("PORT", raising=False)
    assert get_port() == DEFAULT_PORT == 8000


def test_port_comes_from_env(monkeypatch):
    monkeypatch.setenv("PORT", "9123")
    assert get_port() == 9123


@pytest.mark.parametrize("bad", ["abc", "0", "70000"])
def test_bad_port_fails_loudly(monkeypatch, bad):
    monkeypatch.setenv("PORT", bad)
    with pytest.raises(ValueError):
        get_port()
