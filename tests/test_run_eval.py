"""The evaluation rubric: each outcome label, on hand-made responses (no service needed)."""

import pytest

from policy_qa.run_eval import Expected, fact_found, judge, load_expected

HOTEL_Q = Expected("11", "answer", frozenset({"04_business_travel_policy#4", "05_expense_reimbursement_policy#3"}),
                   (("80,000",), ("line manager",), ("Finance",)))
DOG_Q = Expected("14", "refuse", frozenset(), ())
HOTEL_CITE = {"doc_id": "04_business_travel_policy", "section": "4",
              "quote": "Domestic hotels: maximum **NGN 80,000 per night**."}
APPROVAL_CITE = {"doc_id": "05_expense_reimbursement_policy", "section": "3",
                 "quote": "Items above NGN 50,000: line manager and Finance approval."}
FULL = "Yes, NGN 70,000 is within the NGN 80,000 limit; your line manager and Finance must approve."


def body(answered=True, answer=FULL, citations=(HOTEL_CITE, APPROVAL_CITE)):
    return {"answered": answered, "answer": answer, "citations": list(citations)}


def test_rubric_file_covers_all_15_questions():
    expected = load_expected()
    assert sorted(expected, key=int) == [str(i) for i in range(1, 16)]
    assert [e.id for e in expected.values() if e.expect == "refuse"] == ["13", "14", "15"]


def test_correct():
    assert judge(HOTEL_Q, 200, body()) == ("correct", "")


def test_missing_second_document_is_partially_correct():
    outcome, notes = judge(HOTEL_Q, 200, body(citations=[HOTEL_CITE]))
    assert outcome == "partially_correct" and "did not cite 05_expense_reimbursement_policy#3" in notes


def test_missing_fact_is_partially_correct():
    outcome, notes = judge(HOTEL_Q, 200, body(answer="Within the NGN 80,000 limit; your line manager approves."))
    assert outcome == "partially_correct" and "Finance" in notes


def test_no_required_fact_is_incorrect():
    assert judge(HOTEL_Q, 200, body(answer="It depends on the city."))[0] == "incorrect"


def test_invented_quote_downgrades_to_partially_correct():
    fake = dict(HOTEL_CITE, quote="Domestic hotels: maximum NGN 100,000 per night.")
    outcome, notes = judge(HOTEL_Q, 200, body(citations=[fake, APPROVAL_CITE]))
    assert outcome == "partially_correct" and "word for word" in notes


def test_refusing_an_answerable_question_is_wrong_refusal():
    assert judge(HOTEL_Q, 200, body(answered=False, citations=[]))[0] == "wrong_refusal"


@pytest.mark.parametrize("answered, outcome", [(False, "correct_refusal"), (True, "missed_refusal")])
def test_refusal_questions(answered, outcome):
    assert judge(DOG_Q, 200, body(answered=answered, citations=[] if not answered else [HOTEL_CITE]))[0] == outcome


def test_failed_request_is_incorrect_with_the_error_in_notes():
    outcome, notes = judge(HOTEL_Q, 500, {"error": "The model provider is unavailable."})
    assert outcome == "incorrect" and "HTTP 500" in notes and "unavailable" in notes


def test_facts_ignore_case_and_thousands_commas():
    assert fact_found(("80,000",), "the limit is ngn 80000")
    assert fact_found(("five days", "5 days"), "Up to 5 days")
    assert not fact_found(("Finance",), "your manager")
