"""Quote checking with the graders' rule, and repairing near-miss quotes from the source line."""

from pathlib import Path

import pytest

from policy_qa.quotes import normalize_for_match, numbers, quote_in_source, snap_to_source, source_lines

POLICIES = Path(__file__).resolve().parents[1] / "policies"
TRAVEL = (POLICIES / "04_business_travel_policy.md").read_text(encoding="utf-8")
HOURS = (POLICIES / "10_working_hours_and_overtime_policy.md").read_text(encoding="utf-8")


def test_normalize_drops_markdown_symbols_and_extra_spaces():
    assert normalize_for_match("## 4.  **NGN 80,000**\n- per   night") == "4. NGN 80,000 per night"


def test_contract_example_quote_is_found_with_or_without_markdown():
    assert quote_in_source("Domestic hotels: maximum **NGN 80,000 per night**.", TRAVEL)
    assert quote_in_source("Domestic hotels: maximum NGN 80,000 per night.", TRAVEL)


def test_invented_quote_is_rejected():
    # The planted fake: plausible wording, wrong number.
    assert not quote_in_source("Domestic hotels: maximum NGN 100,000 per night.", TRAVEL)


def test_paraphrase_is_rejected():
    assert not quote_in_source("Hotels in Nigeria are capped at NGN 80,000 a night.", TRAVEL)


@pytest.mark.parametrize("empty", ["", "   ", "**", "- #"])
def test_empty_quote_is_never_found(empty):
    assert not quote_in_source(empty, TRAVEL)


def test_rule_is_no_more_lenient_than_the_graders():
    # An en dash is not one of the ignored symbols: "1-4" typed by a model does not match "1–4" in the file.
    assert quote_in_source("grades 1–4", HOURS)
    assert not quote_in_source("grades 1-4", HOURS)


def test_source_lines_strip_bullet_markers_and_blanks():
    assert source_lines("- one\n\n  - two  \nthree") == ["one", "two", "three"]


def test_snap_repairs_a_dash_typo_to_the_real_line():
    section = "- Employees in **grades 1–4** are paid overtime at 1.5 times their hourly rate.\n- Other line."
    snapped = snap_to_source("Employees in grades 1-4 are paid overtime at 1.5 times their hourly rate.", section)
    assert snapped == "Employees in **grades 1–4** are paid overtime at 1.5 times their hourly rate."
    assert quote_in_source(snapped, section)


def test_snap_refuses_a_quote_about_something_else():
    assert snap_to_source("Employees may bring pets to the office on Fridays.", "- Hotels cost NGN 80,000.") is None


def test_snap_prefers_the_shorter_line_on_a_tie():
    section = "- Hotel limit applies.\n- Hotel limit applies to every trip in every region."
    assert snap_to_source("hotel limit applies", section) == "Hotel limit applies."


def test_snap_never_changes_a_number():
    # Found while building: this planted fake shares 6 of 10 words with the real line and used to be "repaired".
    line = "- Domestic hotels: maximum **NGN 80,000 per night**."
    assert snap_to_source("Domestic hotels: maximum NGN 100,000 per night, no approval needed.", line) is None
    assert snap_to_source("Domestic hotels: maximum NGN 100,000 per night.", line) is None


def test_numbers_ignore_thousands_commas():
    assert numbers("NGN 80,000 at 1.5 times, grades 1–4.") == {"80000", "1.5", "1", "4"}
