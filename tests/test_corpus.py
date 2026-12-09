"""Parser tests: every numbered section of every policy file becomes one citable Section."""

from pathlib import Path

import pytest

from policy_qa.corpus import Section, load_sections, parse_policy

POLICIES = Path(__file__).resolve().parents[1] / "policies"

# Counted by hand from the files (## N. headings per file).
EXPECTED_SECTION_COUNTS = {
    "01_annual_leave_policy": 6,
    "02_sick_leave_policy": 5,
    "03_remote_and_hybrid_work_policy": 4,
    "04_business_travel_policy": 6,
    "05_expense_reimbursement_policy": 5,
    "06_it_equipment_and_security_policy": 5,
    "07_learning_and_development_policy": 4,
    "08_parental_leave_policy": 5,
    "09_code_of_conduct_gifts_policy": 4,
    "10_working_hours_and_overtime_policy": 4,
}

SAMPLE = """> FICTIONAL DOCUMENT — banner.

# Business Travel Policy
**Kestrel Nova Ltd · Policy FIN-03 · Version 4.1 · Owner: Finance**

## 1. Approval
All business travel requires line manager approval before booking.

## 4. Accommodation
- Domestic hotels: maximum **NGN 80,000 per night**.
- International hotels: maximum **USD 180 per night**.
"""


@pytest.fixture(scope="module")
def sections() -> list[Section]:
    return load_sections(POLICIES)


# --- parse_policy on a small sample ---


def test_sample_gives_one_section_per_numbered_heading():
    parsed = parse_policy("04_business_travel_policy", SAMPLE)
    assert [(s.section, s.heading) for s in parsed] == [("1", "Approval"), ("4", "Accommodation")]


def test_section_carries_doc_metadata():
    first = parse_policy("04_business_travel_policy", SAMPLE)[0]
    assert first.doc_id == "04_business_travel_policy"
    assert first.title == "Business Travel Policy"
    assert first.policy_code == "FIN-03"


def test_section_text_is_the_raw_body_without_the_heading():
    accommodation = parse_policy("04_business_travel_policy", SAMPLE)[1]
    assert accommodation.text == (
        "- Domestic hotels: maximum **NGN 80,000 per night**.\n"
        "- International hotels: maximum **USD 180 per night**."
    )
    assert "## 4." not in accommodation.text


def test_banner_title_and_metadata_are_not_in_any_section():
    for s in parse_policy("04_business_travel_policy", SAMPLE):
        assert "FICTIONAL" not in s.text
        assert "Version 4.1" not in s.text


def test_section_number_is_a_string():
    assert parse_policy("x", SAMPLE)[0].section == "1"


def test_citation_key_format():
    assert parse_policy("04_business_travel_policy", SAMPLE)[1].key == "04_business_travel_policy#4"


def test_file_without_sections_fails_loudly():
    with pytest.raises(ValueError, match="no numbered sections"):
        parse_policy("empty", "# Title\n\nJust prose.\n")


def test_duplicate_section_number_fails_loudly():
    with pytest.raises(ValueError, match="duplicate section"):
        parse_policy("dup", "# T\n\n## 1. A\none\n\n## 1. B\ntwo\n")


def test_subheadings_stay_inside_their_section():
    text = "# T\n\n## 2. Gifts\nIntro.\n### 2.1 Detail\nMore.\n\n## 3. Next\nX.\n"
    gifts = parse_policy("t", text)[0]
    assert gifts.section == "2"
    assert "### 2.1 Detail\nMore." in gifts.text


# --- the real corpus ---


def test_all_ten_files_are_loaded(sections):
    assert {s.doc_id for s in sections} == set(EXPECTED_SECTION_COUNTS)


def test_every_section_of_every_file_is_parsed(sections):
    counts: dict[str, int] = {}
    for s in sections:
        counts[s.doc_id] = counts.get(s.doc_id, 0) + 1
    assert counts == EXPECTED_SECTION_COUNTS
    assert len(sections) == 48


def test_sections_are_numbered_1_to_n_in_order(sections):
    for doc_id, n in EXPECTED_SECTION_COUNTS.items():
        numbers = [s.section for s in sections if s.doc_id == doc_id]
        assert numbers == [str(i) for i in range(1, n + 1)], doc_id


def test_every_section_has_heading_text_title_and_code(sections):
    for s in sections:
        assert s.heading and s.text and s.title, s.key
        assert s.policy_code and "-" in s.policy_code, s.key


def test_known_section_content(sections):
    by_key = {s.key: s for s in sections}
    assert "Domestic hotels: maximum **NGN 80,000 per night**." in by_key["04_business_travel_policy#4"].text
    assert by_key["08_parental_leave_policy#2"].heading == "Paternity leave"
    assert by_key["05_expense_reimbursement_policy#3"].policy_code == "FIN-01"


def test_every_section_text_appears_verbatim_in_its_file(sections):
    # Layer 2 checks quotes against the source, so a section must be an exact slice of its file.
    for s in sections:
        source = (POLICIES / f"{s.doc_id}.md").read_text(encoding="utf-8")
        assert s.text in source, s.key


def test_missing_policies_folder_fails_loudly(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_sections(tmp_path / "nope")
