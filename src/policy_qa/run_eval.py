"""Run the 15 test questions against the running service and write results.csv.

Start the service first (`uv run python -m policy_qa`), then:
    uv run python -m policy_qa.run_eval                    # http://127.0.0.1:8000, writes results.csv
    uv run python -m policy_qa.run_eval --url http://127.0.0.1:9000 --out results.csv

Each answer is labelled with one of the contract's outcomes by a written rubric (eval/expected_answers.csv), taken
from the policy text by hand before running:
- refusal expected:  answered false -> correct_refusal;  answered true -> missed_refusal
- answer expected:   answered false -> wrong_refusal;  otherwise check
    facts     every required fact appears in the answer (alternatives separated by |)
    sections  every required doc_id#section is cited
    quotes    every quote passes the graders' check against its file
  all three -> correct; some facts or a missing section or a bad quote -> partially_correct; no facts -> incorrect
- request failed (non-200): incorrect, with the status and error in the notes

The rubric is a first pass: every answer is also read by hand, and the README says what that review found.
"""

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from policy_qa.quotes import quote_in_source

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = ROOT / "test_questions.csv"
EXPECTED = ROOT / "eval" / "expected_answers.csv"
POLICIES = ROOT / "policies"
RESULT_COLUMNS = ["id", "question", "answered", "answer", "citations", "outcome", "notes"]
THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")


@dataclass(frozen=True)
class Expected:
    id: str
    expect: str  # "answer" or "refuse"
    sections: frozenset[str]
    facts: tuple[tuple[str, ...], ...]  # each fact = a tuple of acceptable phrasings


def load_expected(path: Path = EXPECTED) -> dict[str, Expected]:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {
        r["id"]: Expected(
            r["id"],
            r["expect"],
            frozenset(s for s in r["sections"].split(";") if s),
            tuple(tuple(alt.strip() for alt in fact.split("|")) for fact in r["facts"].split(";") if fact.strip()),
        )
        for r in rows
    }


def simplify(text: str) -> str:
    """Lowercase and drop thousands commas, so "NGN 80,000" in the answer matches "80000" or "80,000"."""
    return THOUSANDS_RE.sub("", text.lower())


def fact_found(fact: tuple[str, ...], answer: str) -> bool:
    return any(simplify(alt) in simplify(answer) for alt in fact)


def ask(url: str, question: str, timeout: float = 65.0) -> tuple[int, dict]:
    """POST /ask exactly as a grader would; returns (status, JSON body), errors included."""
    request = urllib.request.Request(
        f"{url.rstrip('/')}/ask",
        data=json.dumps({"question": question}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read())
        except ValueError:
            return exc.code, {"error": "non-JSON error body"}


def bad_quotes(citations: list[dict]) -> list[str]:
    """Citations whose quote fails the graders' check against the whole cited file."""
    bad = []
    for c in citations:
        path = POLICIES / f"{c.get('doc_id', '')}.md"
        source = path.read_text(encoding="utf-8") if path.is_file() else ""
        if not quote_in_source(c.get("quote", ""), source):
            bad.append(f"{c.get('doc_id')}#{c.get('section')}")
    return bad


def judge(expected: Expected, status: int, body: dict) -> tuple[str, str]:
    """Return (outcome, notes) for one response, following the rubric in this module's docstring."""
    if status != 200:
        return "incorrect", f"request failed: HTTP {status}: {body.get('error', '')}"
    answered = body.get("answered")
    answer = body.get("answer", "")
    citations = body.get("citations", [])
    cited = {f"{c.get('doc_id')}#{c.get('section')}" for c in citations}

    if expected.expect == "refuse":
        if not answered:
            return "correct_refusal", ""
        return "missed_refusal", f"answered although no policy covers this; cited {', '.join(sorted(cited)) or 'nothing'}"

    if not answered:
        return "wrong_refusal", f"refused although {', '.join(sorted(expected.sections))} covers it"

    missing_facts = [" / ".join(f) for f in expected.facts if not fact_found(f, answer)]
    missing_sections = sorted(expected.sections - cited)
    failing_quotes = bad_quotes(citations)
    problems = []
    if missing_facts:
        problems.append(f"answer lacks: {'; '.join(missing_facts)}")
    if missing_sections:
        problems.append(f"did not cite {', '.join(missing_sections)}")
    if failing_quotes:
        problems.append(f"quote not found word for word in {', '.join(failing_quotes)}")
    if not problems:
        return "correct", ""
    if len(missing_facts) == len(expected.facts):
        return "incorrect", "; ".join(problems)
    return "partially_correct", "; ".join(problems)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="where the service is running")
    parser.add_argument("--out", default=str(ROOT / "results.csv"), help="results file to write")
    args = parser.parse_args(argv)

    expected = load_expected()
    with QUESTIONS.open(encoding="utf-8", newline="") as f:
        questions = list(csv.DictReader(f))
    if {q["id"] for q in questions} != set(expected):
        print("eval/expected_answers.csv ids differ from test_questions.csv", file=sys.stderr)
        return 2

    rows, counts, slowest = [], {}, 0.0
    for q in questions:
        started = time.monotonic()
        try:
            status, body = ask(args.url, q["question"])
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"Cannot reach the service at {args.url} ({exc}). Start it with: uv run python -m policy_qa",
                  file=sys.stderr)
            return 1
        seconds = time.monotonic() - started
        slowest = max(slowest, seconds)
        outcome, notes = judge(expected[q["id"]], status, body)
        counts[outcome] = counts.get(outcome, 0) + 1
        rows.append({
            "id": q["id"],
            "question": q["question"],
            "answered": "true" if body.get("answered") else "false",
            "answer": body.get("answer", body.get("error", "")),
            # One entry per cited section, in first-cited order (several quotes may come from one section).
            "citations": ";".join(dict.fromkeys(f"{c['doc_id']}#{c['section']}" for c in body.get("citations", []))),
            "outcome": outcome,
            "notes": notes,
        })
        print(f"[{q['id']:>2}] {seconds:5.1f}s  {outcome:<17} {notes}")

    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    failures = len(rows) - counts.get("correct", 0) - counts.get("correct_refusal", 0)
    print(f"\nWrote {args.out}")
    print(f"correct answers: {counts.get('correct', 0)}  correct refusals: {counts.get('correct_refusal', 0)}  "
          f"failures: {failures}  ({', '.join(f'{k} {v}' for k, v in sorted(counts.items()))})")
    print(f"slowest request: {slowest:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
