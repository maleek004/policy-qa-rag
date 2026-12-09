"""Check citation quotes against the source, using the graders' rule, and repair near-misses from the source.

The contract: a quote must appear word for word in the cited document, where "Markdown symbols (`**`, `#`, `-`)
and extra spaces are ignored in the check". `normalize_for_match` applies exactly that rule and nothing more
lenient, so a quote that passes here passes the graders' check too.

Models copy text well but not perfectly: they turn an en dash into a hyphen ("grades 1–4" -> "grades 1-4"), drop
a word, or merge two bullets. `snap_to_source` handles that by replacing the model's quote with the source line it
overlaps most, so the quote we return is always real text from the file, never the model's version of it.
"""

import re

MARKDOWN_RE = re.compile(r"\*\*|#|-")
SPACES_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"\w+")
NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
# A source line must share at least this share of the quote's words to replace it. Below that, the model was
# quoting something else, and a "repair" would put words in its mouth. Raised from 0.6 on 2026-12-09: a planted
# fake ("maximum NGN 100,000 per night, no approval needed") shared 6 of 10 words with the real 80,000 line.
SNAP_MIN_OVERLAP = 0.8


def normalize_for_match(text: str) -> str:
    """The graders' rule: drop `**`, `#` and `-`, and collapse runs of whitespace to one space."""
    return SPACES_RE.sub(" ", MARKDOWN_RE.sub("", text)).strip()


def quote_in_source(quote: str, source: str) -> bool:
    """True if the quote appears word for word in the source under the graders' rule. Empty quotes never do."""
    needle = normalize_for_match(quote)
    return bool(needle) and needle in normalize_for_match(source)


def source_lines(text: str) -> list[str]:
    """The section's non-empty lines, without a leading bullet "- ": each is a quotable piece of the file."""
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("- "):
            line = line[2:]
        if line:
            lines.append(line)
    return lines


def words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def numbers(text: str) -> set[str]:
    """Every number in the text, thousands commas removed: "NGN 80,000 for 1.5 days" -> {"80000", "1.5"}."""
    return {n.replace(",", "").rstrip(".") for n in NUMBER_RE.findall(text)}


def snap_to_source(quote: str, section_text: str) -> str | None:
    """The source line that best matches a quote that failed the check, or None if none is close enough.

    A repair may fix wording, never facts: every number in the quote must be in the line (that is where policy
    facts live), and at least 80% of the quote's words. Ties go to the shorter line (tighter citation).
    """
    quote_words = words(quote)
    if not quote_words:
        return None
    quote_numbers = numbers(quote)
    best, best_score = None, 0.0
    for line in source_lines(section_text):
        if not quote_numbers <= numbers(line):
            continue
        line_words = set(words(line))
        score = sum(w in line_words for w in quote_words) / len(quote_words)
        if score > best_score or (score == best_score and best is not None and len(line) < len(best)):
            best, best_score = line, score
    return best if best_score >= SNAP_MIN_OVERLAP else None
