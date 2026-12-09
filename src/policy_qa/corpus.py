"""Load the policy files and split each one into its numbered `## N. Heading` sections.

One Section = one citable unit: the contract cites `doc_id` + top-level section number, so chunking by
section means every retrieved chunk can be cited directly. The banner, title and metadata line above the first
section have no section number, so they are not chunks; the title and policy code are kept on every Section
so retrieval can still use them.
"""

import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_POLICIES_DIR = Path(__file__).resolve().parents[2] / "policies"

TITLE_RE = re.compile(r"^# (.+)$", re.MULTILINE)
POLICY_CODE_RE = re.compile(r"\bPolicy ([A-Z]+-\d+)\b")
SECTION_RE = re.compile(r"^## (\d+)\.\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Section:
    doc_id: str  # file name without .md, e.g. "04_business_travel_policy"
    section: str  # top-level number as a string, e.g. "4"
    heading: str  # e.g. "Accommodation"
    text: str  # the section body exactly as in the file (markdown kept), without the heading line
    title: str  # the document's "# " title, e.g. "Business Travel Policy"
    policy_code: str  # e.g. "FIN-03"; other policies refer to each other by these codes

    @property
    def key(self) -> str:
        """The citation key used in results.csv and the retrieval labels: doc_id#section."""
        return f"{self.doc_id}#{self.section}"


def parse_policy(doc_id: str, markdown: str) -> list[Section]:
    title_match = TITLE_RE.search(markdown)
    code_match = POLICY_CODE_RE.search(markdown)
    title = title_match.group(1).strip() if title_match else doc_id
    policy_code = code_match.group(1) if code_match else ""

    headings = list(SECTION_RE.finditer(markdown))
    if not headings:
        raise ValueError(f"{doc_id}: no numbered sections (## N. Heading) found")

    sections: list[Section] = []
    seen: set[str] = set()
    for i, match in enumerate(headings):
        number, heading = match.group(1), match.group(2)
        if number in seen:
            raise ValueError(f"{doc_id}: duplicate section {number}")
        seen.add(number)
        # The body runs from the end of this heading line to the start of the next "## N." heading (or EOF).
        end = headings[i + 1].start() if i + 1 < len(headings) else len(markdown)
        body = markdown[match.end() : end].strip()
        sections.append(Section(doc_id, number, heading, body, title, policy_code))
    return sections


def load_sections(policies_dir: Path = DEFAULT_POLICIES_DIR) -> list[Section]:
    """Parse every *.md file in the folder, in file-name order."""
    if not policies_dir.is_dir():
        raise FileNotFoundError(f"Policies folder not found: {policies_dir}")
    sections: list[Section] = []
    for path in sorted(policies_dir.glob("*.md")):
        sections.extend(parse_policy(path.stem, path.read_text(encoding="utf-8")))
    return sections
