"""Measure retrieval: for each labelled question, are the sections that hold the answer in the top k?

Run: uv run python -m policy_qa.eval_retrieval

recall@k = for each answerable question, the share of its expected sections found in the top k results,
averaged over questions. "all@k" = the share of questions with every expected section in the top k: that is
what a two-document question needs. Refusal questions have no expected sections; for them we print the best
cosine score, to see whether a score alone could tell "not covered" apart (it is not used to refuse).

Needs GEMINI_API_KEY (in .env). Section vectors are cached in data/embeddings.json, so reruns only pay for the
26 + 3 question embeddings.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

from policy_qa.config import get_gemini_api_key, load_env
from policy_qa.corpus import load_sections
from policy_qa.retrieval import (
    DEFAULT_CACHE_PATH,
    EmbeddingCache,
    EmbeddingRetriever,
    GeminiEmbedder,
    ScoredSection,
)

ROOT = Path(__file__).resolve().parents[2]
LABELS = ROOT / "eval" / "retrieval_labels.csv"
TEST_QUESTIONS = ROOT / "test_questions.csv"
KS = (1, 3, 5, 8, 10)


@dataclass(frozen=True)
class Labelled:
    set: str  # "test" (the graders' 15) or "extra" (our own wording)
    id: str
    question: str
    expected: frozenset[str]  # doc_id#section keys; empty means "should be refused"


def load_labels(path: Path = LABELS) -> list[Labelled]:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [
        Labelled(r["set"], r["id"], r["question"], frozenset(k for k in r["expected"].split(";") if k))
        for r in rows
    ]


def check_labels_match_test_file(labels: list[Labelled]) -> None:
    """The 'test' rows must be exactly the 15 questions in test_questions.csv, word for word."""
    with TEST_QUESTIONS.open(encoding="utf-8", newline="") as f:
        official = {r["id"]: r["question"] for r in csv.DictReader(f)}
    ours = {l.id: l.question for l in labels if l.set == "test"}
    if ours != official:
        raise SystemExit("eval/retrieval_labels.csv 'test' rows differ from test_questions.csv")


def rank_all(retriever: EmbeddingRetriever, labels: list[Labelled]) -> dict[str, list[ScoredSection]]:
    """Every question's full ranking, fetched once: one embedding call per question, reused for every k."""
    return {l.question: retriever.search(l.question, len(retriever.sections)) for l in labels}


def evaluate(rankings: dict[str, list[ScoredSection]], labels: list[Labelled], k: int) -> tuple[float, float, list[str]]:
    answerable = [l for l in labels if l.expected]
    recalls, complete, misses = [], 0, []
    for l in answerable:
        found = {hit.section.key for hit in rankings[l.question][:k]}
        hit = l.expected & found
        recalls.append(len(hit) / len(l.expected))
        complete += hit == l.expected
        if hit != l.expected:
            misses.append(f"{l.set}:{l.id} missing {', '.join(sorted(l.expected - found))}")
    return sum(recalls) / len(recalls), complete / len(answerable), misses


def main() -> None:
    load_env()
    labels = load_labels()
    check_labels_match_test_file(labels)
    sections = load_sections()
    embedder = GeminiEmbedder(get_gemini_api_key())
    retriever = EmbeddingRetriever(sections, embedder, EmbeddingCache(DEFAULT_CACHE_PATH))
    rankings = rank_all(retriever, labels)
    print(f"{len(sections)} sections indexed; {len(labels)} labelled questions "
          f"({sum(l.set == 'test' for l in labels)} test, {sum(l.set == 'extra' for l in labels)} extra)\n")

    for name in ("test", "extra", "all"):
        subset = [l for l in labels if name == "all" or l.set == name]
        n = sum(bool(l.expected) for l in subset)
        print(f"== {name}: {n} answerable questions")
        for k in KS:
            recall, complete, misses = evaluate(rankings, subset, k)
            print(f"  k={k}: recall {recall:.2f}  all@k {complete:.2f}  misses {len(misses)}")
            if k in (5, 10):
                for m in misses:
                    print(f"      {m}")
        print()

    print("== best cosine score per question, and the rank of each expected section (refusals expect none)")
    for l in labels:
        ranking = rankings[l.question]
        positions = {hit.section.key: rank for rank, hit in enumerate(ranking, start=1)}
        ranks = " ".join(f"{key}@{positions[key]}" for key in sorted(l.expected))
        tag = "REFUSE" if not l.expected else "      "
        print(f"  {tag} {l.set}:{l.id:<4} {ranking[0].score:.3f} {ranking[0].section.key:<40} {ranks}")


if __name__ == "__main__":
    main()
