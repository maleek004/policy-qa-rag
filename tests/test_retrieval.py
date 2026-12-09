"""Embedding retriever tests.

Most tests use FakeEmbedder: a word-counting stand-in that needs no network, so the ranking logic, cache and
error handling are tested exactly and for free. The live tests at the bottom call Gemini and run only when
RUN_LIVE_TESTS=1 and GEMINI_API_KEY are set.
"""

import math
import os
from types import SimpleNamespace

import pytest

from policy_qa.answerer import ProviderError
from policy_qa.corpus import Section, load_sections
from policy_qa.retrieval import (
    EmbeddingCache,
    EmbeddingRetriever,
    GeminiEmbedder,
    dot,
    normalize,
    searchable_text,
)

VOCAB = ["hotel", "limit", "laptop", "lost", "gift", "leave", "paternity", "pension"]


class FakeEmbedder:
    """One dimension per VOCAB word, holding how often it appears. Records every call it receives."""

    def __init__(self):
        self.document_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    @staticmethod
    def vector(text: str) -> list[float]:
        words = text.lower().split()
        counts = [float(words.count(w)) for w in VOCAB]
        return counts if any(counts) else [1.0] * len(VOCAB)  # never a zero vector

    def embed_documents(self, texts):
        self.document_calls.append(list(texts))
        return [self.vector(t) for t in texts]

    def embed_query(self, text):
        self.query_calls.append(text)
        return self.vector(text)


def make(doc_id: str, section: str, text: str, heading: str = "H") -> Section:
    return Section(doc_id, section, heading, text, title="T", policy_code="X-1")


TOY = [
    make("a", "1", "hotel hotel hotel limit"),
    make("a", "2", "hotel limit"),
    make("b", "1", "laptop lost"),
    make("b", "2", "gift"),
]


@pytest.fixture
def toy() -> EmbeddingRetriever:
    return EmbeddingRetriever(TOY, FakeEmbedder())


# --- vector maths ---


def test_normalize_gives_length_one():
    v = normalize([3.0, 4.0])
    assert v == [0.6, 0.8]
    assert math.isclose(math.sqrt(dot(v, v)), 1.0)


def test_normalize_rejects_zero_vector():
    with pytest.raises(ValueError):
        normalize([0.0, 0.0])


def test_dot_of_normalised_vectors_is_cosine():
    assert math.isclose(dot(normalize([1, 0]), normalize([5, 0])), 1.0)  # same direction, any length
    assert math.isclose(dot(normalize([1, 0]), normalize([0, 2])), 0.0)  # unrelated
    assert math.isclose(dot(normalize([1, 0]), normalize([-1, 0])), -1.0)  # opposite


def test_dot_rejects_different_sizes():
    with pytest.raises(ValueError):
        dot([1.0, 2.0], [1.0])


def test_searchable_text_includes_title_code_and_heading():
    s = Section("d", "2", "Paternity leave", "Ten days.", title="Parental Leave Policy", policy_code="HR-04")
    text = searchable_text(s)
    assert "Parental Leave Policy" in text and "HR-04" in text and "Paternity leave" in text and "Ten days." in text


# --- ranking ---


def test_closest_section_ranks_first(toy):
    assert toy.search("laptop lost", k=1)[0].section.key == "b#1"


def test_scores_descend_and_k_limits_results(toy):
    hits = toy.search("hotel limit", k=3)
    assert len(hits) == 3
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_every_section_gets_a_score_even_off_topic(toy):
    # Unlike keyword search there is no "no match": refusing is the answerer's decision.
    assert len(toy.search("pension", k=10)) == len(TOY)


def test_scores_are_cosines_between_minus_one_and_one(toy):
    assert all(-1.0 <= h.score <= 1.0 + 1e-9 for h in toy.search("hotel", k=4))


def test_ties_are_broken_by_corpus_order():
    retriever = EmbeddingRetriever([make("a", "1", "gift"), make("a", "2", "gift")], FakeEmbedder())
    assert [h.section.key for h in retriever.search("gift", k=2)] == ["a#1", "a#2"]


@pytest.mark.parametrize("k", [0, -1])
def test_k_must_be_positive(toy, k):
    with pytest.raises(ValueError):
        toy.search("hotel", k=k)


def test_blank_query_is_rejected(toy):
    with pytest.raises(ValueError):
        toy.search("   ", k=1)


def test_empty_corpus_is_rejected():
    with pytest.raises(ValueError):
        EmbeddingRetriever([], FakeEmbedder())


def test_sections_are_embedded_in_one_batch_and_each_query_once():
    fake = FakeEmbedder()
    retriever = EmbeddingRetriever(TOY, fake)
    retriever.search("hotel", k=2)
    assert len(fake.document_calls) == 1 and len(fake.document_calls[0]) == len(TOY)
    assert fake.query_calls == ["hotel"]


# --- cache ---


def test_cache_avoids_re_embedding_on_restart(tmp_path):
    path = tmp_path / "embeddings.json"
    EmbeddingRetriever(TOY, FakeEmbedder(), EmbeddingCache(path))
    assert path.exists()

    second = FakeEmbedder()
    retriever = EmbeddingRetriever(TOY, second, EmbeddingCache(path))
    assert second.document_calls == []  # everything came from the file
    assert retriever.search("laptop", k=1)[0].section.key == "b#1"


def test_cache_re_embeds_only_changed_sections(tmp_path):
    path = tmp_path / "embeddings.json"
    EmbeddingRetriever(TOY, FakeEmbedder(), EmbeddingCache(path))

    edited = [*TOY[:3], make("b", "2", "gift gift leave")]
    fake = FakeEmbedder()
    EmbeddingRetriever(edited, fake, EmbeddingCache(path))
    assert len(fake.document_calls) == 1 and len(fake.document_calls[0]) == 1


def test_cache_key_changes_with_model_and_dimensions():
    keys = {EmbeddingCache.key("m1", 768, "t"), EmbeddingCache.key("m2", 768, "t"), EmbeddingCache.key("m1", 3072, "t")}
    assert len(keys) == 3


# --- GeminiEmbedder, with a fake client standing in for the SDK ---


class FakeModels:
    def __init__(self, fail: bool = False, drop: int = 0):
        self.calls = []
        self.fail = fail
        self.drop = drop

    def embed_content(self, *, model, contents, config):
        self.calls.append((model, list(contents), config))
        if self.fail:
            raise RuntimeError("quota exceeded")
        returned = contents[: len(contents) - self.drop]
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, float(i)]) for i, _ in enumerate(returned)])


def gemini(models: FakeModels) -> GeminiEmbedder:
    return GeminiEmbedder("test-key", client=SimpleNamespace(models=models))


def test_documents_and_queries_use_their_task_types():
    models = FakeModels()
    embedder = gemini(models)
    embedder.embed_documents(["a", "b"])
    embedder.embed_query("q")
    assert models.calls[0][2].task_type == "RETRIEVAL_DOCUMENT"
    assert models.calls[1][2].task_type == "RETRIEVAL_QUERY"
    assert models.calls[0][2].output_dimensionality == 768


def test_large_inputs_are_split_into_batches_of_100():
    models = FakeModels()
    vectors = gemini(models).embed_documents([f"t{i}" for i in range(250)])
    assert [len(c[1]) for c in models.calls] == [100, 100, 50]
    assert len(vectors) == 250


def test_api_failure_becomes_provider_error():
    with pytest.raises(ProviderError):
        gemini(FakeModels(fail=True)).embed_query("q")


def test_missing_embeddings_become_provider_error():
    with pytest.raises(ProviderError):
        gemini(FakeModels(drop=1)).embed_documents(["a", "b"])


def test_empty_api_key_is_rejected():
    with pytest.raises(ValueError):
        GeminiEmbedder("", client=SimpleNamespace(models=FakeModels()))


# --- configuration ---


def test_top_k_defaults_to_10(monkeypatch):
    from policy_qa.config import get_top_k

    monkeypatch.delenv("TOP_K", raising=False)
    assert get_top_k() == 10


@pytest.mark.parametrize("bad", ["0", "-3", "ten"])
def test_bad_top_k_fails_loudly(monkeypatch, bad):
    from policy_qa.config import get_top_k

    monkeypatch.setenv("TOP_K", bad)
    with pytest.raises(ValueError):
        get_top_k()


def test_missing_api_key_fails_loudly(monkeypatch):
    from policy_qa.config import get_gemini_api_key

    monkeypatch.setenv("GEMINI_API_KEY", "  ")
    with pytest.raises(RuntimeError):
        get_gemini_api_key()


# --- live: the real corpus and the real Gemini model ---

live = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_TESTS") != "1", reason="calls Gemini; set RUN_LIVE_TESTS=1 and GEMINI_API_KEY"
)


@pytest.fixture(scope="module")
def real() -> EmbeddingRetriever:
    from policy_qa.config import get_gemini_api_key, load_env
    from policy_qa.retrieval import DEFAULT_CACHE_PATH

    load_env()
    return EmbeddingRetriever(load_sections(), GeminiEmbedder(get_gemini_api_key()), EmbeddingCache(DEFAULT_CACHE_PATH))


@live
@pytest.mark.parametrize(
    "question, expected",
    [
        ("When do I need a medical certificate?", "02_sick_leave_policy#3"),
        ("How much paternity leave do I get?", "08_parental_leave_policy#2"),
        ("What is the domestic hotel limit per night?", "04_business_travel_policy#4"),
        ("Can I connect a personal USB drive?", "06_it_equipment_and_security_policy#4"),
    ],
)
def test_obvious_questions_rank_their_section_in_top_3(real, question, expected):
    assert expected in [h.section.key for h in real.search(question, k=3)]
