"""Semantic retrieval with Gemini embeddings.

An embedding turns a text into a list of numbers (a vector) such that texts with similar meaning get vectors
pointing in similar directions. We embed every policy section once, embed each question when it arrives, and
rank sections by cosine similarity: the cosine of the angle between the two vectors (1.0 = same direction).

Because the vectors are normalised to length 1, cosine similarity is just the dot product.

Flow:
    startup   sections -> searchable_text -> EmbeddingCache (hit) or Embedder.embed_documents (miss) -> vectors
    request   question -> Embedder.embed_query -> dot product with every section vector -> top k
"""

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from policy_qa.answerer import ProviderError
from policy_qa.corpus import Section

# gemini-embedding-001 is Google's text embedding model. It accepts task_type, which tells the model whether a
# text is a document to be found or a query doing the finding; the newer multimodal gemini-embedding-2 does
# not (checked against ai.google.dev embeddings docs, 2026-12-09).
EMBEDDING_MODEL = "gemini-embedding-001"
# 768 of the model's 3072 dimensions: one of Google's recommended sizes, 4x smaller cache, enough for 48
# sections. Below 3072 the model does not normalise for us, so normalise() does.
EMBEDDING_DIMENSIONS = 768
# Texts sent per API call. The Gemini batch embed endpoint accepts up to 100.
BATCH_SIZE = 100
DEFAULT_CACHE_PATH = Path(__file__).resolve().parents[2] / "data" / "embeddings.json"


class Embedder(Protocol):
    """Anything that turns texts into vectors. Gemini in production, a fake in the tests."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class GeminiEmbedder:
    """Calls the Gemini embeddings API. Any failure becomes ProviderError, which the API maps to a 500."""

    def __init__(self, api_key: str, model: str = EMBEDDING_MODEL, dimensions: int = EMBEDDING_DIMENSIONS,
                 client=None):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set")
        # Imported here so tests that pass a fake client never need the real SDK's network setup.
        if client is None:
            from google import genai

            client = genai.Client(api_key=api_key)
        self.client = client
        self.model = model
        self.dimensions = dimensions

    def _embed(self, texts: Sequence[str], task_type: str) -> list[list[float]]:
        from google.genai import types

        config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dimensions)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = list(texts[start:start + BATCH_SIZE])
            try:
                result = self.client.models.embed_content(model=self.model, contents=batch, config=config)
            except Exception as exc:  # network, bad key, quota: all the same to the caller
                raise ProviderError(f"Gemini embedding call failed: {type(exc).__name__}") from exc
            embeddings = result.embeddings or []
            if len(embeddings) != len(batch):
                raise ProviderError(f"Gemini returned {len(embeddings)} embeddings for {len(batch)} texts")
            vectors.extend(list(e.values) for e in embeddings)
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


def normalize(vector: Sequence[float]) -> list[float]:
    """Scale a vector to length 1, so the dot product of two of them is their cosine similarity."""
    length = math.sqrt(sum(x * x for x in vector))
    if length == 0:
        raise ValueError("cannot normalise a zero vector")
    return [x / length for x in vector]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"vector sizes differ: {len(a)} vs {len(b)}")
    return sum(x * y for x, y in zip(a, b))


def searchable_text(section: Section) -> str:
    """What gets embedded for a section: the title and heading give context the body may lack."""
    return f"{section.title} ({section.policy_code})\n{section.heading}\n\n{section.text}"


class EmbeddingCache:
    """Section vectors saved to disk, so a restart doesn't re-embed (and re-pay for) unchanged sections.

    The key is a hash of model + dimensions + text: edit a policy, or change the model, and only the affected
    entries miss. The file lives in data/, which is git-ignored.
    """

    def __init__(self, path: Path | None):
        self.path = path
        self.entries: dict[str, list[float]] = {}
        if path is not None and path.exists():
            self.entries = json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def key(model: str, dimensions: int, text: str) -> str:
        return hashlib.sha256(f"{model}\n{dimensions}\n{text}".encode("utf-8")).hexdigest()

    def get(self, key: str) -> list[float] | None:
        return self.entries.get(key)

    def put(self, key: str, vector: list[float]) -> None:
        self.entries[key] = vector

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.entries), encoding="utf-8")


@dataclass(frozen=True)
class ScoredSection:
    section: Section
    score: float  # cosine similarity, -1..1; higher means closer in meaning


class EmbeddingRetriever:
    def __init__(self, sections: list[Section], embedder: Embedder, cache: EmbeddingCache | None = None,
                 model: str = EMBEDDING_MODEL, dimensions: int = EMBEDDING_DIMENSIONS):
        if not sections:
            raise ValueError("EmbeddingRetriever needs at least one section")
        self.sections = sections
        self.embedder = embedder
        cache = cache if cache is not None else EmbeddingCache(None)
        texts = [searchable_text(s) for s in sections]
        keys = [EmbeddingCache.key(model, dimensions, t) for t in texts]

        # Embed only what the cache doesn't already hold, in one batch.
        missing = [i for i, k in enumerate(keys) if cache.get(k) is None]
        if missing:
            fresh = embedder.embed_documents([texts[i] for i in missing])
            for i, vector in zip(missing, fresh):
                cache.put(keys[i], normalize(vector))
            cache.save()
        self.vectors = [cache.get(k) for k in keys]

    def search(self, query: str, k: int) -> list[ScoredSection]:
        """The k sections closest in meaning to the query, best first.

        Every section gets a score, so there is always a "best" result even for an off-topic question:
        deciding that nothing relevant was found is the answerer's job, not the retriever's.
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        if not query.strip():
            raise ValueError("query must not be blank")
        q = normalize(self.embedder.embed_query(query))
        scored = [(dot(q, v), i) for i, v in enumerate(self.vectors)]
        # Highest score first; equal scores keep corpus order (file name, then section number).
        ranked = sorted(scored, key=lambda pair: (-pair[0], pair[1]))
        return [ScoredSection(self.sections[i], score) for score, i in ranked[:k]]
