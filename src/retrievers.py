"""Pluggable retrievers behind one interface.

    retriever = make_retriever("hybrid", chunks)
    retriever.search("tiktok hashtags", k=4)  # -> [(Chunk, score), ...]

- tfidf : the original from-scratch TF-IDF + cosine (src/retrieval.py)
- bm25  : Okapi BM25, also from scratch, no dependencies
- dense : sentence-transformers embeddings in a FAISS inner-product index
          (optional deps: pip install -r requirements-retrieval.txt)
- hybrid: reciprocal rank fusion of bm25 and dense

The pipeline picks one with CD_RETRIEVER (default tfidf). Which one is
better is decided by evals/retrieval_ab.py on a labelled query set, not
by assumption.
"""

from __future__ import annotations

import math
import os
from collections import Counter
from typing import Protocol

from . import retrieval
from .retrieval import Chunk, tokenize

Hit = tuple[Chunk, float]
DENSE_MODEL = os.environ.get("CD_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 4) -> list[Hit]: ...


class TfidfRetriever:
    name = "tfidf"

    def __init__(self, chunks: list[Chunk]):
        self.index = retrieval.build_index(chunks)

    def search(self, query: str, k: int = 4) -> list[Hit]:
        return retrieval.top_k(self.index, query, k=k)


class BM25Retriever:
    """Okapi BM25. Unlike the TF-IDF baseline it saturates repeated terms
    (k1) and normalises for chunk length (b), and its IDF never goes
    negative for very common terms."""

    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)
        df = Counter(term for d in self.docs for term in d)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 4) -> list[Hit]:
        terms = [t for t in tokenize(query) if t in self.idf]
        scores = []
        for chunk, doc, length in zip(self.chunks, self.docs, self.lengths, strict=True):
            score = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    norm = self.k1 * (1 - self.b + self.b * length / self.avg_len)
                    score += self.idf[t] * tf * (self.k1 + 1) / (tf + norm)
            scores.append((chunk, score))
        scores.sort(key=lambda h: h[1], reverse=True)
        return [h for h in scores[:k] if h[1] > 0]


class DenseRetriever:
    """Sentence embeddings (cosine via normalised inner product) in FAISS."""

    name = "dense"

    def __init__(self, chunks: list[Chunk], model_name: str = DENSE_MODEL):
        import faiss  # optional dependency
        from sentence_transformers import SentenceTransformer

        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        vectors = self.model.encode([c.text for c in chunks], normalize_embeddings=True)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors.astype("float32"))

    def search(self, query: str, k: int = 4) -> list[Hit]:
        q = self.model.encode([query], normalize_embeddings=True).astype("float32")
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0], strict=True)
                if i >= 0]


class HybridRetriever:
    """Reciprocal rank fusion: score = sum over retrievers of 1 / (rrf_k + rank).
    Uses ranks, not raw scores, so BM25 and cosine scales never need tuning
    against each other."""

    name = "hybrid"

    def __init__(self, chunks: list[Chunk], parts: list[Retriever] | None = None,
                 rrf_k: int = 60, depth: int = 20):
        self.parts = parts or [BM25Retriever(chunks), DenseRetriever(chunks)]
        self.rrf_k, self.depth = rrf_k, depth

    def search(self, query: str, k: int = 4) -> list[Hit]:
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for part in self.parts:
            for rank, (chunk, _) in enumerate(part.search(query, k=self.depth), 1):
                fused[chunk.id] = fused.get(chunk.id, 0.0) + 1 / (self.rrf_k + rank)
                by_id[chunk.id] = chunk
        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [(by_id[cid], score) for cid, score in ranked]


RETRIEVERS = {"tfidf": TfidfRetriever, "bm25": BM25Retriever,
              "dense": DenseRetriever, "hybrid": HybridRetriever}


def make_retriever(name: str | None, chunks: list[Chunk]) -> Retriever:
    name = (name or os.environ.get("CD_RETRIEVER") or "tfidf").lower()
    if name not in RETRIEVERS:
        raise ValueError(f"unknown retriever {name!r}; choose from {sorted(RETRIEVERS)}")
    return RETRIEVERS[name](chunks)
