from pathlib import Path

import pytest

from src.retrieval import Chunk, load_chunks
from src.retrievers import BM25Retriever, HybridRetriever, TfidfRetriever, make_retriever

CHUNKS = load_chunks(Path(__file__).resolve().parent.parent / "knowledge")


@pytest.mark.parametrize("cls", [TfidfRetriever, BM25Retriever])
def test_sparse_retrievers_find_the_obvious_chunk(cls):
    hits = cls(CHUNKS).search("linkedin external links first comment", k=3)
    assert hits[0][0].id == "platform_linkedin.md:2"
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)


def test_bm25_returns_nothing_for_unknown_words():
    assert BM25Retriever(CHUNKS).search("quantum chromodynamics zebra") == []


class _Fixed:
    """Stub retriever returning a fixed ranking."""

    def __init__(self, ids):
        self.name = "fixed"
        self.ids = ids

    def search(self, query, k=4):
        return [(Chunk(i, i, "x"), 1.0) for i in self.ids[:k]]


def test_rrf_rewards_agreement_between_retrievers():
    hybrid = HybridRetriever(CHUNKS, parts=[_Fixed(["a", "b", "c"]), _Fixed(["b", "c", "a"])])
    assert [c.id for c, _ in hybrid.search("q", k=3)][0] == "b"


def test_unknown_retriever_name():
    with pytest.raises(ValueError):
        make_retriever("nope", CHUNKS)
