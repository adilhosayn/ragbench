import pytest

from ragbench.chunking import chunk_corpus
from ragbench.corpus import load_corpus
from ragbench.retrievers import build_retriever
from ragbench.retrievers.base import Hit
from ragbench.retrievers.hybrid import rrf


class _C:
    def __init__(self, cid):
        self.chunk_id = cid


def _hits(ids):
    return [Hit(_C(i), 1.0, r + 1) for r, i in enumerate(ids)]


@pytest.fixture
def toy_chunks(toy_dir):
    return chunk_corpus(load_corpus(toy_dir), "paragraph")


def test_bm25_exact_term_wins(toy_chunks):
    hits = build_retriever("bm25", toy_chunks).search("COD charges", k=3)
    assert hits[0].chunk.doc_id == "t1"


@pytest.mark.parametrize("name", ["bm25", "tfidf", "hybrid"])
def test_each_retriever_finds_lost_parcel_doc(toy_chunks, name):
    hits = build_retriever(name, toy_chunks).search("report a lost parcel", k=3)
    assert hits[0].chunk.doc_id == "t3"


def test_ranks_start_at_one_and_are_ordered(toy_chunks):
    hits = build_retriever("tfidf", toy_chunks).search("bottle litre", k=5)
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    assert all(a.score >= b.score for a, b in zip(hits, hits[1:]))


def test_no_matching_terms_returns_nothing(toy_chunks):
    assert build_retriever("bm25", toy_chunks).search("zebra giraffe", k=5) == []


def test_rrf_order():
    # doc A ranked 1 and 3, doc B ranked 2 and 9: 1/61 + 1/63 beats 1/62 + 1/69
    list1 = _hits(["A", "B"])
    list2 = _hits(["x", "y", "A", "p", "q", "r", "s", "t", "B"])
    fused = rrf([list1, list2], k=60)
    order = [h.chunk.chunk_id for h in fused]
    assert order.index("A") < order.index("B")
    assert fused[0].chunk.chunk_id == "A"


def test_unknown_retriever_raises(toy_chunks):
    with pytest.raises(ValueError):
        build_retriever("embeddings", toy_chunks)
