"""Reciprocal rank fusion of BM25 and TF IDF.

BM25 and cosine scores are on different scales, so I fuse ranks instead
of scores: each list gives 1 / (k + rank), k = 60. Nothing to tune.
"""
from .base import Hit
from .bm25 import BM25Retriever
from .tfidf import TfidfRetriever


def rrf(ranked_lists, k=60):
    fused = {}
    for hits in ranked_lists:
        for h in hits:
            key = h.chunk.chunk_id
            score, chunk = fused.get(key, (0.0, h.chunk))
            fused[key] = (score + 1.0 / (k + h.rank), chunk)
    items = sorted(fused.items(), key=lambda kv: (-kv[1][0], kv[0]))
    return [Hit(chunk, score, r + 1) for r, (_, (score, chunk)) in enumerate(items)]


class HybridRetriever:
    name = "hybrid"

    def __init__(self, chunks, depth=50, k=60):
        self.bm25 = BM25Retriever(chunks)
        self.tfidf = TfidfRetriever(chunks)
        self.depth, self.k = depth, k

    def search(self, query, k=10):
        lists = [self.bm25.search(query, self.depth), self.tfidf.search(query, self.depth)]
        return rrf(lists, self.k)[:k]
