"""BM25 written out by hand so I can see every number. k1 1.5, b 0.75."""
import math
from collections import Counter

from ..text import terms
from .base import ranked


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.tfs = [Counter(terms(c.text)) for c in chunks]
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)
        df = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def score(self, query):
        q = terms(query)
        scores = []
        for tf, length in zip(self.tfs, self.lengths):
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                    s += self.idf[t] * f * (self.k1 + 1) / norm
            scores.append(s)
        return scores

    def search(self, query, k=10):
        return ranked(self.chunks, self.score(query), k)
