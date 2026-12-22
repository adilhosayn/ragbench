"""TF IDF with cosine similarity. Plain Python, about 30 lines, no scikit-learn."""
import math
from collections import Counter

from ..text import terms
from .base import ranked


class TfidfRetriever:
    name = "tfidf"

    def __init__(self, chunks):
        self.chunks = chunks
        tfs = [Counter(terms(c.text)) for c in chunks]
        df = Counter()
        for tf in tfs:
            df.update(tf.keys())
        n = len(chunks)
        self.idf = {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}
        self.vectors = [self._weigh(tf) for tf in tfs]

    def _weigh(self, tf):
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 0.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def score(self, query):
        q = self._weigh(Counter(terms(query)))
        return [sum(w * vec.get(t, 0.0) for t, w in q.items()) for vec in self.vectors]

    def search(self, query, k=10):
        return ranked(self.chunks, self.score(query), k)
