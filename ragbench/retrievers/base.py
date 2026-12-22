from dataclasses import dataclass


@dataclass
class Hit:
    chunk: object
    score: float
    rank: int  # 1 based


def ranked(chunks, scores, k):
    order = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))
    return [Hit(chunks[i], scores[i], r + 1) for r, i in enumerate(order[:k]) if scores[i] > 0]
