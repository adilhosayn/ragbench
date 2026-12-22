"""Extractive answerer: return one sentence from the top chunks, or refuse.

It can only return text that exists in a retrieved chunk, with that
chunk's article as the citation, so it can't make facts up. It can still
pick the wrong sentence.
"""
from dataclasses import dataclass

from .text import split_sentences, terms


@dataclass
class Answer:
    text: str
    doc_id: str | None
    chunk_id: str | None
    coverage: float
    refused: bool


REFUSAL = "I don't have that in the help centre."


def coverage(query_terms, sentence):
    if not query_terms:
        return 0.0
    s = set(terms(sentence))
    return len(query_terms & s) / len(query_terms)


def answer(query, hits, top_n=3, threshold=0.5):
    q = set(terms(query))
    best = None
    for h in hits[:top_n]:
        sentences = split_sentences(h.chunk.body)
        for sent in sentences:
            # the title counts towards coverage, because it's part of what the chunk says
            cov = coverage(q, h.chunk.title + " " + sent)
            if best is None or cov > best[0]:
                best = (cov, sent, h)
    if best is None or best[0] < threshold:
        cov = best[0] if best else 0.0
        return Answer(REFUSAL, None, None, cov, True)
    cov, sent, h = best
    return Answer(sent, h.chunk.doc_id, h.chunk.chunk_id, cov, False)
