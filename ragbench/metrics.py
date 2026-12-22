"""Retrieval and answer metrics.

Retrieval is scored at article level: a chunk counts if it comes from a
gold article. Answers are scored with token F1 against a short reference,
which is crude (it can't tell "3 days" from "three days") but free and
repeatable. The weakness has its own xfail test.
"""
import re
from collections import Counter

_ARTICLES = {"a", "an", "the"}


def doc_ranking(hits):
    """Unique article ids in the order they first appear in the hit list."""
    seen, out = set(), []
    for h in hits:
        if h.chunk.doc_id not in seen:
            seen.add(h.chunk.doc_id)
            out.append(h.chunk.doc_id)
    return out


def recall_at_k(ranked_doc_ids, gold_ids, k):
    if not gold_ids:
        return None
    top = set(ranked_doc_ids[:k])
    return len(top & set(gold_ids)) / len(gold_ids)


def mrr(ranked_doc_ids, gold_ids, k=10):
    if not gold_ids:
        return None
    for i, d in enumerate(ranked_doc_ids[:k]):
        if d in gold_ids:
            return 1.0 / (i + 1)
    return 0.0


def first_gold_rank(ranked_doc_ids, gold_ids):
    for i, d in enumerate(ranked_doc_ids):
        if d in gold_ids:
            return i + 1
    return None


def _norm_tokens(text):
    toks = re.findall(r"[a-z0-9]+", text.lower().replace(",", ""))
    return [t for t in toks if t not in _ARTICLES]


def token_f1(prediction, reference):
    pred, ref = _norm_tokens(prediction), _norm_tokens(reference)
    if not pred or not ref:
        return float(pred == ref)
    common = Counter(pred) & Counter(ref)
    same = sum(common.values())
    if same == 0:
        return 0.0
    p, r = same / len(pred), same / len(ref)
    return 2 * p * r / (p + r)


def mean(values):
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None
