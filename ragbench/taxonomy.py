"""Failure tags, by rule. One question can get several tags.

Order of checks matters less than being able to say why each tag fired,
so every rule is a few lines and has its own test.
"""
from .metrics import _norm_tokens, first_gold_rank, token_f1

TAGS = [
    "retrieval_miss",
    "ranked_low",
    "distractor_won",
    "split_answer",
    "false_refusal",
    "answered_unanswerable",
    "wrong_citation",
    "weak_answer",
]


def _ref_coverage(reference, text):
    ref = set(_norm_tokens(reference))
    if not ref:
        return 0.0
    words = set(_norm_tokens(text))
    return len(ref & words) / len(ref)


def tag_result(question, ranked_doc_ids, ans, gold_chunks, near_dups, k=5, f1_floor=0.5):
    """question: dict, ranked_doc_ids: article ids in hit order, ans: Answer,
    gold_chunks: chunks belonging to gold articles, near_dups: dict doc -> twin doc."""
    gold = question["gold_ids"]
    tags = []
    if not gold:
        if not ans.refused:
            tags.append("answered_unanswerable")
        return tags

    rank = first_gold_rank(ranked_doc_ids[:k], gold)
    if rank is None:
        tags.append("retrieval_miss")
    elif rank > 3:
        tags.append("ranked_low")

    if ranked_doc_ids and ranked_doc_ids[0] not in gold:
        if any(near_dups.get(g) == ranked_doc_ids[0] for g in gold):
            tags.append("distractor_won")

    ref = question["reference"]
    if gold_chunks and len(gold) == 1:
        best_single = max(_ref_coverage(ref, c.body) for c in gold_chunks)
        whole = _ref_coverage(ref, " ".join(c.body for c in gold_chunks))
        if best_single < 0.8 <= whole:
            tags.append("split_answer")

    if ans.refused:
        tags.append("false_refusal")
    else:
        if ans.doc_id not in gold:
            tags.append("wrong_citation")
        elif token_f1(ans.text, ref) < f1_floor and _ref_coverage(ref, ans.text) < 0.8:
            tags.append("weak_answer")
    return tags


def near_duplicate_map(pairs):
    out = {}
    for a, b in pairs:
        out[a], out[b] = b, a
    return out
