from ragbench.answer import Answer
from ragbench.chunking import Chunk
from ragbench.taxonomy import near_duplicate_map, tag_result


def _q(gold, ref="2 working days", typ="factual"):
    return {"id": "q", "question": "?", "gold_ids": gold, "reference": ref, "type": typ}


def _ans(text="usually arrive in 2 working days", doc="a03", refused=False):
    return Answer(text, None if refused else doc, None, 1.0, refused)


def _chunk(doc, body):
    return Chunk(f"{doc}#0", doc, "t", body, 0, len(body))


DUPS = near_duplicate_map([["a03", "a04"]])


def test_taxonomy_retrieval_miss():
    tags = tag_result(_q(["a03"]), ["x1", "x2", "x3", "x4", "x5", "a03"], _ans(), [], DUPS)
    assert "retrieval_miss" in tags


def test_taxonomy_ranked_low():
    tags = tag_result(_q(["a03"]), ["x1", "x2", "x3", "a03"], _ans(), [], DUPS)
    assert "ranked_low" in tags and "retrieval_miss" not in tags


def test_taxonomy_distractor_won():
    tags = tag_result(_q(["a03"]), ["a04", "a03"], _ans(doc="a04"), [], DUPS)
    assert "distractor_won" in tags and "wrong_citation" in tags


def test_taxonomy_answered_unanswerable():
    tags = tag_result(_q([], ref="", typ="unanswerable"), ["a01"], _ans(doc="a01"), [], DUPS)
    assert tags == ["answered_unanswerable"]


def test_taxonomy_correct_refusal_has_no_tags():
    tags = tag_result(_q([], ref="", typ="unanswerable"), ["a01"], _ans(refused=True), [], DUPS)
    assert tags == []


def test_taxonomy_false_refusal():
    tags = tag_result(_q(["a03"]), ["a03"], _ans(refused=True), [], DUPS)
    assert tags == ["false_refusal"]


def test_taxonomy_split_answer():
    chunks = [_chunk("a03", "usually arrive in 2"), _chunk("a03", "working days and more")]
    tags = tag_result(_q(["a03"]), ["a03"], _ans(), chunks, DUPS)
    assert "split_answer" in tags


def test_taxonomy_weak_answer():
    tags = tag_result(_q(["a03"]), ["a03"], _ans(text="Sundays and public holidays are not counted."), [], DUPS)
    assert "weak_answer" in tags


def test_clean_result_has_no_tags():
    chunks = [_chunk("a03", "Parcels usually arrive in 2 working days.")]
    assert tag_result(_q(["a03"]), ["a03", "a04"], _ans(), chunks, DUPS) == []
