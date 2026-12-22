from ragbench.answer import REFUSAL, answer
from ragbench.chunking import chunk_corpus
from ragbench.corpus import load_corpus
from ragbench.retrievers import build_retriever


def _setup(toy_dir):
    chunks = chunk_corpus(load_corpus(toy_dir), "paragraph")
    return build_retriever("bm25", chunks)


def test_answer_picks_sentence_from_top_chunk(toy_dir):
    r = _setup(toy_dir)
    q = "What is the largest bottle you accept?"
    a = answer(q, r.search(q, k=5))
    assert not a.refused
    assert a.doc_id == "t4"
    assert "1 litre" in a.text


def test_answerer_refuses_below_threshold(toy_dir):
    r = _setup(toy_dir)
    q = "Do you sell gift cards for birthdays?"
    a = answer(q, r.search(q, k=5), threshold=0.5)
    assert a.refused and a.text == REFUSAL and a.doc_id is None


def test_answer_text_always_comes_from_a_chunk(toy_dir):
    r = _setup(toy_dir)
    for q in ["COD charges", "When does the branch close?", "tracking number"]:
        hits = r.search(q, k=5)
        a = answer(q, hits, threshold=0.0)
        assert any(a.text in h.chunk.body for h in hits)


def test_no_hits_means_refusal():
    assert answer("anything", []).refused
