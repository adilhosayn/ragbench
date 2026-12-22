import pytest

from ragbench.chunking import chunk_corpus, fixed_chunks, paragraph_chunks
from ragbench.corpus import Doc, load_corpus


def test_fixed_chunker_overlap():
    doc = Doc("x", "X", "a" * 1000)
    chunks = fixed_chunks(doc, size=400, overlap=80)
    assert len(chunks) == 3
    assert chunks[1].start == 320
    assert chunks[-1].end == 1000


def test_fixed_chunker_short_doc_is_one_chunk():
    chunks = fixed_chunks(Doc("x", "X", "short text"), size=400, overlap=80)
    assert len(chunks) == 1 and chunks[0].body == "short text"


def test_overlap_bigger_than_size_raises():
    with pytest.raises(ValueError):
        fixed_chunks(Doc("x", "X", "abc"), size=10, overlap=10)


def test_paragraph_chunker_keeps_ids(toy_dir):
    docs = load_corpus(toy_dir)
    chunks = chunk_corpus(docs, "paragraph")
    assert {c.doc_id for c in chunks} == {d.id for d in docs}
    t2 = [c for c in chunks if c.doc_id == "t2"]
    assert len(t2) == 2
    assert t2[1].body == "It is closed on Sunday."


def test_paragraph_offsets_point_back_into_doc(toy_dir):
    docs = {d.id: d for d in load_corpus(toy_dir)}
    for c in paragraph_chunks(docs["t2"]):
        assert docs["t2"].text[c.start:c.end].strip() == c.body


def test_chunk_text_starts_with_title(toy_dir):
    c = chunk_corpus(load_corpus(toy_dir), "fixed")[0]
    assert c.text.startswith("COD charges\n")


def test_unknown_chunker_raises(toy_dir):
    with pytest.raises(ValueError):
        chunk_corpus(load_corpus(toy_dir), "semantic")
