from collections import Counter

from ragbench.corpus import load_corpus, load_questions


def test_toy_corpus_loads(toy_dir):
    docs = load_corpus(toy_dir)
    assert [d.id for d in docs] == ["t1", "t2", "t3", "t4", "t5"]
    assert docs[0].title == "COD charges"
    assert not docs[0].text.startswith("#")


def test_dataset_gold_ids_exist(real_corpus_dir, real_questions_path):
    ids = {d.id for d in load_corpus(real_corpus_dir)}
    for q in load_questions(real_questions_path):
        for g in q["gold_ids"]:
            assert g in ids, f"{q['id']} points at missing doc {g}"


def test_dataset_type_counts(real_questions_path):
    counts = Counter(q["type"] for q in load_questions(real_questions_path))
    assert counts == {"factual": 35, "multi_doc": 10, "unanswerable": 8, "trap": 7}


def test_unanswerable_have_no_gold(real_questions_path):
    for q in load_questions(real_questions_path):
        if q["type"] == "unanswerable":
            assert q["gold_ids"] == [] and q["reference"] == ""
        else:
            assert q["gold_ids"] and q["reference"]


def test_multi_doc_questions_span_two_docs(real_questions_path):
    for q in load_questions(real_questions_path):
        if q["type"] == "multi_doc":
            assert len(q["gold_ids"]) >= 2, q["id"]


def test_reference_text_is_in_a_gold_doc(real_corpus_dir, real_questions_path):
    """Single doc answers should be copied from the doc, so the reader has a fair chance."""
    docs = {d.id: d.text for d in load_corpus(real_corpus_dir)}
    for q in load_questions(real_questions_path):
        if q["type"] in ("factual", "trap"):
            assert q["reference"].lower() in docs[q["gold_ids"][0]].lower(), q["id"]
