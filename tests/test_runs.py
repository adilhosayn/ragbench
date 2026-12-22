import json

import pytest

from ragbench.runner import load_run, run_eval, save_run, summarise


@pytest.fixture
def toy_run(toy_dir, toy_questions_path):
    return run_eval(toy_dir, toy_questions_path, chunker="paragraph", retriever="bm25")


def test_toy_run_shape(toy_run):
    assert toy_run["summary"]["questions"] == 6
    assert len(toy_run["rows"]) == 6
    assert toy_run["config"] == {"chunker": "paragraph", "retriever": "bm25", "k": 5,
                                 "threshold": 0.5, "chunks": toy_run["config"]["chunks"], "docs": 5}


def test_toy_run_finds_every_answerable_article(toy_run):
    # five short articles, each question names its topic, so retrieval should not miss
    assert toy_run["summary"]["recall_at_5"] == 1.0


def test_unanswerable_rows_have_no_recall(toy_run):
    row = next(r for r in toy_run["rows"] if r["id"] == "t-q6")
    assert row["recall_at_5"] is None and row["mrr"] is None and row["f1"] is None


def test_summary_counts_false_refusals():
    rows = [
        {"gold_ids": ["a"], "type": "factual", "recall_at_5": 1.0, "mrr": 1.0, "f1": 0.0, "refused": True, "tags": ["false_refusal"]},
        {"gold_ids": ["b"], "type": "factual", "recall_at_5": 0.0, "mrr": 0.0, "f1": 0.5, "refused": False, "tags": []},
        {"gold_ids": [], "type": "unanswerable", "recall_at_5": None, "mrr": None, "f1": None, "refused": True, "tags": []},
    ]
    s = summarise(rows)
    assert s["false_refusals"] == 1
    assert s["recall_at_5"] == 0.5
    assert s["refusal_accuracy"] == 1.0
    assert s["tags"]["false_refusal"] == 1


def test_save_and_load_round_trip(toy_run, tmp_path):
    path = save_run(toy_run, folder=str(tmp_path))
    assert path.endswith("paragraph-bm25.json")
    assert load_run(path) == json.loads(json.dumps(toy_run))
