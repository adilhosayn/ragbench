import copy

import pytest

from ragbench.compare import NotComparable, check, compare
from ragbench.runner import run_eval


@pytest.fixture
def toy_run(toy_dir, toy_questions_path):
    return run_eval(toy_dir, toy_questions_path, chunker="paragraph", retriever="bm25")


def test_compare_same_run_has_no_deltas(toy_run):
    out = compare(toy_run, toy_run)
    assert all(v == 0 for v in out["deltas"].values())
    assert out["fixed"] == [] and out["broken"] == []


def test_compare_refuses_different_data(toy_run):
    other = copy.deepcopy(toy_run)
    other["data"]["questions"] = "something-else"
    with pytest.raises(NotComparable):
        compare(toy_run, other)


def test_check_passes_small_drop_and_fails_big_one(toy_run):
    worse = copy.deepcopy(toy_run)
    worse["summary"]["recall_at_5"] = toy_run["summary"]["recall_at_5"] - 0.02
    assert check(worse, toy_run) == []
    worse["summary"]["recall_at_5"] = toy_run["summary"]["recall_at_5"] - 0.05
    problems = check(worse, toy_run)
    assert len(problems) == 1 and "recall_at_5" in problems[0]


def test_check_flags_changed_data(toy_run):
    other = copy.deepcopy(toy_run)
    other["data"]["corpus"] = "edited"
    assert "data changed" in check(other, toy_run)[0]
