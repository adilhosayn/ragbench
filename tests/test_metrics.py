import pytest

from ragbench.metrics import doc_ranking, mean, mrr, recall_at_k, token_f1


def test_recall_at_k():
    ranked = ["a", "g", "b", "c"]
    assert recall_at_k(ranked, ["g"], 1) == 0
    assert recall_at_k(ranked, ["g"], 3) == 1


def test_recall_multi_doc_is_partial():
    assert recall_at_k(["g1", "x", "y"], ["g1", "g2"], 3) == 0.5


def test_recall_none_for_unanswerable():
    assert recall_at_k(["a"], [], 5) is None


def test_mrr():
    assert mrr(["a", "b", "c", "g"], ["g"]) == 0.25


def test_mrr_zero_when_missing():
    assert mrr(["a", "b"], ["g"]) == 0.0


def test_doc_ranking_dedupes_chunks():
    class C:
        def __init__(self, d):
            self.doc_id = d

    class H:
        def __init__(self, d):
            self.chunk = C(d)

    assert doc_ranking([H("a"), H("a"), H("b"), H("a"), H("c")]) == ["a", "b", "c"]


def test_token_f1_exact_and_partial():
    assert token_f1("Rs. 90 per parcel", "Rs. 90 per parcel") == 1.0
    assert 0 < token_f1("The charge is Rs. 90 per parcel.", "Rs. 90 per parcel") < 1


def test_token_f1_ignores_commas_in_numbers():
    assert token_f1("Rs. 100,000", "Rs. 100000") == 1.0


@pytest.mark.xfail(reason="token F1 can't match number words to digits; kept to show the weakness")
def test_token_f1_number_words():
    assert token_f1("three days", "3 days") == 1.0


def test_mean_skips_none():
    assert mean([1.0, None, 0.0]) == 0.5
