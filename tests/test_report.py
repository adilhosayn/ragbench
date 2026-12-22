import pytest

from ragbench.report import comparison_table, html_report, markdown_report
from ragbench.runner import run_eval


@pytest.fixture
def toy_run(toy_dir, toy_questions_path):
    return run_eval(toy_dir, toy_questions_path, chunker="paragraph", retriever="bm25")


def test_markdown_has_headline_table(toy_run):
    md = markdown_report(toy_run)
    assert md.startswith("# ragbench run: paragraph chunks, bm25 retrieval")
    assert "| recall@5 | 100.0% |" in md


def test_markdown_lists_only_tags_that_fired(toy_run):
    md = markdown_report(toy_run)
    for tag, n in toy_run["summary"]["tags"].items():
        assert (f"| {tag} |" in md) == (n > 0)


def test_html_escapes_question_text(toy_run):
    toy_run["rows"][0]["question"] = "<script>alert(1)</script>"
    out = html_report(toy_run)
    assert "<script>alert" not in out
    assert "&lt;script&gt;" in out


def test_comparison_table_has_a_row_per_run(toy_run):
    table = comparison_table([toy_run, toy_run])
    assert table.count("| paragraph + bm25 |") == 2
