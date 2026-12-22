import json

from ragbench.cli import main


def _args(toy_dir, toy_questions_path, tmp_path):
    return ["--corpus", toy_dir, "--questions", toy_questions_path, "--near-dups", str(tmp_path / "none.json")]


def test_run_saves_a_file(toy_dir, toy_questions_path, tmp_path, capsys):
    code = main(["run", *_args(toy_dir, toy_questions_path, tmp_path), "--retriever", "bm25",
                 "--runs", str(tmp_path / "runs")])
    assert code == 0
    assert (tmp_path / "runs" / "paragraph-bm25.json").exists()
    assert "recall@5" in capsys.readouterr().out


def test_check_exit_codes(toy_dir, toy_questions_path, tmp_path):
    base = tmp_path / "base.json"
    assert main(["baseline", *_args(toy_dir, toy_questions_path, tmp_path), "--out", str(base)]) == 0
    assert main(["check", str(base), "--baseline", str(base)]) == 0

    worse = json.loads(base.read_text())
    worse["summary"]["recall_at_5"] -= 0.1
    worse_path = tmp_path / "worse.json"
    worse_path.write_text(json.dumps(worse))
    assert main(["check", str(worse_path), "--baseline", str(base)]) == 1


def test_compare_different_data_exits_2(toy_dir, toy_questions_path, tmp_path):
    base = tmp_path / "base.json"
    main(["baseline", *_args(toy_dir, toy_questions_path, tmp_path), "--out", str(base)])
    other = json.loads(base.read_text())
    other["data"]["corpus"] = "x"
    other_path = tmp_path / "other.json"
    other_path.write_text(json.dumps(other))
    assert main(["compare", str(base), str(other_path)]) == 2
