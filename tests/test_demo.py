from ragbench.demo import main


def test_demo_runs_offline_and_writes_html(tmp_path, capsys):
    assert main(out_dir=str(tmp_path)) == 0
    out = capsys.readouterr().out
    assert "No API keys" in out
    assert out.count("| paragraph + ") == 3
    assert (tmp_path / "demo.html").read_text().startswith("<!DOCTYPE html>")
