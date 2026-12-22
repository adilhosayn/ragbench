"""Keyless demo. Everything runs locally on the bundled help centre.

    python -m ragbench.demo

Shows five questions end to end (one per kind of question and one known
failure), then the nine config sweep, and writes reports/demo.html.
"""
import os

from . import paths
from .chunking import CHUNKERS
from .report import comparison_table, html_report
from .retrievers import RETRIEVERS
from .runner import run_eval

SHOWCASE = ["q01", "q36", "q47", "q51", "q18"]


def show_question(row):
    print(f"{row['id']} ({row['type']}): {row['question']}")
    print(f"  gold articles: {', '.join(row['gold_ids']) or 'none, should refuse'}")
    print(f"  top 3 retrieved: {', '.join(row['top_docs'][:3])}")
    cited = f" [{row['cited']}]" if row["cited"] else ""
    print(f"  answer: {row['answer']}{cited}")
    print(f"  tags: {', '.join(row['tags']) or 'none'}")
    print()


def main(out_dir="reports"):
    print("ragbench demo. No API keys, no network, no model downloads.")
    print("Corpus: 40 made up help centre articles for a courier called Mehran Parcel Co.\n")
    run = run_eval(paths.CORPUS, paths.QUESTIONS, "paragraph", "hybrid", paths.NEAR_DUPS)
    rows = {r["id"]: r for r in run["rows"]}
    print("Five questions with paragraph chunks and hybrid retrieval:\n")
    for qid in SHOWCASE:
        if qid in rows:
            show_question(rows[qid])

    runs = [run_eval(paths.CORPUS, paths.QUESTIONS, ch, r, paths.NEAR_DUPS)
            for ch in sorted(CHUNKERS) for r in sorted(RETRIEVERS)]
    print("All nine configs:\n")
    print(comparison_table(runs))

    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "demo.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html_report(run))
    print(f"Full per question table: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
