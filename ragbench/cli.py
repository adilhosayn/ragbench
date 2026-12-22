"""ragbench command line.

  ragbench run [--chunker paragraph] [--retriever hybrid] [--html]
  ragbench sweep
  ragbench compare runs/a.json runs/b.json
  ragbench check runs/a.json [--baseline baseline.json]
  ragbench baseline [--chunker ...] [--retriever ...]
"""
import argparse
import os
import sys

from . import paths
from .chunking import CHUNKERS
from .compare import NotComparable, check, compare
from .report import comparison_table, html_report, markdown_report
from .retrievers import RETRIEVERS
from .runner import load_run, run_eval, save_run


def _add_data_args(p):
    p.add_argument("--corpus", default=paths.CORPUS)
    p.add_argument("--questions", default=paths.QUESTIONS)
    p.add_argument("--near-dups", default=paths.NEAR_DUPS)


def _add_config_args(p):
    p.add_argument("--chunker", default="paragraph", choices=sorted(CHUNKERS))
    p.add_argument("--retriever", default="hybrid", choices=sorted(RETRIEVERS))
    p.add_argument("--threshold", type=float, default=0.5)


def _run(args, chunker=None, retriever=None):
    return run_eval(args.corpus, args.questions, chunker or args.chunker, retriever or args.retriever,
                    args.near_dups, threshold=getattr(args, "threshold", 0.5))


def cmd_run(args):
    run = _run(args)
    path = save_run(run, args.runs)
    print(markdown_report(run))
    print(f"saved {path}")
    if args.html:
        os.makedirs("reports", exist_ok=True)
        out = os.path.join("reports", os.path.basename(path).replace(".json", ".html"))
        with open(out, "w", encoding="utf-8") as f:
            f.write(html_report(run))
        print(f"wrote {out}")
    return 0


def cmd_sweep(args):
    runs = []
    for ch in sorted(CHUNKERS):
        for r in sorted(RETRIEVERS):
            run = _run(args, ch, r)
            save_run(run, args.runs)
            runs.append(run)
    print(comparison_table(runs))
    return 0


def cmd_compare(args):
    a, b = load_run(args.a), load_run(args.b)
    try:
        out = compare(a, b)
    except NotComparable as e:
        print(f"can't compare: {e}")
        return 2
    for k, v in out["deltas"].items():
        print(f"{k:18} {v:+.4f}")
    print(f"fixed:  {', '.join(out['fixed']) or 'none'}")
    print(f"broken: {', '.join(out['broken']) or 'none'}")
    return 0


def cmd_check(args):
    problems = check(load_run(args.run), load_run(args.baseline), max_drop=args.max_drop)
    if problems:
        for p in problems:
            print(f"FAIL {p}")
        return 1
    print("ok, no drop past the limit")
    return 0


def cmd_baseline(args):
    run = _run(args)
    save_run(run, os.path.dirname(args.out) or ".", os.path.basename(args.out).replace(".json", ""))
    s = run["summary"]
    print(f"wrote {args.out}: recall@5 {s['recall_at_5']}, refusal accuracy {s['refusal_accuracy']}")
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="ragbench", description="Small offline RAG evaluation lab.")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="evaluate one config and save the run")
    _add_data_args(r)
    _add_config_args(r)
    r.add_argument("--runs", default="runs")
    r.add_argument("--html", action="store_true")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("sweep", help="every chunker and retriever pair")
    _add_data_args(s)
    s.add_argument("--runs", default="runs")
    s.set_defaults(func=cmd_sweep)

    c = sub.add_parser("compare", help="what changed between two saved runs")
    c.add_argument("a")
    c.add_argument("b")
    c.set_defaults(func=cmd_compare)

    k = sub.add_parser("check", help="fail if a run dropped too far below the baseline")
    k.add_argument("run")
    k.add_argument("--baseline", default=paths.BASELINE)
    k.add_argument("--max-drop", type=float, default=0.02)
    k.set_defaults(func=cmd_check)

    b = sub.add_parser("baseline", help="write baseline.json from one config")
    _add_data_args(b)
    _add_config_args(b)
    b.add_argument("--out", default=paths.BASELINE)
    b.set_defaults(func=cmd_baseline)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
