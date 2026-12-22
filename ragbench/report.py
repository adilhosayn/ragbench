"""Markdown and HTML reports for one run, plus a comparison table for several."""
import html

from .taxonomy import TAGS


def _pct(x):
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _num(x):
    return "n/a" if x is None else f"{x:.3f}"


def markdown_report(run, examples=3):
    c, s = run["config"], run["summary"]
    out = [f"# ragbench run: {c['chunker']} chunks, {c['retriever']} retrieval", ""]
    out.append(f"{s['questions']} questions, {c['docs']} articles, {c['chunks']} chunks. "
               f"Corpus {run['data']['corpus']}, questions {run['data']['questions']}. Run at {run['created']}.")
    out += ["", "| metric | value |", "|---|---|",
            f"| recall@5 | {_pct(s['recall_at_5'])} |",
            f"| MRR | {_num(s['mrr'])} |",
            f"| answer token F1 | {_num(s['answer_f1'])} |",
            f"| false refusals | {s['false_refusals']} |",
            f"| refusal accuracy (unanswerable) | {_pct(s['refusal_accuracy'])} |", ""]
    out += ["## Recall@5 by question type", "", "| type | recall@5 |", "|---|---|"]
    out += [f"| {t} | {_pct(v)} |" for t, v in s["recall_by_type"].items()]
    out += ["", "## Failure tags", "", "| tag | questions |", "|---|---|"]
    out += [f"| {t} | {s['tags'][t]} |" for t in TAGS if s["tags"][t]]
    out += ["", "## Examples", ""]
    for t in TAGS:
        rows = [r for r in run["rows"] if t in r["tags"]][:examples]
        if not rows:
            continue
        out.append(f"### {t}")
        out.append("")
        for r in rows:
            out.append(f"- {r['id']}: {r['question']}  ")
            out.append(f"  gold {r['gold_ids'] or 'none'}, top {r['top_docs'][:3]}, answer: {r['answer']}")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def comparison_table(runs):
    out = ["| config | recall@5 | MRR | answer F1 | false refusals | refusal acc. |",
           "|---|---|---|---|---|---|"]
    for run in runs:
        c, s = run["config"], run["summary"]
        out.append(f"| {c['chunker']} + {c['retriever']} | {_pct(s['recall_at_5'])} | {_num(s['mrr'])} | "
                   f"{_num(s['answer_f1'])} | {s['false_refusals']} | {_pct(s['refusal_accuracy'])} |")
    return "\n".join(out) + "\n"


_CSS = ("body{font-family:system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#222}"
        "table{border-collapse:collapse;margin:1rem 0}td,th{border:1px solid #ccc;padding:.3rem .6rem;text-align:left}"
        "tr.fail td{background:#fff4f2}code{font-size:.9em}")


def html_report(run):
    c, s = run["config"], run["summary"]
    e = html.escape
    parts = ["<!DOCTYPE html><html><head><meta charset='utf-8'>",
             f"<title>ragbench {e(c['chunker'])} {e(c['retriever'])}</title><style>{_CSS}</style></head><body>",
             f"<h1>ragbench run: {e(c['chunker'])} chunks, {e(c['retriever'])} retrieval</h1>",
             f"<p>{s['questions']} questions. Corpus <code>{e(run['data']['corpus'])}</code>, "
             f"run at {e(run['created'])}.</p>",
             "<table><tr><th>recall@5</th><th>MRR</th><th>answer F1</th><th>false refusals</th><th>refusal accuracy</th></tr>",
             f"<tr><td>{_pct(s['recall_at_5'])}</td><td>{_num(s['mrr'])}</td><td>{_num(s['answer_f1'])}</td>"
             f"<td>{s['false_refusals']}</td><td>{_pct(s['refusal_accuracy'])}</td></tr></table>",
             "<h2>Every question</h2><table><tr><th>id</th><th>type</th><th>question</th><th>gold</th>"
             "<th>top docs</th><th>answer</th><th>tags</th></tr>"]
    for r in run["rows"]:
        cls = " class='fail'" if r["tags"] else ""
        parts.append(f"<tr{cls}><td>{e(r['id'])}</td><td>{e(r['type'])}</td><td>{e(r['question'])}</td>"
                     f"<td>{e(', '.join(r['gold_ids']) or 'none')}</td><td>{e(', '.join(r['top_docs']))}</td>"
                     f"<td>{e(r['answer'])}</td><td>{e(', '.join(r['tags']))}</td></tr>")
    parts.append("</table></body></html>")
    return "\n".join(parts) + "\n"
