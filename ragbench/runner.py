"""Run one configuration over the question set and keep the result as JSON.

A run file holds the config, a hash of the corpus and questions (so I can
tell when two runs aren't comparable), one row per question and a summary.
"""
import json
import os
from datetime import datetime, timezone

from .answer import answer
from .chunking import chunk_corpus
from .corpus import corpus_hash, file_hash, load_corpus, load_questions
from .metrics import doc_ranking, mean, mrr, recall_at_k, token_f1
from .retrievers import build_retriever
from .taxonomy import TAGS, near_duplicate_map, tag_result

K = 5
DEPTH = 10


def load_near_dups(path):
    if not path or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return near_duplicate_map(json.load(f)["pairs"])


def run_eval(corpus_dir, questions_path, chunker="paragraph", retriever="hybrid",
             near_dups_path=None, threshold=0.5):
    docs = load_corpus(corpus_dir)
    questions = load_questions(questions_path)
    chunks = chunk_corpus(docs, chunker)
    index = build_retriever(retriever, chunks)
    near_dups = load_near_dups(near_dups_path)
    by_doc = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)

    rows = []
    for q in questions:
        hits = index.search(q["question"], DEPTH)
        ranking = doc_ranking(hits)
        ans = answer(q["question"], hits, threshold=threshold)
        gold = q["gold_ids"]
        gold_chunks = [c for g in gold for c in by_doc.get(g, [])]
        rows.append({
            "id": q["id"],
            "type": q["type"],
            "question": q["question"],
            "gold_ids": gold,
            "top_docs": ranking[:K],
            "recall_at_5": recall_at_k(ranking, gold, K),
            "mrr": mrr(ranking, gold) if gold else None,
            "answer": ans.text,
            "cited": ans.doc_id,
            "refused": ans.refused,
            "coverage": round(ans.coverage, 3),
            "f1": round(token_f1(ans.text, q["reference"]), 3) if gold and not ans.refused else (0.0 if gold else None),
            "tags": tag_result(q, ranking, ans, gold_chunks, near_dups, k=K),
        })

    return {
        "config": {"chunker": chunker, "retriever": retriever, "k": K, "threshold": threshold,
                   "chunks": len(chunks), "docs": len(docs)},
        "data": {"corpus": corpus_hash(corpus_dir), "questions": file_hash([questions_path])},
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "summary": summarise(rows),
        "rows": rows,
    }


def summarise(rows):
    answerable = [r for r in rows if r["gold_ids"]]
    unanswerable = [r for r in rows if not r["gold_ids"]]
    by_type = {}
    for r in answerable:
        by_type.setdefault(r["type"], []).append(r["recall_at_5"])
    tag_counts = {t: sum(t in r["tags"] for r in rows) for t in TAGS}
    return {
        "questions": len(rows),
        "recall_at_5": round(mean([r["recall_at_5"] for r in answerable]), 4),
        "mrr": round(mean([r["mrr"] for r in answerable]), 4),
        "answer_f1": round(mean([r["f1"] for r in answerable]), 4),
        "false_refusals": sum(r["refused"] for r in answerable),
        "refusal_accuracy": round(mean([1.0 if r["refused"] else 0.0 for r in unanswerable]), 4) if unanswerable else None,
        "recall_by_type": {t: round(mean(v), 4) for t, v in sorted(by_type.items())},
        "tags": tag_counts,
    }


def run_name(run):
    c = run["config"]
    return f"{c['chunker']}-{c['retriever']}"


def save_run(run, folder="runs", name=None):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, (name or run_name(run)) + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(run, f, indent=2)
    return path


def load_run(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
