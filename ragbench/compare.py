"""Compare two runs, and check a run against a saved baseline."""

HEADLINE = ["recall_at_5", "mrr", "answer_f1", "refusal_accuracy"]


class NotComparable(ValueError):
    pass


def _same_data(a, b):
    return a["data"] == b["data"]


def compare(a, b):
    """What changed from run a to run b. Refuses runs over different data,
    because a recall jump that comes from editing questions is not a win."""
    if not _same_data(a, b):
        raise NotComparable(f"runs use different data: {a['data']} vs {b['data']}")
    deltas = {}
    for key in HEADLINE:
        x, y = a["summary"][key], b["summary"][key]
        if x is None or y is None:
            continue
        deltas[key] = round(y - x, 4)
    rows_a = {r["id"]: r for r in a["rows"]}
    fixed, broken = [], []
    for r in b["rows"]:
        old = rows_a.get(r["id"])
        if old is None:
            continue
        if old["tags"] and not r["tags"]:
            fixed.append(r["id"])
        elif r["tags"] and not old["tags"]:
            broken.append(r["id"])
    return {"deltas": deltas, "fixed": fixed, "broken": broken}


def check(run, baseline, max_drop=0.02):
    """Return a list of problems. Empty list means the run passes.

    Only recall@5 and refusal accuracy gate. Answer F1 moves around too
    much with the extractive answerer for me to trust it as a gate yet.
    """
    problems = []
    if not _same_data(run, baseline):
        problems.append("data changed since the baseline, rebuild the baseline on purpose")
        return problems
    for key in ("recall_at_5", "refusal_accuracy"):
        old, new = baseline["summary"][key], run["summary"][key]
        if old is None or new is None:
            continue
        if old - new > max_drop + 1e-9:
            problems.append(f"{key} dropped from {old:.3f} to {new:.3f}")
    return problems
