"""Loading the corpus (markdown with a small front matter) and the question set."""
import hashlib
import json
import os
from dataclasses import dataclass


@dataclass
class Doc:
    id: str
    title: str
    text: str  # body without front matter and without the heading line


def _parse(raw):
    if not raw.startswith("---"):
        raise ValueError("missing front matter")
    _, front, body = raw.split("---", 2)
    meta = {}
    for line in front.strip().splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    lines = [ln for ln in body.strip().splitlines() if not ln.startswith("# ")]
    return meta, "\n".join(lines).strip()


def load_corpus(folder):
    docs = []
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".md"):
            continue
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            meta, text = _parse(f.read())
        if "id" not in meta or "title" not in meta:
            raise ValueError(f"{name}: front matter needs id and title")
        docs.append(Doc(meta["id"], meta["title"], text))
    ids = [d.id for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate doc ids in corpus")
    return docs


def load_questions(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for key in ("id", "question", "gold_ids", "reference", "type"):
                if key not in row:
                    raise ValueError(f"line {n}: missing {key}")
            rows.append(row)
    return rows


def file_hash(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


def corpus_hash(folder):
    return file_hash([os.path.join(folder, n) for n in os.listdir(folder) if n.endswith(".md")])
