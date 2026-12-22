"""Two ways to cut articles into chunks.

Each chunk keeps the article title in front of its text. Help centre
titles carry facts ("Office hours: Larkana branch") that the body often
leaves out, so dropping them would make the near duplicate pairs much
harder for every retriever. I'd rather test that choice later than
bake in a handicap now.
"""
from dataclasses import dataclass


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    body: str  # text of this piece of the article
    start: int  # char offset in the article body
    end: int

    @property
    def text(self):
        return f"{self.title}\n{self.body}"


def fixed_chunks(doc, size=400, overlap=80):
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = doc.text
    step = size - overlap
    chunks, start, n = [], 0, 0
    while True:
        end = min(start + size, len(text))
        chunks.append(Chunk(f"{doc.id}#{n}", doc.id, doc.title, text[start:end], start, end))
        if end >= len(text):
            break
        start += step
        n += 1
    return chunks


def paragraph_chunks(doc):
    chunks, pos, n = [], 0, 0
    for para in doc.text.split("\n\n"):
        start = doc.text.index(para, pos)
        end = start + len(para)
        pos = end
        if para.strip():
            chunks.append(Chunk(f"{doc.id}#{n}", doc.id, doc.title, para.strip(), start, end))
            n += 1
    return chunks


CHUNKERS = {
    "fixed": fixed_chunks,
    "fixed200": lambda d: fixed_chunks(d, size=200, overlap=40),
    "paragraph": paragraph_chunks,
}


def chunk_corpus(docs, chunker):
    if chunker not in CHUNKERS:
        raise ValueError(f"unknown chunker {chunker}, pick from {sorted(CHUNKERS)}")
    out = []
    for d in docs:
        out.extend(CHUNKERS[chunker](d))
    return out
