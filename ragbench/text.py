"""Tokenising shared by the retrievers, the answerer and the metrics.

Kept small on purpose. I want to be able to explain every rule here.
"""
import re

STOPWORDS = set("""
a an the and or but if of to in on at by for with from as is are was were be been being
do does did can could will would should may might must i me my we our you your he she it
its they them their this that these those there here what which who whom when where why how
about into than then so not no yes any all some each per up out over after before also just
only very too more most much many get got have has had am
""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def tokenize(text):
    """Lowercase word and number tokens. "100,000" becomes "100000", "0.5" stays "0.5"."""
    tokens = []
    for tok in _TOKEN.findall(text.lower()):
        if "," in tok:
            tok = tok.replace(",", "")
        tokens.append(tok)
    return tokens


def stem(token):
    """A very light suffix stripper. Not Porter, just enough for parcels/parcel."""
    if token.isdigit() or len(token) <= 3:
        return token
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "s" and token.endswith("ss"):
                return token
            return token[: -len(suffix)]
    return token


def terms(text):
    """Tokens for retrieval: stopwords removed, lightly stemmed."""
    return [stem(t) for t in tokenize(text) if t not in STOPWORDS]


def split_sentences(text):
    """Split on full stops, question marks and line breaks. Keeps decimals like 0.5 together."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+", text)
    out = []
    for p in parts:
        p = p.strip().lstrip("#").strip()
        if p:
            out.append(p)
    return out
