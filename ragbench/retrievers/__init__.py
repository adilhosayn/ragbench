from .base import Hit
from .bm25 import BM25Retriever
from .hybrid import HybridRetriever
from .tfidf import TfidfRetriever

RETRIEVERS = {"bm25": BM25Retriever, "tfidf": TfidfRetriever, "hybrid": HybridRetriever}


def build_retriever(name, chunks):
    if name not in RETRIEVERS:
        raise ValueError(f"unknown retriever {name}, pick from {sorted(RETRIEVERS)}")
    return RETRIEVERS[name](chunks)


__all__ = ["Hit", "BM25Retriever", "TfidfRetriever", "HybridRetriever", "RETRIEVERS", "build_retriever"]
