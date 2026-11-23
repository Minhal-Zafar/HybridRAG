"""Retrievers: BM25 keyword search, and reciprocal rank fusion to merge ranked lists.

The vector retriever (Pinecone) and the Cohere reranker plug in next to these.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

CHUNKS = Path(__file__).resolve().parents[2] / "data" / "chunks.jsonl"


def tokens(text):
    """Lowercase word tokens; dotted/dashed identifiers (spec.replicas, --dry-run, add_node)
    are kept whole AND split, so exact-term queries match either way."""
    out = []
    for t in re.findall(r"[a-z0-9_]+(?:[.\-/][a-z0-9_]+)*", text.lower()):
        out.append(t)
        parts = re.split(r"[.\-/_]", t)
        if len(parts) > 1:
            out += [p for p in parts if p]
    return out


@lru_cache
def load_chunks():
    return [json.loads(line) for line in CHUNKS.open(encoding="utf-8")]


@lru_cache
def bm25_index(corpus):
    docs = [c for c in load_chunks() if c["corpus"] == corpus]
    return docs, BM25Okapi([tokens(c["text"]) for c in docs])


def bm25_search(query, corpus, k=20):
    docs, index = bm25_index(corpus)
    scores = index.get_scores(tokens(query))
    top = sorted(range(len(docs)), key=scores.__getitem__, reverse=True)[:k]
    return [docs[i]["id"] for i in top]


def rrf(*rankings, k=60, top=20):
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank). k=60 per Cormack et al. 2009."""
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, 1):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)[:top]
