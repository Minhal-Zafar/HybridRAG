"""The full pipeline: BM25 + vector search -> RRF -> Cohere rerank -> Command A answer with citations."""
import re
from functools import lru_cache

import cohere

from hybridrag.index import embed_query, index, with_retry
from hybridrag.retrieve import bm25_search, load_chunks, rrf

RERANK_MODEL = "rerank-v3.5"
CHAT_MODEL = "command-a-03-2025"
MODES = ("bm25", "vector", "hybrid", "hybrid+rerank")


@lru_cache
def by_id():
    return {c["id"]: c for c in load_chunks()}


@lru_cache
def pinecone_index():
    return index()


def vector_search(query, corpus, k=20):
    res = pinecone_index().query(vector=embed_query(query), top_k=k, namespace=corpus)
    return [m.id for m in res.matches]


def rerank(query, ids, top=5):
    texts = [by_id()[i]["text"] for i in ids]
    res = with_retry(cohere.ClientV2().rerank, model=RERANK_MODEL, query=query, documents=texts, top_n=top)
    return [ids[r.index] for r in res.results]


def search(query, corpus, mode="hybrid+rerank", k=5):
    """Return the top-k chunk ids for one of the four retrieval modes compared in the eval."""
    if mode == "bm25":
        return bm25_search(query, corpus, k)
    vec = vector_search(query, corpus, 20)
    if mode == "vector":
        return vec[:k]
    fused = rrf(bm25_search(query, corpus, 20), vec, top=20)
    return fused[:k] if mode == "hybrid" else rerank(query, fused, k)


SYSTEM = ("Answer the question using only the provided documentation excerpts. "
          "If they do not contain the answer, say so. Be concise; include a short code or YAML "
          "example only when the excerpts contain one.")


def answer(question, corpus, ids=None):
    ids = ids or search(question, corpus)  # the showcase passes the eval's top 5 to skip embed+rerank
    docs = [{"id": i, "data": {"title": by_id()[i]["title"], "text": by_id()[i]["text"]}} for i in ids]
    res = with_retry(cohere.ClientV2().chat,
        model=CHAT_MODEL, documents=docs,
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
    )
    text = res.message.content[0].text
    citations = [{"start": c.start, "end": c.end, "text": c.text,
                  "sources": [s.id for s in (c.sources or [])]} for c in (res.message.citations or [])]
    return {"question": question, "corpus": corpus, "answer": text, "citations": citations,
            "chunks": ids, "uncited": uncited_sentences(text, citations)}


def uncited_sentences(text, citations):
    """Claim check: sentences no citation span touches are unsupported by any source chunk."""
    # Blank out code blocks with same-length spaces: code is not a claim, and offsets stay aligned.
    masked = re.sub(r"```.*?```", lambda m: " " * len(m.group()), text, flags=re.S)
    out, pos = [], 0
    for sent in re.split(r"(?<=[.!?])\s+", masked):
        start = masked.find(sent, pos)
        end = pos = start + len(sent)
        sent = " ".join(sent.split())
        if len(sent) > 20 and not any(c["start"] < end and c["end"] > start for c in citations):
            out.append(sent)
    return out
