"""Step 1: embed every chunk with Cohere and upsert it into Pinecone (one namespace per corpus).

Embeddings are cached in data/embeddings.jsonl keyed by a hash of the chunk text, so re-running
after a chunking change only pays Cohere for chunks whose text actually changed.
"""
import hashlib
import json
import time

import cohere
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

from hybridrag.retrieve import CHUNKS, load_chunks

load_dotenv(CHUNKS.parents[1] / ".env")

INDEX = "hybridrag"
EMBED_MODEL = "embed-v4.0"
DIM = 1024
CACHE = CHUNKS.parent / "embeddings.jsonl"
BATCH = 96  # Cohere's max texts per embed call


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def with_retry(fn, *args, **kwargs):
    """Call a Cohere endpoint, backing off on 429 (trial keys are rate limited per minute)."""
    for attempt in range(5):
        try:
            return fn(*args, **kwargs)
        except cohere.errors.TooManyRequestsError:
            time.sleep(15 * (attempt + 1))
    raise RuntimeError("Cohere rate limit: giving up after 5 tries")


def embed(texts, input_type):
    r = with_retry(cohere.ClientV2().embed, texts=texts, model=EMBED_MODEL, input_type=input_type,
                   embedding_types=["float"], output_dimension=DIM)
    return r.embeddings.float_


QUERY_VECS = {}  # the eval pre-fills this in one batched call; 3 of the 4 modes reuse each vector


def embed_query(query):
    if query not in QUERY_VECS:
        QUERY_VECS[query] = embed([query], "search_query")[0]
    return QUERY_VECS[query]


def index():
    pc = Pinecone()
    if INDEX not in [i.name for i in pc.list_indexes()]:
        pc.create_index(INDEX, dimension=DIM, metric="cosine",
                        spec=ServerlessSpec(cloud="aws", region="us-east-1"))
    return pc.Index(INDEX)


def main():
    chunks = load_chunks()
    cache = {}
    if CACHE.exists():
        cache = {r["sha"]: r["vec"] for r in map(json.loads, CACHE.open(encoding="utf-8"))}
    todo = [c for c in chunks if sha(c["text"]) not in cache]
    print(f"{len(chunks)} chunks, {len(todo)} need embedding ({-(-len(todo) // BATCH)} Cohere calls)")

    with CACHE.open("a", encoding="utf-8") as f:
        for i in range(0, len(todo), BATCH):
            batch = todo[i:i + BATCH]
            for c, vec in zip(batch, embed([c["text"] for c in batch], "search_document")):
                cache[sha(c["text"])] = vec
                f.write(json.dumps({"sha": sha(c["text"]), "vec": vec}) + "\n")
            f.flush()  # a crash mid-run keeps what was already paid for
            print(f"  embedded {min(i + BATCH, len(todo))}/{len(todo)}")

    idx = index()
    for corpus in ("kubernetes", "langchain"):
        if corpus in idx.describe_index_stats().namespaces:  # drop vectors of chunks that no longer exist
            idx.delete(delete_all=True, namespace=corpus)
        rows = [c for c in chunks if c["corpus"] == corpus]
        for i in range(0, len(rows), 200):
            idx.upsert(vectors=[(c["id"], cache[sha(c["text"])]) for c in rows[i:i + 200]], namespace=corpus)
        print(f"upserted {len(rows)} vectors into namespace {corpus}")


if __name__ == "__main__":
    main()
