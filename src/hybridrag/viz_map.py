"""2D map of every chunk for the showcase: t-SNE of the cached Cohere embeddings -> docs/data/map.json.

Offline only, no API calls. Coordinates are quantised to 0..1000 to keep the file small.
"""
import json
from collections import defaultdict

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from hybridrag.index import CACHE, sha
from hybridrag.retrieve import CHUNKS, load_chunks

OUT = CHUNKS.parents[1] / "docs" / "data" / "map.json"
LABELS = 14  # topic labels drawn on the map


def topic(c):
    """Second path segment as the topic: concepts/storage -> 'storage', langgraph/persistence -> 'langgraph'."""
    parts = c["id"].split(":", 1)[1].split("#")[0].split("/")
    return parts[1] if c["corpus"] == "kubernetes" and len(parts) > 2 else parts[0]


def main():
    chunks = load_chunks()
    shown = json.loads((OUT.parent / "showcase.json").read_text(encoding="utf-8"))["chunks"]
    vecs = {r["sha"]: r["vec"] for r in map(json.loads, CACHE.open(encoding="utf-8"))}
    X = np.array([vecs[sha(c["text"])] for c in chunks], dtype=np.float32)
    X = PCA(n_components=50, random_state=0).fit_transform(X)  # standard pre-step: faster, less noisy t-SNE
    xy = TSNE(n_components=2, metric="cosine", perplexity=40, init="pca", random_state=0).fit_transform(X)
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0)) * 1000

    pages = sorted({c["title"] for c in chunks})
    page_idx = {t: i for i, t in enumerate(pages)}
    groups = defaultdict(list)
    for c, p in zip(chunks, xy):
        groups[(c["corpus"], topic(c))].append(p)
    biggest = sorted(groups.items(), key=lambda kv: -len(kv[1]))[:LABELS]
    labels = [{"text": name.replace("-", " "), "corpus": corpus,
               "x": round(float(np.median([p[0] for p in pts]))), "y": round(float(np.median([p[1] for p in pts])))}
              for (corpus, name), pts in biggest]

    OUT.write_text(json.dumps({
        "pages": pages,
        # one row per chunk: [x, y, corpus (0 k8s / 1 langchain), page index]
        "points": [[round(float(x)), round(float(y)), int(c["corpus"] == "langchain"), page_idx[c["title"]]]
                   for c, (x, y) in zip(chunks, xy)],
        # ids only for chunks the showcase can highlight (keeps the file small)
        "index": {c["id"]: i for i, c in enumerate(chunks) if c["id"] in shown},
        "labels": labels,
    }, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {len(chunks)} points, {len(labels)} labels -> {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
