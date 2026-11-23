# HybridRAG

Hybrid search RAG over the **Kubernetes** and **LangChain** documentation, with an evaluation of
every retrieval stage.

**Live showcase:** https://minhal-zafar.github.io/HybridRAG/

BM25 keyword search and Cohere vector search run side by side. Reciprocal rank fusion (RRF) merges
their results, Cohere Rerank keeps the best 5, and Command A answers with grounded citations.
A claim check then flags every sentence in the answer that no citation covers.

## Results

120 questions (60 per corpus). Each is labelled with its source page and a verbatim quote that
answers it. A retrieved chunk is a hit if it comes from that page and contains the quote.

| Mode | Kubernetes R@5 / MRR | LangChain R@5 / MRR | All R@5 / MRR |
|---|---|---|---|
| BM25 only | 0.83 / 0.61 | 0.80 / 0.58 | 0.82 / 0.60 |
| Vector only | 0.93 / 0.75 | 0.92 / 0.79 | 0.93 / 0.77 |
| Hybrid (RRF) | 0.92 / 0.78 | 0.92 / 0.73 | 0.92 / 0.75 |
| **Hybrid + rerank** | **0.97 / 0.84** | 0.92 / 0.79 | **0.94 / 0.81** |

- **The gain comes from reranking, not from fusion.** On Kubernetes, rerank raises recall@5 from
  0.93 to 0.97 and MRR from 0.75 to 0.84. It rescued 5 questions that hybrid fusion missed.
- **Fusion alone doesn't beat vector search.** Cohere's embeddings are already strong, and BM25's
  weaker ranking pulls some good chunks down. What hybrid adds is a better pool of candidates for the reranker.
- **BM25 still contributes:** on 6 questions it found the answer and vector search didn't.

**Limits:**
- With 60 questions per corpus, one question is 0.017, so gaps of 0.01–0.03 are noise.
- The questions were generated from the chunks, so the scores are probably a little optimistic.
- The claim check confirms that each sentence is covered by a citation. It doesn't check that the cited text actually supports the sentence.

## Pipeline

| Step | File | What it does |
|---|---|---|
| Prepare | `src/hybridrag/prepare.py` | Cleans Hugo/Mintlify markup and inlines the YAML and Python code samples. Splits at headings (fence-aware), then into ~1,500-character pieces. 574 pages → 7,353 chunks. |
| Index | `src/hybridrag/index.py` | Embeds chunks with Cohere `embed-v4.0` (1024-d) and upserts them into Pinecone, one namespace per corpus. Embeddings are cached by text hash. |
| Retrieve | `src/hybridrag/retrieve.py` | BM25 (`rank_bm25`) with identifier-aware tokens, plus RRF (k = 60). |
| Answer | `src/hybridrag/rag.py` | Runs the 4 retrieval modes, reranks with `rerank-v3.5`, answers with `command-a-03-2025` plus citations, and runs the claim check. |
| Eval | `src/hybridrag/eval.py` | Generates the labelled questions and scores recall@5 and MRR@5. Resumable. |
| Showcase | `src/hybridrag/showcase.py` | Builds the 30 example answers plus `docs/data/showcase.json` for the site. |
| Map | `src/hybridrag/viz_map.py` | t-SNE of all chunk embeddings → `docs/data/map.json`, the site's search map (offline, no API calls). |

## Run it

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
# corpus: sparse clones of kubernetes/website (content/en/docs, content/en/examples)
#         and langchain-ai/docs (src) into corpus_raw/k8s and corpus_raw/langchain
echo COHERE_API_KEY=...   >> .env
echo PINECONE_API_KEY=... >> .env
python src/hybridrag/prepare.py
PYTHONPATH=src python -m hybridrag.index
PYTHONPATH=src python -m hybridrag.eval gen && PYTHONPATH=src python -m hybridrag.eval score
PYTHONPATH=src python -m hybridrag.showcase && PYTHONPATH=src python -m hybridrag.viz_map
python -m pytest tests
```

The whole build fits in a Cohere trial key (about 280 of its 1,000 monthly calls).

Docs content © The Kubernetes Authors (CC BY 4.0) and LangChain (MIT).
