"""Local API: PYTHONPATH=src uvicorn hybridrag.api:app  ->  GET /ask?q=...&corpus=kubernetes|langchain"""
from typing import Literal

from fastapi import FastAPI, Query

from hybridrag.rag import MODES, answer, search

app = FastAPI(title="HybridRAG")


@app.get("/ask")
def ask(q: str = Query(min_length=3, max_length=500), corpus: Literal["kubernetes", "langchain"] = "kubernetes"):
    return answer(q, corpus)


@app.get("/search")
def search_only(q: str = Query(min_length=3, max_length=500),
                corpus: Literal["kubernetes", "langchain"] = "kubernetes",
                mode: Literal[MODES] = "hybrid+rerank"):
    return {"chunks": search(q, corpus, mode)}
