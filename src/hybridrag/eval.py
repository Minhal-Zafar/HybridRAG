"""Retrieval eval: BM25 vs vector vs hybrid vs hybrid+rerank, on questions generated from the docs.

  python -m hybridrag.eval gen     # Command A writes 60 questions per corpus -> data/eval_questions.jsonl
  python -m hybridrag.eval score   # runs all 4 modes -> data/eval_results.json

A question is labelled with the page URL + a verbatim quote that answers it (not a chunk id), so the
labels survive re-chunking. A retrieved chunk is a hit if it is from that page and contains the quote.
"""
import json
import os
import random
import re
import sys
import time

import cohere

from hybridrag.index import QUERY_VECS, embed, with_retry
from hybridrag.rag import CHAT_MODEL, MODES, search
from hybridrag.retrieve import CHUNKS, load_chunks

QUESTIONS = CHUNKS.parent / "eval_questions.jsonl"
RESULTS = CHUNKS.parent / "eval_results.json"
ROWS = CHUNKS.parent / "eval_rows.jsonl"  # per-question checkpoint for score()
PER_CORPUS = 60
PER_CALL = 10  # chunks per generation call -> 12 chat calls in total

GEN_PROMPT = """Below are {n} excerpts from the {corpus} documentation, each with an id.
For EACH excerpt write one question a developer might really type into a docs search box, answered by that excerpt.
- Phrase it the way a user with a problem would, in your own words: do NOT copy distinctive phrases or headings from the excerpt.
- Also give "quote": a short span (5-20 words) copied EXACTLY, character for character, from the excerpt, that answers the question.
- If an excerpt cannot support a good question (link list, boilerplate), return an empty question for it.
Return JSON: {{"items": [{{"id": ..., "question": ..., "quote": ...}}, ...]}}

{excerpts}"""


def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def is_hit(chunk, q):
    return chunk["url"] == q["url"] and norm(q["quote"]) in norm(chunk["text"])


def generate():
    """Tops up to PER_CORPUS questions per corpus; existing questions are kept, their chunks skipped."""
    existing = [json.loads(line) for line in QUESTIONS.open(encoding="utf-8")] if QUESTIONS.exists() else []
    used = {q["source_id"] for q in existing}
    rng = random.Random(7 + len(existing))
    co = cohere.ClientV2()
    by_corpus = {c: [q for q in existing if q["corpus"] == c] for c in ("kubernetes", "langchain")}
    for corpus, got in by_corpus.items():  # `got` is the live list inside by_corpus
        # Prose-heavy chunks only: link lists and pure code make poor questions.
        pool = [c for c in load_chunks() if c["corpus"] == corpus and len(c["text"]) > 500
                and c["text"].count("```") <= 2 and c["text"].count("](") < 6 and c["id"] not in used]
        sample = rng.sample(pool, min(len(pool), max(0, PER_CORPUS - len(got)) * 2))  # 2x to cover rejects
        for i in range(0, len(sample), PER_CALL):
            if len(got) >= PER_CORPUS:
                break
            batch = {c["id"]: c for c in sample[i:i + PER_CALL]}
            excerpts = "\n\n".join(f"<excerpt id=\"{k}\">\n{c['text']}\n</excerpt>" for k, c in batch.items())
            res = with_retry(co.chat, model=CHAT_MODEL, response_format={"type": "json_object"},
                             messages=[{"role": "user", "content": GEN_PROMPT.format(
                                 n=len(batch), corpus=corpus, excerpts=excerpts)}])
            try:
                items = json.loads(res.message.content[0].text).get("items", [])
            except json.JSONDecodeError:  # e.g. a cut-off reply: skip the batch, a re-run tops up
                print(f"{corpus}: skipped a batch with invalid JSON")
                continue
            for item in items:
                c = batch.get(item.get("id"))
                q, quote = (item.get("question") or "").strip(), (item.get("quote") or "").strip()
                # Validation: the quote must really be in the source chunk, else the label is useless.
                if c and q and len(quote) > 15 and norm(quote) in norm(c["text"]):
                    got.append({"corpus": corpus, "question": q, "url": c["url"], "quote": quote,
                                "source_id": c["id"]})
            print(f"{corpus}: {len(got)} questions")
            save_questions(by_corpus)  # after every batch: a crash keeps what was paid for
    save_questions(by_corpus)


def save_questions(by_corpus):
    tmp = QUESTIONS.with_suffix(".tmp")  # write then swap: a kill mid-write never empties the real file
    with tmp.open("w", encoding="utf-8") as f:
        for qs in by_corpus.values():
            for q in qs[:PER_CORPUS]:
                f.write(json.dumps(q, ensure_ascii=False) + "\n")
    os.replace(tmp, QUESTIONS)


def score():
    """Resumable: each scored question is appended to ROWS at once, and a re-run skips those already
    scored, so a crash never re-spends rerank calls. Delete ROWS to force a full re-score."""
    qs = [json.loads(line) for line in QUESTIONS.open(encoding="utf-8")]
    done = {}
    if ROWS.exists():
        done = {(r["corpus"], r["question"]): r for r in map(json.loads, ROWS.open(encoding="utf-8"))}
    todo = [q for q in qs if (q["corpus"], q["question"]) not in done]
    print(f"{len(qs) - len(todo)} already scored, {len(todo)} to go")
    QUERY_VECS.update(zip([q["question"] for q in todo],
                          [v for i in range(0, len(todo), 96)
                           for v in embed([q["question"] for q in todo[i:i + 96]], "search_query")]))
    chunks = {c["id"]: c for c in load_chunks()}
    with ROWS.open("a", encoding="utf-8") as f:
        for n, q in enumerate(todo, 1):
            row = {**q, "ranks": {}, "retrieved": {}}
            for mode in MODES:
                ids = search(q["question"], q["corpus"], mode)
                row["retrieved"][mode] = ids
                row["ranks"][mode] = next((r for r, i in enumerate(ids, 1) if is_hit(chunks[i], q)), None)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            done[(q["corpus"], q["question"])] = row
            print(f"{n}/{len(todo)} {row['ranks']}")
            time.sleep(6.5)  # rerank trial limit: 10 calls/min
    rows = [done[(q["corpus"], q["question"])] for q in qs]  # only questions still in the set

    summary = {}
    for corpus in ("kubernetes", "langchain", "all"):
        sub = [r for r in rows if corpus in ("all", r["corpus"])]
        if not sub:
            continue
        summary[corpus] = {m: {"recall@5": sum(r["ranks"][m] is not None for r in sub) / len(sub),
                               "mrr@5": sum(1 / r["ranks"][m] for r in sub if r["ranks"][m]) / len(sub)}
                           for m in MODES} | {"n": len(sub)}
    RESULTS.write_text(json.dumps({"summary": summary, "questions": rows}, indent=1, ensure_ascii=False),
                       encoding="utf-8")
    for corpus, s in summary.items():
        print(f"\n{corpus} (n={s['n']})")
        for m in MODES:
            print(f"  {m:14} recall@5 {s[m]['recall@5']:.2f}  MRR@5 {s[m]['mrr@5']:.2f}")


if __name__ == "__main__":
    {"gen": generate, "score": score}[sys.argv[1]]()
