"""Build the static showcase data: 15 example answers per corpus + the eval summary -> docs/data/.

Answers reuse the eval's hybrid+rerank top-5 chunks, so each costs one Command A call (no new
embed/rerank calls). Resumable: finished answers are checkpointed and skipped on a re-run.
"""
import json
import random

from hybridrag.eval import RESULTS
from hybridrag.rag import MODES, answer, by_id
from hybridrag.retrieve import CHUNKS

DOCS_DATA = CHUNKS.parents[1] / "docs" / "data"
CHECKPOINT = CHUNKS.parent / "showcase_answers.jsonl"
PER_CORPUS = 15


def pick(questions):
    """Favour questions where the modes disagree (they show what each retriever does), plus misses."""
    rng = random.Random(11)
    out = []
    for corpus in ("kubernetes", "langchain"):
        qs = [q for q in questions if q["corpus"] == corpus]
        disagree = [q for q in qs if len({q["ranks"][m] for m in MODES}) > 1]
        rest = [q for q in qs if q not in disagree]
        rng.shuffle(disagree), rng.shuffle(rest)
        out += (disagree + rest)[:PER_CORPUS]
    return out


def main():
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    chosen = pick(results["questions"])
    done = {}
    if CHECKPOINT.exists():
        done = {a["question"]: a for a in map(json.loads, CHECKPOINT.open(encoding="utf-8"))}
    with CHECKPOINT.open("a", encoding="utf-8") as f:
        for n, q in enumerate(chosen, 1):
            if q["question"] not in done:
                a = answer(q["question"], q["corpus"], ids=q["retrieved"]["hybrid+rerank"])
                f.write(json.dumps(a, ensure_ascii=False) + "\n")
                f.flush()
                done[q["question"]] = a
            print(f"{n}/{len(chosen)} uncited={len(done[q['question']]['uncited'])}")

    chunk_ids = {i for q in chosen for ids in q["retrieved"].values() for i in ids}
    chunk_ids |= {q["source_id"] for q in chosen}  # the map circles the correct chunk
    examples = [{**{k: q[k] for k in ("corpus", "question", "url", "quote", "source_id", "ranks", "retrieved")},
                 **{k: done[q["question"]][k] for k in ("answer", "citations", "uncited")}} for q in chosen]
    DOCS_DATA.mkdir(parents=True, exist_ok=True)
    (DOCS_DATA / "showcase.json").write_text(json.dumps({
        "summary": results["summary"],
        "examples": examples,
        # rank of the correct chunk per mode for all eval questions (rank-distribution chart)
        "ranks": [{"corpus": q["corpus"], **q["ranks"]} for q in results["questions"]],
        "chunks": {i: {k: by_id()[i][k] for k in ("title", "section", "url", "text")} for i in sorted(chunk_ids)},
    }, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(examples)} examples, {len(chunk_ids)} chunks")


if __name__ == "__main__":
    main()
