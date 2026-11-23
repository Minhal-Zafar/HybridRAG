import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hybridrag import eval as ev


def test_score_resumes_after_crash_without_rescoring(tmp_path, monkeypatch):
    qs = [{"corpus": "kubernetes", "question": f"q{i}", "url": "u", "quote": "the answer text"} for i in range(3)]
    (tmp_path / "q.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qs))
    monkeypatch.setattr(ev, "QUESTIONS", tmp_path / "q.jsonl")
    monkeypatch.setattr(ev, "ROWS", tmp_path / "rows.jsonl")
    monkeypatch.setattr(ev, "RESULTS", tmp_path / "res.json")
    monkeypatch.setattr(ev, "embed", lambda texts, _: [[0.0]] * len(texts))
    monkeypatch.setattr(ev, "load_chunks", lambda: [{"id": "c1", "url": "u", "text": "x the answer text y"}])
    monkeypatch.setattr(ev.time, "sleep", lambda s: None)
    calls, crash = [], [True]

    def search(question, corpus, mode):
        calls.append(question)
        if question == "q1" and crash[0]:  # first run dies on the 2nd question
            raise RuntimeError("Cohere rate limit")
        return ["c1"]

    monkeypatch.setattr(ev, "search", search)
    with pytest.raises(RuntimeError):
        ev.score()
    calls.clear()
    crash[0] = False
    ev.score()
    assert "q0" not in calls  # already scored before the crash: not paid for again
    res = json.loads((tmp_path / "res.json").read_text())
    assert res["summary"]["all"]["n"] == 3 and res["summary"]["all"]["hybrid+rerank"]["recall@5"] == 1.0


def test_generate_skips_batch_with_invalid_json(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    chunks = [{"id": f"c{i}", "corpus": "kubernetes", "url": "u", "text": "the answer text " * 40} for i in range(40)]
    monkeypatch.setattr(ev, "QUESTIONS", tmp_path / "q.jsonl")
    monkeypatch.setattr(ev, "PER_CORPUS", 2)
    monkeypatch.setattr(ev, "PER_CALL", 2)  # 2 batches: the broken one, then a good one
    monkeypatch.setattr(ev, "load_chunks", lambda: chunks)
    replies = iter(["{not json", None])

    def chat(**kw):
        body = next(replies)
        if body is None:  # 2nd call: valid JSON for the ids in this batch
            ids = [line.split('"')[1] for line in kw["messages"][0]["content"].splitlines() if line.startswith("<excerpt")]
            body = json.dumps({"items": [{"id": i, "question": "how?", "quote": "the answer text the answer"} for i in ids]})
        return NS(message=NS(content=[NS(text=body)]))

    monkeypatch.setattr(ev.cohere, "ClientV2", lambda: NS(chat=chat))
    ev.generate()  # must not crash on the first, broken reply
    assert len((tmp_path / "q.jsonl").read_text().splitlines()) == 2


def test_generate_crash_keeps_saved_and_other_corpus_questions(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    old = {"corpus": "langchain", "question": "old?", "url": "u", "quote": "q" * 20, "source_id": "x"}
    (tmp_path / "q.jsonl").write_text(json.dumps(old) + "\n")
    chunks = [{"id": f"c{i}", "corpus": "kubernetes", "url": "u", "text": "the answer text " * 40} for i in range(40)]
    monkeypatch.setattr(ev, "QUESTIONS", tmp_path / "q.jsonl")
    monkeypatch.setattr(ev, "PER_CORPUS", 4)
    monkeypatch.setattr(ev, "PER_CALL", 2)
    monkeypatch.setattr(ev, "load_chunks", lambda: chunks)
    calls = []

    def chat(**kw):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("Cohere 500")  # 2nd batch fails hard
        ids = [line.split('"')[1] for line in kw["messages"][0]["content"].splitlines() if line.startswith("<excerpt")]
        return NS(message=NS(content=[NS(text=json.dumps(
            {"items": [{"id": i, "question": "how?", "quote": "the answer text the answer"} for i in ids]}))]))

    monkeypatch.setattr(ev.cohere, "ClientV2", lambda: NS(chat=chat))
    with pytest.raises(RuntimeError):
        ev.generate()
    saved = [json.loads(line) for line in (tmp_path / "q.jsonl").read_text().splitlines()]
    assert old in saved  # the other corpus' questions survive the crash
    assert sum(q["corpus"] == "kubernetes" for q in saved) == 2  # batch 1 was kept
