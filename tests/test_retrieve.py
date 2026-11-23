import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hybridrag.retrieve import bm25_search, rrf, tokens


def test_tokens_keep_identifiers_whole_and_split():
    t = tokens("Set spec.replicas with kubectl --dry-run")
    assert "spec.replicas" in t and "replicas" in t and "dry-run" in t and "dry" in t


def test_rrf_rewards_agreement():
    # "b" is 2nd in both lists, so it beats "a" and "c" which each top only one list.
    assert rrf(["a", "b", "x"], ["c", "b", "y"])[0] == "b"
    assert set(rrf(["a"], ["c"])) == {"a", "c"}


def test_bm25_finds_exact_term():
    hits = bm25_search("PodDisruptionBudget minAvailable", "kubernetes", k=5)
    assert hits[0].startswith("kub:tasks/run-application/configure-pdb"), hits


def test_uncited_sentences_flags_only_unsupported_claims():
    from hybridrag.rag import uncited_sentences
    text = "Pods are the smallest unit in Kubernetes. Bananas are a good source of potassium."
    cites = [{"start": 0, "end": 10, "text": "Pods are", "sources": ["x"]}]
    assert uncited_sentences(text, cites) == ["Bananas are a good source of potassium."]


def test_eval_hit_needs_same_page_and_quote():
    from hybridrag.eval import is_hit
    q = {"url": "u1", "quote": "minAvailable  is the\nnumber"}
    assert is_hit({"url": "u1", "text": "x MinAvailable is the number y"}, q)
    assert not is_hit({"url": "u2", "text": "minAvailable is the number"}, q)


def test_uncited_ignores_sentences_inside_code():
    from hybridrag.rag import uncited_sentences
    text = 'Set a timeout on the node.\n\n```python\n# Simple cap. It stops long runs here.\nadd_node("m", f, timeout=60)\n```'
    assert uncited_sentences(text, [{"start": 0, "end": 25}]) == []
