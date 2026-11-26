import dataclasses
import json
import re
import shutil

import numpy as np
import pytest

from core.chain import SQLResponse, Text2SQL
from core.config import Settings
from core.db import Database
from core.guard import validate_sql
from core.rag import (KNOWLEDGE_DIR, Retriever, TfidfEmbedder, build_retriever,
                      load_glossary, load_items)
from evals.dataset import build_eval_db
from evals.run_eval import load_cases


def settings(**kw):
    s = Settings("x", "x", None, "anthropic", "m", None, 50, 5000, 2)
    return dataclasses.replace(s, **kw)


# ---------------- retrieval quality (local TF-IDF) ----------------
@pytest.fixture(scope="module")
def retriever():
    return Retriever(TfidfEmbedder())


def terms(out):
    return [g["term"] for g in out["glossary"]]


def test_glossary_retrieval(retriever):
    assert terms(retriever.retrieve("Top 5 customers by total spend"))[0] == "top customers"
    assert "revenue" in terms(retriever.retrieve("Monthly revenue per category"))
    assert terms(retriever.retrieve("Which category has the highest cancellation rate?"))[0] == "cancellation rate"
    assert terms(retriever.retrieve("what is the average order value?"))[0] == "average order value"


def test_example_retrieval(retriever):
    ex = retriever.retrieve("How many customers signed up per country?")["examples"]
    assert "signed up" in ex[0]["question"].lower()
    ex = retriever.retrieve("show me the latest orders with customer names")["examples"]
    assert "recent orders" in ex[0]["question"].lower()


def test_irrelevant_question_retrieves_nothing(retriever):
    out = retriever.retrieve("what's the weather in paris")
    assert out["examples"] == [] and out["glossary"] == []


# ---------------- dense path, caching, fallbacks (fake embedder, no network) ----------------
class FakeDense:
    name = "fake:dense"

    def __init__(self, fail_docs=False, fail_query=False):
        self.fail_docs, self.fail_query, self.doc_calls = fail_docs, fail_query, 0

    def _vec(self, text):
        v = np.zeros(64)
        for w in re.findall(r"[a-z]+", text.lower()):
            v[hash(w) % 64] += 1
        return v / (np.linalg.norm(v) or 1)

    def embed_documents(self, texts):
        self.doc_calls += 1
        if self.fail_docs:
            raise ConnectionError("no network")
        return np.array([self._vec(t) for t in texts])

    def embed_query(self, text):
        if self.fail_query:
            raise TimeoutError("rate limited")
        return self._vec(text)


def test_dense_embeddings_are_cached_on_disk(tmp_path):
    for f in ("glossary.json", "examples.json"):
        shutil.copy(KNOWLEDGE_DIR / f, tmp_path / f)
    e1 = FakeDense()
    r = Retriever(e1, tmp_path)
    assert e1.doc_calls == 1 and r.backend == "fake:dense" and list((tmp_path / ".cache").glob("emb-*.npy"))
    e2 = FakeDense()
    Retriever(e2, tmp_path)
    assert e2.doc_calls == 0  # second start reads the cache, no API call


@pytest.fixture()
def kdir(tmp_path):
    for f in ("glossary.json", "examples.json"):
        shutil.copy(KNOWLEDGE_DIR / f, tmp_path / f)
    return tmp_path


def test_falls_back_when_corpus_embedding_fails(kdir):
    r = Retriever(FakeDense(fail_docs=True), kdir)
    assert r.backend == "local-tfidf" and "ConnectionError" in r.fallback_reason
    assert r.retrieve("revenue by category")["glossary"]


def test_falls_back_when_query_embedding_fails(kdir):
    r = Retriever(FakeDense(fail_query=True), kdir)
    out = r.retrieve("revenue by category")
    assert out["backend"] == "local-tfidf (fallback)" and out["glossary"]


def test_unknown_provider_falls_back_to_local(kdir):
    r = build_retriever(settings(embedding_provider="anthropic"), knowledge_dir=kdir)
    assert r.backend == "local-tfidf" and "embeddings" in r.fallback_reason.lower()


# ---------------- feedback loop ----------------
def test_add_example_persists_and_is_retrievable(tmp_path):
    for f in ("glossary.json", "examples.json"):
        shutil.copy(KNOWLEDGE_DIR / f, tmp_path / f)
    r = Retriever(TfidfEmbedder(), tmp_path)
    q = "How many products cost more than 100 dollars?"
    assert not any(e["question"] == q for e in r.retrieve(q)["examples"])
    r.add_example(q, "SELECT COUNT(*) FROM products WHERE price > 100;")
    top = r.retrieve(q)["examples"][0]
    assert top["question"] == q and top["source"] == "user" and not top["sql"].endswith(";")
    r.add_example(q.lower(), "SELECT 1")  # same question again replaces, not duplicates
    assert len(json.loads((tmp_path / "user_examples.json").read_text())) == 1
    with pytest.raises(ValueError):
        r.add_example("", "SELECT 1")


def test_user_examples_can_be_excluded(tmp_path):
    for f in ("glossary.json", "examples.json"):
        shutil.copy(KNOWLEDGE_DIR / f, tmp_path / f)
    (tmp_path / "user_examples.json").write_text(json.dumps([{"question": "q", "sql": "SELECT 1"}]))
    assert any(i.id.startswith("u:") for i in load_items(tmp_path, True))
    assert not any(i.id.startswith("u:") for i in load_items(tmp_path, False))


# ---------------- knowledge base quality ----------------
@pytest.fixture(scope="module")
def eval_db(tmp_path_factory):
    return Database(build_eval_db(f"sqlite:///{tmp_path_factory.mktemp('k') / 'k.db'}"), max_rows=10_000)


def test_every_example_sql_passes_guard_and_runs(eval_db):
    examples = json.loads((KNOWLEDGE_DIR / "examples.json").read_text())
    assert len(examples) >= 20
    for e in examples:
        safe = validate_sql(e["sql"], eval_db.table_names(), dialect="sqlite", max_rows=500)
        eval_db.run_query(safe)  # raises if broken


def _tok(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def test_no_eval_leakage_into_example_library():
    """Examples must not be (near-)copies of benchmark questions or gold SQL, or the eval is meaningless."""
    cases = load_cases()
    examples = json.loads((KNOWLEDGE_DIR / "examples.json").read_text())
    norm = lambda s: " ".join(s.lower().split())
    gold = {norm(c["gold_sql"]) for c in cases if c["gold_sql"]}
    for e in examples:
        assert norm(e["sql"]) not in gold, e["question"]
        for c in cases:
            a, b = _tok(e["question"]), _tok(c["question"])
            jaccard = len(a & b) / len(a | b)
            assert jaccard < 0.6, f"too similar: {e['question']!r} ~ {c['question']!r} ({jaccard:.2f})"


def test_glossary_entries_well_formed():
    g = load_glossary()
    assert len(g) >= 6 and all({"term", "definition"} <= set(x) for x in g)


# ---------------- pipeline integration ----------------
class Capture:
    def __init__(self):
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return SQLResponse(can_answer=True, sql="SELECT COUNT(*) AS n FROM customers", explanation="x")


@pytest.fixture()
def db(tmp_path):
    from seed import seed
    url = f"sqlite:///{tmp_path / 't.db'}"
    seed(url, n_customers=20, n_orders=60)
    return Database(url, max_rows=50)


@pytest.mark.parametrize("mode", ["graph", "loop"])
def test_prompt_contains_retrieved_context(db, mode):
    cap = Capture()
    r = Text2SQL(db, settings(), llm=cap, mode=mode).ask("What is the revenue per product category?")
    system = cap.messages[0].content
    assert "BUSINESS DEFINITIONS" in system and "revenue:" in system
    assert "SIMILAR SOLVED QUESTIONS" in system
    assert r.retrieved["backend"] == "local-tfidf" and r.retrieved["glossary"]


def test_graph_trace_and_result_carry_retrieval(db):
    r = Text2SQL(db, settings(), llm=Capture(), mode="graph").ask("orders per month")
    assert r.trace[:2] == ["retrieve", "generate"] and r.raw_sql and r.retrieved["examples"]


def test_rag_off_uses_full_glossary_and_no_examples(db):
    cap = Capture()
    r = Text2SQL(db, settings(rag_enabled=False), llm=cap, mode="graph").ask("How many customers?")
    system = cap.messages[0].content
    assert "SIMILAR SOLVED QUESTIONS" not in system
    assert all(g["term"] in system for g in load_glossary())  # business rules never silently lost
    assert r.retrieved["backend"] == "off"


def test_retrieval_failure_does_not_break_answers(db):
    class Boom:
        def retrieve(self, *a, **k):
            raise RuntimeError("index corrupted")

    r = Text2SQL(db, settings(), llm=Capture(), mode="graph", retriever=Boom()).ask("How many customers?")
    assert r.status == "ok" and r.retrieved["backend"].startswith("error")
