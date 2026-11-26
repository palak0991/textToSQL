import pytest

from core.chain import SQLResponse, Text2SQL
from core.config import Settings
from core.db import Database
from seed import seed


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def invoke(self, _messages):
        self.calls += 1
        return self.responses.pop(0)


@pytest.fixture(params=["graph", "loop"])
def mode(request):
    return request.param


@pytest.fixture()
def db(tmp_path):
    url = f"sqlite:///{tmp_path/'t.db'}"
    seed(url, n_customers=30, n_orders=100)
    return Database(url, max_rows=50)


def settings():
    return Settings("x", "x", None, "anthropic", "m", None, 50, 5000, 2)


def test_schema_has_fks_and_values(db):
    s = db.describe_schema()
    assert "Table orders" in s and "FK: (customer_id)" in s
    assert "cancelled" in s  # categorical sample values surfaced to the LLM


def test_happy_path(db, mode):
    llm = FakeLLM([SQLResponse(can_answer=True, sql="SELECT status, COUNT(*) AS n FROM orders GROUP BY status",
                               explanation="Orders per status.")])
    r = Text2SQL(db, settings(), llm=llm, mode=mode).ask("orders by status?")
    assert r.status == "ok" and len(r.df) >= 2 and "LIMIT" in r.sql.upper()


def test_self_correction(db, mode):
    llm = FakeLLM([
        SQLResponse(can_answer=True, sql="SELECT nonexistent FROM customers", explanation="bad"),
        SQLResponse(can_answer=True, sql="SELECT COUNT(*) AS n FROM customers", explanation="good"),
    ])
    r = Text2SQL(db, settings(), llm=llm, mode=mode).ask("how many customers?")
    assert r.status == "ok" and r.attempts == 2 and llm.calls == 2


def test_write_is_blocked_and_not_retried(db, mode):
    llm = FakeLLM([SQLResponse(can_answer=True, sql="DELETE FROM customers", explanation="oops")])
    r = Text2SQL(db, settings(), llm=llm, mode=mode).ask("delete everyone")
    assert r.status == "blocked" and llm.calls == 1
    assert len(db.run_query("SELECT * FROM customers")) == 30


def test_db_layer_is_read_only_even_without_guard(db):
    with pytest.raises(Exception):
        db.run_query("DELETE FROM customers")


def test_refusal(db, mode):
    llm = FakeLLM([SQLResponse(can_answer=False, sql="", explanation="No salary data.")])
    assert Text2SQL(db, settings(), llm=llm, mode=mode).ask("avg salary?").status == "refused"


def test_graph_trace_shows_repair_path(db):
    llm = FakeLLM([
        SQLResponse(can_answer=True, sql="SELECT nonexistent FROM customers", explanation="bad"),
        SQLResponse(can_answer=True, sql="SELECT COUNT(*) AS n FROM customers", explanation="good"),
    ])
    r = Text2SQL(db, settings(), llm=llm, mode="graph").ask("how many customers?")
    assert r.trace == ["retrieve", "generate", "validate", "execute", "repair", "generate", "validate", "execute"]


def test_graph_gives_up_after_max_retries(db):
    bad = SQLResponse(can_answer=True, sql="SELECT nope FROM customers", explanation="bad")
    llm = FakeLLM([bad, bad, bad])  # 1 try + 2 retries
    r = Text2SQL(db, settings(), llm=llm, mode="graph").ask("x")
    assert r.status == "error" and r.attempts == 3 and llm.calls == 3


def test_graph_handles_unparseable_llm_output(db):
    ok = SQLResponse(can_answer=True, sql="SELECT COUNT(*) AS n FROM customers", explanation="ok")
    llm = FakeLLM([None, ok])
    r = Text2SQL(db, settings(), llm=llm, mode="graph").ask("how many?")
    assert r.status == "ok" and r.attempts == 2


def test_graph_mermaid_exports(db):
    m = Text2SQL(db, settings(), llm=FakeLLM([]), mode="graph").graph_mermaid()
    assert "retrieve" in m and "generate" in m and "repair" in m
