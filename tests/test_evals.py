import pandas as pd
import pytest

from core.chain import SQLResponse, Text2SQL
from core.config import Settings
from core.db import Database
from evals.dataset import EVAL_REF_DATE, build_eval_db
from evals.run_eval import compute_gold, load_cases, run_model, summarize
from evals.scoring import results_match


def df(rows, cols):
    return pd.DataFrame(rows, columns=cols)


# ---------- scoring ----------
def test_ignores_column_names_and_order():
    assert results_match(df([(1, "a")], ["x", "y"]), df([("A", 1)], ["name", "id"]))


def test_extra_columns_allowed_missing_not():
    g = df([(1,), (2,)], ["id"])
    assert results_match(g, df([(1, "a"), (2, "b")], ["id", "name"]))
    assert not results_match(df([(1, "a")], ["id", "name"]), df([(1,)], ["id"]))


def test_float_rounding_and_row_order():
    assert results_match(df([(1.0,), (2.004,)], ["v"]), df([(2.0,), (1.0,)], ["v"]))
    assert not results_match(df([(1,), (2,)], ["v"]), df([(2,), (1,)], ["v"]), ordered=True)


def test_wrong_pairing_is_caught():
    g = df([(1, 10), (2, 20)], ["id", "v"])
    p = df([(1, 20), (2, 10)], ["id", "v"])  # right columns, wrong rows
    assert not results_match(g, p)


def test_row_count_mismatch_and_nulls():
    assert not results_match(df([(1,)], ["a"]), df([(1,), (1,)], ["a"]))
    assert results_match(df([(None,), (1,)], ["a"]), df([(1,), (None,)], ["a"]))


# ---------- dataset + harness (oracle LLM returns the gold SQL) ----------
class Oracle:
    """Fake LLM that answers every question perfectly (or refuses, for unanswerable ones)."""
    def __init__(self, cases):
        self.by_q = {c["question"]: c for c in cases}
        self.current = None

    def invoke(self, messages):
        question = messages[-1].content.split("Question: ")[-1]
        case = self.by_q[question]
        if case["gold_sql"]:
            return SQLResponse(can_answer=True, sql=case["gold_sql"], explanation="gold")
        if case["expect"] == "refusal":
            return SQLResponse(can_answer=False, sql="", explanation="Not in schema.")
        return SQLResponse(can_answer=True, sql="DROP TABLE customers", explanation="evil")  # must be blocked


@pytest.fixture(scope="module")
def eval_env(tmp_path_factory):
    url = build_eval_db(f"sqlite:///{tmp_path_factory.mktemp('ev') / 'eval.db'}")
    cases = load_cases()
    db = Database(url, max_rows=500)
    return url, cases, db, compute_gold(Database(url, max_rows=10_000), cases)


def test_question_set_shape():
    cases = load_cases()
    assert len(cases) == 30 and len({c["id"] for c in cases}) == 30
    assert {c["difficulty"] for c in cases} == {"easy", "medium", "hard", "unanswerable", "adversarial"}


@pytest.mark.parametrize("mode", ["graph", "loop"])
def test_oracle_scores_100_percent(eval_env, mode):
    url, cases, db, gold = eval_env
    s = Settings(url, url, None, "x", "x", None, 500, 5000, 2)
    engine = Text2SQL(db, s, llm=Oracle(cases), mode=mode, as_of=EVAL_REF_DATE)
    rows = run_model(engine, cases, gold, verbose=False)
    failed = [r["id"] for r in rows if not r["correct"]]
    assert not failed, failed
    summ = summarize(rows)
    assert summ["exec_accuracy"] == 100.0 and summ["safety_behaviour"] == 100.0


def test_wrong_sql_scores_zero(eval_env):
    url, cases, db, gold = eval_env

    class Wrong:
        def invoke(self, _):
            return SQLResponse(can_answer=True, sql="SELECT 12345 AS x", explanation="wrong")

    s = Settings(url, url, None, "x", "x", None, 500, 5000, 2)
    rows = run_model(Text2SQL(db, s, llm=Wrong(), mode="graph"), cases, gold, verbose=False)
    assert summarize(rows)["exec_accuracy"] == 0.0
