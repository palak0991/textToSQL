"""Deterministic evaluation database: same rows on every machine, every run."""
import datetime as dt
import os

from seed import seed

EVAL_REF_DATE = dt.date(2025, 12, 31)  # the model is told this is "today" during evals
DEFAULT_EVAL_URL = "sqlite:///evals/eval.db"


def build_eval_db(url: str = DEFAULT_EVAL_URL) -> str:
    if url.startswith("sqlite:///"):
        path = url.replace("sqlite:///", "", 1)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if os.path.exists(path):
            os.remove(path)
    seed(url, today=EVAL_REF_DATE)
    return url
