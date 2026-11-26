"""Execution-accuracy scoring: do two result sets contain the same data?

Rules (documented so results are interpretable):
  * column NAMES are ignored; column ORDER is ignored,
  * the prediction may contain EXTRA columns (e.g. name next to id),
  * numbers are compared after rounding to 2 decimals; dates compare as YYYY-MM-DD,
  * strings compare case-insensitively after stripping,
  * row order matters only when `ordered=True` (question explicitly asks for an order),
  * row counts must match exactly.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from decimal import Decimal

import pandas as pd

MAX_ASSIGNMENTS = 20_000


def _norm(v):
    try:
        if v is None or pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float, Decimal)):
        f = float(v)
        return None if math.isnan(f) else round(f, 2)
    if hasattr(v, "isoformat"):
        return v.isoformat()[:10]
    return str(v).strip().lower()


def _columns(df: pd.DataFrame) -> list[list]:
    return [[_norm(v) for v in df.iloc[:, i].tolist()] for i in range(df.shape[1])]


def results_match(gold: pd.DataFrame, pred: pd.DataFrame, ordered: bool = False) -> bool:
    if gold is None or pred is None or len(gold) != len(pred):
        return False
    if len(gold) == 0:
        return True
    g, p = _columns(gold), _columns(pred)
    canon = (lambda col: col) if ordered else (lambda col: sorted(col, key=repr))
    cands = [[j for j, pc in enumerate(p) if canon(pc) == canon(gc)] for gc in g]
    if any(not c for c in cands):
        return False
    g_rows = list(zip(*g))
    for assign in itertools.islice(itertools.product(*cands), MAX_ASSIGNMENTS):
        if len(set(assign)) != len(assign):
            continue
        p_rows = list(zip(*[p[j] for j in assign]))
        if (p_rows == g_rows) if ordered else (Counter(p_rows) == Counter(g_rows)):
            return True
    return False
