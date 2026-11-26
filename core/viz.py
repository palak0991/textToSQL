from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import pandas as pd


@dataclass
class ChartSpec:
    kind: str  # "line" | "bar"
    data: pd.DataFrame  # index = x axis, columns = numeric series


def suggest_chart(df: pd.DataFrame) -> ChartSpec | None:
    """Heuristic: one label/date column + >=1 numeric columns, 2-60 rows -> chart."""
    if df is None or df.empty or df.shape[1] < 2 or not (2 <= len(df) <= 60):
        return None
    df = df.copy()
    is_time = False
    for c in df.columns:
        s = df[c].dropna()
        if df[c].dtype == object and not s.empty and isinstance(s.iloc[0], (dt.date, dt.datetime)):
            df[c] = pd.to_datetime(df[c])
    numeric = [c for c in df.columns
               if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    others = [c for c in df.columns if c not in numeric]
    if len(others) != 1 or not numeric:
        return None
    x = others[0]
    is_time = pd.api.types.is_datetime64_any_dtype(df[x])
    return ChartSpec("line" if is_time else "bar", df.set_index(x)[numeric])
