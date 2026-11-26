from __future__ import annotations

from decimal import Decimal

import pandas as pd
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.types import String

SQLGLOT_DIALECTS = {"postgresql": "postgres", "sqlite": "sqlite", "mysql": "mysql"}


class Database:
    def __init__(self, url: str, schema: str | None = None,
                 max_rows: int = 500, statement_timeout_ms: int = 10_000):
        self.engine = create_engine(url, pool_pre_ping=True)
        self.schema = schema
        self.max_rows = max_rows
        self.timeout_ms = statement_timeout_ms
        self.dialect = self.engine.dialect.name
        self.sqlglot_dialect = SQLGLOT_DIALECTS.get(self.dialect, self.dialect)
        self._schema_text: str | None = None

    # ---------- schema introspection ----------
    def table_names(self) -> list[str]:
        return sorted(inspect(self.engine).get_table_names(schema=self.schema))

    def _qualified(self, table: str) -> str:
        q = self.engine.dialect.identifier_preparer.quote
        return f"{q(self.schema)}.{q(table)}" if self.schema else q(table)

    def _sample_values(self, table: str, col: dict) -> str:
        """For short categorical text columns, show the possible values (e.g. status)."""
        if not isinstance(col["type"], String):
            return ""
        q = self.engine.dialect.identifier_preparer.quote
        sql = (f"SELECT DISTINCT {q(col['name'])} FROM {self._qualified(table)} "
               f"WHERE {q(col['name'])} IS NOT NULL LIMIT 8")
        try:
            with self.engine.connect() as conn:
                vals = [str(r[0]) for r in conn.execute(text(sql))]
        except Exception:
            return ""
        if 0 < len(vals) <= 6 and all(len(v) <= 30 for v in vals):
            return f"  [values: {', '.join(vals)}]"
        return ""

    def describe_schema(self) -> str:
        if self._schema_text:
            return self._schema_text
        insp = inspect(self.engine)
        blocks = []
        for table in self.table_names():
            pk = set(insp.get_pk_constraint(table, schema=self.schema)
                     .get("constrained_columns") or [])
            lines = []
            for col in insp.get_columns(table, schema=self.schema):
                pk_flag = " PK" if col["name"] in pk else ""
                lines.append(f"  - {col['name']} ({col['type']}){pk_flag}"
                             f"{self._sample_values(table, col)}")
            for fk in insp.get_foreign_keys(table, schema=self.schema):
                lines.append(f"  FK: ({', '.join(fk['constrained_columns'])}) -> "
                             f"{fk['referred_table']}({', '.join(fk['referred_columns'])})")
            blocks.append(f"Table {table}:\n" + "\n".join(lines))
        self._schema_text = "\n\n".join(blocks)
        return self._schema_text

    # ---------- guarded execution ----------
    def run_query(self, sql: str) -> pd.DataFrame:
        """Run an already-validated SELECT inside a read-only transaction."""
        with self.engine.connect() as conn:
            if self.dialect == "postgresql":
                conn.exec_driver_sql("SET TRANSACTION READ ONLY")
                conn.exec_driver_sql(f"SET LOCAL statement_timeout = {int(self.timeout_ms)}")
            elif self.dialect == "sqlite":
                conn.exec_driver_sql("PRAGMA query_only = ON")
            # escape ':' so SQLAlchemy doesn't treat literals/casts as bind params
            result = conn.execute(text(sql.replace(":", r"\:")))
            rows = result.fetchmany(self.max_rows)
            df = pd.DataFrame(rows, columns=list(result.keys()))
            conn.rollback()
        for c in df.columns:  # Postgres NUMERIC -> Decimal -> float for charts
            s = df[c].dropna()
            if df[c].dtype == object and not s.empty and isinstance(s.iloc[0], Decimal):
                df[c] = df[c].astype(float)
        return df
