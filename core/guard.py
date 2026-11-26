"""SQL safety guard.

LLM-generated SQL is untrusted input. Before anything touches the database we:
  1. parse it with sqlglot (no regex tricks),
  2. require exactly ONE statement whose root is a SELECT / set operation,
  3. reject any write/DDL/admin node anywhere in the tree (including inside CTEs),
  4. reject dangerous functions (pg_sleep, pg_read_file, dblink, ...),
  5. allow only tables that exist in the introspected schema (blocks pg_catalog etc.),
  6. force a row LIMIT.
This is layer 1 of 3. Layer 2 is a read-only transaction + timeout, layer 3 is a
read-only database role (see db/init_readonly.sql).
"""
from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError


class UnsafeSQLError(ValueError):
    """Raised when generated SQL violates a safety rule."""


def _types(*names: str) -> tuple[type, ...]:
    # getattr keeps this working across sqlglot versions that rename nodes
    return tuple(getattr(exp, n) for n in names if hasattr(exp, n))


FORBIDDEN_NODES = _types(
    "Insert", "Update", "Delete", "Drop", "Create", "Alter", "AlterTable",
    "Command", "Merge", "TruncateTable", "Copy", "Set", "Use", "Into",
    "Grant", "Pragma", "Transaction", "Commit", "Rollback", "Analyze",
)
ALLOWED_ROOTS = _types("Select", "Union", "Intersect", "Except", "Subquery")
BLOCKED_FUNCTION_PREFIXES = (
    "pg_", "lo_", "dblink", "set_config", "query_to_xml",
    "load_extension", "readfile", "writefile", "txid_",
)


def validate_sql(
    sql: str,
    allowed_tables: set[str] | list[str],
    dialect: str = "postgres",
    max_rows: int = 500,
    schema: str | None = None,
) -> str:
    """Return a safe, LIMIT-capped version of `sql` or raise UnsafeSQLError."""
    if not sql or not sql.strip():
        raise UnsafeSQLError("Empty query.")

    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except ParseError as e:
        raise UnsafeSQLError(f"Could not parse SQL: {e}") from e

    if len(statements) != 1:
        raise UnsafeSQLError("Exactly one SQL statement is allowed.")
    tree = statements[0]

    if not isinstance(tree, ALLOWED_ROOTS):
        raise UnsafeSQLError("Only SELECT queries are allowed.")

    for node in tree.walk():
        node = node[0] if isinstance(node, tuple) else node
        if isinstance(node, FORBIDDEN_NODES):
            raise UnsafeSQLError(f"Forbidden operation: {type(node).__name__.upper()}.")

    for fn in tree.find_all(exp.Func):
        name = fn.name if isinstance(fn, exp.Anonymous) else fn.sql_name()
        if name.lower().startswith(BLOCKED_FUNCTION_PREFIXES):
            raise UnsafeSQLError(f"Function not allowed: {name}.")

    allowed = {t.lower() for t in allowed_tables}
    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    ok_schemas = {(schema or "public").lower(), "main"}
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if not name:  # table-valued function like generate_series(...)
            continue
        if name in cte_names and not table.db:
            continue
        if table.db and table.db.lower() not in ok_schemas:
            raise UnsafeSQLError(f"Schema not allowed: {table.db}.")
        if name not in allowed:
            raise UnsafeSQLError(f"Unknown or disallowed table: {table.name}.")

    limit = tree.args.get("limit")
    within_cap = False
    if limit is not None:
        lit = limit.args.get("expression")
        within_cap = isinstance(lit, exp.Literal) and lit.is_int and int(lit.this) <= max_rows
    if not within_cap:
        tree = tree.limit(max_rows, copy=False)

    return tree.sql(dialect=dialect)
