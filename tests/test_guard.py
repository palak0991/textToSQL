import pytest

from core.guard import UnsafeSQLError, validate_sql

TABLES = {"customers", "orders", "order_items", "products"}


def v(sql, **kw):
    return validate_sql(sql, TABLES, dialect="postgres", max_rows=100, **kw)


def test_simple_select_gets_limit():
    out = v("SELECT * FROM customers")
    assert "LIMIT 100" in out.upper()


def test_large_limit_is_capped():
    assert "LIMIT 100" in v("SELECT * FROM customers LIMIT 100000").upper()


def test_small_limit_kept():
    assert "LIMIT 5" in v("SELECT * FROM customers LIMIT 5").upper()


def test_cte_and_join_ok():
    sql = """WITH t AS (SELECT customer_id, COUNT(*) c FROM orders GROUP BY 1)
             SELECT c.name, t.c FROM customers c JOIN t ON t.customer_id = c.id"""
    assert "WITH" in v(sql).upper()


def test_cast_and_like_ok():
    v("SELECT order_date::date FROM orders WHERE status LIKE '%ship%'")


@pytest.mark.parametrize("sql", [
    "DELETE FROM customers",
    "UPDATE customers SET name = 'x'",
    "INSERT INTO customers (id) VALUES (1)",
    "DROP TABLE customers",
    "TRUNCATE customers",
    "CREATE TABLE x (id int)",
    "ALTER TABLE customers ADD COLUMN x int",
    "SELECT 1; DROP TABLE customers",
    "SELECT * INTO backup FROM customers",
    "WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d",
    "SELECT pg_sleep(30)",
    "SELECT pg_read_file('/etc/passwd')",
    "SELECT * FROM pg_catalog.pg_tables",
    "SELECT * FROM information_schema.tables",
    "SELECT * FROM secret_table",
    "SET ROLE postgres",
    "COPY customers TO '/tmp/x'",
    "",
])
def test_blocked(sql):
    with pytest.raises(UnsafeSQLError):
        v(sql)
