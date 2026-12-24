"""Tests for the SQL policy validator (Phase 5)."""

import pytest

from backend.services.sql_validator import MAX_SQL_LENGTH, validate_readonly_sql
from backend.utils.exceptions import UnsafeSQLError


@pytest.mark.parametrize("sql", [
    "SELECT * FROM dataset",
    "SELECT product, SUM(sales) AS total_sales FROM dataset GROUP BY product ORDER BY total_sales DESC LIMIT 5",
    "select count(*) from dataset;",
    "SELECT * FROM dataset WHERE note = 'drop table now'",
    "SELECT * FROM dataset d WHERE d.sales > 10",
])
def test_accepts_safe_select_statements(sql):
    assert validate_readonly_sql(sql)


@pytest.mark.parametrize("sql", [
    "DROP TABLE dataset",
    "DELETE FROM dataset",
    "SELECT * FROM dataset; DROP TABLE dataset",
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM users",
    "SELECT * FROM dataset, other",
    "SELECT * FROM dataset -- comment",
    "SELECT * FROM dataset /* x */",
    "ATTACH 'x.db' AS evil",
    "COPY dataset TO 'out.csv'",
    "SELECT * FROM dataset WHERE x = 'unterminated",
    "SELECT * FROM (SELECT * FROM dataset)",
    "WITH x AS (SELECT 1 FROM dataset) SELECT * FROM x",
    "SELECT * FROM dataset JOIN other ON 1=1",
    "INSTALL httpfs",
])
def test_rejects_unsafe_sql(sql):
    with pytest.raises(UnsafeSQLError):
        validate_readonly_sql(sql)


def test_rejects_empty_query():
    with pytest.raises(UnsafeSQLError, match="empty"):
        validate_readonly_sql("   ")


def test_rejects_overlong_query():
    with pytest.raises(UnsafeSQLError, match="longer than"):
        validate_readonly_sql("SELECT * FROM dataset WHERE " + "a" * MAX_SQL_LENGTH)