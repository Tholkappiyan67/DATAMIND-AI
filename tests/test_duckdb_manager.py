"""Tests for DuckDB execution: correctness, limits and the engine-level lockdown (Phase 5)."""

import duckdb
import pandas as pd
import pytest

from backend.database.duckdb_manager import (
    MAX_RESULT_ROWS,
    create_readonly_connection,
    describe_schema,
    run_readonly_query,
)
from backend.utils.exceptions import SQLExecutionError


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame({"product": ["A", "B", "A"], "sales": [10.0, 20.0, 30.0]})


def test_aggregate_query_matches_hand_calculation(frame):
    result = run_readonly_query(
        frame,
        "SELECT product, SUM(sales) AS total FROM dataset GROUP BY product ORDER BY total DESC",
        timeout_seconds=5,
    )
    assert result.columns == ("product", "total")
    assert result.rows == [["A", 40.0], ["B", 20.0]]
    assert result.truncated is False


def test_unknown_column_gives_clear_error(frame):
    with pytest.raises(SQLExecutionError, match="revenue"):
        run_readonly_query(frame, "SELECT revenue FROM dataset", timeout_seconds=5)


def test_result_size_is_capped():
    big = pd.DataFrame({"n": range(MAX_RESULT_ROWS + 50)})
    result = run_readonly_query(big, "SELECT n FROM dataset", timeout_seconds=5)
    assert result.returned_rows == MAX_RESULT_ROWS
    assert result.truncated is True


def test_schema_lists_columns_and_types(frame):
    schema = describe_schema(frame)
    assert [column["name"] for column in schema] == ["product", "sales"]
    assert schema[1]["type"] == "DOUBLE"


@pytest.mark.parametrize("sql", [
    "SELECT * FROM read_csv('data/uploads/secret.csv')",
    "INSTALL httpfs",
    "LOAD httpfs",
])
def test_engine_blocks_external_access_even_if_validator_is_bypassed(frame, sql):
    # These bypass the validator on purpose, to prove the engine lockdown works alone
    connection = create_readonly_connection(frame)
    try:
        with pytest.raises(duckdb.Error):
            connection.execute(sql)
    finally:
        connection.close()


def test_slow_query_is_interrupted(frame):
    # Bypasses the validator on purpose, to test the timeout alone.
    # If this finishes before 0.5 seconds on your machine, increase the range size.
    slow = "SELECT SUM(x * x) FROM range(3000000000) t(x)"
    with pytest.raises(SQLExecutionError, match="longer than"):
        run_readonly_query(frame, slow, timeout_seconds=0.5)


def test_each_query_sees_only_its_own_data():
    first = pd.DataFrame({"v": [1, 2]})
    second = pd.DataFrame({"v": [100]})
    first_result = run_readonly_query(first, "SELECT SUM(v) AS s FROM dataset", timeout_seconds=5)
    second_result = run_readonly_query(second, "SELECT SUM(v) AS s FROM dataset", timeout_seconds=5)
    assert first_result.rows == [[3]]
    assert second_result.rows == [[100]]