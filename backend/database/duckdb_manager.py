"""Runs validated SQL in a locked-down, per-request, in-memory DuckDB database."""

import json
import threading
from dataclasses import dataclass
from typing import Any

import duckdb
import pandas as pd

from backend.utils.exceptions import SQLExecutionError
from backend.utils.logger import get_logger

logger = get_logger(__name__)

TABLE_NAME = "dataset"
MAX_RESULT_ROWS = 200


@dataclass(frozen=True)
class QueryResult:
    """Output of a read-only query, capped to MAX_RESULT_ROWS."""

    executed_sql: str
    columns: tuple[str, ...]
    rows: list[list[Any]]
    returned_rows: int
    truncated: bool


def create_readonly_connection(frame: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    """Create an in-memory database with external access disabled and one table named dataset."""
    connection = duckdb.connect(
        database=":memory:",
        config={
            "enable_external_access": False,
            "autoinstall_known_extensions": False,
            "autoload_known_extensions": False,
            "lock_configuration": True,
        },
    )
    connection.register(TABLE_NAME, frame)
    return connection


def describe_schema(frame: pd.DataFrame) -> list[dict[str, str]]:
    """Return each column's name and DuckDB type."""
    connection = create_readonly_connection(frame)
    try:
        rows = connection.execute(f"DESCRIBE {TABLE_NAME}").fetchall()
    finally:
        connection.close()
    return [{"name": row[0], "type": row[1]} for row in rows]


def run_readonly_query(
    frame: pd.DataFrame,
    sql: str,
    timeout_seconds: float,
    max_rows: int = MAX_RESULT_ROWS,
) -> QueryResult:
    """Execute a validated query with a time limit and a result cap.

    Raises:
        SQLExecutionError: On SQL errors, unknown columns, or timeouts.
    """
    # Fetch one extra row so we know whether the result was truncated
    wrapped = f"SELECT * FROM ({sql}) AS result_set LIMIT {max_rows + 1}"
    connection = create_readonly_connection(frame)
    timer = threading.Timer(timeout_seconds, connection.interrupt)
    timer.start()
    try:
        result_frame = connection.execute(wrapped).fetch_df()
    except duckdb.InterruptException as exc:
        raise SQLExecutionError(
            f"The query took longer than {timeout_seconds} seconds and was stopped."
        ) from exc
    except duckdb.Error as exc:
        raise SQLExecutionError(f"SQL error: {exc}") from exc
    finally:
        timer.cancel()
        connection.close()

    truncated = len(result_frame) > max_rows
    limited = result_frame.head(max_rows)
    rows = json.loads(limited.to_json(orient="values", date_format="iso"))
    logger.info("Query returned %d row(s), truncated=%s", len(limited), truncated)

    return QueryResult(
        executed_sql=sql,
        columns=tuple(str(column) for column in result_frame.columns),
        rows=rows,
        returned_rows=len(limited),
        truncated=truncated,
    )