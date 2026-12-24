"""SQL tool: the only tool that lets the agent write SQL, and it always runs read-only."""

from pydantic import Field

from backend.config import settings
from backend.database.duckdb_manager import run_readonly_query
from backend.services.sql_validator import MAX_SQL_LENGTH, validate_readonly_sql
from backend.tools.base import ToolInput, ToolInputError
from backend.utils.exceptions import DataMindError


class SQLInput(ToolInput):
    query: str = Field(min_length=1, max_length=MAX_SQL_LENGTH)


def execute_sql(frame, args: SQLInput) -> dict:
    """Validate, then run, one read-only query. Policy and SQL errors become tool errors."""
    try:
        safe_sql = validate_readonly_sql(args.query)
        result = run_readonly_query(
            frame, safe_sql, timeout_seconds=settings.query_timeout_seconds
        )
    except DataMindError as exc:
        raise ToolInputError(str(exc)) from exc

    return {
        "executed_sql": result.executed_sql,
        "columns": list(result.columns),
        "rows": result.rows,
        "returned_rows": result.returned_rows,
        "truncated": result.truncated,
    }