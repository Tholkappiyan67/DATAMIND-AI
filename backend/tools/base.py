"""Shared building blocks for analytical tools.

Tools are pure functions: a DataFrame and a validated input model go in,
a JSON-ready dictionary comes out. No tool writes to the dataset or runs code.
"""

import json
from typing import Annotated, Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

MAX_ROWS_RETURNED = 200
ROUND_DIGITS = 4

ColumnName = Annotated[str, Field(min_length=1, max_length=200)]


class ToolInputError(Exception):
    """Input has the right shape but does not fit this dataset, such as an unknown column."""


class ToolInput(BaseModel):
    """Base class for tool inputs. extra='forbid' rejects any field the schema does not declare."""

    model_config = ConfigDict(extra="forbid")


class NoInput(ToolInput):
    """Input for tools that take no arguments."""


class ToolResult(BaseModel):
    """Structured result returned to the agent. Failures are returned as data, not raised."""

    tool_name: str
    status: Literal["ok", "error"]
    data: dict[str, Any] | None = None
    error: str | None = None


def require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    """Raise ToolInputError if any requested column does not exist."""
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        available = ", ".join(str(column) for column in frame.columns)
        raise ToolInputError(
            f"Unknown column(s): {', '.join(missing)}. Available columns: {available}"
        )


def require_numeric(frame: pd.DataFrame, column: str) -> None:
    """Raise ToolInputError if the column is missing or not numeric."""
    require_columns(frame, [column])
    if not pd.api.types.is_numeric_dtype(frame[column]):
        raise ToolInputError(f"Column '{column}' is not numeric, so this tool cannot use it.")


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert rows to plain dictionaries. The JSON round-trip turns NaN into null
    and numpy types into Python types."""
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def round_or_none(value: Any) -> float | None:
    """Round a numeric scalar for output. Missing values become None."""
    if value is None or pd.isna(value):
        return None
    return round(float(value), ROUND_DIGITS)