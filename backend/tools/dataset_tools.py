"""Dataset inspection tools: schema, previews, missing values, duplicates and filtering."""

from typing import Literal

import pandas as pd
from pydantic import Field

from backend.tools.base import (
    MAX_ROWS_RETURNED,
    ColumnName,
    NoInput,
    ToolInput,
    ToolInputError,
    records,
    require_columns,
    round_or_none,
)

FilterOperator = Literal["eq", "ne", "gt", "gte", "lt", "lte", "contains"]
RANGE_OPERATORS = {"gt", "gte", "lt", "lte"}


class PreviewInput(ToolInput):
    n_rows: int = Field(default=10, ge=1, le=50)


class ColumnInput(ToolInput):
    column: ColumnName


class FilterInput(ToolInput):
    column: ColumnName
    operator: FilterOperator
    value: str | int | float | bool
    limit: int = Field(default=50, ge=1, le=MAX_ROWS_RETURNED)


def get_dataset_info(frame: pd.DataFrame, _args: NoInput) -> dict:
    return {
        "row_count": len(frame),
        "column_count": len(frame.columns),
        "columns": [
            {"name": str(name), "dtype": str(dtype)} for name, dtype in frame.dtypes.items()
        ],
    }


def get_column_details(frame: pd.DataFrame, args: ColumnInput) -> dict:
    require_columns(frame, [args.column])
    series = frame[args.column]
    non_null = series.dropna()
    top = non_null.astype(str).value_counts().head(5)

    details: dict = {
        "column": args.column,
        "dtype": str(series.dtype),
        "row_count": len(series),
        "missing_count": int(series.isna().sum()),
        "unique_count": int(non_null.nunique()),
        "top_values": [{"value": value, "count": int(count)} for value, count in top.items()],
    }
    if pd.api.types.is_numeric_dtype(series) and not non_null.empty:
        details["minimum"] = round_or_none(non_null.min())
        details["maximum"] = round_or_none(non_null.max())
    return details


def preview_dataset(frame: pd.DataFrame, args: PreviewInput) -> dict:
    head = frame.head(args.n_rows)
    return {
        "total_rows": len(frame),
        "returned_rows": len(head),
        "columns": [str(column) for column in frame.columns],
        "rows": records(head),
    }


def detect_missing_values(frame: pd.DataFrame, _args: NoInput) -> dict:
    total = len(frame)
    rows = []
    for name in frame.columns:
        missing = int(frame[name].isna().sum())
        rows.append({
            "column": str(name),
            "missing_count": missing,
            "missing_pct": round(missing / total * 100, 2) if total else 0.0,
        })
    rows.sort(key=lambda row: row["missing_count"], reverse=True)
    return {
        "row_count": total,
        "columns_with_missing": sum(1 for row in rows if row["missing_count"] > 0),
        "columns": rows,
    }


def detect_duplicates(frame: pd.DataFrame, _args: NoInput) -> dict:
    mask = frame.duplicated(keep="first")
    duplicates = frame[mask]
    return {
        "duplicate_row_count": int(mask.sum()),
        "sample_row_indices": [int(index) for index in duplicates.index[:5]],
        "sample_rows": records(duplicates.head(5)),
    }


def filter_records(frame: pd.DataFrame, args: FilterInput) -> dict:
    require_columns(frame, [args.column])
    series = frame[args.column]
    if args.operator == "contains":
        mask = series.astype(str).str.contains(str(args.value), case=False, regex=False)
    else:
        mask = _compare(series, args)

    matched = frame[mask]
    return {
        "column": args.column,
        "operator": args.operator,
        "value": args.value,
        "matched_rows": int(mask.sum()),
        "returned_rows": min(len(matched), args.limit),
        "rows": records(matched.head(args.limit)),
    }


def _compare(series: pd.Series, args: FilterInput) -> pd.Series:
    """Build a boolean mask from a whitelisted operator. The value is never evaluated as code."""
    if pd.api.types.is_numeric_dtype(series):
        if isinstance(args.value, (str, bool)):
            raise ToolInputError(
                f"Column '{args.column}' is numeric, so the value must be a number."
            )
        left, right = series, args.value
    else:
        if args.operator in RANGE_OPERATORS:
            raise ToolInputError(
                f"Operator '{args.operator}' needs a numeric column, "
                f"but '{args.column}' is text."
            )
        left, right = series.astype(str), str(args.value)

    operations = {
        "eq": left == right,
        "ne": left != right,
        "gt": left > right,
        "gte": left >= right,
        "lt": left < right,
        "lte": left <= right,
    }
    return operations[args.operator]