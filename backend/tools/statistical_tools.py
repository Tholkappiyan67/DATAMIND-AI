"""Statistical tools: descriptive statistics, correlation, outliers and aggregation."""

from typing import Literal

import pandas as pd
from pydantic import Field

from backend.tools.base import (
    ColumnName,
    ToolInput,
    ToolInputError,
    require_columns,
    require_numeric,
    round_or_none,
)

AggregateFunction = Literal["sum", "mean", "median", "min", "max", "count"]


class StatsInput(ToolInput):
    column: ColumnName


class CorrelationInput(ToolInput):
    column_x: ColumnName
    column_y: ColumnName
    method: Literal["pearson", "spearman"] = "pearson"


class OutlierInput(ToolInput):
    column: ColumnName
    multiplier: float = Field(default=1.5, gt=0, le=5)


class AggregateInput(ToolInput):
    column: ColumnName
    function: AggregateFunction


class GroupByInput(ToolInput):
    group_column: ColumnName
    value_column: ColumnName
    function: AggregateFunction
    limit: int = Field(default=10, ge=1, le=50)


def calculate_statistics(frame: pd.DataFrame, args: StatsInput) -> dict:
    require_numeric(frame, args.column)
    values = frame[args.column].dropna()
    if values.empty:
        raise ToolInputError(f"Column '{args.column}' has no non-missing values.")

    modes = values.mode()
    return {
        "column": args.column,
        "count": int(values.count()),
        "mean": round_or_none(values.mean()),
        "median": round_or_none(values.median()),
        "mode": round_or_none(modes.iloc[0]) if not modes.empty else None,
        "std": round_or_none(values.std()),
        "minimum": round_or_none(values.min()),
        "q1": round_or_none(values.quantile(0.25)),
        "q3": round_or_none(values.quantile(0.75)),
        "maximum": round_or_none(values.max()),
        "skewness": round_or_none(values.skew()),
    }


def correlation_analysis(frame: pd.DataFrame, args: CorrelationInput) -> dict:
    require_numeric(frame, args.column_x)
    require_numeric(frame, args.column_y)
    if args.column_x == args.column_y:
        raise ToolInputError("Choose two different columns for correlation.")

    pairs = frame[[args.column_x, args.column_y]].dropna()
    if len(pairs) < 3:
        raise ToolInputError(
            f"Correlation needs at least 3 rows with both values; found {len(pairs)}."
        )

    coefficient = pairs[args.column_x].corr(pairs[args.column_y], method=args.method)
    return {
        "column_x": args.column_x,
        "column_y": args.column_y,
        "method": args.method,
        "pairs_used": len(pairs),
        "coefficient": round_or_none(coefficient),
        "strength_label": _strength_label(coefficient),
        "interpretation_note": (
            "The strength label is a rule of thumb. Correlation measures association, "
            "not causation."
        ),
    }


def detect_outliers(frame: pd.DataFrame, args: OutlierInput) -> dict:
    require_numeric(frame, args.column)
    values = frame[args.column].dropna()
    if values.empty:
        raise ToolInputError(f"Column '{args.column}' has no non-missing values.")

    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - args.multiplier * iqr
    upper = q3 + args.multiplier * iqr
    flagged = values[(values < lower) | (values > upper)]

    return {
        "column": args.column,
        "lower_fence": round_or_none(lower),
        "upper_fence": round_or_none(upper),
        "outlier_count": int(len(flagged)),
        "outlier_pct": round(len(flagged) / len(values) * 100, 2),
        "sample_values": [round_or_none(value) for value in flagged.head(10)],
    }


def aggregate_data(frame: pd.DataFrame, args: AggregateInput) -> dict:
    require_columns(frame, [args.column])
    if args.function != "count":
        require_numeric(frame, args.column)
    values = frame[args.column].dropna()
    return {
        "column": args.column,
        "function": args.function,
        "value": round_or_none(values.agg(args.function)),
    }


def group_by_analysis(frame: pd.DataFrame, args: GroupByInput) -> dict:
    require_columns(frame, [args.group_column, args.value_column])
    if args.group_column == args.value_column:
        raise ToolInputError("Group column and value column must be different.")
    if args.function != "count":
        require_numeric(frame, args.value_column)

    grouped = (
        frame.groupby(args.group_column)[args.value_column]
        .agg(args.function)
        .sort_values(ascending=False)
    )
    top = grouped.head(args.limit)
    return {
        "group_column": args.group_column,
        "value_column": args.value_column,
        "function": args.function,
        "total_groups": int(len(grouped)),
        "returned_groups": len(top),
        "results": [
            {"group": str(group), "value": round_or_none(value)} for group, value in top.items()
        ],
    }


def _strength_label(coefficient: float) -> str:
    """Map an absolute correlation to a rule-of-thumb label. This is interpretation, not measurement."""
    if pd.isna(coefficient):
        return "undefined (one column is constant)"
    size = abs(coefficient)
    if size < 0.1:
        return "negligible"
    if size < 0.3:
        return "weak"
    if size < 0.6:
        return "moderate"
    return "strong"