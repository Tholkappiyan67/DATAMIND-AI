"""Tool registry: the single gateway between the agent and analytical code."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd
from pydantic import ValidationError

from backend.tools import dataset_tools, sql_tools, statistical_tools
from backend.tools.base import NoInput, ToolInput, ToolInputError, ToolResult
from backend.utils.logger import get_logger

logger = get_logger(__name__)

ToolHandler = Callable[[pd.DataFrame, Any], dict[str, Any]]


@dataclass(frozen=True)
class ToolSpec:
    """Everything the agent needs to know about one tool."""

    name: str
    description: str
    input_model: type[ToolInput]
    handler: ToolHandler


class ToolRegistry:
    """Looks up tools by name, validates arguments, and runs them safely."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"Tool '{spec.name}' is already registered.")
        self._specs[spec.name] = spec

    def names(self) -> list[str]:
        return sorted(self._specs)

    def describe(self) -> list[dict[str, Any]]:
        """Return names, descriptions and JSON schemas. Phase 6 places these in the LLM prompt."""
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.input_model.model_json_schema(),
            }
            for spec in self._specs.values()
        ]

    def execute(self, name: str, frame: pd.DataFrame, raw_args: dict[str, Any]) -> ToolResult:
        spec = self._specs.get(name)
        if spec is None:
            return _error(name, f"Unknown tool '{name}'. Available tools: {', '.join(self.names())}")

        try:
            args = spec.input_model.model_validate(raw_args)
        except ValidationError as exc:
            first = exc.errors()[0]
            location = ".".join(str(part) for part in first["loc"]) or "arguments"
            return _error(name, f"Invalid argument '{location}': {first['msg']}")

        try:
            data = spec.handler(frame, args)
        except ToolInputError as exc:
            return _error(name, str(exc))
        except Exception:
            logger.exception("Tool %s failed unexpectedly", name)
            return _error(name, "The tool failed unexpectedly. See the server log.")

        return ToolResult(tool_name=name, status="ok", data=data)


def _error(name: str, message: str) -> ToolResult:
    return ToolResult(tool_name=name, status="error", error=message)


def build_default_registry() -> ToolRegistry:
    """Register all Phase 4 tools. Descriptions are written for the LLM, so keep them plain."""
    registry = ToolRegistry()
    specs = (
        ToolSpec(
            "get_dataset_info",
            "Return the row count, column count, and each column's name and type.",
            NoInput,
            dataset_tools.get_dataset_info,
        ),
        ToolSpec(
            "get_column_details",
            "Return type, missing count, unique count and most frequent values for one column.",
            dataset_tools.ColumnInput,
            dataset_tools.get_column_details,
        ),
        ToolSpec(
            "preview_dataset",
            "Return the first N rows (1 to 50) of the dataset.",
            dataset_tools.PreviewInput,
            dataset_tools.preview_dataset,
        ),
        ToolSpec(
            "detect_missing_values",
            "Count missing values per column, sorted from most to least missing.",
            NoInput,
            dataset_tools.detect_missing_values,
        ),
        ToolSpec(
            "detect_duplicates",
            "Count fully duplicated rows and return a small sample of them.",
            NoInput,
            dataset_tools.detect_duplicates,
        ),
        ToolSpec(
            "filter_records",
            "Return rows where a column matches an operator: eq, ne, gt, gte, lt, lte or contains.",
            dataset_tools.FilterInput,
            dataset_tools.filter_records,
        ),
        ToolSpec(
            "calculate_statistics",
            "Return count, mean, median, mode, std, quartiles, min, max and skewness for a numeric column.",
            statistical_tools.StatsInput,
            statistical_tools.calculate_statistics,
        ),
        ToolSpec(
            "correlation_analysis",
            "Return the Pearson or Spearman correlation between two numeric columns.",
            statistical_tools.CorrelationInput,
            statistical_tools.correlation_analysis,
        ),
        ToolSpec(
            "detect_outliers",
            "Flag values outside the IQR fences of a numeric column.",
            statistical_tools.OutlierInput,
            statistical_tools.detect_outliers,
        ),
        ToolSpec(
            "aggregate_data",
            "Apply sum, mean, median, min, max or count to one column.",
            statistical_tools.AggregateInput,
            statistical_tools.aggregate_data,
        ),
        ToolSpec(
            "group_by_analysis",
            "Group rows by one column, aggregate another, and return the top groups.",
            statistical_tools.GroupByInput,
            statistical_tools.group_by_analysis,
        ),
                ToolSpec(
            "execute_sql",
            "Run one read-only SELECT query against the table named dataset. "
            "No joins, subqueries, comments or multiple statements.",
            sql_tools.SQLInput,
            sql_tools.execute_sql,
        ),
    )
    for spec in specs:
        registry.register(spec)
    return registry