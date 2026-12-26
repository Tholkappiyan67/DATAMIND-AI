"""Deterministic fallback router. It runs when the local model fails.

It matches keywords and column names. It never calls an LLM, so it cannot invent results.
"""

import re

import pandas as pd

from backend.agents.tool_calling import ToolCallRequest

GROUP_WORDS = ("highest", "lowest", "total", "sum", "most", "least", "by", "per")
STAT_WORDS = ("average", "mean", "median", "statistics", "statistic")


def fallback_plan(question: str, frame: pd.DataFrame) -> list[ToolCallRequest]:
    """Return zero or more tool calls chosen by keyword rules. Empty means no rule matched."""
    lowered = question.lower()
    mentioned = _mentioned_columns(lowered, frame)
    numeric = [c for c in mentioned if pd.api.types.is_numeric_dtype(frame[c])]
    text = [c for c in mentioned if c not in numeric]

    if _has_word(lowered, "duplicate", "duplicates", "duplicated"):
        return [_call("detect_duplicates")]
    if _has_word(lowered, "missing", "null", "nulls", "empty"):
        return [_call("detect_missing_values")]
    if _has_word(lowered, "correlation", "correlate", "relationship") and len(numeric) >= 2:
        return [_call("correlation_analysis", column_x=numeric[0], column_y=numeric[1])]
    if text and numeric and _has_word(lowered, *GROUP_WORDS):
        function = "mean" if _has_word(lowered, "average", "mean") else "sum"
        return [
            _call(
                "group_by_analysis",
                group_column=text[0],
                value_column=numeric[0],
                function=function,
            )
        ]
    if numeric and _has_word(lowered, *STAT_WORDS):
        return [_call("calculate_statistics", column=numeric[0])]
    if _has_word(lowered, "how many", "rows", "records", "columns", "about", "overview"):
        return [_call("get_dataset_info")]
    return []


def _has_word(text: str, *words: str) -> bool:
    """Match whole words only, so 'mean' does not match 'meaning'."""
    return any(re.search(rf"\b{re.escape(word)}\b", text) for word in words)


def _mentioned_columns(lowered_question: str, frame: pd.DataFrame) -> list[str]:
    return [
        str(column)
        for column in frame.columns
        if re.search(rf"\b{re.escape(str(column).lower())}\b", lowered_question)
    ]


def _call(name: str, **arguments: object) -> ToolCallRequest:
    return ToolCallRequest(name=name, arguments=arguments)

def quick_plan(question: str, frame: pd.DataFrame) -> list[ToolCallRequest]:
    """Use keyword rules before the model, but only for simple, unfiltered questions."""
    text = question.lower().strip(" ?.!")
    text = re.sub(r"\b(in|of) (the|this) (dataset|data|file)\b", "", text).strip()
    plan = fallback_plan(text, frame)
    if not plan or plan[0].name == "correlation_analysis":
        return plan
    # Filters, rankings, trends and multi-part questions need more than a keyword rule
    complex_words = (
        r"\b(where|only|above|below|over|under|than|between|excluding|except|for|in|"
        r"not|without|and|lowest|least|top|monthly|trend)\b"
    )
    if re.search(complex_words, text):
        return []
    simple_count = (
        r"how many (rows|records|columns)"
        r"( are there| are available| does (it|the dataset) have)?"
    )
    if plan[0].name == "get_dataset_info" and not re.fullmatch(simple_count, text):
        return []
    return plan
