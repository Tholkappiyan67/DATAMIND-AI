"""Rule-based chat answers with charts and follow-ups. No LLM: it returns None when unsure."""

import re

import pandas as pd

from backend.routes.analysis import ChartRequest, build_chart

FOLLOW_UP = r"\b(it|its|that|their)\b"
UNSUPPORTED = (
    r"\d|\b(where|above|below|under|than|between|excluding|except|without|not|only|and|vs|"
    r"january|february|march|april|june|july|august|september|october|november|december)\b"
)


def has(pattern: str, text: str) -> bool:
    return re.search(pattern, text) is not None


def mentioned_columns(frame: pd.DataFrame, text: str) -> list[str]:
    """Match full names, or short forms such as 'revenue' for revenue_inr."""
    firsts = [str(c).lower().split("_")[0] for c in frame.columns]
    found = []
    for column in frame.columns:
        parts = str(column).lower().split("_")
        names = {" ".join(parts), "_".join(parts)}
        if len(parts) > 2:
            names.add(" ".join(parts[:-1]))
        if firsts.count(parts[0]) == 1 and len(parts[0]) >= 4:
            names.add(parts[0])
        if any(has(rf"\b{re.escape(n)}s?\b", text) for n in names):
            found.append(str(column))
    return found


def mentioned_values(frame: pd.DataFrame, text: str) -> list[tuple[str, str]]:
    found = []
    for column in frame.select_dtypes(include=["object", "category"]).columns:
        values = frame[column].dropna().astype(str).unique()
        if len(values) <= 50:
            found += [
                (str(column), v) for v in values if has(rf"\b{re.escape(v.lower())}s?\b", text)
            ]
    return found


def respond(frame: pd.DataFrame, question: str, context: dict) -> dict | None:
    text = question.lower()
    follow = has(FOLLOW_UP, text) and context.get("filter_column") in frame.columns
    trend = has(r"\b(trend|trends|monthly|over time|by month)\b", text)
    rank = has(r"\b(highest|most|best|top|lowest|least)\b", text)
    drawing = has(r"\b(chart|plot|graph|pie|share|histogram|distribution|compare)\b", text)
    if not (trend or rank or drawing):
        return unsure(follow)

    values = mentioned_values(frame, text)
    if has(UNSUPPORTED, text) or len(values) > 1:
        return unsure(follow)

    columns = mentioned_columns(frame, text)
    numbers = [c for c in columns if pd.api.types.is_numeric_dtype(frame[c])]
    dates = [str(c) for c in frame.columns if has(r"date|time|month", str(c).lower())]
    groups = [c for c in columns if c not in numbers and c not in dates]
    measure = numbers[0] if numbers else context.get("measure")
    if len(numbers) > 1 or measure not in frame.columns:
        return unsure(follow)

    scope = None
    if values:
        scope = values[0]
    elif follow:
        scope = (context["filter_column"], context["filter_value"])
    data = frame[frame[scope[0]].astype(str) == scope[1]] if scope else frame
    function = "mean" if has(r"\b(average|mean)\b", text) else "sum"

    if trend and dates:
        kind, x = "line", dates[0]
    elif drawing and has(r"\b(histogram|distribution)\b", text) and not groups:
        kind, x = "histogram", measure
    elif groups:
        kind, x = ("pie" if has(r"\b(pie|share)\b", text) else "bar"), groups[0]
    else:
        return unsure(follow)

    try:
        request = ChartRequest(
            dataset_id="-", chart_type=kind, x=x, y=measure, function=function
        )
        chart = build_chart(data, request)
    except ValueError as exc:
        return {"answer": str(exc), "chart": None, "context": context}

    label = f"{'average' if function == 'mean' else 'total'} {measure}"
    new_context = {**context, "measure": measure}
    if scope:
        new_context.update(filter_column=scope[0], filter_value=scope[1])
    answer = f"{'Distribution of ' + measure if kind == 'histogram' else label + ' by ' + x}."

    if rank and kind == "bar":
        totals = data.groupby(x)[measure].agg(function).dropna()
        lowest = has(r"\b(lowest|least)\b", text)
        winner = totals.idxmin() if lowest else totals.idxmax()
        word = "lowest" if lowest else "highest"
        answer = f"{winner} has the {word} {label}: {totals[winner]:,.2f}."
        new_context.update(filter_column=x, filter_value=str(winner))

    where = f"Only rows where {scope[0]} = {scope[1]}." if scope else "All rows."
    return {
        "answer": f"{answer} {where} {chart['note']}".strip(),
        "chart": {**chart, "type": kind},
        "context": new_context,
    }


def unsure(follow: bool) -> dict | None:
    """A follow-up must not reach the agent, which has no memory of 'it'."""
    if not follow:
        return None
    return {
        "answer": "I can't answer that follow-up yet. Please name the column and value.",
        "chart": None,
        "context": {},
    }
