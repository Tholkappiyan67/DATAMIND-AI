"""Turns a tool's JSON result into tables. No Streamlit here, so it is easy to test."""

import pandas as pd


def step_tables(data: dict) -> list[pd.DataFrame]:
    """One table for single values, plus one for each list in the result."""
    tables: list[pd.DataFrame] = []
    scalars = [
        {"measure": key, "value": str(value)}
        for key, value in data.items()
        if not isinstance(value, (list, dict))
    ]
    if scalars:
        tables.append(pd.DataFrame(scalars))

    for key, value in data.items():
        if not isinstance(value, list) or not value:
            continue
        if isinstance(value[0], dict):
            tables.append(pd.DataFrame(value))
        elif key == "rows" and isinstance(value[0], list):  # SQL results
            tables.append(pd.DataFrame(value, columns=data.get("columns")))
    return tables


def profile_columns(profile: dict) -> pd.DataFrame:
    """Flatten the nested numeric statistics so each column is one row."""
    rows = []
    for column in profile["columns"]:
        row = {key: value for key, value in column.items() if key != "numeric"}
        row.update(column.get("numeric") or {})
        rows.append(row)
    return pd.DataFrame(rows)
