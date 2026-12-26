"""Chart data endpoint. Python aggregates the data; the browser only draws it."""

from typing import Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.dependencies import ManagerDep, SessionDep

router = APIRouter(prefix="/analysis", tags=["analysis"])
MAX_POINTS = 2000


class ChartRequest(BaseModel):
    dataset_id: str
    chart_type: Literal["bar", "line", "pie", "histogram", "scatter", "box"]
    x: str
    y: str | None = None
    function: Literal["sum", "mean", "count"] = "sum"


def build_chart(frame: pd.DataFrame, req: ChartRequest) -> dict:
    """Return x and y lists plus a note saying what was left out. Raises ValueError."""
    kind = req.chart_type
    grouped = kind in ("bar", "line", "pie")
    needed = [req.x] + ([req.y] if grouped or kind == "scatter" else [])
    if any(name not in frame.columns for name in needed):
        raise ValueError("Choose columns that exist in this dataset.")
    if len(set(needed)) != len(needed):
        raise ValueError("Choose two different columns.")

    numeric_needed = {"histogram": [req.x], "box": [req.x], "scatter": needed}.get(
        kind, [] if req.function == "count" else [req.y]
    )
    for name in numeric_needed:
        if not pd.api.types.is_numeric_dtype(frame[name]):
            raise ValueError(f"Column '{name}' must be numeric for this chart.")

    data = frame[needed].dropna()
    notes = []
    if len(data) < len(frame):
        notes.append(f"{len(frame) - len(data)} row(s) with missing values excluded.")

    if kind == "line":
        dates = pd.to_datetime(data[req.x], errors="coerce")
        if pd.api.types.is_numeric_dtype(data[req.x]) or dates.notna().mean() < 0.9:
            raise ValueError("A line chart needs a date column for X (YYYY-MM-DD works best).")
        if dates.isna().any():
            notes.append(f"{int(dates.isna().sum())} unreadable date(s) excluded.")
        data = data.assign(**{req.x: dates.dt.strftime("%Y-%m")}).dropna()
    if data.empty:
        raise ValueError("No rows are left to plot.")

    y_title = f"{req.function} of {req.y}"
    if grouped:
        values = data.groupby(req.x)[req.y].agg(req.function)
        if kind == "bar":
            values = values.sort_values(ascending=False)
            if len(values) > 20:
                notes.append(f"Top 20 of {len(values)} groups shown.")
                values = values.head(20)
        elif kind == "pie":
            if req.function == "mean" or (values < 0).any():
                raise ValueError("A pie chart needs non-negative sums or counts.")
            values = values.sort_values(ascending=False)
            if len(values) > 6:
                other = values.iloc[6:].sum()
                values = values.head(6)
                values.loc["All other groups"] = other
        x, y = [str(i) for i in values.index], [round(float(v), 4) for v in values]
    elif kind == "histogram":
        counts, edges = np.histogram(data[req.x], bins=20)
        x = [round(float(v), 4) for v in (edges[:-1] + edges[1:]) / 2]
        y, y_title = [int(c) for c in counts], "rows"
    else:
        if len(data) > MAX_POINTS:
            notes.append(f"Random sample of {MAX_POINTS} rows shown.")
            data = data.sample(MAX_POINTS, random_state=0)
        x = data[req.x].tolist()
        y = data[req.y].tolist() if kind == "scatter" else x
        y_title = req.y if kind == "scatter" else req.x

    return {"x": x, "y": y, "x_title": req.x, "y_title": y_title, "note": " ".join(notes)}


@router.post("/chart")
def chart(req: ChartRequest, session_id: SessionDep, manager: ManagerDep) -> dict:
    frame = manager.get(session_id, req.dataset_id).frame
    try:
        return build_chart(frame, req)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
