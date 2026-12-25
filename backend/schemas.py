"""Pydantic models for request bodies and responses. They define the API contract."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class DatasetSummary(BaseModel):
    dataset_id: str
    name: str
    source_format: str
    size_bytes: int
    row_count: int
    column_count: int
    encoding: str | None = None
    delimiter: str | None = None
    sheet_name: str | None = None
    created_at: datetime


class ColumnInfo(BaseModel):
    name: str
    dtype: str


class DatasetDetail(DatasetSummary):
    columns: list[ColumnInfo]


class PreviewResponse(BaseModel):
    dataset_id: str
    total_rows: int
    returned_rows: int
    rows: list[dict[str, Any]]


class ChatRequest(BaseModel):
    dataset_id: str = Field(min_length=32, max_length=32)
    question: str = Field(min_length=1, max_length=1000)


class ChatStep(BaseModel):
    tool_name: str
    status: str
    arguments: dict[str, Any]
    data: dict[str, Any] | None = None
    error: str | None = None


class ChatResponse(BaseModel):
    answer: str
    steps: list[ChatStep]
    fallback_used: bool
    notes: list[str]


class HealthResponse(BaseModel):
    status: str
    ollama_available: bool