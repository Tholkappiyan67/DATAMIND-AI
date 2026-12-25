"""FastAPI application entry point.

Run from the project root with:  uvicorn backend.main:app --reload
Interactive docs appear at:      http://127.0.0.1:8000/docs
"""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from backend.dependencies import LLMDep
from backend.routes import chat, datasets
from backend.schemas import HealthResponse
from backend.services.dataset_manager import DatasetManager
from backend.utils.exceptions import (
    DataMindError,
    DatasetLimitError,
    DatasetLoadError,
    DatasetNotFoundError,
    DuplicateDatasetError,
    EmptyDatasetError,
    FileTooLargeError,
    InvalidFilenameError,
    UnsupportedFileTypeError,
)

APP_VERSION = "0.8.0"

# Each domain error maps to one HTTP status. Anything not listed becomes 400.
ERROR_STATUS_CODES: tuple[tuple[type[DataMindError], int], ...] = (
    (DatasetNotFoundError, 404),
    (DuplicateDatasetError, 409),
    (DatasetLimitError, 429),
    (FileTooLargeError, 413),
    (UnsupportedFileTypeError, 415),
    (InvalidFilenameError, 400),
    (EmptyDatasetError, 422),
    (DatasetLoadError, 422),
)


def _domain_error_handler(request: Request, exc: DataMindError) -> JSONResponse:
    status_code = 400
    for error_type, code in ERROR_STATUS_CODES:
        if isinstance(exc, error_type):
            status_code = code
            break
    return JSONResponse(
        status_code=status_code,
        content={"error": type(exc).__name__, "detail": str(exc)},
    )


def create_app(datasets_store: DatasetManager | None = None) -> FastAPI:
    """Build the app. Tests pass their own store, so each test starts with no data."""
    app = FastAPI(
        title="DataMind AI",
        version=APP_VERSION,
        description="Autonomous data analyst API. Numbers come from Python, never from the LLM.",
    )
    app.state.datasets = datasets_store if datasets_store is not None else DatasetManager()
    app.add_exception_handler(DataMindError, _domain_error_handler)
    app.include_router(datasets.router)
    app.include_router(chat.router)

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(llm: LLMDep) -> HealthResponse:
        return HealthResponse(status="ok", ollama_available=llm.is_available())

    return app


app = create_app()