"""Shared FastAPI dependencies: session identity, the dataset store and the LLM client."""

import re
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request

from backend.services.dataset_manager import DatasetManager
from backend.services.llm_service import OllamaClient

SESSION_HEADER = "X-Session-ID"
_SESSION_PATTERN = re.compile(r"[0-9a-f]{32}")


def get_session_id(
    x_session_id: str | None = Header(default=None, alias=SESSION_HEADER),
) -> str:
    """Require a 32-character lowercase hex session ID in the request header."""
    if not x_session_id or not _SESSION_PATTERN.fullmatch(x_session_id):
        raise HTTPException(
            status_code=400,
            detail=f"A valid {SESSION_HEADER} header is required (32 lowercase hex characters).",
        )
    return x_session_id


def get_dataset_manager(request: Request) -> DatasetManager:
    return request.app.state.datasets


def get_llm() -> OllamaClient:
    return OllamaClient()


SessionDep = Annotated[str, Depends(get_session_id)]
ManagerDep = Annotated[DatasetManager, Depends(get_dataset_manager)]
LLMDep = Annotated[OllamaClient, Depends(get_llm)]