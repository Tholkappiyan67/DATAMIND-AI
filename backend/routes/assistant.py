"""Chat shortcut with memory. The browser holds the context, so sessions cannot mix."""

from fastapi import APIRouter
from pydantic import BaseModel, Field

from backend.dependencies import ManagerDep, SessionDep
from backend.services.chat_context import respond

router = APIRouter(tags=["assistant"])


class AssistantRequest(BaseModel):
    dataset_id: str
    question: str = Field(min_length=1, max_length=1000)
    context: dict[str, str] = {}


@router.post("/assistant")
def assistant(body: AssistantRequest, session_id: SessionDep, manager: ManagerDep) -> dict:
    frame = manager.get(session_id, body.dataset_id).frame
    context = body.context if body.context.get("filter_value") is not None else {}
    result = respond(frame, body.question, context)
    return {"handled": result is not None, **(result or {})}
