"""Chat endpoint: runs the LangGraph agent on one dataset the caller owns."""

from fastapi import APIRouter

from backend.agents.graph import answer_question
from backend.dependencies import LLMDep, ManagerDep, SessionDep
from backend.schemas import ChatRequest, ChatResponse, ChatStep

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
def chat(
    body: ChatRequest,
    session_id: SessionDep,
    manager: ManagerDep,
    llm: LLMDep,
) -> ChatResponse:
    stored = manager.get(session_id, body.dataset_id)
    result = answer_question(body.question, stored.frame, llm=llm, fast=True)
    return ChatResponse(
        answer=result.answer,
        steps=[ChatStep(**step) for step in result.steps],
        fallback_used=result.fallback_used,
        notes=result.notes,
    )