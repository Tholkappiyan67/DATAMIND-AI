"""Serves the web UI and the API together: uvicorn web:app"""

from pathlib import Path

from fastapi.staticfiles import StaticFiles

from backend.main import app
from backend.routes import analysis, assistant

app.include_router(analysis.router)
app.include_router(assistant.router)
# Mounted last, so the API routes are matched first
app.mount("/", StaticFiles(directory=Path(__file__).parent / "frontend" / "web", html=True))
