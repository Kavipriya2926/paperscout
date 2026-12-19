"""FastAPI app. Run from backend/:  uv run fastapi dev app/main.py"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.main import api_router
from app.core.config import settings

app = FastAPI(
    title="PaperScout API",
    description="Agentic arXiv search with a measured retrieval benchmark.",
    version="0.1.0",
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.FRONTEND_HOST],
    allow_methods=["GET"],
    allow_headers=["*"],
)
app.include_router(api_router, prefix=settings.API_V1_STR)
