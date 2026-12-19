from fastapi import APIRouter

from app.core.config import settings

router = APIRouter(tags=["utils"])


@router.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "corpus_ready": settings.CORPUS_PATH.exists(),
        "llm_provider": settings.LLM_PROVIDER,
    }
