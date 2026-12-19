from fastapi import APIRouter

from app.api.routes import evaluation, search, utils

api_router = APIRouter()
api_router.include_router(utils.router)
api_router.include_router(search.router)
api_router.include_router(evaluation.router)
