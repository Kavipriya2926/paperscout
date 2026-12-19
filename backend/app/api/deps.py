from functools import lru_cache

from app.core.config import settings
from app.engine import Engine


@lru_cache
def get_engine() -> Engine:
    return Engine(settings)
