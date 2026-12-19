"""Settings, read from environment variables or the top-level .env file."""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(BACKEND_DIR.parent / ".env", BACKEND_DIR / ".env"),
        env_ignore_empty=True,
        extra="ignore",
    )

    API_V1_STR: str = "/api/v1"
    FRONTEND_HOST: str = "http://localhost:5173"

    # Frozen corpus that every method searches, so results are reproducible.
    CORPUS_PATH: Path = BACKEND_DIR / "data" / "corpus.jsonl"
    TESTSET_PATH: Path = BACKEND_DIR / "eval" / "testset.jsonl"
    RESULTS_DIR: Path = BACKEND_DIR / "eval" / "results"

    # Retrieval
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_CACHE: Path = BACKEND_DIR / "data" / "embeddings.npy"

    # LLM backend used by the agent and HyDE methods
    LLM_PROVIDER: Literal["anthropic", "ollama"] = "anthropic"
    ANTHROPIC_MODEL: str = "claude-opus-5-5"
    ANTHROPIC_EFFORT: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    OLLAMA_HOST: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen2.5:7b-instruct"

    # Agent budget
    AGENT_MAX_STEPS: int = 8
    AGENT_SEARCH_K: int = 8


settings = Settings()
