from app.llm.base import ChatSession, LLMBackend, ToolCall, ToolOutput, ToolSpec, Turn


def make_backend(settings) -> LLMBackend:
    """Build the backend named in settings.LLM_PROVIDER."""
    if settings.LLM_PROVIDER == "ollama":
        from app.llm.ollama_backend import OllamaBackend

        return OllamaBackend(model=settings.OLLAMA_MODEL, host=settings.OLLAMA_HOST)
    from app.llm.anthropic_backend import AnthropicBackend

    return AnthropicBackend(model=settings.ANTHROPIC_MODEL, effort=settings.ANTHROPIC_EFFORT)


__all__ = [
    "ChatSession",
    "LLMBackend",
    "ToolCall",
    "ToolOutput",
    "ToolSpec",
    "Turn",
    "make_backend",
]
