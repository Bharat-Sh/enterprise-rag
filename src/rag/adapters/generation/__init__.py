"""Answer generators (docs/adr/0014)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rag.adapters.generation.claude import ClaudeAnswerGenerator
from rag.adapters.generation.stub import StubAnswerGenerator

if TYPE_CHECKING:
    from rag.core.config import Settings

__all__ = ["ClaudeAnswerGenerator", "StubAnswerGenerator", "build_answer_generator"]


def build_answer_generator(settings: Settings) -> ClaudeAnswerGenerator | StubAnswerGenerator:
    """The configured generator. Fails here, at startup, if it cannot work."""
    if settings.generation.provider == "stub":
        return StubAnswerGenerator()
    key = settings.anthropic_api_key
    return ClaudeAnswerGenerator(
        settings.generation, api_key=(key.get_secret_value() or None) if key else None
    )
