"""A generator with no model behind it: free, offline and deterministic.

Like the model service's `StubBackend`, this is a real implementation of the port
with an uninteresting answer, not a mock. It lets the endpoint, the streaming and
the citation check run end to end without an API key. It cannot be mistaken for a
model: it reports itself as `stub`, and its text says so.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from rag.domain.answers import GenerationComplete, QuotedSpan, TextDelta

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from rag.domain.answers import GeneratedEvent
    from rag.domain.retrieval import ScoredChunk

__all__ = ["StubAnswerGenerator"]

#: Up to the first sentence end, or everything if there is none.
_FIRST_SENTENCE = re.compile(r"\S.*?(?:[.!?](?=\s|$)|$)", re.DOTALL)


class StubAnswerGenerator:
    """Quotes the first sentence of the best passage."""

    async def generate(
        self, question: str, passages: Sequence[ScoredChunk]
    ) -> AsyncGenerator[GeneratedEvent]:
        yield TextDelta("[Stand-in model, no AI used] The closest passage says: ")
        match = _FIRST_SENTENCE.search(passages[0].text) if passages else None
        if match is not None:
            yield TextDelta(match.group())
            yield QuotedSpan(
                passage_index=0, start=match.start(), end=match.end(), text=match.group()
            )
        yield GenerationComplete(model="stub")

    async def aclose(self) -> None:
        """Nothing to close."""
