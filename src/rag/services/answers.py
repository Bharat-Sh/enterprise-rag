"""Answer a question from the caller's own documents (docs/adr/0014).

    question ──► RetrievalService ──► release the database ──► generator
                  tenant + ACL                                     │
                                       check each citation ◄───────┘

Access control is inherited: the generator is given what `RetrievalService`
returned for this caller and has no way to ask for more.
"""

from __future__ import annotations

from contextlib import aclosing
from typing import TYPE_CHECKING

from rag.core.logging import get_logger
from rag.domain.answers import (
    NO_ANSWER_TEXT,
    AnswerComplete,
    GenerationComplete,
    QuotedSpan,
    TextDelta,
    resolve_citation,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence
    from uuid import UUID

    from rag.domain.access import AccessFilter
    from rag.domain.answers import AnswerEvent
    from rag.domain.ports import AnswerGenerator, UnitOfWork
    from rag.services.retrieval import RetrievalService

__all__ = ["AnswerService"]

_log = get_logger(__name__)


class AnswerService:
    """Answers one question for one authenticated caller."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        retrieval: RetrievalService,
        generator: AnswerGenerator,
        max_passages: int,
    ) -> None:
        self._uow = uow
        self._retrieval = retrieval
        self._generator = generator
        self._max_passages = max_passages

    async def answer(
        self,
        question: str,
        access: AccessFilter,
        *,
        collection_id: UUID | None = None,
        document_ids: Sequence[UUID] | None = None,
    ) -> AsyncGenerator[AnswerEvent]:
        """Stream the answer. The last event is always `AnswerComplete`.

        Questions, passages and answers are never logged, only counts.
        """
        passages = await self._retrieval.search(
            question,
            access,
            top_k=self._max_passages,
            collection_id=collection_id,
            document_ids=document_ids,
        )
        # Before the slow part. A model streams for seconds, and holding a pooled
        # connection that long would let a handful of open answers block every
        # other request.
        await self._uow.release()

        if not passages:
            _log.info("answer.complete", model=None, passages=0, citations=0)
            yield TextDelta(NO_ANSWER_TEXT)
            yield AnswerComplete(model=None)
            return

        citations = 0
        # `aclosing` so that a caller who stops reading stops the generator too,
        # now rather than at garbage collection. With a paid model, an abandoned
        # generation still costs money.
        async with aclosing(self._generator.generate(question, passages)) as events:
            async for event in events:
                if isinstance(event, TextDelta):
                    yield event
                elif isinstance(event, QuotedSpan):
                    citation = resolve_citation(event, passages)
                    if citation is None:
                        # Dropped, not fatal: the text may still be right, and
                        # showing it without the false reference is honest.
                        _log.warning(
                            "answer.citation_rejected",
                            passage_index=event.passage_index,
                            start=event.start,
                            end=event.end,
                        )
                        continue
                    citations += 1
                    yield citation
                elif isinstance(event, GenerationComplete):
                    _log.info(
                        "answer.complete",
                        model=event.model,
                        passages=len(passages),
                        citations=citations,
                        truncated=event.truncated,
                        input_tokens=event.input_tokens,
                        output_tokens=event.output_tokens,
                    )
                    yield AnswerComplete(
                        model=event.model,
                        citations=citations,
                        truncated=event.truncated,
                        input_tokens=event.input_tokens,
                        output_tokens=event.output_tokens,
                    )
