"""What an answer is made of, and the check every citation must pass.

Two sets of events, on purpose. A generator produces `GeneratedEvent`s, whose
`QuotedSpan`s are only *claims* about where a quote came from. A caller receives
`AnswerEvent`s, whose `Citation`s have been checked. The only way from one to the
other is `resolve_citation`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence
    from uuid import UUID

    from rag.domain.retrieval import ScoredChunk

__all__ = [
    "NO_ANSWER_TEXT",
    "AnswerComplete",
    "AnswerEvent",
    "Citation",
    "GeneratedEvent",
    "GenerationComplete",
    "QuotedSpan",
    "TextDelta",
    "resolve_citation",
]

#: Sent when retrieval finds nothing. It must not hint that documents were
#: withheld: "nothing matched" and "nothing you may read matched" look the same.
NO_ANSWER_TEXT = "I could not find anything in the available documents that answers this."


@dataclass(frozen=True, slots=True)
class TextDelta:
    """The next piece of answer text."""

    text: str


@dataclass(frozen=True, slots=True)
class QuotedSpan:
    """A generator's claim that `text` is `passages[passage_index].text[start:end]`."""

    passage_index: int
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class GenerationComplete:
    """The generator finished. Always its last event."""

    model: str
    #: Cut off by the output limit, so the text may stop mid-sentence.
    truncated: bool = False
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True, slots=True)
class Citation:
    """A checked quote, located in the original document."""

    chunk_id: UUID
    document_id: UUID
    document_title: str
    quote: str
    #: Offsets into the document's extracted text, not into the chunk.
    char_start: int
    char_end: int


@dataclass(frozen=True, slots=True)
class AnswerComplete:
    """The answer finished. Always the last event."""

    #: `None` when no model was called because nothing was retrieved.
    model: str | None
    citations: int = 0
    truncated: bool = False
    input_tokens: int = 0
    output_tokens: int = 0


type GeneratedEvent = TextDelta | QuotedSpan | GenerationComplete
type AnswerEvent = TextDelta | Citation | AnswerComplete


def resolve_citation(span: QuotedSpan, passages: Sequence[ScoredChunk]) -> Citation | None:
    """Turn a claimed quote into a citation, or `None` if the claim is false.

    Proves that the quoted text exists where the citation points. It does not
    prove that the quote supports the sentence beside it.
    """
    # Checked explicitly because Python would accept a negative index or offset
    # and quietly count from the end.
    if not 0 <= span.passage_index < len(passages):
        return None
    passage = passages[span.passage_index]
    if not 0 <= span.start < span.end <= len(passage.text):
        return None
    if passage.text[span.start : span.end] != span.text:
        return None

    return Citation(
        chunk_id=passage.chunk_id,
        document_id=passage.document_id,
        document_title=passage.document_title,
        quote=span.text,
        char_start=passage.char_start + span.start,
        char_end=passage.char_start + span.end,
    )
