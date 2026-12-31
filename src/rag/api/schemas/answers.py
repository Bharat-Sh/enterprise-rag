"""Request and event shapes for `/answers`."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, Field

__all__ = ["AnswerRequest", "CitationEvent", "DeltaEvent", "DoneEvent", "ErrorEvent"]


class AnswerRequest(BaseModel):
    """A question, and optional narrowing.

    As with `SearchRequest`, nothing here identifies the caller. The number of
    passages is not a field either: it sets the cost of the call, so it belongs to
    the operator.
    """

    question: str = Field(min_length=1, max_length=4096)
    collection_id: UUID | None = None
    document_ids: list[UUID] | None = Field(default=None, max_length=100)


class DeltaEvent(BaseModel):
    """`event: delta` — append `text` to the answer."""

    text: str


class CitationEvent(BaseModel):
    """`event: citation` — a checked quote supporting the text just sent."""

    chunk_id: UUID
    document_id: UUID
    document_title: str
    quote: str
    #: Offsets into the document's extracted text.
    char_start: int
    char_end: int


class DoneEvent(BaseModel):
    """`event: done` — the answer is complete."""

    #: `null` when nothing was found, so no model was called.
    model: str | None
    citations: int
    #: The answer hit the output limit and may stop mid-sentence.
    truncated: bool
    input_tokens: int
    output_tokens: int


class ErrorEvent(BaseModel):
    """`event: error` — it failed part-way. Text already sent is incomplete."""

    code: str
    message: str
