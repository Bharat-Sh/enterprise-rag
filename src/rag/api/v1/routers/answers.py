"""Answers — a question in, a stream of server-sent events out.

Events are `delta`, `citation`, then exactly one `done` or `error`. A stream that
ends with neither was cut off, and a client must treat it as incomplete.

`POST` for the same reason as `/search`: a question is user text and does not
belong in a URL. Browsers' `EventSource` only sends `GET`, so web clients read
the response body with `fetch`.
"""

from __future__ import annotations

from contextlib import aclosing
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Depends, status
from fastapi.responses import StreamingResponse

from rag.api.deps import AnswerRateLimit, AnswerServiceDep, TenantRateLimit, require
from rag.api.schemas.answers import (
    AnswerRequest,
    CitationEvent,
    DeltaEvent,
    DoneEvent,
    ErrorEvent,
)
from rag.core.errors import RAGError
from rag.core.logging import get_logger
from rag.domain.access import AuthenticatedPrincipal
from rag.domain.answers import Citation, TextDelta
from rag.domain.authz import Permission

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from pydantic import BaseModel
    from starlette.types import Receive, Scope, Send

    from rag.domain.answers import AnswerEvent

_log = get_logger(__name__)

router = APIRouter(
    prefix="/answers", tags=["answers"], dependencies=[TenantRateLimit, AnswerRateLimit]
)

AskerDep = Annotated[AuthenticatedPrincipal, Depends(require(Permission.ANSWER_GENERATE))]


def _encode(name: str, payload: BaseModel) -> str:
    # JSON escapes newlines, so answer text cannot end an event early or forge
    # another one.
    return f"event: {name}\ndata: {payload.model_dump_json()}\n\n"


def _encode_event(event: AnswerEvent) -> str:
    if isinstance(event, TextDelta):
        return _encode("delta", DeltaEvent(text=event.text))
    if isinstance(event, Citation):
        return _encode(
            "citation",
            CitationEvent(
                chunk_id=event.chunk_id,
                document_id=event.document_id,
                document_title=event.document_title,
                quote=event.quote,
                char_start=event.char_start,
                char_end=event.char_end,
            ),
        )
    return _encode(
        "done",
        DoneEvent(
            model=event.model,
            citations=event.citations,
            truncated=event.truncated,
            input_tokens=event.input_tokens,
            output_tokens=event.output_tokens,
        ),
    )


async def _event_stream(
    first: AnswerEvent, rest: AsyncGenerator[AnswerEvent]
) -> AsyncGenerator[str]:
    """Encode events, turning a failure into an `error` event.

    The status line has already gone out as 200, so the exception handlers in
    `rag.api.errors` can no longer help.
    """
    async with aclosing(rest):
        yield _encode_event(first)
        try:
            async for event in rest:
                yield _encode_event(event)
        except RAGError as exc:
            _log.warning("answer.failed_mid_stream", code=exc.code, exc_info=exc)
            yield _encode("error", ErrorEvent(code=exc.code, message=exc.message))
        except Exception as exc:
            # A bug. Log it all, disclose nothing.
            _log.error("answer.failed_mid_stream", code=RAGError.code, exc_info=exc)
            yield _encode("error", ErrorEvent(code=RAGError.code, message=RAGError.default_message))


class AnswerStreamResponse(StreamingResponse):
    """A streaming response that stops the work behind it when the client leaves.

    Starlette stops *reading* the body on a disconnect but does not close it, so
    the model call would run on until garbage collection.
    """

    media_type = "text/event-stream"

    def __init__(self, events: AsyncGenerator[str]) -> None:
        super().__init__(
            events,
            # `no-store`: the content is filtered for one caller. The second
            # header stops nginx collecting the stream into one response.
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )
        self._events = events

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async with aclosing(self._events):
            await super().__call__(scope, receive, send)


@router.post(
    "",
    # Stated because FastAPI otherwise reads it from the response class's
    # constructor, which here has none, and the OpenAPI schema fails to build.
    status_code=status.HTTP_200_OK,
    response_class=AnswerStreamResponse,
    summary="Answer a question from indexed documents",
    description=(
        "Searches the documents the caller may read, then streams an answer as "
        "server-sent events: `delta` (text), `citation` (a quote checked against "
        "the source document), then one `done` or `error`. A stream that ends "
        "with neither is incomplete."
    ),
    responses={
        status.HTTP_200_OK: {
            "description": "The event stream.",
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "A model or the vector index is unavailable."
        },
    },
)
async def create_answer(
    body: AnswerRequest,
    principal: AskerDep,
    service: AnswerServiceDep,
) -> AnswerStreamResponse:
    events = service.answer(
        body.question,
        principal.access,
        collection_id=body.collection_id,
        document_ids=body.document_ids,
    )
    # Wait for the first event before committing to a 200, so that anything that
    # fails up front is an ordinary 4xx or 5xx rather than a broken stream.
    first = await anext(events)
    return AnswerStreamResponse(_event_stream(first, events))


__all__ = ["router"]
