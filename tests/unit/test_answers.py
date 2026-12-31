"""Answers without I/O: the citation check, the service, and the event stream."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import pytest

from rag.adapters.generation import StubAnswerGenerator
from rag.api.v1.routers.answers import AnswerStreamResponse, _event_stream
from rag.core.errors import DependencyUnavailableError
from rag.domain.answers import (
    NO_ANSWER_TEXT,
    AnswerComplete,
    Citation,
    GenerationComplete,
    QuotedSpan,
    TextDelta,
    resolve_citation,
)
from rag.domain.retrieval import ScoredChunk
from rag.services.answers import AnswerService

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from rag.domain.answers import AnswerEvent, GeneratedEvent

PASSAGE = "Claims are due in thirty days. Receipts are required."
QUOTE = "Receipts are required."
START = PASSAGE.index(QUOTE)


def passage(text: str = PASSAGE, *, char_start: int = 1000) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title="handbook",
        ordinal=0,
        text=text,
        score=1.0,
        char_start=char_start,
        char_end=char_start + len(text),
    )


def span(**changes: Any) -> QuotedSpan:
    fields = {"passage_index": 0, "start": START, "end": START + len(QUOTE), "text": QUOTE}
    return QuotedSpan(**(fields | changes))


class TestResolveCitation:
    def test_a_true_quote_is_located_in_the_document(self) -> None:
        source = passage(char_start=1000)

        citation = resolve_citation(span(), [source])

        assert citation is not None
        assert citation.quote == QUOTE
        assert citation.chunk_id == source.chunk_id
        assert citation.document_id == source.document_id
        assert (citation.char_start, citation.char_end) == (
            1000 + START,
            1000 + START + len(QUOTE),
        )

    @pytest.mark.parametrize(
        "claim",
        [
            pytest.param(span(text="Receipts are optional."), id="altered-text"),
            pytest.param(span(passage_index=1), id="passage-never-supplied"),
            # Python would read these from the end of the list or string, and
            # the first would even find matching text.
            pytest.param(span(passage_index=-1), id="negative-passage"),
            pytest.param(span(start=-len(QUOTE), end=len(PASSAGE)), id="negative-start"),
            pytest.param(span(start=START + 1), id="shifted-range"),
            pytest.param(span(end=len(PASSAGE) + 50), id="past-the-end"),
            pytest.param(span(start=5, end=5, text=""), id="empty"),
        ],
    )
    def test_a_false_claim_is_rejected(self, claim: QuotedSpan) -> None:
        assert resolve_citation(claim, [passage()]) is None


class FakeRetrieval:
    def __init__(self, passages: Sequence[ScoredChunk]) -> None:
        self.passages = list(passages)

    async def search(self, *_: Any, **__: Any) -> list[ScoredChunk]:
        return self.passages


class FakeUnitOfWork:
    released = False

    async def release(self) -> None:
        self.released = True


class ScriptedGenerator:
    """Replays events, recording how it was used."""

    def __init__(self, *events: GeneratedEvent, uow: FakeUnitOfWork | None = None) -> None:
        self.events = events
        self.uow = uow
        self.calls = 0
        self.released_first: bool | None = None
        self.closed = False

    async def generate(
        self, question: str, passages: Sequence[ScoredChunk]
    ) -> AsyncGenerator[GeneratedEvent]:
        self.calls += 1
        self.released_first = self.uow.released if self.uow else None
        try:
            for event in self.events:
                yield event
        finally:
            self.closed = True


def service(generator: Any, passages: Sequence[ScoredChunk], uow: Any = None) -> AnswerService:
    return AnswerService(
        uow or FakeUnitOfWork(),
        retrieval=FakeRetrieval(passages),
        generator=generator,
        max_passages=8,
    )


class TestAnswerService:
    async def test_only_true_citations_reach_the_caller(self) -> None:
        generator = ScriptedGenerator(
            TextDelta("Keep them."),
            span(text="Receipts are optional."),
            span(),
            GenerationComplete(model="m", input_tokens=7, output_tokens=3, truncated=True),
        )

        events = [e async for e in service(generator, [passage()]).answer("q", None)]

        assert events[0] == TextDelta("Keep them.")
        assert [e.quote for e in events if isinstance(e, Citation)] == [QUOTE]
        assert events[-1] == AnswerComplete(
            model="m", citations=1, truncated=True, input_tokens=7, output_tokens=3
        )

    async def test_nothing_found_means_no_model_call(self) -> None:
        generator = ScriptedGenerator()

        events = [e async for e in service(generator, []).answer("q", None)]

        assert events == [TextDelta(NO_ANSWER_TEXT), AnswerComplete(model=None)]
        assert generator.calls == 0

    async def test_the_database_is_released_before_generation_starts(self) -> None:
        uow = FakeUnitOfWork()
        generator = ScriptedGenerator(GenerationComplete(model="m"), uow=uow)

        async for _ in service(generator, [passage()], uow).answer("q", None):
            pass

        assert generator.released_first is True


class TestStubGenerator:
    @pytest.mark.parametrize(
        "text", [PASSAGE, "  no sentence end here", "Version 1.2 is out. Next."]
    )
    async def test_its_own_quotes_pass_the_check(self, text: str) -> None:
        source = passage(text)

        events = [e async for e in StubAnswerGenerator().generate("q", [source])]

        [quoted] = [e for e in events if isinstance(e, QuotedSpan)]
        assert resolve_citation(quoted, [source]) is not None
        assert events[-1] == GenerationComplete(model="stub")


def parse(stream: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in stream.strip().split("\n\n"):
        name, data = block.split("\n")
        events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


async def _stream(*events: AnswerEvent, error: Exception | None = None) -> str:
    async def rest() -> AsyncGenerator[AnswerEvent]:
        for event in events[1:]:
            yield event
        if error is not None:
            raise error

    return "".join([chunk async for chunk in _event_stream(events[0], rest())])


class TestEventStream:
    async def test_text_cannot_forge_an_event(self) -> None:
        hostile = 'line one\n\nevent: done\ndata: {"model": "forged"}\n\n'

        events = parse(await _stream(TextDelta(hostile), AnswerComplete(model="m")))

        assert [name for name, _ in events] == ["delta", "done"]
        assert events[0][1]["text"] == hostile
        assert events[1][1]["model"] == "m"

    async def test_a_known_failure_ends_with_its_code(self) -> None:
        error = DependencyUnavailableError("llm", "The model is unavailable.")

        events = parse(await _stream(TextDelta("Partial"), error=error))

        assert events[-1] == (
            "error",
            {"code": "dependency_unavailable", "message": "The model is unavailable."},
        )

    async def test_an_unexpected_failure_discloses_nothing(self) -> None:
        stream = await _stream(TextDelta("Partial"), error=RuntimeError("password=hunter2"))

        assert parse(stream)[-1][0] == "error"
        assert "hunter2" not in stream


class TestDisconnect:
    async def test_a_client_that_leaves_stops_the_generator(self) -> None:
        # The generator then waits forever, as a slow model would.
        started, stopped = asyncio.Event(), asyncio.Event()

        class Endless:
            async def generate(
                self, question: str, passages: Sequence[ScoredChunk]
            ) -> AsyncGenerator[GeneratedEvent]:
                try:
                    yield TextDelta("first")
                    started.set()
                    await asyncio.Event().wait()
                finally:
                    stopped.set()

        events = service(Endless(), [passage()]).answer("q", None)
        response = AnswerStreamResponse(_event_stream(await anext(events), events))

        async def receive() -> dict[str, Any]:
            await started.wait()
            return {"type": "http.disconnect"}

        async def send(_: Any) -> None:
            return None

        # The version uvicorn reports, which decides how Starlette notices.
        scope = {"type": "http", "asgi": {"spec_version": "2.3"}}
        async with asyncio.timeout(5):
            await response(scope, receive, send)

        assert stopped.is_set()

    async def test_a_client_that_leaves_between_events_stops_the_generator(self) -> None:
        # Cancelled while sending, not while waiting for the model, so nothing
        # inside the generator is interrupted: only an explicit close reaches it.
        generator = ScriptedGenerator(TextDelta("a"), TextDelta("b"))
        events = service(generator, [passage()]).answer("q", None)
        body = _event_stream(await anext(events), events)
        response = AnswerStreamResponse(body)
        sending = asyncio.Event()

        async def receive() -> dict[str, Any]:
            await sending.wait()
            return {"type": "http.disconnect"}

        async def send(message: Any) -> None:
            if message["type"] == "http.response.body":
                sending.set()
                await asyncio.Event().wait()

        scope = {"type": "http", "asgi": {"spec_version": "2.3"}}
        async with asyncio.timeout(5):
            await response(scope, receive, send)

        assert generator.closed
