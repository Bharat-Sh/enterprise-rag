"""Ask a question over HTTP and read back the stream.

Uses the stand-in generator, so everything except the model itself is real.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest

from rag.api.deps import get_answer_generator
from rag.core.errors import DependencyUnavailableError
from rag.domain.answers import GenerationComplete, TextDelta
from tests.integration.conftest import bearer, requires_postgres
from tests.integration.test_search import HANDBOOK, _index, _token
from tests.unit.test_answers import parse

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from httpx import AsyncClient, Response

    from rag.core.config import Settings
    from rag.domain.answers import GeneratedEvent
    from rag.domain.retrieval import ScoredChunk

pytestmark = [pytest.mark.integration, requires_postgres]

ANSWERS = "/api/v1/answers"


async def _ask(client: AsyncClient, token: str, **body: Any) -> Response:
    return await client.post(
        ANSWERS, headers=bearer(token), json={"question": "When are claims due?"} | body
    )


class TestAsking:
    async def test_the_answer_cites_an_exact_place_in_the_document(
        self, api_client, worker, tenant, member, collection
    ) -> None:
        token = await _token(api_client, tenant, member)
        document_id = await _index(api_client, token, worker, str(collection.id))

        response = await _ask(api_client, token)

        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["cache-control"] == "no-store"
        events = parse(response.text)
        assert events[-1][0] == "done"
        assert events[-1][1]["model"] == "stub"
        [citation] = [data for name, data in events if name == "citation"]
        assert citation["document_id"] == document_id
        # The offsets are into the uploaded document, not the chunk.
        assert HANDBOOK[citation["char_start"] : citation["char_end"]] == citation["quote"]

    async def test_nothing_found_is_an_answer_not_an_error(
        self, api_client, tenant, member
    ) -> None:
        token = await _token(api_client, tenant, member)

        events = parse((await _ask(api_client, token)).text)

        assert [name for name, _ in events] == ["delta", "done"]
        assert events[-1][1]["model"] is None

    async def test_a_blank_question_is_rejected_before_the_stream_opens(
        self, api_client, tenant, member
    ) -> None:
        token = await _token(api_client, tenant, member)

        response = await _ask(api_client, token, question="   ")

        assert response.status_code == 400
        assert response.json()["code"] == "invalid_input"


class FailingGenerator:
    def __init__(self, *before: GeneratedEvent) -> None:
        self.before = before

    async def generate(
        self, question: str, passages: Sequence[ScoredChunk]
    ) -> AsyncGenerator[GeneratedEvent]:
        for event in self.before:
            yield event
        raise DependencyUnavailableError("llm")


class TestFailuresSplitAtTheFirstByte:
    async def test_before_it_the_client_gets_an_http_error(
        self, api_app, api_client, worker, tenant, member, collection
    ) -> None:
        token = await _token(api_client, tenant, member)
        await _index(api_client, token, worker, str(collection.id))
        api_app.dependency_overrides[get_answer_generator] = lambda: FailingGenerator()

        response = await _ask(api_client, token)

        assert response.status_code == 503
        assert response.json()["code"] == "dependency_unavailable"

    async def test_after_it_the_client_gets_an_error_event(
        self, api_app, api_client, worker, tenant, member, collection
    ) -> None:
        token = await _token(api_client, tenant, member)
        await _index(api_client, token, worker, str(collection.id))
        api_app.dependency_overrides[get_answer_generator] = lambda: FailingGenerator(
            TextDelta("Partial")
        )

        response = await _ask(api_client, token)

        assert response.status_code == 200
        assert [name for name, _ in parse(response.text)] == ["delta", "error"]


class TestOpenAnswersDoNotHoldConnections:
    POOL = 2

    @pytest.fixture
    def api_settings(self, api_settings: Settings) -> Settings:
        database = api_settings.database.model_copy(
            update={"pool_size": self.POOL, "max_overflow": 0}
        )
        return api_settings.model_copy(update={"database": database})

    async def test_more_answers_can_be_open_than_there_are_connections(
        self, api_app, api_client, worker, tenant, member, collection
    ) -> None:
        # Nobody finishes until everybody has started. If an open answer held its
        # connection, the third could never start.
        everyone = asyncio.Barrier(self.POOL + 2)

        class Waiting:
            async def generate(
                self, question: str, passages: Sequence[ScoredChunk]
            ) -> AsyncGenerator[GeneratedEvent]:
                yield TextDelta("open")
                await everyone.wait()
                yield GenerationComplete(model="waiting")

        token = await _token(api_client, tenant, member)
        await _index(api_client, token, worker, str(collection.id))
        api_app.dependency_overrides[get_answer_generator] = Waiting

        async with asyncio.timeout(20):
            responses = await asyncio.gather(
                *(_ask(api_client, token) for _ in range(self.POOL + 2))
            )

        assert [parse(r.text)[-1][0] for r in responses] == ["done"] * (self.POOL + 2)


class TestAnswersHaveTheirOwnLimit:
    @pytest.fixture
    def api_settings(self, api_settings: Settings) -> Settings:
        limits = api_settings.rate_limit.model_copy(
            update={"answers_per_minute": 1, "answer_burst": 1}
        )
        return api_settings.model_copy(update={"rate_limit": limits})

    async def test_reaching_it_leaves_search_working(self, api_client, tenant, member) -> None:
        token = await _token(api_client, tenant, member)

        assert (await _ask(api_client, token)).status_code == 200
        refused = await _ask(api_client, token)
        search = await api_client.post(
            "/api/v1/search", headers=bearer(token), json={"query": "claims"}
        )

        assert refused.status_code == 429
        assert int(refused.headers["retry-after"]) > 0
        assert search.status_code == 200
