"""The model must never be given a passage the caller may not read.

Asserted on what the generator *received*, not on what came back. A model can
paraphrase, so text that leaked into the prompt might not be recognisable in the
answer.

Per CLAUDE.md these must never be skipped or marked xfail.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pytest

from rag.api.deps import get_answer_generator
from rag.domain.answers import GenerationComplete, QuotedSpan, TextDelta
from tests.integration.conftest import bearer, requires_postgres
from tests.security.test_search_isolation import _index_for, _token, rival

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from rag.core.config import Settings
    from rag.domain.answers import GeneratedEvent
    from rag.domain.retrieval import ScoredChunk

__all__ = ["rival"]  # a fixture, used by name

pytestmark = [pytest.mark.integration, pytest.mark.security, requires_postgres]


class RecordingGenerator:
    def __init__(self) -> None:
        self.received: list[ScoredChunk] = []

    async def generate(
        self, question: str, passages: Sequence[ScoredChunk]
    ) -> AsyncGenerator[GeneratedEvent]:
        self.received.extend(passages)
        yield TextDelta("answer-text-8812")
        # A false claim, so the rejection is logged too.
        yield QuotedSpan(passage_index=0, start=0, end=5, text="false-quote-3391")
        yield GenerationComplete(model="recording")


@pytest.fixture
def generator(api_app: Any) -> RecordingGenerator:
    recording = RecordingGenerator()
    api_app.dependency_overrides[get_answer_generator] = lambda: recording
    return recording


async def _ask(client: Any, token: str, question: str = "What was the revenue?") -> str:
    response = await client.post(
        "/api/v1/answers", headers=bearer(token), json={"question": question}
    )
    assert response.status_code == 200, response.text
    return str(response.text)


class TestTheModelSeesOnlyWhatTheCallerMayRead:
    async def test_another_tenants_passages_are_never_supplied(
        self, api_client, worker, tenant, owner, collection, other_tenant, rival, generator
    ) -> None:
        rival_user, rival_collection = rival
        rival_token = await _token(api_client, other_tenant.slug, rival_user.email)
        await _index_for(
            api_client,
            worker,
            token=rival_token,
            collection_id=str(rival_collection.id),
            title="globex",
        )
        token = await _token(api_client, tenant.slug, owner.email)
        mine = await _index_for(
            api_client, worker, token=token, collection_id=str(collection.id), title="acme"
        )

        await _ask(api_client, token)

        assert {str(p.document_id) for p in generator.received} == {mine}

    async def test_a_document_the_caller_lost_access_to_is_never_supplied(
        self, api_client, worker, tenant, owner, member, collection, generator
    ) -> None:
        owner_token = await _token(api_client, tenant.slug, owner.email)
        member_token = await _token(api_client, tenant.slug, member.email)
        document_id = await _index_for(
            api_client, worker, token=owner_token, collection_id=str(collection.id), title="board"
        )
        await _ask(api_client, member_token)
        assert generator.received, "the member must be able to read it first"
        generator.received.clear()

        restricted = await api_client.put(
            f"/api/v1/documents/{document_id}/acl",
            headers=bearer(owner_token),
            json={"principals": ["role:owner"]},
        )
        assert restricted.status_code in {200, 204}, restricted.text
        await _ask(api_client, member_token)

        assert generator.received == []


class TestNothingSensitiveIsLogged:
    @pytest.fixture
    def api_settings(self, api_settings: Settings) -> Settings:
        # The shared fixture logs at WARNING, which would hide `answer.complete`.
        return api_settings.model_copy(update={"log_level": "INFO"})

    async def test_question_passages_and_answer_stay_out_of_the_log(
        self, api_client, worker, tenant, owner, collection, generator, caplog
    ) -> None:
        token = await _token(api_client, tenant.slug, owner.email)
        await _index_for(
            api_client, worker, token=token, collection_id=str(collection.id), title="acme"
        )

        with caplog.at_level(logging.INFO):
            await _ask(api_client, token, question="question-text-5507 revenue")

        logged = "\n".join(record.getMessage() for record in caplog.records)
        # First, that there was a log to search.
        assert "answer.complete" in logged
        assert "answer.citation_rejected" in logged
        for secret in (
            "question-text-5507",
            "answer-text-8812",
            "false-quote-3391",
            "Quarterly revenue",
        ):
            assert secret not in logged
