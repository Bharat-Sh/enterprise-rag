"""Reciprocal rank fusion: the order two rankings merge into, and why.

Ordering is what a user sees, so most of these assert on the sequence of ids
rather than on scores. Ties get particular attention because they are the normal
case, not an edge case: first place in either leg earns the same score.
"""

from __future__ import annotations

from uuid import UUID

import pytest

from rag.domain.retrieval import SearchHit, reciprocal_rank_fusion

DOCUMENT = UUID(int=999)


def _ranking(*ids: int, score: float = 0.5) -> list[SearchHit]:
    return [SearchHit(chunk_id=UUID(int=i), score=score, document_id=DOCUMENT) for i in ids]


def _ids(hits: list[SearchHit]) -> list[int]:
    return [hit.chunk_id.int for hit in hits]


class TestRanking:
    def test_a_chunk_both_legs_found_beats_neighbours_only_one_found(self) -> None:
        fused = reciprocal_rank_fusion(_ranking(1, 2), _ranking(3, 2), limit=10)

        assert _ids(fused)[0] == 2

    def test_each_chunk_appears_once(self) -> None:
        fused = reciprocal_rank_fusion(_ranking(1, 2, 3), _ranking(3, 2, 1), limit=10)

        assert sorted(_ids(fused)) == [1, 2, 3]

    def test_the_score_is_the_sum_of_reciprocal_ranks(self) -> None:
        [hit] = reciprocal_rank_fusion(_ranking(1), _ranking(1), limit=1, k=10)

        assert hit.score == pytest.approx(2 / 11)
        assert hit.document_id == DOCUMENT

    def test_input_scores_are_ignored(self) -> None:
        """Sparse dot products are unbounded and must not swamp cosine."""
        quiet = reciprocal_rank_fusion(_ranking(1, 2), _ranking(3, 2), limit=10)
        loud = reciprocal_rank_fusion(_ranking(1, 2), _ranking(3, 2, score=900.0), limit=10)

        assert quiet == loud

    def test_limit_applies_after_fusion(self) -> None:
        """Chunk 9 is last in both legs and still wins, so neither may be cut first."""
        fused = reciprocal_rank_fusion(_ranking(1, 2, 9), _ranking(3, 4, 9), limit=1)

        assert _ids(fused) == [9]


class TestTheConstant:
    """The reason for the default, from docs/adr/0013 section 3."""

    #: Sparse puts an exact identifier first and dense misses it, while 49 other
    #: chunks appear in both legs.
    DENSE = _ranking(*range(1, 51))
    SPARSE = _ranking(100, *range(49, 0, -1))

    def test_the_default_keeps_an_exact_match_on_the_first_page(self) -> None:
        fused = reciprocal_rank_fusion(self.DENSE, self.SPARSE, limit=10)

        assert 100 in _ids(fused)

    def test_the_conventional_value_would_bury_it(self) -> None:
        fused = reciprocal_rank_fusion(self.DENSE, self.SPARSE, limit=10, k=60)

        assert 100 not in _ids(fused)


class TestTies:
    def test_dense_wins_between_two_first_places(self) -> None:
        # The dense winner has the higher id, so falling through to the id
        # comparison would give the opposite answer.
        assert _ids(reciprocal_rank_fusion(_ranking(8), _ranking(1), limit=2)) == [8, 1]

    def test_a_first_place_beats_agreement_that_scores_the_same(self) -> None:
        """1/11 from one leg equals 1/22 + 1/22 from two, at k=10."""
        dense = _ranking(*range(101, 112), 1)
        sparse = _ranking(50, *range(201, 211), 1)

        fused = _ids(reciprocal_rank_fusion(dense, sparse, limit=30, k=10))

        assert fused[:3] == [101, 50, 1]


class TestMissingLegs:
    def test_an_empty_sparse_leg_leaves_the_dense_order(self) -> None:
        assert _ids(reciprocal_rank_fusion(_ranking(3, 1, 2), [], limit=10)) == [3, 1, 2]

    def test_an_empty_dense_leg_leaves_the_sparse_order(self) -> None:
        assert _ids(reciprocal_rank_fusion([], _ranking(3, 1, 2), limit=10)) == [3, 1, 2]

    def test_two_empty_legs_give_nothing(self) -> None:
        assert reciprocal_rank_fusion([], [], limit=10) == []


class TestArguments:
    def test_a_limit_below_one_is_refused(self) -> None:
        with pytest.raises(ValueError, match="limit"):
            reciprocal_rank_fusion(_ranking(1), [], limit=0)

    def test_a_negative_constant_is_refused(self) -> None:
        """At k=-1 the first-ranked chunk divides by zero."""
        with pytest.raises(ValueError, match="k must"):
            reciprocal_rank_fusion(_ranking(1), [], limit=1, k=-1)
