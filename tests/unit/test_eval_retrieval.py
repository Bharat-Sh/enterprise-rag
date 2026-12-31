"""The golden set comparison: labels, metrics, and the decision rule.

This script decides a production default, so a bug here is a wrong decision with
a table of numbers to back it up. The expected values are worked out by hand.
"""

from __future__ import annotations

from uuid import UUID

import pytest
from scripts.eval_retrieval import (
    MIN_CHUNKS,
    MIN_QUERIES,
    CorpusChunk,
    EvalError,
    GoldenQuery,
    Label,
    Score,
    bootstrap_interval,
    decide,
    find_blockers,
    locate,
    parse_golden,
    resolve_labels,
    score_ranking,
)

GOLDEN = """
[[query]]
id = "claims"
kind = "paraphrase"
text = "When are receipts due?"

[[query.relevant]]
document = "expenses.md"
quote = "within thirty days"
"""


def _id(number: int) -> UUID:
    return UUID(int=number)


def _holders(*numbers: int) -> frozenset[UUID]:
    return frozenset(map(_id, numbers))


class TestParsing:
    def test_a_query_and_its_labels_are_read(self) -> None:
        [query] = parse_golden(GOLDEN)

        assert (query.id, query.kind) == ("claims", "paraphrase")
        assert query.relevant == (Label("expenses.md", "within thirty days"),)

    @pytest.mark.parametrize(
        ("raw", "complaint"),
        [
            ("", "no queries"),
            ("[[query", "not valid TOML"),
            (GOLDEN + GOLDEN, "Repeated query ids: claims"),
            (GOLDEN.replace("paraphrase", "hard"), "kind must be one of"),
            (GOLDEN.replace('id = "claims"', ""), "has no 'id' field"),
            (GOLDEN.replace("When are receipts due?", " "), "needs a text"),
        ],
    )
    def test_a_malformed_set_is_refused(self, raw: str, complaint: str) -> None:
        with pytest.raises(EvalError, match=complaint):
            parse_golden(raw)


class TestLocatingQuotes:
    def test_line_breaks_in_the_document_do_not_matter(self) -> None:
        text = "Claims are due within\n  thirty days."

        start, end = locate("within thirty days", text)

        assert text[start:end] == "within\n  thirty days"

    def test_punctuation_is_literal(self) -> None:
        with pytest.raises(EvalError, match="0 times"):
            locate("a.c", "abc")

    def test_an_ambiguous_quote_is_refused(self) -> None:
        with pytest.raises(EvalError, match="2 times"):
            locate("the", "the cat and the dog")


class TestResolvingLabels:
    TEXT = "alpha beta gamma delta"
    #: Overlapping, as real neighbouring chunks are: both contain "beta".
    CHUNKS = (
        CorpusChunk(_id(1), "a.md", 0, "alpha beta", 0, 10),
        CorpusChunk(_id(2), "a.md", 1, "beta gamma delta", 6, 22),
    )

    def _resolve(self, *quotes: str, document: str = "a.md"):
        labels = tuple(Label(document, quote) for quote in quotes)
        query = GoldenQuery("q", "mixed", "?", labels)
        return resolve_labels([query], {"a.md": self.TEXT}, self.CHUNKS)["q"]

    def test_every_chunk_holding_the_passage_counts(self) -> None:
        assert self._resolve("beta", "gamma") == (_holders(1, 2), _holders(2))

    def test_a_passage_split_across_chunks_is_refused(self) -> None:
        with pytest.raises(EvalError, match="no single chunk"):
            self._resolve("alpha beta gamma")

    def test_all_problems_are_reported_together(self) -> None:
        with pytest.raises(EvalError) as caught:
            self._resolve("missing", "alpha beta gamma")

        assert "0 times" in str(caught.value)
        assert "no single chunk" in str(caught.value)

    def test_an_unknown_document_is_refused(self) -> None:
        with pytest.raises(EvalError, match="no such document"):
            self._resolve("beta", document="b.md")


class TestScoring:
    def test_the_first_relevant_rank_sets_the_reciprocal_rank(self) -> None:
        assert score_ranking([_id(9), _id(8), _id(1)], (_holders(1),)) == Score(1.0, 1 / 3)

    def test_recall_counts_passages_found(self) -> None:
        score = score_ranking([_id(1)], (_holders(1), _holders(2)))

        assert score == Score(recall=0.5, reciprocal_rank=1.0)

    def test_two_chunks_holding_one_passage_are_one_success(self) -> None:
        assert score_ranking([_id(1), _id(2)], (_holders(1, 2), _holders(3))).recall == 0.5

    def test_an_eleventh_place_does_not_count(self) -> None:
        ranking = [*map(_id, range(100, 110)), _id(1)]

        assert score_ranking(ranking, (_holders(1),)) == Score(0.0, 0.0)


class TestBootstrap:
    def test_it_is_repeatable(self) -> None:
        differences = [0.5, 0.0, -0.25, 1.0] * 10

        assert bootstrap_interval(differences) == bootstrap_interval(differences)

    def test_it_brackets_the_mean_and_roughly_matches_theory(self) -> None:
        # Mean 0.5 and standard error 0.05, so about 0.5 +/- 1.96 * 0.05.
        low, high = bootstrap_interval([0.0, 1.0] * 50)

        assert low == pytest.approx(0.402, abs=0.02)
        assert high == pytest.approx(0.598, abs=0.02)


class TestTheRule:
    """ADR-0013 section 5. If one of these is in the way, the rule changed."""

    MISS = Score(1.0, 0.5)
    TOP = Score(1.0, 1.0)

    def test_a_clear_improvement_enables_hybrid(self) -> None:
        assert decide([self.MISS] * 40, [self.TOP] * 40).enable_hybrid is True

    def test_no_difference_does_not(self) -> None:
        assert decide([self.TOP] * 40, [self.TOP] * 40).enable_hybrid is False

    def test_an_improvement_within_the_noise_does_not(self) -> None:
        # Two queries better and one worse: positive on average, and not evidence.
        dense = [self.MISS, self.MISS, self.TOP] + [self.TOP] * 37
        hybrid = [self.TOP, self.TOP, self.MISS] + [self.TOP] * 37

        assert decide(dense, hybrid).enable_hybrid is False

    def test_better_ranking_cannot_buy_lower_recall(self) -> None:
        hybrid = [self.TOP] * 39 + [Score(0.0, 0.0)]

        assert decide([self.MISS] * 40, hybrid).enable_hybrid is False

    def test_inadequate_inputs_give_no_verdict_however_good_the_numbers(self) -> None:
        verdict = decide([self.MISS] * 40, [self.TOP] * 40, blockers=["too small"])

        assert verdict.enable_hybrid is None
        assert verdict.reasons == ("too small",)


class TestBlockers:
    QUERIES = tuple(
        GoldenQuery(str(i), ("paraphrase", "identifier", "mixed")[i % 3], "?", ())
        for i in range(MIN_QUERIES)
    )

    def _find(self, queries=QUERIES, *, chunks=MIN_CHUNKS, model="BAAI/bge-m3", tokenizer="bge-m3"):
        return find_blockers(
            queries, chunk_count=chunks, embedding_model=model, tokenizer=tokenizer
        )

    def test_adequate_inputs_have_none(self) -> None:
        assert self._find() == []

    def test_each_shortfall_is_named(self) -> None:
        assert "stub" in self._find(model="stub")[0]
        assert "estimator" in self._find(tokenizer="heuristic")[0]
        assert "chunks" in self._find(chunks=MIN_CHUNKS - 1)[0]
        assert "39 queries" in self._find(self.QUERIES[1:])[0]

    def test_every_kind_of_query_must_be_present(self) -> None:
        only_one = [GoldenQuery(str(i), "mixed", "?", ()) for i in range(MIN_QUERIES)]

        assert self._find(only_one) == ["No queries of kind: paraphrase, identifier"]
