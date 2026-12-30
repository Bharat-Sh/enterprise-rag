"""What goes into the vector index, and what comes back out.

These types are the vocabulary of the retrieval path. Like `rag.domain.embedding`
they know nothing about Qdrant — swapping to pgvector (ADR-0001's stated escape
hatch) changes an adapter, not this module.

The payload is deliberately thin
--------------------------------
`VectorPoint` carries only what a *filter* needs: the tenant, the ACL, and the
identifiers a caller might narrow by. It does **not** carry the chunk's text.

That is a security property, not a storage saving. Results are hydrated from
Postgres by `ChunkRepository.get_many`, which re-applies the access filter — so
if the index ever drifts and a deleted or re-permissioned document's vectors
survive, the match produces no row and the result disappears. An orphaned vector
degrades recall; it cannot disclose anything. Copying text into the payload
would trade that away for one saved query, and would put every customer's
content in a second system that has no row-level security.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import TYPE_CHECKING
from uuid import UUID

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rag.domain.embedding import Embedding

__all__ = [
    "RRF_K",
    "ScoredChunk",
    "SearchHit",
    "SearchMode",
    "VectorPoint",
    "reciprocal_rank_fusion",
]

#: How much agreement between the two rankings outweighs one ranking's strong
#: opinion: first place in one leg beats a chunk both legs found below rank
#: ``k + 2``. The conventional 60 was rejected. With 50 candidates per leg it
#: means any chunk found by both beats any chunk found by one, which buries the
#: exact-identifier match hybrid search exists to surface (docs/adr/0013).
RRF_K = 10


class SearchMode(StrEnum):
    """Which of a chunk's two vectors a search ranks by.

    An operator's choice, never a caller's: exposing it on `/search` would turn
    a ranking detail into an API contract (docs/adr/0013).
    """

    DENSE = "dense"
    #: Dense and sparse, merged by `reciprocal_rank_fusion`.
    HYBRID = "hybrid"


@dataclass(frozen=True, slots=True)
class VectorPoint:
    """One chunk, ready to be written to the index.

    `chunk_id` is also the point id in the store. Deterministic on purpose
    (ADR-0001): re-indexing the same chunk overwrites rather than duplicating,
    which is what makes the whole write path safe to retry after a crash without
    any bookkeeping about what got as far as being written.
    """

    chunk_id: UUID
    tenant_id: UUID
    document_id: UUID
    ordinal: int
    embedding: Embedding
    #: Copied from the chunk row, which copied it from the document. This is the
    #: value the pre-filter matches against (docs/adr/0006).
    acl_principals: tuple[str, ...] = ()
    collection_id: UUID | None = None
    #: Stamped so a model migration can find rows still carrying the old one.
    embedding_model: str | None = None
    embedding_version: str | None = None


@dataclass(frozen=True, slots=True)
class SearchHit:
    """A match, as the vector store knows it: an id and a score.

    Nothing else, because nothing else is in the index. `score` is comparable
    only within one result set — cosine similarity in dense mode, a fused rank
    in hybrid — so it is for ordering and never for thresholding against a constant.
    """

    chunk_id: UUID
    score: float
    document_id: UUID


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    """A hit after hydration from Postgres: the text, and where it came from.

    Assembled by `rag.services.retrieval`, which is also where the second access
    check happens. Two separate objects rather than one mutable one, so it is
    impossible to hold something that has a score but has not yet been
    authorised.
    """

    chunk_id: UUID
    document_id: UUID
    document_title: str
    ordinal: int
    text: str
    score: float
    char_start: int
    char_end: int
    metadata: dict[str, object] = field(default_factory=dict)


def reciprocal_rank_fusion(
    dense: Sequence[SearchHit],
    sparse: Sequence[SearchHit],
    *,
    limit: int,
    k: int = RRF_K,
) -> list[SearchHit]:
    """Merge two rankings, best first, into one of at most `limit` hits.

    A chunk at rank `r` (from 1) in a leg earns ``1 / (k + r)``, summed over the
    legs that found it. Only rank counts: cosine similarities and sparse dot
    products are on unrelated scales, so combining the scores themselves was
    rejected. The returned `score` is the fused one.

    Both inputs must already be filtered by tenant and ACL. This function sees
    ids and cannot tell whether a caller may read them.

    Done here rather than by Qdrant because the pinned server fixes `k` and
    leaves ties unordered (docs/adr/0013). Ties are routine, since first place
    in either leg earns the same score, so the order is made total: better
    single-leg rank, then dense rank, then chunk id.
    """
    if limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    if k < 0:
        raise ValueError(f"k must not be negative, got {k}")

    dense_ranks = {hit.chunk_id: rank for rank, hit in enumerate(dense, start=1)}
    sparse_ranks = {hit.chunk_id: rank for rank, hit in enumerate(sparse, start=1)}
    # Sorts after every real rank, for chunks a leg did not return.
    absent = max(len(dense), len(sparse)) + 1

    fused: list[SearchHit] = []
    for hit in {hit.chunk_id: hit for hit in (*dense, *sparse)}.values():
        ranks = [legs[hit.chunk_id] for legs in (dense_ranks, sparse_ranks) if hit.chunk_id in legs]
        fused.append(replace(hit, score=sum(1 / (k + rank) for rank in ranks)))

    def order(hit: SearchHit) -> tuple[float, int, int, UUID]:
        dense_rank = dense_ranks.get(hit.chunk_id, absent)
        sparse_rank = sparse_ranks.get(hit.chunk_id, absent)
        return (-hit.score, min(dense_rank, sparse_rank), dense_rank, hit.chunk_id)

    return sorted(fused, key=order)[:limit]
