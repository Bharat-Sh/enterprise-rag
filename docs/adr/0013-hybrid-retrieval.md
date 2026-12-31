# ADR-0013 — Hybrid retrieval: fuse in our code, and measure before enabling

- **Status:** Accepted
- **Date:** 2026-12-31
- **Milestone:** M6
- **Extends:** ADR-0012 (sparse vectors are written and unread) and **departs
  from** its expectation that fusion would run inside Qdrant. See section 2.

## Context

Search is dense-only. Dense vectors match on meaning and are weak on exact
tokens: error codes, part numbers, surnames, clause references. BGE-M3's sparse
vectors cover that case, and every chunk indexed since M5 already has one unless
its text produced no sparse terms. M6 is therefore a query change, with no
re-embedding.

Two questions remain: where the two rankings are combined, and how we find out
whether combining them helps.

## Decision

1. Run a dense and a sparse search in one batched request, **each carrying the
   complete tenant and ACL filter**.
2. Combine them with reciprocal rank fusion (RRF) in a pure function in
   `rag.domain`, not in Qdrant.
3. Ship behind a setting that **defaults to dense-only**.
4. Change that default only if a golden set passes a rule written down before
   the measurement (section 5).

---

## 1. Two filtered searches, one request

`query_batch_points` sends both searches in one round trip. Verified to work in
embedded local mode. Both legs use the filter from `build_search_filter`, which
remains the only place a search filter is built.

Each leg fetches `max(50, top_k)` candidates. A chunk ranked 30th by both legs
may belong in the top ten, and fusion cannot promote what it never received.

If the query's sparse vector is empty (pure punctuation, for example), the
sparse leg is skipped and the dense ranking is used alone.

## 2. Fusion runs in the domain, not in Qdrant

ADR-0012 expected server-side `FusionQuery(RRF)`. Checking it against the server
we pin, `v1.12.4`, turned up several problems.

**An isolation hazard that differs by environment.** With prefetches, a filter
can be placed on the outer query, on each prefetch, or both. The `v1.12.4`
source propagates the outer filter into the prefetches. Embedded local mode does
not: in a probe, an outer-only filter **returned another tenant's point**. The
same code would be safe in CI and unsafe locally. Filtering every prefetch fixes
it, but the safe and unsafe versions look nearly identical in review. Two plain
filtered searches have no outer query to get wrong.

**The RRF constant is hardcoded.** `v1.12.4` fixes it at 2 and accepts no
parameter. Its source has no configurable `k`; `v1.15.4` has `k`, and `v1.17.0`
has `k` and per-leg weights. The installed client (1.19.0) offers both, so code
using them would type-check and work locally, then not work on the pinned server.

**Ties have no defined order.** RRF ties are routine, because first place in
either leg earns the same score. `v1.12.4` collects results from a hash map and
sorts them unstably, so tied results may swap between identical requests.

**Sparse results include non-matches.** Found by CI after this ADR was accepted.
When a filter matches few points, `v1.12.4` scans them directly and returns
points sharing no term with the query, scored 0. RRF ignores scores, so those
points earn rank credit for nothing, which was enough to push an exact match off
the top. `v1.14.0` skips them, and embedded mode never returned them. Server-side
fusion on the pinned version would absorb this silently; here, zero scores are
dropped before fusing.

In our code, fusion is a small pure function: unit-tested without I/O, identical
in every environment, and deterministic. Ties break by better single-leg rank,
then dense rank, then chunk id.

The cost is returning up to 100 or 200 ids and thin payloads instead of `top_k`.
No vectors or text are transferred.

**Rejected: upgrade Qdrant to 1.17 or later.** It would provide `k` and weights,
but not remove the local-mode filter hazard. An upgrade may be worthwhile, but
should not be a side effect of this milestone.

**Rejected: combine raw scores.** Cosine similarity and sparse dot products are
on unrelated scales, so a weighted sum needs calibration that shifts with the
corpus. RRF uses only ranks.

## 3. The RRF constant

A chunk at rank `r` (counting from 1) in a leg earns `1 / (k + r)`. The constant
decides how much agreement between the legs outweighs one leg's strong opinion.
A chunk ranked first in only one leg ties with a chunk at the same rank in both
legs when that rank is `k + 2`:

| `k` | First place in one leg beats agreement below rank |
| --- | --- |
| 1 (Qdrant's default, in this notation) | 3 |
| 10 | 12 |
| 60 (the conventional value) | 62 |

With 50 candidates per leg, `k = 60` means **any chunk found by both legs beats
any chunk found by only one**. That works against the case hybrid search is for:
an exact identifier that sparse ranks first and dense misses entirely.

**Decision: `k = 10`.** This is reasoned, not measured. The evaluation also
reports 1 and 60, so we can see whether the choice matters, but the enabling
decision uses 10. Picking the best of three on a small query set would mostly be
fitting noise.

No per-leg weights. That is another parameter we could not yet justify.

## 4. Shape of the change

| Where | Change |
| --- | --- |
| `rag/domain/retrieval.py` | `SearchMode` (`dense`, `hybrid`) and the fusion function |
| `rag/domain/ports.py` | `VectorStore.search` takes a `mode` |
| `rag/adapters/vectorstore/qdrant.py` | Batched dense and sparse legs, then fusion |
| `rag/core/config.py` | `RAG_RETRIEVAL__MODE`, default `dense` |
| `rag/services/retrieval.py` | Passes the mode through and logs it |

Hydration is unchanged: fused results are still re-checked in Postgres under
row-level security.

`mode` is an argument to the port rather than adapter configuration so that the
evaluation can compare both modes against one store. An embedded store holds an
exclusive lock on its directory, so two differently configured adapters could not
share it.

It is **not** a field on the `/search` request. Ranking strategy is an operator's
decision, and once clients send it, it becomes a contract.

**Scores change meaning.** RRF scores are small numbers unrelated to cosine
similarity. The API already documents scores as comparable only within one
response, but a client that ignored that would break when the default changes.

## 5. Deciding whether it helps

The stub backend cannot answer this: its dense vectors are hashes. Measurement
needs real BGE-M3 vectors, so it runs on the GPU machine and does not gate CI in
M6. The CI gate remains M10.

**The golden set.** At least 40 queries, written before looking at any results
and split across three kinds: paraphrased questions, exact identifiers, and a
mixture. Relevant passages are labelled by document and character range, not by
chunk id, so labels survive re-chunking.

**The corpus must be much larger than the candidate depth.** At 50 candidates
per leg, a corpus of 50 chunks would return everything from the dense leg. The
target is at least 500 chunks. This repository's own ADRs were considered and
are too small, at about 12,000 words.

**Metrics.** Recall@10 (was the passage found) and MRR@10 (how high it ranked),
overall and for each kind of query.

**The rule, fixed in advance.** Hybrid becomes the default only if both hold:

- Overall Recall@10 is no lower than dense-only.
- MRR@10 improves, with a paired bootstrap 95% confidence interval that excludes
  zero.

Otherwise the default stays `dense`. With about 40 queries only a fairly large
improvement will pass, so "inconclusive" is a likely result. It means more
queries are needed, not that the rule should be relaxed.

**Rejected: enable hybrid because it usually helps.** It can also hurt, by
pushing good semantic matches down in favour of chunks that share common words.
Nothing in production would report that.

## 6. Tests

- **Unit:** fusion ordering, tie-breaking, a chunk found by one leg only, an
  empty leg, and the metric calculations.
- **Integration:** a rare word surfaces its chunk through the sparse leg. The
  stub's sparse vectors are built from real words, so this is meaningful in CI.
- **Security:** the store-level isolation tests run in **both modes**, including
  a foreign chunk that matches only on sparse terms. As ADR-0012 section 4
  records, HTTP-level tests cannot prove this, because hydration hides the
  failure. Removing the filter from either leg must make a test fail, and that
  will be checked by doing it.

## Consequences

**We get:** exact-term matching without re-indexing; ranking that is
deterministic and the same in every environment; and a recorded basis for the
default.

**We pay:**

- Two index searches per hybrid query. The latency cost is unmeasured, and
  embedded mode cannot tell us, because it has no payload indexes.
- Fusion code we own, in place of a server feature.
- A golden set to write and label by hand. This is probably the largest single
  piece of work in M6.
- A feature that may ship switched off.

**Out of scope:** reranking (M7), the CI quality gate (M10), and batching the
document title lookup, which is worth fixing separately.

## Open question

**Which corpus?** It needs at least 500 chunks and must be safe to publish, since
this repository is intended to become public. A corpus that cannot be published
would have to stay outside the repository. This blocks the measurement, not the
implementation.
