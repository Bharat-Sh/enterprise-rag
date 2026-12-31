"""Compare dense and hybrid search on a golden set (docs/adr/0013, section 5).

    uv run rag-model-service        # in another terminal, with real weights
    uv run python scripts/eval_retrieval.py --corpus path/to/docs --golden golden.toml

The corpus is a directory of any files the platform can ingest. The golden set
is TOML:

    [[query]]
    id = "late-claims"
    kind = "paraphrase"            # or "identifier", or "mixed"
    text = "How long do I have to send in my receipts?"

    [[query.relevant]]
    document = "policies/expenses.md"     # relative to the corpus directory
    quote = "Expense claims must be submitted within thirty days."

Labels are quotes, not chunk ids, so they survive re-chunking. Each is resolved
to a character range, and one that is missing, ambiguous, or split across chunks
stops the run: a bad label would otherwise count as a retrieval failure.

Documents go through the real parsers, chunker, embedding client and Qdrant
adapter. Postgres is skipped, since hydration re-checks access and never
reorders. The index is in memory and nothing is written unless `--out` is given.

Exits 0 whichever mode wins; this informs a decision and is not a CI gate (M10).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import re
import sys
import tomllib
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid5

from rag.adapters.models import HttpModelClient
from rag.adapters.parsers import build_registry
from rag.adapters.tokenize import build_token_counter
from rag.adapters.vectorstore import QdrantVectorStore
from rag.adapters.vectorstore.qdrant import HYBRID_CANDIDATES
from rag.core.config import Settings, TokenizerKind
from rag.core.errors import RAGError
from rag.domain.access import AccessFilter
from rag.domain.chunking import chunk_text
from rag.domain.embedding import EmbedMode
from rag.domain.enums import Role
from rag.domain.retrieval import RRF_K, SearchMode, VectorPoint, reciprocal_rank_fusion
from rag.domain.sniff import sniff

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from rag.domain.ports import EmbeddingProvider

KINDS = ("paraphrase", "identifier", "mixed")

#: Metrics look at the first page of results.
CUTOFF = 10

#: Below these the numbers are printed and no verdict is given (ADR-0013). With
#: few chunks, 50 candidates per leg covers most of the corpus.
MIN_QUERIES = 40
MIN_CHUNKS = 500

#: Reported to show whether the constant matters. The verdict uses `RRF_K` only:
#: picking the best of several on a small query set fits noise.
SENSITIVITY_K = (1, 10, 60)

BOOTSTRAP_RESAMPLES = 10_000

_NAMESPACE = UUID("6f0c3b0e-3f55-4c39-9a53-0d0f5a6e1b13")
_TENANT = uuid5(_NAMESPACE, "tenant")


class EvalError(Exception):
    """The inputs cannot produce a meaningful measurement."""


# --- golden set -----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Label:
    document: str
    quote: str


@dataclass(frozen=True, slots=True)
class GoldenQuery:
    id: str
    kind: str
    text: str
    relevant: tuple[Label, ...]


def parse_golden(raw: str) -> list[GoldenQuery]:
    """Read and validate a golden set."""
    queries: list[GoldenQuery] = []
    try:
        for entry in tomllib.loads(raw).get("query", []):
            labels = tuple(Label(item["document"], item["quote"]) for item in entry["relevant"])
            query = GoldenQuery(entry["id"], entry["kind"], entry["text"], labels)
            if query.kind not in KINDS:
                raise EvalError(f"{query.id}: kind must be one of {', '.join(KINDS)}")
            if not query.text.strip() or not labels:
                raise EvalError(f"{query.id}: needs a text and at least one relevant quote")
            queries.append(query)
    except tomllib.TOMLDecodeError as exc:
        raise EvalError(f"The golden set is not valid TOML: {exc}") from exc
    except KeyError as exc:
        raise EvalError(f"Query number {len(queries) + 1} has no {exc} field") from exc

    if not queries:
        raise EvalError("The golden set has no queries.")
    repeated = [name for name, count in Counter(q.id for q in queries).items() if count > 1]
    if repeated:
        raise EvalError(f"Repeated query ids: {', '.join(repeated)}")
    return queries


def locate(quote: str, text: str) -> tuple[int, int]:
    """The character range of `quote`, which must occur exactly once.

    Whitespace is flexible, because a quote copied from a document rarely has the
    same line breaks as the text extracted from it.
    """
    words = quote.split()
    if not words:
        raise EvalError("the quote is empty")
    matches = list(re.finditer(r"\s+".join(map(re.escape, words)), text))
    if len(matches) != 1:
        raise EvalError(f"the quote occurs {len(matches)} times, expected exactly once")
    return matches[0].span()


# --- corpus ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CorpusChunk:
    id: UUID
    document: str
    ordinal: int
    text: str
    start: int
    end: int


def load_corpus(root: Path, settings: Settings) -> tuple[dict[str, str], list[CorpusChunk]]:
    """Parse and chunk every file, exactly as ingestion would."""
    parsers = build_registry(settings.ingestion)
    tokens = build_token_counter(settings.ingestion)
    texts: dict[str, str] = {}
    chunks: list[CorpusChunk] = []

    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        name = path.relative_to(root).as_posix()
        data = path.read_bytes()
        content_type = sniff(data, filename=path.name)
        parser = parsers.get(content_type) if content_type else None
        if parser is None:
            print(f"  skipped {name}: not a supported format", file=sys.stderr)
            continue
        texts[name] = parser.parse(data).text
        chunks.extend(
            CorpusChunk(
                # Derived, so ties break the same way on every run.
                id=uuid5(_NAMESPACE, f"{name}#{chunk.ordinal}"),
                document=name,
                ordinal=chunk.ordinal,
                text=chunk.text,
                start=chunk.char_start,
                end=chunk.char_end,
            )
            for chunk in chunk_text(
                texts[name],
                target_tokens=settings.ingestion.chunk_target_tokens,
                overlap_tokens=settings.ingestion.chunk_overlap_tokens,
                count_tokens=tokens.count,
            )
        )
    if not chunks:
        raise EvalError(f"No indexable documents under {root}")
    return texts, chunks


#: For each labelled passage, the chunks that contain all of it. Usually one, or
#: two where neighbouring chunks overlap.
type Passages = tuple[frozenset[UUID], ...]


def resolve_labels(
    queries: Sequence[GoldenQuery], texts: Mapping[str, str], chunks: Sequence[CorpusChunk]
) -> dict[str, Passages]:
    """Turn quotes into chunk ids, reporting every bad label at once."""
    resolved: dict[str, Passages] = {}
    problems: list[str] = []
    for query in queries:
        passages: list[frozenset[UUID]] = []
        for label in query.relevant:
            try:
                if label.document not in texts:
                    raise EvalError("no such document in the corpus")
                start, end = locate(label.quote, texts[label.document])
                holders = frozenset(
                    chunk.id
                    for chunk in chunks
                    if chunk.document == label.document
                    and chunk.start <= start
                    and end <= chunk.end
                )
                if not holders:
                    raise EvalError("no single chunk contains the whole quote; shorten it")
                passages.append(holders)
            except EvalError as exc:
                problems.append(f"{query.id} ({label.document}): {exc}")
        resolved[query.id] = tuple(passages)
    if problems:
        raise EvalError("Unusable labels:\n  " + "\n  ".join(problems))
    return resolved


# --- metrics --------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Score:
    recall: float
    reciprocal_rank: float


def score_ranking(ranking: Sequence[UUID], passages: Passages) -> Score:
    """Recall and reciprocal rank within the first `CUTOFF` results.

    Recall counts passages, not chunks, so two overlapping chunks holding the
    same passage are not two successes.
    """
    top = ranking[:CUTOFF]
    found = sum(1 for holders in passages if holders.intersection(top))
    first = next(
        (rank for rank, chunk in enumerate(top, 1) if any(chunk in h for h in passages)), None
    )
    return Score(recall=found / len(passages), reciprocal_rank=1 / first if first else 0.0)


def bootstrap_interval(differences: Sequence[float], *, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval for the mean of paired differences.

    Paired, because queries differ in difficulty far more than the modes differ
    from each other. Seeded, so the same inputs give the same verdict.
    """
    rng = random.Random(seed)  # noqa: S311 - resampling, not security
    size = len(differences)
    means = sorted(fmean(rng.choices(differences, k=size)) for _ in range(BOOTSTRAP_RESAMPLES))
    return means[int(0.025 * BOOTSTRAP_RESAMPLES)], means[int(0.975 * BOOTSTRAP_RESAMPLES) - 1]


# --- the decision ---------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Verdict:
    #: `None` when the inputs cannot support a decision either way.
    enable_hybrid: bool | None
    reasons: tuple[str, ...]


def decide(
    dense: Sequence[Score],
    hybrid: Sequence[Score],
    *,
    blockers: Sequence[str] = (),
) -> Verdict:
    """The rule ADR-0013 fixed before any measurement. Do not tune it to a result."""
    if blockers:
        return Verdict(None, tuple(blockers))

    recall_change = fmean(h.recall - d.recall for h, d in zip(hybrid, dense, strict=True))
    low, high = bootstrap_interval(
        [h.reciprocal_rank - d.reciprocal_rank for h, d in zip(hybrid, dense, strict=True)]
    )
    # Tolerates float error in the mean, not an actual loss: with n queries the
    # smallest real drop is far larger than this.
    recall_held = recall_change >= -1e-9
    return Verdict(
        recall_held and low > 0,
        (
            f"Recall@{CUTOFF} change {recall_change:+.3f} (must not be negative)",
            f"MRR@{CUTOFF} change, 95% interval [{low:+.3f}, {high:+.3f}] (must be above zero)",
        ),
    )


def find_blockers(
    queries: Sequence[GoldenQuery], *, chunk_count: int, embedding_model: str, tokenizer: str
) -> list[str]:
    """Reasons the numbers must not be used to change the default."""
    blockers: list[str] = []
    if embedding_model == "stub":
        blockers.append("The model service is running the stub, whose dense vectors are hashes")
    if tokenizer != TokenizerKind.BGE_M3.value:
        blockers.append("Chunks were sized by the estimator, not the BGE-M3 tokenizer")
    if len(queries) < MIN_QUERIES:
        blockers.append(f"Only {len(queries)} queries; at least {MIN_QUERIES} are needed")
    if chunk_count < MIN_CHUNKS:
        blockers.append(f"Only {chunk_count} chunks; at least {MIN_CHUNKS} are needed")
    missing = [kind for kind in KINDS if all(query.kind != kind for query in queries)]
    if missing:
        blockers.append(f"No queries of kind: {', '.join(missing)}")
    return blockers


# --- running it -----------------------------------------------------------


async def rank_all(
    queries: Sequence[GoldenQuery],
    chunks: Sequence[CorpusChunk],
    embeddings: EmbeddingProvider,
    store: QdrantVectorStore,
) -> dict[str, list[list[UUID]]]:
    """Index the corpus and rank it for every query, in each configuration."""
    access = AccessFilter.build(
        tenant_id=_TENANT, user_id=uuid5(_NAMESPACE, "user"), role=Role.MEMBER
    )
    await store.ensure_ready()
    vectors = await embeddings.embed([chunk.text for chunk in chunks], mode=EmbedMode.PASSAGE)
    await store.upsert(
        [
            VectorPoint(
                chunk_id=chunk.id,
                tenant_id=_TENANT,
                document_id=uuid5(_NAMESPACE, chunk.document),
                ordinal=chunk.ordinal,
                embedding=vector,
                acl_principals=tuple(access.principal_tokens),
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
    )

    names = ["dense", "hybrid", *(f"k={k}" for k in SENSITIVITY_K)]
    rankings: dict[str, list[list[UUID]]] = {name: [] for name in names}
    asked = await embeddings.embed([query.text for query in queries], mode=EmbedMode.QUERY)
    for vector in asked:
        # The two compared configurations go through `search`, the method
        # production calls, rather than being reassembled here.
        for mode in SearchMode:
            hits = await store.search(vector, access, limit=CUTOFF, mode=mode)
            rankings[mode.value].append([hit.chunk_id for hit in hits])

        if vector.sparse.is_empty:
            for k in SENSITIVITY_K:
                rankings[f"k={k}"].append(rankings["dense"][-1])
            continue
        dense, sparse = await store.search_legs(vector, access, limit=HYBRID_CANDIDATES)
        for k in SENSITIVITY_K:
            fused = reciprocal_rank_fusion(dense, sparse, limit=CUTOFF, k=k)
            rankings[f"k={k}"].append([hit.chunk_id for hit in fused])
    return rankings


async def evaluate(corpus: Path, raw: bytes, settings: Settings) -> dict[str, Any]:
    queries = parse_golden(raw.decode("utf-8"))
    texts, chunks = await asyncio.to_thread(load_corpus, corpus, settings)
    # Before any embedding, so a typo in a label costs a second and not a GPU run.
    passages = resolve_labels(queries, texts, chunks)
    print(f"{len(queries)} queries over {len(chunks)} chunks from {len(texts)} documents")

    client = HttpModelClient(settings.model_service)
    try:
        model = await client.info()
        # Always a private in-memory index, whatever RAG_QDRANT__* says: this
        # must never write to a real collection.
        store = QdrantVectorStore(
            settings.qdrant.model_copy(
                update={"local_path": ":memory:", "vector_size": model.dimensions}
            )
        )
        try:
            rankings = await rank_all(queries, chunks, client, store)
        finally:
            await store.aclose()
    finally:
        await client.aclose()

    scores = {
        name: [
            score_ranking(ranking, passages[query.id])
            for query, ranking in zip(queries, ranked, strict=True)
        ]
        for name, ranked in rankings.items()
    }
    verdict = decide(
        scores["dense"],
        scores["hybrid"],
        blockers=find_blockers(
            queries,
            chunk_count=len(chunks),
            embedding_model=model.embedding_model,
            tokenizer=settings.ingestion.tokenizer.value,
        ),
    )
    return {
        "embedding_model": model.embedding_model,
        "embedding_version": model.embedding_version,
        "tokenizer": settings.ingestion.tokenizer.value,
        "golden_sha256": hashlib.sha256(raw).hexdigest(),
        "documents": len(texts),
        "chunks": len(chunks),
        "rrf_k": RRF_K,
        "verdict": asdict(verdict),
        "queries": [
            {
                "id": query.id,
                "kind": query.kind,
                "scores": {name: asdict(scored[index]) for name, scored in scores.items()},
            }
            for index, query in enumerate(queries)
        ],
    }


def render(report: Mapping[str, Any]) -> str:
    """The report as text: averages by query kind, what changed, the verdict."""
    rows = report["queries"]
    names = list(rows[0]["scores"])
    lines = [
        f"model: {report['embedding_model']}   tokenizer: {report['tokenizer']}",
        f"Each cell is Recall@{CUTOFF} / MRR@{CUTOFF}. Hybrid uses k={report['rrf_k']}; the",
        "k= columns show sensitivity and do not affect the verdict.",
        "",
        f"{'':<17}" + "".join(f"{name:>16}" for name in names),
    ]
    for kind in ("all", *KINDS):
        group = [row for row in rows if kind in ("all", row["kind"])]
        if not group:
            continue
        cells = ""
        for name in names:
            recall = fmean(row["scores"][name]["recall"] for row in group)
            mrr = fmean(row["scores"][name]["reciprocal_rank"] for row in group)
            cells += f"{f'{recall:.3f} / {mrr:.3f}':>16}"
        lines.append(f"{f'{kind} ({len(group)})':<17}" + cells)

    def change(row: Mapping[str, Any]) -> float:
        scores = row["scores"]
        return float(scores["hybrid"]["reciprocal_rank"] - scores["dense"]["reciprocal_rank"])

    # Named, because an average hides that hybrid may help one query by breaking
    # another, and reading those is how a result gets understood.
    for title, group in (
        ("Better with hybrid", [row for row in rows if change(row) > 0]),
        ("Worse with hybrid", [row for row in rows if change(row) < 0]),
    ):
        lines.append(f"\n{title} ({len(group)}): {', '.join(row['id'] for row in group) or '-'}")

    outcome = {
        True: "ENABLE HYBRID",
        False: "KEEP DENSE: hybrid did not pass the rule",
        None: "NO VERDICT: these inputs cannot support a decision",
    }[report["verdict"]["enable_hybrid"]]
    lines.append(f"\n{outcome}")
    lines.extend(f"  - {reason}" for reason in report["verdict"]["reasons"])
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare dense and hybrid search.")
    parser.add_argument("--corpus", type=Path, required=True, help="directory of documents")
    parser.add_argument("--golden", type=Path, required=True, help="golden set, in TOML")
    parser.add_argument("--out", type=Path, help="also write the full report as JSON")
    parser.add_argument(
        "--tokenizer",
        type=TokenizerKind,
        choices=list(TokenizerKind),
        # Production's choice, not the application default, which is the
        # estimator so that a fresh clone needs no download.
        default=TokenizerKind.BGE_M3,
    )
    args = parser.parse_args(argv)
    if not args.corpus.is_dir():
        parser.error(f"--corpus is not a directory: {args.corpus}")
    if not args.golden.is_file():
        parser.error(f"--golden is not a file: {args.golden}")

    base = Settings()
    settings = base.model_copy(
        update={"ingestion": base.ingestion.model_copy(update={"tokenizer": args.tokenizer})}
    )
    try:
        report = asyncio.run(evaluate(args.corpus, args.golden.read_bytes(), settings))
    except (EvalError, RAGError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print("\n" + render(report))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nFull report: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
