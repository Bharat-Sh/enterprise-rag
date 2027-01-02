# Working in this repository

Conventions and constraints that are not obvious from the code. Read
`docs/adr/` for the reasoning behind the architecture itself.

## Non-negotiables

1. **Postgres is the source of truth. Qdrant is a derived index.** Never write
   to Qdrant before the corresponding Postgres rows are committed. Vectors must
   always be rebuildable from the database; the reverse must never be true.
2. **`rag.domain` imports nothing.** No frameworks, no drivers, no HTTP clients,
   nothing from `rag.api`, `rag.adapters`, `rag.db`, or `rag.services`. Checked
   by `uv run lint-imports`.
3. **`rag.services` depends on ports, not adapters.** A service takes a
   `VectorStore` Protocol, never a `QdrantVectorStore`.
4. **Access control is a pre-filter.** Tenant and ACL constraints are pushed
   into the vector query. Never filter retrieved results after the fact.
5. **Tenant identity comes from the verified token.** Never from a request body,
   query parameter, or header.
6. **No blocking calls in `async def`.** CPU-bound work goes to a thread or
   process pool, or to the model service. A blocking call in a handler stalls
   every concurrent request on that worker, including open SSE streams.

## Style

- Python 3.12+, `from __future__ import annotations` at the top of every module.
- Type hints everywhere; `mypy` runs strict.
- **Ruff only** — `ruff check` and `ruff format`. Black is deliberately not used;
  `ruff format` is a drop-in replacement and running both means two tools
  arguing over the same file.
- Comments explain *why*, not *what*. If a decision has a rejected alternative,
  name it.
- Domain errors carry a stable `code` and no HTTP status. The mapping lives in
  `rag/api/errors.py`.

## Testing

- `tests/unit` — no I/O, no Docker, in-memory fakes of the ports. Milliseconds.
- `tests/integration` — real backing services, never mocks. Mocking a database
  tests the mock, not the code. Marked `@pytest.mark.integration` and **skipped
  automatically when the service is unreachable**, so the suite stays green on a
  machine without one.
- `tests/security` — cross-tenant leakage and ACL bypass. These must never be
  skipped or marked xfail.
- `tests/eval` — golden-set regression; gates CI from M10.

Every test asserts on behaviour, not implementation. A test that breaks when you
rename a private method is a liability.

How integration dependencies are provided, given no Docker on the dev machine
(see "Local environment" below):

| Service | Locally | In CI |
| --- | --- | --- |
| Postgres | native Windows install | GitHub Actions service container |
| Qdrant | `qdrant-client` local mode (embedded, no server) | `qdrant/qdrant:v1.12.4` service container |
| Redis (M9) | `fakeredis` | service container |
| Model service (M4) | native Python + CUDA on the host GPU | **stub backend**, started by the workflow |

The model service entry changed in M4. The plan was "skipped in CI"; what
shipped is better. `MODEL_SERVICE_BACKEND=stub` serves the entire HTTP contract
with deterministic fake vectors and no torch, so CI starts a real one and runs
the integration module against it over a real socket. Only the forward pass is
GPU-only. Start one locally the same way:

```
MODEL_SERVICE_BACKEND=stub uv run rag-model-service
```

`docker/` stays in the repo and stays correct — CI builds and smoke-tests the
image on every push, so it cannot silently rot. It is simply never run here.

## Adding a milestone

Follow the sequence: requirements → design and tradeoffs → file list → implement
→ test → self-review → update `README.md` and the relevant ADR. State the
rejected alternative for any non-obvious choice.

## Local environment (this machine)

Windows 11. **No Docker installed, and none planned here** — containers are run
on a separate device. Do not propose testcontainers or `docker compose` as part
of the local workflow.

| | |
| --- | --- |
| Python | 3.12.10, managed with `uv`; venv at `.venv` |
| Postgres | 16.14 native service `postgresql-x64-16`, auto-start, `127.0.0.1:5432` |
| Credentials | role `rag` / password `rag`; databases `rag` (dev) and `rag_test` (suite) |
| Superuser | `postgres` / `rag` — local dev only |
| GPU | **RTX 4050 Laptop, 6141 MiB VRAM, compute 8.9** — this is what sizes the M4 defaults; see docs/adr/0011 §3 |
| `gh` CLI | installed and authenticated as `Bharat-Sh` |
| Blob store | filesystem, `./var/blobs` (gitignored) — see docs/adr/0009 |

**`rag` must stay a non-superuser.** It owns its tables, and `FORCE ROW LEVEL
SECURITY` is the only thing stopping an owner from bypassing every policy.
Granting it `SUPERUSER` or `BYPASSRLS` to fix a permissions problem would make
the entire tenant-isolation suite vacuous while still passing — which is exactly
how CI ran red for two milestones. Never run the suite as `postgres`.

`.env.example` defaults already match the local Postgres, so `cp .env.example .env`
works with no edits.

Commands (no `make` on Windows — run these directly):

```
uv run ruff check .          uv run ruff format --check .
uv run mypy                  uv run lint-imports
uv run pytest                uv run uvicorn rag.api.asgi:app --reload
uv run rag-admin --help      # bootstrap: create-tenant, create-user, generate-key
uv run rag-worker --once     # drain the ingestion queue and exit

uv sync --extra gpu                              # torch + FlagEmbedding, GPU box only
uv run python scripts/fetch_models.py            # weights + vocabulary (~2.3 GB)
uv run python scripts/fetch_models.py --tokenizer-only   # ~17 MB, all the worker needs
uv run rag-model-service                         # the GPU service, port 8001
```

The full suite is 915 tests. Run as two processes side by side, as below, it took
**241 s** (January 2027): 241 s for integration + security, 74 s for unit. One
process took 257 s for 794 tests just before M6, and 451 s for 792 after M5, so
expect variation.

```
uv run pytest tests/unit                          # no database; safe alongside
uv run pytest tests/integration tests/security    # only ever one of these
```

Where the time goes, since this grew twice and both times the obvious suspect
was wrong:

- Most of it is **Argon2** in the integration and security fixtures, as it has
  been since M2.
- M4's model-service tests add about **ten seconds** in total.
- M5 added roughly **three minutes**, and it is real work rather than fixture
  overhead: every integration test that ingests a document now embeds and
  indexes it, and the search tests run 2–3 s each end to end. A module that
  never searches is unchanged at ~0.5 s per test, which was checked rather than
  assumed — so the vector-store fixture is not the thing to optimise if this
  ever needs to come down.

**Never run two pytest invocations that touch the database at once.** Every integration test truncates
`rag_test` in its `db_engine` fixture, so concurrent runs delete each other's
fixtures and fail in ways that look like real bugs.

## Current state

**M0 through M5 complete; M6 is built but not measured.** Config, logging,
request context, errors, liveness/readiness, Docker, CI (M0); schema, migrations, RLS, repositories,
unit of work, job queue (M1); password and API-key auth, Ed25519 JWTs with JWKS,
rotating refresh tokens, RBAC, per-tenant rate limiting, `rag-admin` (M2);
upload, blob store, ingestion worker, chunking, document/collection endpoints,
`rag-worker` (M3a); PDF and DOCX parsers with hostile-input hardening (M3b);
the GPU model service, `EmbeddingProvider` and `Reranker` ports, the HTTP
client, and the real BGE-M3 tokenizer (M4); Qdrant behind a `VectorStore` port,
the ACL pre-filter, `EMBEDDING`/`INDEXING` pipeline stages, and `POST
/api/v1/search` (M5); hybrid retrieval behind `RAG_RETRIEVAL__MODE`, default
`dense`, and `scripts/eval_retrieval.py` to decide whether it goes on (M6);
`POST /api/v1/answers`, streamed with checked citations, from Claude or, by
default, a stand-in (M8, not yet run against the live API).

Gate is green: ruff, `ruff format`, mypy strict, **5/5 import contracts**,
**915 tests** (unit + integration + security, against a real Postgres, a
stub-backed model service, and a real vector store). CI skips one, allowlisted
in `scripts/assert_suites_ran.py`: the assertion that needs a real GPU backend.
Locally, with the stub running, expect three: that one plus two payload-index
tests that need a Qdrant server. `assert_suites_ran.py` therefore exits 1 on a
local report, which is expected; it is a CI check.

**Check CI, not just the local gate.** They diverged silently for two
milestones: the tenant-isolation tests passed locally and failed on every CI run
from M1 onward, because the workflow's `POSTGRES_USER: rag` made the application
role the cluster's bootstrap **superuser**, and a superuser bypasses row-level
security unconditionally — `FORCE` does not apply to it. CI now creates `rag` as
an ordinary owner role, and
`TestThePreconditionEverythingElseRestsOn` fails in one legible line if that
ever regresses. `gh run list --limit 3` after a push.

Commits are authored as `122530216+Bharat-Sh@users.noreply.github.com` — keep it
that way; the repo is intended to be public eventually and a real address in git
history is permanent once published.

Check `git remote -v` before assuming anything about the remote. The repo is
`Bharat-Sh/enterprise-rag`, private for now.

### Subtleties worth not re-discovering

- **Correlation ids on the 500 path.** Starlette installs `ServerErrorMiddleware`
  outside all custom middleware, so on the unhandled-error path the contextvars
  are already unbound and its response bypasses our `send` wrapper. Ids are read
  from `scope["state"]` and set directly on the problem response. See
  `rag/api/errors.py::correlation_ids`.
- **`FORCE ROW LEVEL SECURITY` is mandatory.** Table owners bypass RLS by
  default and the app owns its tables. Without FORCE every policy is inert while
  still appearing in `pg_policies`. Asserted by test.
- **`SET LOCAL`, never `SET`.** Transaction-scoped, so a pooled connection never
  carries one tenant's scope into the next request. Consequence:
  `UnitOfWork.commit()` must reapply the scope, because commit discards it.
- **`WITH CHECK` as well as `USING`.** Otherwise a session scoped to tenant A can
  insert rows stamped tenant B.
- **`claim()` re-reads through the ORM** rather than parsing `RETURNING` rows:
  raw SQL has no result-type information, so JSONB payloads come back as text.
- **Two distinct conflict errors.** `InvalidStateTransitionError` means the move
  is impossible from any state (do not retry). `ConcurrentModificationError`
  means it arrived second (re-read and retry). Both 409; different client
  behaviour, so they need different codes.

### M2 subtleties worth not re-discovering

- **Every type used in an `Annotated[..., Depends(...)]` alias must be imported
  at *runtime*, not under `TYPE_CHECKING`.** FastAPI resolves dependency
  annotations with `get_type_hints` when a route is registered. An unresolvable
  name is silently reinterpreted as a **required query parameter**, so the route
  returns a blanket 422 and never reaches its handler. Cost an hour. Guarded by
  `tests/security/test_route_coverage.py::TestParameterResolution`.
- **FastAPI no longer flattens included routers onto `app.routes`.** They are
  wrapped in `_IncludedRouter`, holding `original_router` and the mount prefix
  in `include_context`. Any code walking routes must recurse — and a route-walk
  that finds nothing *passes*, which is why that test asserts its own
  enumeration against the OpenAPI paths first.
- **`iat` is a NumericDate — whole seconds.** `users.tokens_valid_after` has
  microsecond precision, so the comparison truncates the watermark to the
  second. Without that, the replacement token issued *by* a password change is
  rejected by the watermark that change just set. The cost is a one-second
  boundary, which is inherent to the resolution and not a choice. Pinned in
  `tests/unit/test_models.py`.
- **The credential carries the tenant.** RLS is bound from it before the
  credential is validated, so a forged tenant finds zero rows rather than
  failing a comparison. This is what lets `api_keys` and `refresh_tokens` stay
  under RLS despite being read *by* the authentication path. See ADR-0007.
- **`get_unscoped_unit_of_work` has exactly three call sites** — login, refresh,
  logout. Asserted by test. Everything else takes `UnitOfWorkDep`, which cannot
  be obtained without a verified tenant.
- **An API key's role ceiling must reach `AccessFilter.build`.** Applying it only
  to route permissions narrows what the key may *call* and leaves what it may
  *read* untouched, which is the more damaging half.
- **`argon2.PasswordHasher` uses `__slots__`**, so instance attributes cannot be
  monkeypatched; patch the class instead.
- **`EmailStr` rejects `.test` and `.local`** as special-use domains. Test
  fixtures use `.example`.
- **A check-then-insert cannot win a race.** `UserRepository.create` wraps its
  flush in `begin_nested()` (a SAVEPOINT) and translates `IntegrityError` into
  `AlreadyExistsError` — without the savepoint, Postgres aborts the whole
  transaction and the only way to report the conflict would be to destroy work
  the caller had already done.

### M3a subtleties worth not re-discovering

- **Starlette buffers the whole request body before a handler runs.** A size
  check on `UploadFile` therefore protects nothing — the bytes are already on
  disk. `BodySizeLimitMiddleware` counts them on the ASGI `receive` channel,
  which is the only place the limit can be real.
- **Middleware added with `add_middleware` sits *outside* the exception
  handlers.** Starlette's stack is `ServerErrorMiddleware → user middleware →
  ExceptionMiddleware → router`, so raising a domain error there yields a 500,
  not its mapped status. That middleware builds its own problem response.
- **`CHUNKING → READY` must not come back.** It was a temporary M3 edge, removed
  in M5: a document reaching READY without vectors is invisible to retrieval
  while claiming to be searchable. `tests/unit/test_state.py` asserts it is gone.
- **`get_for_processing` is the only ACL-free document read**, for the worker,
  which has no caller whose principals it could apply. It is still bound by the
  tenant scope — it widens ACL visibility within one tenant, never across them.
- **Jobs are idempotent because they have to be.** At-least-once delivery is
  real (`reap_stalled`), so `ingest` returns early on an already-READY document
  and `purge` on an already-DELETED one. Without that, redelivery after a crash
  dead-letters work that actually succeeded.
- **`documents.create` and `collections.create` translate `IntegrityError`
  inside a `begin_nested()` SAVEPOINT**, like `users.create`. Without the
  savepoint Postgres aborts the caller's whole transaction and the conflict can
  only be reported by destroying their other work.
- **Windows refuses to rename over, read or delete a file another caller is using.**
  The blob store retries for up to five seconds on Windows only. CI runs on Linux,
  where this cannot happen, so only a local run tests it.
- **Token counts are estimates until M4.** `tiktoken` was rejected: a precise
  count for a model we do not use is worse than an honest approximation.

### M3b subtleties worth not re-discovering

- **`defusedxml` is load-bearing, and the test that proves it is fragile.**
  Stdlib `ElementTree` also raises on an *undefined* entity, so a test that only
  asserts "some error" would still pass with `defusedxml` removed. The entity
  tests assert `details["reason"] == "EntitiesForbidden"` for that reason.
- **A ZIP magic number identifies the container, never the payload.** DOCX,
  XLSX, PPTX and JAR are byte-identical at the front, so the parser verifies
  `word/document.xml` exists rather than trusting the sniffer.
- **Zip limits are checked against the central directory *and* on read.** The
  directory is metadata the attacker writes, so its declared sizes can be a lie;
  the bounded read is what holds when they are.
- **No `python-docx`.** It hands XML to `lxml` with entity expansion on and does
  no decompression accounting, so it would have meant doing the hardening anyway
  *and* trusting its parser. `zipfile` + `defusedxml` keeps every limit visible.
- **PyMuPDF is AGPL** — it would reach this whole codebase, which is MIT and
  meant to be published. That is why `pypdf` is used despite being slower.

### M4 subtleties worth not re-discovering

- **`max_sequence_tokens` defaults to 1024, not BGE-M3's 8192.** Attention
  memory is quadratic in sequence length, and with both models resident on a
  6 GB card there is roughly 2.5 GB left for activations — a batch at 8192 is
  nowhere near fitting. Chunks target 512 tokens, so nothing legitimate is
  refused. A bigger card should raise it; that is why it is configuration.
- **Over-length input is rejected, never truncated.** A truncated chunk yields a
  vector that is structurally perfect and missing the end of the text: no error,
  undetectable from outside, permanent once indexed. This is the single most
  important behaviour in M4.
- **The tokenizer runs in the worker, not over HTTP.** `chunk_text` calls
  `count_tokens` per candidate span — hundreds of calls per document — so a
  remote counter would mean hundreds of round trips *and* would force
  `TokenCounter` to be async, dragging the thread hop into `rag.domain`.
- **Selecting the tokenizer is explicit, never a fallback.** A missing
  `tokenizer.json` under `RAG_INGESTION__TOKENIZER=bge-m3` is a startup failure.
  Falling back to the estimator would make chunk boundaries depend on whether a
  file happened to exist, so the same document would chunk differently on two
  machines with nothing logged.
- **`tokenizer_hash` in `/v1/info` is the mismatch detector.** Both ends load
  the same file and digest its *bytes* (not the loaded object — `Tokenizer` has
  no stable cross-version serialisation). If chunking and embedding ever
  disagree about what a token is, comparing those two strings is how you find
  out, and it is far from obvious where else to look.
- **`model_service.tokenizer` and `rag.adapters.tokenize.bge` are duplicated on
  purpose.** `model_service` may not import `rag.adapters` — that boundary is
  what keeps torch out of the API — and twenty lines is cheaper than breaching
  it. A unit test asserts the two produce identical counts.
- **`StubBackend` is not a mock.** It is a real `InferenceBackend` with an
  uninteresting model, so the route tests exercise real routing, validation,
  batching and error mapping. It is safe to leave reachable because it is
  self-identifying: `/v1/info` says `stub`, and that string lands in
  `chunks.embedding_model` for every row it produces.
- **The client fails closed; the rate limiter fails open.** Opposite choices for
  opposite reasons. There is no degraded embedding — a document indexed with
  placeholder vectors is unfindable while claiming to be searchable.
- **Client retries are shallow (2) on purpose.** The job queue already retries
  with exponential backoff, so deep retries multiply into a worker held for
  minutes on a service that is down.
- **4xx from the model service becomes a `DomainError`.** An over-length chunk
  is wrong identically on every attempt, so the worker dead-letters it now
  rather than burning five queue attempts. 401/403/501 become
  `ConfigurationError`; 429/5xx become `DependencyUnavailableError`.
- **The client checks the response length against the request length.** Fewer
  embeddings than texts would attach every vector after the gap to the wrong
  chunk — and retrieval keeps working, it just returns unrelated text.
- **The model service must never log request text.** It is tenant-blind, so it
  cannot make an access decision about a log line. Counts and token totals only;
  error bodies carry positions, never content. Asserted by
  `tests/security/test_model_service_privacy.py`.
- **Testing that privacy rule needs `caplog`, not `capsys`.** `configure_logging`
  installs a `StreamHandler` holding whichever `sys.stdout` existed when
  `create_app` ran, and pytest swaps its capture buffer between the setup and
  call phases — so `readouterr()` comes back empty and every assertion passes
  against nothing. `structlog.testing.capture_logs` is also wrong here: it
  replaces the processor chain, so it tests a pipeline production does not run.
- **`assert_suites_ran.py` now covers `tests/unit` too, and has an
  `ALLOWED_SKIPS` allowlist.** It had guarded only integration and security, on
  the assumption that unit tests never skip — which stopped being true the
  moment `BgeTokenCounter` arrived with a `skipif` on a downloaded vocabulary.
  The first green M4 run was quietly skipping eleven tests covering the class
  that decides whether a chunk fits the model's window. CI now fetches
  `tokenizer.json` (cached) and the guard notices if that ever stops. The
  allowlist has exactly one entry, for an assertion needing a real GPU; stale
  entries fail the build, so it cannot silently accumulate.
- **`Dockerfile.api` stubs *both* packages** before installing dependencies.
  hatch builds `src/rag` and `src/model_service`, and a missing directory fails
  the build before a single dependency resolves. The tokenizer is fetched in the
  builder stage and copied to `/opt/models` — **not** under `/var/lib/rag`,
  which is a VOLUME and would shadow it at runtime.

### M5 subtleties worth not re-discovering

- **The vector store has no row-level security, and that changes what tests
  mean.** Everywhere else a query that forgets its tenant scope finds zero rows.
  A Qdrant query that forgets its tenant clause returns *every* tenant's
  vectors, with a 200. `adapters/vectorstore/filters.py` is the only place a
  filter is built, it always emits both clauses, and `must` is conjunction —
  moving either clause to `should` would make a match on the other sufficient.
- **An HTTP-level isolation test cannot prove the vector filter works.** This
  was verified: delete the tenant clause and every test in
  `tests/security/test_search_isolation.py` still passes, because hydration
  reads under RLS and Postgres drops the foreign rows anyway. The property is
  provable only at the store, in `tests/security/test_vector_isolation.py`,
  which does fail. If you are ever tempted to conclude "the end-to-end tests
  cover it", they do not.
- **`role:` principal tokens collide across tenants by construction.**
  `role:owner` is the same literal string in every tenant, unlike user and group
  ids, which are UUIDs. So a document shared with all owners carries a principal
  another tenant's owners genuinely hold — the one ACL shape where the tenant
  clause is the only separation.
- **An ACL change rewrites the vector payload, and re-embeds nothing.** An ACL
  change does not change a vector, only who may match it, so
  `VectorStore.set_acl` uses a payload update. Omitting it fails
  *one-directionally*, which is why it is easy to miss: revocation still works
  (hydration re-checks Postgres) while **granting silently does not** — the
  pre-filter never surfaces the chunk, so a newly-shared document stays
  invisible with nothing logged.
- **`set_payload`, never `overwrite_payload`.** The latter replaces the entire
  payload and would drop `tenant_id`, deleting the field isolation matches on.
- **An admin who removes their own principal from a document locks everyone
  out.** `set_acl` reads the document through the caller's access filter first,
  so after `principals: ["group:finance"]` even the author gets a 404 and can
  never grant it back. Legal, deliberate, and a genuine foot-gun.
- **Local-mode Qdrant does not do payload indexes.** The client says so:
  "Payload indexes have no effect in the local Qdrant." Filters are correct and
  unindexed, so local runs prove behaviour and say nothing about performance.
  What local mode *does* support, verified before designing around it: named
  dense and sparse vectors, filtered search, delete-by-filter, sparse queries,
  and server-side RRF fusion (which M6 decided against; see below).
- **A path-backed local client holds an exclusive lock on its directory.** Only
  one per path per process, which is why `Worker` accepts an injected
  `VectorStore` and why the integration fixtures share exactly one. `:memory:`
  takes no lock but gives each client its own empty storage — it is a different
  constructor argument, not a magic path, because `path=":memory:"` would try to
  create a directory with a name Windows does not allow.
- **Sparse vectors are written from M5 and queried only in M6's hybrid mode.** A collection's
  vector configuration is fixed at creation, and BGE-M3 produces both in one
  pass. Storing dense only would have made M6 a full re-embed of the corpus to
  save nothing.
- **Point id *is* chunk id.** That is what makes re-indexing an overwrite, the
  write path safe to retry, and redelivery unable to inflate the index.
- **An empty sparse vector is omitted, not sent.** Qdrant rejects a sparse
  vector with no entries, and a chunk of pure punctuation legitimately produces
  one. It stays retrievable by its dense vector.
- **`check_compatibility=False` on the client is deliberate.** Its version check
  warns on any minor-version gap including combinations that work; a warning
  nobody can act on is one everybody learns to ignore. Compatibility is
  established instead by CI running the suite against the pinned server image.

### M6 subtleties worth not re-discovering

- **Fusion is ours, in `rag.domain.retrieval`, not Qdrant's.** Each leg is a
  separate search carrying the full tenant and ACL filter. The reasons are in
  docs/adr/0013 §2; the short version is under "Hybrid search is built and
  switched off" below.
- **Qdrant v1.12.4 returns sparse hits that match nothing, scored 0.** It
  happens when the filter matches few points, and embedded mode never does it,
  so only CI caught it. RRF ignores scores and would give those points rank
  credit, so the adapter drops them. Do not remove that check because it looks
  redundant locally.
- **The client is newer than the server.** `qdrant-client` offers a configurable
  RRF `k` and per-leg weights that v1.12.4 does not have. Code using them
  type-checks and works in local mode, so check server features against v1.12.4.
- **Hybrid scores are not cosine similarities.** They are small RRF sums,
  comparable only within one response.

### M8 subtleties worth not re-discovering

- **The `anthropic` SDK logs whole request bodies at DEBUG**, which would put
  questions and passages in our log. `_LIBRARY_LEVELS` holds it at WARNING.
- **structlog's console renderer prints local variables in tracebacks** when `rich`
  is installed, so any failure logged a question, a passage or a password.
  `configure_logging` uses plain tracebacks. Do not switch back.
- **API error messages are not logged**, because they can quote the request. Look up
  the logged `request_id` in the Claude Console. Running out of credit can appear
  as a plain 400, so check the balance first.
- **The SDK does not read `.env`.** `Settings.anthropic_api_key` does, and passes it on.
- **The SDK accepts a stream that simply stops** as finished. The adapter requires
  `message_stop`.
- **The SDK is built on `httpx2`, not `httpx`.** Objects from `httpx` are rejected.
- **Call `uow.release()` before any slow work that needs no database.** FastAPI
  cleans up `yield` dependencies only after the response is sent, and `commit()`
  and `rollback()` both reapply the tenant scope, which takes a connection again.
- **`AnswerStreamResponse` closes its generator explicitly.** Starlette stops
  reading on a disconnect but does not close the body, so a paid model call would
  run on. Every layer that wraps a generator uses `aclosing` for the same reason.
- **Test isolation on what the generator receives**, not on the answer. A model can
  paraphrase, so leaked text may not be recognisable in its output.
- **`migrations/env.py` passes `disable_existing_loggers=False`.** Without it, the
  suite's migration step silences every application logger, and a test asserting
  that something is *not* logged passes on an empty log.
- **Starting the API for `/search` or `/answers` needs the model service**, even
  with the stub generator, because the question is embedded.

## Known limitations

Everything here is a **deliberate, known gap**, not a bug and not an oversight.
Each entry says what breaks, why it is that way, and what the real fix is, so
that none of it has to be reconstructed by reading the code. If you hit one of
these, the decision has already been made — extend it or reverse it on purpose,
do not "fix" it by accident.

Ordered roughly by how likely you are to trip over it.

### A hung parse leaks a thread

**What happens.** `IngestionPipeline._parse` runs the parser under
`anyio.fail_after(parse_timeout_seconds)` inside `anyio.to_thread.run_sync`.
When the timeout fires, the *job* fails correctly and the worker moves on — but
**Python cannot cancel a thread**. There is no interface for it and never has
been. The thread keeps running whatever it was doing, holding its memory and
burning a core, and for a genuine infinite loop it never stops. The worker
process must be restarted to reclaim it.

**Why it is like this.** The alternative is a `ProcessPoolExecutor`, where a
hung child *can* be killed. That costs inter-process serialisation of every
document body — real overhead on the hot path for a failure mode we have not yet
observed — and adds a pool lifecycle to manage, supervise, and test.

**What actually protects us instead.** The timeout is the backstop, not the
defence. The defence is the caps in `IngestionSettings`, which bound the work
before it can become unbounded: `max_pdf_pages`, `max_extracted_bytes`,
`max_compression_ratio`, `max_archive_entries`. Those are why a hang is expected
to be rare rather than routine. The blast radius is also already bounded: a
worker runs **one job at a time**, so a leaked thread degrades one container
that an orchestrator will restart, not a shared pool.

**The real fix.** Move parsing to a process pool, or to a subprocess per
document. Do it when a hang is *observed*, not on principle — and if you do,
delete this entry rather than leaving it to rot.

**Where to look.** `rag/services/pipeline.py::_parse`, `docs/adr/0010`.

### The rate limiter is per worker process

**What happens.** `InProcessRateLimiter` holds token buckets in memory. With N
uvicorn worker processes, a tenant gets N times the configured allowance,
because each process enforces the limit independently and none of them know
about the others.

**Why it is like this.** Redis is not a dependency until M9. Shipping nothing
until then would have left `/auth/login` — the credential-stuffing surface, and
the only unauthenticated write in the system — with no limit at all for seven
milestones.

**What contains it.** `ServerSettings.workers` defaults to **1**, and the
deployment story is replica scaling, so the limit is exact locally and in a
single-process container. It is approximate the moment there are several.

**The real fix.** The M9 Redis adapter, behind the same `RateLimiter` port. No
call site changes.

**Where to look.** `rag/adapters/ratelimit/inprocess.py`, `docs/adr/0008`.

### Access-token revocation has a one-second boundary

**What happens.** `users.tokens_valid_after` rejects tokens issued before it.
A JWT `iat` is a NumericDate and carries **whole seconds**, while the watermark
has microsecond precision — so the comparison truncates, and a token minted in
the *same second* as a revocation survives.

**Why it is like this.** It is forced by the resolution of `iat`, not chosen.
Comparing exactly would reject the replacement token that a password change
hands back, making that flow return a pair that was already dead.

**What is exact.** Refresh-token revocation, which is database rows, not a
timestamp comparison. Password change and forced logout revoke both, so the
window applies only to an access token already in flight, for under a second.

**Where to look.** `User.accepts_token_issued_at`, `tests/unit/test_models.py`
(the boundary is pinned there), `docs/adr/0007`.

### The blob store is single-node

**What happens.** `FilesystemBlobStore` writes to local disk. Two API replicas
do not share one, so an upload handled by replica A and parsed by a worker on
node B would not find its bytes.

**Why it is like this.** There is no Docker on the primary dev machine, so MinIO
cannot run here. Writing the `BlobStore` port first means S3 is one adapter and
one wiring line rather than a refactor of every call site.

**What contains it.** `docker/compose.yml` mounts one `blob-data` volume shared
by the API and worker, so the containerised single-node setup is correct.

**The real fix.** An S3-compatible adapter at deployment.

**Where to look.** `rag/adapters/blobs/filesystem.py`, `docs/adr/0009`.

### Orphan blobs accumulate

**What happens.** Uploads write the blob *before* committing the document row
(deliberately — see ADR-0009). If the commit then fails, the bytes stay on disk
with nothing referencing them, forever. Nothing collects them.

**Why it is like this.** The ordering is correct: the alternative is a job whose
bytes do not exist, which is a user-visible failure rather than invisible
garbage. Orphans are the cheaper mistake.

**The real fix.** A sweep that lists blobs and deletes any with no matching
`documents.blob_key`. Belongs in M12 with the ACL reconciliation job it
resembles.

### No reindex tooling, and no drift detection

**What happens.** `REINDEXING` is a state in the machine that nothing drives.
There is no command to rebuild the index from Postgres, and nothing detects
drift between the *four* places an ACL now lives: the `document_permissions`
rows, the array on `documents`, the copy on every chunk, and the Qdrant payload.

**Why it is like this.** The architectural promise of ADR-0001 is intact —
chunk text plus the model service is everything a rebuild needs — and the write
paths keep the four in step within a request. What is missing is the repair tool
for when they nonetheless diverge: a partial write, a restored snapshot, a crash
between the commit and the payload update.

**What contains it.** Drift fails safe in the direction that matters. A stale
*permissive* index cannot disclose, because hydration re-checks Postgres under
row-level security and drops the row — asserted by
`test_a_stale_index_still_cannot_disclose`. A stale *restrictive* index costs
recall: a document stays invisible to someone it was shared with.

**The real fix.** M12, alongside the ACL reconciliation job ADR-0006 already
scheduled. A `rag-admin reindex` would also make `REINDEXING` mean something.

### Search fetches document titles one query at a time

**What happens.** `RetrievalService._document_titles` calls
`documents.get(id, access)` once per distinct document in a result set. With
`top_k=100` spread across 100 documents that is 100 round trips on the hottest
read path in the system.

**Why it is like this.** The read has to be ACL-aware, and
`DocumentRepository` has no batch method that takes an `AccessFilter`. Adding
one is straightforward; it was left out of M5 to keep the repository surface
from growing alongside everything else the milestone introduced.

**What contains it.** Each call is a primary-key lookup under row-level
security, the loop is bounded by `top_k` (max 100), and real result sets cluster
into a handful of documents rather than spreading evenly. So it is a few
milliseconds in practice and a bad shape in principle.

**The real fix.** `DocumentRepository.get_many(ids, access)`, mirroring
`ChunkRepository.get_many`, and one call instead of the loop.

### Hybrid search is built and switched off

**What happens.** `/search` ranks by the dense vector unless
`RAG_RETRIEVAL__MODE=hybrid`, which adds the sparse vectors written since M5.
Switching needs no re-indexing.

**Why it is like this.** Nothing has measured whether hybrid helps, and it can
hurt. The stub's dense vectors are hashes, so only real BGE-M3 weights can say.

**Do not replace the two batched searches with `prefetch` + `FusionQuery`.** An
outer filter is not propagated into prefetches in local mode, and returned
another tenant's point when probed. The pinned server also fixes the RRF
constant and leaves ties unordered.

**The real fix.** The golden set and decision rule in docs/adr/0013 section 5.

### Token counts are estimates *unless configured otherwise*

**Resolved in M4, but not by default.** `BgeTokenCounter` exists and is exact.
`IngestionSettings.tokenizer` still defaults to `heuristic`, so a fresh clone
runs with no 17 MB download; the container image sets `bge-m3` because it bakes
the vocabulary in.

**What to do.** Production should set `RAG_INGESTION__TOKENIZER=bge-m3` and
point `TOKENIZER_PATH` at a fetched `tokenizer.json`. Note that **changing this
after ingesting anything requires a re-chunk** — existing chunks were sized by
the other counter, and the two disagree by roughly 10%.

**Why not just default to `bge-m3`.** It would make `uv run pytest` on a fresh
clone fail on a missing file, and the estimator is genuinely adequate for the
sizes involved. The failure mode being avoided — chunks silently over the
model's window — is now caught anyway, because the service *rejects* over-length
input rather than truncating it.

### The GPU model service is not covered end to end by CI

**What happens.** `model_service/flag.py` — the module that actually loads
BGE-M3 and calls it — is never executed by CI, because there is no GPU runner.
`docker/Dockerfile.model` is linted (`docker buildx build --check`) but never
built, because a full build pulls torch and the bundled CUDA runtime on every
push for an image no runner can execute.

**Why it is like this.** GPU runners are not free and this is the one part of
the system that genuinely needs specific hardware.

**What contains it.** Everything above the model is covered on CPU, and covered
for real rather than by mocking: `StubBackend` is a true implementation of
`InferenceBackend`, CI starts an actual model-service process with it, and the
integration suite hits it over a real socket. `flag.py` is deliberately kept
thin — load, call, convert types — with every decision that could live in tested
code pushed up into `app.py`, `batching.py` and `tokenizer.py`. The FlagEmbedding
`device`/`devices` kwarg rename is handled by reading the signature rather than
guessing, because that library is the most likely thing to move underneath us.

**The real fix.** A self-hosted GPU runner, or a nightly job on the dev box.
Worth it around M10, when the eval harness needs real vectors anyway.

**Where to look.** `src/model_service/flag.py`, `docs/adr/0011` §10.

### Cross-request micro-batching is deferred

**What happens.** The model service serialises GPU access with one lock and
sub-batches *within* a request. Two clients each sending one text get two
forward passes, where a micro-batcher would have merged them into one.

**Why it is like this.** ADR-0004 specified the micro-batcher; ADR-0011 defers
it. A caller already sends many texts per request, which captures most of the
win. The remainder shows up only under many small concurrent requests — query
-time embedding, which `/search` has done since M5 — and building it now means
tuning a `max_wait_ms` against a load shape nobody has measured.

**What contains it.** The lock is released between batches, so a caller sending
256 texts does not lock everyone else out for the duration; requests interleave
at batch granularity.

**The real fix.** Build it when M10's eval harness can measure the difference.

### A second model-service worker will not fit

**What happens.** Model weights are per process. `--workers 2` loads two copies
into VRAM and the second one fails with an out-of-memory error on any card this
fits on at all. There is deliberately no setting for it.

**What to do instead.** Scale with GPUs, not with processes on one GPU. Same
reasoning as `ServerSettings.workers` defaulting to 1 for the API, but here it
is a hard physical limit rather than a preference.

### Parsing gaps

- **No OCR.** A scanned PDF has no text layer, so it fails as "no extractable
  text" rather than silently becoming a `READY` document with zero chunks.
  Loud is correct; OCR is a separate service with a GPU budget.
- **No PDF layout reconstruction.** Multi-column pages extract in content-stream
  order, which is sometimes wrong. Fixing it properly means layout analysis.
- **DOCX drops headers, footers, and footnotes.** Headers and footers are
  usually a page number and a banner repeated on every page — noise that would
  be embedded into every chunk, so losing them is closer to a feature.
  **Footnotes are a genuine loss.** Tables *are* extracted.

### Access-model gaps

- **Flat groups only.** Nested groups need recursive expansion when building a
  caller's principal set — a cheap Postgres recursive CTE, but scope we do not
  need yet.
- **No ACL reconciliation job.** A document's ACL lives in three places: the
  `document_permissions` rows, the array on `documents`, and a copy on every
  chunk. `set_acl` rewrites all three in one transaction, and a test asserts the
  reprojection — but nothing detects drift if they ever diverge. M12.
- **A suspended tenant can still write.** `TenantStatus.SUSPENDED` is documented
  as "reads continue, writes stop", and login honours it, but no write path
  checks it yet.
- **`DOCUMENT_DELETE` is admin-only.** There is no per-document ownership model,
  so a member cannot delete their own upload. Deliberate: adding ownership means
  an owner check on every path, and it is one predicate to add later.

## Next

This is a portfolio project: realistic, but nothing that no traffic justifies.
README "Roadmap" has the trimmed plan, in build order: **M8 → M10 → M7 → demo
page → M11 → M12**. M9 (Redis, caching), M13, LangGraph and the circuit breaker
are dropped, so "M9" elsewhere means "if this ever needs it". Do not reintroduce
them without asking.

### Finishing M8

The code is done but has never produced a live answer, only a live 401. With a key in `.env`, run
`uv run python scripts/check_claude.py` (a few cents, no database) and read the
answers. It fails if a citation does not match its source, which is the one thing
scripted tests cannot settle: whether the API counts characters as Python does.
Then ask one question through `/answers` itself. Use only public documents.

### Finishing M6 (part of M10)

The code is done. What is missing is evidence that hybrid ranks better than
dense, and docs/adr/0013 §5 fixes the rule for that in advance:

1. **Choose a corpus**: at least 500 chunks, and safe to publish. This is the
   open question in ADR-0013 and it blocks everything after it.
2. **Label at least 40 queries** across paraphrase, identifier and mixed kinds,
   before looking at any results.
3. **Run it with real weights** on the GPU box: `uv sync --extra gpu`,
   `scripts/fetch_models.py`, then `scripts/eval_retrieval.py --corpus <dir>
   --golden <file>`. The script gives no verdict with the stub backend.
4. **Apply the rule.** Hybrid becomes the default only if Recall@10 is no lower
   and the MRR@10 gain has a 95% interval excluding zero. Otherwise stay dense;
   "inconclusive" means more queries, not a looser rule.

The same set then decides whether M7's reranking helps. The model service already
serves it.

Also outstanding, in rough priority order:

- **Batch the document title lookup** in `RetrievalService` (see "Search fetches
  document titles one query at a time").
- **Flip `model-service` and `qdrant` to `required=True`** if and when search
  becomes the dominant traffic — but read the reasoning in `rag/api/main.py`
  first, which argues against it and has already reversed once.
- **`rag-admin reindex`**, which would give `REINDEXING` something that drives
  it and make ADR-0001's rebuild promise operational rather than theoretical.
- **The ACL reconciliation job** (M12), now that an ACL lives in four places.

Add new permissions to `rag.domain.authz.MINIMUM_ROLE` rather than checking
roles inline — the table is what makes "which endpoints can a viewer reach?"
answerable.
