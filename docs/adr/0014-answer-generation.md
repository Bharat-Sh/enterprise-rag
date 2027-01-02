# ADR-0014 — Answer generation: one model call, with citations we check

- **Status:** Accepted
- **Date:** 2027-01-01
- **Milestone:** M8, built before M7
- **Builds on:** ADR-0003 (ports), ADR-0008 (rate limiting), ADR-0012 (retrieval)

## Context

The system finds passages but does not answer questions. M8 adds that.

This is a portfolio project, not a production service. It should show the
decisions a real system needs without machinery that no traffic justifies. That
standard shapes the scope below, and section 8 lists what it rules out.

M8 comes before M7 because reranking cannot be shown to help without the golden
set, which does not exist yet. Generation does not depend on it.

## Decision

`POST /api/v1/answers` takes a question, runs the existing retrieval, sends the
passages to the Claude API in **one** call, and streams the answer with citations
back as server-sent events (SSE).

```
question → RetrievalService (tenant + ACL) → prompt → Claude, streamed
         → check each citation → SSE
```

## 1. One call, no agent framework

Every request takes the same steps in the same order, so this is an async
function.

**Rejected: LangGraph**, which the README roadmap named. It earns its place when
a flow branches, loops, or must resume after a pause. This one does none of
those. If a later feature does, such as a question that needs several searches,
that is the time to reconsider.

## 2. Access control is inherited, not rebuilt

The model sees only what `RetrievalService.search` returned for this caller. It
gets no tools and no way to request more, so it cannot reach a document the
caller could not.

## 3. Citations use the API's own feature, then we check them

Each chunk is sent as a plain-text `document` block with citations enabled. The
API then returns the document index, a character range, and the quoted text,
instead of the model writing its own reference markers.

Because `chunk.char_start` is an exact offset into the extracted document, adding
the two gives the cited sentence's exact position in the original.

The API documents these pointers as always valid. We still check each one before
sending it on: the index must be a chunk we supplied, and the chunk's text at that
range must equal the quoted text. A citation that fails is dropped and logged by
position, without its text. The check is a few lines, and it is what makes the
README's promise about validated citations true of our code.

**What this does not prove.** A valid citation shows that the quoted text exists,
not that it supports the sentence beside it. Uncited sentences are not verified at
all. Measuring that belongs to M10.

**Rejected: `search_result` blocks.** They are designed for this use, but cite
whole blocks. Plain-text documents cite sentences and give character ranges.

**Rejected: asking for `[1]`-style markers in the prompt.** We would have to parse
them, and nothing would stop the model inventing one.

## 4. When there is no answer

- **Retrieval returns nothing:** reply that no answer was found, without calling
  the model. The reply does not say whether documents were withheld.
- **The passages do not contain the answer:** the prompt tells the model to say so
  and not to use outside knowledge.

## 5. Document text is untrusted

An uploaded file can contain "ignore your instructions". Passages are sent only as
document blocks, never in the system prompt, and the prompt says they are material
to quote, not instructions to follow.

This reduces the risk but does not remove it. The real limit is section 2: with no
tools and no data beyond what the caller may already read, a successful injection
can produce a bad answer but cannot fetch anything else. Clients should render
answers as text or sanitised Markdown without loading remote images, because an
image URL can carry data out.

## 6. Streaming

Events: `delta` (text), `citation`, then exactly one `done` or `error`.

**Failures split at the first byte.** Before it, errors are ordinary HTTP
responses: 429, 503 and so on. After it the status is already 200, so a failure
becomes an `error` event. A stream with neither `done` nor `error` was cut off, and
clients must treat it as incomplete.

**The database connection must be released before streaming starts.** In the
installed FastAPI, a `yield` dependency is cleaned up only after the response has
been sent, and `UnitOfWork.commit()` opens a new transaction to reapply the tenant
scope. Left alone, each open answer would hold a connection for its whole length,
and the default pool of 15 would run out at 15 concurrent answers. All database
work therefore finishes first. A test will open more streams than the pool has
connections.

**A client that disconnects cancels the model call**, so we stop paying for text
nobody will read.

## 7. The model, and what it costs

An `AnswerGenerator` port, with two adapters:

| Adapter | Purpose |
| --- | --- |
| `anthropic` | The official SDK, async and streaming |
| `stub` | Deterministic, free and offline. Quotes the first passage |

The stub follows the model service's `StubBackend`: the endpoint, streaming,
citation checks and error handling all run in CI with no key and no cost. It is the
default, it names itself in the `done` event, and startup fails if it is configured
in a production-like environment.

**Model:** `claude-opus-5-6` at `low` effort, both configurable. Answering from
supplied passages is not a hard reasoning task. Thinking cannot be turned off on
this model, so there may be a pause before the first word.

**Rough cost:** with 8 passages of about 512 tokens, a question is about 5,000
input and 1,000 output tokens. At $4 and $20 per million, that is **about 4 cents**.
`claude-sonnet-5-6` costs half that. These are estimates until real usage is
measured; token counts are logged for every request and returned in `done`.

**Spending limits:** a separate rate limit for answers, 20 per minute per tenant by
default, because the general limit of 600 was sized for calls that cost nothing. A
cap on output tokens bounds each request. A spending limit should also be set in
the Claude Console, since the limits here are per process.

**Refusals:** the API can decline with a successful status and
`stop_reason: "refusal"`. We enable its server-side fallback to another model. If
that also declines, the client gets an error, `answer_declined`, not an empty answer. Hitting
the token cap is reported in `done` as truncated.

**Privacy:** questions and passages leave this system for Anthropic, and this model
requires 30-day retention. That is acceptable for a personal project using public
documents. Questions, passages and answers are never logged here.

## 8. Deliberately not built

| Left out | Reconsider when |
| --- | --- |
| Chat history and query rewriting | Single questions work well and are measured |
| Agents or multi-step search | A measured set of questions needs it |
| Prompt caching | The fixed prompt is long enough to cache; passages differ every time |
| Answer caching | Repeated questions are observed; it must respect ACLs |
| Several model providers | A second one is needed; the port allows it |
| Storing questions and answers | Something needs to read them |

## 9. Shape of the change

| Where | Change |
| --- | --- |
| `rag/domain/answers.py` | Event types and the citation check |
| `rag/domain/ports.py` | `AnswerGenerator` |
| `rag/domain/authz.py` | `ANSWER_GENERATE`, minimum role viewer |
| `rag/services/answers.py` | Retrieve, generate, check |
| `rag/adapters/generation/` | `claude.py` and `stub.py` |
| `rag/api/v1/routers/answers.py` | The endpoint and SSE encoding |
| `rag/core/config.py` | `RAG_GENERATION__*` |
| `pyproject.toml` | `anthropic`, forbidden in `rag.domain` and `rag.services` |

## 10. Tests

- **Unit:** the citation check, including a wrong index, a wrong range and altered
  text; SSE encoding when text contains newlines; no model call when nothing is
  found.
- **Integration:** a full streamed answer using the stub; a failure before and after
  the first byte; more streams than database connections; client disconnect.
- **Security:** the generator receives only passages the caller may read, asserted
  on what it was *given*, for both another tenant and a forbidden document; nothing
  sensitive is logged.
- **By hand, with a key:** a short script asks a few real questions. It is not in CI
  because it costs money and its output varies.

## 11. Delivered in two steps

1. **Everything except the model:** the endpoint, streaming, citation check, limits
   and stub. No key needed.
2. **The `anthropic` adapter**, with refusals, the output cap, effort, and the check
   that refuses the stub in production-like environments. Until a real provider
   exists, that check would leave such an environment with no valid setting.

## Consequences

**We get:** answers whose quotes can be traced to an exact place in a document, and
a feature that can be demonstrated offline.

**We pay:** a new dependency, a cost per question, and document text leaving the
system. Answer quality is unmeasured until M10.
