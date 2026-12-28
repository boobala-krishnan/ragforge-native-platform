# RAGForge

Modular, testable, Docker-ready Retrieval-Augmented Generation platform built on
FastAPI, PostgreSQL + pgvector, SQLAlchemy 2.x, and Alembic.

> **Status:** M0–M6 are implemented and tested (foundation, ingestion, retrieval,
> grounded generation, evaluation, hybrid retrieval + reranking, and production
> hardening: body limits, rate/concurrency guards, claim-token ingestion, stale
> task reaping, statement timeouts, GIN full-text index, pinned Docker build
> with smoke test, and CI workflow). The repository is initialized locally with
> Git (`main` branch); the CI workflow has not yet run on GitHub because no
> remote is configured yet. LangChain/LangGraph are
> planned for M7 only and are not dependencies of the core.
> `WORKFLOW_STATE.md` is the authoritative record of milestone status, verified
> commands, and known limitations.

## Architecture (native RAG pipeline)

```text
src/ragforge/
  api/          FastAPI routes, Pydantic schemas, middleware, error envelope
  core/         Settings (RAGFORGE_* env, SecretStr), logging, errors, retry, storage
  db/           SQLAlchemy models, Alembic migrations, repository protocol + SQL/in-memory
  ingestion/    Upload validation, parsers (PDF/DOCX/TXT/MD/HTML/CSV), normalization, chunking
  embeddings/   Provider interface, deterministic fake provider, OpenAI-compatible HTTP provider
  retrieval/    Query embedding, vector + hybrid RRF search, filters, reranking, score semantics
  generation/   Prompt builder, citation validation, LLM providers, grounded chat service
  evaluation/   Versioned datasets, deterministic metrics, optional RAGAS adapter, reports
  services/     Document ingestion/evaluation orchestration and background task entry points
```

PostgreSQL with the `pgvector` extension is the only vector store. SQLite is never
used as a substitute, including in tests. `InMemoryRepository` exists for fast
unit/API tests only and mirrors the SQL filter and cosine-similarity semantics.

## Quickstart (local)

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/). PostgreSQL + pgvector
can be started with Docker Compose first:

```powershell
docker compose up -d db          # pgvector/pgvector:pg17 on 127.0.0.1:5433
uv sync --extra dev
Copy-Item .env.example .env      # edit values as needed; never commit .env
```

For host-side tooling, point `RAGFORGE_DATABASE_URL` at the published port, e.g.
`postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge` (pure-Python
`pg8000` driver) or `postgresql+psycopg://...` if the psycopg binary driver works
on your host. Then apply migrations and start the API:

```powershell
uv run alembic upgrade head
uv run uvicorn ragforge.main:app --reload
```

Open http://127.0.0.1:8000/docs. `GET /health` is liveness; `GET /ready` checks
database readiness. Endpoints are under `/api/v1`.

## Quickstart (Docker Compose)

```powershell
docker compose up -d --build
docker compose ps
```

The API container applies Alembic migrations on startup and binds only to
`127.0.0.1:8000`; PostgreSQL is published only on `127.0.0.1:${RAGFORGE_DB_PORT:-5433}`
for host-side migration/integration tooling. Both images pin base image digests
(`python:3.12-slim` and `pgvector/pgvector:pg17`), and the API image installs
dependencies from the checked-in `uv.lock` with `uv sync --frozen --no-dev
--no-editable` in a multi-stage build, with the `uv` installer itself
hash-pinned. The API image build and a live smoke test (health/readiness,
upload → ingest → hybrid retrieval → grounded chat → evaluation, delete) are
verified; see `WORKFLOW_STATE.md` for the recorded commands and the CI workflow
note.

Compose configuration and `.env`:

- A `.env` file is **optional** for `docker compose`. When present it is loaded
  into the `api` container via `env_file` (all `RAGFORGE_*` overrides such as
  upload limits, provider base URLs/keys, retrieval settings, and timeouts
  apply), while the explicit `environment` mapping still takes precedence.
- The Compose `api` service **always** connects to the internal `db` service
  (`postgresql+psycopg://<POSTGRES_USER>:<POSTGRES_PASSWORD>@db:5432/<POSTGRES_DB>`,
  default `ragforge` credentials). The host-oriented `RAGFORGE_DATABASE_URL` in
  `.env` (for example `localhost:5433`) is used only by host-side commands
  (`alembic`, baseline scripts, tests) and is intentionally **not** passed into
  the container, where `localhost` would mean the API container itself. Override
  the database credentials with `POSTGRES_USER` / `POSTGRES_PASSWORD` /
  `POSTGRES_DB` (used by both services; `.env.example` has commented
  placeholders). Those values are interpolated directly into the internal
  connection URL, so use URL-safe characters only (letters, digits, `-`, `_`,
  `.`, `~`) or URL-encode reserved characters such as `@ : / # % ?`; otherwise
  the URL is malformed and container migrations fail. Compose `db` defaults are
  for local development only.

## API overview (`/api/v1`)

| Method/path | Purpose |
| --- | --- |
| `POST /documents/upload` | Multipart upload; 201 new or 200 duplicate by content checksum |
| `POST /documents/{document_id}/ingest` | Queue ingestion (202) from any status; idempotent re-ingest replaces chunks |
| `GET /documents/{document_id}/status` | Processing status, chunk count, embedding identity |
| `GET /documents` | Paginated document listing |
| `DELETE /documents/{document_id}` | Delete document, chunks, vectors, stored file |
| `POST /chunking/preview` | Preview chunks for text and chunk parameters |
| `POST /embeddings/test` | Verify configured embedding provider and vector dimension |
| `POST /retrieval/search` | Retrieval-only vector/hybrid search with filters, reranking, score semantics |
| `POST /chat/query` | Grounded answer with validated citations or abstention |
| `POST /evaluation/run` | Validate dataset/config, persist a run, execute in background (202) |
| `GET /evaluation/results/{run_id}` | Run status, config snapshot, JSON results, Markdown report |

All `/api/v1` routes are gated by the optional shared API key (`X-API-Key` or
`Authorization: Bearer ...`) when `RAGFORGE_API_KEY` is set. Error responses use a
consistent envelope: `{"error": {"code", "message", "details", "request_id"}}`.

### Retrieval: vector, hybrid RRF, and reranking

`POST /retrieval/search` (and `POST /chat/query`, which accepts the same retrieval
controls) supports two explicit strategies, selected per request with `strategy`
or via `RAGFORGE_RETRIEVAL_STRATEGY` (`vector` default, or `hybrid`):

- **Vector (`vector`)**: `score` is cosine similarity `1 - cosine_distance` in
  `[-1, 1]`, with raw `distance` and `score_type="cosine_similarity"`;
  `retrieval_source="vector"`. `min_similarity` filters candidates.
- **Hybrid (`hybrid`)**: embeds the query once, then runs both repository search
  legs with the same `filters` and candidate pool size
  `max(top_k, hybrid_candidate_k, rerank_candidate_k when reranking)`:
  - vector leg: pgvector cosine search, honoring `min_similarity`;
  - lexical leg: PostgreSQL full-text search using
    `websearch_to_tsquery('simple', query)` and `ts_rank_cd`. `min_similarity`
    does not apply to this leg because a `ts_rank_cd` value is not a similarity.

  Both legs exclude non-indexed documents and restrict matches to chunks whose
  stored embedding model/dimension equal the configured provider, so stale
  incompatible chunks are never mixed into hybrid results. Filters are applied
  in SQL for both legs.

  Hits are fused with Reciprocal Rank Fusion:
  `score = sum(1 / (rrf_k + rank))` over each leg where the chunk appears,
  with 1-based ranks over each leg's candidate list (duplicate chunk IDs within
  a leg keep their first rank). Ordering is RRF score descending, then best
  single-leg rank, then chunk ID for determinism. Results report
  `retrieval_source="hybrid"`, `score_type="rrf_score"`, and `score` is the RRF
  score (always positive, **not comparable to cosine similarity**). `distance`
  is the cosine distance only when the chunk was a vector candidate, otherwise
  `null`. Tuning parameters: `hybrid_candidate_k` (1–200, default 20) and
  `rrf_k` (1–1000, default 60).
- **Reranking**: `reranker` (`none` default, or `lexical`; also
  `RAGFORGE_RETRIEVAL_RERANKER`) reorders the candidate pool and returns the top
  `top_k`. The effective pool size is
  `max(top_k, hybrid_candidate_k, rerank_candidate_k)` for hybrid and
  `max(top_k, rerank_candidate_k)` for vector, with `rerank_candidate_k` bounded
  1–200 (default 20). The
  built-in `lexical` reranker is a deterministic, dependency-free heuristic: its
  `rerank_score` is unique query-token coverage
  `|query_tokens ∩ chunk_tokens| / |query_tokens|` in `[0, 1]` (Unicode-aware
  lowercased alphanumeric runs), ties preserve the incoming retrieval order, and
  results are ordered by `rerank_score` descending. It is **not** a semantic
  cross-encoder. Base `score`/`score_type`/`retrieval_source` semantics are
  unchanged; responses include `reranker`, `rerank_candidate_k`,
  `hybrid_candidate_k`, and `rrf_k` echoing effective settings.

Rerankers implement the `Reranker` protocol in `src/ragforge/retrieval/rerank.py`
(`name`, `rerank(query, hits, *, top_k)`) and are selected through
`build_reranker(name)`, so a provider-backed cross-encoder can be added later
without changing retrieval or API contracts. Chat citation numbering follows the
final (possibly reranked) source order. Filters are applied inside the database
query for every leg. Migration `0002_hardening` adds the GIN expression index
`ix_chunks_content_tsv` on `to_tsvector('simple', content)` used by the lexical
leg (matching the query predicate).

## Evaluation

`POST /api/v1/evaluation/run` validates the dataset and configuration synchronously
(validation failures persist no run), stores a `running` row in `evaluation_runs`
with a full configuration snapshot, then executes via FastAPI `BackgroundTasks`.
`GET /api/v1/evaluation/results/{run_id}` returns status (`running`, `completed`,
`failed`), config, machine-readable results, and a concise Markdown report.

### Datasets

Datasets live in `RAGFORGE_EVALUATION_DATASET_DIR` (default `evaluation/datasets`)
and are addressed by name (`^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$`; no path traversal):

- `<name>.json` (preferred): `{"name", "version", "description"?, "metadata"?, "samples": [...]}`
- `<name>.jsonl`: one sample object per non-empty line; name is the file stem and
  version is `sha256:<first 16 hex chars of file>`

Each sample requires a unique `id`, a `question`, and at least one relevance label:
`relevant_chunk_ids` (UUID list) **or** `relevant_document_ids` **or**
`relevant_document_filenames` (document-level). Mixing chunk- and document-level
labels, or `relevant_document_ids` with `relevant_document_filenames`, in one
sample is rejected. Label filenames are trimmed of surrounding whitespace.
`expected_answer` is required for every sample when evaluating
`generation`/`both` mode or when RAGAS is requested. Files are UTF-8, limited to
5 MiB, and capped by `RAGFORGE_EVALUATION_MAX_QUERIES`.

### Metrics and modes

- `evaluation_type`: `retrieval`, `generation`, or `both`; `k_values` defaults to
  `[1, 3, 5]` filtered to values `<= RAGFORGE_RETRIEVAL_MAX_TOP_K` (at most 10
  distinct values, each `<= RAGFORGE_RETRIEVAL_MAX_TOP_K`).
- `strategy` (`vector`|`hybrid`, default settings) and `reranker`
  (`none`|`lexical`, default settings) select the retrieval configuration for the
  run. The config snapshot records `strategy`, `top_k` (= max `k`), `reranker`,
  `hybrid_candidate_k`, `rrf_k`, `rerank_candidate_k`, `min_similarity`,
  `filters`, and embedding identity; per-query retrieved entries and generation
  source entries include `score_type`, `distance`, and `rerank_score` (null
  without reranking); chat citations also include `score_type` and
  `rerank_score` so score semantics are explicit without cross-referencing
  retrieval metadata. Runs with different retrieval configs are only comparable
  when dataset, corpus, providers, and all other settings match.
- Deterministic retrieval metrics per K: **Recall@K**, **Precision@K** (denominator
  `K`), **Hit Rate@K**, **MRR@K**, **NDCG@K** (binary relevance, `IDCG@K` over
  `min(K, |relevant|)`). Retrieved identifiers are deduplicated by first rank; an
  empty relevant set yields `null` and is excluded from the macro mean while
  `defined`/`total` counts are reported.
- Generation **deterministic signals** (bookkeeping, not quality judgements):
  sample/answered/abstained counts, abstention rate, LLM call count, samples with
  invalid citation markers, invalid marker count, average citations per answered
  sample, average latency. Per-query results omit chunk text/contexts; citations
  and retrieved source metadata are validated/recorded.
- **RAGAS metrics** (faithfulness, answer relevancy, context precision/recall,
  answer correctness) are optional, reported as `metrics_kind: "llm_judged"` in a
  separate `generation.ragas` section, and never merged with deterministic numbers.

Quick example:

```powershell
$run = Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/v1/evaluation/run `
  -ContentType application/json `
  -Body '{"dataset":"sample","evaluation_type":"both","k_values":[1,3,5]}'
Invoke-RestMethod "http://127.0.0.1:8000/api/v1/evaluation/results/$($run.run_id)"
```

### Optional RAGAS adapter (unverified live)

RAGAS is an optional extra (`uv sync --extra ragas`; currently constrained to
`ragas>=0.2,<1`, not exact-pinned). Core imports and deterministic evaluations
never import RAGAS. To request `use_ragas: true`, the application must be
constructed with a configured `RagasAdapter` exposing evaluator LLM/embeddings
wrappers; otherwise the run is rejected up front with 422. The adapter lazily
calls the RAGAS `evaluate(...)` interface with `EvaluationDataset.from_list(...)`
and the five metric classes, which targets the 0.2–0.4 legacy API and may need
adjustment for other RAGAS releases. **Live RAGAS execution has not been verified
in this environment** (no optional extra install or judge credentials);
unit/API tests exercise the adapter through an injected runner and validate
normalization/error containment. Samples with zero retrieved contexts are skipped
and listed in `generation.ragas.skipped_sample_ids`. If the judge fails, the run
is marked `failed` with a safe error message while deterministic retrieval and
generation results are still persisted. The run config and report record
best-effort adapter/transport/package/evaluator provenance.

### Repeatable baseline

The checked-in baseline is a **deterministic fake-provider smoke baseline**, not a
semantic quality benchmark:

```powershell
uv run python scripts/run_baseline.py `
  --database-url postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge
```

The script applies migrations, idempotently ingests `evaluation/samples/*.txt`
(reusing indexed documents only when filename, parser/chunking settings, and
embedding provider/model/dimension match; mismatched documents are re-ingested
and a same-content/different-filename conflict is a hard error), runs a `both`
evaluation over `evaluation/datasets/sample.json` filtered to the sample corpus
with `k_values=[1,3,5]`, and overwrites `evaluation/baselines/<name>.json` and
`.md` (`--name` defaults to `fake_baseline`). `--strategy` (`vector`|`hybrid`)
and `--reranker` (`none`|`lexical`) are recorded in the run config for comparable
retrieval experiments. Metrics are deterministic for the recorded config; run
IDs, timestamps, and latencies vary per run. Do not claim quality improvements
without comparable runs using the same dataset/config.

Two comparable fake-provider baselines are checked in over the same corpus,
dataset, providers, and `k_values`:

- `fake_baseline.{json,md}`: `strategy=vector`, `reranker=none` — K=1
  recall/precision/hit_rate/MRR/NDCG = `0.857143`; K=3 recall/hit_rate `1.0`,
  precision `0.333333`, MRR `0.928571`, NDCG `0.947276`; K=5 precision `0.2`,
  otherwise the same.
- `fake_baseline_hybrid.{json,md}`: `strategy=hybrid`, `reranker=lexical`,
  `hybrid_candidate_k=20`, `rrf_k=60`, `rerank_candidate_k=20` — K=1
  recall/precision/hit_rate/MRR/NDCG = `1.0`; K=3 precision `0.333333`, other
  metrics `1.0`; K=5 precision `0.2`, other metrics `1.0`.

The second baseline changes two variables at once (`strategy` and `reranker`),
so it is an end-to-end composite comparison, not an isolated measurement of
either change; use `--strategy`/`--reranker` with distinct `--name` values to
run one-variable-at-a-time experiments. These numbers are **not** evidence that
hybrid retrieval or lexical reranking improves real-world or semantic RAG
quality: the deterministic fake embedding provider hashes vocabulary tokens and
the lexical reranker scores query-token coverage, so lexical overlap is favored
by construction on this small corpus. Re-evaluate with a real embedding provider
and a representative labeled dataset before drawing quality conclusions.

## Tests and lint

```powershell
uv run ruff check .
uv run pytest -q
```

Offline tests use fake providers and `InMemoryRepository` (whose lexical leg is
a documented OR-based token-overlap approximation of PostgreSQL full-text
search); real-PostgreSQL tests are skipped with a reason unless
`RAGFORGE_TEST_DATABASE_URL` is set:

```powershell
$env:RAGFORGE_TEST_DATABASE_URL = "postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge_test"
uv run pytest -q
```

Set `RAGFORGE_REQUIRE_INTEGRATION=1` in CI to make missing integration configuration
fail instead of skip. A configured-but-unusable database fails loudly; SQLite is
never substituted. Integration tests drop/recreate schema objects (including
migration downgrade to base), so run them against a dedicated
`RAGFORGE_TEST_DATABASE_URL` database and do not run two real-PG suites
concurrently against the same database. Integration tests cover migrations, repository filtering/vector
search, the ingestion→retrieval→chat pipeline (including real-PostgreSQL
full-text lexical search with AND/OR semantics and ordering, embedding-identity
isolation on both legs, hybrid RRF fusion, filters, and lexical reranking), and
evaluation persistence/API.

## Security posture and production hardening

### Authentication and authorization boundary

- The MVP has **no user accounts, authentication, roles, or tenant isolation**.
  An optional shared API key (`RAGFORGE_API_KEY`, sent as `X-API-Key` or
  `Authorization: Bearer ...`) gates `/api/v1/*`. It is client authentication
  only: every holder of the key has full access to all documents, evaluations,
  and the shared single-tenant corpus.
- `RAGFORGE_ENVIRONMENT=production` refuses to start without a valid API key
  (non-empty ASCII, no whitespace/control characters) and disables interactive
  docs/OpenAPI routes. It does **not** add user identity or authorization.
- Deploy behind an authenticating, TLS-terminating gateway/reverse proxy with
  its own per-user authorization and rate limits; bind the API to localhost or
  a private network. Do not expose this MVP directly to the public internet.
- Secrets come from environment/`.env` as `SecretStr` values and are redacted
  from logs/errors. Retrieved document text is treated as untrusted data in
  prompts; citation markers are validated against retrieved sources.

### Request and resource guards (M6)

- **Pre-parse body limits and read deadline**: `RequestGuardsMiddleware`
  enforces `max_upload_bytes + multipart_overhead_bytes` for multipart requests
  (exact `multipart/form-data` media type, ignoring parameters; malformed types
  such as `multipart/form-datax` get the smaller JSON/other cap) and
  `max_json_body_bytes` for JSON/other bodies, returning a `413
  payload_too_large` envelope before FastAPI parses or spools the body. For
  chunked bodies without `Content-Length`, the middleware buffers at most the
  configured cap before handing the body to FastAPI; a slow client has at most
  `request_body_timeout_seconds` (default 30; `0` disables the application
  deadline) to deliver the whole body, after which the request fails with `408
  request_timeout` and releases its concurrency slot. Reverse proxies should
  still enforce their own read/idle timeouts.
- **Memory accounting (defaults; size for your host)**: the middleware holds
  ONE buffered copy of a request body (up to ~21 MiB for a max-size multipart
  upload: 20 MiB upload + 1 MiB multipart overhead), transiently up to 2× while
  copying the buffer to `bytes`; it drops its reference once the body is handed
  to the app, but FastAPI/python-multipart may hold it while parsing and spools
  uploaded files to `/tmp` (up to the upload size per file). The upload handler
  then reads the spooled file into a chunk list and joins it, transiently holding
  up to ~2× the uploaded file size (up to ~40 MiB for a 20 MiB upload). Ingest
  parsing can run up to 4 parses concurrently in the parser pool. The default
  `max_concurrent_requests=64` times ~21 MiB middleware buffering alone is a
  worst case of roughly 1.3 GiB, before upload materialization and parse
  buffers; lower `max_concurrent_requests`, `max_upload_bytes`, and
  `max_concurrent_ingestions` on memory-constrained hosts. The Compose API
  service caps the container at `mem_limit: 1g` with a 256 MiB `/tmp` tmpfs for
  upload spooling; that limit is sized for modest local concurrency, not the
  64-concurrent-upload worst case.
- **Rate and concurrency limits**: in-process token buckets enforce per-client
  (`request_rate_limit_per_minute` / burst) and global
  (`request_global_rate_limit_per_minute` / burst) limits, returning `429
  rate_limited` with `Retry-After`; a global concurrency limiter returns `503
  service_unavailable` when `max_concurrent_requests` is saturated. **Only
  `GET`/`HEAD` requests to `/health` and `/ready` are exempt**; any other method
  on those paths is fully guarded (rate limit, concurrency, body cap). These
  counters are held in process memory for the single-process MVP: they reset on
  restart, are not shared across multiple workers/hosts, and key clients by the
  direct peer address (behind a proxy, apply client-aware limits at the proxy).
  `0` per-minute disables that rate limit. Token-bucket entries are evicted
  least-recently-used first when the key cap is reached; a per-client token is
  consumed even when the global bucket then rejects the request (deliberate
  simple accounting).
- **Readiness caching**: `GET /ready` caches its database probe for
  `readiness_cache_seconds` (default 1; `0` always re-checks) and coalesces
  concurrent refreshes into one check, so unauthenticated probe traffic cannot
  issue a database query per request. `/health` never touches the database.
- **Background work**: `max_concurrent_ingestions` and
  `max_concurrent_evaluations` bound job execution; tasks wait up to
  `background_queue_timeout_seconds` for a slot and otherwise fail safely with a
  clear retry message. API background tasks use async wrappers that wait for a
  job slot without occupying a Starlette threadpool worker, and the request
  concurrency slot is released as soon as the response body is sent — before
  FastAPI awaits the background task — so a running ingestion/evaluation does not
  pin request capacity. `ingestion_max_pending` (default 8) and
  `evaluation_max_pending` (default 8) cap pending rows (`queued`/`processing`,
  and `running`, respectively) with `429 rate_limited`; re-queuing a document
  that is already pending does not count it against the ingestion cap. Each
  requeue rotates the claim token, so an async ingestion task still waiting for
  a job slot checks its claim (immediately, then at most every 250 ms) and exits
  quietly once superseded instead of accumulating idle waiters (bounded by rate
  limits and `background_queue_timeout_seconds`). The count/check and queueing
  are serialized by an in-process lock only, so multiple worker processes can
  each admit up to one extra pending job. FastAPI
  `BackgroundTasks` are **not durable**; on process start the app (and
  `uv run ragforge reap`) marks documents left `queued`/`processing` and
  evaluations left `running` as `failed` with `"Interrupted by server restart;
  re-queue or retry"` so they do not stay stuck. Set
  `reap_stale_tasks_on_startup=false` to disable the startup pass. **The startup
  reaper and `ragforge reap` assume a single API process and unconditionally
  fail all queued/processing/running rows**: with multiple workers/processes or
  a live server, disable the startup pass and reap only when no server is
  processing jobs, otherwise another process's in-flight task is failed (a
  lease/age-based or queue-backed reaper is future work).
- **Ingestion claim tokens**: each `/ingest` request rotates
  `ingest_claim_token`. A background task must atomically claim its token to
  enter `processing`; only the current claim can mark `indexed`/`failed` and
  replace chunks (the status update and chunk replacement commit atomically), so
  a duplicate or superseded task cannot overwrite newer results. The
  claim-token-less direct service path is trusted server/script/test usage only
  and is never client-selectable.
- **Database timeouts and pool**: every PostgreSQL transaction runs
  `SET LOCAL statement_timeout = db_statement_timeout_ms` (default 15000 ms), so
  a runaway retrieval/evaluation query is canceled rather than holding a worker.
  The SQLAlchemy pool is explicitly sized with `db_pool_size` +
  `db_max_overflow` (defaults 10 + 10 = 20 connections) and waits at most
  `db_pool_timeout_seconds` (default 10 s) for a connection. Note that
  capacity is smaller than `max_concurrent_requests=64`; requests needing the DB
  beyond pool capacity wait up to the pool timeout (then fail) instead of
  opening unbounded connections. `/ready` uses the same pool. Tune both
  settings together for your deployment and PostgreSQL connection limits.
- **Parser timeout and bounded parser pool (advisory)**: parsing runs on a
  module-level pool of 4 worker threads with 4 admission slots; submission is
  rejected immediately when all slots are occupied, recording the safe failure
  `"Document parser is busy; retry later"`. The caller waits at most
  `parser_timeout_seconds`, recording `"Document parsing timed out"`. A timed-out
  Python thread cannot be forcibly killed, so it keeps running (and keeps its
  slot until it exits); a worker that is still busy after a timeout is only
  cleared by process restart. Hard kill isolation would require a process pool,
  which is intentionally deferred rather than claimed here. Because the slots
  are fail-fast there is no unbounded internal parse queue retaining upload
  bytes.
- **Deletion ordering**: `DELETE /documents/{id}` commits the database delete
  first, then unlinks the stored blob best-effort; an unlink failure does not
  resurrect or hide the deleted document row. A crash between commit and unlink
  can leave an orphaned blob (and a crash between blob save and DB insert can
  leave an orphaned upload); the database is authoritative and there is no
  storage garbage-collection job yet.
- **Observability**: JSON logs redact common secret shapes; Uvicorn's built-in
  access log (which includes raw query strings) is disabled — the middleware
  logs method, sanitized path, status, duration, and request ID only. The access
  line is emitted when the final response body is sent, and `duration_ms`
  measures the HTTP exchange up to that point (it excludes background-task
  execution, unlike the request concurrency slot lifetime it matches). The path
  sanitizer replaces C0/DEL controls and Unicode NEL/line/paragraph separators
  (U+0085, U+2028, U+2029) and truncates to 512 characters. The redacting
  formatter runs on the application's handlers; if you attach custom
  handlers/processors outside `configure_logging`, they are your responsibility.
- **Container and supply-chain hardening**: base images are digest-pinned, the
  API image installs the exact `uv` version with hash-pinned wheels and installs
  dependencies from `uv.lock` (`--frozen --no-dev --no-editable`), runs as a
  non-root user on a read-only root filesystem with `cap_drop: ALL`,
  `no-new-privileges`, `pids_limit`, a 256 MiB `/tmp` tmpfs, and `mem_limit: 1g`.
  The Compose `db` service (default password `ragforge`, published on
  `127.0.0.1:5433`) is for local development only; provide your own managed
  PostgreSQL+pgvector with real secrets and network isolation for any shared
  deployment. CI (`.github/workflows/ci.yml`) has SHA-pinned actions and runs
  offline lint/tests plus a real-PG job, but has not run on GitHub yet because
  no Git remote is configured.

See `.env.example` for all settings (`RAGFORGE_` prefix). Residual accepted
risks and the full verification record are in `WORKFLOW_STATE.md`.

## Planned optional integrations (M7, not started)

LangChain and LangGraph adapters under `integrations/langchain/` and
`integrations/langgraph/` are planned after native milestones are stable. They
must adapt to RAGForge-owned interfaces, keep PostgreSQL/pgvector as the vector
store, preserve metadata/citation/security contracts, and remain optional extras.
