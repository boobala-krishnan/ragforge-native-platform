# RAGForge Workflow State

_Last updated: 2026-12-28 (orchestrator)_

## 1. Project goal and agreed scope

Build **RAGForge**, a modular, testable, Docker-ready native Retrieval-Augmented
Generation platform: FastAPI + PostgreSQL/pgvector + SQLAlchemy 2.x + Alembic,
document ingestion (PDF, DOCX, TXT, Markdown, HTML, CSV), chunking, embeddings,
retrieval (vector, then optional hybrid + reranking), grounded generation with
validated citations and abstention, and evaluation (deterministic retrieval
metrics + optional RAGAS adapter).

Out of scope for MVP: frontend, microservices/Kafka/Redis, separate vector DB,
semantic chunking, LangChain/LangGraph (planned M7 only), multi-tenancy,
production-grade user auth/authorization.

## 2. Architecture and key decisions

- **Modular monolith**, src layout under `src/ragforge/`:
  `api/` (routes, schemas, middleware, errors), `core/` (config, logging,
  errors, retry, storage), `db/` (models, session, records, repositories),
  `ingestion/` (validation, parsing, normalization, chunking), `embeddings/`,
  `retrieval/`, `generation/`, `evaluation/` (datasets, metrics, reports,
  optional RAGAS adapter, service), `services/` (orchestration and background
  task entry points). `integrations/` is NOT created until M7.
- **Sync SQLAlchemy 2.x**, sessions managed by a `RepositoryProvider`;
  services depend on a `Repository` Protocol with `SqlAlchemyRepository`
  (production) and `InMemoryRepository` (unit/API tests only; never a pgvector
  substitute).
- **No document_versions / embedding_models tables**: documents carry current
  ingestion config (parser_version, chunk strategy/size/overlap, embedding
  provider/model/dimension); re-ingestion replaces chunks. Documented risk: no
  historical document versions.
- **Vector dimension**: `chunks.embedding vector(N)` with `N` read from
  `RAGFORGE_EMBEDDING_DIMENSION` at migration time (default 1536). Changing
  dimension requires a new migration + re-ingestion. Vector queries filter on
  `embedding_model`, `embedding_dimension`, and `documents.status = 'indexed'`
  in SQL so incompatible vectors/non-indexed documents are never mixed.
- **Providers**: OpenAI-compatible cloud implementations via `httpx`
  (embeddings + chat completions, configurable base URL also covers local
  gateways) and deterministic `fake` providers for offline development/tests.
  No `openai` SDK dependency. Credentials only via env/SecretStr.
- **Driver strategy**: `psycopg[binary]` remains the default for Docker images.
  On this Windows host its DLL was blocked by Application Control; `pg8000` is
  a pure-Python dependency and was verified against real PostgreSQL for local
  integration tests (`postgresql+pg8000://...`). Engine creation is lazy so
  offline imports/tests do not load a driver.
- **Chunking**: conservative recursive character/token-aware baseline using an
  approximate token counter (`approx-word-punct-v1`; long unbroken strings are
  split by a length heuristic) — no tiktoken network dependency; strategy and
  parameters recorded on each document row.
- **Retrieval score semantics (M5 implemented)**: vector `score` is cosine
  similarity `1 - cosine_distance` in [-1, 1] and `distance` is also returned
  (`score_type="cosine_similarity"`); lexical score is PostgreSQL `ts_rank_cd`
  (`websearch_to_tsquery('simple', query)`, non-indexed docs excluded, filters
  applied in SQL); hybrid `score` is Reciprocal Rank Fusion
  `sum(1 / (rrf_k + rank))` over the vector and lexical candidate lists (1-based
  ranks, duplicate chunk IDs within a leg keep their first rank; ties broken by
  best single-leg rank then chunk ID). Every result reports `retrieval_source`
  and `score_type`; hybrid reports `retrieval_source="hybrid"`,
  `score_type="rrf_score"` (always positive, not comparable to cosine
  similarity), with `distance` set only for chunks that were vector candidates.
  Hybrid embeds the query once, fetches
  `max(top_k, hybrid_candidate_k, rerank_candidate_k when reranking)` candidates
  per leg with the same filters, and applies `min_similarity` to the vector leg
  only (a lexical `ts_rank_cd` is not a similarity). **Both legs** require
  `Document.status == "indexed"` and matching stored
  `embedding_model`/`embedding_dimension` plus a non-null embedding, so stale
  incompatible chunks are never mixed into hybrid results. `hybrid_candidate_k`
  is 1–200 (default 20) and `rrf_k` is 1–1000 (default 60).
  `reciprocal_rank_fusion()` validates `rrf_k` itself (ints 1–1000, booleans/
  floats rejected with `AppValidationError`).
- **Reranking (M5 implemented)**: `Reranker` protocol
  (`src/ragforge/retrieval/rerank.py`: `name`, `rerank(query, hits, *, top_k)`)
  with `build_reranker(name)` registry. Built-ins: `none` (no-op, preserves
  retrieval order, leaves `rerank_score=None`) and `lexical` (deterministic
  unique query-token coverage `|query_tokens & chunk_tokens| / |query_tokens|`
  in [0, 1], lowercased alphanumeric tokens, ties preserve incoming order,
  ordered by `rerank_score` desc; tokens are Unicode-aware casefolded
  alphanumeric runs). It reorders the candidate pool
  (`max(top_k, rerank_candidate_k)` for vector;
  `max(top_k, hybrid_candidate_k, rerank_candidate_k)` for hybrid; each bound
  1–200, `rerank_candidate_k` default 20) and returns top `top_k`; base `score`, `distance`,
  `score_type`, `retrieval_source` stay unchanged. It is a local heuristic, NOT
  a semantic cross-encoder. `RAGFORGE_RETRIEVAL_RERANKER=none|lexical`,
  `RAGFORGE_RERANK_CANDIDATE_K=20`. Chat citation/source numbering follows final
  (possibly reranked) order. M6 migration `0002_hardening` adds GIN expression
  index `ix_chunks_content_tsv` on `to_tsvector('simple', content)`; the lexical
  query uses a raw `'simple'` literal (`literal_column("'simple'")`) so its
  predicate matches the indexed expression (verified with `EXPLAIN` and
  `enable_seqscan=off`).
- **Grounded generation**: system instructions separate from user message;
  untrusted evidence wrapped in per-request random boundaries; chat-template
  control tokens neutralized; model cites `[n]` referencing retrieved source
  numbers 1..N. Valid citations are mapped to chunk/document metadata; unknown
  markers are stripped and reported in `invalid_citations`; if sources exist
  but no valid citation remains, answers fail closed to a standard abstention.
  Zero retrieved sources -> no LLM call and abstention. `PROMPT_VERSION =
  "grounded-v1"` is recorded in evaluation configs.
- **Background work (M6 hardened)**: FastAPI `BackgroundTasks` for MVP
  ingestion/evaluation (not durable; a durable queue is deferred until measured
  need). Background wrappers catch out-of-band failures and best-effort record
  safe `failed` status (`services/tasks.py`). Every `/documents/{id}/ingest`
  rotates `ingest_claim_token`; a task must atomically claim
  `status=queued + matching token -> processing`, and only the current claim can
  mark `failed` or call atomic `Repository.complete_ingestion` (status update +
  chunk replacement in one savepoint/transaction), so duplicate/superseded tasks
  skip without replacing chunks or overwriting terminal states. Re-queuing from
  any status remains the recovery path. Startup lifespan (and `ragforge reap`)
  marks documents left `queued`/`processing` and evaluations left `running` as
  `failed` ("Interrupted by server restart; re-queue or retry"); disable with
  `reap_stale_tasks_on_startup=false`. `BoundedSemaphore` slots bound concurrent
  ingestions/evaluations (tasks wait up to `background_queue_timeout_seconds`,
  then fail safely with a retry message). API routes schedule async wrappers
  (`run_ingestion_task_async` / `run_evaluation_task_async`) that wait for a
  job slot with non-blocking async polling (never blocking a Starlette
  threadpool worker) and run only the active job via `run_in_threadpool`; sync
  wrappers remain for direct/unit use. The request concurrency slot is released
  when the final response body is sent, before FastAPI awaits the background
  task, so a running job does not pin request capacity. `ingestion_max_pending`
  (default 8) caps `queued`/`processing` documents and `evaluation_max_pending`
  caps `running` rows at submission (`429 rate_limited`); re-queuing the target
  document excludes it from the pending count so requeue at cap is allowed.
  Both count/check-and-queue blocks are serialized by an in-process lock only
  (per-process cap). Async ingestion waiters check (immediately, then at most
  every 250 ms, using a threadpool lookup) that their claim token is still
  current and exit quietly once a newer requeue supersedes them; a lookup error
  fails open so the atomic claim path still decides. Residual accepted risk:
  in-process background tasks are lost on a crash between commits and cannot be
  resumed; re-submit after monitoring status. A superseded task may continue CPU/embedding work until its
  next atomic boundary, but cannot commit results. The startup reaper and
  `ragforge reap` unconditionally fail all queued/processing documents and
  running evaluations; they assume a single-process server (set
  `reap_stale_tasks_on_startup=false` and reap only while no server is
  processing jobs for multi-worker/manual maintenance).
- **Request guards (M6 implemented, security-remediated)**: `RequestGuardsMiddleware`
  buffers POST/PUT/PATCH bodies itself up to the content-type cap before handing
  them to FastAPI (`multipart/form-data`: `max_upload_bytes + multipart_overhead_bytes`;
  everything else: `max_json_body_bytes`), rejects declared `Content-Length`
  over the cap and chunked bodies that cross it with a JSON `413
  payload_too_large` envelope, and enforces a total body-read deadline
  `request_body_timeout_seconds` (default 30; `0` disables) returning `408
  request_timeout` and releasing the slot. After buffering, it drops the
  `bytearray` before dispatch and the replay closure drops its `bytes` reference
  once handed to the app (one buffered copy per in-flight request, transiently
  2x during the copy). In-process per-direct-peer-IP and global token buckets
  return `429 rate_limited` + `Retry-After`, and a concurrency limiter returns
  `503 service_unavailable` + `Retry-After`; the concurrency slot is released
  when the final response body is sent (so background tasks do not hold it).
  **Only `GET`/`HEAD` requests to `/health` and `/ready` are exempt**;
  other methods on those paths are fully guarded. `GET /ready` uses a cached,
  coalesced `ReadinessProbe` (`readiness_cache_seconds`, default 1) so probe
  spam cannot issue one DB query per request. Memory accounting: middleware
  holds up to ~21 MiB per max-size multipart request; upload handler reads the
  spooled file into chunks and joins (transiently up to ~2x upload size), and
  Starlette/python-multipart spools uploads to `/tmp`; default
  `max_concurrent_requests=64` makes the middleware-only worst case ~1.3 GiB
  before upload/parse buffers (tune limits on constrained hosts; Compose sets
  `mem_limit: 1g` and 256 MiB `/tmp` tmpfs for modest local concurrency).
  SQLAlchemy pool is explicitly configured (`db_pool_size=10`,
  `db_max_overflow=10`, `db_pool_timeout_seconds=10`; capacity 20 is below
  `max_concurrent_requests=64`, so DB-heavy excess requests wait then fail
  rather than opening unbounded connections; `/ready` shares the pool).
  Background job slots and pending caps are likewise in-process; all reset on
  restart, are not shared across workers/hosts, and key on the direct peer IP
  (a reverse proxy must apply its own per-client limits); they are not a
  distributed limiter.
- **Evaluation (M4 implemented)**:
  - Datasets are versioned `.json` or `.jsonl` files resolved by name inside
    `RAGFORGE_EVALUATION_DATASET_DIR` with strict name regex + containment
    check (no traversal), 5 MiB bounded read + UTF-8 decoding,
    `RAGFORGE_EVALUATION_MAX_QUERIES` cap; JSON `RecursionError` is converted to
    a validation error. Samples have unique `id`, `question`, optional
    `expected_answer`, and either chunk-level (`relevant_chunk_ids`) or
    document-level labels using ONE of `relevant_document_ids` or
    `relevant_document_filenames` (mixing granularities or the two document
    label fields in one sample is rejected). Label filenames are trimmed of
    surrounding whitespace before duplicate checks/storage; filenames/filters
    reject control chars including DEL.
  - Deterministic retrieval metrics (`evaluation/metrics.py`): Recall@K,
    Precision@K (denominator K), Hit Rate@K, MRR@K, NDCG@K (binary relevance,
    IDCG over `min(K, |relevant|)`), dedupe retrieved IDs by first rank, empty
    relevant set -> `None` excluded from macro mean with `defined`/`total`.
  - Modes: `retrieval`, `generation`, `both`; `k_values` default `(1, 3, 5)`
    filtered to values `<= retrieval_max_top_k` (minimum `[1]` if max is 1),
    at most 10 distinct values in `1..retrieval_max_top_k`; fetch K = max(k).
    Strategy `vector` and `hybrid` (with `none`/`lexical` reranker) are supported;
    `both` embeds each query once and reuses the retrieval outcome for
    generation (`answer_from_retrieval`).
  - `EvaluationService.plan_run` validates then `create_run` persists a
    `running` row with config snapshot (dataset summary, type, k values,
    retrieval strategy/top_k/min_similarity/filters/reranker/
    hybrid_candidate_k/rrf_k/rerank_candidate_k, embedding
    provider/model/dimension, chunking strategy/size/overlap/tokenizer,
    generation provider/model/prompt_version/temperature/max_tokens, ragas
    requested plus provenance when requested: adapter/transport/ragas_version/
    evaluator_llm/evaluator_embeddings, timestamp). `execute_run` skips any run
    whose status is no longer `running` (terminal runs are never overwritten).
    It computes results, renders Markdown, and persists `completed`/`failed`
    with safe error message (domain message or generic text only) and
    `completed_at`.
  - Results keep deterministic and LLM-judged data separate via
    `metrics_kind` (`retrieval: "deterministic"`,
    `generation_deterministic: "deterministic"`,
    `generation_ragas: "llm_judged"` when requested). Per-query retrieval and
    generation results omit chunk text/contexts; retrieval hits and generation
    source entries include `score`, `score_type`, `rerank_score`,
    `retrieval_source` (and `distance` where applicable); generation results
    include answer/citations/invalid markers/source metadata and deterministic
    bookkeeping signals. Full JSON results + concise Markdown report stored on
    the run; the report records strategy/reranker/hybrid_candidate_k/rrf_k/
    rerank_candidate_k.
  - RAGAS is optional (`ragas` extra constrained `ragas>=0.2,<1`, lazy import)
    via `RagasAdapter` with an injectable runner for tests. `use_ragas` requires
    generation/both mode, `expected_answer` on all samples, and a configured
    available adapter (otherwise 422 before any run is persisted). Adapter
    targets RAGAS legacy `evaluate(...)`/`EvaluationDataset.from_list(...)` API
    (0.2–0.4) and maps metric names to faithfulness/answer_relevancy/
    context_precision/context_recall/answer_correctness. Per-sample rows may
    either omit `sample_id` (strict positional mapping) or all supply IDs that
    are unique and belong to the dataset sample set; mixed presence, unknown or
    duplicate IDs are rejected. Samples with zero retrieved contexts are skipped
    for RAGAS and listed in `skipped_sample_ids`/`skipped_count`; if none remain
    the section reason is `no_samples_with_retrieved_contexts`. If the judge
    fails, deterministic retrieval/generation results + report are still
    persisted and the run is marked `failed` with a safe error message
    (`generation.ragas.reason = "ragas_failed"`). `RagasAdapter.provenance()`
    records adapter/transport/ragas_version/best-effort evaluator identities in
    config, results, and report. **Live RAGAS has not been installed/executed;
    adapter verified via injected runner tests only and the `ragas>=0.2,<1`
    range is not exact-pinned.**
- **Baseline script** (`scripts/run_baseline.py`): applies migrations, reuses
  indexed sample documents only when content checksum + filename + parser
  version + chunk strategy/size/overlap + tokenizer + embedding
  provider/model/dimension all match; mismatched docs are re-ingested, and
  same-content/different-filename is a hard error. `--name` must match
  `^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$` (no path traversal). `--strategy`
  (`vector`|`hybrid`) and `--reranker` (`none`|`lexical`) select and record the
  retrieval config for comparable runs. Script exit 0 and outputs
  `evaluation/baselines/<name>.{json,md}`. Checked-in baselines:
  `fake_baseline.*` (vector/none) and `fake_baseline_hybrid.*` (hybrid/lexical)
  over the same corpus/dataset/providers; hybrid/lexical scores higher
  (K=1 1.0 vs 0.857143) because fake embeddings are token hashing and the
  lexical reranker rewards token overlap — NOT a claim of semantic quality
  improvement. This pair changes strategy and reranker together (composite
  comparison, not an isolated effect); use distinct `--name`/flags for
  one-variable-at-a-time runs.
- **Security posture**: optional shared `X-API-Key`/Bearer gate on `/api/v1/*`
  from M0 (required when `ENVIRONMENT=production`), byte-safe constant-time
  compare (`hmac.compare_digest` on UTF-8 bytes); configured `RAGFORGE_API_KEY`
  must be non-empty ASCII with no whitespace/control chars (Settings rejects
  otherwise); health endpoints public. Shared key is client authentication
  only, NOT user authorization; MVP is not safe for public exposure. Security
  hardening from M0–M4 review: citation markers bounded to 1–9 digits with
  overlong markers stripped without integer conversion; CSV `field_size_limit`
  save/set/restore serialized under a module lock (targeted rejection/restore/
  concurrency tests added); app redacting/JSON formatter attached to uvicorn
  handlers and access-log/error-log paths sanitized/truncated; chunking preview
  text capped at 2,000,000 chars; `RAGForgeError.details` documented as
  client-safe/redacted only. Deferred to M6: pre-parse request body limits
  (multipart is currently spooled by Starlette before the service-level 413)
  and moving upload validation/storage off the event loop, rate/cost controls
  for background jobs, per-document ingest claim tokens/coalescing, isolated
  parser timeouts, Docker lockfile/base-digest pinning and API image smoke
  test, orphaned `running` run reaping, query-string masking in uvicorn access
  logs, and making document deletion DB-first with best-effort storage unlink.
- **Tests**: pytest (`--strict-markers --strict-config`), Ruff. Integration
  tests require real PostgreSQL+pgvector via `RAGFORGE_TEST_DATABASE_URL`; unset
  -> skip with reason (or fail with `RAGFORGE_REQUIRE_INTEGRATION=1`);
  set-but-unreachable -> hard fail. SQLite is never used as a pgvector
  substitute.
- **Environment constraints found**: Windows host; Python 3.12.16 managed by
  `uv` (bare `python` is a Store stub; use `uv run`); Docker Desktop was
  restarted during M4 and the `ragforge-db-1` container was recreated from the
  existing `ragforge_ragforge_pgdata` volume via `docker compose up -d db`
  (pgvector/pgvector:pg17 on 127.0.0.1:5433; `ragforge` and `ragforge_test`
  databases present); no git repository initialized; OpenCode role agents are
  defined under `.opencode/agents/`; suggested originals in
  `opencode_rag_agent_definitions/` are left intact.

## 3. Current milestone and task checklist

### M0 — Repository foundation (DONE; review status see §7)
- [x] Inspect repository, environment, and available agents
- [x] Delegate architecture, security, and QA planning analyses (read-only)
- [x] Create `WORKFLOW_STATE.md`
- [x] Package skeleton, `pyproject.toml`, `.python-version`, `.gitignore`, `.env.example`
- [x] Config (pydantic-settings, SecretStr, validation), logging (JSON/console + redaction), error hierarchy
- [x] SQLAlchemy models + session + repository contract/SQL/in-memory implementations
- [x] Alembic config, env, initial migration (pgvector extension, tables, indexes)
- [x] FastAPI app factory, `/health`, `/ready`, error envelope, request IDs/security headers, optional API-key gate
- [x] Docker Compose + non-root Dockerfile + `.dockerignore`
- [x] M0 unit/API tests, Ruff lint/format
- [x] Real-PG migration upgrade/downgrade/upgrade + repository integration tests
- [x] Reviewer/security sign-off on M0–M4 (re-review accepted M4 on 2026-12-24; residual/minor items fixed or documented in §7)

### M1 — Ingestion vertical slice (DONE; tests verified)
- [x] Upload validation (extension, magic bytes, size limits, ZIP/DOCX safety, CSV limits, UTF-8, HTML markup)
- [x] Parsers for PDF, DOCX, TXT, Markdown, HTML, CSV with source metadata (page/section/heading path)
- [x] Conservative normalization and recursive token-aware chunking with preview endpoint
- [x] Embedding provider interface, deterministic fake provider, OpenAI-compatible HTTP provider, factory
- [x] Document upload/ingest/status/list/delete routes, ingestion status tracking, dedupe by checksum
- [x] Unit + API tests; end-to-end real-PG ingestion test (`tests/integration/test_rag_pipeline.py`)

### M2 — Retrieval (DONE; tests verified incl. real PG)
- [x] `RetrievalService` (query validation, top_k bounds, embedding once, vector search)
- [x] Metadata/document/filename filters passed into repository SQL query
- [x] Score semantics (`score` = 1 - cosine distance; `distance` included; `score_type`)
- [x] `POST /api/v1/retrieval/search` schema/route, validation errors, API-key protection
- [x] Unit + API tests; real-PG pipeline test asserts SQL filters/status/model isolation

### M3 — Grounded RAG (DONE; tests verified incl. real PG)
- [x] LLM provider interface, fake provider, OpenAI-compatible provider with retries/error redaction, factory
- [x] Prompt builder with per-request boundary token and control-token neutralization
- [x] Citation validation, invalid-marker stripping/reporting, fail-closed abstention
- [x] `ChatService` + `POST /api/v1/chat/query` (no LLM call when zero sources)
- [x] Unit + API tests (injection, invalid citations, provider failures, API key) + real-PG pipeline test

### M4 — Evaluation (DONE; reviewed & accepted; tests verified incl. real PG)
- [x] Versioned sample dataset (`evaluation/datasets/sample.json`) + sample docs (`evaluation/samples/`) and JSON/JSONL loader with validation
- [x] Deterministic retrieval metrics (Recall@K, Precision@K, Hit Rate@K, MRR, NDCG@K) with unit tests
- [x] Evaluation service/runner recording full config snapshot and timings
- [x] Persistence in `evaluation_runs` + JSON results + concise Markdown report (reviewed HTML/markdown escaping)
- [x] `POST /api/v1/evaluation/run` (202 + BackgroundTasks), `GET /api/v1/evaluation/results/{run_id}`
- [x] Optional RAGAS adapter behind extra/lazy import, clearly separated from deterministic metrics (injected-runner tests; live RAGAS unverified)
- [x] Unit, API, and real-PG integration tests (persistence reload, API end-to-end, safe failures)
- [x] Repeatable fake-provider baseline script + checked-in `evaluation/baselines/fake_baseline.{json,md}`
- [x] Security review remediation (requeue recovery, byte-safe key compare + key charset validation, bounded citations, CSV lock, uvicorn/access log redaction, preview cap, details docs) with regression tests
- [x] Code review remediation: reject mixed document label fields, trim filenames/filters, validate RAGAS sample IDs, record RAGAS provenance, skip zero-context RAGAS samples, persist deterministic results on RAGAS failure, clamp default k_values, guard terminal runs, baseline compatibility checks + safe `--name`, tests
- [x] Second-round review remediation: default live RAGAS frame conversion emits only canonical metric columns (ignores ID-like/metadata columns); baseline hard-fails same-filename/different-content documents; provenance/partial-skip/failed-run report assertions; conditional failure updates prevent stale task failures overwriting `indexed`; CSV field-limit tests; error-log path sanitization
- [x] Independent re-review and security re-verification: both accepted M4 (2026-12-24) with minor/M6 carryovers recorded in §7

### M5 — Advanced native retrieval (DONE; reviewed and accepted 2026-12-24)
- [x] Hybrid lexical+vector retrieval with Reciprocal Rank Fusion in
  `RetrievalService._hybrid_search` using repository `vector_search` +
  `lexical_search`, single query embedding, filters on both legs, `min_similarity`
  on vector leg, embedding model/dimension + indexed-status isolation on both
  legs, deterministic RRF fusion (`retrieval/service.py`)
- [x] `Reranker` protocol + `build_reranker` registry with `none` and
  deterministic `lexical` query-token-coverage reranker; `rerank_score` on
  `RetrievedChunk`, API responses, evaluation results/report
- [x] Config: `RAGFORGE_RETRIEVAL_RERANKER`, `RAGFORGE_RERANK_CANDIDATE_K`,
  existing `strategy`/`hybrid_candidate_k`/`rrf_k`; validation bounds; `.env.example`
- [x] API/chat/evaluation wiring: request `strategy`/`hybrid_candidate_k`/`rrf_k`/
  `reranker`; response fields `reranker`, `rerank_candidate_k`,
  `hybrid_candidate_k`, `rrf_k`, `rerank_score`, `score_type=rrf_score`;
  evaluation accepts hybrid + reranker, records full retrieval config, renders
  it in the report
- [x] Unit + API tests (RRF formula/dedupe/tie-breaks/rrf_k validation, filters,
  parameter validation, Unicode-aware reranker behavior, hybrid API/chat/
  evaluation score metadata) and real-PG integration tests (tsquery lexical leg
  with AND/OR semantics/order, RRF match, filters on both legs, tricky operator
  queries, pending/stale-model exclusion on both legs, SQL-metachar payloads,
  reranker, chat hybrid)
- [x] Comparable baseline script flags + `evaluation/baselines/fake_baseline_hybrid.{json,md}`
- [x] README + `WORKFLOW_STATE.md` updated; lint/format, offline and real-PG
  suites, baseline runs verified (see Verification log)
- [x] Independent review/security sign-off (security-reviewer ACCEPTED with fixes applied; functional reviewer initial review rejected sign-off for a nondeterministic real-PG assertion + lexical-leg model-isolation gap and minors — all remediated; functional re-review ACCEPTED M5 2026-12-24). Post-review nits N1 (reverse candidate-pool `hybrid_candidate_k > rerank_candidate_k` test) and N2 (Unicode-aware in-memory lexical tokenizer + test) also addressed; N3 (this state update) done.

### M6 - Production hardening (ACCEPTED 2026-12-26 AFTER INDEPENDENT FUNCTIONAL + SECURITY REVIEW)
- [x] Pre-parse request body limits (`RequestGuardsMiddleware`, 413 envelope for
  declared `Content-Length` and chunked bodies over
  `multipart = max_upload_bytes + multipart_overhead_bytes`, `JSON = max_json_body_bytes`)
  and bounded replay to FastAPI; upload validation/hash/storage/DB registration
  offloaded with `run_in_threadpool`.
- [x] Per-client + global token-bucket request rate limits (429 + `Retry-After`),
  global request concurrency limiter (503 + `Retry-After`), health/ready exempt;
  in-process single-worker caveats and proxy-IP behavior documented.
- [x] Background queue controls: ingestion/evaluation `BoundedSemaphore` slots,
  queue timeout, safe busy failures; `evaluation_max_pending` 429 cap.
- [x] Stale-task reaping on startup lifespan + `ragforge reap` CLI; claim-token
  ingestion with atomic claim/complete (including chunk replacement) and tests.
- [x] M6-M5-1: migration `0002_hardening` GIN expression index
  `ix_chunks_content_tsv` (ORM/migration/EXPLAIN test + downgrade test);
  transaction-local PostgreSQL statement timeout (`SET LOCAL statement_timeout`
  at SQLAlchemy `begin`, configurable; real-PG cancel test).
- [x] Parser wait timeout on bounded thread pool (`parser_timeout_seconds`);
  advisory semantics documented (threads cannot be killed; process-pool hard
  isolation deferred).
- [x] DB-first document deletion with best-effort post-commit blob unlink and
  ordering tests; unlink failure leaves 204 and DB row deleted.
- [x] Logging/Uvicorn: `configure_logging` applies redacting/JSON formatter to
  existing uvicorn handlers and disables `uvicorn.access` (raw query strings);
  CLI `serve` passes `access_log=False`; Docker CMD uses `--no-access-log`.
- [x] Docker: base digests pinned (`python:3.12-slim@sha256:df5f...`,
  `pgvector/pgvector:pg17@sha256:5b07...`), API multi-stage build installs
  `uv==0.13.6` and runs `uv sync --frozen --no-dev --no-editable` from `uv.lock`;
  migrations path copied; `api` image built and live Compose smoke-tested.
- [x] CI workflow `.github/workflows/ci.yml` (offline lint/tests + real-PG
  service job with `RAGFORGE_REQUIRE_INTEGRATION=1`, PostgreSQL image digest
  pinned, uv 0.13.6); YAML parsed locally; cannot run on GitHub (no Git
  repo/remote in this environment).
- [x] README finalization (security boundary, M6 controls, Docker/CI notes,
  residual risks), `.env.example` updated with all M6 settings.
- [x] Security review M6 completed 2026-12-26: `CHANGES REQUESTED` (MAJOR-1
  probe-path method bypass + uncached `/ready` DB probe; MAJOR-2 background
  tasks held request concurrency slots / blocked shared threadpool waiting on
  job semaphores + missing ingestion pending cap; MAJOR-3 understated memory
  accounting, 64 MiB `/tmp`, no container memory limit; MINOR-1 missing M6
  verification log; MINOR-2 unbounded parser executor queue retaining upload
  bytes; MINOR-3 no body read timeout; MINOR-4 DB pool not sized/documented;
  MINOR-5 uv install not hash-pinned / compose DB local-dev doc; NITs).
- [x] Security remediation implemented and tested: probe exemption only for
  `GET`/`HEAD`; coalesced cached `ReadinessProbe` (`readiness_cache_seconds`);
  concurrency slot released at final response body send before background
  tasks run; async task wrappers with non-blocking slot wait (`_acquire_slot_async`,
  20 ms poll) using `run_in_threadpool` only for the active job; request body
  read deadline (408 `request_timeout`); buffered-body reference release;
  `ingestion_max_pending` cap with target-document exclusion on requeue;
  bounded fail-fast parser admission slots (4 workers/slots, `"Document parser
  is busy; retry later"`, timed-out workers keep slots until exit); explicit DB
  pool size/overflow/timeout settings; LRU token-bucket refresh; Compose `/tmp`
  256 MiB tmpfs + `mem_limit: 1g`; uv 0.13.6 wheels hash-pinned in Dockerfile;
  README/WORKFLOW_STATE memory/pool/timeout/parser/probe/residual notes and
  incremented M6 verification log. Regression tests added for probe methods,
  probe caching/coalescing TTL/failure, background-task slot release, pending
  cap + requeue, slow-body 408 + slot release, parser-pool busy fail-fast, and
  `count_documents_by_status` (in-memory + real PG).
- [x] Independent security re-review of remediation (session
  `ses_d4f5a9497ffei4C410VHzC7pj5`, 2026-12-26): **ACCEPT remediation**; all
  prior findings verified fixed; no BLOCKER/MAJOR. Non-blocking observations:
  repeated same-document requeue could accumulate waiting background tasks
  beyond the row-based cap (fixed: async ingestion waiters now abort when their
  claim token is superseded); `loggable_path` did not strip Unicode line
  separators (fixed: adds U+0085/U+2028/U+2029); shared `ragforge_test` DB is
  unsafe for concurrent real-PG test runs (documented in README).
- [x] Independent functional review of M6 (session
  `ses_d4f5a949affeeq5nHAzEKsWGHC`, 2026-12-26): **CHANGES REQUESTED**; no
  blocker/regression in M6 logic, but MAJOR-1 Compose interpolated the
  host-oriented `RAGFORGE_DATABASE_URL` from `.env` into the `api` container
  (pointing at localhost inside the container and breaking startup migrations);
  MINOR-1 Compose API ignored most `.env` settings; MINOR-2 `.env.example`
  missed 17 Settings keys; NIT-1 access-log `duration_ms` included awaited
  background-task time and log emission was delayed; NIT-2 loose
  `multipart/form-data` prefix classification (also matched
  `multipart/form-datax`). (First functional reviewer attempt
  `ses_d52aee962ffeYJgzpG7Zv1BaCK` had failed with provider free-usage limit
  and returned no verdict.)
- [x] Functional-review remediation implemented and verified: Compose `api`
  now always sets `RAGFORGE_DATABASE_URL` to the internal `db` service using
  `POSTGRES_*` credentials (never interpolating host `.env` DB URL), loads an
  optional `.env` via `env_file` with `required: false`, and `environment`
  overrides it; `.env.example` now lists every `Settings` field (verified
  missing/extra = none) and documents host-vs-Compose DB URLs; access log is
  emitted on final response body send with `duration_ms` ending at response
  completion (excludes background tasks); strict media-type equality for the
  multipart cap; README updated (Compose/.env, requeue waiters, log timing,
  strict media type, shared test DB warning). Regression tests added for
  superseded async waiter exit, current-claim waiter timeout, strict media
  type, Unicode separator sanitization, and access-log emission before
  background completion. (Test evidence appended to Verification log.)
- [x] Delta security follow-up (session `ses_d4f5a9497ffei4C410VHzC7pj5`,
  2026-12-26): **ACCEPT delta**; requeue waiter claim check, log sanitizer,
  access-log timing/sanitization, Compose `.env` precedence/credential
  handling, `.env.example` completeness/placeholders, and container posture
  verified; no new BLOCKER/MAJOR/MINOR. Optional NITs addressed: documented
  URL-safe/URL-encoded `POSTGRES_*` Compose credentials in `.env.example` and
  README, added commented `POSTGRES_*` placeholders to `.env.example`.
- [x] Functional delta re-review (session `ses_d4f5a949affeeq5nHAzEKsWGHC`,
  2026-12-26): **ACCEPT M6**; all prior findings (MAJOR-1, MINOR-1, MINOR-2,
  NIT-1, NIT-2) resolved and verified with source inspection, scratch Compose
  config with/without `.env`, live container/probe inspection, `.env.example`
  70/70 key check, inline ASGI middleware edge checks, offline 270 passed/19
  skipped, real-PG full 289 passed (one-off anomalous wall-clock not
  reproduced; isolated integration rerun 19 passed in 36.6s). No open
  BLOCKER/MAJOR/MINOR/NIT findings.
- [x] **M6 ACCEPTED (2026-12-26)** after independent functional review and
  security re-review/delta follow-up; M7 remains planned only with no
  LangChain/LangGraph dependencies in core.

### M7 — Optional LangChain/LangGraph (PLANNED ONLY; not started)
- No LangChain/LangGraph dependencies in core; adapters under `integrations/` only after M0–M6.

## 4. File/module ownership for parallel work

| Area | Files | Owner (role) |
|---|---|---|
| Config/logging/errors | `src/ragforge/core/` | backend / orchestrator |
| API app, routes, schemas, middleware | `src/ragforge/api/`, `src/ragforge/main.py` | backend |
| DB models, migrations, repositories | `src/ragforge/db/`, `alembic.ini` | data-engineer |
| Parsing, validation, normalization, chunking | `src/ragforge/ingestion/` | ingestion |
| Embedding providers | `src/ragforge/embeddings/` | ingestion |
| Retrieval, rerank, context | `src/ragforge/retrieval/` | rag-engineer |
| Prompts, citations, LLM providers, chat service | `src/ragforge/generation/` | rag-engineer |
| Evaluation datasets, metrics, RAGAS adapter, reports | `src/ragforge/evaluation/`, `evaluation/`, `scripts/run_baseline.py` | eval-engineer |
| Services orchestration and background tasks | `src/ragforge/services/` | orchestrator integrates |
| Tests | `tests/unit/`, `tests/api/`, `tests/integration/`, `tests/smoke/` | qa + each implementer |
| Docs/Docker/CI | `README.md`, `docker-compose.yml`, `docker/`, `.github/` | docs/orchestrator |

## 5. Interfaces and contracts agreed between agents

- `Settings` (`RAGFORGE_*` env): see `src/ragforge/core/config.py` and `.env.example`.
  Settings must never be logged; secrets are `SecretStr`.
- **Errors**: JSON envelope `{"error": {"code", "message", "details", "request_id"}}`;
  domain errors subclass `RAGForgeError` (`AppValidationError` 422,
  `NotFoundError` 404, `ConflictError` 409, `ProviderError` 502 /
  `ProviderUnavailableError` 503, `ProviderConfigurationError` 503,
  `DatabaseUnavailableError` 503, `IngestionError` 422, `EvaluationError` 422);
  unknown exceptions return generic 500 without details.
- **Repository Protocol** (`src/ragforge/db/repository.py`):
  document CRUD, checksum lookup, paginated listing, chunk replace/delete/list,
  `vector_search(embedding, embedding_model, embedding_dimension, top_k, filters,
  min_similarity)`, `lexical_search(query, embedding_model, embedding_dimension,
  top_k, filters)` (SQL and in-memory both enforce model/dimension identity and
  `status="indexed"`), evaluation run add/update/get. The in-memory lexical leg
  is a documented OR token-overlap approximation of PostgreSQL full-text search;
  PostgreSQL integration tests pin `websearch_to_tsquery` AND/OR semantics and
  `ts_rank_cd` ordering.
- **Data records** (`src/ragforge/db/records.py`): `DocumentRecord` statuses:
  `uploaded`, `queued`, `processing`, `indexed`, `failed`; `ChunkRecord` carries
  vector + model identity; `RetrievedChunk` carries
  `score/distance/retrieval_source/rerank_score`; `EvaluationRunRecord` fields
  `id, status, dataset_name, dataset_version,
  config, results, report_markdown, error_message, created_at, completed_at`
  with statuses `running`, `completed`, `failed`.
- **API contract** (all under `/api/v1`, optional API-key dependency):
  - `POST /documents/upload` (multipart `file`) -> 201 new / 200 duplicate document
  - `POST /documents/{document_id}/ingest` -> 202 queued; allowed from any
    document status (recovery path; duplicate work accepted as ingestion is idempotent)
  - `GET /documents/{document_id}/status`
  - `GET /documents?limit=&offset=` paginated
  - `DELETE /documents/{document_id}` -> 204
  - `POST /chunking/preview` JSON text + chunk params
  - `POST /embeddings/test`
  - `POST /retrieval/search` (`query`, `top_k`, `strategy` `vector`|`hybrid`
    default settings, `min_similarity` omitted -> settings default / null ->
    disabled, `hybrid_candidate_k` 1..200 default settings, `rrf_k` 1..1000
    default settings, `reranker` `none`|`lexical` default settings, `filters`).
    Response includes `strategy`, `top_k`, `reranker`, `rerank_candidate_k`,
    `hybrid_candidate_k`/`rrf_k` (null for vector), `embedding_model`,
    `embedding_dimension`, `min_similarity`, `latency_ms`, `total`, `results[]`
    with `score`, `score_type` (`cosine_similarity`|`rrf_score`), `distance`
    (null for lexical-only hybrid hits), `rerank_score`, `retrieval_source`
    (`vector`|`hybrid`), plus chunk/document metadata.
  - `POST /chat/query` (always returns 200 envelope: `answer`, `abstained`,
    `abstention_reason`, `citations` (each includes `score`, `score_type`,
    `rerank_score`, `retrieval_source`), `invalid_citations`, `sources` (all retrieved
    sources numbered 1..N in final post-rerank order; each includes `score_type`,
    `distance`, `rerank_score`, `retrieval_source`), `retrieval` (includes
    `strategy`, `top_k`, `reranker`, `rerank_candidate_k`, `hybrid_candidate_k`,
    `rrf_k`, embedding identity, `min_similarity`, `latency_ms`,
    `sources_retrieved`), `generation`, `total_latency_ms`). Accepts the same
    retrieval request fields as `/retrieval/search`.
  - `POST /evaluation/run` request: `dataset` (name), `evaluation_type`
    (`retrieval`|`generation`|`both`, default `retrieval`), `k_values` (1..10
    ints; omitted defaults to `(1, 3, 5)` filtered to `<= retrieval_max_top_k`),
    `strategy` (`vector`|`hybrid`, default settings), `min_similarity` (omitted
    -> settings default; explicit null -> disabled), `reranker`
    (`none`|`lexical`, default settings), `filters` (same shape as retrieval;
    filenames trimmed and control chars rejected), `use_ragas` (bool).
    Returns 202 `{run_id, status:"running", dataset:{name,version,description,
    source_format,sample_count,sha256}, evaluation_type, created_at}`.
  - `GET /evaluation/results/{run_id}` returns `{run_id, status, dataset_name,
    dataset_version, evaluation_type, config, results, report_markdown,
    error_message, created_at, completed_at}`; 404 for unknown run.
  - `GET /health`, `GET /ready` (outside `/api/v1`, public)
- **Embedding provider interface**: `name`, `model`, `dimension`,
  `embed(texts) -> list[list[float]]`; batches, retries with backoff on
  429/5xx/timeouts, validates dimension; no retries on 4xx.
- **LLM provider interface** (`src/ragforge/generation/base.py`):
  `name`, `model`, `generate(messages, temperature=None, max_tokens=None) ->
  ChatResult(text, provider, model, prompt_tokens, completion_tokens, latency_ms)`;
  retries with backoff on 429/5xx/transport errors; never echoes upstream bodies
  or API keys; raises `ProviderError`/`ProviderUnavailableError`.
- **Evaluation metrics contract**: `K >= 1` required; empty relevant set yields
  `None` and is excluded from the macro mean (counts `mean`/`defined`/`total`
  reported); duplicate retrieved IDs deduped by first rank; NDCG@K uses binary
  relevance with `IDCG@K` over `min(K, |relevant|)`; denominator `K` for
  Precision@K. Dataset label modes map retrieved identifiers: chunk IDs for
  `chunk` mode, document IDs or filenames for `document` mode.
- **Evaluation results contract**: top-level `{run_id, dataset, evaluation_type,
  metrics_kind, retrieval, generation, total_latency_ms}`; `retrieval` has
  `{metrics_kind:"deterministic", label_modes, k_values, aggregate{ "<k>": {
  "<metric>": {mean,defined,total}}}, per_query[]}`; each `per_query` has
  `{id, question, label_mode, document_label_field, relevant, retrieved[{rank,
  chunk_id, document_id, filename, score, score_type, distance, rerank_score,
  retrieval_source}], metrics{"<k>":{...}}, retrieval_latency_ms}` (no chunk
  content).
  `generation` has `{deterministic{metrics_kind, samples, abstained_samples,
  abstention_rate, answered_samples, llm_calls, samples_with_invalid_citations,
  invalid_citation_markers, avg_citations_per_answer, avg_total_latency_ms},
  ragas{evaluated, metrics_kind:"llm_judged", [adapter, provenance{adapter,
  transport, ragas_version, evaluator_llm, evaluator_embeddings},
  skipped_sample_ids, skipped_count, metric_names, scores, per_sample, notes] |
  [reason, error]}, per_query[{id, question, expected_answer,
  answer, abstained, abstention_reason,
  citations[{source_number, chunk_id, document_id, filename, page, section}],
  invalid_citations, sources[{rank, chunk_id, document_id, filename, score,
  score_type, distance, rerank_score, retrieval_source}] (no content),
  generation{provider,model,called,latency_ms,prompt_tokens,completion_tokens},
  total_latency_ms}]}`.
- **Retrieval/rerank contract** (`retrieval/service.py`, `retrieval/rerank.py`):
  `RetrievalService.search(repo, query, *, top_k, filters, strategy,
  min_similarity, hybrid_candidate_k, rrf_k, reranker) -> RetrievalOutcome`
  (records strategy, top_k, results, embedding identity, min_similarity,
  latency_ms, reranker, rerank_candidate_k, hybrid_candidate_k, rrf_k).
  `reciprocal_rank_fusion(vector_hits, lexical_hits, *, rrf_k)` is deterministic:
  validates `rrf_k` in 1..1000, `score = sum(1/(rrf_k+rank))`, 1-based leg
  ranks, duplicate chunk IDs within a leg keep first rank, sort by `(-score,
  best_rank, chunk_id)`; fused hits use `retrieval_source="hybrid"`, keep vector
  metadata/distance when present. `RetrievalService` validates query length/
  non-empty/no control chars, `top_k` strict int bounds, `min_similarity`
  finite numeric [-1, 1] or None, strategy explicitly (no empty-string
  fallback), hybrid/rrf bounds, and reranker before embedding. `Reranker`
  protocol: `name: str`, `rerank(query, hits, *, top_k) -> list[RetrievedChunk]`;
  built-ins `none`, `lexical`; `build_reranker(name)` rejects unknown/non-string
  names with `AppValidationError`; rerankers reorder candidates and attach
  `rerank_score` without changing base score semantics.
- **RAGAS adapter contract** (`evaluation/ragas_adapter.py`): `RagasSample(
  sample_id, user_input, response, retrieved_contexts, reference)`;
  `RagasAdapter(evaluator_llm=None, evaluator_embeddings=None, runner=None)`;
  `is_available` requires runner or installed ragas + wrappers; `provenance()`
  returns `{adapter, transport, ragas_version, evaluator_llm,
  evaluator_embeddings}`; `evaluate` normalizes result to canonical metric
  names (`faithfulness`, `answer_relevancy`, `context_precision`,
  `context_recall`, `answer_correctness`); explicit `sample_id`s must all be
  present or all absent, unique, and in the expected sample set (positional
  mapping otherwise, count must match); raises safe `EvaluationError` on
  malformed/failed results. In `EvaluationService`, judge failures preserve
  deterministic results and mark the run `failed` with a safe error message;
  zero-context samples are skipped and reported.
- **Citation contract**: model cites `[n]` referencing retrieved source numbers
  1..N; each citation records `score`, `score_type`, `rerank_score`, and
  `retrieval_source` from its source; unknown/out-of-range citations are stripped
  and reported; if sources exist but no valid citation remains, answer fails
  closed to abstention.
  Zero retrieval -> no LLM call, abstain. Only exact `[n]` markers count
  (`[ 1 ]`, `[1, 2]`, `(1)` are not citations).
- **Prompt contract**: system instructions separate from untrusted evidence
  wrapped in per-request boundary token; document text cannot forge boundary
  (token replaced if present); role/control tokens stripped/neutralized;
  retrieved metadata sanitized to single-line headers.

## 6. Tests run and actual outcomes

See "Verification log" below. Rules: never report unrun tests as passed; record
exit codes, pass/fail/skip counts, and verbatim blockers.

## 7. Open issues, risks, and next steps

- **Independent review/security sign-off (M5): ACCEPTED 2026-12-24 (security ACCEPT; functional initial REJECT, re-review ACCEPT)**:
  - Security reviewer found no blockers (no SQLi/filter bypass/prompt-boundary regression/secret exposure/auth regression) and accepted M5 for local/single-tenant/non-public MVP with minor findings fixed: NUL/control-character queries now rejected 422 in schema + service; security regression tests added (pending-doc exclusion, metadata filter on hybrid, SQL-metachar payloads, control-char queries); reranker pool wording fixed (n2 keyword-stuffing influence on lexical reranker is not a security boundary). Security remediation also corrected the API/class docstring about model isolation.
  - Functional reviewer found **no production blocker**, but recommended rejecting sign-off because a real-PG integration test failed nondeterministically (it assumed a lexical-only rank-1 hit outranks a vector-only rank-1 hit on an RRF tie instead of following the documented chunk-ID tie-break), and reported a major semantic gap: the hybrid lexical leg bypassed embedding-model/dimension isolation, mixing stale-model chunks into hybrid results. Minors/nits: `reciprocal_rank_fusion()` did not validate `rrf_k` directly; evaluation results/chat citations lacked complete score metadata (`score_type`, `rerank_score`, generation-source `distance`); in-memory lexical search differs from PostgreSQL full-text semantics and was insufficiently documented/tested; service/evaluation direct-call validation accepted booleans/floats or silently fell back on `strategy=""`; baseline pair conflated strategy+reranker; lexical reranker tokens were ASCII-only.
  - **All findings fixed**: repository `lexical_search` contract now requires `embedding_model`/`embedding_dimension` and both SQL + in-memory legs enforce non-null embedding + matching identity (so stale-model chunks are excluded from lexical, vector, and hybrid results; API/service docs updated); the nondeterministic real-PG cross-model test now asserts exclusion from all legs on both models with no tie-order assumption; `reciprocal_rank_fusion()` validates `rrf_k` (1..1000 strict int, no bool/float) before division; evaluation retrieved/generation entries and chat citations include `score_type`, `rerank_score`, and generation-source `distance`; in-memory lexical approximation is documented and PostgreSQL integration tests pin AND/OR semantics + descending `ts_rank_cd` ordering; `resolve_top_k`/`resolve_min_similarity`/strategy resolution reject wrong types, booleans, non-finite values, and empty strings; baseline README states the checked-in hybrid/lexical pair is a composite comparison and documents one-variable runs; lexical reranker tokenizer is Unicode-aware (`casefold` + `isalnum`) with a Unicode test. Functional re-review verified all eight prior findings resolved, reproduced clean format/lint and 232→234-pass offline + 245→247-pass real-PG suites, and confirmed the previously flaky hybrid real-PG test passed 3/3 consecutive runs. Post-review non-blocking nits addressed: N1 added a unit test for `hybrid_candidate_k > rerank_candidate_k` max-pool/slice behavior, N2 made the in-memory lexical tokenizer Unicode-aware (casefold + isalnum) with a test, N3 updated this state/sign-off.
  - Carryover **M6-M5-1** (resolved in M6): hybrid made the unindexed
    query-time `to_tsvector`/`ts_rank_cd` scan and evaluation amplification
    request-reachable; M6 adds the GIN full-text index, transaction-local
    statement timeout, and in-process per-client/global rate/concurrency limits
    (plus job slots/pending cap). M5 itself was not secure for public
    deployment (shared-key-only auth, no rate limits, single tenant); M6
    documents the same authentication boundary as not public-safe.
- **Independent review/security sign-off (M0–M4): ACCEPTED 2026-12-24**:
  - Cross-functional code review found no blockers, 5 major findings (mixed
    document labels silently dropped; unvalidated/mis-tested RAGAS sample IDs;
    missing RAGAS judge provenance; baseline reuse without compatibility
    checks; zero-context RAGAS samples + judge errors discarding deterministic
    results) and minor findings. All were fixed with regression tests. Focused
    re-review confirmed all five prior majors fixed, found no new blocker/major,
    and recommended accepting M4 with second-round minors fixed or accepted:
    live RAGAS frame conversion now filters to canonical metric columns (test
    added); baseline hard-fails stale same-filename/different-content docs (test
    added); report provenance/partial-skip/failed-run assertions added; RAGAS
    dependency range and live-path unverified status remain documented accepted
    risks (live judge execution still unverified).
  - Security review found no blocker auth bypass/SQLi/path traversal/secret
    leak; reported H1 stuck recovery state, M2 non-ASCII API-key compare, L1–L5
    hardening (all fixed with tests). Security re-verification confirmed all six
    fixes behave as intended and accepted M4 **as a local/single-tenant,
    non-public development milestone only**; M4 is NOT secure for public
    exposure. Its residual findings are tracked for M6: (F1) concurrent
    in-flight re-ingest can duplicate work/transiently race statuses — the
    stale-failure-overwriting-`indexed` path is now fixed with conditional
    status updates and tests, but full claim tokens/coalescing remain M6;
    (F2) multipart body is spooled before the 413 and upload work blocks the
    event loop — M6 request body limits + threadpool; (F3) no rate/concurrency
    limits for background jobs and shared-key-only auth — M6; (F4) Docker
    floating tags/no lockfile/API image smoke test — M6; (F5) overlong
    citation markers are stripped/fail-closed but not listed in
    `invalid_citations` — documented accepted minor; (F6) CSV lock serializes
    all CSV iteration (bounded by upload cap) — accepted, tests added; (F7)
    uvicorn handlers created after configure_logging and uvicorn access-log
    query strings are not fully masked — M6 (error-log path now sanitized);
    (F8) document deletion unlinks storage before DB commit — M6 DB-first
    best-effort unlink.
- Git repository initialized locally on branch `main` (initial commit, updated
  `.gitignore`, added `.gitattributes`); `.venv/`, caches, `data/`, `storage/`,
  `media/build/`, and `.env*` (except `.env.example`) stay ignored. No Git
  remote is configured yet; pushing and running
  `.github/workflows/ci.yml` on GitHub remain to be done. The workflow
  (offline lint/format/tests and a real-PG+pgvector service job with
  `RAGFORGE_REQUIRE_INTEGRATION=1`) had its YAML parsed locally, but has **not
  run on GitHub** and the GitHub Actions config is therefore unverified
  remotely.
- Docker Compose `db` and `api` are both exercised (2026-12-25, Docker Desktop):
  `docker compose build api` built the digest-pinned multi-stage image from
  `uv.lock` (`uv sync --frozen --no-dev --no-editable`), the API applied
  migration `0002_hardening`, `/health` and `/ready` returned ok, and a live
  smoke (upload → ingest → hybrid search + lexical rerank → grounded chat →
  hybrid retrieval evaluation → delete → 404) passed. Logs are JSON from
  `ragforge.access` without raw query strings or uvicorn built-in access lines.
  See Verification log for exact commands/digests. The checked-in Compose dev
  volume retains sample docs (delete/re-upload of `distractor_cooking.txt`
  during testing changed its dev-DB UUIDs only).
- Suggested agent definitions duplicated in `opencode_rag_agent_definitions/`
  and `.opencode/agents/`; originals left untouched.
- No tenant_id / multi-tenancy in schema; single-tenant MVP. Must add DB-level
  scoping before introducing multi-tenancy.
- Document re-ingestion replaces chunks rather than preserving version history.
- Shared API key is client authentication only, not user authorization;
  unauthenticated mode is local-dev only; in-process background tasks are not
  durable (ingestion/evaluation can still be left `queued`/`processing`/
  `running` if the process dies mid-task, and the next single-process startup
  or `ragforge reap` marks them `failed` with "Interrupted by server restart").
  Ingestion can be re-queued from any status and atomic claim tokens prevent
  duplicate/superseded tasks from committing chunks or terminal status.
- **RAGAS**: adapter implemented with lazy optional import and tested via
  injected runner only. Live RAGAS is NOT installed in the project venv and was
  NOT executed; judge credentials/wrappers are unverified. Adapter targets the
  legacy RAGAS `evaluate(...)` API (documented for 0.2–0.4; deprecated in 0.4,
  removed in 1.0); dependency is constrained to `ragas>=0.2,<1` (not exact
  pinned). Zero-context samples are skipped and reported; judge failures mark
  the run `failed` after deterministic work while still persisting deterministic
  results and report. Install/verify against the exact RAGAS version and record
  evaluator requirements before claiming live LLM-judged scores.
- **Baseline scope**: `evaluation/baselines/fake_baseline.*` uses deterministic
  fake embedding/LLM providers over the checked-in sample corpus only; it is a
  pipeline smoke baseline reflecting vocabulary overlap and citation
  bookkeeping, not semantic quality. Latency/run IDs/timestamps vary per run.
  Baseline outputs include generated answers/expected answers and are stored
  in JSON; do not place secrets or sensitive documents in evaluation datasets
  or sample corpora. The script reuses indexed sample docs only when
  filename/parser/chunking/tokenizer/embedding config match, re-ingests
  mismatches, hard-fails on same-content/different-filename conflicts or
  same-filename/different-content stale documents, and validates `--name` as a
  safe stem.
- **M6 hardening status and residual risks**: pre-parse request body limits
  with `408 request_timeout` read deadline, threadpool upload work,
  per-client/global rate + concurrency limits (probe exemption only for
  `GET`/`HEAD`), cached/coalesced `/ready` probe, concurrency slot released at
  final response body send, async background wrappers with non-blocking slot
  wait, job semaphores + `ingestion_max_pending`/`evaluation_max_pending` caps
  (serialized in-process), atomic claim tokens + atomic complete-ingestion chunk
  replacement, startup/CLI stale reaping, bounded parser pool (4 slots,
  fail-fast, advisory timeout), DB-first document deletion with best-effort
  unlink, migration `0002_hardening` GIN full-text index, transaction-local
  PostgreSQL statement timeout, explicit DB pool sizing, uvicorn access-log
  disabling/JSON logging, digest-pinned Docker images built from `uv.lock`
  with hash-pinned `uv` install, Compose `/tmp` 256 MiB tmpfs + `mem_limit: 1g`,
  Compose `api` always using the internal `db` URL while optionally loading
  other `.env` overrides via `env_file`, a smoke-tested Compose `api` image, a
  complete `.env.example`, and `.github/workflows/ci.yml` are implemented and
  **M6 accepted (2026-12-26)** after independent functional review and security
  re-review/delta follow-up (see checklist + Verification log).
  Accepted residual risks: all rate/concurrency/slot/pending/reaper/parser
  controls are single-process and not distributed; startup reaper + `ragforge
  reap` fail all queued/processing/running rows and must not run alongside other
  active workers (documented); parser timeout cannot kill a Python thread and a
  timed-out parse keeps its pool slot until the thread exits (process-pool
  isolation deferred); memory worst case with defaults is ~21 MiB middleware
  buffer per in-flight request (up to 64 concurrent ≈ 1.3 GiB before upload
  materialization ~2x upload size and up to 4 parse buffers; spooled files in
  `/tmp`); Compose `mem_limit: 1g`/`/tmp` 256 MiB is sized for modest local
  concurrency, not worst-case 64 uploads; DB pool capacity (20) is below
  `max_concurrent_requests=64` so excess DB requests wait up to pool timeout
  then fail; with `BackgroundTasks` a crash can lose queued work; DB-first
  deletion (or a crash between upload save and insert) can leave orphaned
  stored blobs with no GC job yet; per-client token is consumed even when the
  global bucket then rejects the request; custom handlers attached outside
  `configure_logging` are not redacted by it; Compose `db` defaults are
  local-dev only (default password, host port); real-PG integration tests
  downgrade/recreate the dedicated test database and must not run concurrently
  against the same database; CI workflow is unrun on GitHub and there is no Git
  remote yet; shared API key is authentication only, no user
  auth/authorization/tenant isolation — not safe for public exposure.
- **Evaluation result persistence**: results/report stored in PostgreSQL
  `evaluation_runs` include questions, expected answers, generated answers,
  citations, and ranked source metadata (no chunk text/contexts). Access to
  `GET /evaluation/results/{run_id}` is gated by the same optional API key as
  other `/api/v1` routes; no per-user authorization exists (MVP risk).
- `pg8000` is used for local real-PG tests because the `psycopg[binary]` DLL is
  blocked on this host; Docker runtime uses `psycopg` as declared.
- Parser timeouts (implemented in M6) are advisory in threads; hard isolation
  would need a process pool (deferred; bounded parser pool size 4).
- Chat API returns all retrieved sources (not only cited ones) as evidence
  context; citations only reference cited subset.

## 8. Planned optional integrations

| Integration | Status | Notes |
|---|---|---|
| RAGAS (`[ragas]` extra) | Implemented optional adapter (M4); live execution unverified | Lazy import; separate `llm_judged` section with provenance; skips zero-context samples; judge failure preserves deterministic results; injectable runner tested. Not installed in `.venv`; no live judge credentials; `ragas>=0.2,<1` not exact-pinned. |
| LangChain (`integrations/langchain/`) | Planned M7 only | Optional extra `langchain`; adapters must use RAGForge interfaces, PG/pgvector store, citation validation. Not started; no core dependency. |
| LangGraph (`integrations/langgraph/`) | Planned M7 only | Optional extra `langgraph`; stateful workflow comparison. Not started; no core dependency. |

## Verification log

- **M0 lint/format**: `uv run ruff format .` + `uv run ruff check .` -> all checks passed.
- **M0 real-PG migrations (manual + integration)**: `alembic upgrade head`,
  `downgrade base`, `upgrade head` against
  `postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge` succeeded;
  confirmed `vector` extension, tables `alembic_version`, `documents`, `chunks`,
  `evaluation_runs`, `chunks.embedding` = `vector(1536)`, 8 indexes incl. HNSW.
- **M1/M2/M3 offline**: `uv run pytest -q` -> 106 passed, 5 skipped before the
  M2/M3 real-PG pipeline test was added; skip reason
  `RAGFORGE_TEST_DATABASE_URL not set; real PostgreSQL+pgvector required`.
- **M2/M3 real-PG**: `RAGFORGE_TEST_DATABASE_URL=postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge_test
  uv run pytest -q` -> 111 passed in 11.43s (before pipeline integration test).
- **M2/M3 new pipeline integration test**:
  `uv run pytest tests/integration/test_rag_pipeline.py -q` -> 3 passed in 8.15s
  (covers ingestion -> pgvector retrieval -> grounded chat, SQL filters, model
  isolation, vector dims, re-ingest chunk replacement, zero-source abstention).
- **M4 targeted**:
  - `uv run pytest tests/unit/test_evaluation_metrics.py tests/unit/test_evaluation_dataset.py -q` -> 31 passed.
  - `uv run pytest tests/unit/test_ragas_adapter.py -q` -> 21 passed (injected runner only; no live RAGAS).
  - `uv run pytest tests/unit/test_evaluation_service.py -q` -> 14 passed.
  - `uv run pytest tests/api/test_evaluation.py -q` -> 7 passed.
  - `RAGFORGE_TEST_DATABASE_URL=postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge_test uv run pytest tests/integration/test_evaluation_pipeline.py -q` -> 2 passed in 8.16s
    (service persistence/reload, safe failure persistence, full FastAPI + BackgroundTasks flow on PG, JSONB query).
- **M4 baseline**: `uv run python scripts/run_baseline.py --database-url postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge` -> completed; wrote `evaluation/baselines/fake_baseline.json` and `.md`.
  Metrics (document-filename labels, 7 queries, fake providers):
  K=1 recall/precision/hit_rate/mrr/ndcg = 0.857143; K=3 recall=1.0, precision=0.333333, hit_rate=1.0, mrr=0.928571, ndcg=0.947276; K=5 recall=1.0, precision=0.2, hit_rate=1.0, mrr=0.928571, ndcg=0.947276; generation signals: 7 samples, 0 abstained, 7 LLM calls, 0 invalid citations, avg citations 2.0; RAGAS not requested/evaluated.
- **M4 full offline**: `uv run ruff format --check .` -> 129 files already formatted; `uv run ruff check .` -> All checks passed; `uv run pytest -q` -> 179 passed, 10 skipped, 1 warning in 7.12s (skips: integration tests require `RAGFORGE_TEST_DATABASE_URL`; warning: StarletteDeprecationWarning httpx/httpx2).
- **M4 full real-PG**: `$env:RAGFORGE_TEST_DATABASE_URL='postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge_test'; uv run pytest -q` -> 189 passed, 1 warning in 25.39s (pre-review fixes).
- **Security-fix targeted**: post-security-remediation `uv run pytest tests/api/test_auth.py tests/api/test_documents.py tests/unit/test_prompts_citations.py tests/unit/test_tasks.py tests/unit/test_logging.py tests/unit/test_validation.py tests/unit/test_parsers.py -q` -> 44 passed, 1 warning; `uv run ruff check .` -> All checks passed.
- **Post-review fixes targeted**: `uv run pytest tests/unit/test_baseline_script.py tests/api/test_evaluation.py tests/unit/test_evaluation_dataset.py tests/unit/test_ragas_adapter.py tests/unit/test_evaluation_service.py -q` -> 80 passed, 1 warning; `uv run ruff format --check .` -> all files formatted; `uv run ruff check .` -> All checks passed.
- **Post-review full offline** (before integration-test assertion update): `uv run pytest -q` -> 203 passed, 10 skipped, 1 warning in 8.06s (skips: real-PG integration tests require `RAGFORGE_TEST_DATABASE_URL`; warning: StarletteDeprecationWarning httpx/httpx2).
- **Post-review full real-PG**: `$env:RAGFORGE_TEST_DATABASE_URL='postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge_test'; uv run pytest -q` -> 213 passed, 1 warning in 26.51s (after updating integration test for RAGAS provenance contract).
- **Baseline rerun (post-review)**: `uv run python scripts/run_baseline.py --database-url postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge` run twice -> EXIT:0 both times, existing sample docs reused, baseline `.json`/`.md` updated; metrics unchanged (K=1 0.857143; K=3 recall/hit=1.0, precision=0.333333, MRR=0.928571, NDCG=0.947276; K=5 precision=0.2 otherwise same).
- **Second-round review fixes targeted**: `uv run pytest -q tests/unit/test_tasks.py tests/unit/test_validation.py tests/unit/test_ragas_adapter.py tests/unit/test_baseline_script.py tests/unit/test_evaluation_service.py tests/unit/test_logging.py tests/api/test_errors.py` -> 73 passed, 1 warning; `uv run ruff format --check .` -> 131 files already formatted; `uv run ruff check .` -> All checks passed.
- **Second-round full offline**: `uv run pytest -q` -> 210 passed, 11 skipped, 1 warning in 9.42s (skips: real-PG integration tests require `RAGFORGE_TEST_DATABASE_URL`; warning: StarletteDeprecationWarning httpx/httpx2).
- **Second-round full real-PG**: Docker Desktop was not running after a host restart; started it, `docker compose up -d db` brought `ragforge-db-1` (`pgvector/pgvector:pg17`, `127.0.0.1:5433`) healthy; `$env:RAGFORGE_TEST_DATABASE_URL='postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge_test'; uv run pytest -q` -> 221 passed, 1 warning in 25.73s.
- **Baseline rerun (second round)**: `uv run python scripts/run_baseline.py --database-url postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge` -> EXIT:0; reused all 5 sample documents; metrics unchanged (K=1 0.857143; K=3 precision 0.333333, MRR 0.928571, NDCG 0.947276, recall/hit 1.0; K=5 precision 0.2 otherwise same).
- **Independent re-review / security re-verification (M4)**: reviewer session `ses_d5ef3e0b4ffeUgP1b3lBe7GVjB` and security-reviewer session `ses_d5ef3e0b1ffezhy55OFE5jF6uP` both completed 2026-12-24; no blockers/majors remaining; M4 accepted for local single-tenant non-public MVP; details in §7.
- **M5 targeted (pre-review)**: `uv run pytest -q tests/unit/test_hybrid_retrieval.py tests/unit/test_rerank.py tests/api/test_chat.py tests/api/test_evaluation.py tests/unit/test_evaluation_service.py tests/api/test_retrieval.py` -> 59 passed, 1 warning (before later test additions).
- **M5 real-PG targeted**: `RAGFORGE_TEST_DATABASE_URL=postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge_test uv run pytest -q tests/integration/test_rag_pipeline.py` -> 4 passed in 10.13s (adds hybrid RRF vs repository legs equality, filters on both SQL legs, tricky websearch_to_tsquery inputs, lexical reranker, chat hybrid).
- **M5 lint/format (pre-review)**: `uv run ruff format --check .` -> 135 files already formatted; `uv run ruff check .` -> All checks passed.
- **M5 full offline (pre-review)**: `uv run pytest -q` -> 229 passed, 12 skipped, 1 warning in 9.00s (skips: real-PG integration tests require `RAGFORGE_TEST_DATABASE_URL`; warning: StarletteDeprecationWarning httpx/httpx2).
- **M5 full real-PG (pre-review)**: `$env:RAGFORGE_TEST_DATABASE_URL='postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge_test'; uv run pytest -q` -> 241 passed, 1 warning in 30.77s.
- **M5 security-review remediation**: query strings now reject C0/DEL control characters (incl. NUL) in both `RetrievalSearchRequest` and `RetrievalService.validate_query`; API description/service docstring corrected (embedding-model/dimension isolation applies to the vector leg only; lexical leg matches indexed content by stored chunk content regardless of model/dimension); reranker candidate-pool wording corrected (`max(top_k, rerank_candidate_k)` vector; `max(top_k, hybrid_candidate_k, rerank_candidate_k)` hybrid); added API/unit control-char tests and real-PG regression coverage for pending/non-indexed document exclusion from both legs, JSONB metadata filter on hybrid, SQL-metacharacter payloads in query and filename filter (bound parameters; table intact), and cross-model hybrid lexical behavior. Targeted: `uv run pytest -q tests/unit/test_retrieval_service.py tests/api/test_retrieval.py tests/api/test_chat.py tests/unit/test_hybrid_retrieval.py` -> 34 passed, 1 warning; `RAGFORGE_TEST_DATABASE_URL=... uv run pytest -q tests/integration/test_rag_pipeline.py` -> 4 passed in 10.70s; `uv run ruff format --check .` -> 135 files already formatted; `uv run ruff check .` -> All checks passed.
- **M5 post-review nit verification (N1/N2/N3)**: `uv run ruff format .` -> 135 files unchanged; `uv run ruff check .` -> All checks passed; `uv run pytest -q` -> 234 passed, 13 skipped, 1 warning in 8.78s; `$env:RAGFORGE_TEST_DATABASE_URL='postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge_test'; uv run pytest -q` -> 247 passed, 1 warning in 31.70s.
- **M5 functional re-review (ACCEPTED 2026-12-24)**: reviewer verified all eight prior findings resolved; `uv run ruff format --check .` -> 135 files already formatted; `uv run ruff check .` -> All checks passed; `uv run pytest -q` -> 232 passed, 13 skipped, 1 warning in 10.31s; real-PG `uv run pytest -q` -> 245 passed, 1 warning in 29.40s; targeted hybrid real-PG integration test x3 -> 1 passed each (5.55s/5.75s/5.91s). Recommendation: **ACCEPT M5**; remaining items non-blocking nits (addressed above). Reviewer noted checked-in baselines remain fake-provider smoke only.
- **M5 functional-review remediation verification**: `uv run ruff format .` (4 files reformatted) then `uv run ruff check .` -> All checks passed; `uv run pytest -q` -> 232 passed, 13 skipped, 1 warning in 11.02s; `$env:RAGFORGE_TEST_DATABASE_URL='postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge_test'; uv run pytest -q` -> 245 passed, 1 warning in 31.91s. Baseline reruns after result-metadata additions: `uv run python scripts/run_baseline.py --database-url postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge` -> EXIT:0, all 5 sample docs reused, metrics unchanged (K=1 0.857143; K=3 precision 0.333333, MRR 0.928571, NDCG 0.947276, recall/hit 1.0; K=5 precision 0.2 otherwise same); `uv run python scripts/run_baseline.py --name fake_baseline_hybrid --strategy hybrid --reranker lexical --database-url postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge` -> EXIT:0, metrics unchanged (K=1 all 1.0; K=3 precision 0.333333 otherwise 1.0; K=5 precision 0.2 otherwise 1.0); verified refreshed baseline JSON retrieval hits and generation sources include `score_type`, `distance`, `rerank_score`. Fake-provider smoke runs only; NOT a semantic quality claim.
- **M5 baseline runs (pre-review)**: `uv run python scripts/run_baseline.py --database-url postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge` -> EXIT:0, all 5 sample docs reused, `fake_baseline.json/.md` refreshed with new retrieval-config fields; metrics unchanged from M4 (K=1 0.857143; K=3 precision 0.333333, MRR 0.928571, NDCG 0.947276, recall/hit 1.0; K=5 precision 0.2). `uv run python scripts/run_baseline.py --name fake_baseline_hybrid --strategy hybrid --reranker lexical --database-url postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge` -> EXIT:0, wrote `evaluation/baselines/fake_baseline_hybrid.{json,md}`; K=1 recall/precision/hit_rate/MRR/NDCG = 1.0, K=3 precision 0.333333 otherwise 1.0, K=5 precision 0.2 otherwise 1.0. Config recorded: strategy=hybrid, reranker=lexical, hybrid_candidate_k=20, rrf_k=60, rerank_candidate_k=20. Fake-provider smoke runs only; NOT a semantic quality claim.

- **M6 pre-remediation verification (2026-12-25)**: offline `uv run pytest -q` -> 255 passed, 18 skipped, 1 warning; real-PG `RAGFORGE_TEST_DATABASE_URL=... RAGFORGE_REQUIRE_INTEGRATION=1 uv run pytest -q` -> 272 passed, 1 warning in 43.90s; `uv run ruff format --check .` / `uv run ruff check .` clean; `docker compose build api` + live Compose smoke passed (SMOKE_OK: health, ready, upload, ingest, hybrid+lexical retrieval, grounded chat, evaluation submit/complete, delete/404, sanitized JSON access logs); statement timeout verified live (`SHOW statement_timeout`=200ms test setting; `pg_sleep` cancelled; next transaction still set); real-PG tests added for migration GIN index, claim/savepoint, reap, and statement timeout.
- **M6 security review (2026-12-26, session ses_d52aee93affe6p73puWML0majh)**: **CHANGES REQUESTED**. Findings: MAJOR-1 probe exemption checked path only (non-GET methods on `/health`/`/ready` bypassed guards; `/ready` queried DB every call); MAJOR-2 FastAPI BackgroundTasks ran inside the response lifecycle holding request concurrency slots and blocked shared threadpool workers waiting on job semaphores; no ingestion pending cap; MAJOR-3 understated memory accounting, Compose `/tmp` 64m and no container memory limit; MINOR-1 missing M6 verification log; MINOR-2 parser executor queue retained timed-out/queued upload bytes; MINOR-3 no request body read timeout; MINOR-4 DB pool defaults not sized/documented vs concurrency; MINOR-5 uv install not hash-pinned, Compose DB local-dev doc; NITs (token-bucket eviction order, per-client token consumed on global reject, trusted-only claim_token=None path, custom logging handler caveat). Functional reviewer attempt session `ses_d52aee962ffeYJgzpG7Zv1BaCK` failed with provider free-usage limit and returned no verdict.
- **M6 security-remediation targeted (2026-12-26)**: `uv run python -m pytest -q tests/api/test_limits.py tests/api/test_health.py tests/api/test_documents.py tests/unit/test_tasks.py tests/api/test_evaluation.py` -> 57 passed, 1 warning in 5.47s; after adding readiness-coalescing test `uv run python -m pytest -q tests/api/test_health.py tests/api/test_limits.py` -> 25 passed, 1 warning in 1.43s. (On this host `uv run pytest` fails because Application Control blocks the pytest.exe shim, os error 4551; `uv run python -m pytest` is the equivalent invocation used.)
- **M6 security-remediation lint/format (2026-12-26)**: `uv run ruff format --check .` -> 139 files already formatted; `uv run ruff check .` -> All checks passed.
- **M6 security-remediation full offline (2026-12-26)**: `uv run python -m pytest -q` -> 265 passed, 19 skipped, 1 warning in 9.96s (skips: real-PG integration tests require RAGFORGE_TEST_DATABASE_URL; warning: StarletteDeprecationWarning httpx/httpx2).
- **M6 security-remediation full real-PG (2026-12-26)**: `$env:RAGFORGE_TEST_DATABASE_URL='postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge_test'; $env:RAGFORGE_REQUIRE_INTEGRATION='1'; uv run python -m pytest -q` -> 284 passed, 1 warning in 45.82s (includes new real-PG `count_documents_by_status` / exclusion test).
- **M6 security-remediation Docker build/smoke (2026-12-26)**: `docker compose build api` succeeded with hash-pinned `uv==0.13.6` (requirements file, `--only-binary=:all: --require-hashes`; downloaded manylinux_2_17_x86_64 wheel matching listed hash), image manifest list `sha256:dae30ae45c9e7790ed7e105431f5ae0703a5e5d8079dc25e4f3bf9cc6c7a4132`. `docker compose up -d --no-build api` recreated `ragforge-api-1` healthy; `docker inspect` confirmed `mem=1073741824`, tmpfs `{"/tmp":"size=256m"}`, `readonly=true`; `docker compose config --quiet` exit 0. Live smoke against rebuilt container passed: health/ready 200, repeated `/ready` cached 200, `POST /health` guarded then 405, upload 201, ingest 202 -> indexed with chunks, hybrid+lexical retrieval 200 with `score_type=rrf_score`, grounded chat 200 with answer/sources/citations, evaluation retrieval hybrid+lexical submit 202 -> completed, delete 204 then status 404; `docker compose logs api` shows JSON `ragforge.access` lines with method/path/status/duration and no query strings. Baselines were not re-run during remediation because none of the changes affect retrieval/generation/evaluation scoring; pre-remediation fake-provider baseline metrics stand.
- **M6 security re-review (2026-12-26, session ses_d4f5a9497ffei4C410VHzC7pj5)**: **ACCEPT remediation**. All prior findings verified fixed (GET/HEAD-only probe exemption + cached/coalesced readiness, response-send slot release + async background wrappers + pending caps, memory accounting/Compose limits, bounded fail-fast parser pool, body read deadline, DB pool sizing/timeout, hash-pinned uv + local-dev-only Compose db docs, NITs). No BLOCKER/MAJOR. Non-blocking observations: repeated same-document requeue could schedule extra waiting tasks beyond the row-based cap; `loggable_path` did not strip Unicode line separators; shared `ragforge_test` DB unsafe for concurrent runs. Reviewer independently ran: `ruff check`/`ruff format --check` clean, targeted security tests 44 passed, offline 265 passed/19 skipped, real-PG full 284 passed (after one transient failure consistent with concurrent use of the shared `ragforge_test` DB during `test_migrations` downgrade; isolated 7/7 and full rerun 284/284 passed), live container inspect + `GET /health`/`/ready` 200 and `POST /health` 405.
- **M6 functional review (2026-12-26, session ses_d4f5a949affeeq5nHAzEKsWGHC)**: **CHANGES REQUESTED**. MAJOR-1: Compose `api` interpolated host-oriented `RAGFORGE_DATABASE_URL` from `.env` (e.g. `localhost:5433`), breaking container startup/migrations; reproduced with `docker compose --env-file .env.example config`. MINOR-1: Compose API ignored `.env` settings not listed in `environment:`. MINOR-2: `.env.example` omitted 17 `Settings` fields while README claimed all settings. NIT-1: access log emitted after awaited `BackgroundTasks` and `duration_ms` included background execution. NIT-2: loose `multipart/form-data` prefix matched malformed `multipart/form-datax`. Reviewer independently ran: ruff clean, offline 265 passed/19 skipped, real-PG 284 passed, targeted integration 19 passed, Compose config/container inspect.
- **M6 review-remediation targeted (2026-12-26)**: added tests for superseded async ingestion waiter exit, current-claim waiter timeout, strict multipart media-type classification, Unicode separator path sanitization, and access-log emission/duration at response completion before background task finish; `uv run python -m pytest -q tests/api/test_limits.py tests/api/test_health.py tests/unit/test_tasks.py tests/api/test_documents.py tests/api/test_evaluation.py tests/unit/test_logging.py` -> 67 passed, 1 warning in 5.90s.
- **M6 review-remediation lint/format (2026-12-26)**: `uv run ruff format --check .` -> 139 files already formatted; `uv run ruff check .` -> All checks passed.
- **M6 review-remediation full offline (2026-12-26)**: `uv run python -m pytest -q` -> 270 passed, 19 skipped, 1 warning in 8.66s (skips: real-PG integration tests require RAGFORGE_TEST_DATABASE_URL; warning: StarletteDeprecationWarning httpx/httpx2).
- **M6 review-remediation full real-PG (2026-12-26)**: `$env:RAGFORGE_TEST_DATABASE_URL='postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge_test'; $env:RAGFORGE_REQUIRE_INTEGRATION='1'; uv run python -m pytest -q` -> 289 passed, 1 warning in 48.91s.
- **M6 review-remediation config/Compose verification (2026-12-26)**: `.env.example` keys vs `Settings.model_fields` -> missing `[]`, extra `[]`; `Settings(_env_file=".env.example")` loads; `docker compose config --quiet` exit 0; `docker compose config` -> API DB URL `postgresql+psycopg://ragforge:ragforge@db:5432/ragforge`; temporary copy of `.env.example` as `.env` in a scratch dir -> API DB URL still `db:5432` (host `localhost` URL not leaked), `RAGFORGE_MAX_UPLOAD_BYTES=20971520` visible (env_file loaded), exit 0.
- **M6 review-remediation Docker rebuild/smoke (2026-12-26)**: `docker compose build api` succeeded (manifest list `sha256:62f66f979eefb6377c3a64ebae58c5a50aa73a0f9362928fe0e97b29c942e6c8`). Recreated `ragforge-api-1` with a temporary `.env` copied from `.env.example` (removed afterwards; `.env` had not existed): container healthy, `RAGFORGE_DATABASE_URL=postgresql+psycopg://ragforge:ragforge@db:5432/ragforge` (internal `db`, not host localhost), `RAGFORGE_MAX_UPLOAD_BYTES=20971520` and `RAGFORGE_LLM_BASE_URL=https://api.openai.com/v1` loaded from `.env`; recreated again without `.env`: healthy, default internal DB URL. Live smoke against rebuilt container passed (`SMOKE_OK`): health/ready 200, repeated cached ready 200, guarded `POST /health` -> 405, upload 201, ingest 202 -> indexed with chunks, hybrid+lexical retrieval 200 `score_type=rrf_score`, grounded chat 200 with answer/sources/citations, evaluation hybrid+lexical 202 -> completed, delete 204 -> status 404.
- **M6 delta security follow-up (2026-12-26, session ses_d4f5a9497ffei4C410VHzC7pj5)**: **ACCEPT delta**. Verified requeue waiter claim polling (`services/tasks.py`; no session/slot leak, fail-open still guarded by atomic claim), Unicode log sanitizer, idempotent access-log emission at response completion with no query strings, Compose optional `.env`/internal URL precedence with custom `POSTGRES_*` (scratch dir), `.env.example` 70/70 settings with empty secret placeholders, container posture unchanged. No new BLOCKER/MAJOR/MINOR. Reviewer ran `ruff check`/`ruff format --check` clean, targeted security tests 49 passed, offline 270 passed/19 skipped, read-only live/compose checks. Two optional NITs addressed: documented URL-safe/URL-encoded `POSTGRES_*` credentials in `.env.example`/README and added commented `POSTGRES_*` placeholders to `.env.example` (re-verified `Settings(_env_file=".env.example")` loads, keys missing/extra `[]`, `docker compose config --quiet` exit 0, ruff clean).
- **M6 functional delta re-review (2026-12-26, session ses_d4f5a949affeeq5nHAzEKsWGHC)**: **ACCEPT M6**. All prior findings resolved; verified scratch Compose with/without `.env`, live healthy container (`sha256:62f66f979eefb6377c3a64ebae58c5a50aa73a0f9362928fe0e97b29c942e6c8`, internal DB URL, `mem_limit=1g`, read-only, 256m `/tmp`), `.env.example` 70/70, inline ASGI log edge cases, `ruff` clean, offline 270 passed/19 skipped, real-PG 289 passed (one-off anomalous 2099.81s wall-clock; isolated integration rerun 19 passed in 36.60s). No open findings. Final doc-only NIT edits after this: offline rerun `uv run python -m pytest -q` -> 270 passed, 19 skipped, 1 warning in 12.16s; `ruff format --check`/`ruff check` clean; `docker compose config --quiet` exit 0. **M6 accepted 2026-12-26.**
- **Documentation and license (2026-12-28)**: added root `LICENSE` (MIT, "Copyright (c) 2026 RAGForge contributors" plus scope note covering original source/docs/generated assets only; third-party libraries, images, PostgreSQL/pgvector, and external providers/models remain under their own licenses; no model weights or external datasets bundled), `docs/DEEPWIKI.md` (architecture, repository map, all 70 settings, schema/migrations, ingestion, providers, retrieval/hybrid/rerank, grounded prompt/citations, evaluation/RAGAS/baselines, HTTP API + error envelope, security/M6 hardening, testing, setup/operations, limitations/roadmap), and rewrote `README.md` in the reference project style (status callout, TOC, mermaid architecture, stack table, project structure, quick start, retrieval semantics, evaluation, API summary, security, verified vs. not verified, tests, roadmap, documentation, license). Both docs verified against current code (both SQL retrieval legs isolate embedding identity; GIN index present). Fresh checks: `uv run ruff check .` -> All checks passed; `uv run ruff format --check .` -> 142 files already formatted; `uv run python -m pytest -q` -> 270 passed, 19 skipped, 1 warning in 10.08s (real-PG suite and baseline not re-run during docs pass; Docker containers were stopped). M7 remains planned only; no core LangChain/LangGraph dependencies added.
