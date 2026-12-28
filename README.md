# RAGForge

<p align="center"><strong>Native, evaluation-first Retrieval-Augmented Generation platform · FastAPI · PostgreSQL + pgvector · Docker-ready</strong></p>

[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/) [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE) [![PostgreSQL + pgvector](https://img.shields.io/badge/PostgreSQL-pgvector-336791.svg)](https://github.com/pgvector/pgvector) [![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688.svg)](https://fastapi.tiangolo.com/) [![uv](https://img.shields.io/badge/uv-0.13.6-DE5FE9.svg)](https://docs.astral.sh/uv/)

> Modular, testable RAG engineering platform — upload PDF/DOCX/TXT/Markdown/HTML/CSV documents, parse, normalize, chunk, and embed them, retrieve evidence without calling an LLM, generate grounded answers with validated citations or fail-closed abstention, and evaluate retrieval and generation reproducibly.

**Status: M0–M6 implemented and accepted; M7 (optional LangChain/LangGraph) planned only.** The native pipeline works end to end with deterministic offline providers and with any OpenAI-compatible embedding/LLM endpoint. **There is no frontend, no user accounts/roles/tenant isolation, and no durable background queue** — an optional shared API key gates `/api/v1/*`, background work uses FastAPI `BackgroundTasks`, and the MVP is not hardened for direct public exposure. CI is defined in `.github/workflows/ci.yml` but has not run on GitHub because no remote is configured. **Live RAGAS judging is unverified.** See [Verified vs. not verified](#verified-vs-not-verified) and the authoritative [`WORKFLOW_STATE.md`](WORKFLOW_STATE.md) before relying on anything here.

---

## Table of Contents

- [Overview](#overview)
- [Explainer Videos](#explainer-videos)
- [Architecture](#architecture)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Configuration](#configuration)
  - [Docker Compose](#docker-compose)
  - [Full Pipeline](#full-pipeline)
- [Retrieval: Vector, Hybrid RRF, and Reranking](#retrieval-vector-hybrid-rrf-and-reranking)
- [Evaluation](#evaluation)
- [API Summary](#api-summary)
- [Security and Production Hardening](#security-and-production-hardening)
- [Verified vs. Not Verified](#verified-vs-not-verified)
- [Tests](#tests)
- [Roadmap](#roadmap)
- [Documentation](#documentation)
- [License](#license)

---

## Overview

**RAGForge** was built to answer one precise question:

> *Can a document ingestion-to-generation platform stay native and framework-free in the core, be explicit about retrieval score semantics, fail closed when an answer is not grounded in retrieved evidence, and prove changes with reproducible evaluation runs?*

This project is not a chatbot wrapper around a black box. It is a **modular monolith** with clear layer boundaries: uploads are validated by extension, content, and limits (never trusting client filenames or MIME types), chunks carry source/page/heading metadata, PostgreSQL + pgvector is the only vector store, retrieval reports honest `score`/`score_type`/`retrieval_source` semantics for vector and hybrid search, and every generated answer must cite retrieved sources or abstain.

### Core capabilities

- **Document ingestion** — `POST /documents/upload` + `POST /documents/{id}/ingest` accept PDF, DOCX, TXT, Markdown, HTML, and CSV; validate content and filename safety; compute SHA-256 checksums for duplicate detection; parse (`pypdf`, `python-docx`, BeautifulSoup, csv), normalize conservatively, chunk with a configurable recursive chunker (`approx-word-punct-v1` approximate tokens, default 400/60), embed, and persist documents/chunks/vectors with recorded parser, chunking, and embedding identity
- **PostgreSQL + pgvector storage** — SQLAlchemy 2.x + Alembic migrations for `documents`, `chunks` (with `vector(N)` dimension chosen at migration time and HNSW cosine index when ≤ 2000), and `evaluation_runs`; SQLite is never substituted, including in tests
- **Retrieval-only search** — `POST /retrieval/search` with `vector` (pgvector cosine similarity) or `hybrid` (vector + PostgreSQL full-text `websearch_to_tsquery('simple', ...)`/`ts_rank_cd`, fused with Reciprocal Rank Fusion); top-K, `min_similarity` (vector leg), `document_ids`/`filenames`/`metadata` filters applied inside SQL, and optional `lexical` reranking behind a `Reranker` protocol
- **Grounded generation** — `POST /chat/query` builds a versioned prompt (`grounded-v1`) with retrieved evidence wrapped in random per-request boundaries and control-token neutralization, then validates `[n]` citation markers against retrieved sources; answers with missing, empty, or invalid citations fail closed to a standard abstention with explicit `abstention_reason` and `invalid_citations`
- **Provider interfaces** — embeddings and LLMs are behind `EmbeddingProvider` / `LLMProvider` protocols with deterministic offline `fake` providers (default; for tests/smoke only, not semantic models) and OpenAI-compatible HTTP providers with batching, timeouts, bounded retries, and clear dimension/key validation; incompatible embedding models/dimensions are never mixed into results
- **Evaluation** — versioned JSON/JSONL datasets, deterministic Recall@K / Precision@K / Hit Rate@K / MRR@K / NDCG@K, deterministic generation bookkeeping signals, persisted run config snapshots and Markdown/JSON reports, an optional (unverified live) RAGAS adapter separated as `llm_judged`, and checked-in repeatable fake-provider baselines
- **Operational hardening (M6)** — pre-parse body limits and read deadlines, per-client/global rate limits and concurrency caps, bounded ingestion/evaluation job slots and pending caps, claim-token ingestion with startup/reaper cleanup of stale tasks, per-transaction `statement_timeout`, bounded parser pool with advisory timeout, secret-redacting JSON logs, digest-pinned multi-stage Docker image, non-root read-only container, and a CI workflow
- **Health and errors** — public `GET /health` (liveness, never touches the DB) and `GET /ready` (cached/coalesced DB readiness check); consistent error envelope `{"error": {"code", "message", "details", "request_id"}}` with security headers

**Not implemented:** frontend/web UI or chat streaming; user accounts, roles, tenant isolation, or authorization beyond the optional shared API key; durable job queue/workers; TLS termination or proxy-aware rate limiting; storage garbage collection; semantic chunking; summarization/multi-turn conversation memory; XLSX/OCR/audio input; semantic cross-encoder reranking; verified live RAGAS runs; verified real-provider baselines. **Optional LangChain/LangGraph adapters (M7) are planned only and not started** — no LangChain or LangGraph packages are in the core install.

---

## Explainer Videos

Two rendered explainer videos are committed under [`media/`](media/) (not needed at runtime):

- [`media/how-rag-works-3b1b.mp4`](media/how-rag-works-3b1b.mp4) — how Retrieval-Augmented Generation works (built with [`media/render_rag_explainer.py`](media/render_rag_explainer.py))
- [`media/how-ragforge-works-3b1b.mp4`](media/how-ragforge-works-3b1b.mp4) — how the RAGForge pipeline works end to end (built with [`media/render_ragforge_pipeline.py`](media/render_ragforge_pipeline.py))

---

## Architecture

```mermaid
flowchart LR
  Client["API client (curl / PowerShell)"] --> Guards["Request guards<br/>body caps · read timeout · rate limit · concurrency"]
  Guards --> API["FastAPI /api/v1<br/>documents · chunking · embeddings · retrieval · chat · evaluation"]
  API -->|"upload + queue ingestion (202)"| Ingestion["Background ingestion (bounded slots · claim token)<br/>validate · SHA-256 · parse · normalize · chunk · embed"]
  Ingestion --> DB[("PostgreSQL 17 + pgvector<br/>documents · chunks · evaluation_runs")]
  API --> DB
  DB --> Retrieval["RetrievalService<br/>vector cosine or hybrid RRF · SQL filters · optional lexical rerank"]
  Retrieval -->|"POST /retrieval/search (no LLM)"| SearchResp["Chunks + score semantics + source metadata"]
  Retrieval --> Prompt["Grounded prompt (grounded-v1)<br/>random evidence boundary · citation validation"]
  Prompt --> LLM["LLMProvider<br/>fake or OpenAI-compatible"]
  LLM --> ChatResp["POST /chat/query<br/>answer · citations · sources · timings"]
  Retrieval --> Evaluation["EvaluationService<br/>datasets · deterministic metrics · optional RAGAS · report"]
  ChatResp --> Evaluation
  Evaluation --> DB
```

**Architectural principles:**

1. **PostgreSQL + pgvector is the only vector store** — SQLite is never used, including in tests; `InMemoryRepository` exists for fast unit/API tests only and mirrors SQL filters/cosine semantics (its lexical leg is a documented OR-token approximation of PostgreSQL full-text search)
2. **Deterministic offline defaults, explicit providers** — the `fake` embedding/generation providers let the whole pipeline, test suite, and baselines run without credentials or network; external providers (OpenAI-compatible `/embeddings` and `/chat/completions`) are selected only by configuration, and stored provider/model/dimension identity prevents mixing incompatible vectors
3. **Score semantics are explicit** — vector similarity (`1 - cosine_distance`), raw lexical rank (`ts_rank_cd`), RRF score, and rerank score are distinct concepts reported via `score_type`, `retrieval_source`, `distance`, and `rerank_score`; RRF scores are never presented as cosine similarity
4. **Retrieved text is untrusted data** — prompts use per-request random evidence boundaries and control-token neutralization; citation markers are validated against retrieved sources; invalid/absent/empty answers fail closed to a standard abstention
5. **Layered boundaries over speculative abstractions** — `api/` (routes/schemas only), `services/` (orchestration), `ingestion/`, `embeddings/`, `retrieval/`, `generation/`, `evaluation/`, `db/`, `core/`; dependency injection via `create_app(...)` factories and protocols; provider-specific code stays out of business logic
6. **Bounded resources and honest failure** — pre-parse caps, rate/concurrency limits, background slots/pending caps, claim-token ingestion, statement timeouts, parser timeouts, and structured safe errors; failures are recorded honestly rather than faked
7. **Native pipeline is the reference implementation** — optional framework adapters (M7) must adapt to RAGForge-owned interfaces and preserve metadata, citation, security, and evaluation contracts; the core must work without them

---

## Technology Stack

| Layer | Technology | Why |
| --- | --- | --- |
| **API** | FastAPI 0.168.4 + Uvicorn 0.58.0, Starlette 1.11.2, Pydantic 2.14.4 + pydantic-settings 2.16.4 | Typed schemas, OpenAPI docs (disabled in production), structured error envelope, middleware guards |
| **Database** | PostgreSQL 17 + `pgvector` (`pgvector/pgvector:pg17`, digest-pinned), SQLAlchemy 2.0.59, Alembic 1.20.1, `pgvector` 0.5.1 | Only supported vector store; HNSW cosine index + GIN full-text index; explicit migrations |
| **DB drivers** | `psycopg` 3.3.10 (container/CI), `pg8000` 1.31.8 (pure-Python host tooling) | Works in Docker and on Windows hosts without native build issues |
| **Ingestion** | `pypdf` 6.21.4, `python-docx` 1.2.0, BeautifulSoup 4.15.0, stdlib `csv` | PDF/DOCX/TXT/Markdown/HTML/CSV parsing with structural metadata |
| **HTTP client / uploads** | `httpx` 0.29.0, `python-multipart` 0.0.37 | OpenAI-compatible provider calls with retries; streaming multipart uploads with size caps |
| **Embeddings / LLM** | Built-in `fake` providers (offline default); OpenAI-compatible HTTP providers (any `/embeddings` and `/chat/completions` endpoint) | Working pipeline without secrets; real providers via config only |
| **Evaluation** | Native deterministic metrics + optional `ragas` extra (`ragas>=0.2,<1`, not installed by default, live run unverified) | Reproducible local metrics with LLM-judged metrics isolated behind an adapter |
| **Tooling** | `uv` 0.13.6 (`uv.lock`), Ruff 0.17.8, pytest 9.2.0, Python ≥ 3.12 | Reproducible installs, lint/format, offline + real-PG test suites |
| **Deployment** | Docker Compose + multi-stage `docker/api.Dockerfile` (digest-pinned `python:3.12-slim`, non-root uid 10001, read-only FS, cap-drop, mem/pids limits) | Local reproducible stack and CI-ready containers |

Installed versions above are the resolved versions from `uv.lock` on the build host.

---

## Project Structure

```text
ragforge-native-platform/
├── src/ragforge/
│   ├── api/                     ← FastAPI routes, Pydantic schemas, middleware, error envelope
│   │   ├── health.py            #   GET /health, GET /ready (cached/coalesced DB probe)
│   │   ├── middleware.py        #   request IDs, security headers, access logs, body/rate/concurrency guards
│   │   ├── schemas/             #   request/response models
│   │   └── v1/                  #   documents, chunking, embeddings, retrieval, chat, evaluation
│   ├── core/                    ← Settings (70 RAGFORGE_* vars), logging redaction, errors, retry, storage
│   ├── db/                      ← SQLAlchemy models, Alembic migrations, SQL + in-memory repositories
│   ├── ingestion/               ← upload validation, parsers (PDF/DOCX/TXT/MD/HTML/CSV), normalization, chunking
│   ├── embeddings/              ← EmbeddingProvider interface, fake + OpenAI-compatible HTTP providers
│   ├── retrieval/               ← query embedding, vector/hybrid RRF search, filters, rerankers
│   ├── generation/              ← grounded prompt builder, citation validation, LLM providers, chat service
│   ├── evaluation/              ← datasets, deterministic metrics, RAGAS adapter, reports, evaluation service
│   ├── services/                ← document/chunk/embedding-test/evaluation orchestration, background tasks
│   ├── cli.py                   ← ragforge migrate | serve | reap
│   └── main.py                  ← create_app factory, middleware order, lifespan stale-task reaper
├── tests/
│   ├── unit/                    ← parsers, chunking, validation, providers, retrieval, citations, evaluation…
│   ├── api/                     ← health, auth, errors, limits, documents, retrieval, chat, evaluation
│   └── integration/             ← real PostgreSQL + pgvector: migrations, repository, pipelines, hardening
├── evaluation/
│   ├── datasets/sample.json     ← 7-query versioned smoke dataset (document-filename labels)
│   ├── samples/*.txt            ← 5-document smoke corpus
│   └── baselines/               ← fake_baseline{,_hybrid}.{json,md}
├── scripts/run_baseline.py      ← repeatable fake-provider baseline runner
├── docs/DEEPWIKI.md             ← architecture, schema, APIs, configuration, security, testing
├── media/                       ← two explainer MP4s + rendering scripts (not needed at runtime)
├── opencode_rag_agent_definitions/ ← exported OpenCode agent definitions + installer README
├── .github/workflows/ci.yml     ← offline lint/test job + real-PG integration job (not yet run on GitHub)
├── .env.example                 ← all 70 settings with local-safe defaults (placeholder secrets only)
├── AGENTS.md                    ← project brief and multi-agent workflow
├── WORKFLOW_STATE.md            ← authoritative milestone status, decisions, verification log, risks
├── LICENSE                      ← MIT for original RAGForge code, docs, and generated assets
├── README.md                    ← this file
├── pyproject.toml / uv.lock     ← dependencies, extras (dev, ragas), Ruff/pytest config
├── alembic.ini                  ← Alembic configuration
├── docker/api.Dockerfile        ← multi-stage, digest-pinned, non-root API image
└── docker-compose.yml           ← pgvector db + hardened API, named volumes
```

---

## Quick Start

### Prerequisites

- **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/) (Docker/CI pin `uv` 0.13.6)
- **Docker** with Compose (Linux containers) for the local PostgreSQL 17 + pgvector service, or your own PostgreSQL + pgvector instance
- No API keys are required for the default offline fake-provider pipeline
- On Windows, the recorded build host had Application Control blocking the `pytest` shim (`os error 4551`); `uv run python -m pytest` is the equivalent invocation used below

### Installation

```powershell
# 1. Start PostgreSQL + pgvector locally (published on 127.0.0.1:5433)
docker compose up -d db

# 2. Install locked dependencies with dev tools
uv sync --extra dev

# 3. Create local configuration (never commit .env)
Copy-Item .env.example .env

# 4. Point host-side tooling at the published port (edit .env):
#    RAGFORGE_DATABASE_URL=postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge

# 5. Apply migrations and start the API
uv run ragforge migrate
uv run ragforge serve --reload
# equivalents: uv run alembic upgrade head
#              uv run uvicorn ragforge.main:app --reload
```

- Open `http://127.0.0.1:8000/docs` (disabled in production). `GET /health` is liveness; `GET /ready` checks database readiness.
- The CLI has three subcommands: `ragforge migrate`, `ragforge serve [--host] [--port] [--reload]` (serves with access log disabled), and `ragforge reap` (fails stale queued/processing documents and running evaluations).
- The default `RAGFORGE_DATABASE_URL` in `.env.example` uses port `5432`; change it to `5433` (or your published port) for host-side tooling against the Compose database. Use `psycopg` instead of `pg8000` if the binary driver works on your host.

### Configuration

All settings use the `RAGFORGE_` prefix, are read from the environment and an optional local `.env` (`pydantic-settings`, case-insensitive, unknown keys ignored), and secrets use `SecretStr`. `.env.example` lists all 70 settings; the complete table is in [`docs/DEEPWIKI.md`](docs/DEEPWIKI.md#32-settings-and-environment).

| Variable | Default | Purpose |
| --- | --- | --- |
| `RAGFORGE_ENVIRONMENT` | `development` | `development`, `test`, or `production` (production requires an API key and disables docs/OpenAPI) |
| `RAGFORGE_DATABASE_URL` | `postgresql+psycopg://ragforge:ragforge@localhost:5432/ragforge` | PostgreSQL + pgvector connection URL |
| `RAGFORGE_STORAGE_DIR` | `data/uploads` | Root directory for server-named upload blobs |
| `RAGFORGE_MAX_UPLOAD_BYTES` | `20971520` (20 MiB) | Per-file upload cap |
| `RAGFORGE_EMBEDDING_PROVIDER` / `MODEL` / `DIMENSION` | `fake` / `fake-hash-v1` / `1536` | Embeddings provider (`fake` or `openai`); `EMBEDDING_DIMENSION` must match the migrated `vector(N)` column |
| `RAGFORGE_EMBEDDING_API_KEY` / `LLM_API_KEY` | `(empty)` | Secrets; required for `api.openai.com` endpoints, optional for compatible endpoints |
| `RAGFORGE_LLM_PROVIDER` / `MODEL` | `fake` / `fake-grounded-v1` | Generation provider (`fake` or `openai`); blank model selects `fake-grounded-v1` or `gpt-4o-mini` |
| `RAGFORGE_API_KEY` | `(empty)` | Optional shared key gating `/api/v1/*` (`X-API-Key` or `Authorization: Bearer ...`); required in production |
| `RAGFORGE_CHUNK_STRATEGY` / `CHUNK_SIZE` / `CHUNK_OVERLAP` | `recursive` / `400` / `60` | Chunking parameters (overlap must be smaller than size) |
| `RAGFORGE_RETRIEVAL_STRATEGY` / `RETRIEVAL_TOP_K` / `RETRIEVAL_MAX_TOP_K` | `vector` / `5` / `50` | Default retrieval strategy and top-K bounds |
| `RAGFORGE_RETRIEVAL_RERANKER` / `RERANK_CANDIDATE_K` | `none` / `20` | Reranker (`none` or `lexical`) and candidate pool depth |
| `RAGFORGE_HYBRID_CANDIDATE_K` / `RRF_K` | `20` / `60` | Hybrid per-leg candidate depth and RRF smoothing constant |
| `RAGFORGE_RETRIEVAL_MIN_SIMILARITY` | `(empty)` | Optional cosine-similarity floor in `[-1, 1]` (vector leg only) |
| `RAGFORGE_LOG_FORMAT` | `console` | `console` or `json` (Compose defaults to `json`); secrets redacted in both |
| `RAGFORGE_REQUEST_RATE_LIMIT_PER_MINUTE` / `BURST` | `240` / `120` | Per-client token bucket (`0` per-minute disables) |
| `RAGFORGE_REQUEST_GLOBAL_RATE_LIMIT_PER_MINUTE` / `BURST` | `1200` / `300` | Global token bucket |
| `RAGFORGE_MAX_CONCURRENT_REQUESTS` | `64` | Global in-flight request cap |
| `RAGFORGE_MAX_CONCURRENT_INGESTIONS` / `MAX_CONCURRENT_EVALUATIONS` | `2` / `1` | Background job slot caps |
| `RAGFORGE_INGESTION_MAX_PENDING` / `EVALUATION_MAX_PENDING` | `8` / `8` | Pending background row caps (429 when reached) |
| `RAGFORGE_DB_STATEMENT_TIMEOUT_MS` | `15000` | Per-transaction PostgreSQL `statement_timeout` |
| `RAGFORGE_REAP_STALE_TASKS_ON_STARTUP` | `true` | Fail orphaned queued/processing/running rows on startup (single-process assumption) |
| `RAGFORGE_EVALUATION_DATASET_DIR` / `EVALUATION_MAX_QUERIES` | `evaluation/datasets` / `200` | Dataset directory and per-dataset query cap |

### Docker Compose

```powershell
docker compose up -d --build
docker compose ps
```

- The API container runs `alembic upgrade head` before starting Uvicorn and publishes only `127.0.0.1:8000`; the `db` service publishes `127.0.0.1:${RAGFORGE_DB_PORT:-5433}` for host tooling. Base images are digest-pinned; the API image installs hash-pinned `uv` 0.13.6 and locked dependencies (`uv sync --frozen --no-dev --no-editable`), runs as non-root uid/gid 10001 on a read-only filesystem with `cap_drop: ALL`, `no-new-privileges`, `pids_limit: 256`, `mem_limit: 1g`, and a 256 MiB `/tmp` tmpfs.
- A `.env` file is **optional** for `docker compose` (`env_file` with `required: false`). When present, `RAGFORGE_*` overrides load into the API container, but the explicit `environment` mapping takes precedence: the Compose API **always** connects to the internal database `postgresql+psycopg://<POSTGRES_USER>:<POSTGRES_PASSWORD>@db:5432/<POSTGRES_DB>` (default credentials `ragforge`). The host-oriented `RAGFORGE_DATABASE_URL` in `.env` (for example `localhost:5433`) is intentionally **not** passed into the container, where `localhost` would mean the API container itself.
- Override database credentials with `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` (used by both services). Those values are interpolated directly into the internal URL, so use URL-safe characters only or URL-encode reserved characters such as `@ : / # % ?`; otherwise container migrations fail. Compose `db` defaults are for local development only.
- Named volumes `ragforge_pgdata` and `ragforge_uploads` persist data across `docker compose down`. The container memory limit is sized for modest local concurrency, not the 64-upload worst case (see [`docs/DEEPWIKI.md`](docs/DEEPWIKI.md#102-request-and-resource-guards-m6)).

### Full Pipeline

With PostgreSQL running and the API started (`uv run ragforge serve --reload` in another terminal):

```powershell
# 1. Upload a sample document (201 new; 200 with duplicate=true if already present)
$upload = curl.exe -s -X POST -F "file=@evaluation/samples/ragforge_architecture.txt" `
  http://127.0.0.1:8000/api/v1/documents/upload | ConvertFrom-Json
$documentId = $upload.document.id

# 2. Queue ingestion (202) and check status
Invoke-RestMethod -Method Post "http://127.0.0.1:8000/api/v1/documents/$documentId/ingest" | Out-Null
Invoke-RestMethod "http://127.0.0.1:8000/api/v1/documents/$documentId/status"

# 3. Retrieval only (no LLM call)
Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/v1/retrieval/search `
  -ContentType application/json `
  -Body '{"query":"Which database extension does RAGForge use?","top_k":5,"strategy":"hybrid","reranker":"lexical"}'

# 4. Grounded answer with validated citations
Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/v1/chat/query `
  -ContentType application/json `
  -Body '{"query":"Which database extension does RAGForge use?","top_k":5}'

# 5. Evaluation run (validated synchronously, executed in background)
$run = Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/v1/evaluation/run `
  -ContentType application/json `
  -Body '{"dataset":"sample","evaluation_type":"retrieval","k_values":[1,3,5]}'
Invoke-RestMethod "http://127.0.0.1:8000/api/v1/evaluation/results/$($run.run_id)"

# 6. Delete the document (204; chunks/vectors cascade, stored blob unlinked best-effort)
curl.exe -s -o NUL -w "%{http_code}`n" -X DELETE "http://127.0.0.1:8000/api/v1/documents/$documentId"
```

If `RAGFORGE_API_KEY` is configured, add `-Headers @{ "X-API-Key" = $env:RAGFORGE_API_KEY }` to `Invoke-RestMethod` calls and `-H "X-API-Key: $env:RAGFORGE_API_KEY"` to `curl.exe` calls.

---

## Retrieval: Vector, Hybrid RRF, and Reranking

`POST /api/v1/retrieval/search` (and `POST /api/v1/chat/query`, which accepts the same retrieval controls) supports two explicit strategies, selected per request with `strategy` or via `RAGFORGE_RETRIEVAL_STRATEGY` (`vector` default, or `hybrid`):

- **Vector (`vector`)**: `score` is cosine similarity `1 - cosine_distance` in `[-1, 1]`, with raw `distance` and `score_type="cosine_similarity"`; `retrieval_source="vector"`. `min_similarity` filters candidates. Only indexed documents and chunks matching the configured embedding model/dimension are eligible.
- **Hybrid (`hybrid`)**: embeds the query once, then runs both repository search legs with the same `filters` and candidate pool size `max(top_k, hybrid_candidate_k, rerank_candidate_k when reranking)`:
  - vector leg: pgvector cosine search, honoring `min_similarity`;
  - lexical leg: PostgreSQL full-text search using `websearch_to_tsquery('simple', query)` and `ts_rank_cd` (matching GIN index `ix_chunks_content_tsv`). `min_similarity` does not apply to this leg because a `ts_rank_cd` value is not a similarity.

  Both legs exclude non-indexed documents and restrict matches to chunks whose stored embedding model/dimension equal the configured provider, so stale incompatible chunks are never mixed into hybrid results. Filters are applied in SQL for both legs.

  Hits are fused with Reciprocal Rank Fusion: `score = sum(1 / (rrf_k + rank))` over each leg where the chunk appears, with 1-based ranks over each leg's candidate list (duplicate chunk IDs within a leg keep their first rank). Ordering is RRF score descending, then best single-leg rank, then chunk ID for determinism. Results report `retrieval_source="hybrid"`, `score_type="rrf_score"`, and `score` is the RRF score (always positive, **not comparable to cosine similarity**). `distance` is the cosine distance only when the chunk was a vector candidate, otherwise `null`. Tuning parameters: `hybrid_candidate_k` (1–200, default 20) and `rrf_k` (1–1000, default 60).
- **Reranking**: `reranker` (`none` default, or `lexical`; also `RAGFORGE_RETRIEVAL_RERANKER`) reorders the candidate pool and returns the top `top_k`. The effective pool size is `max(top_k, hybrid_candidate_k, rerank_candidate_k)` for hybrid and `max(top_k, rerank_candidate_k)` for vector, with `rerank_candidate_k` bounded 1–200 (default 20). The built-in `lexical` reranker is a deterministic, dependency-free heuristic: its `rerank_score` is unique query-token coverage `|query_tokens ∩ chunk_tokens| / |query_tokens|` in `[0, 1]` (Unicode-aware casefolded alphanumeric runs), ties preserve the incoming retrieval order, and results are ordered by `rerank_score` descending. It is **not** a semantic cross-encoder. Base `score`/`score_type`/`retrieval_source` semantics are unchanged; responses include `reranker`, `rerank_candidate_k`, `hybrid_candidate_k`, and `rrf_k` echoing effective settings.

Rerankers implement the `Reranker` protocol in `src/ragforge/retrieval/rerank.py` (`name`, `rerank(query, hits, *, top_k)`) and are selected through `build_reranker(name)`, so a provider-backed cross-encoder can be added later without changing retrieval or API contracts. Chat citation numbering follows the final (possibly reranked) source order. See [`docs/DEEPWIKI.md`](docs/DEEPWIKI.md#7-retrieval-and-grounded-generation) for the full request constraints and fusion details.

---

## Evaluation

`POST /api/v1/evaluation/run` validates the dataset and configuration synchronously (validation failures persist no run), stores a `running` row in `evaluation_runs` with a full configuration snapshot, then executes via FastAPI `BackgroundTasks`. `GET /api/v1/evaluation/results/{run_id}` returns status (`running`, `completed`, `failed`), config, machine-readable results, and a concise Markdown report.

### Datasets

Datasets live in `RAGFORGE_EVALUATION_DATASET_DIR` (default `evaluation/datasets`) and are addressed by name (`^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$`; no path traversal):

- `<name>.json` (preferred): `{"name", "version", "description"?, "metadata"?, "samples": [...]}`
- `<name>.jsonl`: one sample object per non-empty line; name is the file stem and version is `sha256:<first 16 hex chars of file>`

Each sample requires a unique `id`, a `question`, and at least one relevance label: `relevant_chunk_ids` (UUID list) **or** `relevant_document_ids` **or** `relevant_document_filenames` (document-level). Mixing chunk- and document-level labels, or `relevant_document_ids` with `relevant_document_filenames`, in one sample is rejected. Label filenames are trimmed of surrounding whitespace. `expected_answer` is required for every sample when evaluating `generation`/`both` mode or when RAGAS is requested. Files are UTF-8, limited to 5 MiB, and capped by `RAGFORGE_EVALUATION_MAX_QUERIES`.

### Metrics and modes

- `evaluation_type`: `retrieval`, `generation`, or `both`; `k_values` defaults to `[1, 3, 5]` filtered to values `<= RAGFORGE_RETRIEVAL_MAX_TOP_K` (at most 10 distinct values, each `<= RAGFORGE_RETRIEVAL_MAX_TOP_K`).
- `strategy` (`vector`|`hybrid`, default settings) and `reranker` (`none`|`lexical`, default settings) select the retrieval configuration for the run. The config snapshot records `strategy`, `top_k` (= max `k`), `reranker`, `hybrid_candidate_k`, `rrf_k`, `rerank_candidate_k`, `min_similarity`, `filters`, and embedding identity; per-query retrieved entries and generation source entries include `score_type`, `distance`, and `rerank_score` (null without reranking); chat citations also include `score_type` and `rerank_score` so score semantics are explicit without cross-referencing retrieval metadata. Runs with different retrieval configs are only comparable when dataset, corpus, providers, and all other settings match.
- Deterministic retrieval metrics per K: **Recall@K**, **Precision@K** (denominator `K`), **Hit Rate@K**, **MRR@K**, **NDCG@K** (binary relevance, `IDCG@K` over `min(K, |relevant|)`). Retrieved identifiers are deduplicated by first rank; an empty relevant set yields `null` and is excluded from the macro mean while `defined`/`total` counts are reported.
- Generation **deterministic signals** (bookkeeping, not quality judgements): sample/answered/abstained counts, abstention rate, LLM call count, samples with invalid citation markers, invalid marker count, average citations per answered sample, average latency. Per-query results omit chunk text/contexts; citations and retrieved source metadata are validated/recorded.
- **RAGAS metrics** (faithfulness, answer relevancy, context precision/recall, answer correctness) are optional, reported as `metrics_kind: "llm_judged"` in a separate `generation.ragas` section, and never merged with deterministic numbers.

### Optional RAGAS adapter (unverified live)

RAGAS is an optional extra (`uv sync --extra ragas`; constrained to `ragas>=0.2,<1`, not exact-pinned). Core imports and deterministic evaluations never import RAGAS. To request `use_ragas: true`, the application must be constructed with a configured `RagasAdapter` exposing evaluator LLM/embeddings wrappers; otherwise the run is rejected up front with 422. The adapter lazily calls the RAGAS `evaluate(...)` interface with `EvaluationDataset.from_list(...)` and the five metric classes, which targets the 0.2–0.4 legacy API and may need adjustment for other RAGAS releases. **Live RAGAS execution has not been verified in this environment** (no optional extra install or judge credentials); unit/API tests exercise the adapter through an injected runner and validate normalization/error containment. Samples with zero retrieved contexts are skipped and listed in `generation.ragas.skipped_sample_ids`. If the judge fails, the run is marked `failed` with a safe error message while deterministic retrieval and generation results are still persisted. The run config and report record best-effort adapter/transport/package/evaluator provenance.

### Repeatable baseline

The checked-in baseline is a **deterministic fake-provider smoke baseline**, not a semantic quality benchmark:

```powershell
uv run python scripts/run_baseline.py `
  --database-url postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge
```

The script applies migrations, idempotently ingests `evaluation/samples/*.txt` (reusing indexed documents only when filename, parser/chunking settings, and embedding provider/model/dimension match; mismatched documents are re-ingested and a same-content/different-filename conflict is a hard error), runs a `both` evaluation over `evaluation/datasets/sample.json` filtered to the sample corpus with `k_values=[1,3,5]`, and overwrites `evaluation/baselines/<name>.json` and `.md` (`--name` defaults to `fake_baseline`). `--strategy` (`vector`|`hybrid`) and `--reranker` (`none`|`lexical`) are recorded in the run config for comparable retrieval experiments. Metrics are deterministic for the recorded config; run IDs, timestamps, and latencies vary per run.

Two comparable fake-provider baselines are checked in over the same corpus, dataset, providers, and `k_values` ([`fake_baseline.md`](evaluation/baselines/fake_baseline.md), [`fake_baseline_hybrid.md`](evaluation/baselines/fake_baseline_hybrid.md)):

| Baseline | Config | K=1 | K=3 | K=5 |
| --- | --- | --- | --- | --- |
| `fake_baseline.{json,md}` | `strategy=vector`, `reranker=none` | recall/precision/hit_rate/MRR/NDCG = `0.857143` | recall/hit_rate `1.0`, precision `0.333333`, MRR `0.928571`, NDCG `0.947276` | precision `0.2`; others as K=3 |
| `fake_baseline_hybrid.{json,md}` | `strategy=hybrid`, `reranker=lexical`, `hybrid_candidate_k=20`, `rrf_k=60`, `rerank_candidate_k=20` | all `1.0` | precision `0.333333`, others `1.0` | precision `0.2`, others `1.0` |

The second baseline changes two variables at once (`strategy` and `reranker`), so it is an end-to-end composite comparison, not an isolated measurement of either change; use `--strategy`/`--reranker` with distinct `--name` values to run one-variable-at-a-time experiments. These numbers are **not** evidence that hybrid retrieval or lexical reranking improves real-world or semantic RAG quality: the deterministic fake embedding provider hashes vocabulary tokens and the lexical reranker scores query-token coverage, so lexical overlap is favored by construction on this small corpus. Re-evaluate with a real embedding provider and a representative labeled dataset before drawing quality conclusions.

---

## API Summary

Base URL default `http://127.0.0.1:8000`. Interactive docs at `/docs` (disabled when `environment=production` unless `debug=true`).

| Method & path | Purpose |
| --- | --- |
| `GET /health` | Liveness; never touches the database. |
| `GET /ready` | Readiness; cached/coalesced DB probe, `200` ready or `503` not ready. |
| `POST /api/v1/documents/upload` | Multipart upload (`file`); 201 new or 200 duplicate by content checksum; returns `{document, duplicate}`. |
| `POST /api/v1/documents/{document_id}/ingest` | Queue ingestion (202) from any status; rotates claim token; idempotent re-ingest replaces chunks. |
| `GET /api/v1/documents/{document_id}/status` | Processing status, error message, chunk count, embedding identity, parser version, timestamps. |
| `GET /api/v1/documents` | Paginated listing (`limit` default 20, max 100; `offset` ≥ 0) with `items`, `total`, `limit`, `offset`. |
| `DELETE /api/v1/documents/{document_id}` | Delete document, chunks, vectors, and stored blob (204; DB first, blob unlink best-effort). |
| `POST /api/v1/chunking/preview` | Preview recursive chunks/parameters for text without persistence. |
| `POST /api/v1/embeddings/test` | Verify configured embedding provider and vector dimension; returns provider, model, dimension, sample tokens, latency. |
| `POST /api/v1/retrieval/search` | Retrieval-only vector/hybrid search with filters, reranking, and explicit score semantics. |
| `POST /api/v1/chat/query` | Grounded answer with validated citations or fail-closed abstention, sources, timings/tokens. |
| `POST /api/v1/evaluation/run` | Validate dataset/config, persist a run, execute in background (202). |
| `GET /api/v1/evaluation/results/{run_id}` | Run status, config snapshot, JSON results, Markdown report, error message. |

- All `/api/v1` routes are gated by the optional shared API key (`X-API-Key` or `Authorization: Bearer ...`) when `RAGFORGE_API_KEY` is set; missing/invalid key returns `401 authentication_required`. `/health` and `/ready` are public.
- Error responses use `{"error": {"code", "message", "details", "request_id"}}` with stable codes (for example `400 bad_request`, `404 not_found`, `408 request_timeout`, `413 payload_too_large`, `415 unsupported_media_type`, `422 validation_error`/`ingestion_failed`/`evaluation_failed`, `429 rate_limited`, `502 provider_error`, `503 provider_unavailable`/`provider_not_configured`/`database_unavailable`/`service_unavailable`, `500 internal_error`); the full table is in [`docs/DEEPWIKI.md`](docs/DEEPWIKI.md#93-error-envelope).
- `POST /chat/query` response includes `answer`, `abstained`, `abstention_reason`, `citations`, `invalid_citations`, `sources` (chunk content + metadata), `retrieval`, `generation`, and `total_latency_ms`. The standard abstention message is `"I don't have enough information in the provided sources to answer that question."`

---

## Security and Production Hardening

- **Authentication boundary** — The MVP has **no user accounts, authentication, roles, or tenant isolation**. The optional shared API key gates `/api/v1/*` only; every holder has full access to all documents, evaluations, and the shared single-tenant corpus. `RAGFORGE_ENVIRONMENT=production` refuses to start without a valid API key (non-empty ASCII, no whitespace/control characters) and disables `/docs`, `/redoc`, and `/openapi.json`, but adds no user identity or authorization. Deploy behind an authenticating, TLS-terminating gateway/reverse proxy with per-user authorization and client-aware rate limits; bind to localhost or a private network; **do not expose this MVP directly to the public internet**. Compose `db` defaults (`ragforge` password, published on `127.0.0.1:5433`) are for local development only.
- **Untrusted content and prompt injection** — User questions and retrieved document text are untrusted data. The grounded prompt wraps evidence in random per-request boundary markers (`<<<RAGFORGE_EVIDENCE:{token}>>>`), redacts the token from untrusted text, neutralizes common chat-template/instruction tokens (`<|...|>`, `</system>`, `[INST]`, `<<SYS>>`, role/instruction tags), strips control characters, and truncates headers. Citation markers are validated against retrieved sources; invalid/absent/empty answers fail closed. Uploads are validated by extension/content (not client filename/MIME), with filename sanitization, path-traversal prevention, DOCX zip safety (entry count, path traversal, macro rejection, uncompressed size), and per-format limits.
- **Request and resource guards** — `RequestGuardsMiddleware` enforces pre-parse body caps (`max_upload_bytes + multipart_overhead_bytes` for multipart, `max_json_body_bytes` otherwise) returning `413 payload_too_large`, and a body read deadline (`request_body_timeout_seconds`, default 30) returning `408 request_timeout`. In-process token buckets enforce per-client (240/min, burst 120) and global (1200/min, burst 300) limits (`429 rate_limited` + `Retry-After`); a global concurrency limiter (64) returns `503 service_unavailable`. Only `GET`/`HEAD` requests to `/health` and `/ready` are exempt. Counters are per-process, key clients by direct peer address, and are not shared across workers. `/ready` caches its DB probe (default 1 s) and coalesces concurrent refreshes.
- **Background work and durability** — `max_concurrent_ingestions` (2) and `max_concurrent_evaluations` (1) bound execution; tasks wait up to `background_queue_timeout_seconds` (30) for a slot and otherwise fail safely with a retry message. Pending caps (`ingestion_max_pending` 8 `queued`/`processing`; `evaluation_max_pending` 8 `running`) return `429 rate_limited`. Each `/ingest` rotates `ingest_claim_token`; a background task must atomically claim its token and only the current claim can mark terminal states or replace chunks. FastAPI `BackgroundTasks` are **not durable**; startup (`reap_stale_tasks_on_startup`) and `uv run ragforge reap` mark orphaned documents/evaluations as `failed` with `"Interrupted by server restart; re-queue or retry"`. **Both assume a single API process and unconditionally fail matching rows** — with multiple workers or a live server, disable the startup pass and reap only when no server is processing jobs.
- **Database and parser limits** — every transaction runs `SET LOCAL statement_timeout = db_statement_timeout_ms` (default 15000 ms); the pool is `db_pool_size + db_max_overflow` (default 10 + 10 = 20 connections, wait 10 s). Parsing runs on a module-level pool of 4 worker threads with 4 fail-fast admission slots: submission fails with `"Document parser is busy; retry later"` when saturated and the caller waits at most `parser_timeout_seconds` before recording `"Document parsing timed out"`. A timed-out Python thread cannot be forcibly killed and keeps its slot until it exits; hard kill isolation would need a process pool (deferred).
- **Logging and headers** — Console or JSON logs redact common secret shapes (`sk-...`, Bearer tokens, `api_key=...`, `password=...`, database URLs with credentials). Uvicorn's access log (raw query strings) is disabled; middleware logs method, sanitized path (controls and Unicode line separators replaced, truncated to 512 chars), status, duration, request ID. Responses include `X-Request-ID`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`.
- **Supply chain and containers** — Base images are digest-pinned; `uv` is installed hash-pinned; dependencies install from `uv.lock` with `--frozen --no-dev --no-editable`; the API container runs as non-root uid/gid 10001 on a read-only root filesystem with `cap_drop: ALL`, `no-new-privileges`, `pids_limit: 256`, a 256 MiB `/tmp` tmpfs, and `mem_limit: 1g`. CI (`.github/workflows/ci.yml`) pins actions by SHA and runs offline lint/tests plus a real-PG integration job, but has not run on GitHub yet because no remote is configured.

See [`docs/DEEPWIKI.md`](docs/DEEPWIKI.md#10-security-privacy-and-operational-hardening) for memory accounting, storage deletion ordering, and residual accepted risks.

---

## Verified vs. Not Verified

Recorded on the build host (Windows) at M6 acceptance (2026-12-26) and during the documentation pass (2026-12-28; see [`WORKFLOW_STATE.md`](WORKFLOW_STATE.md) for full logs):

| Checked on the build host | Not verified / not included |
| --- | --- |
| `uv run ruff check .` and `uv run ruff format --check .`: clean (142 files formatted on 2026-12-28) | Live RAGAS / judge metrics (extra not installed, no judge credentials; adapter tested via injected runner only) |
| Offline `uv run python -m pytest -q`: **270 passed, 19 skipped** (1 warning, fresh run 2026-12-28) — skips are real-PG integration tests without `RAGFORGE_TEST_DATABASE_URL` | GitHub Actions workflow run (no remote configured; all commits local) |
| Real-PG suite with `RAGFORGE_TEST_DATABASE_URL=postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge_test` and `RAGFORGE_REQUIRE_INTEGRATION=1`: **289 passed** (recorded 2026-12-26) | Real OpenAI-compatible embedding/LLM provider smoke runs (HTTP behavior covered with mocked transports only) |
| Docker Compose build + live smoke: API healthy; `/health` and `/ready` 200; guarded `POST /health` 405; upload 201; ingest 202 → indexed; hybrid + lexical retrieval 200 (`score_type=rrf_score`); grounded chat 200 with citations; evaluation 202 → completed; delete 204 → status 404; JSON access logs sanitized | Public/multi-user/TLS/authenticated deployment; multi-worker behavior; proxy-aware rate limiting |
| `.env.example` keys match 70/70 `Settings` fields; `Settings(_env_file=".env.example")` loads; Compose config valid with and without `.env`; API DB URL stays internal `db:5432`; container read-only / mem 1g / tmpfs 256m verified | Scanned PDFs/OCR, DOCX with macros, XLSX, audio, or image inputs (rejected or unsupported as documented) |

**Notes:**

- On this Windows host, `uv run pytest` is blocked by Application Control (`os error 4551`); `uv run python -m pytest` is the equivalent invocation used for the recorded counts. On Linux CI the workflow uses `uv run pytest -q`.
- The checked-in baselines were reproduced with `scripts/run_baseline.py` (exit 0 for both configs; deterministic metrics unchanged across reruns). They are fake-provider smoke baselines only, not quality evidence.
- Both explainer videos under `media/` were rendered and committed; they are documentation assets, not runtime dependencies.

---

## Tests

```powershell
# Lint and format check (Ruff)
uv run ruff check .
uv run ruff format --check .

# Offline test suite (fake providers + InMemoryRepository; no PostgreSQL required)
uv run python -m pytest -q
```

Real-PostgreSQL integration tests are skipped with a clear reason unless `RAGFORGE_TEST_DATABASE_URL` is set:

```powershell
# Start the Compose database first (docker compose up -d db), then:
$env:RAGFORGE_TEST_DATABASE_URL = "postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge_test"
$env:RAGFORGE_REQUIRE_INTEGRATION = "1"
uv run python -m pytest -q
```

- Set `RAGFORGE_REQUIRE_INTEGRATION=1` in CI to make missing integration configuration fail instead of skip. A configured-but-unusable database fails loudly; SQLite is never substituted.
- Integration tests drop/recreate schema objects (including migration downgrade to base), so run them against a dedicated `RAGFORGE_TEST_DATABASE_URL` database and **do not run two real-PG suites concurrently** against the same database. Never point them at the development `ragforge` database.
- Integration tests cover migrations (including HNSW/GIN indexes), repository filtering/vector search, PostgreSQL full-text lexical semantics, embedding-identity isolation on both legs, hybrid RRF fusion, metadata filters, SQL-metacharacter payloads, the ingestion→retrieval→chat pipeline, hardening (parser pool, reap, statement timeout, claim tokens), and evaluation persistence/API background flow.
- `InMemoryRepository` (test-only) mirrors SQL filter and cosine semantics; its lexical leg is a documented OR-token approximation of PostgreSQL full-text search and is not a substitute for real-PG integration tests.

---

## Roadmap

- **M7 — optional LangChain and LangGraph integration (planned, not started)** — add optional extras and adapters under `integrations/langchain/` and `integrations/langgraph/`, keep RAGForge-owned interfaces and PostgreSQL/pgvector as the store, preserve metadata/citation/security/evaluation contracts, and compare native vs. framework pipelines on the same documents, questions, providers, and evaluation configuration. The native core must remain fully functional without these packages installed.
- **Live provider baselines and RAGAS verification** — run a real embedding/LLM baseline on a representative labeled dataset, verify the RAGAS adapter against an installed RAGAS version with a pinned dependency, and publish comparable reports.
- **Retrieval quality** — cross-encoder or provider-backed reranker behind the existing `Reranker` protocol, semantic chunking as an optional strategy, and richer evaluation slices (filters, per-document breakdowns).
- **Production hardening** — real authentication/authorization and tenant isolation, TLS gateway integration, durable queue and lease/age-based reaping, process-pool parser isolation, orphaned-blob garbage collection, proxy-aware rate limiting, and multi-worker-safe guards.
- **Interfaces and formats** — optional frontend UI and streaming/chat history only if explicitly requested; XLSX parser and OCR for scanned PDFs as distinct additions.

---

## Documentation

- [DeepWiki: architecture, configuration, database schema, ingestion, retrieval, generation, evaluation, HTTP API, security, testing, and limitations](docs/DEEPWIKI.md)
- [WORKFLOW_STATE: authoritative milestone status, decisions, verification log, and accepted risks](WORKFLOW_STATE.md)
- [Project brief and multi-agent workflow](AGENTS.md)
- [Environment template with all 70 settings](.env.example)
- [Evaluation baselines](evaluation/baselines/fake_baseline.md) ([hybrid + lexical rerank](evaluation/baselines/fake_baseline_hybrid.md)) and [sample dataset](evaluation/datasets/sample.json)
- [Explainer videos and render scripts](media/) · [OpenCode agent definitions](opencode_rag_agent_definitions/README.md) · [CI workflow](.github/workflows/ci.yml)

---

## License

[MIT](LICENSE) for original RAGForge source code, documentation, and generated project assets (including the explainer videos and render scripts under `media/`). Third-party libraries, Python packages, base container images, PostgreSQL, the pgvector extension, and any external embedding or LLM providers/models used through configuration remain under their own licenses and terms. No third-party model weights or external datasets are bundled in this repository; the built-in fake embedding and generation providers are original deterministic development/test utilities, not third-party models.
