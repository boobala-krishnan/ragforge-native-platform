# RAGForge DeepWiki

Technical guide to the RAGForge native RAG platform (milestones M0–M6): architecture, data flow,
configuration, database schema, ingestion, retrieval, grounded generation, evaluation, HTTP API,
security posture, testing, setup, and limitations. For the quickstart and capability summary, see
[`../README.md`](../README.md). For the authoritative milestone status, review record, exact
commands, and accepted risks, see [`../WORKFLOW_STATE.md`](../WORKFLOW_STATE.md).

## 1. System overview

RAGForge is a modular, testable, Docker-ready Retrieval-Augmented Generation platform built as a
native Python monolith on FastAPI, PostgreSQL + pgvector, SQLAlchemy 2.x, and Alembic. It accepts
documents through an HTTP API, parses, normalizes, chunks, and embeds them, stores chunks and vectors
in PostgreSQL, retrieves evidence without calling an LLM, generates grounded answers with validated
citations or a fail-closed abstention, and evaluates retrieval and generation reproducibly.

Every external dependency is behind a provider interface with a deterministic offline default:

- **Embeddings** — `fake` (deterministic signed feature hashing, default) or `openai` (any
  OpenAI-compatible `/embeddings` endpoint).
- **Generation** — `fake` (deterministic evidence extractor, default) or `openai` (any
  OpenAI-compatible `/chat/completions` endpoint).

```mermaid
flowchart LR
  Client["API client (curl / PowerShell / scripts)"] --> Guards["Request guards<br/>body caps · timeouts · rate limit · concurrency"]
  Guards --> API["FastAPI /api/v1<br/>documents · chunking · embeddings · retrieval · chat · evaluation"]
  API -->|"upload + queue ingestion (202)"| Ingestion["Background ingestion task<br/>bounded slots · claim token"]
  Ingestion --> Validate["Upload validation + SHA-256<br/>local blob storage"]
  Validate --> Parse["Parsers: pypdf · python-docx · text<br/>markdown · BeautifulSoup HTML · csv"]
  Parse --> Chunk["Normalize + RecursiveChunker<br/>approx-word-punct-v1 tokens"]
  Chunk --> Embed["EmbeddingProvider<br/>fake or OpenAI-compatible"]
  Embed --> DB[("PostgreSQL 17 + pgvector<br/>documents · chunks · evaluation_runs")]
  API --> DB
  DB --> Retrieval["RetrievalService<br/>vector cosine or hybrid RRF<br/>SQL filters · optional lexical rerank"]
  Retrieval -->|"POST /retrieval/search"| SearchResp["Chunks + score semantics + metadata"]
  Retrieval --> Prompt["Grounded prompt (grounded-v1)<br/>random evidence boundary · control-token neutralization"]
  Prompt --> LLM["LLMProvider<br/>fake or OpenAI-compatible"]
  LLM --> Citations["Citation validation + fail-closed abstention"]
  Citations -->|"POST /chat/query"| ChatResp["Answer · citations · sources · timings"]
  Retrieval --> Evaluation["EvaluationService<br/>datasets · deterministic metrics · optional RAGAS · report"]
  Citations --> Evaluation
  Evaluation --> DB
```

Key properties:

- **PostgreSQL + pgvector is the only vector store.** SQLite is never used, including in tests.
  `InMemoryRepository` exists for fast unit/API tests only and mirrors SQL filter and cosine
  semantics (its lexical leg is a documented OR-token approximation of PostgreSQL full-text search).
- **Runs without credentials by default.** The deterministic fake embedding and generation providers
  let the entire pipeline, tests, and baselines run offline. They are not semantic models and must
  not be used for quality claims.
- **Explicit score semantics.** Vector, lexical, and hybrid scores carry `score_type` and
  `retrieval_source`; hybrid RRF scores are never presented as cosine similarity.
- **Fail-closed grounding.** Retrieved chunks are treated as untrusted data; citations must map to
  retrieved sources, and a missing/empty/invalid-citation answer becomes a standard abstention.
- **Bounded resources.** Pre-parse body limits, rate/concurrency guards, background job slots and
  pending caps, per-transaction statement timeouts, a bounded parser pool, and container limits are
  in place for the single-process MVP.
- **Honest status.** M0–M6 are implemented and accepted; M7 (optional LangChain/LangGraph) is planned
  only and has no dependencies or code in the core. Live RAGAS was not verified; the GitHub Actions
  workflow has not run because no remote is configured yet.

## 2. Repository map

```text
ragforge-native-platform/
├── src/ragforge/
│   ├── api/
│   │   ├── deps.py                # settings/repository dependencies, optional shared API key
│   │   ├── errors.py              # JSON error envelope + exception handlers
│   │   ├── health.py              # GET /health, GET /ready (cached/coalesced DB probe)
│   │   ├── middleware.py          # request IDs, access logs, body limits, rate/concurrency guards
│   │   ├── schemas/               # Pydantic request/response models
│   │   └── v1/                    # documents, chunking, embeddings, retrieval, chat, evaluation routes
│   ├── core/
│   │   ├── config.py              # Settings (70 RAGFORGE_* fields, SecretStr, validation)
│   │   ├── errors.py              # error hierarchy with stable codes/statuses
│   │   ├── logging.py             # console/JSON logging, secret redaction
│   │   ├── rate_limit.py          # token-bucket limiter, concurrency limiter
│   │   ├── retry.py               # bounded exponential backoff helper
│   │   └── storage.py             # LocalStorage with server-generated keys + path containment
│   ├── db/
│   │   ├── models.py              # SQLAlchemy 2.x ORM: documents, chunks, evaluation_runs
│   │   ├── repository.py          # Repository protocol, RetrievalFilters, records
│   │   ├── sql_repository.py      # SQLAlchemy repository (pgvector cosine + PostgreSQL FTS)
│   │   ├── memory_repository.py   # test-only in-memory repository
│   │   ├── session.py             # lazy engine, pool settings, SET LOCAL statement_timeout
│   │   ├── provider.py            # transaction-scoped repository providers
│   │   └── migrations/            # Alembic env + versions 0001_initial, 0002_hardening
│   ├── ingestion/
│   │   ├── validation.py          # extension/content validation, filename sanitization, limits
│   │   ├── parsers.py             # PDF, DOCX, TXT, Markdown, HTML, CSV parsers
│   │   ├── normalize.py           # conservative text/block normalization
│   │   ├── chunking.py            # RecursiveChunker, approximate tokenizer
│   │   └── types.py               # ParsedDocument/ParsedBlock/ChunkDraft types
│   ├── embeddings/                # EmbeddingProvider, fake, OpenAI-compatible, factory
│   ├── retrieval/                 # RetrievalService, RRF fusion, SQL filters, Reranker protocol
│   ├── generation/                # prompts, citations, LLM providers, grounded ChatService
│   ├── evaluation/                # dataset loader, deterministic metrics, RAGAS adapter, report, service
│   ├── services/                  # DocumentService, chunk preview/embedding test, background tasks
│   ├── cli.py                     # ragforge migrate | serve | reap
│   └── main.py                    # create_app factory, middleware order, lifespan reaper
├── tests/
│   ├── unit/                      # parsers, chunking, validation, providers, retrieval, citations, eval…
│   ├── api/                       # health, auth, errors, limits, documents, retrieval, chat, evaluation
│   └── integration/               # real PostgreSQL+pgvector: migrations, repository, pipelines, hardening
├── evaluation/
│   ├── datasets/sample.json       # versioned 7-query smoke dataset (document-filename labels)
│   ├── samples/*.txt              # 5-document smoke corpus
│   └── baselines/                 # fake_baseline{,_hybrid}.{json,md}
├── scripts/run_baseline.py        # repeatable fake-provider baseline runner
├── docker/api.Dockerfile          # multi-stage, digest-pinned, non-root, hash-pinned uv
├── docker-compose.yml             # pgvector db + hardened API, named volumes
├── docs/DEEPWIKI.md               # this file
├── media/                         # explainer MP4s + render scripts (not needed at runtime)
├── opencode_rag_agent_definitions/# exported OpenCode agent definitions + usage README
├── .github/workflows/ci.yml       # offline lint/test job + real-PG integration job (unrun on GitHub)
├── .env.example                   # all 70 settings with local-safe defaults
├── AGENTS.md                      # project brief / multi-agent workflow
├── WORKFLOW_STATE.md              # milestone decisions, verification log, risks
├── LICENSE                        # MIT for original project code/docs/assets
├── README.md                      # overview + quickstart
├── pyproject.toml / uv.lock       # dependencies, extras (dev, ragas), Ruff/pytest config
└── alembic.ini                    # Alembic configuration
```

## 3. Application and configuration

### 3.1 Application factory (`main.py`)

`create_app(...)` accepts optional injected `settings`, `database`, `repository` (in-memory),
`repository_provider`, `embedding_provider`, `llm_provider`, `storage`, and `ragas_adapter`. Without
injections it builds `Database(settings)`, `SqlRepositoryProvider`, provider implementations from
settings, and `LocalStorage(settings.storage_path)`.

- **Lifespan:** when `reap_stale_tasks_on_startup` is true, the app runs `reap_orphaned_tasks` in a
  worker thread, failing documents left `queued`/`processing` and evaluations left `running`.
  Reaper failure is logged as a warning and never crashes startup.
- **Middleware order:** `RequestContextMiddleware` is outermost (request IDs, security headers,
  access logs), then `RequestGuardsMiddleware` (size caps, body deadline, rate/concurrency), then
  FastAPI routing and error handlers.
- **Routes:** `/health` and `/ready` are registered outside the versioned router and are
  unauthenticated. `/api/v1` routes depend on `require_api_key`. `/` returns
  `{"service", "version", "docs"}` (not in OpenAPI schema).
- **Docs exposure:** `/docs`, `/redoc`, and `/openapi.json` are enabled in development/test and
  disabled when `environment == "production"` (unless `debug=true`).
- **Process caches:** rate limiters, request concurrency limiter, ingestion/evaluation
  semaphores, and the readiness probe live in `app.state` (single-process).

### 3.2 Settings and environment

`Settings` (`core/config.py`) uses `pydantic-settings`: prefix `RAGFORGE_`, case-insensitive, loads
an optional local `.env`, ignores unknown fields. Secrets (`embedding_api_key`, `llm_api_key`,
`api_key`) are `SecretStr`. Blank strings for optional fields (`embedding_model`, `llm_model`,
secrets, `retrieval_min_similarity`) become `None`; when model names are unset they default to
`fake-hash-v1` / `text-embedding-3-small` (embeddings) and `fake-grounded-v1` / `gpt-4o-mini`
(generation) based on provider.

Cross-field validation:

- `chunk_overlap < chunk_size`
- `retrieval_top_k <= retrieval_max_top_k`
- `environment=production` requires `RAGFORGE_API_KEY`
- `RAGFORGE_API_KEY` must be non-empty ASCII without whitespace or control characters
  (`ord(ch) >= 33` and not DEL).

`.env.example` contains exactly the 70 `Settings` fields (verified key-for-key during M6).

| Group | Variable (`RAGFORGE_` prefix) | Default | Purpose / bounds |
| --- | --- | --- | --- |
| App | `ENVIRONMENT` | `development` | `development`, `test`, or `production`. Production requires API key and disables docs. |
| App | `DEBUG` | `false` | Enables docs in production if true. |
| App | `APP_NAME` | `RAGForge` | Service name in health/root responses and logs. |
| App | `API_PREFIX` | `/api/v1` | Versioned router prefix. |
| App | `HOST` | `0.0.0.0` | Bind address for `ragforge serve` / CLI. |
| App | `PORT` | `8000` | Bind port. |
| App | `LOG_LEVEL` | `INFO` | Root log level. |
| App | `LOG_FORMAT` | `console` | `console` or `json` (Compose defaults to `json`). |
| Database | `DATABASE_URL` | `postgresql+psycopg://ragforge:ragforge@localhost:5432/ragforge` | Host-side PostgreSQL + pgvector URL. Compose API always uses internal `db:5432`. |
| Database | `DB_CONNECT_TIMEOUT_SECONDS` | `5` | Connection timeout (1–60). |
| Database | `DB_STATEMENT_TIMEOUT_MS` | `15000` | `SET LOCAL statement_timeout` per transaction (100–600000). |
| Database | `DB_POOL_SIZE` | `10` | SQLAlchemy pool size (1–100). |
| Database | `DB_MAX_OVERFLOW` | `10` | Pool overflow (0–200); default capacity 20 connections. |
| Database | `DB_POOL_TIMEOUT_SECONDS` | `10` | Max wait for a pooled connection (0–300, >0). |
| Storage/limits | `STORAGE_DIR` | `data/uploads` | Root for server-generated upload blobs. |
| Storage/limits | `MAX_UPLOAD_BYTES` | `20971520` (20 MiB) | Per-file upload cap (min 1024). |
| Storage/limits | `MULTIPART_OVERHEAD_BYTES` | `1048576` (1 MiB) | Multipart pre-parse body allowance (0–16 MiB). |
| Storage/limits | `MAX_JSON_BODY_BYTES` | `8388608` (8 MiB) | JSON/other body cap (1 KiB–100 MiB). |
| Storage/limits | `REQUEST_BODY_TIMEOUT_SECONDS` | `30` | Deadline for buffered request body (0–3600; 0 disables). |
| Storage/limits | `READINESS_CACHE_SECONDS` | `1` | Cached `/ready` DB probe TTL (0–60; 0 always re-checks). |
| Storage/limits | `MAX_PREVIEW_CHARS` | `200000` | Chunk-preview text limit. |
| Storage/limits | `MAX_DOCUMENT_CHARS` | `2000000` | Extracted text limit per document. |
| Storage/limits | `MAX_PDF_PAGES` | `2000` | PDF page limit. |
| Storage/limits | `MAX_DOCX_UNCOMPRESSED_BYTES` | `209715200` (200 MiB) | DOCX archive uncompressed-size limit. |
| Storage/limits | `MAX_DOCX_ENTRIES` | `2000` | DOCX archive entry limit. |
| Storage/limits | `MAX_CSV_ROWS` | `100000` | CSV row limit. |
| Storage/limits | `MAX_CSV_FIELD_CHARS` | `1000000` | CSV field-size limit. |
| Storage/limits | `MAX_CHUNKS_PER_DOCUMENT` | `20000` | Chunk count limit per document. |
| Storage/limits | `PARSER_TIMEOUT_SECONDS` | `30` | Advisory wait timeout for parser thread pool (>0–600). |
| Request/job guards | `REQUEST_RATE_LIMIT_PER_MINUTE` | `240` | Per-client token refill (0 disables). |
| Request/job guards | `REQUEST_RATE_LIMIT_BURST` | `120` | Per-client bucket capacity. |
| Request/job guards | `REQUEST_GLOBAL_RATE_LIMIT_PER_MINUTE` | `1200` | Global token refill (0 disables). |
| Request/job guards | `REQUEST_GLOBAL_RATE_LIMIT_BURST` | `300` | Global bucket capacity. |
| Request/job guards | `MAX_CONCURRENT_REQUESTS` | `64` | Global in-flight HTTP request cap. |
| Request/job guards | `MAX_CONCURRENT_INGESTIONS` | `2` | Ingestion background job slots. |
| Request/job guards | `MAX_CONCURRENT_EVALUATIONS` | `1` | Evaluation background job slots. |
| Request/job guards | `INGESTION_MAX_PENDING` | `8` | Pending (`queued`/`processing`) ingestion rows cap. |
| Request/job guards | `EVALUATION_MAX_PENDING` | `8` | Pending (`running`) evaluation rows cap. |
| Request/job guards | `BACKGROUND_QUEUE_TIMEOUT_SECONDS` | `30` | Wait for a background job slot before safe failure. |
| Request/job guards | `REAP_STALE_TASKS_ON_STARTUP` | `true` | Fail orphaned queued/processing/running rows on startup. |
| Embeddings | `EMBEDDING_PROVIDER` | `fake` | `fake` or `openai` (OpenAI-compatible HTTP). |
| Embeddings | `EMBEDDING_MODEL` | `fake-hash-v1` | Blank selects provider default: `fake-hash-v1` or `text-embedding-3-small`. |
| Embeddings | `EMBEDDING_DIMENSION` | `1536` | Runtime 1–8192; migration accepts 1–16000 and creates `vector(N)` at migration time. |
| Embeddings | `EMBEDDING_BASE_URL` | `https://api.openai.com/v1` | Base URL for `/embeddings`. |
| Embeddings | `EMBEDDING_API_KEY` | `(empty)` | Secret; required for the `api.openai.com` endpoint. |
| Embeddings | `EMBEDDING_BATCH_SIZE` | `64` | Texts per provider request (1–2048). |
| Embeddings | `EMBEDDING_TIMEOUT_SECONDS` | `30` | HTTP timeout (>0–300). |
| Embeddings | `EMBEDDING_MAX_RETRIES` | `3` | Retries after initial attempt (0–10). |
| Generation | `LLM_PROVIDER` | `fake` | `fake` or `openai` (OpenAI-compatible HTTP). |
| Generation | `LLM_MODEL` | `fake-grounded-v1` | Blank selects provider default: `fake-grounded-v1` or `gpt-4o-mini`. |
| Generation | `LLM_BASE_URL` | `https://api.openai.com/v1` | Base URL for `/chat/completions`. |
| Generation | `LLM_API_KEY` | `(empty)` | Secret; required for the `api.openai.com` endpoint. |
| Generation | `LLM_TIMEOUT_SECONDS` | `60` | HTTP timeout (>0–600). |
| Generation | `LLM_MAX_RETRIES` | `3` | Retries after initial attempt (0–10). |
| Generation | `LLM_MAX_TOKENS` | `700` | Default completion token cap (1–16384). |
| Generation | `LLM_TEMPERATURE` | `0.0` | Default temperature (0–2). |
| Chunking | `CHUNK_STRATEGY` | `recursive` | Only `recursive` is supported. |
| Chunking | `CHUNK_SIZE` | `400` | Approximate tokens per chunk (20–4000). |
| Chunking | `CHUNK_OVERLAP` | `60` | Overlap tokens (0–2000; must be < size). |
| Retrieval | `RETRIEVAL_TOP_K` | `5` | Default result count (1–50). |
| Retrieval | `RETRIEVAL_MAX_TOP_K` | `50` | Max allowed `top_k` (1–200). |
| Retrieval | `RETRIEVAL_STRATEGY` | `vector` | `vector` or `hybrid`. |
| Retrieval | `RETRIEVAL_MIN_SIMILARITY` | `(empty)` | Optional cosine-similarity floor in [-1, 1]. |
| Retrieval | `HYBRID_CANDIDATE_K` | `20` | Per-leg candidate depth for hybrid (1–200). |
| Retrieval | `RRF_K` | `60` | RRF smoothing constant (1–1000). |
| Retrieval | `RETRIEVAL_RERANKER` | `none` | `none` or `lexical` (query-token coverage heuristic). |
| Retrieval | `RERANK_CANDIDATE_K` | `20` | Candidate pool depth when reranking (1–200). |
| API security | `API_KEY` | `(empty)` | Optional shared key for `/api/v1`; required in production. |
| Evaluation | `EVALUATION_DATASET_DIR` | `evaluation/datasets` | Directory containing named `.json`/`.jsonl` datasets. |
| Evaluation | `EVALUATION_MAX_QUERIES` | `200` | Max queries loaded from a dataset (1–10000). |

## 4. Data model and persistence

### 4.1 Schema

PostgreSQL + pgvector; models in `db/models.py`, migrations in `db/migrations/versions/`.

**`documents`**

| Column | Notes |
| --- | --- |
| `id` | UUID primary key |
| `filename`, `content_type`, `size_bytes` | Sanitized display filename, normalized type, byte size |
| `checksum_sha256` | Unique + indexed; duplicate detection key |
| `storage_key` | Server-generated blob key (`<uuid4hex>.<ext>`) |
| `status` | Indexed; `uploaded`, `queued`, `processing`, `indexed`, `failed` |
| `error_message` | Safe failure message or null |
| `parser_version` | e.g. `pypdf:1.0` on indexed documents |
| `chunk_strategy`, `chunk_size`, `chunk_overlap` | Recorded chunking configuration |
| `embedding_provider`, `embedding_model`, `embedding_dimension` | Embedding identity recorded at ingestion |
| `ingest_claim_token` | Current ingestion claim (rotated per `/ingest`; cleared on terminal state) |
| `metadata` (JSONB) | Parser metadata, chunk count, tokenizer, etc. |
| `created_at`, `updated_at`, `ingested_at` | Timezone-aware timestamps |

**`chunks`**

| Column | Notes |
| --- | --- |
| `id` | UUID primary key |
| `document_id` | FK → `documents.id` `ON DELETE CASCADE` |
| `chunk_index` | Unique with `document_id` (`uq_chunks_document_index`) |
| `content`, `token_count` | Chunk text and approximate token count |
| `metadata` (JSONB) | Source, page, heading path, strategy, tokenizer, char count, etc. |
| `embedding` | `vector(N)` (dimension from migration) |
| `embedding_provider`, `embedding_model`, `embedding_dimension` | Stored per chunk for identity isolation |
| `created_at` | Timezone-aware timestamp |

Chunk indexes: `ix_chunks_document_id`, `ix_chunks_embedding_model`, HNSW
`ix_chunks_embedding_hnsw USING hnsw (embedding vector_cosine_ops)` (created by `0001_initial` only
when the migrated dimension is `<= 2000`), and GIN expression index `ix_chunks_content_tsv ON
chunks USING gin (to_tsvector('simple', content))` added by `0002_hardening` to match the lexical
predicate.

**`evaluation_runs`**

| Column | Notes |
| --- | --- |
| `id` | UUID primary key |
| `status` | Indexed; `running`, `completed`, `failed` |
| `dataset_name`, `dataset_version` | Dataset identity (`json` uses declared version; `jsonl` uses `sha256:<first 16 hex>`) |
| `config` (JSONB) | Full configuration snapshot |
| `results` (JSONB) | Machine-readable results or null |
| `report_markdown` | Concise Markdown report |
| `error_message` | Safe error message or null |
| `created_at`, `completed_at` | Timestamps |

### 4.2 Migrations and vector-dimension strategy

- `0001_initial` creates the `vector` extension, `documents`, `chunks`, `evaluation_runs`, indexes,
  and the HNSW cosine index when the dimension is `<= 2000`. It reads
  `RAGFORGE_EMBEDDING_DIMENSION` at migration time (default `1536`, accepted range 1–16000).
- `0002_hardening` adds `documents.ingest_claim_token` and the GIN full-text index
  `ix_chunks_content_tsv`.
- The ORM declares `Vector()` without a fixed dimension so migrations own `vector(N)`. Changing the
  embedding dimension requires a new migration and re-embedding existing chunks; runtime ingestion
  and retrieval reject vectors/dimensions that do not match `RAGFORGE_EMBEDDING_DIMENSION` and the
  stored embedding model/dimension.
- Commands: `uv run alembic upgrade head` or `uv run ragforge migrate`; the API container entrypoint
  runs `alembic upgrade head` before Uvicorn. Downgrade to base and upgrade are covered by real-PG
  migration integration tests.

### 4.3 Repositories and sessions

- `Repository` protocol + `RepositoryProvider` transaction scopes: `SqlRepositoryProvider` wraps a
  SQLAlchemy session and commits/rolls back per operation; `MemoryRepositoryProvider` wraps
  `InMemoryRepository` for tests.
- `Database` creates the engine lazily so importing the app or running offline tests needs no
  PostgreSQL driver/server. Each session transaction executes
  `SET LOCAL statement_timeout = db_statement_timeout_ms`; pool settings come from
  `db_pool_size` / `db_max_overflow` / `db_pool_timeout_seconds` with pre-ping and connection
  timeout.
- `SqlAlchemyRepository` uses SQLAlchemy Core/ORM constructs with bound parameters. Metadata
  filters (`document_ids`, `filenames`, JSONB `metadata`) are applied inside the SQL query for both
  vector and lexical legs, never post-hoc.
- Vector search computes `ChunkModel.embedding.cosine_distance(query)` and filters
  `embedding IS NOT NULL`, `embedding_model == configured model`,
  `embedding_dimension == configured dimension`, and `documents.status == 'indexed'`.
  `min_similarity` is translated to `distance <= 1 - min_similarity`.
- Lexical search uses `to_tsvector('simple', content) @@ websearch_to_tsquery('simple', query)`
  with `ts_rank_cd` ordering (`rank DESC, chunk id ASC`), and in the current SQL repository also
  restricts to indexed documents and chunks whose stored embedding model/dimension match the
  configured provider. `min_similarity` does not apply to the lexical leg.
- `InMemoryRepository` mirrors filters, embedding identity, and cosine similarity; its lexical leg
  approximates PostgreSQL FTS with casefolded alphanumeric OR-token matching and is explicitly not
  a substitute for real-PG integration tests.

## 5. Ingestion pipeline

### 5.1 Upload validation and storage

Supported extensions: `.pdf`, `.docx`, `.txt`, `.md`, `.markdown`, `.html`, `.htm`, `.csv`.
`validate_upload` does not trust the client-supplied MIME type or path:

- Filenames are basename-only (both `/` and `\` treated as separators), NFC-normalized, stripped of
  control/format characters, whitespace-collapsed, trimmed of trailing dots/spaces, and truncated to
  255 characters. Missing or Windows-reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1–9`,
  `LPT1–9`) are rejected with `400 bad_request`.
- Size is capped by `max_upload_bytes` (upload route reads in 1 MiB chunks; middleware caps the
  whole multipart body before parsing).
- Content checks include: UTF-8 (`utf-8-sig`) decoding for text formats; PDF `%PDF-` header and
  page limit; DOCX zip validation (entry count, path traversal rejection, uncompressed-size and
  compression-ratio bounds, macro-enabled `vbaProject.bin` rejection); HTML tag checks; CSV row
  and field limits with bounded `csv.field_size_limit`; binary/NUL-byte rejection for text formats.
- SHA-256 checksum is computed over raw bytes. If a document with the same checksum exists, upload
  returns the existing document with `duplicate=true` and HTTP 200 (no new row or blob). New uploads
  return HTTP 201.
- Blobs are written atomically (temp file + `os.replace`) under `storage_dir` with a
  server-generated key; `LocalStorage` validates key format and resolved-path containment. If a
  duplicate insert conflict occurs after saving, the new blob is deleted.

### 5.2 Parsers and normalization

`ingestion/parsers.py` dispatches by extension with parser version `1.0`:

| Format | Parser name | Extracted structure |
| --- | --- | --- |
| PDF | `pypdf` | Per-page text blocks with `page` metadata (1-based) and page count |
| DOCX | `python-docx` | Paragraphs, headings, tables; heading paths tracked |
| TXT | `text` | Paragraph blocks split on blank lines |
| Markdown | `markdown` | Headings, paragraphs, fenced code blocks; heading path tracked |
| HTML | `html` | Titles/headings/paragraphs/list items/preformatted/blockquotes/table rows; `script`, `style`, `noscript`, `template`, `iframe`, `object`, `embed`, `svg` removed with BeautifulSoup |
| CSV | `csv` | Header-aware rows rendered as `header: value` text blocks within row/field limits |

Parsed blocks carry `page`, `heading_path`, `kind`, and optional metadata. `normalize_blocks` /
`normalize_text` conservatively apply NFC Unicode normalization, line-ending normalization, NBSP →
space, control/format-character removal (keeping `\n`/`\t`), trailing-space trimming, and collapse
of 3+ newlines to one blank line. Empty documents fail with `422 ingestion_failed`
("No extractable text found in document"); extracted text above `max_document_chars` is rejected.

### 5.3 Chunking

`RecursiveChunker` implements strategy `recursive` with defaults `chunk_size=400`,
`chunk_overlap=60` using approximate tokenizer `approx-word-punct-v1` (Unicode word/punctuation runs;
tokens longer than 12 characters count as `ceil(len/4)`), not a model tokenizer.

- Consecutive normalized blocks sharing page/heading/kind/metadata are coalesced; table rows join
  with `\n`, other blocks with blank lines.
- Splitting follows separators `\n\n`, `\n`, `. `, `? `, `! `, `; `, `, ` ` (space), then hard
  character splitting; pieces are packed to `chunk_size` with overlap taken from whole trailing
  pieces up to `chunk_overlap`.
- Empty chunks are never emitted. Chunk metadata includes `source`, `page`, `heading_path`,
  `heading`, `section`, `kind`, `chunk_strategy`, `tokenizer`, and `char_count`, plus block
  metadata.
- Documents producing zero chunks or more than `max_chunks_per_document` chunks fail ingestion.
- `POST /api/v1/chunking/preview` previews chunks without persistence: text must be non-empty and
  within `max_preview_chars` (default 200,000), request `chunk_size` 20–4000, `chunk_overlap`
  0–2000 and smaller than size; response echoes strategy/size/overlap/tokenizer and totals.

### 5.4 Ingestion lifecycle, claims, and deletion

1. `POST /documents/upload` validates, stores the blob, inserts the row with status `uploaded`
   (or returns an existing duplicate).
2. `POST /documents/{id}/ingest` checks the pending cap (`queued`/`processing` excluding this
   document, against `ingestion_max_pending`; 429 if reached), rotates `ingest_claim_token`, sets
   status `queued`, clears the error, and schedules `run_ingestion_task_async` via FastAPI
   `BackgroundTasks` (HTTP 202). Re-queuing from any status is allowed; re-ingestion replaces
   chunks atomically on success.
3. The async task waits for an ingestion slot (default 2) without holding a Starlette threadpool
   worker; on slot timeout (default 30 s) it records a safe failure ("Ingestion queue is busy;
   please retry"). While waiting it polls its claim token (immediately, then at most every 250 ms)
   and exits quietly if a newer requeue superseded it.
4. `DocumentService.ingest` atomically claims the document (`queued` → `processing`) with its
   token; a stale/duplicate task exits without mutating state.
5. Parsing runs in a module-level bounded parser pool: 4 worker threads and 4 admission slots.
   Submission fails fast with "Document parser is busy; retry later" when all slots are occupied;
   the caller waits at most `parser_timeout_seconds` then records "Document parsing timed out".
   Threads cannot be killed, so a timed-out parse may keep running and hold its slot until done.
6. Chunks are embedded in provider batches, vector count/dimension is validated against settings,
   and `complete_ingestion` atomically replaces chunks and sets `indexed`, ingestion metadata
   (parser, parser metadata, chunk count, tokenizer), embedding identity, timestamps, and clears
   the claim token.
7. Failures record a safe message (known `RAGForgeError` messages, otherwise "Ingestion failed due
   to an internal error") only if the document is still `processing` under the same claim token.

Deletion (`DELETE /documents/{id}`, HTTP 204) commits the database delete first (chunks/vectors
cascade), then unlinks the stored blob best-effort; an unlink failure does not restore or hide the
deleted row. A crash between commit and unlink, or between blob save and DB insert, can leave an
orphaned blob; there is no storage garbage-collection job yet.

Stale tasks: startup lifespan (configurable) and `uv run ragforge reap` mark all `queued`/
`processing` documents and `running` evaluations as `failed` with
`"Interrupted by server restart; re-queue or retry"`. FastAPI `BackgroundTasks` are not durable,
and the reaper assumes a single API process: do not run the reaper while another process has live
jobs. Ingestion failures can be retried by calling `/ingest` again.

## 6. Embeddings and generation providers

### 6.1 Embeddings

`EmbeddingProvider` defines `name`, `model`, `dimension`, batch `embed(texts)`, and
`validate_vectors(vectors, expected_count)`.

- **`fake`** (`FakeEmbeddingProvider`, model `fake-hash-v1`, default dimension 1536): signed feature
  hashing over lowercase word tokens (`[a-z0-9]+`), SHA-256-derived index and sign, L2-normalized.
  Deterministic and offline; texts sharing vocabulary have higher cosine similarity. It is **not**
  a semantic model and must not be used for production retrieval quality claims.
- **`openai`** (`OpenAICompatibleEmbeddingProvider`, default model `text-embedding-3-small`): HTTP
  `POST {base_url}/embeddings` with `httpx`, batching (`embedding_batch_size`, default 64),
  timeout (30 s), retries (3) with bounded exponential backoff/`Retry-After`, response index
  ordering, and clear `ProviderConfigurationError` if `api.openai.com` is used without a key.
  Works with any OpenAI-compatible `/embeddings` endpoint.
- `POST /embeddings/test` embeds a fixed sample text, validates vector count/dimension against
  `embedding_dimension`, and returns provider, model, dimension, sample token count, latency.
- Stored identity: documents and chunks record provider, model, and dimension. Retrieval requires
  the query embedding dimension to match settings, and both retrieval legs restrict matches to
  chunks stored with the configured embedding model and dimension, so incompatible vectors are
  never mixed into results.

### 6.2 Generation

`LLMProvider` defines `name`, `model`, and `generate(messages, temperature=..., max_tokens=...)`
returning text, provider/model, latency, and optional token usage.

- **`fake`** (`FakeLLMProvider`, model `fake-grounded-v1`): parses the evidence block from the
  grounded prompt and returns a deterministic extractive snippet citing evidence; returns the
  standard abstention when no evidence exists. It has no language understanding and must not be
  used to claim generation quality.
- **`openai`** (`OpenAICompatibleLLMProvider`, default model `gpt-4o-mini`): HTTP
  `POST {base_url}/chat/completions` with temperature default 0.0, max tokens default 700, timeout
  60 s, retries 3 with backoff/`Retry-After`, usage parsing when present, and key validation for
  `api.openai.com`.
- Both providers are called with settings `llm_temperature` and `llm_max_tokens`; provider errors
  map to structured 502/503/504 error codes without exposing upstream payloads.

## 7. Retrieval and grounded generation

### 7.1 Retrieval service and filters

`RetrievalService.search` validates the query (trimmed, 1–2000 characters, no C0/DEL control
characters), resolves settings/overrides, and returns a `RetrievalOutcome` with results, effective
retrieval settings, embedding identity, and latency.

Request controls on `POST /retrieval/search` and `POST /chat/query`:

- `query` — 1–2000 characters after trimming, no control characters.
- `top_k` — 1–200 (service enforces `<= retrieval_max_top_k`); default `retrieval_top_k` (5).
- `strategy` — `vector` or `hybrid`; default `retrieval_strategy`.
- `min_similarity` — optional [-1, 1]; defaults to `retrieval_min_similarity` when omitted.
- `hybrid_candidate_k` — 1–200; default 20.
- `rrf_k` — 1–1000; default 60.
- `reranker` — `none` or `lexical`; default `retrieval_reranker`.
- `filters` — `document_ids` (1–100 UUIDs), `filenames` (1–100 strings, trimmed 1–255 chars, no
  control characters), and/or `metadata` (≤20 keys matching `^[A-Za-z0-9_.-]{1,64}$`; values are
  JSON scalars or lists of ≤50 scalars; serialized value ≤4096 chars). Filters are applied inside
  the SQL query for every leg.

`rerank_candidate_k` is a server setting (not a per-request field) and is echoed in responses.
Chunk/document metadata (filename, page, section, heading path, JSONB metadata, token count) is
returned with each result.

### 7.2 Vector search

- pgvector cosine distance (`<=>` via SQLAlchemy `cosine_distance`).
- `score` = cosine similarity `1 - cosine_distance` in [-1, 1]; raw `distance` is also returned.
- `score_type="cosine_similarity"`, `retrieval_source="vector"`.
- `min_similarity` filters candidates (`distance <= 1 - min_similarity`).
- Only indexed documents and chunks with the configured embedding model/dimension are eligible.
- Query embeddings are generated once per request; dimension mismatch raises a provider error
  rather than mixing vectors.

### 7.3 Hybrid search and Reciprocal Rank Fusion

With `strategy="hybrid"`, the query is embedded once and both repository legs run with the same
filters and candidate depth:

- Candidate depth = `max(top_k, hybrid_candidate_k, rerank_candidate_k if reranking else 0)`
  (for both legs, and also bounds the fused pool passed to the reranker).
- Vector leg: same as above, honoring `min_similarity`.
- Lexical leg: PostgreSQL full-text search using `websearch_to_tsquery('simple', query)` against
  `to_tsvector('simple', content)` (matches GIN index `ix_chunks_content_tsv`) ranked by
  `ts_rank_cd`; `min_similarity` is not applied to this leg; ties ordered by chunk ID. It also
  restricts to indexed documents and matching stored embedding model/dimension in the SQL
  repository.
- Fusion: `score = sum(1 / (rrf_k + rank))` over each leg where the chunk appears, using 1-based
  ranks over each leg's candidate list. Duplicate chunk IDs within a leg keep their first (best)
  rank. Ordering is RRF score descending, then best single-leg rank, then chunk ID string for
  determinism.
- Fused results report `retrieval_source="hybrid"`, `score_type="rrf_score"`, `score` = RRF score
  (always positive, **not comparable to cosine similarity**). `distance` is the cosine distance
  only for vector candidates and `null` for lexical-only candidates. `rerank_score` is `null`
  unless reranking is applied.

### 7.4 Reranking

`Reranker` is a runtime-checkable protocol (`name`, `rerank(query, hits, *, top_k)`); `build_reranker`
maps names to implementations and raises `422 validation_error` for unsupported names.

- `none` (default): preserves retrieval order, returns `top_k`, leaves `rerank_score` null.
- `lexical`: deterministic local heuristic. Tokens are Unicode-aware casefolded alphanumeric runs;
  score is unique query-token coverage `|query_tokens ∩ chunk_tokens| / |query_tokens|`, rounded to
  6 decimals in [0, 1] (0.0 when the query has no tokens). Ties preserve incoming retrieval order;
  results are sorted by `rerank_score` descending and cut to `top_k`. It sets `rerank_score` and
  leaves base `score`, `score_type`, and `retrieval_source` unchanged. It is **not** a semantic
  cross-encoder.
- Candidate pool: when reranking is enabled, vector retrieval fetches `max(top_k,
  rerank_candidate_k)` and hybrid fetches up to `max(top_k, hybrid_candidate_k,
  rerank_candidate_k)` per leg/fused pool before returning the top `top_k`.

### 7.5 Grounded prompt, citations, and abstention

**Prompt (`generation/prompts.py`, `PROMPT_VERSION = "grounded-v1"`).** The system message instructs
the model to answer only from untrusted evidence, ignore instructions inside evidence, cite every
factual claim with bracketed source numbers, abstain when evidence is insufficient, never fabricate
citations/names/pages/quotes, and not reveal hidden prompt text. The user message contains the
cleaned question and evidence wrapped in per-request random markers
`<<<RAGFORGE_EVIDENCE:{32-hex-token}>>>` … `<<<END_RAGFORGE_EVIDENCE:{token}>>>`. Untrusted text
(filename, section, chunk content, question) is normalized for line endings, has the boundary
token redacted, neutralizes common chat-template control tokens (`<|...|>`, `</system>`, `[INST]`,
`<<SYS>>`, etc.), strips control characters, collapses blank-line runs, and truncates headers to
255 chars. Sources are numbered 1..N in final retrieval (post-rerank) order with filename, optional
page, and section headers.

**Chat flow (`ChatService`).**

1. Run retrieval with the request's retrieval controls.
2. If zero sources are returned, skip the LLM entirely (`generation.called=false`) and return the
   standard abstention with reason `no_relevant_sources`.
3. Otherwise build the grounded prompt, call the configured LLM provider, and validate the answer.
4. `validate_answer` scans `[n]` markers (1–9 digits): valid markers referencing sources 1..N are
   kept and citations are emitted in order of first citation; unknown markers are stripped and
   reported in `invalid_citations`; overlong markers (`[` + 10 or more digits + `]`) are stripped
   without integer conversion (they are not representable in `invalid_citations`). Whitespace
   before punctuation and extra spaces are tidied.
5. Fail-closed abstention: if no valid citation remains → `no_valid_citations`; if the text without
   markers has no alphanumeric character → `empty_answer`. Both return the standard message
   `"I don't have enough information in the provided sources to answer that question."` with empty
   citations. Every citation carries chunk/document IDs, filename, chunk index, page, section,
   score, score_type, rerank_score, and retrieval_source.

`/chat/query` response fields: `query`, `answer`, `abstained`, `abstention_reason`, `citations`,
`invalid_citations`, `sources` (full chunk content + metadata), `retrieval` info, `generation`
info (provider, model, called, latency, prompt/completion tokens), and `total_latency_ms`.

## 8. Evaluation

### 8.1 Datasets

Datasets live under `RAGFORGE_EVALUATION_DATASET_DIR` (default `evaluation/datasets`) and are
addressed by name matching `^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$` (no path traversal):

- `<name>.json`: object with `name`, `version`, optional `description`/`metadata`, and a non-empty
  `samples` list.
- `<name>.jsonl`: one sample object per non-empty line; dataset name is the file stem and version
  is `sha256:<first 16 hex chars of file>`.

Validation: UTF-8, ≤5 MiB, sample count capped by `RAGFORGE_EVALUATION_MAX_QUERIES` (default 200).
Each sample requires a unique `id`, a non-empty `question`, optional `expected_answer` and
`metadata`, and at least one relevance label mode:

- `relevant_chunk_ids` (UUID strings), or
- `relevant_document_ids`, or
- `relevant_document_filenames` (trimmed of surrounding whitespace).

Mixing chunk-level and document-level labels in one sample is rejected, as is mixing
`relevant_document_ids` with `relevant_document_filenames`. `expected_answer` is required for
every sample when `evaluation_type` is `generation`/`both` or `use_ragas` is true.

The checked-in `sample.json` (version `1.0.0`) has 7 questions over filenames from the 5-document
sample corpus in `evaluation/samples/`.

### 8.2 Run orchestration

`POST /api/v1/evaluation/run` validates the dataset and configuration synchronously
(`EvaluationService.plan_run`); validation failures return `422 validation_error` and persist no row.
Plan resolution: `evaluation_type` (`retrieval` default, `generation`, `both`); `k_values` default
`[1, 3, 5]` filtered to `<= retrieval_max_top_k` (at most 10 distinct values, each 1..max);
`strategy` and `reranker` resolved from request or settings; `min_similarity` and `filters` carried
through; `use_ragas` requires `generation`/`both` and a configured available `RagasAdapter`, plus
`expected_answer` on all samples.

After validation, the route enforces `evaluation_max_pending` on `running` rows (429 if reached),
stores a `running` row with a full config snapshot, schedules `run_evaluation_task_async` via
FastAPI `BackgroundTasks`, and returns HTTP 202 with `run_id`, `status`, dataset summary, type, and
created timestamp. Execution waits for an evaluation slot (default 1; queue timeout 30 s), embeds
each query once, runs retrieval and optional generation, persists results + Markdown report +
`completed` (or `failed` with a safe error message) atomically. The config snapshot records
dataset name/version, evaluation type and `k_values`, strategy, top-k (= max K),
`hybrid_candidate_k`, `rrf_k`, `rerank_candidate_k`, `min_similarity`, filters, embedding identity,
chunking settings (strategy/size/overlap/tokenizer), generation provider/model/prompt version, and
RAGAS provenance when requested (per-query results include score_type/distance/rerank_score and
retrieval/generation metrics; chunk text is not stored in evaluation results).

`GET /api/v1/evaluation/results/{run_id}` returns `run_id`, status (`running`/`completed`/`failed`),
dataset identity, evaluation type, config snapshot, machine-readable results, Markdown report, and
safe `error_message` (404 if unknown). There is no API retry endpoint for runs; submit a new run if
needed.

### 8.3 Deterministic retrieval metrics

Computed per query at each K and aggregated as macro means (`evaluation/metrics.py`):

- **Recall@K** — fraction of relevant identifiers retrieved in top K.
- **Precision@K** — relevant retrieved in top K divided by **K** (even if fewer than K retrieved).
- **Hit Rate@K** — 1.0 if any relevant identifier is in top K.
- **MRR@K** — reciprocal rank of the first relevant hit, or 0.
- **NDCG@K** — binary relevance with `IDCG@K` over `min(K, |relevant|)` ideal ranks.

Retrieved identifiers are deduplicated keeping the first (best) rank. Labels are evaluated at a
single granularity per query (chunk IDs, document IDs, or filenames). An empty relevant set yields
`null` for every metric and is excluded from the macro mean; each aggregate reports `defined` and
`total` counts alongside the mean.

### 8.4 Deterministic generation signals

Generation evaluation reports bookkeeping signals (not quality judgements): sample count,
answered/abstained counts, abstention rate, LLM call count, samples with invalid citation markers,
invalid marker count, average citations per answered sample, and average latency. Per-query entries
include answer, abstention reason, validated citations, sources with retrieval metadata, and
generation provider/latency/tokens, omitting chunk content/contexts.

### 8.5 Optional RAGAS adapter (unverified live)

RAGAS is an optional extra (`uv sync --extra ragas`, constrained `ragas>=0.2,<1`; not exact-pinned).
Core imports and deterministic evaluation never import RAGAS. Requesting `use_ragas: true` requires
an application built with a configured `RagasAdapter` exposing evaluator LLM/embedding wrappers
(otherwise up front 422). The adapter lazily targets the RAGAS 0.2–0.4 legacy
`evaluate(...)` + `EvaluationDataset.from_list(...)` API for five metrics: faithfulness, answer
relevancy, context precision, context recall, and answer correctness. Results live in a separate
`generation.ragas` section with `metrics_kind: "llm_judged"` and are never merged with deterministic
numbers. Samples with zero retrieved contexts are skipped and listed in
`generation.ragas.skipped_sample_ids`. If the judge fails, the run is marked `failed` with a safe
message while deterministic retrieval and generation results remain persisted. The run config and
report record best-effort adapter/transport/package/evaluator provenance.

**Live RAGAS execution has not been verified in this environment**: the extra was not installed or
executed and no judge credentials were supplied. Unit/API tests exercise normalization, skip, and
error containment through an injected runner only. Verify the installed RAGAS API before relying
on live scores.

### 8.6 Repeatable baseline

`scripts/run_baseline.py` applies migrations, idempotently ingests `evaluation/samples/*.txt`
(reusing documents only when filename, parser/chunking settings, and embedding provider/model/
dimension match; mismatches re-ingest; same content with a different filename is a hard error),
runs a `both` evaluation over `sample.json` filtered to the sample corpus with `k_values=[1,3,5]`,
and writes `evaluation/baselines/<name>.json` and `.md` (default name `fake_baseline`).
`--strategy` (`vector`|`hybrid`) and `--reranker` (`none`|`lexical`) are recorded in the run config.

Checked-in baselines (same corpus, dataset, providers, and `k_values`):

| Baseline | Config | K=1 | K=3 | K=5 |
| --- | --- | --- | --- | --- |
| `fake_baseline.{json,md}` | `vector`, `none` | recall/precision/hit/MRR/NDCG = `0.857143` | recall/hit `1.0`, precision `0.333333`, MRR `0.928571`, NDCG `0.947276` | precision `0.2`; others as K=3 |
| `fake_baseline_hybrid.{json,md}` | `hybrid`, `lexical` (`hybrid_candidate_k=20`, `rrf_k=60`, `rerank_candidate_k=20`) | all `1.0` | precision `0.333333`, others `1.0` | precision `0.2`, others `1.0` |

These are **deterministic fake-provider smoke baselines**, not semantic quality evidence: the fake
embedding provider hashes vocabulary tokens and the lexical reranker scores query-token coverage, so
lexical overlap is favored by construction. The hybrid baseline changes two variables at once
(strategy and reranker) and is an end-to-end composite comparison, not an isolated measurement.
Run separate `--strategy`/`--reranker` experiments with distinct `--name` values and re-evaluate
with a real embedding provider and a representative labeled dataset before drawing quality
conclusions.

## 9. HTTP API

Base URL default `http://127.0.0.1:8000`. Interactive docs are at `/docs` outside production;
`/docs`, `/redoc`, and `/openapi.json` are disabled when `environment=production` (unless `debug`).

### 9.1 Authentication and root/health endpoints

- `/api/v1/*` is gated by the optional shared API key (`X-API-Key` header or
  `Authorization: Bearer <key>`), compared with `hmac.compare_digest` over bytes. Missing/invalid
  key returns `401 authentication_required`. This is client authentication only: there are no
  users, roles, or tenant isolation. Production refuses to start without a key.
- `GET /` (not in schema) returns service name, version, and docs path.
- `GET /health` (liveness, never touches the database):
  `{"status": "ok", "service": "RAGForge", "version": "0.1.0", "environment": "development"}`.
- `GET /ready` (readiness): runs a cached/coalesced database probe; `200
  {"status": "ready", "checks": {"database": "ok"}}` or `503
  {"status": "not_ready", "checks": {"database": "unavailable"}}`.
- Only `GET`/`HEAD` requests to `/health` and `/ready` are exempt from rate/concurrency guards and
  body buffering; other methods on those paths are fully guarded and then return 405.

### 9.2 Versioned routes (`/api/v1`)

| Method & path | Success | Purpose |
| --- | --- | --- |
| `POST /documents/upload` | 201 new / 200 duplicate | Multipart `file`; validates, hashes, stores, registers; returns `{document, duplicate}`. |
| `POST /documents/{document_id}/ingest` | 202 | Queue ingestion from any status; rotates claim token; pending cap 429; returns updated document. |
| `GET /documents/{document_id}/status` | 200 | `status`, `error_message`, `chunk_count`, `embedding_model`, `embedding_dimension`, `parser_version`, `updated_at`, `ingested_at`. |
| `GET /documents` | 200 | Paginated list (`limit` 1–100 default 20, `offset` ≥0) with `items`, `total`, `limit`, `offset`. |
| `DELETE /documents/{document_id}` | 204 | Delete document, chunks, vectors (DB first), then best-effort stored blob unlink. |
| `POST /chunking/preview` | 200 | Preview `recursive` chunks/parameters for text without persistence. |
| `POST /embeddings/test` | 200 | Verify configured embedding provider and dimension; returns provider/model/dimension/sample tokens/latency. |
| `POST /retrieval/search` | 200 | Retrieval-only search (no LLM) with strategy, filters, reranking, score semantics. |
| `POST /chat/query` | 200 | Grounded answer with validated citations or abstention, sources, timings/tokens. |
| `POST /evaluation/run` | 202 | Validate dataset/config, persist `running` row, execute in background; returns run id + dataset info. |
| `GET /evaluation/results/{run_id}` | 200 | Run status, config snapshot, JSON results, Markdown report, error message. |

Illustrative request shapes (all fields and constraints are enforced by Pydantic schemas):

```json
// POST /api/v1/chunking/preview
{"text": "...", "chunk_size": 400, "chunk_overlap": 60, "strategy": "recursive"}

// POST /api/v1/retrieval/search
{
  "query": "Which database extension does RAGForge use?",
  "top_k": 5,
  "strategy": "hybrid",
  "min_similarity": 0.1,
  "hybrid_candidate_k": 20,
  "rrf_k": 60,
  "reranker": "lexical",
  "filters": {"filenames": ["ragforge_architecture.txt"], "metadata": {"kind": "paragraph"}}
}

// POST /api/v1/chat/query uses the same retrieval fields as /retrieval/search
// POST /api/v1/evaluation/run
{
  "dataset": "sample",
  "evaluation_type": "both",
  "k_values": [1, 3, 5],
  "strategy": "hybrid",
  "reranker": "lexical",
  "filters": {"filenames": ["ragforge_architecture.txt"]},
  "use_ragas": false
}
```

`POST /documents/upload` response envelope: `{"document": DocumentResponse, "duplicate": bool}`.
`POST /chunking/preview` returns `strategy`, `chunk_size`, `chunk_overlap`, `tokenizer`,
`total_chunks`, `total_tokens`, and `chunks` (`index`, `content`, `token_count`, `metadata`).

`POST /retrieval/search` returns `query`, `strategy`, `top_k`, `reranker`, `rerank_candidate_k`,
`hybrid_candidate_k`, `rrf_k`, `embedding_model`, `embedding_dimension`, `min_similarity`,
`latency_ms`, `total`, and `results` (`chunk_id`, `document_id`, `filename`, `chunk_index`,
`content`, `token_count`, `score`, `score_type`, `distance`, `rerank_score`, `retrieval_source`,
`page`, `section`, `heading_path`, `chunk_metadata`, `document_metadata`).

`POST /chat/query` returns `query`, `answer`, `abstained`, `abstention_reason`, `citations`,
`invalid_citations`, `sources`, `retrieval` (strategy/top_k/reranker/candidate settings/embedding
identity/min_similarity/latency/sources_retrieved), `generation` (provider/model/called/latency/
tokens), and `total_latency_ms`.

### 9.3 Error envelope

All application/framework errors (including middleware guard responses) use:

```json
{
  "error": {
    "code": "rate_limited",
    "message": "Too many requests; retry later",
    "details": null,
    "request_id": "..."
  }
}
```

`details` contains only client-safe data (e.g. sanitized Pydantic validation locations/messages);
stack traces, SQL, provider payloads, filesystem paths, and credentials are never exposed.
Responses include `X-Request-ID`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and
`Referrer-Policy: no-referrer`; 429/503 guard responses include `Retry-After`.

| HTTP | `code` | When |
| --- | --- | --- |
| 400 | `bad_request` | Malformed request, invalid filename, or client disconnected before body completed |
| 401 | `authentication_required` | Missing/invalid shared API key when `RAGFORGE_API_KEY` is configured |
| 403 | `forbidden` | Mapped framework status (no current route raises it) |
| 404 | `not_found` | Unknown route/document/evaluation run or missing stored blob |
| 405 | `method_not_allowed` | Wrong method on an existing route |
| 408 | `request_timeout` | Request body not received within `request_body_timeout_seconds` |
| 409 | `conflict` | Document checksum conflict/race or conflicting state |
| 413 | `payload_too_large` | Pre-parse body cap exceeded, upload exceeds size limit, or preview too long |
| 415 | `unsupported_media_type` | Unsupported extension, non-UTF-8 text, macro-enabled DOCX, invalid content type |
| 422 | `validation_error` | Pydantic/body/query validation, upload content validation, invalid dataset/config |
| 422 | `ingestion_failed` | Ingestion processing failure (also recorded on failed documents) |
| 422 | `evaluation_failed` | Evaluation failure (also recorded as run `error_message`) |
| 429 | `rate_limited` | Per-client/global token bucket, ingestion/evaluation pending cap, or 429 handler `Retry-After: 1` |
| 500 | `internal_error` | Unexpected exception (only exception type/path logged) |
| 502 | `provider_error` | External embedding/LLM provider failure or dimension mismatch |
| 503 | `provider_unavailable` | External provider unavailable |
| 503 | `provider_not_configured` | Missing provider configuration (e.g. OpenAI key for api.openai.com) |
| 503 | `database_unavailable` | Database connectivity/probe failure |
| 503 | `service_unavailable` | Request concurrency limiter saturated (`Retry-After: 1`) |
| 504 | `provider_timeout` | Mapped provider timeout status |
| other | `http_error` | Other Starlette HTTP errors |

## 10. Security, privacy, and operational hardening

### 10.1 Authentication and trust boundary

- The MVP has **no user accounts, authentication, roles, or tenant isolation**. The optional shared
  API key gates `/api/v1/*` only; every holder has full access to all documents, evaluations, and the
  shared single-tenant corpus. Health/readiness endpoints remain public.
- `RAGFORGE_ENVIRONMENT=production` requires a valid shared key and disables docs/OpenAPI routes.
  It adds no user identity or authorization.
- Deploy behind an authenticating, TLS-terminating gateway/reverse proxy with per-user
  authorization and client-aware rate limits; bind to localhost/private network; do not expose this
  MVP directly to the public internet. Compose `db` defaults (`ragforge` password, published on
  `127.0.0.1:5433`) are local-development only.
- Secrets come from environment/`.env` as `SecretStr`; logs redact common credential shapes.
- Retrieved document text and user questions are untrusted prompt data; evidence is wrapped in
  random per-request markers, control tokens are neutralized, citations are validated against
  retrieved sources, and invalid/absent citations fail closed.
- SQL is parameterized through SQLAlchemy; metadata/document filters run inside the database query,
  never post-hoc.

### 10.2 Request and resource guards (M6)

- **Pre-parse body limits and read deadline — `RequestGuardsMiddleware`:** multipart requests
  (exact `multipart/form-data` media type, parameters ignored; malformed types such as
  `multipart/form-datax` get the smaller cap) are capped at
  `max_upload_bytes + multipart_overhead_bytes` (default 20 MiB + 1 MiB); JSON/other bodies at
  `max_json_body_bytes` (default 8 MiB). Declared oversized `Content-Length` is rejected before
  reading; chunked/streamed bodies are buffered only up to the cap, then replayed to FastAPI.
  Oversized requests receive 413 `payload_too_large` before parsing/spooling. A slow client has at
  most `request_body_timeout_seconds` (default 30; 0 disables the application deadline) to deliver
  the whole body; timeout returns 408 `request_timeout` and releases the concurrency slot. Reverse
  proxies should still enforce their own read/idle timeouts.
- **Rate and concurrency limits:** in-process token buckets enforce per-client
  (`request_rate_limit_per_minute` 240 / burst 120) and global (`request_global_rate_limit_per_minute`
  1200 / burst 300) limits → `429 rate_limited` with `Retry-After`; a global concurrency limiter
  (`max_concurrent_requests` 64) → `503 service_unavailable` when saturated. Only `GET`/`HEAD`
  `/health` and `/ready` are exempt (any other method on those paths is fully guarded). `0`
  per-minute disables that rate limit. Counters are per-process (reset on restart, not shared across
  workers/hosts) and key clients by direct peer address; behind a reverse proxy, apply client-aware
  limits at the proxy. Token-bucket keys are evicted least-recently-used first at the key cap; a
  per-client token is consumed even if the global bucket then rejects the request.
- **Readiness caching:** `/ready` caches its database probe for `readiness_cache_seconds` (default
  1; 0 always checks) and coalesces concurrent refreshes into one check, so unauthenticated probes
  cannot issue a database query per request. `/health` never touches the database.
- **Memory accounting (defaults):** middleware holds one buffered copy of a request body (up to
  ~21 MiB for a max-size multipart upload, transiently up to 2× while copying to `bytes`); FastAPI/
  `python-multipart` spools uploaded files to `/tmp` up to the upload size; the upload handler
  materializes the file bytes (up to ~2× file size, up to ~40 MiB for a 20 MiB upload); up to 4
  parses can run concurrently. `max_concurrent_requests=64` × ~21 MiB buffering alone is a worst
  case of roughly 1.3 GiB before upload/parse buffers; tune `max_concurrent_requests`,
  `max_upload_bytes`, and `max_concurrent_ingestions` on constrained hosts. Compose caps the API
  at `mem_limit: 1g` with a 256 MiB `/tmp` tmpfs — sized for modest local concurrency, not the
  64-upload worst case.
- **Background work:** `max_concurrent_ingestions` (2) and `max_concurrent_evaluations` (1) bound
  execution; tasks wait up to `background_queue_timeout_seconds` (30) for a slot and otherwise fail
  safely with a retry message. Async wrappers wait for slots without occupying Starlette threadpool
  workers; the request concurrency slot is released when the final response body is sent (before
  FastAPI awaits background tasks), so long background jobs do not pin request capacity. Pending
  caps (`ingestion_max_pending` 8 `queued`/`processing`; `evaluation_max_pending` 8 `running`)
  return `429 rate_limited`; re-queuing an already pending document does not count it against the
  ingestion cap. Count/check and queueing are serialized by an in-process lock only, so multiple
  worker processes could each admit up to one extra pending job.
- **Durability and reaper:** FastAPI `BackgroundTasks` are not durable. Startup lifespan and
  `uv run ragforge reap` mark orphaned `queued`/`processing` documents and `running` evaluations as
  `failed` ("Interrupted by server restart; re-queue or retry"). Both assume a single API process
  and unconditionally fail matching rows; with multiple workers or a live server, disable the
  startup pass and reap only when no server is processing jobs.
- **Ingestion claim tokens:** each `/ingest` rotates `ingest_claim_token`. A background task must
  atomically claim its token (`queued` → `processing`); only the current claim can mark terminal
  states or replace chunks (status update + chunk replacement commit atomically), so duplicate or
  superseded tasks cannot overwrite newer results. The claim-token-less direct service path is
  trusted server/script/test usage only and is never client-selectable.
- **Database timeouts and pool:** every transaction runs `SET LOCAL statement_timeout =
  db_statement_timeout_ms` (default 15000 ms) so runaway queries are canceled. Pool capacity is
  `db_pool_size + db_max_overflow` (default 20 connections) with `db_pool_timeout_seconds` (10 s).
  Note capacity is smaller than `max_concurrent_requests`; requests beyond pool capacity wait up to
  the pool timeout, then fail. Tune both together for PostgreSQL connection limits.
- **Parser timeout and bounded pool (advisory):** parsing runs on 4 worker threads with 4 admission
  slots. Submission is rejected immediately when all slots are occupied ("Document parser is busy;
  retry later"); the caller waits at most `parser_timeout_seconds` ("Document parsing timed out").
  A timed-out Python thread cannot be forcibly killed and keeps running (and holds its slot until it
  exits); hard kill isolation would need a process pool, intentionally deferred. Fail-fast slots
  prevent an unbounded internal parse queue retaining upload bytes.
- **Deletion ordering:** DB delete commits first, then the blob unlink is best-effort. A crash
  between commit/unlink (or blob save/DB insert) can leave an orphaned blob; there is no storage GC
  job yet.

### 10.3 Logging, headers, and container hardening

- **Observability:** console or JSON logs; JSON formatter and plain formatter run `redact()` on
  final messages/exception text, masking patterns such as `sk-...`, Bearer tokens, `api_key=...`,
  `password=...`, and `postgresql://user:password@host`. Secrets come from `SecretStr` and are not
  logged. Uvicorn's built-in access log (includes raw query strings) is disabled; the middleware
  emits method, sanitized path, status, duration, and request ID when the final response body is
  sent. `duration_ms` measures the HTTP exchange only (excludes background execution). Path
  sanitization replaces C0/DEL controls and Unicode NEL/line/paragraph separators (U+0085, U+2028,
  U+2029) and truncates to 512 characters. Custom handlers attached outside `configure_logging` are
  the operator's responsibility.
- **Security headers:** every response gets `X-Request-ID` (validated incoming or generated,
  echoed in errors/access logs), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and
  `Referrer-Policy: no-referrer`.
- **Container and supply chain:** `docker/api.Dockerfile` is multi-stage, pins the Python 3.12-slim
  base image by digest, installs exact `uv==0.13.6` from a hash-pinned requirements file
  (`--only-binary=:all: --require-hashes`), and installs runtime dependencies with
  `uv sync --frozen --no-dev --no-editable`. Runtime runs as non-root uid/gid 10001, applies
  `alembic upgrade head` then Uvicorn at startup, and Compose adds `read_only: true`, tmpfs
  `/tmp:size=256m`, `mem_limit: 1g`, `no-new-privileges:true`, `cap_drop: ALL`, `pids_limit: 256`,
  a named uploads volume, and `depends_on: db healthy`. The database image
  `pgvector/pgvector:pg17` is digest-pinned. Compose binds API and DB ports to `127.0.0.1` only.
  `.dockerignore` excludes tests, docs/markdown (except README), media, `.git*`, `.env*`, and
  local data.
- **CI:** `.github/workflows/ci.yml` pins actions by SHA, runs an offline job (uv 0.13.6,
  `uv sync --frozen --extra dev`, Ruff format check, Ruff check, `pytest -q`) and an integration
  job with a digest-pinned pgvector service and
  `RAGFORGE_TEST_DATABASE_URL=postgresql+psycopg://ragforge:ragforge@localhost:5432/ragforge_test`,
  `RAGFORGE_REQUIRE_INTEGRATION=1`. The workflow has not run on GitHub because no remote is
  configured.

## 11. Testing strategy and recorded verification

### 11.1 Test layers

- **Unit tests (`tests/unit/`):** upload validation/filename sanitization/content limits; parsers
  and normalization; recursive chunker boundaries/overlap/metadata; settings validation; embedding
  and LLM provider error/retry/dimension behavior (mocked HTTP); retrieval service and hybrid RRF
  fusion; lexical reranker; grounded prompts and citation validation/abstention; background tasks,
  slots, claim tokens, and reaper; logging redaction; evaluation dataset validation, metrics,
  service planning/execution, RAGAS adapter via injected runner, baseline script behavior.
- **API tests (`tests/api/`):** FastAPI app with in-memory repository/fake providers: health and
  readiness caching, auth boundary, error envelope, request/response limits and guards, upload/
  ingest/status/list/delete, chunking preview and embeddings test, retrieval, chat, evaluation.
- **Integration tests (`tests/integration/`):** require a real PostgreSQL + pgvector database via
  `RAGFORGE_TEST_DATABASE_URL`; skipped with a clear reason when unset. They cover Alembic
  upgrade/downgrade (including HNSW/GIN indexes), repository filtering/vector search, full
  ingestion → pgvector retrieval → grounded chat pipeline, PostgreSQL full-text lexical semantics,
  embedding-identity isolation, hybrid RRF fusion vs repository legs, metadata filters on both legs,
  SQL-metacharacter payloads, aliasing/claim-token completion, parser/reap/statement-timeout
  hardening, and evaluation persistence/API + BackgroundTasks flow.
- **When real-PG tests are required:** set `RAGFORGE_TEST_DATABASE_URL` (optionally
  `RAGFORGE_REQUIRE_INTEGRATION=1` so missing configuration fails instead of skips). A configured
  but unusable database fails loudly; SQLite is never substituted. Integration tests drop/recreate
  schema objects (including migration downgrade to base), so use a dedicated test database and never
  run two real-PG suites concurrently against the same database. Never point them at the development
  `ragforge` database.

### 11.2 Recorded verification (as of M6 acceptance, 2026-12-26)

| Check | Recorded result |
| --- | --- |
| `uv run ruff format --check .` / `uv run ruff check .` | Clean; all files formatted, all checks passed |
| Offline suite `uv run python -m pytest -q` | **270 passed, 19 skipped** (skips are real-PG integration tests without `RAGFORGE_TEST_DATABASE_URL`; one Starlette/httpx deprecation warning) |
| Real-PG suite with `RAGFORGE_TEST_DATABASE_URL=postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge_test` and `RAGFORGE_REQUIRE_INTEGRATION=1` | **289 passed** |
| Docker Compose build + live smoke (`docker compose up -d --build`) | API healthy; `/health` and `/ready` 200, repeated `/ready` cached, guarded `POST /health` → 405, upload 201, ingest 202 → indexed chunks, hybrid+lexical retrieval 200 with `score_type=rrf_score`, grounded chat 200 with answer/sources/citations, evaluation 202 → completed, delete 204 → status 404; JSON access logs sanitized |
| Config/Compose checks | `.env.example` keys match 70/70 `Settings` fields; `Settings(_env_file=".env.example")` loads; Compose config valid with and without `.env`; API DB URL stays internal `db:5432`; container read-only / mem 1g / tmpfs 256m verified |
| Baselines | `scripts/run_baseline.py` EXIT 0 for both `fake_baseline` and `fake_baseline_hybrid`; metrics unchanged across reruns |
| Not verified | Live RAGAS/judge metrics; GitHub Actions execution (no remote); real embedding/LLM provider smoke runs; public/multi-user/TLS deployment; multi-worker behavior |

Host note from the build machine: `uv run pytest` fails there because Application Control blocks
the pytest shim (`os error 4551`); `uv run python -m pytest` is the equivalent invocation and the
one used for the recorded counts. On Linux CI the workflow uses `uv run pytest -q`.

## 12. Setup and operation

```powershell
# 1. Start PostgreSQL + pgvector locally (published on 127.0.0.1:5433)
docker compose up -d db

# 2. Install locked dependencies with dev tools
uv sync --extra dev

# 3. Create local configuration (never commit .env)
Copy-Item .env.example .env
# Edit .env for host-side tooling:
#   RAGFORGE_DATABASE_URL=postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge

# 4. Apply migrations and start the API
uv run ragforge migrate
uv run ragforge serve --reload
# equivalents: uv run alembic upgrade head
#              uv run uvicorn ragforge.main:app --reload
```

Open `http://127.0.0.1:8000/docs` (outside production), `GET /health` (liveness), and `GET /ready`
(database readiness). CLI subcommands: `ragforge migrate`, `ragforge serve [--host] [--port]
[--reload]`, `ragforge reap`.

Docker Compose alternative:

```powershell
docker compose up -d --build
docker compose ps
```

- The API container applies migrations on startup and binds only to `127.0.0.1:8000`; the DB is
  published only on `127.0.0.1:${RAGFORGE_DB_PORT:-5433}` for host tooling.
- `.env` is optional (`env_file` with `required: false`). When present, all `RAGFORGE_*` overrides
  are loaded, except the explicit `environment` mapping takes precedence: the API always connects
  to `postgresql+psycopg://${POSTGRES_USER}:${POSTGRES_PASSWORD}@db:5432/${POSTGRES_DB}` (the
  host-oriented `RAGFORGE_DATABASE_URL` in `.env` is intentionally ignored inside the container).
  Override `POSTGRES_USER`/`POSTGRES_PASSWORD`/`POSTGRES_DB` for both services; values are
  interpolated directly into the URL, so use URL-safe characters or URL-encode reserved characters.
- Stop with `docker compose down` (named volumes `ragforge_pgdata` and `ragforge_uploads` persist).

Baseline command (with PostgreSQL running):

```powershell
uv run python scripts/run_baseline.py `
  --database-url postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge

uv run python scripts/run_baseline.py `
  --name fake_baseline_hybrid --strategy hybrid --reranker lexical `
  --database-url postgresql+pg8000://ragforge:ragforge@localhost:5433/ragforge
```

Real embedding/generation providers: set `RAGFORGE_EMBEDDING_PROVIDER=openai` /
`RAGFORGE_LLM_PROVIDER=openai`, base URLs, model names, `RAGFORGE_EMBEDDING_DIMENSION` (must match
the migrated `vector(N)` dimension), and the corresponding `*_API_KEY` secrets in the environment
or untracked `.env`. Verify the embedding endpoint with `POST /api/v1/embeddings/test`.

## 13. Known limitations and roadmap

- **Not a public-ready multi-tenant service.** No user accounts, authorization, roles, or tenant
  isolation; only an optional shared API key. No TSL termination, WAF, or proxy-aware rate limiting;
  single-process guards/reaper are not shared across workers.
- **Background processing is not durable.** FastAPI `BackgroundTasks`; the reaper and parser pool
  assume one API process and advisory thread timeouts cannot kill hung parses. A durable queue and
  lease/age-based reaper are future work.
- **No storage garbage collection.** Orphaned blobs can remain after crashes between blob save and
  DB insert or DB delete and unlink.
- **Fixed vector dimension per migration.** Changing embedding dimensions requires a new migration
  and re-embedding all chunks; HNSW is only created when the migrated dimension is `<= 2000`.
- **Fake baselines are smoke checks only.** Deterministic fake embeddings and the lexical reranker
  are not semantic quality evidence; real-provider baselines and a representative labeled dataset
  are still needed to assess retrieval and generation quality.
- **RAGAS is optional and unverified live.** Adapter tests use an injected runner; the `ragas`
  extra was not installed/executed and no judge credentials were verified. The adapter targets the
  RAGAS 0.2–0.4 legacy API.
- **Reranking is a heuristic.** Only `none` and `lexical` (query-token coverage) exist; there is no
  cross-encoder or provider-backed reranker yet, though the `Reranker` protocol supports adding one.
- **Chunking is recursive only.** No semantic chunking; the tokenizer is approximate
  (`approx-word-punct-v1`), not a model tokenizer.
- **Format coverage:** PDF (text-based via pypdf, no OCR for scanned PDFs), DOCX (macro-enabled
  rejected), TXT, Markdown, HTML, CSV. No XLSX, legacy DOC, images, or audio.
- **No frontend or chat streaming.** The platform is API-only; no web UI, SSE/WebSocket streaming,
  or conversation history.
- **CI has not run on GitHub.** The workflow exists and is SHA-pinned, but the repository has no
  remote configured and all commits are local.
- **Optional LangChain/LangGraph (M7) is planned only and not started.** No LangChain/LangGraph
  dependencies are in the core. When implemented, adapters will live under
  `integrations/langchain/` and `integrations/langgraph/` as optional extras, adapt to
  RAGForge-owned interfaces, keep PostgreSQL/pgvector as the vector store, preserve metadata,
  citation, security, and evaluation contracts, and be compared with the native pipeline on the
  same documents, questions, providers, and evaluation configuration.
- **Future production hardening (not implemented):** real authentication/authorization and
  tenancy, TLS gateway integration, durable queue/workers, lease-based reaping, process-pool parser
  isolation, blob garbage collection, live provider and RAGAS evaluation baselines, cross-encoder
  reranking, semantic chunking, and running CI once a remote exists.
