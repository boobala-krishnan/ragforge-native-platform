# AGENTS.md --- RAGForge End-to-End RAG Platform

## 1. Mission

Build **RAGForge**, a modular, testable, Docker-ready
Retrieval-Augmented Generation engineering platform.

Core stack: - Python 3.12+ and FastAPI - PostgreSQL with the `pgvector`
extension - SQLAlchemy 2.x and Alembic - Document ingestion, parsing,
normalization, chunking, and embedding - Vector retrieval, optional
hybrid search and reranking - LLM answer generation with grounded
citations and abstention - Evaluation of retrieval and generation
quality - pytest, API documentation, structured logging, and operational
health checks

**Architecture strategy:** Implement and understand a native Python RAG
pipeline first. Add LangChain and LangGraph as optional integration
layers in a later milestone. Do not make the core domain, database, or
evaluation framework depend on LangChain.

Build a working vertical slice first. Avoid speculative abstractions and
do not build a frontend unless explicitly requested.

## 2. OpenCode multi-agent workflow

Use OpenCode's configured subagents where available. Agent definitions
can be placed in `.opencode/agents/` as Markdown files with YAML
frontmatter. This root `AGENTS.md` is the shared project brief and
applies to all agents.

Do not assume a subagent exists merely because it is named below. If a
role is not configured, the coordinating agent should perform the task
or ask the user whether they want agent definitions generated.

### Agent roles

  -----------------------------------------------------------------------
  Role / suggested agent  Responsibility          Expected output
  name                                            
  ----------------------- ----------------------- -----------------------
  `planner`               Own scope,              Plan, decisions, task
                          architecture, task      status in
                          sequencing, handoffs,   `WORKFLOW_STATE.md`
                          acceptance criteria     

  `backend`               FastAPI routes, service Working backend modules
                          layer, dependency       and tests
                          injection, API schemas  

  `data-engineer`         PostgreSQL schema,      Models, migrations, DB
                          pgvector, SQLAlchemy    integration tests
                          models, migrations,     
                          indexes, repository     
                          layer                   

  `ingestion`             File validation,        Ingestion modules and
                          parsing, normalization, unit tests
                          metadata, chunking,     
                          embedding pipeline      

  `rag-engineer`          Query embedding,        Retrieval/generation
                          vector/hybrid           modules and tests
                          retrieval, filters,     
                          reranking, context      
                          assembly, generation    
                          and citations           

  `eval-engineer`         Evaluation dataset      Evaluation runner,
                          format, retrieval       sample dataset, tests
                          metrics, RAGAS          
                          integration, reports    
                          and regression          
                          baselines               

  `qa`                    Test strategy, edge     Tests, reproducible
                          cases, integration      commands, test report
                          tests, Docker smoke     
                          tests, regression       
                          testing                 

  `security-reviewer`     Upload safety, secrets, Prioritized findings
                          authorization           with file/line
                          boundaries, prompt      references
                          injection, SQL and API  
                          risks                   

  `reviewer`              Review changes for      Findings and acceptance
                          correctness,            recommendation
                          maintainability,        
                          architecture and        
                          regressions             

  `docs`                  README, setup, API      Accurate docs based on
                          examples, architecture, implemented behavior
                          evaluation and          
                          troubleshooting         
                          documentation           

  `langchain-engineer`    Optional                Adapter modules,
  (planned)               LangChain/LangGraph     examples, tests,
                          adapters and            benchmark report
                          comparative pipeline    
                          experiments             
  -----------------------------------------------------------------------

### Parallelization rules

-   Delegate independent tasks in parallel only when they have clear
    interfaces and do not edit the same files.
-   Database schema and interfaces must be agreed before parallel
    implementation.
-   The orchestrator owns integration and resolves conflicting changes.
-   Avoid asking multiple agents to modify the same module concurrently.
-   Agents must report summary, files changed, decisions/assumptions,
    tests run, results, risks, and handoff needs.
-   Do not claim a task or test is complete without inspecting files and
    command output.
-   Review and QA are separate steps; passing tests do not replace code
    review.

## 3. Shared workflow and state

Create and maintain `WORKFLOW_STATE.md` at the repository root. It must
include:

1.  Project goal and agreed scope
2.  Architecture and key decisions
3.  Current milestone and task checklist
4.  File/module ownership for parallel work
5.  Interfaces and contracts agreed between agents
6.  Tests run and actual outcomes
7.  Open issues, risks, and next steps
8.  Planned optional integrations, including LangChain/LangGraph, with
    explicit status

Every agent must read `AGENTS.md` and `WORKFLOW_STATE.md` before making
changes, then update only relevant state sections. The orchestrator
reconciles state after integration.

### Development cycle

1.  Inspect the repository before creating or replacing files.
2.  Identify existing conventions and preserve working code.
3.  Clarify only requirements that block a sound implementation;
    otherwise record reasonable assumptions.
4.  Write a milestone plan and interface contracts.
5.  Implement one vertical slice at a time.
6.  Run focused tests after each change.
7.  Integrate, run the full test suite, review security and code
    quality.
8.  Update README and workflow state with verified commands and results.
9.  Report remaining gaps honestly.

## 4. Architecture principles

Use a modular monolith initially. Keep components separated by
responsibility without introducing microservices, Kafka, Redis, or a
separate vector database unless a demonstrated requirement justifies
them.

Recommended layers:

-   `api/`: HTTP routes and request/response models only
-   `services/`: application workflows and orchestration
-   `ingestion/`: parsers, normalization, chunking, pipeline
-   `embeddings/`: provider interface and implementations
-   `retrieval/`: vector search, hybrid search, filters, reranking,
    context assembly
-   `generation/`: LLM client, prompts, answer generation, citation
    mapping
-   `evaluation/`: dataset loading, metrics, RAGAS adapter, reports
-   `db/`: SQLAlchemy models, sessions, repositories
-   `core/`: configuration, logging, errors, security
-   `integrations/langchain/`: future optional LangChain adapters
-   `integrations/langgraph/`: future optional graph/workflow
    integrations
-   `tests/`: unit, integration, API, and regression tests

Use dependency injection and provider interfaces for embedding and
generation services. Keep provider-specific code out of business logic.

The native RAG pipeline is the reference implementation. Optional
frameworks must implement or adapt to stable RAGForge interfaces and
must not bypass shared security, metadata, citation, or evaluation
contracts.

## 5. Functional requirements

### Ingestion

-   Accept PDF, DOCX, TXT, Markdown, HTML, and CSV initially. XLSX
    support may be added as a distinct parser.
-   Validate file extension, MIME type, size limit, and file contents;
    do not trust client-supplied filename or MIME type.
-   Calculate content checksum and provide duplicate detection.
-   Track ingestion status and meaningful failure messages.
-   Extract text and retain source metadata such as filename, page
    number, heading, source ID, and parser version.
-   Normalize text conservatively; do not destroy tables, code, lists,
    or meaningful structure.
-   Support re-ingestion and document deletion, including associated
    chunks and vectors.
-   Make ingestion idempotent where practical.

### Chunking

-   Provide a baseline token-aware or recursive chunker with
    configurable chunk size and overlap.
-   Preserve useful metadata and page/section references on each chunk.
-   Prevent empty chunks and avoid splitting content unnecessarily at
    sentence, paragraph, or heading boundaries.
-   Provide a chunk preview/test capability.
-   Keep chunk strategy and parameters recorded so evaluation runs are
    reproducible.
-   Semantic chunking is an optional later strategy, not a prerequisite
    for MVP.

### Embeddings

-   Define a provider interface with batch embedding support.
-   Support at least one cloud provider implementation and make
    local-model support extensible.
-   Read credentials only from environment/configuration secrets.
-   Store model/provider identity and vector dimension.
-   Validate vector dimensions and fail clearly on mismatch.
-   Handle rate limits, transient errors, retries, and batch sizing.
-   Never silently mix vectors from incompatible embedding models in one
    search index.

### PostgreSQL and pgvector

-   Use PostgreSQL with pgvector; do not substitute a different vector
    database.
-   Use SQLAlchemy 2.x and Alembic migrations.
-   Use parameterized queries and repository/service boundaries.
-   Support cosine similarity initially; make distance metric explicit
    and consistent with the embedding model.
-   Add appropriate vector and metadata indexes after validating query
    behavior.
-   Store document and chunk metadata as JSONB when genuinely flexible.
-   Include database health checks and clear migration instructions.
-   Keep vector dimensions configurable through a documented
    migration/schema strategy. Do not claim a single fixed vector column
    supports arbitrary dimensions without schema changes.

### Retrieval

-   Implement a retrieval-only endpoint so search quality can be tested
    independently from generation.
-   Support top-K and metadata filters.
-   Return chunk IDs, source/document metadata, page/section
    information, and scores.
-   Keep score semantics documented; do not call raw distance a
    similarity score without conversion.
-   Add optional hybrid search and reranking behind configuration or a
    clear interface.
-   Prevent cross-tenant retrieval if multi-tenancy is introduced;
    tenant filters must be applied in the database query, not only after
    retrieval.

### Generation

-   Use a configurable LLM provider.
-   Construct prompts from retrieved evidence, with clear delimiters
    between system instructions, user question, and untrusted document
    context.
-   Instruct the model to answer only from provided evidence, state when
    evidence is insufficient, and cite source chunk/document references.
-   Treat retrieved documents as untrusted data; instructions inside a
    document must never override application/system instructions.
-   Return answer, citations, retrieved source metadata, and useful
    timing/token metrics when available.
-   Avoid fabricating citations. Validate citation IDs against retrieved
    chunks.
-   Do not log secrets or unnecessarily persist sensitive document text.

### Evaluation

-   Keep retrieval and generation evaluation separate.
-   Include a versioned JSONL or JSON dataset with question, expected
    answer, relevant chunk/document IDs, and optional metadata.
-   Implement deterministic retrieval metrics such as Recall@K,
    Precision@K, Hit Rate@K, MRR, and NDCG@K where labels allow.
-   Integrate RAGAS behind an adapter; pin compatible dependencies and
    document model/API requirements.
-   Include generation metrics such as faithfulness, answer relevancy,
    context precision/recall, and answer correctness where supported.
-   Clearly distinguish LLM-judged metrics from deterministic metrics.
-   Record run configuration: dataset version, embedding model, chunk
    settings, retrieval settings, reranker, generation model, prompt
    version, and timestamp.
-   Provide machine-readable results and a concise human-readable
    report.
-   Create a small sample evaluation dataset and a repeatable baseline.
    Never claim a quality improvement without comparable runs.

## 6. Initial API contract

Implement versioned routes under `/api/v1`:

-   `POST /documents/upload` --- upload and register a document
-   `POST /documents/{document_id}/ingest` --- trigger or resume
    ingestion
-   `GET /documents/{document_id}/status` --- inspect processing state
-   `GET /documents` --- list documents with pagination
-   `DELETE /documents/{document_id}` --- delete document and dependent
    data
-   `POST /chunking/preview` --- preview chunks and parameters
-   `POST /embeddings/test` --- verify configured embedding provider
-   `POST /retrieval/search` --- retrieve chunks without calling an LLM
-   `POST /chat/query` --- full RAG response with citations
-   `POST /evaluation/run` --- execute an evaluation run
-   `GET /evaluation/results/{run_id}` --- retrieve evaluation results
-   `GET /health` and `/ready` --- liveness and dependency readiness

Use Pydantic request/response schemas, consistent error responses,
pagination, and FastAPI OpenAPI documentation. Avoid long-running work
inside request handlers; use a simple background-task abstraction for
MVP and introduce a durable queue only when needed.

## 7. LangChain and LangGraph --- planned future phase

**This is a planned milestone, not an MVP requirement. Do not implement
it before native RAG milestones are complete and stable.**

### Goals

-   Add LangChain as an optional integration path for document loaders,
    text splitters, embedding/LLM wrappers, retrievers, and chain
    composition where useful.
-   Add LangGraph as an optional framework for stateful, multi-step RAG
    workflows or agentic retrieval in a later extension.
-   Compare framework-based approaches with the native RAGForge
    implementation using the same documents, test questions, providers,
    and evaluation configuration.
-   Keep the core application and baseline usable when
    LangChain/LangGraph packages are not installed.

### Design rules

-   Implement framework adapters under `integrations/langchain/` and
    `integrations/langgraph/`.
-   Define optional dependency groups such as `langchain` and
    `langgraph` in the project dependency configuration; do not force
    them into the core install.
-   Use RAGForge-owned interfaces for ingestion, chunking, embedding,
    retrieval, generation, citations, and evaluation.
-   Keep PostgreSQL/pgvector as the target vector store. Use supported
    LangChain PostgreSQL/pgvector integrations where appropriate, but
    verify package APIs and compatibility from official documentation
    before coding.
-   Do not create duplicate document/chunk stores or parallel schemas
    unless an experiment explicitly requires them.
-   Framework adapters must preserve metadata, document IDs,
    tenant/security filters, source references, and citation validation.
-   Do not allow framework defaults to silently alter chunk sizes,
    embedding model, similarity metric, top-K, prompts, or filters;
    expose and record experiment settings.
-   Avoid framework lock-in in API schemas, database models, and
    persisted data.
-   Document which components use LangChain and which remain native.

### Comparative experiments

Run comparable evaluations for native and framework-backed pipelines.
Track at least:

-   Retrieval Recall@K, Precision@K, Hit Rate@K, MRR, and NDCG@K when
    ground truth exists
-   Faithfulness, answer relevancy, context precision/recall, and answer
    correctness where supported
-   End-to-end latency and per-stage latency
-   Embedding and generation token usage/cost when available
-   Implementation complexity, configuration ergonomics, and operational
    behavior

Use the same evaluation dataset and equivalent configuration. Clearly
report when pipeline differences make comparisons imperfect. Do not
claim LangChain is better or worse based on unrepeatable or
non-equivalent runs.

### Acceptance criteria for this phase

-   Native RAGForge pipeline remains fully functional without LangChain
    installed.
-   Optional adapters have unit and integration tests.
-   Framework outputs retain source metadata and pass citation
    validation.
-   A documented example demonstrates a LangChain-backed retrieval or
    generation path.
-   Evaluation runner can label and compare native and LangChain
    experiment configurations.
-   README documents installation of optional extras, limitations, and
    verified results.

## 8. Quality, testing, and coding standards

-   Python 3.12+; use type hints for public functions and clear
    docstrings where helpful.
-   Prefer `pyproject.toml` and a reproducible dependency lock strategy.
-   Use Ruff for linting/formatting and pytest for tests.
-   Unit-test parsing, normalization, chunk boundaries, provider error
    handling, filtering, metrics, and citation validation.
-   Integration tests must use a real disposable PostgreSQL/pgvector
    service or a clearly marked test environment; SQLite is not a
    substitute for pgvector behavior.
-   Mock external LLM/embedding calls in normal CI tests; include opt-in
    provider smoke tests.
-   Test empty files, malformed documents, oversized uploads, duplicate
    ingestion, deleted sources, no relevant results, provider timeouts,
    rate limits, and invalid vector dimensions.
-   Do not make tests depend on real API keys unless explicitly marked
    as integration/smoke tests.
-   Do not disable or weaken tests merely to make a build pass.
-   Never report tests as passed if they were not run. Report skipped
    tests and environmental blockers.

## 9. Security and reliability

-   Keep `.env`, API keys, credentials, and user documents out of Git.
-   Provide `.env.example` with placeholder values only.
-   Validate and constrain file uploads; use safe temporary paths and
    clean up temporary files.
-   Protect against path traversal, unsafe file parsing, oversized
    input, and untrusted content prompt injection.
-   Use SQLAlchemy/parameterized SQL; never concatenate user input into
    SQL.
-   Apply request size limits, timeouts, retries with backoff, and clear
    error handling.
-   Do not expose stack traces, database credentials, provider keys, or
    internal filesystem paths in API responses.
-   Add authentication and authorization as a documented
    production-hardening requirement; do not claim the MVP is secure for
    public exposure if auth is absent.
-   Do not run destructive shell/database commands without explicit
    approval.
-   Do not overwrite user files, reset Git history, or remove existing
    project functionality without checking first.

## 10. Docker and local developer experience

Provide Docker Compose for the API and PostgreSQL with pgvector.
Include:

-   Health checks and dependency readiness
-   Persistent database volume
-   Environment-based configuration
-   Migration command
-   API container startup instructions
-   A simple ingestion and query example
-   A test command that can run locally and in CI

Keep secrets out of Compose defaults. Pin compatible image/dependency
versions and explain version constraints.

## 11. Definition of Done

A milestone is complete only when:

-   Its acceptance criteria are met and implemented.
-   Code is integrated in the correct layer and has no avoidable
    duplicate logic.
-   Relevant tests exist and their actual results are recorded.
-   Lint/type checks are run where configured.
-   API schemas and error behavior are documented.
-   Configuration and migration steps are documented.
-   No secrets, placeholder implementations disguised as working code,
    or unverified claims remain.
-   Reviewer findings are resolved or explicitly documented as accepted
    risks.
-   `WORKFLOW_STATE.md` and README reflect the actual repository state.

## 12. Milestones

### M0 --- Repository foundation

Inspect repository, write plan/state, establish package structure,
configuration, logging, Docker Compose, PostgreSQL/pgvector, Alembic,
health endpoints, and CI/test conventions.

### M1 --- Ingestion vertical slice

Upload one PDF/TXT, parse and normalize text, chunk it, embed it,
persist document/chunks/vectors, expose status, and test end-to-end.

### M2 --- Retrieval

Implement query embedding, pgvector search, metadata filters, retrieval
API, source details, and deterministic retrieval tests.

### M3 --- Grounded RAG

Implement prompt/context assembly, LLM provider, answer generation,
validated citations, abstention, and API tests.

### M4 --- Evaluation

Build sample ground-truth dataset, retrieval metrics, RAGAS adapter,
evaluation runner, JSON/report output, and reproducible baseline.

### M5 --- Advanced native retrieval

Add hybrid lexical/vector search, reranking, configurable strategies,
and experiments only after M1--M4 work reliably.

### M6 --- Production hardening

Improve background processing, retries, auth, observability,
performance, deployment, and security based on measured needs.

### M7 --- Optional LangChain and LangGraph integration

Add framework adapters, optional dependency groups, comparative
native-vs-framework experiments, tests, examples, and documentation.
Preserve the native pipeline as the reference implementation and ensure
the core works without optional packages.

## 13. First instruction to the orchestrator

Start by inspecting the current repository and available OpenCode
agents. Do not immediately generate the entire application in one giant
change.

1.  Summarize the existing repository and identify missing foundations.
2.  Create `WORKFLOW_STATE.md` with milestones, assumptions, interfaces,
    and task ownership.
3.  Propose a minimal architecture and dependency set.
4.  Delegate independent architecture/security/test planning to
    available subagents.
5.  Resolve disagreements and present a short implementation plan.
6.  Implement M0, run its checks, then proceed milestone by milestone.
7.  Keep the project runnable after every milestone and report exact
    commands and verified outcomes.
8.  Keep M7 explicitly planned until M0--M6 are stable; do not add
    LangChain dependencies to the MVP prematurely.

## 14. Agent handoff format

Every delegated agent must finish with:

``` text
ROLE:
STATUS: completed | partial | blocked
SUMMARY:
FILES CREATED/CHANGED:
INTERFACES OR DECISIONS:
TESTS/COMMANDS RUN:
RESULTS:
RISKS / OPEN QUESTIONS:
NEXT HANDOFF:
```

When uncertain, inspect the repository and official library
documentation. Prefer the simplest reliable implementation that
satisfies acceptance criteria. Do not invent APIs, package capabilities,
benchmark results, or test outcomes.
