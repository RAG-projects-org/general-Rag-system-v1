# General RAG System v1

A modular, production-ready Retrieval-Augmented Generation (RAG) backend built with **FastAPI**, **Python 3.13+**, **Celery**, **RabbitMQ**, **Redis**, **PostgreSQL (`pgvector`)**, **SQLAlchemy 2.x (Async)**, **Alembic**, and **Qdrant**.

Designed with clean, framework-agnostic service boundaries, the system supports asynchronous background document processing and indexing with **PostgreSQL-backed task idempotency**, pluggable LLM and embedding providers (**Google Gemini**, **OpenAI**, **Cohere**), dual vector database backends (**Qdrant** and **pgvector**), multi-language prompt localization (**English** and **Arabic**), full-stack observability (**Loguru**, **Alloy**, **Loki**, **Prometheus**, **Grafana**, **Langfuse**, **Celery Flower**), and automated **Docker / systemd / GitHub Actions** deployment.

---

## ✨ Key Features

- **Multi-Tenant Project Workspaces**: Isolate uploaded files, relational chunks, and dimension-aware vector collections (`collection_{vector_size}_{project_id}`) per `project_id`.
- **Asynchronous Background Pipelines & Chained Workflows**: Heavy file chunking and embedding/indexing run asynchronously via **Celery** workers over **RabbitMQ** with **Redis** result tracking, dedicated queues (`file_processing_queue`, `data_indexing_queue`, `default`), progress reporting, automatic retries for transient failures, and a one-call chained workflow (`process-and-push-to-vector-db`).
- **Task Idempotency & Automated Maintenance**: SHA-256 argument hashing in the `celery_task_executions` PostgreSQL table (`IdempotencyManager`) prevents duplicate runs, returns cached results for completed jobs, recovers stale/crashed tasks past `CELERY_TASK_TIME_LIMIT`, and cleans expired records via **Celery Beat**.
- **Clean Architecture & Shared Resource Lifecycle**: Framework-agnostic `FileProcessingService` and `DataIndexingService` paired with `create_app_resources()` (supporting `NullPool` for per-task `asyncio.run` loops) so FastAPI, Celery workers, and tests share identical infrastructure wiring.
- **Pluggable LLM & Embedding Providers**: Mix and match **Google Gemini** (`google-genai`), **OpenAI** (including custom `OPENAI_BASE_URL` gateways), and **Cohere** (`ClientV2`) independently for generation and embeddings.
- **Dual Vector Database Backends**: Switch between **PostgreSQL `pgvector`** (with automatic HNSW/IVFFlat indexing) and **Qdrant** via a single environment variable (`VECTOR_DB_PROVIDER`).
- **Localized Prompt Engineering**: Built-in **English (`en`)** and **Arabic (`ar`)** RAG prompt templates with fallback language resolution.
- **Full-Stack Observability & Task Monitoring**: Structured **Loguru** logs with `X-Request-ID` correlation shipped via **Grafana Alloy** to **Loki**, **Prometheus** + **Grafana** dashboards (FastAPI, PostgreSQL, Qdrant, host metrics), **Langfuse** OpenTelemetry LLM/RAG tracing, and **Celery Flower** UI.
- **Production Deployment & CI/CD**: 15-service **Docker Compose** stack with **Nginx** reverse proxy, non-root `uv`-based Python 3.13 container, automated Alembic migrations on startup, Linux `systemd` service unit, and **GitHub Actions** SSH deployment workflow.

---

## 📑 Table of Contents

- [Architecture & System Flow](#-architecture--system-flow)
- [Core Subsystems](#-core-subsystems)
  - [Asynchronous Tasks, Workflows & Idempotency](#1-asynchronous-tasks-workflows--idempotency)
  - [Persistence & Vector Storage](#2-persistence--vector-storage)
  - [Modular LLM, Embedding & Prompt Blocks](#3-modular-llm-embedding--prompt-blocks)
  - [Observability, Logging & Tracing](#4-observability-logging--tracing)
- [Project Structure](#-project-structure)
- [Setup & Installation](#-setup--installation)
  - [Prerequisites](#prerequisites)
  - [1. Environment Variables](#1-configure-environment-variables)
  - [Option A: Run Full Stack with Docker Compose (Recommended)](#option-a-run-full-stack-with-docker-compose-recommended)
  - [Option B: Run Locally with uv](#option-b-run-locally-with-uv)
- [User Guide: How to Use the System](#-user-guide-how-to-use-the-system)
- [API Reference](#-api-reference)
- [Running Tests](#-running-tests)
- [Production Deployment & CI/CD](#-production-deployment--cicd)
- [Troubleshooting](#-troubleshooting)
- [Roadmap](#-roadmap)

---

## 🏗️ Architecture & System Flow

```mermaid
flowchart TD
    subgraph Client ["Client & Reverse Proxy"]
        User["API Consumer / Client"]
        Nginx["Nginx Reverse Proxy (:80)"]
    end

    subgraph API ["FastAPI Application (:8000)"]
        Middleware["RequestLoggingMiddleware (X-Request-ID) & Prometheus (/metrics)"]
        DataRoutes["Data Routes: /api/v1/data/upload | /process | /process-and-push-to-vector-db"]
        NLPRoutes["NLP Routes: /api/v1/nlp/index/push | /info | /search | /answer"]
        UtilRoutes["Base & Utility Routes: /api/v1/ | /api/v1/send_email"]
    end

    subgraph AsyncQueue ["Distributed Task Queue & Scheduling"]
        RabbitMQ["RabbitMQ Broker (:5672 / UI :15672)"]
        Redis[("Redis Result Backend (:6380 -> :6379)")]
        Worker["Celery Worker (file_processing_queue | data_indexing_queue | default)"]
        Beat["Celery Beat (Periodic Maintenance Scheduler)"]
        Flower["Celery Flower UI (:5555)"]
    end

    subgraph Services ["Framework-Agnostic Services & Controllers"]
        FileSvc["FileProcessingService & ProcessController (PDF / TXT Chunking)"]
        IndexSvc["DataIndexingService & NLPController (Batched Embeddings & Search)"]
        Idem["IdempotencyManager (SHA-256 Deduplication & Stale Recovery)"]
        Resources["create_app_resources() (AsyncEngine / NullPool / Clients)"]
    end

    subgraph Blocks ["Pluggable Provider Blocks"]
        LLM["LLM & Embedding Factory (Gemini | OpenAI | Cohere) + TemplateParser (EN / AR)"]
        VDB["Vector DB Factory (PgVectorProvider | QdrantProvider)"]
    end

    subgraph Storage ["Persistence & Observability"]
        Disk[("Shared Assets Storage (assets/files/{project_id})")]
        Postgres[("PostgreSQL + pgvector (projects | assets | chunks | celery_task_executions | pgvector_*)")]
        Qdrant[("Qdrant Storage / Server (:6333)")]
        Obs["Observability (Loguru -> Alloy -> Loki -> Grafana | Prometheus | Langfuse)"]
    end

    User --> Nginx --> Middleware
    Middleware --> DataRoutes
    Middleware --> NLPRoutes
    Middleware --> UtilRoutes

    DataRoutes -->|"Upload File"| Disk
    DataRoutes -->|"Register Asset"| Postgres
    DataRoutes -->|"Enqueue Task / Chain"| RabbitMQ
    NLPRoutes -->|"Enqueue Indexing"| RabbitMQ
    UtilRoutes -->|"Enqueue Mail Task"| RabbitMQ

    RabbitMQ --> Worker
    Beat -->|"Scheduled Cleanup"| RabbitMQ
    Worker -->|"Task State & Progress"| Redis
    Flower --> RabbitMQ
    Flower --> Redis

    Worker --> Resources
    Worker --> Idem --> Postgres
    Worker --> FileSvc
    Worker --> IndexSvc

    FileSvc --> Disk
    FileSvc --> Postgres
    IndexSvc --> Postgres
    IndexSvc --> LLM
    IndexSvc --> VDB

    NLPRoutes -->|"Sync Search / RAG Answer"| IndexSvc
    VDB --> Postgres
    VDB --> Qdrant

    API --> Obs
    Worker --> Obs
```

---

## 🧩 Core Subsystems

### 1. Asynchronous Tasks, Workflows & Idempotency

Long-running ingestion and embedding workloads are decoupled from HTTP request threads using **Celery 5** (`celery_app.py`), **RabbitMQ**, and **Redis**:

| Queue | Task Name | Purpose | Retry Policy |
| :--- | :--- | :--- | :--- |
| `file_processing_queue` | `src.tasks.file_processing.process_project_files` | Loads `.pdf`/`.txt` files, chunks text, persists rows into `chunks` (and resets vector collection when `do_reset=true`). | Up to 3 retries (`30s` countdown); skips retry on `FileProcessingError`. |
| `data_indexing_queue` | `src.tasks.data_indexing.index_documents_to_vector_db` | Fetches project chunks in pages of `50`, generates embeddings, and upserts vectors into `pgvector` or `qdrant`. | Up to 3 retries (`30s` countdown); skips retry on `ProjectNotFoundForIndexingError`. |
| `default` | `maintenance.clean_celery_executions_table` | Scheduled via **Celery Beat** to prune expired records from `celery_task_executions`. | Up to 3 retries (`30s` countdown); skips retry on `ValueError`. |
| `default` | `src.tasks.mail_service.send_email_reports` | Asynchronous background email report task triggered via `GET /api/v1/send_email`. | Standard task execution with `PROGRESS` updates. |

- **Chained End-to-End Workflow (`src/tasks/process_workflow.py`)**: Calling `POST /api/v1/data/process-and-push-to-vector-db/{project_id}` dispatches an immutable Celery `chain`: `process_project_files` → `index_documents_to_vector_db`.
- **PostgreSQL Idempotency (`src/helpers/idempotency_manager.py`)**:
  - Hashes `(task_name, task_args)` with SHA-256 and enforces uniqueness via `ix_task_name_args_hash` in `celery_task_executions`.
  - **Prior `SUCCESS`**: Skips duplicate work and returns the cached result payload.
  - **Active `PENDING` / `STARTED` / `RETRY`**: Skips duplicate execution while within `CELERY_TASK_TIME_LIMIT` (default `600s`).
  - **Stale / Crashed or `FAILURE`**: Automatically resets the record and permits re-execution.
  - **Concurrent Race Protection**: Gracefully recovers from `IntegrityError` when two workers receive the same task simultaneously.
- **Per-Task Resource Isolation (`src/core/resources.py`)**: Celery tasks initialize `create_app_resources(..., use_null_pool=True)` and selectively load only the clients they need (e.g., file processing skips LLM/embedding clients; indexing skips the generation client; maintenance connects only to PostgreSQL).

---

### 2. Persistence & Vector Storage

#### Relational Database (PostgreSQL 19 + Async SQLAlchemy + Alembic)
Managed via `postgresql+asyncpg` and versioned with **Alembic** migrations (automatically applied on `fastapi` container startup by [docker/entrypoint.sh](docker/entrypoint.sh)):

| Table | ORM Model | Repository / Manager | Description, Keys & Indexes |
| :--- | :--- | :--- | :--- |
| **`projects`** | `Projects` | `ProjectDataBaseModel` | Workspace isolation per `project_id` (PK) and unique `project_uuid`, with cascade delete to `assets` and `chunks`. |
| **`assets`** | `Assets` | `AssetDataBaseModel` | Tracks uploaded file metadata (`asset_name`, `asset_type`, `asset_size`, `asset_config JSONB`) linked via `asset_project_id`. Indexed on `ix_asset_project_id`, `ix_asset_type`. |
| **`chunks`** | `Chunks` | `ChunkDataBaseModel` | Stores document chunks (`chunk_text`, `chunk_order`, `chunk_metadata JSONB`) linked to `projects` and `assets`. Supports batched insertion and paginated retrieval. |
| **`celery_task_executions`** | `TaskExecution` | `IdempotencyManager` | Tracks idempotent background executions (`task_name`, `task_args_hash`, `celery_task_id`, `status`, `task_args JSONB`, `result JSONB`, `started_at`, `completed_at`, `created_at`, `updated_at`). Unique index on `(task_name, task_args_hash)`. |

#### Pluggable Vector Databases (`src/blocks/vectordb_block/`)
Collection names follow the dimension-aware pattern `collection_{default_vector_size}_{project_id}`:

- **PostgreSQL `pgvector` (`VECTOR_DB_PROVIDER="pgvector"`)** — `PgVectorProvider`:
  - Enables `CREATE EXTENSION IF NOT EXISTS vector` on startup.
  - Provisions per-collection tables (`pgvector_{collection_name}`) with `vector(size)`, `chunk_id` foreign key to `chunks.chunk_id`, and `metadata JSONB`.
  - Automatically creates **HNSW** (or **IVFFlat**) indexes once rows reach `VECTOR_DB_PGVEC_INDEX_THRESHOLD` (default `100`).
  - Supports `cosine` (`vector_cosine_ops`) and `dot` (`vector_l2_ops`) distance methods.
  - **Recommended for Docker / multi-worker deployments**, since FastAPI workers and Celery workers safely read and write concurrently over PostgreSQL.
- **Qdrant (`VECTOR_DB_PROVIDER="qdrant"`)** — `QdrantProvider`:
  - Uses `qdrant-client` with persistent local storage under `assets/database/{VECTOR_DB_PATH}` (default `assets/database/qdrant_db`).
  - Supports `cosine` and `dot` distance metrics, dimension mismatch detection/recreation, and deterministic point IDs.
  - Note: Docker Compose also runs a Qdrant server container (`:6333`, `:6334`) with its web dashboard at `http://localhost:6333/dashboard`.

---

### 3. Modular LLM, Embedding & Prompt Blocks

#### LLM & Embedding Providers (`src/blocks/llm_block/`)
Configured independently via `GENERATION_PROVIDER` and `EMBEDDING_PROVIDER` through `LLMProviderFactory`:

- **Google Gemini (`gemini`)** — `GeminiProvider`: Uses `google-genai` SDK (`v1beta`, `GenerateContentConfig` system instructions) for generation and configurable `output_dimensionality` embeddings.
- **OpenAI (`openai`)** — `OpenAiProvider`: Uses `openai.OpenAI` with optional `OPENAI_BASE_URL` for OpenAI-compatible gateways, proxies, or local models.
- **Cohere (`cohere`)** — `CohereProvider`: Uses `cohere.ClientV2` chat & multilingual embeddings (e.g., `embed-multilingual-light-v3.0`) with automatic `search_document` / `search_query` input typing.

#### Localized Prompt Templates (`src/blocks/llm_block/templates/`)
- Managed by `TemplateParser` with `PRIMARY_LANG` and `DEFAULT_LANG` fallback.
- Includes **English** (`locales/en/rag.py`) and **Arabic** (`locales/ar/rag.py`) templates for `system_prompt`, `documents_prompt`, and `footer_prompt`.

---

### 4. Observability, Logging & Tracing

- **Centralized Structured Logging (`src/helpers/logger.py`)**: **Loguru** intercepts standard library, `uvicorn`, `fastapi`, `alembic`, and `sqlalchemy.engine` logs, writing to stdout and rotating/compressed files (`logs/app.log`, default `10 MB` rotation, `14 days` retention, `zip` compression; optional JSON output via `LOG_SERIALIZE=true`). `RequestLoggingMiddleware` attaches/propagates `X-Request-ID`.
- **Log Aggregation (`docker/alloy/` & `docker/loki/`)**: **Grafana Alloy** tails `logs/app.log`, merges multi-line Python tracebacks, extracts `level` labels and `request_id` structured metadata, and pushes logs to **Grafana Loki**.
- **Metrics & Dashboards (`src/helpers/metrics.py` & `docker/prometheus/`, `docker/grafana/`)**: `prometheus-fastapi-instrumentator` exposes HTTP request counts, latency histograms, and in-progress metrics at `METRICS_PATH` (default `/metrics`). Prometheus scrapes FastAPI, Qdrant, `postgres-exporter`, and `node-exporter`. Grafana includes a pre-provisioned Loki datasource and dashboard template at [docker/grafana/dashboards/mini-rag-fastapi-observability.json](docker/grafana/dashboards/mini-rag-fastapi-observability.json).
- **LLM & RAG Tracing (`src/helpers/tracing.py`)**: **Langfuse** (OpenTelemetry v3 SDK) captures nested spans for `rag-answer-pipeline`, `rag-retrieve`, `rag-index-chunks`, and provider calls with token usage and latency. Gracefully no-ops when `LANGFUSE_TRACING_ENABLED=false` or keys are omitted.
- **Task Queue Monitoring**: **Celery Flower** (`http://localhost:5555`) and **RabbitMQ Management** (`http://localhost:15672`) provide live visibility into queues, worker health, task progress, retries, and results.

---

## 📂 Project Structure

```text
general-Rag-system-v1/
├── .github/
│   └── workflows/
│       └── deploy-main.yml                     # Automated SSH deployment on push to main
├── assets/
│   ├── database/                               # Local persistent Qdrant storage (if enabled)
│   └── files/                                  # Uploaded project files (assets/files/{project_id}/)
├── docker/
│   ├── alloy/config.alloy                      # Grafana Alloy log-tailing & Loki pipeline
│   ├── grafana/
│   │   ├── dashboards/
│   │   │   └── mini-rag-fastapi-observability.json
│   │   └── provisioning/datasources/loki.yml   # Pre-provisioned Loki datasource
│   ├── loki/loki-config.yml                    # Loki storage & 14-day retention config
│   ├── nginx/nginx.conf                        # Reverse proxy config for FastAPI (:80)
│   ├── prometheus/prometheus.yml               # Prometheus scrape config (__METRICS_PATH__)
│   ├── rabbitmq/rabbitmq.conf                  # RabbitMQ memory, disk & management config
│   ├── Dockerfile                              # Non-root Python 3.13 + uv production image
│   ├── docker-compose.yml                      # Full 15-service production & observability stack
│   ├── entrypoint.sh                           # Auto-runs Alembic upgrade head before Uvicorn
│   ├── general_rag.service                     # Linux systemd service unit
│   └── README.md                               # Detailed Docker & Compose guide
├── logs/                                       # Rotating application logs (tailed by Alloy)
├── notebooks/                                  # Experimentation notebooks (paths, Docling)
├── src/
│   ├── blocks/
│   │   ├── llm_block/
│   │   │   ├── providers/                      # Gemini, OpenAI, Cohere implementations
│   │   │   ├── templates/                      # TemplateParser + EN & AR locales
│   │   │   ├── llm_enum.py
│   │   │   ├── llm_interface.py
│   │   │   └── llm_provider_factory.py
│   │   └── vectordb_block/
│   │       ├── providers/                      # PgVectorProvider & QdrantProvider
│   │       ├── vectordb_enum.py
│   │       ├── vectordb_interface.py
│   │       └── vectordb_provider_factory.py
│   ├── controllers/
│   │   ├── base_controller.py                  # Path resolution & random ID generator
│   │   ├── data_controller.py                  # File MIME/size validation & sanitization
│   │   ├── nlp_controller.py                   # Vector indexing, search & traced RAG pipeline
│   │   ├── process_controller.py               # PDF/TXT loaders & text chunking
│   │   └── project_controller.py               # Per-project filesystem directories
│   ├── core/
│   │   └── resources.py                        # Shared create_app_resources() lifecycle manager
│   ├── helpers/
│   │   ├── config.py                           # Pydantic Settings environment loader
│   │   ├── get_file_extension.py               # Extension parsing helper
│   │   ├── idempotency_manager.py              # PostgreSQL task deduplication & cleanup
│   │   ├── logger.py                           # Loguru config & X-Request-ID middleware
│   │   ├── metrics.py                          # Prometheus FastAPI instrumentator
│   │   └── tracing.py                          # Langfuse v3 tracing wrappers
│   ├── models/
│   │   ├── db_schemas/rag_data_postgres/
│   │   │   ├── alembic/                        # Migration scripts (core tables + task executions)
│   │   │   ├── schemas/                        # Projects, Assets, Chunks, TaskExecution ORMs
│   │   │   ├── alembic_example.ini             # Alembic config template
│   │   │   └── README.md                       # Alembic quickstart
│   │   ├── enums/                              # ResponseSignal, AssetTypeEnum, ProcessingEnum
│   │   ├── asset_data_base_model.py
│   │   ├── base_data_base_model.py
│   │   ├── chunk_data_base_model.py
│   │   └── project_data_base_model.py
│   ├── routes/
│   │   ├── schemas/                            # ProcessRequest, PushRequestSchema, SearchRequestSchema
│   │   ├── base_router.py                      # GET /api/v1/
│   │   ├── data_router.py                      # Upload, async process & chained workflow routes
│   │   ├── nlp_router.py                       # Async index push, info, search & RAG answer routes
│   │   └── send_email_router.py                # GET /api/v1/send_email background task route
│   ├── services/
│   │   ├── data_indexing_service.py            # Framework-agnostic vector indexing business logic
│   │   └── file_processing_service.py          # Framework-agnostic file chunking business logic
│   └── tasks/
│       ├── data_indexing.py                    # Celery task: index_documents_to_vector_db
│       ├── file_processing.py                  # Celery task: process_project_files
│       ├── mail_service.py                     # Celery task: send_email_reports
│       ├── maintenance.py                      # Celery Beat task: clean_celery_executions_table
│       └── process_workflow.py                 # Celery chain: process + index workflow
├── tests/
│   ├── test_data_indexing.py                   # Unit tests for DataIndexingService & task
│   ├── test_file_processing.py                 # Unit tests for FileProcessingService & task
│   └── test_idempotency_manager.py             # Unit tests for IdempotencyManager & Beat cleanup
├── .env.example                                # Complete environment variable template
├── celery_app.py                               # Celery app, queues, routing & Beat schedule
├── flowerconfig.py                             # Flower dashboard port & Basic Auth config
├── main.py                                     # FastAPI entrypoint & lifespan wiring
├── pyproject.toml                              # Dependencies & Hatch build config
├── uv.lock                                     # Locked uv dependency graph
└── README.md                                   # Project documentation & user guide
```

---

## 🛠️ Setup & Installation

### Prerequisites

- **Docker & Docker Compose v2** (recommended for running the full 15-service stack).
- **Python `>= 3.13`** and **[uv](https://github.com/astral-sh/uv)** (for local development and running unit tests).
- At least one LLM/embedding API key (**Gemini**, **OpenAI**, or **Cohere**).

### 1. Configure Environment Variables

Clone the repository and create `.env` from `.env.example`:

```bash
git clone <repo-url>
cd general-Rag-system-v1
cp .env.example .env
```
*(PowerShell: `Copy-Item .env.example .env`)*

Also ensure `alembic.ini` exists (it is gitignored and used both locally and inside Docker):

```bash
cp src/models/db_schemas/rag_data_postgres/alembic_example.ini src/models/db_schemas/rag_data_postgres/alembic.ini
```
*(PowerShell: `Copy-Item src/models/db_schemas/rag_data_postgres/alembic_example.ini src/models/db_schemas/rag_data_postgres/alembic.ini`)*

Edit `.env` and fill in the required secrets and provider settings:

```env
APP_NAME="mini-RAG"
APP_VERSION="0.1"

FILE_ALLOWED_TYPES=["text/plain", "application/pdf"]
FILE_MAX_SIZE=10                 # MB
FILE_DEFAULT_CHUNK_SIZE=512000   # 512 KB

# PostgreSQL Credentials (POSTGRES_PASSWORD is required)
POSTGRES_USERNAME="postgres"
POSTGRES_PASSWORD="your-strong-postgres-password"
POSTGRES_HOST="localhost"
POSTGRES_PORT=5433
POSTGRES_MAIN_DB="rag_data_postgres"

# LLM & Embedding Providers ("gemini" | "openai" | "cohere")
GENERATION_PROVIDER="gemini"
EMBEDDING_PROVIDER="cohere"

OPENAI_API_KEY=""
OPENAI_BASE_URL=""
GEMINI_API_KEY="your-gemini-api-key"
COHERE_API_KEY="your-cohere-api-key"

GENERATION_MODEL_ID_LITERAL=["gemini-3.5-flash", "gemini-3.5-flash-lite"]
GENERATION_MODEL_ID="gemini-3.5-flash-lite"
EMBEDDING_MODEL_ID="embed-multilingual-light-v3.0"
EMBEDDING_MODEL_SIZE=384

INPUT_DAFAULT_MAX_CHARACTERS=32000
GENERATION_DAFAULT_MAX_TOKENS=200
GENERATION_DAFAULT_TEMPERATURE=0.1

# Vector DB Config ("pgvector" | "qdrant")
# Tip: Use "pgvector" when running multiple FastAPI/Celery workers concurrently.
VECTOR_DB_PROVIDER_LITERAL=["qdrant", "pgvector"]
VECTOR_DB_PROVIDER="pgvector"
VECTOR_DB_PATH="qdrant_db"
VECTOR_DB_DISTANCE_METHOD="cosine"   # "cosine" | "dot"
VECTOR_DB_PGVEC_INDEX_THRESHOLD=100

# Prompt Templates Localization ("en" | "ar")
DEFAULT_LANG="en"
PRIMARY_LANG="en"

# Observability: Metrics & Logging
METRICS_PATH="/metrics"
LOG_LEVEL="INFO"
LOG_DIR="logs"
LOG_FILE_NAME="app.log"
LOG_ROTATION="10 MB"
LOG_RETENTION="14 days"
LOG_COMPRESSION="zip"
LOG_SERIALIZE=false

# Grafana
GRAFANA_USERNAME="admin"
GRAFANA_PASSWORD="admin"

# Langfuse Tracing (optional)
LANGFUSE_TRACING_ENABLED=false
LANGFUSE_PUBLIC_KEY=""
LANGFUSE_SECRET_KEY=""
LANGFUSE_BASE_URL="http://localhost:3001"

# Container user IDs on Linux (match host user owning ./logs; run `id -u` / `id -g`)
APP_UID=1000
APP_GID=1000

# RabbitMQ (RABBITMQ_DEFAULT_PASS is required)
RABBITMQ_DEFAULT_USER="minirag_user"
RABBITMQ_DEFAULT_PASS="your-rabbitmq-password"
RABBITMQ_DEFAULT_VHOST="minirag_vhost"
RABBITMQ_MANAGEMENT_ENABLED=true
RABBITMQ_AUTH_BACKENDS="rabbit_auth_backend_internal"
RABBITMQ_DISK_FREE_LIMIT=2000000000

# Redis (REDIS_PASSWORD is required)
REDIS_PORT=6380
REDIS_PASSWORD="your-redis-password"
REDIS_APPENDONLY=yes
REDIS_MAXMEMORY="512mb"
REDIS_MAXMEMORY_POLICY="allkeys-lru"
REDIS_PROTECTED_MODE=yes

# Celery & Flower (CELERY_FLOWER_PASSWORD is required for Flower UI)
CELERY_BROKER_URL="amqp://minirag_user:your-rabbitmq-password@localhost:5672/minirag_vhost"
CELERY_RESULT_BACKEND="redis://:your-redis-password@localhost:6380/0"
CELERY_TASK_SERIALIZER="json"
CELERY_TASK_TIME_LIMIT=600
CELERY_TASK_ACKS_LATE=true
CELERY_WORKER_CONCURRENCY=2
CELERY_FLOWER_PASSWORD="your-flower-password"
```

> **Note:** Keep `localhost` addresses (`POSTGRES_HOST="localhost"`, `POSTGRES_PORT=5433`, `CELERY_BROKER_URL`, `CELERY_RESULT_BACKEND`) in `.env` for local runs. Docker Compose automatically overrides them inside containers to point to the `pgvector`, `rabbitmq`, and `redis` services on the internal Docker network.

---

### Option A: Run Full Stack with Docker Compose (Recommended)

The Docker Compose stack orchestrates **15 services**: `nginx`, `fastapi`, `celery-worker`, `celery-beat`, `celery-flower`, `pgvector`, `qdrant`, `rabbitmq`, `redis`, `prometheus`, `grafana`, `loki`, `alloy`, `node-exporter`, and `postgres-exporter`. Alembic migrations execute automatically when `fastapi` starts.

1. **Build and launch all services**:
   ```bash
   docker compose --env-file .env -f docker/docker-compose.yml up -d --build
   ```

2. **Check container health**:
   ```bash
   docker compose --env-file .env -f docker/docker-compose.yml ps
   ```

3. **Access the services**:

   | Service | URL | Credentials / Notes |
   | :--- | :--- | :--- |
   | **API (via Nginx)** | `http://localhost/` | Reverse proxy (`client_max_body_size 20m`, `120s` timeouts) |
   | **FastAPI & Swagger UI** | `http://localhost/docs` (or `http://localhost:8000/docs`) | Interactive OpenAPI playground |
   | **Celery Flower UI** | `http://localhost:5555` | Basic Auth: `admin` / `CELERY_FLOWER_PASSWORD` |
   | **RabbitMQ Management** | `http://localhost:15672` | `RABBITMQ_DEFAULT_USER` / `RABBITMQ_DEFAULT_PASS` |
   | **Qdrant Dashboard** | `http://localhost:6333/dashboard` | Vector collections & cluster stats |
   | **Prometheus UI** | `http://localhost:9090` | Metrics explorer & scrape targets |
   | **Grafana UI** | `http://localhost:3000` | `GRAFANA_USERNAME` / `GRAFANA_PASSWORD` (Loki pre-provisioned) |
   | **Loki API** | `http://localhost:3100` | Log storage backend |
   | **Grafana Alloy UI** | `http://localhost:12345` | Log pipeline status & diagnostics |
   | **FastAPI Metrics** | `http://localhost:8000/metrics` | Raw Prometheus scrape endpoint |

4. **Useful Docker management commands**:
   ```bash
   # Stream logs for FastAPI and Celery workers
   docker compose --env-file .env -f docker/docker-compose.yml logs -f fastapi celery-worker celery-beat

   # Stop all services (preserves database and monitoring volumes)
   docker compose --env-file .env -f docker/docker-compose.yml down

   # Stop all services AND wipe persistent volumes (destructive)
   docker compose --env-file .env -f docker/docker-compose.yml down -v
   ```

See [docker/README.md](docker/README.md) for standalone Dockerfile builds and advanced Docker configuration.

---

### Option B: Run Locally with `uv`

If you prefer running the Python processes directly on your machine during development:

1. **Start infrastructure backing services** (`pgvector`, `rabbitmq`, `redis`, and optionally `qdrant`):
   ```bash
   docker compose --env-file .env -f docker/docker-compose.yml up -d pgvector rabbitmq redis qdrant
   ```

2. **Install Python dependencies**:
   ```bash
   uv sync
   ```

3. **Apply Alembic database migrations**:
   ```bash
   uv run alembic -c src/models/db_schemas/rag_data_postgres/alembic.ini upgrade head
   ```

4. **Start the processes** (in separate terminals):
   - **Terminal 1 — FastAPI Server**:
     ```bash
     uv run uvicorn main:app --reload --reload-dir src --port 8000
     ```
   - **Terminal 2 — Celery Worker** *(on Windows, add `--pool=solo`)*:
     ```bash
     # Linux / macOS
     uv run celery -A celery_app worker -Q default,file_processing_queue,data_indexing_queue --loglevel=info

     # Windows
     uv run celery -A celery_app worker -Q default,file_processing_queue,data_indexing_queue --loglevel=info --pool=solo
     ```
   - **Terminal 3 — Celery Beat (optional, periodic idempotency cleanup)**:
     ```bash
     uv run celery -A celery_app beat --loglevel=info
     ```
   - **Terminal 4 — Celery Flower (optional, task monitoring UI)**:
     ```bash
     uv run celery -A celery_app flower --conf=flowerconfig.py
     ```

---

## 📖 User Guide: How to Use the System

This step-by-step guide walks through ingesting documents into a project, monitoring asynchronous background indexing, running semantic search, and asking RAG questions.

> **Interactive UI Tip:** Every endpoint below can also be executed directly from the built-in Swagger UI at **`http://localhost/docs`** (or `http://localhost:8000/docs`).

All examples below use `http://localhost` (through Nginx) and `project_id = 1`. If running locally without Nginx, replace `http://localhost` with `http://127.0.0.1:8000`.

### Step 1: Verify the API is Running

```bash
curl http://localhost/api/v1/
```

Expected response:
```json
{
  "APP_NAME": "mini-RAG",
  "APP_VERSION": "0.1",
  "Current_Date_Time": "2026-12-04 19:30:00"
}
```

### Step 2: Upload One or More Documents to a Project

Upload a `.pdf` or `.txt` file (up to `FILE_MAX_SIZE`, default `10 MB`). If `project_id` does not yet exist, it is created automatically.

```bash
curl -X POST "http://localhost/api/v1/data/upload/1" \
  -F "file=@/path/to/your/document.pdf"
```

Expected response:
```json
{
  "signal": "file_validate_successfully",
  "file_id": "VS7O0jT0LF_document.pdf"
}
```

Save the returned `file_id` if you want to process only this specific file; otherwise, you can omit `file_id` in Step 3 to process **all** uploaded files in project `1`.

### Step 3: Process (Chunk) & Index Documents into the Vector DB

Choose either the **one-step chained workflow** (recommended) or the **two-step manual pipeline**:

#### Option 1 — One-Step Chained Workflow (Recommended)
Dispatches a Celery chain that chunks the document(s) into PostgreSQL and then automatically embeds and indexes them into your configured Vector DB:

```bash
curl -X POST "http://localhost/api/v1/data/process-and-push-to-vector-db/1" \
  -H "Content-Type: application/json" \
  -d '{
    "file_id": "VS7O0jT0LF_document.pdf",
    "chunk_size": 500,
    "overlap_size": 50,
    "do_reset": false
  }'
```
*(Set `"file_id": null` or omit it to process all files in project `1`.)*

Response:
```json
{
  "signal": "WORKFLOW_STARTED",
  "workflow_id": "a7f3c91e-4b22-4c1a-9d8f-123456789abc",
  "tasks": [
    "process_project_files",
    "index_documents_to_vector_db"
  ]
}
```

#### Option 2 — Two-Step Manual Control
1. **Trigger background file chunking**:
   ```bash
   curl -X POST "http://localhost/api/v1/data/process/1" \
     -H "Content-Type: application/json" \
     -d '{
       "file_id": null,
       "chunk_size": 500,
       "overlap_size": 50,
       "do_reset": false
     }'
   ```
   Returns `{"signal": "file_processing_requested", "task_id": "..."}`.

2. **Once chunking completes, trigger background vector indexing**:
   ```bash
   curl -X POST "http://localhost/api/v1/nlp/index/push/1" \
     -H "Content-Type: application/json" \
     -d '{
       "do_reset": false
     }'
   ```
   Returns `{"signal": "data_indexing_requested", "task_id": "..."}`.

### Step 4: Monitor Task Progress & Verify Vector Index Readiness

1. **Track live progress in Celery Flower**: Open **`http://localhost:5555`**, log in with `admin` / `CELERY_FLOWER_PASSWORD`, and inspect the `workflow_id` or `task_id` under **Tasks** to watch `PROGRESS` updates (files processed, batches indexed) and final `SUCCESS` results.
2. **Verify indexed vectors via API**:
   ```bash
   curl http://localhost/api/v1/nlp/index/info/1
   ```
   Once indexing finishes, you will see your collection stats (e.g., `record_count` for `pgvector` or `points_count` for `qdrant`).

### Step 5: Perform Semantic Similarity Search

Retrieve the `top_k` most semantically relevant document chunks without invoking the generation LLM:

```bash
curl -X POST "http://localhost/api/v1/nlp/index/search/1" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the core architecture principles?",
    "top_k": 5
  }'
```

### Step 6: Ask Context-Grounded RAG Questions

Retrieve relevant chunks, assemble the localized prompt (`en` or `ar`), and generate a grounded answer using your configured LLM:

```bash
curl -X POST "http://localhost/api/v1/nlp/index/answer/1" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Summarize the key findings from the uploaded documents.",
    "top_k": 5
  }'
```

The response includes:
- `query_results`: The final LLM-generated answer grounded in your retrieved chunks.
- `full_prompt`: The exact formatted context + user question sent to the LLM.
- `chat_history`: The structured system and user message history.

---

### Everyday Operations & Customization Tips

#### Re-indexing or Resetting a Project (`do_reset: true`)
- Pass `"do_reset": true` to `/api/v1/data/process/{project_id}` or `/api/v1/data/process-and-push-to-vector-db/{project_id}` to wipe existing project chunks in PostgreSQL and recreate the vector collection from scratch before reprocessing.
- **Understanding Idempotency**: If you submit the **exact same task arguments** (same `project_id`, `file_id`, `chunk_size`, `overlap_size`, `do_reset`) while a prior record in `celery_task_executions` is still within the retention window and succeeded, `IdempotencyManager` skips duplicate work and returns the cached result. If you upload new files and want to re-run, either pass `"do_reset": true`, specify the new `file_id`, or wait for the Celery Beat cleanup task (`maintenance.clean_celery_executions_table`) to expire old execution records.

#### Switching LLM, Embedding, or Vector DB Providers
Update `.env` and restart `fastapi` and `celery-worker`:
- **Generation LLM**: Set `GENERATION_PROVIDER` (`"gemini"`, `"openai"`, or `"cohere"`), `GENERATION_MODEL_ID`, and the corresponding API key.
- **Embeddings**: Set `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL_ID`, and `EMBEDDING_MODEL_SIZE` to match the model's output vector dimension. (Because collection names include `default_vector_size`, changing embedding dimensions automatically isolates new collections—just re-run indexing!)
- **Vector Database**: Set `VECTOR_DB_PROVIDER` to `"pgvector"` or `"qdrant"` and `VECTOR_DB_DISTANCE_METHOD` to `"cosine"` or `"dot"`.

#### Switching Language (English / Arabic)
Set `PRIMARY_LANG="ar"` (or `"en"`) in `.env` and restart `fastapi`. `TemplateParser` automatically loads the matching prompt templates from `src/blocks/llm_block/templates/locales/`.

#### Viewing Logs, Metrics & LLM Traces
- **Logs in Grafana**: Open `http://localhost:3000` → **Explore** → select the pre-provisioned **Loki** datasource → filter by `level` or correlate an entire HTTP request using its `X-Request-ID` response header.
- **Dashboards in Grafana**: Add Prometheus (`http://prometheus:9090`) as a datasource and import [docker/grafana/dashboards/mini-rag-fastapi-observability.json](docker/grafana/dashboards/mini-rag-fastapi-observability.json).
- **LLM Traces in Langfuse**: Set `LANGFUSE_TRACING_ENABLED=true` with your `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL` to inspect retrieval latencies, prompts, and token usage per RAG query.

---

## 📡 API Reference

| Method | Endpoint | Execution | Description |
| :--- | :--- | :---: | :--- |
| `GET` | `/api/v1/` | Sync | Returns app name, version, and current server timestamp. |
| `POST` | `/api/v1/data/upload/{project_id}` | Sync | Validates & streams `.pdf`/`.txt` file to disk and registers asset in PostgreSQL. |
| `POST` | `/api/v1/data/process/{project_id}` | Async (Celery) | Enqueues background document parsing & chunking (`file_processing_queue`). |
| `POST` | `/api/v1/data/process-and-push-to-vector-db/{project_id}` | Async (Celery Chain) | Enqueues chained file processing followed by vector DB indexing. |
| `POST` | `/api/v1/nlp/index/push/{project_id}` | Async (Celery) | Enqueues background embedding generation & vector upsert (`data_indexing_queue`). |
| `GET` | `/api/v1/nlp/index/info/{project_id}` | Sync | Returns vector collection statistics (`pgvector` or `qdrant`). |
| `POST` | `/api/v1/nlp/index/search/{project_id}` | Sync | Embeds query and returns `top_k` most similar chunks with similarity scores. |
| `POST` | `/api/v1/nlp/index/answer/{project_id}` | Sync | Runs the full traced RAG pipeline and returns a context-grounded LLM answer. |
| `GET` | `/api/v1/send_email` | Async (Celery) | Dispatches the asynchronous `send_email_reports` background task (`default` queue). |

### Endpoint Payload Details

#### 1. `GET /api/v1/`
```json
{
  "APP_NAME": "mini-RAG",
  "APP_VERSION": "0.1",
  "Current_Date_Time": "2026-12-04 19:30:00"
}
```

#### 2. `POST /api/v1/data/upload/{project_id}`
- **Content-Type**: `multipart/form-data` (`file`: `.pdf` or `.txt`)
- **Response (`200 OK`)**:
  ```json
  {
    "signal": "file_validate_successfully",
    "file_id": "VS7O0jT0LF_sample_document.pdf"
  }
  ```

#### 3. `POST /api/v1/data/process/{project_id}`
- **Request Body** (`application/json`):
  ```json
  {
    "file_id": "VS7O0jT0LF_sample_document.pdf",
    "chunk_size": 100,
    "overlap_size": 20,
    "do_reset": false
  }
  ```
- **Response (`200 OK`)**:
  ```json
  {
    "signal": "file_processing_requested",
    "task_id": "f47ac10b-58cc-4372-a567-0e02b2c3d479"
  }
  ```

#### 4. `POST /api/v1/data/process-and-push-to-vector-db/{project_id}`
- **Request Body** (`application/json`): Same schema as `/data/process/{project_id}` (`file_id`, `chunk_size`, `overlap_size`, `do_reset`).
- **Response (`200 OK`)**:
  ```json
  {
    "signal": "WORKFLOW_STARTED",
    "workflow_id": "a7f3c91e-4b22-4c1a-9d8f-123456789abc",
    "tasks": [
      "process_project_files",
      "index_documents_to_vector_db"
    ]
  }
  ```

#### 5. `POST /api/v1/nlp/index/push/{project_id}`
- **Request Body** (`application/json`):
  ```json
  {
    "do_reset": false
  }
  ```
- **Response (`200 OK`)**:
  ```json
  {
    "signal": "data_indexing_requested",
    "task_id": "3c8e2b54-9a11-4f0b-8c2d-7e9f1a2b3c4d"
  }
  ```

#### 6. `GET /api/v1/nlp/index/info/{project_id}`
- **Response (`200 OK` — example)**:
  ```json
  {
    "message": "Project index info",
    "index_info": {
      "table_info": {
        "table_name": "pgvector_collection_384_1"
      },
      "record_count": 42
    }
  }
  ```

#### 7. `POST /api/v1/nlp/index/search/{project_id}`
- **Request Body** (`application/json`):
  ```json
  {
    "query": "What are the security principles?",
    "top_k": 3
  }
  ```
- **Response (`200 OK`)**:
  ```json
  {
    "message": "Project search results",
    "search_results": [
      {
        "text": "Security by design and Responsible AI principles...",
        "score": 0.884
      }
    ]
  }
  ```

#### 8. `POST /api/v1/nlp/index/answer/{project_id}`
- **Request Body** (`application/json`):
  ```json
  {
    "query": "Summarize the applicant's experience in artificial intelligence.",
    "top_k": 5
  }
  ```
- **Response (`200 OK`)**:
  ```json
  {
    "message": "RAG answer",
    "query_results": "Based on the provided documents...",
    "full_prompt": "## Document No: 1\n### Content: ...\n\n## Question:\n...",
    "chat_history": [
      {
        "role": "system",
        "parts": [{ "text": "You are a helpful RAG assistant..." }]
      },
      {
        "role": "user",
        "parts": [{ "text": "## Document No: 1..." }]
      }
    ]
  }
  ```

#### 9. `GET /api/v1/send_email`
- **Response (`200 OK`)**:
  ```json
  {
    "success": true,
    "task_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d"
  }
  ```

---

## 🧪 Running Tests

Unit tests cover `FileProcessingService`, `DataIndexingService`, `IdempotencyManager`, Celery task wrappers, and Beat maintenance scheduling using mocked external dependencies (no live database or LLM keys required):

```bash
uv run python -m unittest discover -s tests -v
```

Run an individual test module:

```bash
uv run python -m unittest tests/test_idempotency_manager.py -v
uv run python -m unittest tests/test_file_processing.py -v
uv run python -m unittest tests/test_data_indexing.py -v
```

---

## 🚀 Production Deployment & CI/CD

### Linux `systemd` Service
A production `systemd` unit file is provided at [docker/general_rag.service](docker/general_rag.service) to manage the Docker Compose stack across server reboots:

```bash
sudo cp docker/general_rag.service /etc/systemd/system/general_rag.service
# Edit User, Group, and WorkingDirectory paths inside the unit file to match your server
sudo systemctl daemon-reload
sudo systemctl enable --now general_rag.service
sudo systemctl status general_rag.service
```

### Automated GitHub Actions Deployment
[.github/workflows/deploy-main.yml](.github/workflows/deploy-main.yml) automates deployment on every push to `main`:
1. Connects to the target server over SSH using `SSH_MAIN_HOST_IP` and `SSH_MAIN_PRIVATE_KEY` repository secrets.
2. Pulls the latest `main` branch and runs `sudo systemctl restart general_rag.service`.
3. Verifies that Nginx is actively listening on port `80` before marking the deployment green.

### Tuning Celery Beat Retention for Production
In [celery_app.py](celery_app.py), `beat_schedule["cleanup-old-celery-task-executions"]` is configured with a short development interval (`schedule: 10`, `time_retention: 10`). For production deployments, adjust it to a longer cadence—for example, running daily via `crontab(hour=0, minute=0)` with `time_retention: 86400` (24 hours).

---

## 🔧 Troubleshooting

| Issue | Cause & Fix |
| :--- | :--- |
| **`POSTGRES_PASSWORD` / `RABBITMQ_DEFAULT_PASS` / `REDIS_PASSWORD is required`** | Pass `--env-file .env` to `docker compose` and ensure all three passwords are set in `.env`. |
| **`celery-flower` exits on startup** | `CELERY_FLOWER_PASSWORD` must be set to a non-empty value in `.env`. |
| **`alembic.ini` missing error** | Copy `src/models/db_schemas/rag_data_postgres/alembic_example.ini` to `alembic.ini`. |
| **Nginx returns `502 Bad Gateway`** | FastAPI may still be running Alembic migrations on startup. Check `docker logs fastapi`. |
| **Task skipped / returns old cached result** | `IdempotencyManager` matched a prior `SUCCESS` execution with identical arguments. Pass `"do_reset": true` or wait for the Celery Beat retention cleanup. |
| **Concurrent vector DB lock errors with Qdrant** | Embedded local Qdrant uses single-process file locks. Switch to `VECTOR_DB_PROVIDER="pgvector"` when running multiple FastAPI and Celery workers concurrently. |
| **Permission errors writing `./logs/app.log` on Linux** | Set `APP_UID` and `APP_GID` in `.env` to match `id -u` and `id -g`, then rebuild with `--build`. |

---

## 🔮 Roadmap

- [x] Data ingestion, MIME/size validation, and filename sanitization
- [x] Multi-tenant project workspaces (`assets/files/{project_id}`)
- [x] Document text extraction (`.pdf` via `PyMuPDFLoader`, `.txt` via `TextLoader`) and chunking
- [x] PostgreSQL (`pgvector`) persistence with async **SQLAlchemy 2.x** (`asyncpg`) and **Alembic** migrations
- [x] Multi-provider LLM & dense embedding support (**Google Gemini**, **OpenAI** with custom base URL, **Cohere**)
- [x] Dual Vector DB backends: **pgvector** (auto HNSW/IVFFlat indexing) and **Qdrant**
- [x] Multi-language prompt template localization (**English** & **Arabic**)
- [x] End-to-end RAG retrieval, context assembly, and grounded LLM answer generation
- [x] Asynchronous **Celery** task queues (**RabbitMQ** + **Redis**), chained workflows, and **Flower** monitoring
- [x] PostgreSQL-backed task idempotency (`IdempotencyManager`) and **Celery Beat** periodic cleanup
- [x] Framework-agnostic services (`FileProcessingService`, `DataIndexingService`) and unit test suite
- [x] Production Dockerization (15 services, **Nginx**, non-root container, automated Alembic entrypoint)
- [x] Full observability stack (**Loguru** + **Alloy** + **Loki**, **Prometheus**, **Grafana**, **Langfuse**)
- [x] Production `systemd` service & **GitHub Actions** CI/CD deployment pipeline

