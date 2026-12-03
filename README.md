# General RAG System v1

A modular, production-ready Retrieval-Augmented Generation (RAG) backend built with **FastAPI**, **Python 3.13+**, **LangChain**, **PostgreSQL (`pgvector`)**, **SQLAlchemy (Async)**, **Alembic**, and **Qdrant**. Supports pluggable LLM and embedding providers (**Google Gemini**, **OpenAI**, **Cohere**), dual vector database backends (**Qdrant** and **pgvector**), localized prompt engineering (**English** and **Arabic**), and full-stack observability (**Loguru**, **Prometheus**, **Grafana**, **Loki**, **Alloy**, and **Langfuse**).

---

## 🏗️ Architecture & System Flow

`General RAG System v1` provides an end-to-end RAG pipeline spanning document ingestion, chunking, relational persistence in PostgreSQL, dense vector embedding, similarity search in Qdrant or `pgvector`, localized prompt assembly, context-grounded LLM response synthesis, and distributed tracing/metrics.

### System Flow Diagram

```mermaid
flowchart TD
    subgraph Client ["Client & Proxy Layer"]
        User["Client / API Consumer"]
        Nginx["Nginx Reverse Proxy (:80)"]
    end

    subgraph API ["FastAPI Web Layer (:8000 / :8010)"]
        Middleware["RequestLoggingMiddleware (X-Request-ID)<br/>Prometheus Instrumentator (/metrics)"]
        Lifespan["Lifespan Context<br/>AsyncEngine (PostgreSQL) | Vector DB | Langfuse Tracing"]
        BaseRoute["GET /api/v1/<br/>(App Metadata)"]
        UploadRoute["POST /api/v1/data/upload/{project_id}<br/>(File Ingestion & Asset Registration)"]
        ProcessRoute["POST /api/v1/data/process/{project_id}<br/>(Text Extraction & Chunking)"]
        PushRoute["POST /api/v1/nlp/index/push/{project_id}<br/>(Embedding Generation & Vector Indexing)"]
        InfoRoute["GET /api/v1/nlp/index/info/{project_id}<br/>(Collection Statistics & Vector Count)"]
        SearchRoute["POST /api/v1/nlp/index/search/{project_id}<br/>(Vector Similarity Search)"]
        AnswerRoute["POST /api/v1/nlp/index/answer/{project_id}<br/>(Full RAG Context-Grounded Answer)"]
    end

    subgraph Controllers ["Controller Layer"]
        PC["ProjectController<br/>Workspace Paths"]
        DC["DataController<br/>MIME & Size Validation"]
        ProcC["ProcessController<br/>TextLoader / PyMuPDFLoader & Splitter"]
        NLPC["NLPController<br/>Orchestrates Indexing, Retrieval & RAG"]
    end

    subgraph Blocks ["Pluggable Blocks"]
        subgraph Embeddings ["LLM & Embedding Block"]
            LLMFactory["LLMProviderFactory"]
            Gemini["GeminiProvider (google-genai)"]
            OpenAI["OpenAiProvider"]
            Cohere["CohereProvider (ClientV2)"]
            TemplateParser["TemplateParser<br/>(locales/en & locales/ar)"]
        end

        subgraph VectorDB ["Vector Database Block"]
            VDBFactory["VectorDbProviderFactory"]
            Qdrant["QdrantProvider<br/>(Embedded Local Storage)"]
            PgVector["PgVectorProvider<br/>(PostgreSQL + HNSW/IVFFlat)"]
        end
    end

    subgraph Persistence ["Persistence & Observability Layer"]
        Disk[("Local Filesystem<br/>assets/files/{project_id}/")]
        Postgres[("PostgreSQL (pgvector)<br/>projects | assets | chunks | pgvector_*")]
        QdrantDB[("Qdrant Storage<br/>assets/database/qdrant_db/")]
        Obs["Observability Stack<br/>Loguru -> Alloy -> Loki -> Grafana<br/>Prometheus <- FastAPI / Qdrant / Exporters<br/>Langfuse (LLM & RAG Traces)"]
    end

    %% Entry & Lifecycle
    User --> Nginx --> Middleware
    Lifespan -->|"Manage Async Pool"| Postgres
    Lifespan -->|"Connect & Disconnect"| VectorDB
    Lifespan -->|"Setup & Flush Traces"| Obs

    %% Ingestion Flow
    Middleware -->|"1. Upload File"| UploadRoute
    UploadRoute --> DC --> PC --> Disk
    UploadRoute --> Postgres

    %% Processing Flow
    Middleware -->|"2. Process Chunks"| ProcessRoute
    ProcessRoute --> ProcC --> Disk
    ProcessRoute -->|"Batched Insert"| Postgres

    %% Indexing Flow
    Middleware -->|"3. Push to Vector DB"| PushRoute
    PushRoute --> NLPC
    NLPC -->|"Fetch Chunks (Paged)"| Postgres
    NLPC -->|"embed_text(chunk)"| Embeddings
    NLPC -->|"insert_many(vectors)"| VDBFactory
    Qdrant --> QdrantDB
    PgVector --> Postgres

    %% RAG Answer Flow
    Middleware -->|"4. Ask Question"| AnswerRoute
    AnswerRoute --> NLPC
    NLPC -->|"embed_text(query)"| Embeddings
    NLPC -->|"search_by_vector"| VectorDB
    VectorDB -->|"Top-k Chunks"| NLPC
    NLPC -->|"Assemble Prompt"| TemplateParser
    NLPC -->|"generate_text(full_prompt)"| Embeddings
    Embeddings -->|"Grounded Answer"| AnswerRoute --> User
```

---

## 🗄️ Persistence & Storage Architecture

### 1. Relational Database (PostgreSQL + SQLAlchemy Async + Alembic)
All relational metadata and document chunks are persisted in **PostgreSQL** (`pgvector/pgvector:0.8.7-pg19-trixie`) via SQLAlchemy's `create_async_engine` (`postgresql+asyncpg`), managed with `async_sessionmaker` (`AsyncSession`) and versioned using **Alembic** migrations:

| Table | ORM Schema | Repository Model | Description, Keys & Indexes |
| :--- | :--- | :--- | :--- |
| **`projects`** | `Projects` | `ProjectDataBaseModel` | Project workspace isolation.<br/>• **Keys**: Primary key `project_id` (auto-increment integer), unique `project_uuid`.<br/>• **Relations**: Cascade delete to `assets` and `chunks`, plus `created_at` / `updated_at` timestamps. |
| **`assets`** | `Assets` | `AssetDataBaseModel` | Ingested file assets associated with projects.<br/>• **Keys**: Primary key `asset_id`, unique `asset_uuid`, foreign key `asset_project_id → projects.project_id`.<br/>• **Fields**: `asset_type`, `asset_name`, `asset_size`, `asset_config` (`JSONB`).<br/>• **Indexes**: `ix_asset_project_id`, `ix_asset_type`. |
| **`chunks`** | `Chunks` | `ChunkDataBaseModel` | Chunked documents with order indices and `JSONB` metadata.<br/>• **Keys**: Primary key `chunk_id`, unique `chunk_uuid`, foreign keys `chunk_project_id → projects.project_id` and `chunk_asset_id → assets.asset_id`.<br/>• **Indexes**: `ix_chunk_project_id`, `ix_chunk_asset_id`.<br/>• **Operations**: Batched async insertion (`insert_many_chunks`) and paginated retrieval (`get_project_chunks`). |

### 2. Vector Databases (`QdrantProvider` & `PgVectorProvider`)
Pluggable via `VectorDbProviderFactory` using the unified `VectorDBInterface`. Collection names follow the dimension-aware pattern `collection_{default_vector_size}_{project_id}`:

- **Qdrant (`VECTOR_DB_PROVIDER="qdrant"`)** — `QdrantProvider`:
  - Uses `qdrant-client` with local persistent storage under `assets/database/{VECTOR_DB_PATH}` (default `assets/database/qdrant_db`).
  - Supports `cosine` and `dot` distance metrics.
  - Validates existing collection dimensions and automatically recreates collections on embedding size mismatches, with deterministic UUID/integer point ID formatting.
- **PostgreSQL `pgvector` (`VECTOR_DB_PROVIDER="pgvector"`)** — `PgVectorProvider`:
  - Enables `CREATE EXTENSION IF NOT EXISTS vector` on startup.
  - Dynamically provisions per-collection tables named `pgvector_{collection_name}` (`id`, `text`, `vector(size)`, `chunk_id` FK referencing `chunks.chunk_id`, and `metadata JSONB`).
  - Automatically builds `HNSW` (or `IVFFlat`) vector indexes once row count reaches `VECTOR_DB_PGVEC_INDEX_THRESHOLD` (default `100`).
  - Supports `vector_cosine_ops` (`cosine`) and `vector_l2_ops` (`dot`) operator classes and cosine similarity scoring (`1 - (vector <=> :vector)`).

---

## 🧩 Modular LLM & Prompt Blocks

### LLM & Embedding Providers (`src/blocks/llm_block/`)
Pluggable via `LLMProviderFactory` with unified `LLMInterface`:

- **Google Gemini (`gemini`)** — `GeminiProvider`:
  - Uses the modern Google GenAI SDK (`google-genai`) with `v1beta` options and `GenerateContentConfig` system instructions.
  - Supports text generation (e.g., `gemini-3.5-flash`, `gemini-3.5-flash-lite`) and embeddings (`output_dimensionality` configurable via `EMBEDDING_MODEL_SIZE`).
- **OpenAI (`openai`)** — `OpenAiProvider`:
  - Uses `openai.OpenAI` with optional custom `OPENAI_BASE_URL` support for OpenAI-compatible gateways or local servers.
  - Supports chat completions and embeddings.
- **Cohere (`cohere`)** — `CohereProvider`:
  - Uses `cohere.ClientV2` chat and embed endpoints.
  - Supports multilingual models (e.g., `embed-multilingual-light-v3.0`) with automatic `input_type` handling (`search_document` vs `search_query`) and optional `output_dimension` fallback.

### Localized Prompt Templates (`src/blocks/llm_block/templates/`)
- Managed by `TemplateParser` with `PRIMARY_LANG` and `DEFAULT_LANG` fallback.
- Multi-lingual support for **English** (`locales/en/rag.py`) and **Arabic** (`locales/ar/rag.py`).
- Case-insensitive key lookups and safe variable substitution for `system_prompt`, `documents_prompt`, and `footer_prompt`.

---

## 📊 Observability, Logging & Tracing

- **Centralized Logging (`src/helpers/logger.py`)**:
  - Built on **Loguru**, intercepting standard library, `uvicorn`, `fastapi`, `alembic`, and `sqlalchemy.engine` logs.
  - Writes formatted logs to stdout and rotating/compressed files (`logs/app.log`, default `10 MB` rotation, `14 days` retention, `zip` compression; optional JSON serialization via `LOG_SERIALIZE=true`).
  - `RequestLoggingMiddleware` assigns/propagates `X-Request-ID` correlation headers and logs request method, path, status code, duration, and client IP.
- **Prometheus Metrics (`src/helpers/metrics.py`)**:
  - Instrumented via `prometheus-fastapi-instrumentator`, exposing request count, latency histograms, and `http_requests_inprogress` at `METRICS_PATH` (default `/metrics`).
- **Log Aggregation & Dashboards (`docker/`)**:
  - **Grafana Alloy** tails `logs/app.log`, merges multi-line Python tracebacks, extracts `level` labels and `request_id` structured metadata, and ships them to **Grafana Loki**.
  - **Prometheus** scrapes FastAPI, Qdrant, `postgres-exporter`, and `node-exporter`.
  - **Grafana** comes with a pre-provisioned Loki datasource and a dashboard template at [mini-rag-fastapi-observability.json](file:///d:/GAN_AI/Rag_projects/general-Rag-system-v1/docker/grafana/dashboards/mini-rag-fastapi-observability.json).
- **LLM & RAG Tracing (`src/helpers/tracing.py`)**:
  - Integrated with **Langfuse** (OpenTelemetry-native v3 SDK).
  - Gracefully no-ops when `LANGFUSE_TRACING_ENABLED=false` or API keys are omitted.
  - Captures nested spans for `rag-answer-pipeline`, `rag-retrieve`, `rag-index-chunks`, and per-provider generation/embedding calls with token usage (`input`, `output`, `total`) and latency.

---

## 📂 Project Structure

```text
general-Rag-system-v1/
├── assets/
│   ├── database/                               # Persistent local Qdrant vector storage
│   │   └── qdrant_db/
│   └── files/                                  # Uploaded documents grouped by project_id
│       └── {project_id}/
├── docker/
│   ├── alloy/
│   │   └── config.alloy                        # Grafana Alloy log-tailing & Loki pipeline
│   ├── grafana/
│   │   ├── dashboards/
│   │   │   └── mini-rag-fastapi-observability.json
│   │   └── provisioning/datasources/loki.yml   # Pre-provisioned Loki datasource
│   ├── loki/
│   │   └── loki-config.yml                     # Loki storage & 14-day retention config
│   ├── nginx/
│   │   └── nginx.conf                          # Reverse proxy config for FastAPI
│   ├── prometheus/
│   │   └── prometheus.yml                      # Prometheus scrape template (__METRICS_PATH__)
│   ├── Dockerfile                              # Python 3.13 + uv production image
│   ├── docker-compose.yml                      # Full 10-service app + DB + monitoring stack
│   ├── entrypoint.sh                           # Auto-runs Alembic upgrade before Uvicorn
│   └── README.md                               # Detailed Docker & Compose guide
├── logs/                                       # Rotating application logs (tailed by Alloy)
├── notebooks/                                  # Experimentation notebooks (Docling, paths)
├── src/
│   ├── blocks/
│   │   ├── llm_block/
│   │   │   ├── llm_enum.py                     # Provider, chat role, and document enums
│   │   │   ├── llm_interface.py                # Standardized LLM provider interface
│   │   │   ├── llm_provider_factory.py         # Factory (Gemini, OpenAI, Cohere)
│   │   │   ├── providers/
│   │   │   │   ├── cohere_provider.py
│   │   │   │   ├── gemini_provider.py
│   │   │   │   └── openai_provider.py
│   │   │   └── templates/
│   │   │       ├── template_parser.py
│   │   │       └── locales/
│   │   │           ├── ar/rag.py               # Arabic prompt templates
│   │   │           └── en/rag.py               # English prompt templates
│   │   └── vectordb_block/
│   │       ├── vectordb_enum.py                # Vector DB, distance & pgvector index enums
│   │       ├── vectordb_interface.py           # Standardized vector DB interface
│   │       ├── vectordb_provider_factory.py    # Factory (Qdrant, PgVector)
│   │       └── providers/
│   │           ├── pgvector_provider.py        # PostgreSQL + pgvector implementation
│   │           └── qdrant_provider.py          # Qdrant implementation
│   ├── controllers/
│   │   ├── base_controller.py                  # Path resolution & random token generator
│   │   ├── data_controller.py                  # File MIME/size validation & sanitization
│   │   ├── nlp_controller.py                   # Vector indexing, search & traced RAG pipeline
│   │   ├── process_controller.py               # Document parsing & text splitting
│   │   └── project_controller.py               # Filesystem workspace management
│   ├── helpers/
│   │   ├── config.py                           # Pydantic Settings & environment loader
│   │   ├── get_file_extension.py               # File extension parser helper
│   │   ├── logger.py                           # Loguru setup & X-Request-ID middleware
│   │   ├── metrics.py                          # Prometheus FastAPI instrumentation
│   │   └── tracing.py                          # Langfuse v3 tracing wrappers & lifecycle
│   ├── models/
│   │   ├── asset_data_base_model.py            # Asset repository queries
│   │   ├── base_data_base_model.py             # Base async SQLAlchemy session wrapper
│   │   ├── chunk_data_base_model.py            # Chunk batch insert, delete & pagination
│   │   ├── project_data_base_model.py          # Project repository queries & creation
│   │   ├── db_schemas/rag_data_postgres/
│   │   │   ├── alembic/                        # Migration environment & version scripts
│   │   │   ├── schemas/                        # SQLAlchemy ORM & Pydantic schemas
│   │   │   ├── alembic_example.ini             # Alembic config template
│   │   │   └── README.md                       # Alembic quickstart
│   │   └── enums/                              # Core system enums
│   └── routes/
│       ├── base_router.py                      # Root metadata routes (/api/v1)
│       ├── data_router.py                      # Ingestion & processing routes (/api/v1/data)
│       ├── nlp_router.py                       # Indexing, search & RAG routes (/api/v1/nlp)
│       └── schemas/                            # Pydantic request schemas
├── .env.example                                # Environment variable template
├── main.py                                     # FastAPI entrypoint & lifespan management
├── pyproject.toml                              # Dependencies & build config
├── uv.lock                                     # Locked uv dependency graph
└── README.md                                   # Project documentation
```

---

## 🛠️ Setup & Running Instructions

### Prerequisites

- **Python**: `>= 3.13` (for local development)
- **Package Manager**: [uv](https://github.com/astral-sh/uv)
- **Docker & Docker Compose v2**: For containerized deployment, PostgreSQL (`pgvector`), Qdrant, and monitoring

### 1. Configure Environment Variables

Clone the repository and create `.env` from `.env.example`:

```bash
git clone <repo-url>
cd general-Rag-system-v1
cp .env.example .env
```
*(PowerShell: `Copy-Item .env.example .env`)*

Update `.env` with your credentials and preferences:

```env
APP_NAME="mini-RAG"
APP_VERSION="0.1"

FILE_ALLOWED_TYPES=["text/plain", "application/pdf"]
FILE_MAX_SIZE=10 # MB
FILE_DEFAULT_CHUNK_SIZE=512000 # 512 KB

# PostgreSQL Credentials
POSTGRES_USERNAME="postgres"
POSTGRES_PASSWORD="your-postgres-password"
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

# Vector DB Config ("qdrant" | "pgvector")
VECTOR_DB_PROVIDER_LITERAL=["qdrant", "pgvector"]
VECTOR_DB_PROVIDER="qdrant"
VECTOR_DB_PATH="qdrant_db"
VECTOR_DB_DISTANCE_METHOD="cosine" # "cosine" | "dot"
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
LANGFUSE_TRACING_ENABLED=true
LANGFUSE_PUBLIC_KEY=""
LANGFUSE_SECRET_KEY=""
LANGFUSE_BASE_URL="http://localhost:3001"
```

> **Note:** Keep `POSTGRES_HOST="localhost"` and `POSTGRES_PORT=5433` in `.env` for local runs. Docker Compose automatically overrides `POSTGRES_HOST=pgvector`, `POSTGRES_PORT=5432`, and `LANGFUSE_BASE_URL=${LANGFUSE_DOCKER_BASE_URL:-http://host.docker.internal:3001}` inside the `fastapi` container.

---

### Option A: Run Full Stack with Docker Compose (Recommended)

The Docker stack launches 10 services: `nginx`, `fastapi`, `pgvector`, `qdrant`, `prometheus`, `grafana`, `loki`, `alloy`, `node-exporter`, and `postgres-exporter`. Alembic migrations run automatically on `fastapi` container startup via [entrypoint.sh](file:///d:/GAN_AI/Rag_projects/general-Rag-system-v1/docker/entrypoint.sh).

1. **Ensure `alembic.ini` exists** (if you haven't created it yet; it is gitignored and copied into `/app/src/` by Docker):
   ```bash
   cp src/models/db_schemas/rag_data_postgres/alembic_example.ini src/models/db_schemas/rag_data_postgres/alembic.ini
   ```
   *(PowerShell: `Copy-Item src/models/db_schemas/rag_data_postgres/alembic_example.ini src/models/db_schemas/rag_data_postgres/alembic.ini`)*

2. **Build and start all containers**:
   ```bash
   docker compose --env-file .env -f docker/docker-compose.yml up -d --build
   ```

3. **Verify services and access UIs**:

   | Service | URL |
   | :--- | :--- |
   | FastAPI (via Nginx) | `http://localhost/` |
   | FastAPI Direct & Swagger UI | `http://localhost:8000/docs` (or `http://localhost/docs`) |
   | Prometheus Metrics Endpoint | `http://localhost:8000/metrics` |
   | Qdrant Dashboard | `http://localhost:6333/dashboard` |
   | Prometheus UI | `http://localhost:9090` |
   | Grafana UI | `http://localhost:3000` |
   | Loki API | `http://localhost:3100` |
   | Grafana Alloy UI | `http://localhost:12345` |

4. **Useful Docker commands**:
   ```bash
   # Check container health
   docker compose --env-file .env -f docker/docker-compose.yml ps

   # Follow FastAPI logs
   docker compose --env-file .env -f docker/docker-compose.yml logs -f fastapi

   # Stop containers (keep persistent volumes)
   docker compose --env-file .env -f docker/docker-compose.yml down
   ```

See [docker/README.md](file:///d:/GAN_AI/Rag_projects/general-Rag-system-v1/docker/README.md) for full Docker, Nginx, and troubleshooting instructions.

---

### Option B: Run Locally with `uv`

1. **Start PostgreSQL (`pgvector`)**:
   ```bash
   docker compose --env-file .env -f docker/docker-compose.yml up -d pgvector
   ```

2. **Install dependencies**:
   ```bash
   uv sync
   ```

3. **Initialize Alembic configuration and apply migrations**:
   `alembic/env.py` automatically builds the PostgreSQL URL from `.env` via `get_settings()`, so you only need `alembic.ini` present:
   ```bash
   cp src/models/db_schemas/rag_data_postgres/alembic_example.ini src/models/db_schemas/rag_data_postgres/alembic.ini
   uv run alembic -c src/models/db_schemas/rag_data_postgres/alembic.ini upgrade head
   ```

4. **Start the FastAPI development server**:
   ```bash
   uv run uvicorn main:app --reload --port 8010
   ```
   Interactive OpenAPI documentation will be available at `http://127.0.0.1:8010/docs`.

---

## 📡 API Reference

### 1. App Metadata
- **Endpoint**: `GET /api/v1/`
- **Response**:
  ```json
  {
    "APP_NAME": "mini-RAG",
    "APP_VERSION": "0.1"
  }
  ```

---

### 2. Upload Document
- **Endpoint**: `POST /api/v1/data/upload/{project_id}`
- **Description**: Validates MIME type and size, streams the file to `assets/files/{project_id}/`, auto-creates the project if needed, and registers the asset in PostgreSQL.
- **Parameters**:
  - `project_id` (path): Integer project identifier.
  - `file` (form-data): File to upload (`.pdf` or `.txt`).
- **Response**:
  ```json
  {
    "signal": "file_validate_successfully",
    "file_id": "VS7O0jT0LF_sample_document.pdf"
  }
  ```

---

### 3. Process & Chunk Documents
- **Endpoint**: `POST /api/v1/data/process/{project_id}`
- **Description**: Loads `.txt` (`TextLoader`) or `.pdf` (`PyMuPDFLoader`) files, splits text into chunks, and batch-inserts chunk records into PostgreSQL. Setting `do_reset: true` deletes existing project chunks and resets the vector collection.
- **Request Body** (`application/json`):
  ```json
  {
    "file_id": "VS7O0jT0LF_sample_document.pdf",
    "chunk_size": 100,
    "overlap_size": 20,
    "do_reset": false
  }
  ```
  *(Omit `file_id` or set to `null` to process all uploaded files in the project.)*
- **Response**:
  ```json
  {
    "signal": "processing_success",
    "inserted_chunks": 42,
    "files_processed": 1
  }
  ```

---

### 4. Index Chunks into Vector Database
- **Endpoint**: `POST /api/v1/nlp/index/push/{project_id}`
- **Description**: Reads project chunks from PostgreSQL in pages of 50, generates dense embeddings via `EMBEDDING_PROVIDER`, and upserts vectors into the configured `VECTOR_DB_PROVIDER` (`qdrant` or `pgvector`).
- **Request Body** (`application/json`):
  ```json
  {
    "do_reset": false
  }
  ```
- **Response**:
  ```json
  {
    "message": "Project indexed successfully",
    "inserted_chunks_count": 42
  }
  ```

---

### 5. Vector Index Information
- **Endpoint**: `GET /api/v1/nlp/index/info/{project_id}`
- **Description**: Returns vector collection metadata (`Qdrant` collection stats or `pgvector` table name & `record_count`).
- **Response** (`qdrant` example):
  ```json
  {
    "message": "Project index info",
    "index_info": {
      "status": "green",
      "points_count": 42,
      "segments_count": 2
    }
  }
  ```

---

### 6. Semantic Similarity Search
- **Endpoint**: `POST /api/v1/nlp/index/search/{project_id}`
- **Description**: Embeds the query and retrieves the `top_k` most similar chunks from the configured vector database.
- **Request Body** (`application/json`):
  ```json
  {
    "query": "What are the security principles?",
    "top_k": 3
  }
  ```
- **Response**:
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

---

### 7. RAG Question Answering
- **Endpoint**: `POST /api/v1/nlp/index/answer/{project_id}`
- **Description**: Executes the traced RAG pipeline: retrieves top-k chunks, formats localized prompt templates (`en` or `ar`), and generates a context-grounded answer via `GENERATION_PROVIDER`.
- **Request Body** (`application/json`):
  ```json
  {
    "query": "Summarize the applicant's experience in artificial intelligence.",
    "top_k": 5
  }
  ```
- **Response**:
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

---

## 🔮 Pipeline Roadmap

- [x] Data ingestion, file validation, and name sanitization
- [x] Project workspace multi-tenancy (`assets/files/{project_id}`)
- [x] Document text extraction (`.pdf` via `PyMuPDFLoader`, `.txt` via `TextLoader`) and chunking
- [x] PostgreSQL (`pgvector`) persistence with async **SQLAlchemy 2.x** (`asyncpg`) and **Alembic** migrations
- [x] Multi-provider LLM & dense embedding support (**Google Gemini**, **OpenAI** with custom base URL, **Cohere**)
- [x] Dual Vector DB backends: **Qdrant** and **pgvector** (with automatic HNSW/IVFFlat indexing)
- [x] Multi-language prompt template localization (**English** & **Arabic**)
- [x] End-to-end RAG retrieval, context assembly, and LLM answer generation
- [x] Production Dockerization with **Nginx** reverse proxy & automated Alembic entrypoint
- [x] Full observability stack (**Loguru** + **Alloy** + **Loki**, **Prometheus**, **Grafana**, **Langfuse** tracing)
- [ ] Hybrid search (Dense vector + BM25 sparse keyword search)
- [ ] Reranking layer (Cohere Rerank / Cross-Encoder)


uv run --no-sync uvicorn main:app --reload --reload-dir src

celery -A celery_app worker -Q default,file_processing_queue,data_indexing_queue --loglevel=info