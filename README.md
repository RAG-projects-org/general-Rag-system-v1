# mini-rag

A modular, production-ready Retrieval-Augmented Generation (RAG) backend built with **FastAPI**, **Python 3.13+**, **LangChain**, **PostgreSQL (`pgvector`)**, **SQLAlchemy (Async)**, **Alembic**, and **Qdrant**. Supports pluggable LLM and embedding providers (**Google Gemini**, **OpenAI**, **Cohere**) with localized prompt engineering (**English** and **Arabic**).

---

## 🏗️ Architecture & System Flow

`mini-rag` provides an end-to-end RAG pipeline spanning document ingestion, chunking, relational persistence in PostgreSQL, dense vector embedding, similarity search in Qdrant, localized prompt assembly, and context-grounded LLM response synthesis.

### System Flow Diagram

```mermaid
flowchart TD
    subgraph Client ["Client Layer"]
        User["Client / API Consumer"]
    end

    subgraph API ["FastAPI Web Layer"]
        Lifespan["Lifespan Context<br/>SQLAlchemy AsyncEngine (PostgreSQL) & Qdrant Connect"]
        BaseRoute["GET /api/v1/<br/>(App Metadata)"]
        UploadRoute["POST /api/v1/data/upload/{project_id}<br/>(File Ingestion & Asset Registration)"]
        ProcessRoute["POST /api/v1/data/process/{project_id}<br/>(Text Extraction & Chunking)"]
        PushRoute["POST /api/v1/nlp/index/push/{project_id}<br/>(Embedding Generation & Vector Indexing)"]
        InfoRoute["GET /api/v1/nlp/index/info/{project_id}<br/>(Collection Statistics & Vectors Count)"]
        SearchRoute["POST /api/v1/nlp/index/search/{project_id}<br/>(Vector Similarity Search)"]
        AnswerRoute["POST /api/v1/nlp/index/answer/{project_id}<br/>(Full RAG Context-Grounded Answer)"]
    end

    subgraph Controllers ["Controller Layer"]
        PC["ProjectController<br/>Workspace Paths"]
        DC["DataController<br/>MIME & Size Validation"]
        ProcC["ProcessController<br/>TextLoader / PyMuPDFLoader & Splitter"]
        NLPC["NLPController<br/>Orchestrates Embedding, Search & Generation"]
    end

    subgraph Blocks ["Pluggable Blocks"]
        subgraph Embeddings ["Embedding & LLM Block"]
            LLMFactory["LLMProviderFactory"]
            Gemini["GeminiProvider (GenAI SDK)"]
            OpenAI["OpenAiProvider"]
            Cohere["CohereProvider (ClientV2)"]
            TemplateParser["TemplateParser<br/>(locales/en & locales/ar)"]
        end

        subgraph VectorDB ["Vector Database Block"]
            VDBFactory["VectorDbProviderFactory"]
            Qdrant["QdrantProvider<br/>(Local Embedded / Server)"]
        end
    end

    subgraph Persistence ["Persistence Layer"]
        Disk[("Local Filesystem<br/>assets/files/{project_id}/")]
        Postgres[("PostgreSQL (pgvector)<br/>projects | assets | chunks")]
        QdrantDB[("Qdrant Storage<br/>assets/database/qdrant_db/")]
    end

    %% Lifecycle
    Lifespan -->|"Manage Async Pool"| Postgres
    Lifespan -->|"Connect & Disconnect"| Qdrant

    %% Ingestion Flow
    User -->|"1. Upload File"| UploadRoute
    UploadRoute --> DC --> PC --> Disk
    UploadRoute --> Postgres

    %% Processing Flow
    User -->|"2. Process Chunks"| ProcessRoute
    ProcessRoute --> ProcC --> Disk
    ProcessRoute -->|"Batched Insert"| Postgres

    %% Indexing Flow
    User -->|"3. Push to Vector DB"| PushRoute
    PushRoute --> NLPC
    NLPC -->|"Fetch Chunks (Paged)"| Postgres
    NLPC -->|"embed_text(chunk)"| Embeddings
    NLPC -->|"insert_many(vectors)"| Qdrant --> QdrantDB

    %% RAG Answer Flow
    User -->|"4. Ask Question"| AnswerRoute
    AnswerRoute --> NLPC
    NLPC -->|"embed_text(query)"| Embeddings
    NLPC -->|"search_by_vector"| Qdrant
    Qdrant -->|"Top-k Chunks"| NLPC
    NLPC -->|"Assemble Prompt"| TemplateParser
    NLPC -->|"generate_text(full_prompt)"| Embeddings
    Embeddings -->|"Grounded Answer"| AnswerRoute --> User
```

---

## 🗄️ Persistence & Storage Architecture

### 1. Relational Database (PostgreSQL + SQLAlchemy Async + Alembic)
All relational metadata and document chunks are persisted in **PostgreSQL** (`pgvector` image) via SQLAlchemy's `create_async_engine` (`postgresql+asyncpg`), managed with `async_sessionmaker` (`AsyncSession`) and versioned using **Alembic** migrations:

| Table | ORM Schema | Repository Model | Description, Keys & Indexes |
| :--- | :--- | :--- | :--- |
| **`projects`** | `Projects` | `ProjectDataBaseModel` | Project workspace isolation.<br/>• **Keys**: Primary key `project_id` (auto-increment integer), unique `project_uuid`.<br/>• **Relations**: Cascade delete to `assets` and `chunks`, plus `created_at` / `updated_at` timestamps. |
| **`assets`** | `Assets` | `AssetDataBaseModel` | Ingested file assets associated with projects.<br/>• **Keys**: Primary key `asset_id`, unique `asset_uuid`, foreign key `asset_project_id → projects.project_id`.<br/>• **Fields**: `asset_type`, `asset_name`, `asset_size`, `asset_config` (`JSONB`).<br/>• **Indexes**: `ix_asset_project_id`, `ix_asset_type`. |
| **`chunks`** | `Chunks` | `ChunkDataBaseModel` | Chunked documents with order indices and `JSONB` metadata.<br/>• **Keys**: Primary key `chunk_id`, unique `chunk_uuid`, foreign keys `chunk_project_id → projects.project_id` and `chunk_asset_id → assets.asset_id`.<br/>• **Indexes**: `ix_chunk_project_id`, `ix_chunk_asset_id`.<br/>• **Operations**: Batched async insertion (`insert_many_chunks`) and paginated retrieval (`get_project_chunks`). |

### 2. Vector Database (Qdrant)
Dense vector representations are stored and queried using **Qdrant**:
- **Storage**: Local persistent storage (`assets/database/qdrant_db`) or remote server.
- **Distance Metrics**: Cosine Similarity (`cosine`) or Dot Product (`dot`).
- **Dynamic Collection Management**: Automatic dimension validation, recreation upon embedding size mismatch, deterministic point ID formatting (supporting integer PostgreSQL `chunk_id`s and UUIDs), and project-scoped collection naming (`collection_{project_id}`).
- **pgvector Ready**: The Docker Compose stack runs `pgvector/pgvector` to enable future PostgreSQL-native vector storage alongside Qdrant.

---

## 🧩 Modular LLM & Vector DB Blocks

### LLM & Embedding Providers (`src/blocks/llm_block/`)
Pluggable via `LLMProviderFactory` with unified `LLMInterface`:

- **Google Gemini** (`GeminiProvider`):
  - Uses the modern Google GenAI SDK (`google.genai`).
  - Supports `v1beta` endpoint for system instructions (`types.GenerateContentConfig`).
  - Text generation (`gemini-2.5-flash`, `gemini-3.5-flash-lite`, etc.) and embeddings (`gemini-embedding-001`, `gemini-embedding-2`).
- **OpenAI** (`OpenAiProvider`):
  - Uses `openai.OpenAI` with optional custom `OPENAI_BASE_URL` support (for OpenAI-compatible gateways/providers).
  - Supports models such as `gpt-4o-mini`, `gpt-4o`, and `text-embedding-3-small`.
- **Cohere** (`CohereProvider`):
  - Uses `cohere.ClientV2` chat and embed endpoints.
  - Supports `embed-multilingual-light-v3.0`, `embed-v5.0-fast`, and multilingual embedding models with specific `input_type` optimization (`search_document` vs `search_query`).

### Localized Prompt Templates (`src/blocks/llm_block/templates/`)
- Dynamic language localization managed by `TemplateParser`.
- Multi-lingual support for both **English** (`locales/en/rag.py`) and **Arabic** (`locales/ar/rag.py`).
- Automatic fallback mechanisms, case-insensitive key lookups, and safe variable substitution.

---

## 📂 Project Structure

```text
mini-rag/
├── assets/
│   ├── database/                           # Persistent vector database storage
│   │   └── qdrant_db/
│   └── files/                              # Uploaded documents grouped by project_id
│       └── {project_id}/
├── docker/
│   └── docker-compose.yml                  # Containerized PostgreSQL (pgvector) & MongoDB services
├── src/
│   ├── blocks/                             # Pluggable modular components
│   │   ├── llm_block/
│   │   │   ├── llm_enum.py                 # Provider, chat role, and document enums
│   │   │   ├── llm_interface.py            # Standardized LLM provider interface
│   │   │   ├── llm_provider_factory.py     # Provider factory (Gemini, OpenAI, Cohere)
│   │   │   ├── providers/                  # Concrete LLM/embedding implementations
│   │   │   │   ├── cohere_provider.py
│   │   │   │   ├── gemini_provider.py
│   │   │   │   └── openai_provider.py
│   │   │   └── templates/                  # Prompt template parser & localized templates
│   │   │       ├── template_parser.py
│   │   │       └── locales/
│   │   │           ├── ar/                 # Arabic prompts (rag.py)
│   │   │           └── en/                 # English prompts (rag.py)
│   │   └── vectordb_block/
│   │       ├── vectordb_enum.py            # Vector DB and distance metric enums
│   │       ├── vectordb_interface.py       # Standardized vector DB interface
│   │       ├── vectordb_provider_factory.py # Vector DB factory
│   │       └── providers/
│   │           └── qdrant_provider.py      # Qdrant implementation
│   ├── controllers/                        # Business logic orchestration
│   │   ├── base_controller.py              # Path resolution & token generator
│   │   ├── data_controller.py              # File validation, MIME check & cleaning
│   │   ├── nlp_controller.py               # Vector indexing, search & RAG generation
│   │   ├── process_controller.py           # Document parsing & text splitting
│   │   └── project_controller.py           # Filesystem workspace management
│   ├── helpers/                            # Configuration and utilities
│   │   ├── config.py                       # Pydantic Settings & environment loader
│   │   └── get_file_extension.py           # File extension parser helper
│   ├── models/                             # Async PostgreSQL repositories & ORM schemas
│   │   ├── asset_data_base_model.py        # Asset repository queries
│   │   ├── base_data_base_model.py         # Base async SQLAlchemy session wrapper
│   │   ├── chunk_data_base_model.py        # Chunk batch insert, delete & pagination
│   │   ├── project_data_base_model.py      # Project repository queries & creation
│   │   ├── db_schemas/
│   │   │   └── rag_data_postgres/          # PostgreSQL SQLAlchemy & Alembic package
│   │   │       ├── README.md               # Alembic migration quickstart
│   │   │       ├── alembic_example.ini     # Alembic configuration template
│   │   │       ├── alembic/                # Migration environment & version scripts
│   │   │       │   ├── env.py
│   │   │       │   └── versions/
│   │   │       └── schemas/                # SQLAlchemy ORM & Pydantic schemas
│   │   │           ├── rag_data_base_schema.py
│   │   │           ├── rag_data_project_schema.py
│   │   │           ├── rag_data_asset_schema.py
│   │   │           └── rag_data_chunks_schema.py
│   │   └── enums/                          # Core system enums
│   └── routes/                             # FastAPI endpoint definitions
│       ├── base_router.py                  # Root metadata routes (/api/v1)
│       ├── data_router.py                  # Ingestion & processing routes (/api/v1/data)
│       ├── nlp_router.py                   # Vector indexing, search & RAG routes (/api/v1/nlp)
│       └── schemas/
│           ├── data_route_schema.py        # Data route request schemas
│           └── nlp_route_schema.py         # NLP route request schemas (Push, Search)
├── .env.example                            # Environment variable template
├── main.py                                 # Application entrypoint & lifespan management
├── pyproject.toml                          # Project dependencies and configuration
└── README.md                               # Project documentation
```

---

## 🚀 Key Features

- **End-to-End RAG Pipeline**: Ingests files, parses text, splits into chunks, computes dense embeddings, indexes into Qdrant, and generates context-grounded answers.
- **Multi-Tenant Isolation**: Uploads, relational records, chunks, and vector collections are strictly scoped to integer `project_id` namespaces.
- **PostgreSQL + Alembic Persistence**: Fully asynchronous SQLAlchemy 2.x data access layer (`asyncpg`) with `JSONB` metadata storage, relational integrity, cascade deletes, and versioned Alembic migrations.
- **Pluggable Architecture**: Switch between **Google Gemini**, **OpenAI** (including custom OpenAI-compatible endpoints), or **Cohere** for both text generation and vector embeddings without changing application code.
- **Multilingual Localization**: System instructions, document wrappers, and answer footers available in **English** and **Arabic**.
- **Non-blocking Streaming Uploads**: Memory-efficient file saving using `aiofiles` chunk streaming.
- **Automated Content Extraction**: Document parsing supporting `.txt` via LangChain `TextLoader` and `.pdf` via `PyMuPDFLoader`.
- **Configurable Text Chunking**: Recursive character text splitting (`chunk_size`, `overlap_size`) with metadata preservation.
- **Managed Lifecycle**: Lifespan-managed PostgreSQL connection pooling and Qdrant client connections with automatic startup checks and graceful disposal.

---

## 🛠️ Requirements & Setup

### Prerequisites

- **Python**: `>= 3.13`
- **Docker & Docker Compose**: For PostgreSQL (`pgvector`) service
- **Package Manager**: [uv](https://github.com/astral-sh/uv) (recommended) or `pip`

### Step-by-Step Installation

1. **Clone the repository**:
   ```bash
   git clone <repo-url>
   cd mini-rag
   ```

2. **Configure environment variables**:
   Create a `.env` file based on `.env.example`:
   ```bash
   cp .env.example .env
   ```

   Key configuration fields:
   ```env
   APP_NAME="mini-RAG"
   APP_VERSION="0.1"

   FILE_ALLOWED_TYPES=["text/plain", "application/pdf"]
   FILE_MAX_SIZE=10
   FILE_DEFAULT_CHUNK_SIZE=512000

   # PostgreSQL Credentials
   POSTGRES_USERNAME="postgres"
   POSTGRES_PASSWORD="your-postgres-password"
   POSTGRES_HOST="localhost"
   POSTGRES_PORT=5433
   POSTGRES_MAIN_DB="rag_data_postgres"

   # LLM & Embedding Providers ("gemini" | "openai" | "cohere")
   GENERATION_PROVIDER="gemini"
   EMBEDDING_PROVIDER="cohere"

   # API Keys
   OPENAI_API_KEY=""
   OPENAI_BASE_URL=""
   GEMINI_API_KEY="your-gemini-api-key"
   COHERE_API_KEY="your-cohere-api-key"

   # Models & Dimensions
   GENERATION_MODEL_ID_LITERAL=["gpt-4o-mini", "gpt-4o"]
   GENERATION_MODEL_ID="gpt-4o-mini"
   EMBEDDING_MODEL_ID="embed-multilingual-light-v3.0"
   EMBEDDING_MODEL_SIZE=384

   INPUT_DAFAULT_MAX_CHARACTERS=32000
   GENERATION_DAFAULT_MAX_TOKENS=200
   GENERATION_DAFAULT_TEMPERATURE=0.1

   # Vector DB Config
   VECTOR_DB_PROVIDER="qdrant"
   VECTOR_DB_PATH="qdrant_db"
   VECTOR_DB_DISTANCE_METHOD="cosine"

   # Prompt Templates Localization ("en" | "ar")
   DEFAULT_LANG="en"
   PRIMARY_LANG="en"
   ```

3. **Start the PostgreSQL (`pgvector`) container**:
   ```bash
   docker compose -f docker/docker-compose.yml --env-file .env up -d pgvector
   ```
   Ensure the target database (`rag_data_postgres`) exists in PostgreSQL before running migrations (note: `docker/docker-compose.yml` maps host port `${PGVECTOR_PORT:-5433}:5432`).

4. **Install project dependencies**:
   ```bash
   uv sync
   ```

5. **Run Alembic database migrations**:
   ```bash
   cd src/models/db_schemas/rag_data_postgres
   cp alembic_example.ini alembic.ini
   ```
   Update `sqlalchemy.url` in `alembic.ini` with your PostgreSQL credentials (e.g., `postgresql+psycopg://postgres:<password>@localhost:5433/rag_data_postgres`), then apply migrations:
   ```bash
   uv run alembic upgrade head
   cd ../../../..
   ```

6. **Run the FastAPI application**:
   ```bash
   uv run uvicorn main:app --reload --port 8010
   ```
   Interactive OpenAPI documentation is accessible at `http://127.0.0.1:8010/docs`.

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
- **Description**: Validates and saves uploaded document under `assets/files/{project_id}/`, creating/retrieving the project and registering the asset in PostgreSQL.
- **Parameters**:
  - `project_id` (path): Integer project identifier (auto-created if it does not exist).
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
- **Description**: Extracts content from project documents, splits into overlapping chunks, and batch inserts chunks into PostgreSQL.
- **Request Body** (`application/json`):
  ```json
  {
    "file_id": "VS7O0jT0LF_sample_document.pdf",
    "chunk_size": 100,
    "overlap_size": 20,
    "do_reset": false
  }
  ```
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
- **Description**: Generates dense vector embeddings for all project chunks stored in PostgreSQL and indexes them into the project's Qdrant vector collection.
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
- **Description**: Returns Qdrant collection metadata, including points count and vector configuration.
- **Response**:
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
- **Description**: Embeds the query and retrieves the top-k most similar document chunks from Qdrant.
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
- **Description**: Executes the complete RAG loop: performs vector search for query context, formats localized prompt templates, and generates an accurate, hallucination-free answer with the configured LLM.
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
    "query_results": "Based on the provided documents, Abdelrahman Mohamed has focused primarily on AI, LLM technologies, and AI engineering...",
    "full_prompt": "## Document No: 1\n### Content: ...\n\nBased only on the above documents, please generate an answer for the user.\n## Question:\nSummarize the applicant's experience in artificial intelligence.\n\n## Answer:",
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
- [x] Document text extraction (`.pdf` via PyMuPDFLoader, `.txt` via TextLoader)
- [x] Document chunking & text splitting (`RecursiveCharacterTextSplitter`)
- [x] Migration from MongoDB to **PostgreSQL (`pgvector`)** with async **SQLAlchemy 2.x** (`asyncpg`)
- [x] Relational ORM schemas (`projects`, `assets`, `chunks`) with `JSONB` metadata & **Alembic** migrations
- [x] Docker Compose `pgvector` service with environment binding
- [x] Multi-provider LLM & dense embedding support (**Google Gemini**, **OpenAI** with custom base URL, **Cohere**)
- [x] Vector database indexing, collection lifecycle, and similarity search (**Qdrant**)
- [x] Multi-language prompt template localization (**English** & **Arabic**)
- [x] End-to-end RAG retrieval, context assembly, and LLM answer generation
- [ ] `pgvector` vector database provider implementation
- [ ] Hybrid search (Dense vector + BM25 sparse keyword search)
- [ ] Reranking layer (Cohere Rerank / Cross-Encoder)
