# mini-rag

A lightweight, modular Retrieval-Augmented Generation (RAG) backend built with **FastAPI**, **Python 3.13+**, **LangChain**, and **MongoDB**.

---

## 🏗️ Architecture & Project Flow (Current State)

The project currently implements the **Data Ingestion, Asset Management, Document Processing, and Asynchronous Database Persistence** foundation of the RAG pipeline. It handles file upload, validation, sanitization, project workspace isolation, asynchronous chunked storage, document text extraction (PDF / TXT), text chunking with metadata preservation, and batch storage of project metadata, asset records, and chunked documents in MongoDB.

### System Flow Diagram

```mermaid
flowchart TD
    subgraph Client ["Client Layer"]
        User["Client / API Consumer"]
    end

    subgraph API ["FastAPI Web Layer"]
        Lifespan["Lifespan Context<br/>AsyncMongoClient Connection & Ping"]
        BaseRoute["GET /api/v1/<br/>(App Metadata)"]
        UploadRoute["POST /api/v1/data/upload/{project_id}<br/>(File Ingestion & Asset Registration)"]
        ProcessRoute["POST /api/v1/data/process/{project_id}<br/>(Content Extraction, Chunking & Persistence)"]
    end

    subgraph Configuration ["Configuration & Enums"]
        Settings["Settings (.env)<br/>App, File Limits, MongoDB Credentials"]
        Signals["ResponseSignal Enum<br/>Standardized Status Signals"]
        Enums["Enums<br/>AssetTypeEnum, DataBaseEnum, ProcessingEnum"]
    end

    subgraph Controllers ["Controller Layer"]
        BC["BaseController<br/>Path Resolution & Random Token Generator"]
        PC["ProjectController<br/>Manage Local Project Directories"]
        DC["DataController<br/>Validate MIME, Size & Clean File Names"]
        ProcC["ProcessController<br/>Loaders & RecursiveCharacterTextSplitter"]
    end

    subgraph DatabaseLayer ["MongoDB Database Layer"]
        ProjModel["ProjectDataBaseModel<br/>(projects collection)"]
        AssetModel["AssetDataBaseModel<br/>(assets collection)"]
        ChunkModel["ChunkDataBaseModel<br/>(chunks collection & bulk_write)"]
    end

    subgraph Storage ["Storage Layer"]
        Disk[("Local Filesystem<br/>assets/files/{project_id}/")]
        Mongo[("MongoDB<br/>projects | assets | chunks")]
    end

    %% Lifecycle
    Lifespan -->|"Manage Connection"| Mongo

    %% Base Route Flow
    User -->|"GET /api/v1/"| BaseRoute
    BaseRoute -.->|"Read Settings"| Settings
    BaseRoute -->|"200 OK (App Info)"| User

    %% Upload Flow
    User -->|"1. Upload File"| UploadRoute
    UploadRoute -->|"2. Get or Create Project"| ProjModel
    ProjModel -->|"Query / Insert"| Mongo
    UploadRoute -->|"3. Validate File & Size"| DC
    DC -.->|"Check Limits"| Settings
    DC -->|"4. Resolve Unique Path"| PC
    PC -->|"Inherits"| BC
    UploadRoute -->|"5. Stream File Bytes (aiofiles)"| Disk
    UploadRoute -->|"6. Create Asset Record"| AssetModel
    AssetModel -->|"Insert Asset Schema"| Mongo
    UploadRoute -->|"7. Return file_id & Signal"| User

    %% Process Flow
    User -->|"1. Process Request (file_id, chunk_size, overlap, do_reset)"| ProcessRoute
    ProcessRoute -->|"2. Verify Project & Fetch Assets"| ProjModel
    ProcessRoute -->|"Fetch Targeted or All Project Assets"| AssetModel
    ProcessRoute -->|"Optional: Purge Chunks if do_reset=true"| ChunkModel
    ProcessRoute -->|"3. Extract Content (TextLoader / PyMuPDFLoader)"| ProcC
    ProcC -->|"Read File"| Disk
    ProcC -->|"4. Split into Text Chunks"| ProcC
    ProcessRoute -->|"5. Batch Insert DataChunkSchema (bulk_write)"| ChunkModel
    ChunkModel -->|"Insert Chunks"| Mongo
    ProcessRoute -->|"6. Return inserted_chunks & processed count"| User
```

---

## 🗄️ Database Architecture (MongoDB)

The data persistence layer is powered by **MongoDB** using `AsyncMongoClient` from PyMongo and validated via **Pydantic schemas**:

| Collection | Schema Model | DB Controller | Description & Indexes |
| :--- | :--- | :--- | :--- |
| **`projects`** | `ProjectSchema` | `ProjectDataBaseModel` | Stores workspace isolation projects.<br/>• **Index**: Unique index on `project_id`. |
| **`assets`** | `AssetSchema` | `AssetDataBaseModel` | Tracks ingested files and data assets associated with a project.<br/>• **Index**: Non-unique on `asset_project_id`<br/>• **Compound Index**: Unique on `(asset_project_id, asset_name)`. |
| **`chunks`** | `DataChunkSchema` | `ChunkDataBaseModel` | Stores text chunks along with metadata, order, project ID, and asset ID.<br/>• **Index**: Non-unique on `chunk_project_id`.<br/>• **Batching**: Inserted asynchronously via `bulk_write` with configurable batch sizes. |

---

## 📂 Project Structure

```text
mini-rag/
├── assets/
│   └── files/                      # Uploaded files segregated by project_id
│       └── {project_id}/
├── docker/
│   ├── docker-compose.yml          # Containerized MongoDB deployment
│   └── mongodb/                    # MongoDB volume storage (local)
├── notebooks/                      # Exploratory notebooks
│   ├── 01_get_path.ipynb
│   └── 02_try_doclingWithLangchain.ipynb
├── src/
│   ├── controllers/                # Business logic layer
│   │   ├── base_controller.py      # Base controller & path/utility methods
│   │   ├── data_controller.py      # File validation, cleaning, and naming
│   │   ├── process_controller.py   # Document loading & text splitting
│   │   └── project_controller.py   # Project directory path management
│   ├── helpers/                    # Configuration and utilities
│   │   ├── config.py               # Pydantic Settings & environment loader
│   │   └── get_file_extension.py   # File extension parser helper
│   ├── models/                     # Database access layer and schemas
│   │   ├── asset_data_base_model.py   # Asset collection queries & indexes
│   │   ├── base_data_base_model.py    # Base MongoDB model wrapper
│   │   ├── chunk_data_base_model.py   # Chunk bulk write & deletion model
│   │   ├── project_data_base_model.py # Project queries & pagination
│   │   ├── db_schemas/             # Pydantic BSON/Document schemas
│   │   │   ├── asset_schema.py        # Asset schema
│   │   │   ├── data_chunks_schema.py  # Data chunk schema
│   │   │   └── project_schema.py      # Project schema
│   │   └── enums/                  # System enums
│   │       ├── asset_type_enum.py     # Supported asset types (file, database, api...)
│   │       ├── data_base_enum.py      # MongoDB collection names
│   │       ├── processing_enum.py     # Supported file extensions (.txt, .pdf)
│   │       └── response_enum.py       # Standardized response signals
│   └── routes/                     # FastAPI routing layer
│       ├── base_router.py          # Root & metadata routes (/api/v1)
│       ├── data_router.py          # Ingestion & processing routes (/api/v1/data)
│       └── schemas/
│           └── data_route_schema.py# Request schemas (ProcessRequest)
├── .env.example                    # Environment variable template
├── .gitignore
├── main.py                         # Application entrypoint & MongoDB lifespan
├── pyproject.toml                  # Project packaging and dependencies
└── README.md                       # Project documentation
```

---

## 🚀 Key Features

- **Modular Architecture**: Clean separation between routing, controllers, configuration, and database models following SOLID principles.
- **Multi-Tenant Isolation**: Uploads and chunks are scoped to discrete `project_id` namespaces in both filesystem storage and MongoDB.
- **Strict File Validation**: Enforces MIME type checking (e.g. `text/plain`, `application/pdf`) and maximum file size restrictions.
- **Sanitization & Collision Avoidance**: Automatic filename sanitization and unique token prefixes to prevent directory traversal and name collisions.
- **Non-blocking Streaming Uploads**: Memory-efficient file saving using `aiofiles` chunk streaming.
- **Automated Content Extraction**: Document parsing supporting `.txt` via LangChain `TextLoader` and `.pdf` via `PyMuPDFLoader`.
- **Configurable Text Chunking**: Recursive character text splitting (`chunk_size`, `overlap_size`) with metadata preservation.
- **Asynchronous MongoDB Persistence**:
  - Application lifespan management with startup ping check and graceful connection shutdown.
  - Automatic collection creation and index registration (`unique`, compound, and single field indexes).
  - High-performance bulk insertion of document chunks using `bulk_write` with `InsertOne`.
  - Batch processing support: process an individual file by `file_id` or all uploaded files in a project simultaneously.
  - Project chunk reset capability (`do_reset=true`) to purge stale chunks before re-processing.
- **Containerized Infrastructure**: Docker Compose setup for MongoDB with persistent storage volumes and configurable environment variables.

---

## 🛠️ Requirements & Setup

### Prerequisites

- **Python**: `>= 3.13`
- **Docker & Docker Compose**: For running the MongoDB service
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
   Ensure your `.env` contains:
   ```env
   APP_NAME="mini-RAG"
   APP_VERSION="0.1"

   FILE_ALLOWED_TYPES=["text/plain", "application/pdf"]
   FILE_MAX_SIZE=10
   FILE_DEFAULT_CHUNK_SIZE=512000

   # MongoDB Credentials
   MONGO_INITDB_ROOT_USERNAME=mongoadmin
   MONGO_INITDB_ROOT_PASSWORD=secretpassword
   MONGODB_DATABASE=mini_rag_db
   MONGODB_PORT=27017

   # App Connection String
   MONGODB_URL=mongodb://mongoadmin:secretpassword@localhost:27007
   ```

3. **Start the MongoDB container**:
   ```bash
   docker compose -f docker/docker-compose.yml --env-file .env up -d
   ```
   *(Or navigate into `docker/` and run `docker compose up -d`)*

4. **Install project dependencies**:
   ```bash
   uv sync
   ```

5. **Run the FastAPI application**:
   ```bash
   uv run uvicorn main.py:app --reload
   ```
   The API will be available at `http://127.0.0.1:8000`. Interactive OpenAPI documentation can be accessed at `http://127.0.0.1:8000/docs`.

---

## 📡 API Reference

### 1. App Metadata
- **Endpoint**: `GET /api/v1/`
- **Description**: Returns application name and version.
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
- **Description**: Validates the uploaded file, saves it under `assets/files/{project_id}/`, creates/retrieves the project record, and registers the file as an asset in the MongoDB `assets` collection.
- **Parameters**:
  - `project_id` (path): Alphanumeric project identifier.
  - `file` (form-data): File to upload (`.pdf` or `.txt`).
- **Response**:
  ```json
  {
    "signal": "file upload success",
    "file_id": "VS7O0jT0LF_sample_document.pdf"
  }
  ```

---

### 3. Process & Chunk Documents
- **Endpoint**: `POST /api/v1/data/process/{project_id}`
- **Description**: Extracts content from project documents, splits text into overlapping chunks, and batch stores chunks in MongoDB. Can process a single file or all files in the project.
- **Parameters**:
  - `project_id` (path): Alphanumeric project identifier.
- **Request Body** (`application/json`):
  ```json
  {
    "file_id": "VS7O0jT0LF_sample_document.pdf",
    "chunk_size": 100,
    "overlap_size": 20,
    "do_reset": false
  }
  ```
  *Note: If `file_id` is omitted or `null`, all assets associated with `project_id` will be processed. Setting `do_reset: true` deletes existing chunks for the project before insertion.*

- **Response**:
  ```json
  {
    "signal": "processing_success",
    "inserted_chunks": 42,
    "files_processed": 1
  }
  ```

---

## 🔮 Pipeline Roadmap

- [x] Data ingestion, file validation, and name sanitization
- [x] Project workspace multi-tenancy (`assets/files/{project_id}`)
- [x] Document text extraction (`.pdf` via PyMuPDFLoader, `.txt` via TextLoader)
- [x] Document chunking & text splitting (`RecursiveCharacterTextSplitter`)
- [x] MongoDB database models & Pydantic document schemas (`projects`, `assets`, `chunks`)
- [x] Automatic MongoDB index initialization and bulk chunk write (`bulk_write`)
- [x] Docker Compose MongoDB setup with environment binding
- [ ] Embedding generation (dense vector representation)
- [ ] Vector database indexing and similarity search
- [ ] Retrieval augmentation and LLM context synthesis
