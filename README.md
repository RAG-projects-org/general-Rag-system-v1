# mini-rag

A lightweight, modular Retrieval-Augmented Generation (RAG) backend built with **FastAPI**, **Python 3.13+**, and **Pydantic**.

---

## 🏗️ Architecture & Project Flow (Current State)

The project implements the **Data Ingestion, Asset Management, and Content Processing** foundation of the RAG pipeline. It handles file upload, validation, sanitization, project workspace isolation, asynchronous chunked storage, document text extraction (PDF / TXT), and text splitting into chunks with metadata preservation.

### System Flow Diagram

```mermaid
flowchart TD
    subgraph Client ["Client Layer"]
        User["Client / API Consumer"]
    end

    subgraph API ["FastAPI Web Layer"]
        BaseRoute["GET /api/v1/<br>(App Metadata)"]
        UploadRoute["POST /api/v1/data/upload/{project_id}<br>(File Upload)"]
        ProcessRoute["POST /api/v1/data/process/{project_id}<br>(Content Extraction & Chunking)"]
    end

    subgraph Configuration ["Configuration & Enums"]
        Settings["Settings (.env)<br>Allowed Types, Limits, Defaults"]
        Signals["ResponseSignal Enum<br>Validation & Status Signals"]
        ProcEnum["ProcessingEnum<br>.txt, .pdf Supported Formats"]
    end

    subgraph Controllers ["Controller Layer"]
        BC["BaseController<br>Base Paths & Random Generator"]
        PC["ProjectController<br>Manage Project Directory"]
        DC["DataController<br>Validate, Sanitize & Name Files"]
        ProcC["ProcessController<br>Extract Content & Split Chunks"]
    end

    subgraph Processing ["Processing Engine (LangChain)"]
        Loaders["Document Loaders<br>TextLoader (.txt) / PyMuPDFLoader (.pdf)"]
        Splitter["RecursiveCharacterTextSplitter<br>chunk_size, overlap_size"]
    end

    subgraph Storage ["Storage Layer"]
        Disk[("Local Storage<br>assets/files/{project_id}/")]
    end

    %% Base Route Flow
    User -->|"Request Info"| BaseRoute
    BaseRoute -.->|"Read Settings"| Settings
    BaseRoute -->|"200 OK (App Info)"| User

    %% Upload Flow
    User -->|"1. Upload File"| UploadRoute
    UploadRoute -->|"2. Validate File"| DC
    DC -.->|"Check Limits"| Settings
    DC -.->|"Return Signal"| Signals
    DC -->|"3. Resolve Project Directory"| PC
    PC -->|"Inherit Paths"| BC
    DC -->|"4. Return Target File Path"| UploadRoute
    UploadRoute -->|"5. Async Stream Chunks (aiofiles)"| Disk
    UploadRoute -->|"6. Return File ID & Signal"| User

    %% Process Flow (Extraction & Chunking)
    User -->|"1. Process Request (file_id, chunk_size, overlap)"| ProcessRoute
    ProcessRoute -->|"2. Initialize Controller"| ProcC
    ProcC -->|"Locate Project Path"| PC
    ProcC -.->|"Identify File Extension"| ProcEnum
    ProcC -->|"3. Load & Extract Content"| Loaders
    Loaders -->|"Read File"| Disk
    Loaders -->|"Raw Documents (Text + Metadata)"| ProcC
    ProcC -->|"4. Split into Chunks"| Splitter
    Splitter -->|"Processed Document Chunks"| ProcC
    ProcC -->|"5. Return Chunks"| ProcessRoute
    ProcessRoute -->|"6. JSON Response (Chunks or Signal)"| User
```

---

## 📂 Project Structure

```text
mini-rag/
├── assets/
│   └── files/                 # Uploaded files segregated by project_id
│       └── {project_id}/
├── notebooks/                 # Exploratory and prototyping notebooks
│   └── 01_get_path.ipynb
├── src/
│   ├── controllers/           # Business logic layer
│   │   ├── base_controller.py      # Base controller & path/utility methods
│   │   ├── data_controller.py      # File validation, cleaning, and naming
│   │   ├── process_controller.py   # Document loading & text splitting
│   │   └── project_controller.py   # Project-level directory management
│   ├── helpers/               # Configuration and dependencies
│   │   ├── config.py               # Pydantic Settings & environment loader
│   │   └── get_file_extension.py   # Utility for file extensions
│   ├── models/                # Data models and enumerations
│   │   └── enums/
│   │       ├── processing_enum.py  # Supported file extensions (.txt, .pdf)
│   │       └── response_enum.py    # Standardized response signals
│   └── routes/                # FastAPI routing layer
│       ├── base_router.py          # Root & metadata routes
│       ├── data_router.py          # File upload and processing routes
│       └── schemas/
│           └── data_route_schema.py# Request schemas (ProcessRequest)
├── .env.example               # Example environment variables
├── main.py                    # Application entry point
├── pyproject.toml             # Project dependencies and packaging
└── README.md
```

---

## 🚀 Features Implemented So Far

- **Modular Architecture**: Clean separation between routing, controllers, configuration, and domain models.
- **Project-Based Multi-Tenancy**: Uploaded documents are compartmentalized under `assets/files/{project_id}`.
- **File Validation**: Strict MIME type verification (e.g., `text/plain`, `application/pdf`) and maximum file size enforcement.
- **Sanitization & Collision Avoidance**: Filename cleaning and random token prefixing to prevent directory traversal and name collisions.
- **Async Chunked Uploads**: High-performance streaming writes using `aiofiles` to efficiently handle large files without blocking memory.
- **Document Content Extraction**: Automated document parsing supporting `.txt` via `TextLoader` and `.pdf` via `PyMuPDFLoader`.
- **Text Chunking & Splitting**: Document splitting using `RecursiveCharacterTextSplitter` with configurable `chunk_size` and `overlap_size`, preserving document metadata.

---

## 🛠️ Requirements & Setup

### Prerequisites

- **Python**: `>= 3.13`
- Package manager: [uv](https://github.com/astral-sh/uv) (recommended) or `pip`

### Installation

1. **Clone the repository and navigate to the project directory**:
   ```bash
   git clone <repo-url>
   cd mini-rag
   ```

2. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```

3. **Install dependencies**:
   ```bash
   uv sync
   ```

4. **Run the development server**:
   ```bash
   uv run uvicorn main.py:app --reload
   ```
docker compose --env-file ../.env up
---

## 📡 API Endpoints (Current)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/` | Returns application name and version metadata. |
| `POST` | `/api/v1/data/upload/{project_id}` | Uploads and validates a document for a given project. |
| `POST` | `/api/v1/data/process/{project_id}` | Extracts document content and splits it into text chunks. |

---

## 🔮 Upcoming Pipeline Stages

- [x] Document text extraction (PDF / TXT parsers)
- [x] Text chunking and splitting strategies
- [ ] Embedding generation
- [ ] Vector database indexing and retrieval
- [ ] LLM query generation and answer synthesis