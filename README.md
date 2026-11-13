# mini-rag

A lightweight, modular Retrieval-Augmented Generation (RAG) backend built with **FastAPI**, **Python 3.13+**, and **Pydantic**.

---

## 🏗️ Architecture & Project Flow (Current State)

The project currently implements the **Data Ingestion & Asset Management** foundation of the RAG pipeline. It handles file upload, validation, sanitization, project workspace isolation, and asynchronous chunked storage.

### System Flow Diagram

```mermaid
flowchart TD
    subgraph Client ["Client Layer"]
        User["Client / API Consumer"]
    end

    subgraph API ["FastAPI Web Layer"]
        BaseRoute["GET /api/v1/ (App Metadata)"]
        UploadRoute["POST /api/v1/data/upload/{project_id}"]
    end

    subgraph Configuration ["Configuration & Signals"]
        Settings["Settings (.env)<br>Allowed Types, Max Size, Chunk Size"]
        Signals["ResponseSignal Enum<br>Validation & Status Signals"]
    end

    subgraph Controllers ["Controller Layer"]
        DC["DataController<br>Validate, Sanitize & Name Files"]
        PC["ProjectController<br>Manage Project Directory"]
        BC["BaseController<br>Path Resolution & Random Prefix"]
    end

    subgraph Storage ["Storage Layer"]
        Disk[("Local Storage<br>assets/files/{project_id}/")]
    end

    %% Interactions
    User -->|"1. Request App Info"| BaseRoute
    BaseRoute -.->|"Read Settings"| Settings
    BaseRoute -->|"200 OK"| User

    User -->|"1. Upload File"| UploadRoute
    UploadRoute -->|"2. Validate File"| DC
    DC -.->|"Check Limits"| Settings
    DC -.->|"Return Signal"| Signals

    DC -->|"3. Ensure Project Directory"| PC
    PC -->|"Inherit Base Paths"| BC

    DC -->|"4. Return Unique Target Path"| UploadRoute
    UploadRoute -->|"5. Async Stream Chunks via aiofiles"| Disk
    UploadRoute -->|"6. JSON Response with Signal"| User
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
│   │   └── project_controller.py   # Project-level directory management
│   ├── helpers/               # Configuration and dependencies
│   │   └── config.py               # Pydantic Settings & environment loader
│   ├── models/                # Data models and enumerations
│   │   └── enums/
│   │       └── response_enum.py    # Standardized response signals
│   └── routes/                # FastAPI routing layer
│       ├── base.py                 # Root & metadata routes
│       └── data.py                 # File upload and data routes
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

---

## 📡 API Endpoints (Current)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/` | Returns application name and version metadata. |
| `POST` | `/api/v1/data/upload/{project_id}` | Uploads and validates a document for a given project. |

---

## 🔮 Upcoming Pipeline Stages

- [ ] Document text extraction (PDF / TXT parsers)
- [ ] Text chunking and splitting strategies
- [ ] Embedding generation
- [ ] Vector database indexing and retrieval
- [ ] LLM query generation and answer synthesis
