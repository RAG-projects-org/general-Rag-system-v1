# Mini-RAG Docker & Docker Compose Guide

This directory contains the Docker configuration for running the **Mini-RAG** stack, including the FastAPI application, Nginx reverse proxy, PostgreSQL with `pgvector`, Qdrant, and a full Prometheus/Grafana monitoring stack.

---

## Directory Structure

```text
docker/
├── Dockerfile                 # FastAPI app image (Python 3.13 + uv)
├── docker-compose.yml         # Full multi-service stack
├── entrypoint.sh              # Runs Alembic migrations before starting FastAPI
├── nginx/
│   └── nginx.conf             # Reverse proxy configuration for FastAPI
└── prometheus/
    └── prometheus.yml         # Prometheus scrape config template
```

---

## Services Overview

| Service | Container Name | Port(s) | Description |
| :--- | :--- | :--- | :--- |
| `nginx` | `nginx` | `80` | Reverse proxy in front of FastAPI |
| `fastapi` | `fastapi` | `8000` | Mini-RAG FastAPI application (runs Alembic migrations on startup) |
| `pgvector` | `pgvector` | `${POSTGRES_PORT:-5433}` -> `5432` | PostgreSQL 19 with `pgvector` extension |
| `qdrant` | `qdrant` | `6333` (HTTP), `6334` (gRPC) | Qdrant vector database |
| `prometheus` | `prometheus` | `9090` | Metrics collection and scraping |
| `grafana` | `grafana` | `3000` | Metrics dashboards and visualization |
| `postgres-exporter` | `postgres-exporter` | `9187` | PostgreSQL metrics exporter for Prometheus |
| `node-exporter` | `node-exporter` | `9100` | Host system metrics exporter for Prometheus |

---

## Prerequisites

- [Docker](https://docs.docker.com/get-docker/) (with BuildKit enabled, default in Docker Desktop and Docker Engine 23+)
- Docker Compose v2 (`docker compose`)

---

## 1. Environment Configuration

All services read configuration from the project root `.env` file.

1. Copy the example file from the **project root**:
   ```bash
   cp .env.example .env
   ```
   *(PowerShell: `Copy-Item .env.example .env`)*

2. Fill in the required values in `.env`:

   | Variable | Required | Default | Description |
   | :--- | :---: | :--- | :--- |
   | `POSTGRES_PASSWORD` | **Yes** | — | PostgreSQL password (Compose fails fast if missing) |
   | `POSTGRES_USERNAME` | No | `postgres` | PostgreSQL username |
   | `POSTGRES_MAIN_DB` | No | `postgres` | Main PostgreSQL database name |
   | `POSTGRES_PORT` | No | `5433` | Host port mapped to Postgres container port `5432` |
   | `GEMINI_API_KEY` / `OPENAI_API_KEY` / `COHERE_API_KEY` | Yes (per provider) | — | LLM and embedding provider API keys |
   | `METRICS_PATH` | No | `/metrics` | Custom metrics endpoint path shared by FastAPI, `postgres-exporter`, and Prometheus |
   | `GRAFANA_USERNAME` | No | `admin` | Grafana admin username |
   | `GRAFANA_PASSWORD` | No | `admin` | Grafana admin password |

### How Secret Isolation & Overrides Work
- **Least-privilege secrets:** Infrastructure containers (`pgvector`, `postgres-exporter`, `prometheus`, `grafana`) do **not** mount `.env` via `env_file:`. They only receive the specific variables they need via `--env-file` interpolation, keeping your LLM/API keys out of those containers.
- **Automatic Docker DB networking:** Keep `POSTGRES_HOST="localhost"` and `POSTGRES_PORT=5433` in `.env` for local development. Inside Docker, `docker-compose.yml` automatically overrides them to `POSTGRES_HOST=pgvector` and `POSTGRES_PORT=5432` for both FastAPI and Alembic.
- **Dynamic Prometheus `METRICS_PATH`:** `docker/prometheus/prometheus.yml` uses the `__METRICS_PATH__` placeholder (safe to commit to Git). At startup, Prometheus replaces `__METRICS_PATH__` with `METRICS_PATH` from `.env` into `/tmp/prometheus.yml`.

---

## 2. Running with Docker Compose

Always pass `--env-file` so Docker Compose can interpolate variables from the root `.env` file.

### Start the full stack (build + run in background)

From the **project root**:
```bash
docker compose --env-file .env -f docker/docker-compose.yml up -d --build
```

Or from inside the **`docker/` directory**:
```bash
docker compose --env-file ../.env up -d --build
```

### Common Management Commands

```bash
# View running services and health status
docker compose --env-file .env -f docker/docker-compose.yml ps

# Follow logs for all services (or a single service, e.g. fastapi)
docker compose --env-file .env -f docker/docker-compose.yml logs -f
docker compose --env-file .env -f docker/docker-compose.yml logs -f fastapi

# Rebuild and restart only the FastAPI service after dependency changes
docker compose --env-file .env -f docker/docker-compose.yml up -d --build fastapi

# Stop all containers (preserves database and Grafana volumes)
docker compose --env-file .env -f docker/docker-compose.yml down

# Stop all containers AND delete all persistent volumes (DESTRUCTIVE)
docker compose --env-file .env -f docker/docker-compose.yml down -v
```

---

## 3. Building & Running the Dockerfile Standalone

To build only the FastAPI image from the **project root**:
```bash
docker build -f docker/Dockerfile -t mini-rag-fastapi:latest .
```

To run it standalone (pointing at an existing Postgres instance):
```bash
docker run --rm -p 8000:8000 --env-file .env mini-rag-fastapi:latest
```

---

## 4. Database Migrations (Alembic)

Alembic migrations run **automatically** every time the `fastapi` container starts via `docker/entrypoint.sh`:
```sh
alembic -c /app/src/models/db_schemas/rag_data_postgres/alembic.ini upgrade head
```

To run Alembic commands manually inside the running container:
```bash
# Check current migration revision
docker exec -it fastapi alembic -c /app/src/models/db_schemas/rag_data_postgres/alembic.ini current

# Create a new autogenerated migration
docker exec -it fastapi alembic -c /app/src/models/db_schemas/rag_data_postgres/alembic.ini revision --autogenerate -m "describe change"

# Downgrade one revision
docker exec -it fastapi alembic -c /app/src/models/db_schemas/rag_data_postgres/alembic.ini downgrade -1
```

---

## 5. Accessing Services

Once all services are healthy:

| Service | URL |
| :--- | :--- |
| FastAPI (via Nginx) | `http://localhost/` |
| FastAPI Swagger Docs | `http://localhost/docs` (or `http://localhost:8000/docs`) |
| Qdrant Dashboard | `http://localhost:6333/dashboard` |
| Prometheus UI | `http://localhost:9090` |
| Grafana UI | `http://localhost:3000` |

> **Grafana setup:** In Grafana (`http://localhost:3000`), add a Prometheus data source with URL `http://prometheus:9090`.

---

## 6. Troubleshooting

- **`POSTGRES_PASSWORD is required` error on startup:**
  You forgot `--env-file .env` (from root) or `--env-file ../.env` (from `docker/`), or `POSTGRES_PASSWORD` is empty in `.env`.
- **FastAPI fails to connect to Postgres:**
  Verify `pgvector` is healthy (`docker compose ... ps`) and inspect `docker logs pgvector` and `docker logs fastapi`.
- **Prometheus targets show `DOWN`:**
  Open `http://localhost:9090/targets` to check the exact scrape error and confirm `METRICS_PATH` in `.env` starts with `/` (e.g., `/metrics`).
- **Nginx returns `502 Bad Gateway`:**
  FastAPI may still be running Alembic migrations or starting up. Check `docker logs fastapi`.
