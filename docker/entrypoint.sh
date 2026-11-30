#!/bin/sh
set -e

echo "Running Alembic migrations..."
alembic -c /app/src/models/db_schemas/rag_data_postgres/alembic.ini upgrade head

echo "Starting FastAPI..."
exec "$@"
