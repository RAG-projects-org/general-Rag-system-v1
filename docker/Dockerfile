FROM astral/uv:0.13-python3.13-trixie-slim

# Environment settings for Python and uv
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

    

WORKDIR /app

RUN apt-get update && apt-get install -y curl \ 
    build-essential \
    python3.13-dev \
    libssl-dev \
    libffi-dev \
    curl \ 
    gcc unzip zip \ 
    && rm -rf /var/lib/apt/lists/*


# Install third-party dependencies first for optimal Docker layer caching
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Copy application source files
COPY README.md main.py celery_app.py flowerconfig.py ./
COPY src/ ./src/



# Install the project itself into the virtual environment
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# Copy container entrypoint script
COPY docker/entrypoint.sh /app/entrypoint.sh
RUN sed -i 's/\r$//' /app/entrypoint.sh \
    && chmod +x /app/entrypoint.sh

# Run as a non-root user for security.
# APP_UID/APP_GID should match the host user owning bind-mounted dirs (e.g. ../logs).
ARG APP_UID=1000
ARG APP_GID=1000
RUN groupadd --gid ${APP_GID} appgroup \
    && useradd --uid ${APP_UID} --gid appgroup --no-create-home appuser \
    && mkdir -p /app/assets /app/logs \
    && chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2", "--timeout-worker-healthcheck", "30"]
