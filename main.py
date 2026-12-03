from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from loguru import logger

from src.core.resources import create_app_resources
from src.helpers.config import get_settings
from src.helpers.logger import setup_logging, setup_request_logging
from src.helpers.metrics import setup_metrics
from src.helpers.tracing import setup_tracing, shutdown_tracing
from src.routes.base_router import base_router
from src.routes.data_router import data_router
from src.routes.nlp_router import nlp_router
from src.routes.send_email_router import send_email_router

_startup_settings = get_settings()
setup_logging(
    log_level=_startup_settings.LOG_LEVEL,
    log_dir=_startup_settings.LOG_DIR,
    log_file_name=_startup_settings.LOG_FILE_NAME,
    rotation=_startup_settings.LOG_ROTATION,
    retention=_startup_settings.LOG_RETENTION,
    compression=_startup_settings.LOG_COMPRESSION,
    serialize=_startup_settings.LOG_SERIALIZE,
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage FastAPI application startup and shutdown lifecycle."""
    settings = get_settings()
    logger.info(
        "Starting application: name={} version={} generation_provider={} embedding_provider={} vector_db_provider={}",
        settings.APP_NAME,
        settings.APP_VERSION,
        settings.GENERATION_PROVIDER,
        settings.EMBEDDING_PROVIDER,
        settings.VECTOR_DB_PROVIDER,
    )

    async with create_app_resources(settings) as resources:
        app.state.resources = resources
        app.state.postgres_async_engine = resources.postgres_async_engine
        app.state.db_client = resources.db_client
        app.state.generation_client = resources.generation_client
        app.state.embedding_client = resources.embedding_client
        app.state.vector_db_client = resources.vector_db_client
        app.state.template_parser = resources.template_parser

        setup_tracing(
            public_key=settings.LANGFUSE_PUBLIC_KEY,
            secret_key=settings.LANGFUSE_SECRET_KEY,
            base_url=settings.LANGFUSE_BASE_URL,
            enabled=settings.LANGFUSE_TRACING_ENABLED,
        )

        logger.info("Application startup complete")
        try:
            yield
        finally:
            logger.info("Shutting down application...")
            shutdown_tracing()

    logger.info("Application shutdown complete")
    await logger.complete()


app = FastAPI(lifespan=lifespan)
setup_request_logging(app, excluded_paths=(_startup_settings.METRICS_PATH,))
setup_metrics(app, metrics_path=_startup_settings.METRICS_PATH)
app.include_router(base_router)
app.include_router(data_router)
app.include_router(nlp_router)
app.include_router(send_email_router)
