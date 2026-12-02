from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy.ext.asyncio import (
    create_async_engine,
    async_sessionmaker,
    AsyncSession,
)

from src.helpers.config import get_settings
from src.routes.base_router import base_router
from src.routes.data_router import data_router
from src.routes.nlp_router import nlp_router
from src.routes.send_email_router import send_email_router


from src.blocks.llm_block.llm_provider_factory import LLMProviderFactory
from src.blocks.vectordb_block.vectordb_provider_factory import VectorDbProviderFactory
from src.blocks.llm_block.templates.template_parser import TemplateParser
from src.helpers.logger import setup_logging, setup_request_logging
from src.helpers.metrics import setup_metrics
from src.helpers.tracing import setup_tracing, shutdown_tracing

from loguru import logger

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
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger.info(
        "Starting application: name={} version={} generation_provider={} embedding_provider={} vector_db_provider={}",
        settings.APP_NAME,
        settings.APP_VERSION,
        settings.GENERATION_PROVIDER,
        settings.EMBEDDING_PROVIDER,
        settings.VECTOR_DB_PROVIDER,
    )

    # Startup
    postgres_async_engine = create_async_engine(
        url=f"postgresql+asyncpg://{settings.POSTGRES_USERNAME}:{settings.POSTGRES_PASSWORD}@{settings.POSTGRES_HOST}:{settings.POSTGRES_PORT}/{settings.POSTGRES_MAIN_DB}",
        echo=False,
    )

    # Verify connection and immediately return it to the pool
    try:
        async with postgres_async_engine.connect():
            logger.info(
                "PostgreSQL connected successfully (host={} port={} db={})",
                settings.POSTGRES_HOST,
                settings.POSTGRES_PORT,
                settings.POSTGRES_MAIN_DB,
            )
    except Exception:
        logger.exception(
            "Failed to connect to PostgreSQL (host={} port={} db={})",
            settings.POSTGRES_HOST,
            settings.POSTGRES_PORT,
            settings.POSTGRES_MAIN_DB,
        )
        raise

    app.state.postgres_async_engine = postgres_async_engine
    app.state.db_client = async_sessionmaker(
        bind=postgres_async_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    llm_provider_factory = LLMProviderFactory(settings)  # --- Generation Client ---
    vectordb_provider_factory = VectorDbProviderFactory(
        config=settings, db_client=app.state.db_client
    )  # --- Vector DB Client ---

    # Generation Client
    app.state.generation_client = llm_provider_factory.create(
        provider=settings.GENERATION_PROVIDER
    )
    app.state.generation_client.set_generation_model(
        model_id=settings.GENERATION_MODEL_ID
    )
    logger.info(
        "Generation client initialized (provider={} model={})",
        settings.GENERATION_PROVIDER,
        settings.GENERATION_MODEL_ID,
    )

    # --- Embedding Client ---
    app.state.embedding_client = llm_provider_factory.create(
        provider=settings.EMBEDDING_PROVIDER
    )
    app.state.embedding_client.set_embedding_model(
        model_id=settings.EMBEDDING_MODEL_ID,
        embedding_size=settings.EMBEDDING_MODEL_SIZE,
    )
    logger.info(
        "Embedding client initialized (provider={} model={} size={})",
        settings.EMBEDDING_PROVIDER,
        settings.EMBEDDING_MODEL_ID,
        settings.EMBEDDING_MODEL_SIZE,
    )

    # Vector DB Client
    app.state.vector_db_client = vectordb_provider_factory.create(
        provider_name=settings.VECTOR_DB_PROVIDER
    )

    try:
        await app.state.vector_db_client.connect()
    except Exception:
        logger.exception(
            "Failed to connect to Vector DB (provider={})",
            settings.VECTOR_DB_PROVIDER,
        )
        raise

    app.state.template_parser = TemplateParser(
        default_language=settings.DEFAULT_LANG, language=settings.PRIMARY_LANG
    )
    logger.info(
        "Template parser initialized (language={} default_language={})",
        app.state.template_parser.language,
        app.state.template_parser.default_language,
    )

    setup_tracing(
        public_key=settings.LANGFUSE_PUBLIC_KEY,
        secret_key=settings.LANGFUSE_SECRET_KEY,
        base_url=settings.LANGFUSE_BASE_URL,
        enabled=settings.LANGFUSE_TRACING_ENABLED,
    )

    logger.info("Application startup complete")

    yield

    # Shutdown
    logger.info("Shutting down application...")
    shutdown_tracing()
    await app.state.postgres_async_engine.dispose()
    logger.info("PostgreSQL connection pool disposed")
    await app.state.vector_db_client.disconnect()
    logger.info("Application shutdown complete")
    await logger.complete()


app = FastAPI(lifespan=lifespan)
setup_request_logging(app, excluded_paths=(_startup_settings.METRICS_PATH,))
setup_metrics(app, metrics_path=_startup_settings.METRICS_PATH)
app.include_router(base_router)
app.include_router(data_router)
app.include_router(nlp_router)
app.include_router(send_email_router)
