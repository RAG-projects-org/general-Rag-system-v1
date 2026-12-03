from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from loguru import logger
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from src.blocks.llm_block.llm_interface import LLMInterface
from src.blocks.llm_block.llm_provider_factory import LLMProviderFactory
from src.blocks.llm_block.templates.template_parser import TemplateParser
from src.blocks.vectordb_block.vectordb_interface import VectorDBInterface
from src.blocks.vectordb_block.vectordb_provider_factory import VectorDbProviderFactory
from src.helpers.config import Settings


@dataclass(slots=True)
class AppResources:
    """Container holding initialized infrastructure clients for the application."""

    postgres_async_engine: AsyncEngine
    db_client: async_sessionmaker[AsyncSession]
    vector_db_client: VectorDBInterface | None = None
    generation_client: LLMInterface | None = None
    embedding_client: LLMInterface | None = None
    template_parser: TemplateParser | None = None


def _build_postgres_url(settings: Settings) -> str:
    """Build the asyncpg PostgreSQL connection URL from settings."""
    return (
        f"postgresql+asyncpg://{settings.POSTGRES_USERNAME}:"
        f"{settings.POSTGRES_PASSWORD}@{settings.POSTGRES_HOST}:"
        f"{settings.POSTGRES_PORT}/{settings.POSTGRES_MAIN_DB}"
    )


def _create_postgres_engine(
    settings: Settings, *, use_null_pool: bool = False
) -> AsyncEngine:
    """
    Create an async SQLAlchemy engine.

    Args:
        settings: Application settings containing database credentials.
        use_null_pool: Disable connection pooling. Recommended for short-lived
            event loops such as Celery tasks executed via ``asyncio.run``.

    Returns:
        Configured ``AsyncEngine`` instance.
    """
    engine_kwargs: dict[str, object] = {"echo": False}
    if use_null_pool:
        engine_kwargs["poolclass"] = NullPool

    return create_async_engine(url=_build_postgres_url(settings), **engine_kwargs)


async def _verify_postgres_connection(engine: AsyncEngine, settings: Settings) -> None:
    """Verify PostgreSQL connectivity and log the outcome."""
    try:
        async with engine.connect():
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


def _create_llm_clients(settings: Settings) -> tuple[LLMInterface, LLMInterface]:
    """Initialize and configure generation and embedding LLM clients."""
    llm_factory = LLMProviderFactory(settings)

    generation_client = llm_factory.create(provider=settings.GENERATION_PROVIDER)
    generation_client.set_generation_model(model_id=settings.GENERATION_MODEL_ID)
    logger.info(
        "Generation client initialized (provider={} model={})",
        settings.GENERATION_PROVIDER,
        settings.GENERATION_MODEL_ID,
    )

    embedding_client = llm_factory.create(provider=settings.EMBEDDING_PROVIDER)
    embedding_client.set_embedding_model(
        model_id=settings.EMBEDDING_MODEL_ID,
        embedding_size=settings.EMBEDDING_MODEL_SIZE,
    )
    logger.info(
        "Embedding client initialized (provider={} model={} size={})",
        settings.EMBEDDING_PROVIDER,
        settings.EMBEDDING_MODEL_ID,
        settings.EMBEDDING_MODEL_SIZE,
    )

    return generation_client, embedding_client


async def _create_vector_db_client(
    settings: Settings, db_client: async_sessionmaker[AsyncSession]
) -> VectorDBInterface:
    """Create and connect the configured vector database client."""
    vectordb_factory = VectorDbProviderFactory(config=settings, db_client=db_client)
    vector_db_client = vectordb_factory.create(provider_name=settings.VECTOR_DB_PROVIDER)

    try:
        await vector_db_client.connect()
    except Exception:
        logger.exception(
            "Failed to connect to Vector DB (provider={})",
            settings.VECTOR_DB_PROVIDER,
        )
        raise

    return vector_db_client


def _create_template_parser(settings: Settings) -> TemplateParser:
    """Initialize the prompt template parser."""
    template_parser = TemplateParser(
        default_language=settings.DEFAULT_LANG,
        language=settings.PRIMARY_LANG,
    )
    logger.info(
        "Template parser initialized (language={} default_language={})",
        template_parser.language,
        template_parser.default_language,
    )
    return template_parser


@asynccontextmanager
async def create_app_resources(
    settings: Settings,
    *,
    use_null_pool: bool = False,
    include_vector_db: bool = True,
    include_llm: bool = True,
    include_templates: bool = True,
) -> AsyncIterator[AppResources]:
    """
    Initialize and cleanly tear down shared application infrastructure.

    Framework-agnostic context manager usable by FastAPI lifespan, Celery tasks,
    CLI scripts, and tests.

    Args:
        settings: Application configuration.
        use_null_pool: Disable SQLAlchemy connection pooling (use ``True`` in
            per-task ``asyncio.run`` contexts to avoid cross-loop pool issues).
        include_vector_db: Whether to connect the vector database client.
        include_llm: Whether to initialize generation and embedding LLM clients.
        include_templates: Whether to initialize the prompt template parser.

    Yields:
        Initialized ``AppResources`` container.
    """
    postgres_engine = _create_postgres_engine(settings, use_null_pool=use_null_pool)
    vector_db_client: VectorDBInterface | None = None

    try:
        await _verify_postgres_connection(postgres_engine, settings)

        db_client = async_sessionmaker(
            bind=postgres_engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )

        generation_client: LLMInterface | None = None
        embedding_client: LLMInterface | None = None
        if include_llm:
            generation_client, embedding_client = _create_llm_clients(settings)

        if include_vector_db:
            vector_db_client = await _create_vector_db_client(settings, db_client)

        template_parser = (
            _create_template_parser(settings) if include_templates else None
        )

        yield AppResources(
            postgres_async_engine=postgres_engine,
            db_client=db_client,
            vector_db_client=vector_db_client,
            generation_client=generation_client,
            embedding_client=embedding_client,
            template_parser=template_parser,
        )
    finally:
        if vector_db_client is not None:
            await vector_db_client.disconnect()
        await postgres_engine.dispose()
        logger.info("PostgreSQL connection pool disposed")
