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


from src.blocks.llm_block.llm_provider_factory import LLMProviderFactory
from src.blocks.vectordb_block.vectordb_provider_factory import VectorDbProviderFactory
from src.blocks.llm_block.templates.template_parser import TemplateParser
from src.helpers.metrics import setup_metrics

from loguru import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()

    # Startup
    postgres_async_engine = create_async_engine(
        url=f"postgresql+asyncpg://{settings.POSTGRES_USERNAME}:{settings.POSTGRES_PASSWORD}@{settings.POSTGRES_HOST}:{settings.POSTGRES_PORT}/{settings.POSTGRES_MAIN_DB}",
        echo=False,
    )

    # Verify connection and immediately return it to the pool
    async with postgres_async_engine.connect():
        logger.info("PostgreSQL connected successfully")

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
    # --- Embedding Client ---

    app.state.embedding_client = llm_provider_factory.create(
        provider=settings.EMBEDDING_PROVIDER
    )
    app.state.embedding_client.set_embedding_model(
        model_id=settings.EMBEDDING_MODEL_ID,
        embedding_size=settings.EMBEDDING_MODEL_SIZE,
    )

    # Vector DB Client
    app.state.vector_db_client = vectordb_provider_factory.create(
        provider_name=settings.VECTOR_DB_PROVIDER
    )

    await app.state.vector_db_client.connect()

    app.state.template_parser = TemplateParser(
        default_language=settings.DEFAULT_LANG, language=settings.PRIMARY_LANG
    )

    yield

    # Shutdown
    await app.state.postgres_async_engine.dispose()
    logger.info("PostgreSQL connection closed")
    await app.state.vector_db_client.disconnect()


app = FastAPI(lifespan=lifespan)
setup_metrics(app, metrics_path=get_settings().METRICS_PATH)
app.include_router(base_router)
app.include_router(data_router)
app.include_router(nlp_router)
