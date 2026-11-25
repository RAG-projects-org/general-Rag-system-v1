from loguru import logger
from sqlalchemy.ext.asyncio import (
    async_sessionmaker,
)

from .providers import QdrantProvider, PgVectorProvider
from .vectordb_enum import VectorDBEnums
from src.controllers.base_controller import BaseController


class VectorDbProviderFactory:
    def __init__(self, config, db_client: async_sessionmaker = None):
        self.config = config
        self.base_controller = BaseController()
        self.db_client = db_client

    def create(self, provider_name: str):
        """Get the vector database provider"""
        logger.debug("Creating Vector DB provider (provider={})", provider_name)
        if provider_name == VectorDBEnums.QDRANT.value:
            qdrant_db_path = self.base_controller.get_database_path(
                self.config.VECTOR_DB_PATH
            )
            return QdrantProvider(
                db_client=str(qdrant_db_path),
                distance_method=self.config.VECTOR_DB_DISTANCE_METHOD,
                default_vector_size=self.config.EMBEDDING_MODEL_SIZE,
                index_threshold=self.config.VECTOR_DB_PGVEC_INDEX_THRESHOLD,
            )
        elif provider_name == VectorDBEnums.PGVECTOR.value:
            return PgVectorProvider(
                db_client=self.db_client,
                distance_method=self.config.VECTOR_DB_DISTANCE_METHOD,
                default_vector_size=self.config.EMBEDDING_MODEL_SIZE,
                index_threshold=self.config.VECTOR_DB_PGVEC_INDEX_THRESHOLD,
            )
        else:
            logger.error(
                "Unsupported Vector DB provider requested (provider={})",
                provider_name,
            )
            raise ValueError(f"Provider '{provider_name}' is not supported")
