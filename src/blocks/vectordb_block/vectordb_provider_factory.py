from .providers import QdrantProvider
from .vectordb_enum import VectorDBEnums
from src.controllers.base_controller import BaseController


class VectorDbProviderFactory:
    def __init__(self, config):
        self.config = config
        self.base_controller = BaseController()

    def create(self, provider_name: str):
        """Get the vector database provider"""
        if provider_name == VectorDBEnums.QDRANT.value:
            db_path = self.base_controller.get_database_path(
                self.config.VECTOR_DB_PATH
            )
            return QdrantProvider(
                db_path=str(db_path), distance_method=self.config.VECTOR_DB_DISTANCE_METHOD
            )
        else:
            raise ValueError(f"Provider '{provider_name}' is not supported")
