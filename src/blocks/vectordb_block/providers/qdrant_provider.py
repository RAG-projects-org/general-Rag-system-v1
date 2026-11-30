from typing import List, Optional
import uuid
from qdrant_client import QdrantClient, models
from loguru import logger

from src.blocks.vectordb_block.vectordb_interface import VectorDBInterface
from src.blocks.vectordb_block.vectordb_enum import DistanceMethodEnums
from src.models.db_schemas.rag_data_postgres.schemas import RetrievedDocumentSchema


class QdrantProvider(VectorDBInterface):
    """Qdrant vector database provider implementing VectorDBInterface."""

    def __init__(
        self,
        db_client: str,
        default_vector_size: int = 768,
        distance_method: str = None,
        index_threshold: int = 100,
    ):
        self.client: Optional[QdrantClient] = None
        self.db_client = db_client  # path to the database

        if distance_method == DistanceMethodEnums.COSINE.value:
            self.distance_method = models.Distance.COSINE
        elif distance_method == DistanceMethodEnums.DOT.value:
            self.distance_method = models.Distance.DOT
        else:
            logger.warning(
                f"Unknown distance method '{distance_method}', defaulting to COSINE."
            )
            self.distance_method = models.Distance.COSINE

        self.default_vector_size = default_vector_size
        self.index_threshold = index_threshold

    async def connect(self):
        """Connect to the Qdrant database at the configured path."""
        self.client = QdrantClient(path=self.db_client)
        logger.info(f"Connected to Qdrant at '{self.db_client}'.")

    async def disconnect(self):
        """Disconnect from the Qdrant database."""
        self.client = None
        logger.info("Disconnected from Qdrant.")

    async def is_collection_existed(self, collection_name: str) -> bool:
        """Check whether a collection exists."""
        return self.client.collection_exists(collection_name=collection_name)

    async def list_all_collections(self) -> List:
        """List all collection names."""
        return self.client.get_collections()

    async def get_collection_info(self, collection_name: str) -> dict:
        """Return metadata about a collection."""
        info = self.client.get_collection(collection_name=collection_name)
        return info

    async def delete_collection(self, collection_name: str):
        """Delete a collection by name."""
        if await self.is_collection_existed(collection_name):
            self.client.delete_collection(collection_name=collection_name)
            logger.info(f"Deleted collection '{collection_name}'.")

            return True

        return False

    async def create_collection(
        self,
        collection_name: str,
        embedding_size: int,
        do_reset: bool = False,
    ):
        """Create a new collection. Optionally reset an existing one first."""
        if do_reset:
            await self.delete_collection(collection_name)

        if await self.is_collection_existed(collection_name):
            try:
                info = self.client.get_collection(collection_name=collection_name)
                existing_size = None
                vectors_config = info.config.params.vectors
                if hasattr(vectors_config, "size"):
                    existing_size = vectors_config.size
                elif isinstance(vectors_config, dict) and "" in vectors_config:
                    existing_size = getattr(vectors_config[""], "size", None)

                if existing_size and existing_size != embedding_size:
                    logger.warning(
                        f"Existing collection '{collection_name}' vector size ({existing_size}) "
                        f"does not match requested embedding size ({embedding_size}). Recreating collection."
                    )
                    await self.delete_collection(collection_name)
            except Exception as e:
                logger.warning(f"Could not verify existing collection dimension: {e}")

        if not await self.is_collection_existed(collection_name):
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=embedding_size,
                    distance=self.distance_method,
                ),
            )
            logger.info(
                f"Created new qdrant collection '{collection_name}' "
                f"(size={embedding_size}, distance={self.distance_method})."
            )

            return True

        return False

    @staticmethod
    def _format_point_id(point_id: Optional[str | int | uuid.UUID]) -> str | int:
        """Format point ID to ensure it is a valid UUID string or integer for Qdrant."""
        if point_id is None:
            return str(uuid.uuid4())
        if isinstance(point_id, int):
            return point_id
        try:
            return str(uuid.UUID(str(point_id)))
        except (ValueError, AttributeError):
            return str(uuid.uuid5(uuid.NAMESPACE_OID, str(point_id)))

    async def insert_one(
        self,
        collection_name: str,
        text: str,
        vector: list,
        metadata: dict = None,
        record_id: str = None,
    ):
        """Insert a single point into a collection."""
        if not await self.is_collection_existed(collection_name):
            logger.error(
                f"Can not insert new record to non-existed collection: {collection_name}"
            )
            return False

        point_id = self._format_point_id(record_id)
        payload = metadata or {}
        payload["text"] = text

        try:
            self.client.upsert(
                collection_name=collection_name,
                points=[
                    models.PointStruct(
                        id=point_id,
                        vector=vector,
                        payload=payload,
                    )
                ],
            )
        except Exception:
            logger.exception(
                "Error while inserting one record into Qdrant (collection={} point_id={})",
                collection_name,
                point_id,
            )
            return False

        return True

    async def insert_many(
        self,
        collection_name: str,
        texts: list,
        vectors: list,
        metadata: list = None,
        record_ids: list = None,
        batch_size: int = 50,
    ):
        """Insert multiple points in batches."""
        for start in range(0, len(texts), batch_size):
            end = min(start + batch_size, len(texts))
            batch_points = []

            for idx in range(start, end):
                point_id = self._format_point_id(
                    record_ids[idx] if record_ids else None
                )
                payload = metadata[idx] if metadata else {}
                payload["text"] = texts[idx]

                batch_points.append(
                    models.PointStruct(
                        id=point_id,
                        vector=vectors[idx],
                        payload=payload,
                    )
                )

            try:
                self.client.upsert(
                    collection_name=collection_name,
                    points=batch_points,
                )
            except Exception:
                logger.exception(
                    "Error while inserting batch into Qdrant (collection={} start={} end={})",
                    collection_name,
                    start,
                    end,
                )
                return False

        logger.info(f"Inserted {len(texts)} points into '{collection_name}'.")

        return True

    async def search_by_vector(self, collection_name: str, vector: list, limit: int):
        """Search for the nearest vectors in a collection."""
        try:
            results = self.client.query_points(
                collection_name=collection_name,
                query=vector,
                limit=limit,
            )
        except Exception:
            logger.exception(
                "Error while searching Qdrant (collection={} limit={})",
                collection_name,
                limit,
            )
            return []

        results = results.points

        if not results:
            logger.debug(
                "No Qdrant points matched query (collection={} limit={})",
                collection_name,
                limit,
            )
            return []

        retrieved_documents = []
        for point in results:
            retrieved_documents.append(
                RetrievedDocumentSchema(
                    text=point.payload["text"],
                    score=point.score,
                )
            )

        logger.debug(
            "Qdrant vector search returned {} results (collection={})",
            len(retrieved_documents),
            collection_name,
        )
        return retrieved_documents
