from typing import List
import json

from loguru import logger
from sqlalchemy.sql import text as sql_text

from src.blocks.vectordb_block.vectordb_interface import VectorDBInterface
from src.blocks.vectordb_block.vectordb_enum import (
    DistanceMethodEnums,
    PgVectorDistanceMethodEnums,
    PgvectoTableSchemaEnum,
    PgVectorIndexTypeEnums,
)
from src.models.db_schemas.rag_data_postgres.schemas import RetrievedDocumentSchema


class PgVectorProvider(VectorDBInterface):
    """PostgreSQL + pgvector provider implementing VectorDBInterface."""

    def __init__(
        self,
        db_client,
        default_vector_size: int = 768,
        distance_method: str = None,
        index_threshold: int = 100,
    ):
        self.db_client = db_client  # async session factory
        self.default_vector_size = default_vector_size
        self.table_prefix = PgvectoTableSchemaEnum._PREFIX.value
        if distance_method == DistanceMethodEnums.COSINE.value:
            self.distance_method = PgVectorDistanceMethodEnums.COSINE.value
        elif distance_method == DistanceMethodEnums.DOT.value:
            self.distance_method = PgVectorDistanceMethodEnums.DOT.value
        else:
            self.distance_method = PgVectorDistanceMethodEnums.COSINE.value
        self.index_threshold = index_threshold

    def _table_name(self, collection_name: str) -> str:
        return f"{self.table_prefix}_{collection_name}"

    def _get_index_name(self, collection_name: str) -> str:
        return f"{collection_name}_vector_idx"

    async def connect(self):
        """Enable the pgvector extension."""
        async with self.db_client() as session:
            async with session.begin():
                # Serialize across uvicorn workers: concurrent "CREATE EXTENSION IF NOT EXISTS"
                # can race and raise UniqueViolation on pg_extension_name_index.
                await session.execute(
                    sql_text("SELECT pg_advisory_xact_lock(hashtext('pgvector_create_extension'))")
                )
                await session.execute(sql_text("CREATE EXTENSION IF NOT EXISTS vector"))
        logger.info("PgVectorDB connected successfully")

    async def disconnect(self):
        logger.info("PgVectorDB disconnected.")

    async def is_collection_existed(self, collection_name: str) -> bool:
        """Check whether a collection table exists."""
        async with self.db_client() as session:
            result = await session.execute(
                sql_text("SELECT 1 FROM pg_tables WHERE tablename = :name"),
                {"name": self._table_name(collection_name)},
            )
            return result.scalar_one_or_none() is not None

    async def list_all_collections(self) -> List:
        """List all collection tables."""
        async with self.db_client() as session:
            result = await session.execute(
                sql_text(
                    "SELECT tablename FROM pg_tables WHERE tablename LIKE :prefix"
                ),
                {"prefix": f"{self.table_prefix}_%"},
            )
            return list(result.scalars().all())

    async def get_collection_info(self, collection_name: str) -> dict:
        """Return the table name and number of records."""
        if not await self.is_collection_existed(collection_name):
            return {}

        table_name = self._table_name(collection_name)
        async with self.db_client() as session:
            result = await session.execute(
                sql_text(f"SELECT COUNT(*) FROM {table_name}")
            )
            return {"table_name": table_name, "record_count": result.scalar_one()}

    async def delete_collection(self, collection_name: str):
        """Drop a collection table."""
        if not await self.is_collection_existed(collection_name):
            return False

        async with self.db_client() as session:
            async with session.begin():
                await session.execute(
                    sql_text(f"DROP TABLE {self._table_name(collection_name)}")
                )
        logger.info(f"Deleted collection '{collection_name}'.")
        return True

    async def create_collection(
        self, collection_name: str, embedding_size: int, do_reset: bool = False
    ):
        """Create a collection table."""
        if do_reset:
            await self.delete_collection(collection_name)
            logger.info(f"Collection '{collection_name}' has been deleted.")

        if await self.is_collection_existed(collection_name):
            logger.info(f"Collection '{collection_name}' already exists.")
            return False

        size = embedding_size or self.default_vector_size
        query = sql_text(
            f"CREATE TABLE {self._table_name(collection_name)} ("
            f"{PgvectoTableSchemaEnum.ID.value} BIGSERIAL PRIMARY KEY, "
            f"{PgvectoTableSchemaEnum.TEXT.value} TEXT, "
            f"{PgvectoTableSchemaEnum.VECTOR.value} vector({size}), "
            f"{PgvectoTableSchemaEnum.CHUNK_ID.value} INTEGER, "
            f"{PgvectoTableSchemaEnum.METADATA.value} JSONB DEFAULT '{{}}', "
            f"FOREIGN KEY ({PgvectoTableSchemaEnum.CHUNK_ID.value}) REFERENCES chunks(chunk_id))"
        )
        async with self.db_client() as session:
            async with session.begin():
                await session.execute(query)

        logger.info(f"Created collection '{collection_name}' (size={size}).")
        return True

    async def is_index_existed(self, collection_name: str) -> bool:
        """Check whether a index exists."""
        async with self.db_client() as session:
            result = await session.execute(
                sql_text(
                    "SELECT 1 FROM pg_indexes WHERE indexname = :index_name AND tablename = :table_name"
                ),
                {
                    "index_name": self._get_index_name(collection_name),
                    "table_name": self._table_name(collection_name),
                },
            )
            return result.scalar_one_or_none() is not None

    async def create_vector_index(
        self,
        collection_name: str,
        index_type: str = PgVectorIndexTypeEnums.HNSW.value,
    ):
        """Create a vector index."""
        if await self.is_index_existed(collection_name):
            logger.info(f"Index '{collection_name}' already exists.")
            return False

        async with self.db_client() as session:
            async with session.begin():
                count_sql = f"SELECT COUNT(*) FROM {self._table_name(collection_name)}"
                count_res = await session.execute(sql_text(count_sql))
                count = count_res.scalar_one()
                if count < self.index_threshold:
                    logger.info(
                        f"Index '{collection_name}' cannot be created because the number of records is less than the threshold."
                    )
                    return False

                logger.info(
                    f"Starting to create index '{collection_name}' with type {index_type}"
                )
                await session.execute(
                    sql_text(
                        f"CREATE INDEX {self._get_index_name(collection_name)} ON {self._table_name(collection_name)} USING {index_type} ({PgvectoTableSchemaEnum.VECTOR.value} {self.distance_method})"
                    )
                )
        logger.info(
            f"Successfully created index '{collection_name}' with type {index_type}"
        )
        return True

    async def reset_vector_index(
        self,
        collection_name: str,
        index_type: str = PgVectorIndexTypeEnums.HNSW.value,
    ):
        index_name = self._get_index_name(collection_name)
        async with self.db_client() as session:
            async with session.begin():
                await session.execute(sql_text(f"DROP INDEX IF EXISTS {index_name}"))
                logger.info(f"Successfully dropped index '{index_name}'.")
        res = await self.create_vector_index(collection_name, index_type)
        logger.info(f"Index '{collection_name}' has been reset.")
        return res

    async def insert_one(
        self,
        collection_name: str,
        text: str,
        vector: list,
        metadata: dict = None,
        record_id: str = None,
    ):
        if not record_id:
            logger.error(f"Can not insert new record without chunk id")
            return False

        """Insert a single record."""
        return await self.insert_many(
            collection_name,
            texts=[text],
            vectors=[vector],
            metadata=[metadata],
            record_ids=[record_id],
        )

    async def insert_many(
        self,
        collection_name: str,
        texts: list,
        vectors: list,
        metadata: list = None,
        record_ids: list = None,
        batch_size: int = 50,
    ):
        """Insert many records in batches."""
        if not await self.is_collection_existed(collection_name):
            logger.error(f"Collection '{collection_name}' does not exist.")
            return False

        if not record_ids or len(record_ids) != len(texts):
            logger.error(
                f"Can not insert new record without chunk id or mismatching length"
            )
            return False

        if len(vectors) != len(record_ids):
            logger.error(f"Mismatching length of vectors and record_ids")
            return False

        if not metadata or len(metadata) == 0:
            metadata = [None] * len(texts)

        query = sql_text(
            f"INSERT INTO {self._table_name(collection_name)} "
            f"({PgvectoTableSchemaEnum.TEXT.value}, {PgvectoTableSchemaEnum.VECTOR.value}, {PgvectoTableSchemaEnum.METADATA.value}, {PgvectoTableSchemaEnum.CHUNK_ID.value}) "
            f"VALUES (:text, :vector, :metadata, :chunk_id)"
        )

        try:
            async with self.db_client() as session:
                async with session.begin():
                    for start in range(0, len(texts), batch_size):
                        end = start + batch_size
                        rows = [
                            {
                                "text": texts[i],
                                "vector": str(vectors[i]),
                                "metadata": json.dumps(
                                    metadata[i] or {}, ensure_ascii=False
                                ),
                                "chunk_id": record_ids[i],
                            }
                            for i in range(start, min(end, len(texts)))
                        ]
                        await session.execute(query, rows)
        except Exception:
            logger.exception(
                "Error while inserting records into PgVector (collection={} count={})",
                collection_name,
                len(texts),
            )
            return False

        logger.info(f"Inserted {len(texts)} records into '{collection_name}'.")
        await self.create_vector_index(collection_name)
        return True

    async def search_by_vector(
        self, collection_name: str, vector: list, limit: int
    ) -> List[RetrievedDocumentSchema]:
        """Return the closest records using cosine similarity."""
        if not await self.is_collection_existed(collection_name):
            logger.error(f"Collection '{collection_name}' does not exist.")
            return []

        query = sql_text(
            f"SELECT {PgvectoTableSchemaEnum.TEXT.value} as text, 1 - ({PgvectoTableSchemaEnum.VECTOR.value} <=> :vector) AS score "
            f"FROM {self._table_name(collection_name)} "
            f"ORDER BY score DESC "
            f"LIMIT :limit"
        )
        try:
            async with self.db_client() as session:
                result = await session.execute(
                    query, {"vector": str(vector), "limit": limit}
                )
                rows = result.fetchall()
        except Exception:
            logger.exception(
                "Error while searching PgVector (collection={} limit={})",
                collection_name,
                limit,
            )
            return []

        logger.debug(
            "PgVector search returned {} results (collection={})",
            len(rows),
            collection_name,
        )
        return [RetrievedDocumentSchema(text=row.text, score=row.score) for row in rows]
