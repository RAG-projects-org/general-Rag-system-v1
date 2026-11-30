from typing import List, Optional
from loguru import logger
from sqlalchemy import delete, select, func

from .base_data_base_model import BaseDataBaseModel
from .db_schemas.rag_data_postgres.schemas import Chunks as DataChunkSchema


class ChunkDataBaseModel(BaseDataBaseModel):
    """Repository for PostgreSQL chunk operations."""

    def __init__(self, db_client: object):
        super().__init__(db_client=db_client)

    @classmethod
    async def create_instance(cls, db_client: object) -> "ChunkDataBaseModel":
        return cls(db_client)

    async def create_chunk(self, chunk: DataChunkSchema) -> DataChunkSchema:
        """Persist a single chunk record."""
        async with self.get_session() as session:
            session.add(chunk)
            await session.commit()
            await session.refresh(chunk)
            return chunk

    async def get_chunk(self, chunk_id: int) -> Optional[DataChunkSchema]:
        """Fetch a single chunk by ID."""
        async with self.get_session() as session:
            result = await session.execute(
                select(DataChunkSchema).filter(DataChunkSchema.chunk_id == chunk_id)
            )
            return result.scalar_one_or_none()

    async def insert_many_chunks(
        self, chunks: List[DataChunkSchema], batch_size: int = 100
    ) -> int:
        """Insert multiple chunks in batches."""
        async with self.get_session() as session:
            for i in range(0, len(chunks), batch_size):
                batch_chunks = chunks[i : i + batch_size]
                session.add_all(batch_chunks)
                await session.flush()
            await session.commit()
            logger.debug(
                "Inserted {} chunk records into DB (batch_size={})",
                len(chunks),
                batch_size,
            )
            return len(chunks)

    async def delete_chunks_by_project_id(self, project_id: int) -> int:
        """Delete all chunks belonging to a project and return the deleted count."""
        async with self.get_session() as session:
            result = await session.execute(
                delete(DataChunkSchema).filter(
                    DataChunkSchema.chunk_project_id == project_id
                )
            )
            await session.commit()
            logger.debug(
                "Deleted {} chunk records from DB (project_id={})",
                result.rowcount,
                project_id,
            )
            return result.rowcount

    async def get_project_chunks(
        self, project_id: int, page_no: int = 1, page_size: int = 100
    ) -> List[DataChunkSchema]:
        """Fetch paginated chunks for a given project."""
        skip = (page_no - 1) * page_size
        limit = page_size

        async with self.get_session() as session:
            result = await session.execute(
                select(DataChunkSchema)
                .filter(DataChunkSchema.chunk_project_id == project_id)
                .offset(skip)
                .limit(limit)
            )
            return list(result.scalars().all())

    async def get_total_project_chunks_count(self, project_id: int) -> int:
        """Count chunks for a given project."""
        async with self.get_session() as session:
            result = await session.execute(
                select(func.count(DataChunkSchema.chunk_id)).filter(
                    DataChunkSchema.chunk_project_id == project_id
                )
            )
            return result.scalar_one_or_none()
