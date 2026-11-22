from .base_data_base_model import BaseDataBaseModel
from .db_schemas.rag_data_postgres.schemas import Chunks as DataChunkSchema
from .enums.data_base_enum import DataBaseEnum
from bson.objectid import ObjectId
from pymongo import InsertOne


class ChunkDataBaseModel(BaseDataBaseModel):
    def __init__(self, db_client: object):
        super().__init__(db_client=db_client)
        self.collection = self.db_client[DataBaseEnum.COLLECTION_CHUNK_NAME.value]

    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        await instance.init_collection()
        return instance

    async def init_collection(self):
        all_collections = await self.db_client.list_collection_names()
        if DataBaseEnum.COLLECTION_CHUNK_NAME.value not in all_collections:
            self.collection = self.db_client[DataBaseEnum.COLLECTION_CHUNK_NAME.value]
            indexes = DataChunkSchema.get_indexes()

            for index in indexes:
                await self.collection.create_index(
                    index.get("key"),
                    name=index.get("name"),
                    unique=index.get("unique", False),
                )

    async def create_chunk(self, chunk: DataChunkSchema):
        result = await self.collection.insert_one(
            chunk.model_dump(by_alias=True, exclude_none=True)
        )
        chunk.chunk_id = result.inserted_id
        return chunk

    # all chunkfind
    async def get_chunk(self, chunk_id):
        result = await self.collection.find_one({"_id": ObjectId(chunk_id)})

        if result is None:
            return None

        return DataChunkSchema(**result)

    async def insert_many_chunks(self, chunks: list, batch_size: int = 100):
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i : i + batch_size]

            operations = [
                InsertOne(chunk.model_dump(by_alias=True, exclude_none=True))
                for chunk in batch_chunks
            ]

            await self.collection.bulk_write(operations)

        return len(chunks)

    async def delete_chunks_by_project_id(self, project_id: ObjectId):
        result = await self.collection.delete_many({"chunk_project_id": project_id})

        return result.deleted_count

    async def get_project_chunks(
        self, project_id: ObjectId, page_no: int = 1, page_size: int = 100
    ):
        skip = (page_no - 1) * page_size
        limit = page_size

        cursor = (
            self.collection.find({"chunk_project_id": project_id})
            .skip(skip)
            .limit(limit)
        )
        chunks = await cursor.to_list(length=limit)

        return [DataChunkSchema(**chunk) for chunk in chunks]
