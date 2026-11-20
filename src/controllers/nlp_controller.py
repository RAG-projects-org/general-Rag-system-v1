from .base_controller import BaseController
from src.routes.schemas.nlp_route_schema import PushRequestSchema
from src.models.db_schemas.project_schema import ProjectSchema
from src.models.db_schemas.data_chunks_schema import DataChunkSchema
from src.blocks.llm_block.llm_enum import DocumentTypeEnum
from typing import List
from loguru import logger
import json


class NLPController(BaseController):
    def __init__(self, vector_db_client, generation_client, embedding_client):
        super().__init__()

        self.vector_db_client = vector_db_client
        self.generation_client = generation_client
        self.embedding_client = embedding_client

    def create_collection_name(self, project_id: str):
        return f"collection_{project_id}".strip()

    def reset_vector_db_collection(self, project: ProjectSchema):
        collection_name = self.create_collection_name(project.project_id)
        return self.vector_db_client.delete_collection(collection_name)

    def get_vector_db_collection_info(self, project: ProjectSchema):
        collection_name = self.create_collection_name(project.project_id)
        collection_info = self.vector_db_client.get_collection_info(collection_name)
        return json.loads(json.dumps(collection_info, default=lambda x: x.__dict__))

    def index_into_vector_db(
        self,
        project: ProjectSchema,
        chunks: List[DataChunkSchema],
        do_reset: bool = False,
    ):
        # get collection name by project id
        collection_name = self.create_collection_name(project.project_id)

        # manage items
        texts = [chunk.chunk_text for chunk in chunks]
        metadata = [chunk.chunk_metadata for chunk in chunks]
        ids = [chunk.id for chunk in chunks]

        vectors = [
            self.embedding_client.embed_text(
                text, document_type=DocumentTypeEnum.DOCUMENT.value
            )
            for text in texts
        ]

        if not vectors or not vectors[0]:
            logger.error("Failed to generate embeddings for chunks")
            return 0

        actual_embedding_size = len(vectors[0])

        # create collection if not exists
        self.vector_db_client.create_collection(
            collection_name=collection_name,
            embedding_size=actual_embedding_size,
            do_reset=do_reset,
        )
        # insert in the vector db
        is_inserted = self.vector_db_client.insert_many(
            collection_name,
            vectors=vectors,
            texts=texts,
            metadata=metadata,
            record_ids=ids,
        )

        if not is_inserted:
            return 0

        return len(chunks)

    def search_vector_db(
        self,
        project: ProjectSchema,
        query: str,
        top_k: int = 5,
    ):
        collection_name = self.create_collection_name(project.project_id)
        vector = self.embedding_client.embed_text(
            query, document_type=DocumentTypeEnum.QUERY.value
        )
        if not vector:
            logger.error("Failed to generate embedding for query")
            return False

        search_results = self.vector_db_client.search_by_vector(
            collection_name, vector=vector, limit=top_k
        )

        if not search_results:
            logger.error("Failed to search in vector db")
            return False

        return json.loads(json.dumps(search_results, default=lambda x: x.__dict__))
