from .base_controller import BaseController
from src.routes.schemas.nlp_route_schema import PushRequestSchema
from src.models.db_schemas.rag_data_postgres.schemas import Projects, Chunks
from src.blocks.llm_block.llm_enum import DocumentTypeEnum
from typing import List
from loguru import logger
import json


class NLPController(BaseController):
    def __init__(
        self, vector_db_client, generation_client, embedding_client, template_parser
    ):
        super().__init__()

        self.vector_db_client = vector_db_client
        self.generation_client = generation_client
        self.embedding_client = embedding_client
        self.template_parser = template_parser

    def create_collection_name(self, project_id: str):
        return f"collection_{self.vector_db_client.default_vector_size}_{project_id}".strip()

    async def reset_vector_db_collection(self, project: Projects):
        collection_name = self.create_collection_name(project.project_id)
        return await self.vector_db_client.delete_collection(collection_name)

    async def get_vector_db_collection_info(self, project: Projects):
        collection_name = self.create_collection_name(project.project_id)
        collection_info = await self.vector_db_client.get_collection_info(
            collection_name
        )
        return json.loads(json.dumps(collection_info, default=lambda x: x.__dict__))

    async def index_into_vector_db(
        self,
        project: Projects,
        chunks: List[Chunks],
        do_reset: bool = False,
    ):
        # get collection name by project id
        collection_name = self.create_collection_name(project.project_id)

        # manage items
        texts = [chunk.chunk_text for chunk in chunks]
        metadata = [chunk.chunk_metadata for chunk in chunks]
        ids = [chunk.chunk_id for chunk in chunks]

        vectors = self.embedding_client.embed_text(
            texts, document_type=DocumentTypeEnum.DOCUMENT.value
        )

        if not vectors or not vectors[0]:
            logger.error("Failed to generate embeddings for chunks")
            return 0

        actual_embedding_size = len(vectors[0])

        # create collection if not exists
        await self.vector_db_client.create_collection(
            collection_name=collection_name,
            embedding_size=actual_embedding_size,
            do_reset=do_reset,
        )
        # insert in the vector db
        is_inserted = await self.vector_db_client.insert_many(
            collection_name,
            vectors=vectors,
            texts=texts,
            metadata=metadata,
            record_ids=ids,
        )

        if not is_inserted:
            return 0

        return len(chunks)

    async def search_vector_db(
        self,
        project: Projects,
        query: str,
        top_k: int = 5,
    ):
        query_vector = None
        collection_name = self.create_collection_name(project.project_id)
        vectors = self.embedding_client.embed_text(
            query, document_type=DocumentTypeEnum.QUERY.value
        )
        if not vectors:
            logger.error("Failed to generate embedding for query")
            return False

        if isinstance(vectors, list) and len(vectors) > 0:
            query_vector = vectors[0]
        else:
            query_vector = vectors

        search_results = await self.vector_db_client.search_by_vector(
            collection_name, vector=query_vector, limit=top_k
        )

        if not search_results:
            logger.error("Failed to search in vector db")
            return False

        return search_results

    async def answer_rag_question(
        self,
        project: Projects,
        query: str,
        top_k: int = 5,
    ):
        answer, full_prompt, chat_history = None, None, None
        # search in vector db
        search_results = await self.search_vector_db(project, query, top_k)
        if not search_results:
            return answer, full_prompt, chat_history

        # constract llm prompt
        system_prompt = self.template_parser.get(
            "rag",
            "system_prompt",
        )

        documents_prompts = "\n".join(
            [
                self.template_parser.get(
                    "rag",
                    "documents_prompt",
                    {"chunk_text": search_result.text, "doc_num": index + 1},
                )
                for index, search_result in enumerate(search_results)
            ]
        )

        footer_prompt = self.template_parser.get(
            "rag", "footer_prompt", {"query": query}
        )

        system_role = (
            self.generation_client.enums.SYSTEM.value
            if hasattr(self.generation_client.enums, "SYSTEM")
            else "system"
        )
        chat_history = [
            self.generation_client.contruct_prompt(
                prompt=system_prompt, role=system_role
            )
        ]

        full_prompt = "\n".join([documents_prompts, footer_prompt])
        # generate the answer
        answer = self.generation_client.generate_text(full_prompt, chat_history)
        return answer, full_prompt, chat_history
