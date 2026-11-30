from .base_controller import BaseController
from src.routes.schemas.nlp_route_schema import PushRequestSchema
from src.models.db_schemas.rag_data_postgres.schemas import Projects, Chunks
from src.blocks.llm_block.llm_enum import DocumentTypeEnum
from src.helpers.tracing import (
    observe,
    propagate_attributes,
    update_current_span,
)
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
        logger.info(
            "Resetting vector DB collection (project_id={} collection={})",
            project.project_id,
            collection_name,
        )
        return await self.vector_db_client.delete_collection(collection_name)

    async def get_vector_db_collection_info(self, project: Projects):
        collection_name = self.create_collection_name(project.project_id)
        logger.debug(
            "Querying vector DB collection info (project_id={} collection={})",
            project.project_id,
            collection_name,
        )
        collection_info = await self.vector_db_client.get_collection_info(
            collection_name
        )
        return json.loads(json.dumps(collection_info, default=lambda x: x.__dict__))

    @observe(name="rag-index-chunks", capture_input=False, capture_output=False)
    async def index_into_vector_db(
        self,
        project: Projects,
        chunks: List[Chunks],
        do_reset: bool = False,
    ):
        # get collection name by project id
        collection_name = self.create_collection_name(project.project_id)
        update_current_span(
            input={
                "project_id": project.project_id,
                "collection": collection_name,
                "chunk_count": len(chunks),
                "do_reset": do_reset,
            },
            metadata={"project_id": project.project_id, "collection": collection_name},
        )

        # manage items
        texts = [chunk.chunk_text for chunk in chunks]
        metadata = [chunk.chunk_metadata for chunk in chunks]
        ids = [chunk.chunk_id for chunk in chunks]

        vectors = self.embedding_client.embed_text(
            texts, document_type=DocumentTypeEnum.DOCUMENT.value
        )

        if not vectors or not vectors[0]:
            update_current_span(
                output={"inserted_chunks": 0},
                level="ERROR",
                status_message="Failed to generate embeddings for chunks",
            )
            logger.error(
                "Failed to generate embeddings for chunks (project_id={} chunk_count={})",
                project.project_id,
                len(chunks),
            )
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
            update_current_span(
                output={"inserted_chunks": 0},
                level="ERROR",
                status_message="Failed to insert vectors into vector DB",
            )
            logger.error(
                "Failed to insert vectors into vector DB (project_id={} collection={} chunk_count={})",
                project.project_id,
                collection_name,
                len(chunks),
            )
            return 0

        update_current_span(
            output={
                "inserted_chunks": len(chunks),
                "embedding_dim": actual_embedding_size,
            }
        )
        return len(chunks)

    @observe(
        name="rag-retrieve",
        as_type="retriever",
        capture_input=False,
        capture_output=False,
    )
    async def search_vector_db(
        self,
        project: Projects,
        query: str,
        top_k: int = 5,
    ):
        query_vector = None
        collection_name = self.create_collection_name(project.project_id)
        update_current_span(
            input={"query": query, "top_k": top_k},
            metadata={"project_id": project.project_id, "collection": collection_name},
        )
        vectors = self.embedding_client.embed_text(
            query, document_type=DocumentTypeEnum.QUERY.value
        )
        if not vectors:
            update_current_span(
                output={"hits": 0, "documents": []},
                level="ERROR",
                status_message="Failed to generate embedding for query",
            )
            logger.error(
                "Failed to generate embedding for query (project_id={} collection={})",
                project.project_id,
                collection_name,
            )
            return False

        if isinstance(vectors, list) and len(vectors) > 0:
            query_vector = vectors[0]
        else:
            query_vector = vectors

        search_results = await self.vector_db_client.search_by_vector(
            collection_name, vector=query_vector, limit=top_k
        )

        if not search_results:
            update_current_span(
                output={"hits": 0, "documents": []},
                level="WARNING",
                status_message="Vector DB search returned no results",
            )
            logger.warning(
                "Vector DB search returned no results (project_id={} collection={} top_k={})",
                project.project_id,
                collection_name,
                top_k,
            )
            return False

        update_current_span(
            output={
                "hits": len(search_results),
                "documents": [
                    {
                        "score": getattr(doc, "score", None),
                        "text_preview": getattr(doc, "text", "")[:300],
                    }
                    for doc in search_results
                ],
            }
        )
        logger.debug(
            "Vector DB search succeeded (project_id={} collection={} hits={})",
            project.project_id,
            collection_name,
            len(search_results),
        )
        return search_results

    @observe(name="rag-answer-pipeline", capture_input=False, capture_output=False)
    async def answer_rag_question(
        self,
        project: Projects,
        query: str,
        top_k: int = 5,
    ):
        update_current_span(
            input={"query": query, "top_k": top_k},
            metadata={"project_id": project.project_id, "top_k": top_k},
        )
        with propagate_attributes(
            trace_name="rag-answer-pipeline",
            metadata={"project_id": str(project.project_id), "top_k": str(top_k)},
            tags=["rag"],
        ):
            answer, full_prompt, chat_history = None, None, None
            # search in vector db
            search_results = await self.search_vector_db(project, query, top_k)
            if not search_results:
                update_current_span(
                    output={"answer": None, "retrieved_docs": 0},
                    level="WARNING",
                    status_message="No retrieved context available for RAG answer",
                )
                logger.warning(
                    "Cannot generate RAG answer without retrieved context (project_id={})",
                    project.project_id,
                )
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
            logger.debug(
                "Invoking LLM generation for RAG answer (project_id={} context_docs={} prompt_chars={})",
                project.project_id,
                len(search_results),
                len(full_prompt),
            )
            # generate the answer
            answer = self.generation_client.generate_text(full_prompt, chat_history)
            if not answer:
                update_current_span(
                    output={"answer": None, "retrieved_docs": len(search_results)},
                    level="ERROR",
                    status_message="LLM returned empty RAG answer",
                )
                logger.error(
                    "LLM returned empty RAG answer (project_id={})", project.project_id
                )
                return answer, full_prompt, chat_history

            update_current_span(
                output={
                    "answer": answer,
                    "retrieved_docs": len(search_results),
                }
            )
            return answer, full_prompt, chat_history
