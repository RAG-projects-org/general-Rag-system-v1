from fastapi import APIRouter, Depends, UploadFile, status, Request, File
from fastapi.responses import JSONResponse
from src.helpers.config import Settings, get_settings
from loguru import logger
from src.routes.schemas.nlp_route_schema import PushRequestSchema, SearchRequestSchema
from src.models.project_data_base_model import ProjectDataBaseModel
from src.models.chunk_data_base_model import ChunkDataBaseModel
from src.controllers import NLPController

from tqdm.auto import tqdm

nlp_router = APIRouter(prefix="/api/v1/nlp", tags=["api_v1", "NLP"])


@nlp_router.post("/index/push/{project_id}")
async def index_project(
    request: Request, project_id: int, push_request: PushRequestSchema
):
    logger.info(
        "Vector indexing requested (project_id={} do_reset={})",
        project_id,
        push_request.do_reset,
    )

    project_model = await ProjectDataBaseModel.create_instance(
        db_client=request.app.state.db_client
    )

    chunk_model = await ChunkDataBaseModel.create_instance(
        db_client=request.app.state.db_client,
    )

    project = await project_model.get_project_or_create_one(project_id=project_id)

    if not project:
        logger.warning("Project not found for indexing (project_id={})", project_id)
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"message": "Project not found"},
        )

    nlp_controller = NLPController(
        vector_db_client=request.app.state.vector_db_client,
        generation_client=request.app.state.generation_client,
        embedding_client=request.app.state.embedding_client,
        template_parser=request.app.state.template_parser,
    )

    has_records = True
    page_no = 1
    inserted_chunks_count = 0

    # create collection if not exists
    collection_name = nlp_controller.create_collection_name(
        project_id=project.project_id
    )

    _ = await request.app.state.vector_db_client.create_collection(
        collection_name=collection_name,
        embedding_size=request.app.state.embedding_client.embedding_size,
        do_reset=push_request.do_reset,
    )

    # setup batching with progress bar
    total_project_chunks_count = await chunk_model.get_total_project_chunks_count(
        project_id=project.project_id
    )
    logger.info(
        "Starting vector indexing batches (project_id={} collection={} total_chunks={})",
        project.project_id,
        collection_name,
        total_project_chunks_count,
    )
    pbar = tqdm(total=total_project_chunks_count, desc="Vector Indexing", position=0)

    try:
        while has_records:
            page_chunks = await chunk_model.get_project_chunks(
                project_id=project.project_id, page_no=page_no, page_size=50
            )

            if not page_chunks:
                has_records = False
                break

            is_inserted = await nlp_controller.index_into_vector_db(
                project=project,
                chunks=page_chunks,
            )

            if not is_inserted:
                logger.error(
                    "Failed to index chunk batch (project_id={} page_no={} batch_size={})",
                    project_id,
                    page_no,
                    len(page_chunks),
                )
                return JSONResponse(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    content={"message": "Failed to index project"},
                )

            logger.debug(
                "Indexed chunk batch (project_id={} page_no={} inserted={})",
                project_id,
                page_no,
                is_inserted,
            )
            inserted_chunks_count += is_inserted
            page_no += 1
            pbar.update(len(page_chunks))
    finally:
        pbar.close()

    logger.info(
        "Project indexing completed (project_id={} collection={} inserted_chunks_count={})",
        project.project_id,
        collection_name,
        inserted_chunks_count,
    )

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "message": "Project indexed successfully",
            "inserted_chunks_count": inserted_chunks_count,
        },
    )


@nlp_router.get("/index/info/{project_id}")
async def get_project_index_info(request: Request, project_id: int):
    logger.debug("Fetching vector index info (project_id={})", project_id)
    project_model = await ProjectDataBaseModel.create_instance(
        db_client=request.app.state.db_client
    )

    project = await project_model.get_project_or_create_one(project_id=project_id)

    if not project:
        logger.warning("Project not found for index info (project_id={})", project_id)
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"message": "Project not found"},
        )

    nlp_controller = NLPController(
        vector_db_client=request.app.state.vector_db_client,
        generation_client=request.app.state.generation_client,
        embedding_client=request.app.state.embedding_client,
        template_parser=request.app.state.template_parser,
    )

    index_info = await nlp_controller.get_vector_db_collection_info(project=project)
    logger.info("Retrieved vector index info (project_id={})", project.project_id)

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "message": "Project index info",
            "index_info": index_info,
        },
    )


@nlp_router.post("/index/search/{project_id}")
async def search_project_index(
    request: Request, project_id: int, search_request: SearchRequestSchema
):
    logger.info(
        "Vector search requested (project_id={} top_k={} query_len={})",
        project_id,
        search_request.top_k,
        len(search_request.query),
    )

    project_model = await ProjectDataBaseModel.create_instance(
        db_client=request.app.state.db_client
    )

    project = await project_model.get_project_or_create_one(project_id=project_id)

    if not project:
        logger.warning("Project not found for search (project_id={})", project_id)
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"message": "Project not found"},
        )

    nlp_controller = NLPController(
        vector_db_client=request.app.state.vector_db_client,
        generation_client=request.app.state.generation_client,
        embedding_client=request.app.state.embedding_client,
        template_parser=request.app.state.template_parser,
    )

    search_results = await nlp_controller.search_vector_db(
        project=project, query=search_request.query, top_k=search_request.top_k
    )

    if not search_results:
        logger.warning(
            "No vector search results found (project_id={} top_k={})",
            project_id,
            search_request.top_k,
        )
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"message": "No search results found"},
        )

    logger.info(
        "Vector search completed (project_id={} results_count={})",
        project.project_id,
        len(search_results),
    )

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "message": "Project search results",
            "search_results": [
                search_result.dict() for search_result in search_results
            ],
        },
    )


@nlp_router.post("/index/answer/{project_id}")
async def answer_project_index(
    request: Request, project_id: int, search_request: SearchRequestSchema
):
    logger.info(
        "RAG answer requested (project_id={} top_k={} query_len={})",
        project_id,
        search_request.top_k,
        len(search_request.query),
    )

    project_model = await ProjectDataBaseModel.create_instance(
        db_client=request.app.state.db_client
    )

    project = await project_model.get_project_or_create_one(project_id=project_id)

    if not project:
        logger.warning("Project not found for RAG answer (project_id={})", project_id)
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"message": "Project not found"},
        )

    nlp_controller = NLPController(
        vector_db_client=request.app.state.vector_db_client,
        generation_client=request.app.state.generation_client,
        embedding_client=request.app.state.embedding_client,
        template_parser=request.app.state.template_parser,
    )

    query_results, full_prompt, chat_history = await nlp_controller.answer_rag_question(
        project=project, query=search_request.query, top_k=search_request.top_k
    )

    if not query_results:
        logger.warning(
            "RAG answer generation returned no result (project_id={})", project_id
        )
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"message": "RAG answer error"},
        )

    logger.info(
        "RAG answer generated successfully (project_id={} answer_len={})",
        project.project_id,
        len(query_results),
    )

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "message": "RAG answer",
            "query_results": query_results,
            "full_prompt": full_prompt,
            "chat_history": chat_history,
        },
    )
