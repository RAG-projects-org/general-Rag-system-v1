from langchain_core.documents.base import Document
from langchain_core.documents.base import Document
from fastapi import APIRouter, Depends, UploadFile, status, Request
from fastapi.responses import JSONResponse
from src.helpers.config import Settings, get_settings
from src.controllers import DataController, ProcessController, NLPController
from src.models.project_data_base_model import ProjectDataBaseModel
from src.models.chunk_data_base_model import ChunkDataBaseModel
from src.models.asset_data_base_model import AssetDataBaseModel
from src.models.db_schemas.rag_data_postgres.schemas import Chunks, Assets
from src.models.enums.asset_type_enum import AssetTypeEnum

from src.routes.schemas.data_route_schema import ProcessRequest
from src.models.enums.response_enum import ResponseSignal


from pathlib import Path
import aiofiles
from loguru import logger
import os

data_router = APIRouter(
    prefix="/api/v1/data",
    tags=["api_v1", "data"],
)


@data_router.post("/upload/{project_id}")
async def upload_data(
    request: Request,
    project_id: int,
    file: UploadFile,
    settings: Settings = Depends(get_settings),
):
    project_model = await ProjectDataBaseModel.create_instance(
        db_client=request.app.state.db_client
    )

    project = await project_model.get_project_or_create_one(project_id=project_id)

    data_controller = DataController()
    is_vaild, result_signal = data_controller.validate_uploaded_file(file)

    if not is_vaild:
        logger.info(f"Invalid file: {str(result_signal)}")
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST, content={"signal": result_signal}
        )

    file_path, file_id = data_controller.generate_unique_file_path(
        orig_file_name=file.filename, project_id=project_id
    )

    try:
        async with aiofiles.open(file_path, "wb") as f:
            while chunk := await file.read(settings.FILE_DEFAULT_CHUNK_SIZE):
                await f.write(chunk)
    except Exception as e:
        logger.error(f"Error while uploading file: {str(e)}")
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": ResponseSignal.FILE_UPLOAD_FAILED.value},
        )

    asset_model = await AssetDataBaseModel.create_instance(
        db_client=request.app.state.db_client
    )
    asset_schema = Assets(
        asset_project_id=project.project_id,
        asset_type=AssetTypeEnum.FILE.value,
        asset_name=file_id,
        asset_size=os.path.getsize(file_path),
    )
    asset_record = await asset_model.create_asset(asset_schema)

    return {"signal": result_signal, "file_id": str(asset_record.asset_name)}


@data_router.post("/process/{project_id}")
async def process_endpoint(
    request: Request, project_id: int, process_request: ProcessRequest
):
    file_id = process_request.file_id
    chunk_size = process_request.chunk_size
    overlap_size = process_request.overlap_size
    do_reset = process_request.do_reset

    project_model = await ProjectDataBaseModel.create_instance(
        db_client=request.app.state.db_client
    )
    chunk_db_model = await ChunkDataBaseModel.create_instance(
        db_client=request.app.state.db_client
    )

    asset_model = await AssetDataBaseModel.create_instance(
        db_client=request.app.state.db_client
    )

    project = await project_model.get_project_or_create_one(project_id=project_id)

    process_controller = ProcessController(project_id=project_id)

    nlp_controller = NLPController(
        vector_db_client=request.app.state.vector_db_client,
        generation_client=request.app.state.generation_client,
        embedding_client=request.app.state.embedding_client,
        template_parser=request.app.state.template_parser,
    )
    project_files_ids = {}
    if file_id:
        asset_record = await asset_model.get_asset_by_name(
            asset_project_id=project.project_id, asset_name=file_id
        )
        if asset_record is None:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"signal": ResponseSignal.FILE_NOT_FOUND.value},
            )
        project_files_ids = {str(asset_record.asset_id): str(asset_record.asset_name)}
    else:
        project_files = await asset_model.get_all_project_assets(
            asset_project_id=project.project_id, asset_type=AssetTypeEnum.FILE.value
        )
        project_files_ids = {
            str(file.asset_id): str(file.asset_name) for file in project_files
        }

    if len(project_files_ids) == 0:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": ResponseSignal.NO_FILES_TO_PROCESS.value},
        )

    if do_reset == 1:
        collection_name = nlp_controller.create_collection_name(
            project_id=project.project_id
        )
        _ = await request.app.state.vector_db_client.delete_collection(
            collection_name=collection_name
        )
        await chunk_db_model.delete_chunks_by_project_id(project.project_id)
        logger.info(f"Chunks deleted for project: {project.project_id}")

    no_recoreds = 0
    no_files_processed = 0
    for asset_id, file_id in project_files_ids.items():
        file_content = process_controller.get_file_content(file_id=file_id)

        if file_content is None:
            logger.error(f"File content not found for file: {file_id}")
            continue

        file_chunks = process_controller.process_file_content(
            file_content=file_content,
            file_id=file_id,
            chunk_size=chunk_size,
            overlap_size=overlap_size,
        )

        if file_chunks is None or len(file_chunks) == 0:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"signal": ResponseSignal.PROCESSING_FAILED.value},
            )

        file_chunks_recorder = [
            Chunks(
                chunk_text=chunk.page_content,
                chunk_metadata=chunk.metadata,
                chunk_order=i + 1,
                chunk_project_id=project.project_id,
                chunk_asset_id=int(asset_id),
            )
            for i, chunk in enumerate(file_chunks)
        ]

        no_recoreds += await chunk_db_model.insert_many_chunks(file_chunks_recorder)
        no_files_processed += 1

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "signal": ResponseSignal.PROCESSING_SUCCESS.value,
            "inserted_chunks": no_recoreds,
            "files_processed": no_files_processed,
        },
    )
