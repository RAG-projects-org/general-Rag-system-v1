import os

import aiofiles
from fastapi import APIRouter, Depends, Request, UploadFile, status
from fastapi.responses import JSONResponse
from loguru import logger

from src.controllers import DataController
from src.helpers.config import Settings, get_settings
from src.models.asset_data_base_model import AssetDataBaseModel
from src.models.db_schemas.rag_data_postgres.schemas import Assets
from src.models.enums.asset_type_enum import AssetTypeEnum
from src.models.enums.response_enum import ResponseSignal
from src.models.project_data_base_model import ProjectDataBaseModel
from src.routes.schemas.data_route_schema import ProcessRequest
from src.tasks.file_processing import process_project_files
from src.tasks.process_workflow import process_and_push_to_vector_db_workflow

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
    """Validate, persist, and register an uploaded file for a project."""
    logger.info(
        "File upload requested (project_id={} filename={} content_type={} size={})",
        project_id,
        file.filename,
        file.content_type,
        file.size,
    )

    project_model = await ProjectDataBaseModel.create_instance(
        db_client=request.app.state.db_client
    )

    project = await project_model.get_project_or_create_one(project_id=project_id)

    data_controller = DataController()
    is_valid, result_signal = data_controller.validate_uploaded_file(file)

    if not is_valid:
        logger.warning(
            "Uploaded file rejected (project_id={} filename={} reason={})",
            project_id,
            file.filename,
            result_signal,
        )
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
    except Exception:
        logger.exception(
            "Failed to persist uploaded file (project_id={} filename={} target_path={})",
            project_id,
            file.filename,
            file_path,
        )
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": ResponseSignal.FILE_UPLOAD_FAILED.value},
        )

    file_size_bytes = os.path.getsize(file_path)
    asset_model = await AssetDataBaseModel.create_instance(
        db_client=request.app.state.db_client
    )
    asset_schema = Assets(
        asset_project_id=project.project_id,
        asset_type=AssetTypeEnum.FILE.value,
        asset_name=file_id,
        asset_size=file_size_bytes,
    )
    asset_record = await asset_model.create_asset(asset_schema)

    logger.info(
        "File uploaded successfully (project_id={} file_id={} asset_id={} size_bytes={})",
        project.project_id,
        asset_record.asset_name,
        asset_record.asset_id,
        file_size_bytes,
    )

    return {"signal": result_signal, "file_id": str(asset_record.asset_name)}


@data_router.post("/process/{project_id}")
async def process_endpoint(
    project_id: int,
    process_request: ProcessRequest,
):
    """Enqueue background processing for one or all files in a project."""
    logger.info(
        "File processing requested (project_id={} file_id={} chunk_size={} overlap_size={} do_reset={})",
        project_id,
        process_request.file_id,
        process_request.chunk_size,
        process_request.overlap_size,
        process_request.do_reset,
    )

    task = process_project_files.delay(
        project_id=project_id,
        file_id=process_request.file_id,
        chunk_size=process_request.chunk_size,
        overlap_size=process_request.overlap_size,
        do_reset=process_request.do_reset,
    )

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "signal": ResponseSignal.FILE_PROCESSING_REQUESTED.value,
            "task_id": task.id,
        },
    )


@data_router.post("/process-and-push-to-vector-db/{project_id}")
async def process_and_push_to_vector_db_endpoint(
    project_id: int,
    process_request: ProcessRequest,
):
    """Enqueue background processing and vector DB indexing for a project."""
    logger.info(
        "Process and push to vector DB requested (project_id={} file_id={} chunk_size={} overlap_size={} do_reset={})",
        project_id,
        process_request.file_id,
        process_request.chunk_size,
        process_request.overlap_size,
        process_request.do_reset,
    )

    workflow_result = process_and_push_to_vector_db_workflow(
        project_id=project_id,
        file_id=process_request.file_id,
        do_reset=bool(process_request.do_reset),
        chunk_size=process_request.chunk_size,
        overlap_size=process_request.overlap_size,
    )

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content=workflow_result,
    )
