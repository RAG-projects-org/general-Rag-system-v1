from fastapi import APIRouter, Depends, UploadFile, status
from fastapi.responses import JSONResponse 
from src.helpers.config import Settings, get_settings
from src.controllers import DataController 
from src.models import ResponseSignal

from src.routes.schemas.data_route_schema import ProcessRequest

from pathlib import Path
import aiofiles
from loguru import logger

data_router = APIRouter(
    prefix="/api/v1/data",
    tags=["api_v1" , "data"],
)


@data_router.post("/upload/{project_id}")
async def upload_data(project_id: str, file: UploadFile , 
                        settings: Settings = Depends(get_settings)):

            data_controller = DataController()
            is_vaild , result_signal = data_controller.validate_uploaded_file(file)

            if not is_vaild:
                logger.info(f"Invalid file: {str(result_signal)}")    
                return JSONResponse(
                    status_code = status.HTTP_400_BAD_REQUEST,
                    content={
                        "signal" : result_signal    
                    }
                )

            file_path, file_id =  data_controller.generate_unique_file_path(
                    orig_file_name=file.filename ,
                    project_id=project_id     
            )

            try:
                async with aiofiles.open(file_path, "wb") as f:
                    while chunk := await file.read(settings.FILE_DEFAULT_CHUNK_SIZE ):
                        await f.write(chunk)
            except Exception as e:
                logger.error(f"Error while uploading file: {str(e)}")
                return JSONResponse(
                    status_code = status.HTTP_400_BAD_REQUEST,
                    content={
                        "signal" : ResponseSignal.FILE_UPLOAD_FAILED.value    
                    }
                )

            return {
                "signal": result_signal,
                "file_id" : file_id 
            }


    
@data_router.post("/process/{project_id}")
async def files_processing(project_id: str , request: ProcessRequest):
    file_id = request.file_id

    return file_id

    
    


