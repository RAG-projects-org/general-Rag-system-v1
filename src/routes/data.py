from fastapi import APIRouter, Depends, UploadFile, status
from fastapi.responses import JSONResponse 
from src.helpers.config import Settings, get_settings
from src.controllers import DataController , ProjectController

data_router = APIRouter(
    prefix="/api/v1/data",
    tags=["api_v1" , "data"],
)


@data_router.post("/upload/{project_id}")
async def upload_data(project_id: str, file: UploadFile , 
                        settings: Settings = Depends(get_settings)):

            is_vaild , result_signal = DataController().validate_uploaded_file(file)

            if not is_vaild:
                return JSONResponse(
                    status_code = status.HTTP_400_BAD_REQUEST,
                    content={
                        "signal" : result_signal    
                    }
                )

            project_path = ProjectController().get_project_path(project_id)


            return {
                "signal": result_signal,
                "project_path" : project_path 
            }


    
    


