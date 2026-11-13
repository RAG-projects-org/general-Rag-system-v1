from fastapi import APIRouter, Depends, UploadFile
from src.helpers.config import Settings, get_settings
from src.controllers import DataController

data_router = APIRouter(
    prefix="/api/v1/data",
    tags=["api_v1" , "data"],
)


@data_router.post("/upload/{project_id}")
async def upload_data(project_id: str, file: UploadFile , 
                        settings: Settings = Depends(get_settings)):

            is_vaild , result_signal = DataController().validate_uploaded_file(file)

            return {
                "signal": result_signal
            }


    
    


