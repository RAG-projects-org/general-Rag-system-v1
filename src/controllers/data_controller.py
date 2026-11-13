from src.controllers.base_controller import BaseController
from fastapi import UploadFile

class DataController(BaseController):
    
    def __init__(self):
        super().__init__()  

        self.size_scale = 1048576  # convert MB to bytes

    def validate_uploaded_file(self, file: UploadFile ):
        content_type = file.content_type
        file_size = file.size

        print(f"file type : {content_type}")
        print(f"file size : {file_size}")


        if content_type not in self.app_settings.FILE_ALLOWED_TYPES:
            return False  , "file type not supported"

        if file_size > self.app_settings.FILE_MAX_SIZE * self.size_scale:
            return False , "file size is too big"

        return True , "success"



        

