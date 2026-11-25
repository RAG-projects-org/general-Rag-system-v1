from src.controllers.base_controller import BaseController
from fastapi import UploadFile
from src.models import ResponseSignal
from pathlib import Path


class ProjectController(BaseController):
    
    def __init__(self):
        super().__init__()

    def get_project_path(self, project_id: int):

        project_dir = Path(self.files_dir / str(project_id))
        project_dir.mkdir(parents=True, exist_ok=True)

        return project_dir
