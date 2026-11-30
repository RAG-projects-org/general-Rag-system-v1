from src.controllers.base_controller import BaseController
from loguru import logger
from pathlib import Path


class ProjectController(BaseController):
    
    def __init__(self):
        super().__init__()

    def get_project_path(self, project_id: int):

        project_dir = Path(self.files_dir / str(project_id))
        if not project_dir.exists():
            project_dir.mkdir(parents=True, exist_ok=True)
            logger.debug(
                "Created project directory (project_id={} path={})",
                project_id,
                project_dir,
            )

        return project_dir
