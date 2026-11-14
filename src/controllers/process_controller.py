from .base_controller import BaseController
from .project_controller import ProjectController 

class ProcessController(BaseController):
    
    def __init__(self , project_id: str):
        super().__init__()


        self.project_id = project_id
        self.project_path = ProjectController().get_project_path(project_id)



    

