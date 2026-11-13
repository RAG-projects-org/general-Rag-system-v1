from src.helpers.config import Settings, get_settings
from pathlib import Path

class BaseController:
    
    def __init__(self):
        self.app_settings: Settings = get_settings() 

        self.base_dir = Path(__file__).resolve().parent.parent.parent

        self.files_dir = self.base_dir / "assets" / "files"

       




