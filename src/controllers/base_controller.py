from src.helpers.config import Settings, get_settings
from pathlib import Path
import random
import string

class BaseController:
    
    def __init__(self):
        self.app_settings: Settings = get_settings() 

        self.base_dir = Path(__file__).resolve().parent.parent.parent

        self.files_dir = self.base_dir / "assets" / "files"

    def generate_random_string(self , length: int = 10 ) -> str:
       return "".join(random.choices(string.ascii_letters + string.digits , k=length)) 
    




