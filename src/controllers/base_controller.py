from src.helpers.config import Settings, get_settings
from pathlib import Path
import random
import string
import os


class BaseController:
    def __init__(self):
        self.app_settings: Settings = get_settings()

        self.base_dir = Path(__file__).resolve().parent.parent.parent

        self.files_dir = self.base_dir / "assets" / "files"

        self.database_dir = self.base_dir / "assets" / "database"

    def generate_random_string(self, length: int = 10) -> str:
        return "".join(random.choices(string.ascii_letters + string.digits, k=length))

    def get_database_path(self, db_name: str) -> Path:
        database_path = Path(self.database_dir) / db_name

        if not os.path.exists(database_path):
            os.makedirs(database_path, exist_ok=True)

        return database_path
