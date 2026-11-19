from src.helpers.config import get_settings
from datetime import datetime
from bson import ObjectId

class BaseDataBaseModel:
    def __init__(self, db_client: object):
        self.db_client = db_client
        self.app_settings = get_settings()

        
        
    
    