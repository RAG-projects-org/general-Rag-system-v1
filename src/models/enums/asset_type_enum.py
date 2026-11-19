from enum import Enum

class AssetTypeEnum(Enum):
    FILE = "file"
    FOLDER = "folder"
    DATABASE = "database"
    API = "api"
    OTHER = "other"