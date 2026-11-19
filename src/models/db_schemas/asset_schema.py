from pydantic import BaseModel, Field, field_validator
from pydantic import PrivateAttr
from typing import Optional
from bson.objectid import ObjectId
from datetime import datetime

class AssetSchema(BaseModel):
    id: Optional[ObjectId] = Field(default=None, alias="_id")
    asset_project_id: ObjectId
    asset_type: str = Field(..., min_length=1)
    asset_name: str = Field(..., min_length=1)
    asset_size: int = Field(ge=0 , default=None)
    asset_config: dict = Field(default={})
    asset_created_at: datetime = Field(default=datetime.utcnow())
    asset_updated_at: datetime = Field(default=datetime.utcnow())

   

    model_config = {
        "arbitrary_types_allowed": True,
        "populate_by_name": True,
    }

    @classmethod
    def get_indexes(cls):
        return [
            {"key": [("asset_project_id", 1)], "name": "asset_project_id_index_1", "unique": False},
            {"key": [("asset_project_id", 1) , ("asset_name", 1)], "name": "asset_project_id_name_index_1", "unique": True},
        ]