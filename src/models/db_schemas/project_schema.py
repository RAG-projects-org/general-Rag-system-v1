from pydantic import BaseModel, Field, field_validator
from pydantic import PrivateAttr
from typing import Optional
from bson.objectid import ObjectId


class ProjectSchema(BaseModel):
    id: Optional[ObjectId] = Field(default=None, alias="_id")
    project_id: str = Field(..., max_length=1)

    @field_validator("project_id")
    @classmethod
    def validate_project_id(cls, value: str) -> str:
        if not value.isalnum():
            raise ValueError("Project ID must be alphanumeric")
        return value

    model_config = {
        "arbitrary_types_allowed": True,
        "populate_by_name": True,
    }

    @classmethod
    def get_indexes(cls):
        return [
            {"key": [("project_id", 1)], "name": "project_id_index_1", "unique": True}
        ]
